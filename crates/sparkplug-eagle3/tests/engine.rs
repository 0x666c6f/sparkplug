//! The drafter beside the engine that runs it: grafted artifacts in the real `Engine` on the reference
//! backend, with all that the drafter reads and drafts written down as it goes by. `forward` has to draft
//! the same to the bit, and a replay of an exported text has to take the same steps.
use std::collections::{BTreeMap, HashMap};
use std::io;
use std::sync::{Arc, Mutex};

use sparkplug_core::arch::WindowLimits;
use sparkplug_core::backend::{Backend, Dev, KernelCall, SpkSlotView, SpkStepCtl, SPK_DSA_APPEND, SPK_RN_TAP, SPK_SV_VERIFY};
use sparkplug_core::engine::{emitted_tokens, CostLine, Engine, EngineConfig, EngineParts, GenerateRequest, HeadConfig, KPolicy, RouterConfig, StepCosts};
use sparkplug_core::geometry::{index_key_bytes, kv_row_bytes};
use sparkplug_core::numerics::{bf16_slice_to_f32, bf16_to_f32, e4m3_to_f32, f32_slice, f32_to_bf16, f32_to_bf16_bytes};
use sparkplug_core::sampler::SamplingParams;
use sparkplug_core::testing::{AfterLaunch, InterposedBackend, SharedBackend};
use sparkplug_core::weights::{TensorRole, WeightStore};
use sparkplug_core::{ArchId, HostStatePool, PoolConfig};
use sparkplug_eagle3::forward::{enter, trunk_hidden};
use sparkplug_eagle3::inventory::{DrafterKind, BLOCK};
use sparkplug_eagle3::replay::greedy_prompt;
use sparkplug_eagle3::splug::matrix;
use sparkplug_eagle3::*;
use sparkplug_format::fixture::parts::Parts;
use sparkplug_format::fixture::Rng;
use sparkplug_format::MemStore;
use sparkplug_models::model_with_window;

/// Every kind of drafter that a graft makes.
const DRAFTERS: [(DrafterKind, Option<FcFormat>); 4] = [
    (DrafterKind::ThreeTap, Some(FcFormat::Int4)),
    (DrafterKind::ThreeTap, Some(FcFormat::Mxfp8)),
    (DrafterKind::ThreeTap, Some(FcFormat::Bf16)),
    (DrafterKind::Plain, None),
];

/// A small trunk whose text is not one token over and over, and the drafters that are grafted onto it.
struct Rig {
    a: Eagle3Arch,
    dir: tempfile::TempDir,
}

impl Rig {
    /// The trunk is all zero but for the mixer norms, so with a final norm the token alone decides which one
    /// follows.
    fn new(a: Eagle3Arch) -> Rig {
        Rig::but_for(a, |_| {})
    }

    /// With something else in the base.
    fn but_for(a: Eagle3Arch, change: impl Fn(&mut Parts)) -> Rig {
        let mut p = Parts::of(&fixture::base_artifact(&a, ArchId::TINY_FIXTURE, 4)).unwrap();
        p.tensor("final.norm").1[..2 * a.d_model].copy_from_slice(&f32_to_bf16_bytes(&vec![1.0; a.d_model]));
        change(&mut p);
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("base.splug"), p.seal().unwrap()).unwrap();
        Rig { a, dir }
    }

    /// The base with a drafter that is often right: it hands on the embedding of the token it is given, which
    /// is what the trunk goes by, a few times as loud as everything else that it computes.
    fn grafted(&self, drafter: (DrafterKind, Option<FcFormat>)) -> Vec<u8> {
        self.grafted_but_for(drafter, |_| {})
    }

    /// With something else in the drafter's file.
    fn grafted_but_for(&self, (kind, fc): (DrafterKind, Option<FcFormat>), change: impl Fn(&mut HashMap<String, Vec<f32>>)) -> Vec<u8> {
        let a = &self.a;
        let mut values = fixture::drafter(a, kind, 41);
        let eagle = values.get_mut("mtp_linear.weight").unwrap();
        for i in 0..a.d_model {
            eagle[i * 2 * a.d_model + i] = 8.0;
        }
        // What V has beyond 128 values is a thousand times as quiet as the others, too quiet for their scale.
        for (part, row) in [("weight", a.d_model), ("qscale_weight", a.d_model / 32)] {
            let wv = values.get_mut(&format!("{BLOCK}attention.wv.{part}")).unwrap();
            wv.iter_mut().skip(128 * row).for_each(|v| *v /= 1024.0);
        }
        change(&mut values);
        let [base, file, out] = ["base.splug", "drafter.safetensors", "grafted.splug"].map(|name| self.dir.path().join(name));
        std::fs::write(&file, fixture::safetensors(a, kind, &values, &[])).unwrap();
        let mut o = GraftOptions::new(base, file, &out);
        (o.fc, o.threads, o.reproducible, o.force) = (fc, Some(2), true, true);
        o.taps = (kind == DrafterKind::ThreeTap).then_some(a.taps);
        graft(&o).unwrap();
        std::fs::read(out).unwrap()
    }

    fn weights(&self, artifact: &[u8]) -> DrafterWeights {
        load(&MemStore::from_bytes(artifact).unwrap(), &self.a).unwrap()
    }

    /// The answer to `request`, with `k` drafts in every window that has room for them.
    fn run(&self, artifact: &[u8], request: GenerateRequest, k: u8) -> Run {
        self.serve(artifact, vec![request], k, KPolicy::Fixed)
    }

    /// The answers of one engine to `requests`, one after the other, with up to `k` drafts to a window.
    fn serve(&self, artifact: &[u8], requests: Vec<GenerateRequest>, k: u8, k_policy: KPolicy) -> Run {
        let store = Arc::new(MemStore::from_bytes(artifact).unwrap());
        let arch = model_with_window(store.as_ref(), &RouterConfig::default(), WindowLimits::for_k(k.max(2)).unwrap()).unwrap();
        let mut shared = SharedBackend::new();
        let pool = PoolConfig { slots: 1, capacity_tokens: 256, checkpoint_budget: 1 << 20, turn_keep: 8 };
        let pool = HostStatePool::new(arch.state_geometry(), pool, &mut shared).unwrap();
        let seen = Arc::new(Mutex::new(Seen::default()));
        let backend = InterposedBackend::new(shared).after(watch(&self.a, seen.clone()));
        let head = HeadConfig { screen: false, ..Default::default() };
        let cfg = EngineConfig { max_context: 256, default_k: k, k_policy, head, ..Default::default() };
        let engine = Engine::open(cfg, EngineParts { arch, weights: store, backend: Box::new(backend), pool: Box::new(pool) }).unwrap();
        let mut text = vec![];
        for request in requests {
            text.extend(&request.prompt);
            text.extend(emitted_tokens(&engine.submit(request).unwrap().collect_blocking()));
        }
        let t = engine.telemetry();
        let by = |of: &dyn Fn(usize) -> u64| (0..k as usize).map(of).collect();
        let (drafted, accepted) = (by(&|p| t.mtp_drafted(p)), by(&|p| t.mtp_accepted(p)));
        let steps = engine.stats().steps;
        drop(engine);
        let seen = std::mem::take(&mut *seen.lock().unwrap());
        Run { text, seen, steps, drafted, accepted }
    }

    /// The texts as the shard of an export has them.
    fn exported(&self, trunk: &[u8], texts: &[&[u32]]) -> (TapConfig, Vec<TapSequence>) {
        let (hidden_size, vocab_size) = (self.a.d_model as u32, self.a.vocab as u32);
        let config = TapConfig { layers: self.a.taps, hidden_size, top_k: 2, vocab_size, unit_rms: false, logit_dtype: LogitDtype::Bf16 };
        let path = self.dir.path().join("texts.spk3taps");
        let mut out = TapShardWriter::create(&path, config).unwrap();
        for text in texts {
            out.write_sequence(&capture_sequence(&mut Trunk(self, trunk), text.to_vec(), config, self.a.eps).unwrap()).unwrap();
        }
        out.finish().unwrap();
        let mut shard = TapShardReader::open(&path).unwrap();
        let texts = std::iter::from_fn(|| shard.read_sequence().unwrap()).collect();
        (shard.header().config, texts)
    }
}

/// What an export asks of the trunk: a 3-tap artifact in the engine, which reads the text in one prefill.
struct Trunk<'a>(&'a Rig, &'a [u8]);

impl TapPrefillProvider for Trunk<'_> {
    fn prefill(&mut self, tokens: &[u32], layers: [u16; 3], emit: &mut TapRowSink<'_>) -> io::Result<()> {
        let Trunk(rig, artifact) = *self;
        assert_eq!(layers, rig.a.taps);
        let store = MemStore::from_bytes(artifact).unwrap();
        let head = matrix(&store.tensor(TensorRole::HeadInt4, None).unwrap(), rig.a.vocab, rig.a.d_model).unwrap();
        // Without drafts to make, the engine does not capture anything.
        let rows = rig.run(artifact, ask(tokens, 1, &SamplingParams::greedy()), 1).seen.rows;
        (0..tokens.len()).try_for_each(|p| {
            let raw: Vec<u16> = rows[&p].iter().flatten().map(|&v| f32_to_bf16(v)).collect();
            emit(&raw, &head.matvec(&rows[&p][2]))
        })
    }
}

/// What an engine ran.
struct Run {
    /// The prompt and what the engine emitted behind it, request after request.
    text: Vec<u32>,
    seen: Seen,
    steps: u64,
    /// By position in the window.
    drafted: Vec<u64>,
    accepted: Vec<u64>,
}

/// What the drafter of a request read and drafted, by the position of the row.
#[derive(Default)]
struct Seen {
    /// The two tapped mixer reads and the readout of a row, as the trunk left them. A row that is rolled
    /// back is written again.
    rows: BTreeMap<usize, [Vec<f32>; 3]>,
    /// What K11 made of such a row: K, V and the key that it stored, the head weights, the queries' input.
    stored: BTreeMap<usize, [Vec<u32>; 5]>,
    /// The drafts behind a row, in order: token, normed output, logits.
    drafts: BTreeMap<usize, Vec<Bits>>,
}

type Bits = (u32, Vec<u32>, Vec<u32>);

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Stored FP8 values: a scale goes with every 128 codes.
fn fp8(codes: &[u8], scales: &[u8]) -> Vec<f32> {
    codes.chunks(128).zip(f32_slice(scales)).flat_map(|(c, s)| c.iter().map(move |&c| e4m3_to_f32(c) * s)).collect()
}

/// Writes down a lone request with a 3-tap drafter; of a plain one the drafts alone, for it has no taps.
fn watch(a: &Eagle3Arch, seen: Arc<Mutex<Seen>>) -> AfterLaunch {
    let (d, head) = (a.d_model, a.shortlist);
    let (mut ctl_at, mut taps) = (0, Vec::<Vec<f32>>::new());
    Box::new(move |call: &KernelCall<'_>, be: &mut dyn Backend| {
        let mut read = |at: Dev, bytes: usize| {
            let mut out = vec![0; bytes];
            be.read(at, &mut out).unwrap();
            out
        };
        let mut position = |ctl: Dev| SpkStepCtl::from_bytes(&read(ctl, SpkStepCtl::BYTES)).position;
        match call {
            KernelCall::ResidNorm(k) if k.ops == SPK_RN_TAP => taps.push(bf16_slice_to_f32(&read(k.plain_in, k.rows as usize * d * 2))),
            // Behind the third tap the next rows appended are the drafter's own.
            KernelCall::DsaIndex(k) if k.ops & SPK_DSA_APPEND != 0 && taps.len() == 3 => {
                let start = k.start_position + if k.from_ctl != 0 { position(k.ctl) } else { 0 };
                let slot = SpkSlotView::from_bytes(&read(k.slot, SpkSlotView::BYTES));
                let (hd, idim, ih) = (k.head_dim as usize, k.idx_dim as usize, k.idx_heads as usize);
                let (row_bytes, key_bytes) = (kv_row_bytes(k.head_dim) as usize, index_key_bytes(k.idx_dim) as usize);
                let mut seen = seen.lock().unwrap();
                for r in 0..k.rows as usize {
                    let p = start as usize + r;
                    seen.rows.insert(p, [0, 1, 2].map(|t: usize| taps[t][r * d..(r + 1) * d].to_vec()));
                    // The codes of K and V, then the scales of both.
                    let row = read(slot.kv_rows[k.kv_layer as usize] + (p * row_bytes) as u64, row_bytes);
                    let (ks, vs) = row[2 * hd..].split_at((row_bytes - 2 * hd) / 2);
                    let key = read(slot.index_keys[k.kv_layer as usize] + (p * key_bytes) as u64, key_bytes);
                    let head_w = f32_slice(&read(k.head_w + (r * ih * 4) as u64, ih * 4));
                    let x_ln = bf16_slice_to_f32(&read(k.x_ln + (r * d * 2) as u64, d * 2));
                    let made = [fp8(&row[..hd], ks), fp8(&row[hd..2 * hd], vs), fp8(&key[..idim], &key[idim..]), head_w, x_ln];
                    seen.stored.insert(p, made.map(|v| bits(&v)));
                }
                taps.clear();
            }
            KernelCall::SampleVerify(k) if k.ops & SPK_SV_VERIFY != 0 => ctl_at = k.ctl,
            KernelCall::HeadScreen(k) if k.shortlist != 0 => {
                // Verification has moved the request on to the row behind the one it drafts from.
                let row = position(ctl_at) as usize - 1;
                let token = u32::from_le_bytes(read(k.argmax_out, 4).try_into().unwrap());
                let normed = bf16_slice_to_f32(&read(k.x, d * 2));
                let logits = f32_slice(&read(k.logits, head * 4));
                seen.lock().unwrap().drafts.entry(row).or_default().push((token, bits(&normed), bits(&logits)));
            }
            _ => {}
        }
    })
}

/// What `of` makes of each of them. They have nothing to do with one another, so each has a thread: not one of
/// rayon's, whose pool the kernels of the engines that they wait for need.
fn side_by_side<T: Sync, R: Send>(all: &[T], of: impl Fn(&T) -> R + Sync) -> Vec<R> {
    std::thread::scope(|s| {
        let threads: Vec<_> = all.iter().map(|one| s.spawn(|| of(one))).collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    })
}

fn prompt(seed: u64, n: usize) -> Vec<u32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| (rng.next_u64() % fixture::tiny().vocab as u64) as u32).collect()
}

/// A request for `n` tokens behind `prompt`.
fn ask(prompt: &[u32], n: u32, sampling: &SamplingParams) -> GenerateRequest {
    GenerateRequest { ignore_eos: true, sampling: sampling.clone(), ..GenerateRequest::greedy(prompt.to_vec(), n) }
}

#[test]
fn the_engine_stores_and_drafts_what_the_reference_does_to_the_bit() {
    // Wide enough for all that K11 does to a row: K and V of 256 values have two FP8 scales each, as the
    // real ones have, and the 64 lanes of the key's dot product more than one value.
    let rig = Rig::new(Eagle3Arch { d_model: 128, head_dim: 256, ..fixture::tiny() });
    let trunk = rig.grafted(DRAFTERS[0]);
    let (first, d) = (prompt(1, 9), rig.a.d_model);
    let request = || ask(&first, 40, &SamplingParams::greedy());
    let text = rig.run(&trunk, request(), 0).text;
    let (_, seq) = rig.exported(&trunk, &[&text]);
    // What the drafter reads of row `p`: the two mixer reads and the readout.
    let read = |p: usize| [0, 1, 2].map(|t| seq[0].taps[(3 * p + t) * d..][..d].iter().map(|&b| bf16_to_f32(b)).collect::<Vec<f32>>());
    for drafter in DRAFTERS {
        let artifact = rig.grafted(drafter);
        let w = rig.weights(&artifact);
        for k in [1, 3, 7] {
            let r = rig.run(&artifact, request(), k);
            assert_eq!(r.text, text, "{drafter:?}, K = {k}: no drafter changes the text");
            assert!(r.seen.rows.iter().all(|(&p, rows)| p + 1 >= text.len() || *rows == read(p)), "a prefill reads what the steps read");
            let (mut kv, mut stored, mut chosen) = (DraftKv::default(), 0, 0);
            for p in 0..text.len() - 1 {
                let [t0, t1, fin] = read(p);
                let taps = Taps::capture(&t0, &t1, &fin, w.arch.eps);
                let row = TrunkRow { token: text[p + 1], fin: &fin, taps: Some(&taps) };
                if let Some(engine) = r.seen.stored.get(&p) {
                    let made = enter(&w, row.token, &trunk_hidden(&w, &row));
                    let made = [&made.kv.k, &made.kv.v, &made.kv.key, &made.head_w, &made.x_ln].map(|v| bits(v));
                    assert!(made == *engine, "{drafter:?}, K = {k}: what K11 makes of row {p}");
                    stored += 1;
                }
                let drafts = draft(&w, &mut kv, &[row], k as usize);
                for (j, (want, got)) in drafts.iter().zip(r.seen.drafts.get(&p).into_iter().flatten()).enumerate() {
                    assert!((want.token, bits(&want.normed), bits(&want.logits)) == *got, "{drafter:?}, K = {k}: draft {j} behind row {p}");
                    // Beyond the rows that a draft attends to it takes the indexer's choice.
                    chosen += (p + j >= w.arch.idx_topk) as usize;
                }
            }
            // The rows of a plain drafter are not told apart from those of its chains.
            assert_eq!(stored, if drafter.0 == DrafterKind::ThreeTap { text.len() - 1 } else { 0 });
            assert!(chosen >= 15, "{drafter:?}, K = {k}: {chosen} drafts behind more rows than they attend to");
        }
    }
}

/// The router's bias has an expert chosen that the router itself gives nothing. The engine leaves such a route out, so
/// whatever that expert would have made of the row is not in the draft: not even an infinity or a NaN.
#[test]
fn an_expert_without_weight_is_not_in_a_draft_whatever_its_weights_are() {
    let a = fixture::tiny();
    // One that is always chosen, and makes no number of any row: from 2 on its codes are infinities, for lack of a 2^128.
    let rig = Rig::but_for(a.clone(), |base| {
        base.tensor("mtp.moe.router_biases").1[..4].copy_from_slice(&3f32.to_le_bytes());
        let ([.., w2_scales], _) = a.expert.mxfp4_sub_offsets();
        base.tensor("mtp.moe.experts").1[w2_scales as usize..][..a.expert.k_lat * a.expert.n_mid / 32].fill(127 + 127);
    });
    // Of two rows it has all the weight in one and none in the other.
    let artifact = rig.grafted_but_for(DRAFTERS[0], |values| {
        let gate = values.get_mut(&format!("{BLOCK}gate.weight")).unwrap();
        gate[..a.d_model].iter_mut().for_each(|v| *v *= 1e4);
    });
    let w = rig.weights(&artifact);
    assert!(w.block.experts[0].w2.contains(&f32::INFINITY) && w.block.experts[1..].iter().all(|e| e.w2.iter().all(|v| v.is_finite())));
    let r = rig.run(&artifact, ask(&prompt(1, 9), 60, &SamplingParams::greedy()), 3);
    let (mut kv, mut without, mut with) = (DraftKv::default(), 0, 0);
    // All NaNs are alike.
    let bits = |v: &mut dyn Iterator<Item = f32>| v.map(|x| if x.is_nan() { f32::NAN } else { x }.to_bits()).collect::<Vec<u32>>();
    for p in 0..r.text.len() - 1 {
        let [t0, t1, fin] = &r.seen.rows[&p];
        let taps = Taps::capture(t0, t1, fin, a.eps);
        let drafts = draft(&w, &mut kv, &[TrunkRow { token: r.text[p + 1], fin, taps: Some(&taps) }], 3);
        for (j, (got, (token, normed, logits))) in drafts.iter().zip(r.seen.drafts.get(&p).into_iter().flatten()).enumerate() {
            let engine = [normed, logits].map(|v| bits(&mut v.iter().map(|&b| f32::from_bits(b))));
            assert!((got.token, [&got.normed, &got.logits].map(|v| bits(&mut v.iter().copied()))) == (*token, engine), "draft {j} behind row {p}");
            let numbers = got.logits.iter().all(|l| l.is_finite());
            (without, with) = (without + usize::from(numbers), with + usize::from(!numbers));
        }
    }
    assert!(without > 20 && with > 20, "{without} drafts without that expert, {with} with it");
}

/// What a census would read of the engine's drafts: by their logits and the text, the rank of every token
/// up to the first that was not the draft.
fn census(r: &Run, head_ids: &[u32]) -> Vec<Vec<u8>> {
    let last = r.text.len() - 1;
    let window = |(&p, drafts): (&usize, &Vec<Bits>)| {
        let mut ranks: Vec<u8> = vec![];
        for (token, (_, _, logits)) in r.text[p + 2..last].iter().zip(drafts) {
            let mut order: Vec<(f32, u32)> = logits.iter().map(|&l| f32::from_bits(l)).zip(head_ids.iter().copied()).collect();
            order.sort_by(|a, b| b.0.total_cmp(&a.0));
            ranks.push(order[..8].iter().position(|c| c.1 == *token).map_or(0, |i| i as u8 + 1));
            if ranks.last() != Some(&1) {
                break;
            }
        }
        ranks
    };
    // Behind the last rows it may have drafted what there was no window for.
    r.seen.drafts.iter().filter(|(&p, _)| p + 2 < last).map(window).collect()
}

/// The text as far as the last of its tokens that is new behind the prompt: with that one to stop at, the
/// model would have ended there.
fn stopped(seq: &TapSequence, prompt: usize) -> TapSequence {
    let ids = &seq.token_ids;
    let n = 1 + (prompt..ids.len()).rfind(|&i| !ids[prompt..i].contains(&ids[i])).unwrap();
    let of = |v: &[u16]| v[..v.len() / ids.len() * n].to_vec();
    let top_k = seq.top_k_ids.len() / ids.len();
    TapSequence { token_ids: ids[..n].to_vec(), taps: of(&seq.taps), top_k_ids: seq.top_k_ids[..top_k * n].to_vec(), top_k_logits: of(&seq.top_k_logits) }
}

#[test]
fn a_replay_of_an_export_takes_the_steps_of_the_engine() {
    let rig = Rig::new(fixture::tiny());
    let trunk = rig.grafted(DRAFTERS[0]);
    let drawn = SamplingParams { temperature: 0.3, seed: 5, ..SamplingParams::greedy() };
    let requests = [(prompt(1, 9), 60, SamplingParams::greedy()), (prompt(2, 3), 30, SamplingParams::greedy()), (prompt(3, 20), 40, drawn)];
    let texts = requests.each_ref().map(|(first, n, sampling)| rig.run(&trunk, ask(first, *n, sampling), 0).text);
    let (shard, seqs) = rig.exported(&trunk, &texts.each_ref().map(|t| &t[..]));
    let counts = side_by_side(&DRAFTERS.map(|drafter| (drafter, rig.grafted(drafter))), |(drafter, artifact)| {
        let (mut held, mut kept_stops) = ([0; 7], 0);
        let w = rig.weights(artifact);
        for ((first, n, sampling), seq) in requests.iter().zip(&seqs) {
            let whole = replay(&w, &shard, seq, first.len(), 7).unwrap();
            let short = stopped(seq, first.len());
            let ended = replay(&w, &shard, &short, first.len(), 7).unwrap();
            for k in [2, 3, 7] {
                let at = format!("{drafter:?}, K = {k}, a prompt of {}", first.len());
                let r = rig.run(artifact, ask(first, *n, sampling), k);
                let walked = walk(std::slice::from_ref(&whole), k as usize);
                assert_eq!(r.text, seq.token_ids, "{at}");
                assert_eq!((walked.steps, &walked.drafted, &walked.accepted), (r.steps, &r.drafted, &r.accepted), "{at}");
                assert!(whole.ranks(k as usize).eq(census(&r, w.head_ids.as_ref().unwrap())), "{at}");
                held.iter_mut().zip(&r.accepted).for_each(|(sum, n)| *sum += n);

                // The engine does not see a stop token coming: its windows are full ones up to the end, and the
                // stop token may be a draft that it keeps. It takes the same steps all the same.
                let stop = GenerateRequest { stop_token_ids: short.token_ids.last().copied().into_iter().collect(), ..ask(first, n + 8, sampling) };
                let r = rig.run(artifact, stop, k);
                let walked = walk(std::slice::from_ref(&ended), k as usize);
                assert_eq!((&r.text, r.steps), (&short.token_ids, walked.steps), "{at}, ended by a stop token");
                assert_eq!(r.drafted, vec![r.steps; k as usize], "{at}");
                let more: u64 = r.accepted.iter().zip(&walked.accepted).map(|(e, w)| e - w).sum();
                assert!(more <= 1, "{at}: but for the stop token it keeps the same drafts");
                kept_stops += more;
            }
        }
        (held, kept_stops)
    });
    let held: [u64; 7] = std::array::from_fn(|p| counts.iter().map(|c| c.0[p]).sum());
    assert!(held[0] > 300 && held[3] > 0, "there was something to accept, at every depth up to the fourth: {held:?}");
    assert!(counts.iter().any(|c| c.1 > 0), "no stop token was a draft");
    // The teacher tells where the prompt of a greedy text ends, and not where that of a drawn one does.
    for ((first, _, sampling), seq) in requests.iter().zip(&seqs) {
        assert_eq!(greedy_prompt(seq) == Some(first.len()), sampling.temperature == 0.0);
    }
}

/// Unless a request names a K, the engine weighs every draft: by what a step takes, and by what became of the
/// last ones.
#[test]
fn a_priced_walk_takes_the_steps_that_the_engine_picks() {
    let rig = Rig::new(fixture::tiny());
    let trunk = rig.grafted(DRAFTERS[0]);
    let drawn = SamplingParams { temperature: 0.3, seed: 5, ..SamplingParams::greedy() };
    // One engine answers them all and counts its programs. The shortest answers there are stand between long ones.
    let requests = [(1, 9, 200), (2, 3, 1), (4, 5, 2), (3, 20, 150), (5, 7, 3)].map(|(seed, n, answer)| {
        let sampling = if seed == 3 { drawn.clone() } else { SamplingParams::greedy() };
        ask(&prompt(seed, n), answer, &sampling)
    });
    let texts = requests.each_ref().map(|request| rig.run(&trunk, request.clone(), 0).text);
    let (shard, seqs) = rig.exported(&trunk, &texts.each_ref().map(|t| &t[..]));
    // Beside the usual costs those of an engine whose rows cost next to nothing, and of one that does little else.
    let line = |line: CostLine| line.costs().unwrap();
    let costs =
        [StepCosts::default(), line(CostLine { row_ms: 0.1, ..Default::default() }), line(CostLine { pass_ms: 2.0, row_ms: 2.0, ..Default::default() })];
    // Two drafters that are often right, and the base's own, which hardly ever is.
    let base = std::fs::read(rig.dir.path().join("base.splug")).unwrap();
    let seen = side_by_side(&[rig.grafted(DRAFTERS[0]), rig.grafted(DRAFTERS[3]), base], |artifact| {
        let w = rig.weights(artifact);
        let replays: Vec<Replay> = requests.iter().zip(&seqs).map(|(r, seq)| replay(&w, &shard, seq, r.prompt.len(), 7).unwrap()).collect();
        [(2, costs[0]), (7, costs[0]), (7, costs[1]), (7, costs[2])].map(|(most, costs)| {
            let r = rig.serve(artifact, requests.to_vec(), most, KPolicy::Priced(costs));
            let walked = walk_priced(&replays, most as usize, costs);
            assert_eq!(r.text, texts.concat());
            assert_eq!((walked.steps, &walked.drafted, &walked.accepted), (r.steps, &r.drafted, &r.accepted), "K <= {most}, {costs:?}");
            r.drafted
        })
    });
    // There was something to pick: more drafts the less a row costs, and few of a drafter that is never right.
    for drafts in &seen {
        let [usual, cheap, dear] = [1, 2, 3].map(|costs| drafts[costs].iter().sum::<u64>());
        assert!(dear < usual && usual < cheap, "{drafts:?}");
    }
    assert!(seen[0][2][3] > 0 && 5 * seen[2][3][0] < seen[0][3][0], "{seen:?}");
}
