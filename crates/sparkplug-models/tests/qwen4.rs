//! The CPU reference of Qwen4 MoE's text model against transformers' own, run on the same checkpoint
//! (`tests/data/qwen4_moe_ref.py`), and the rules a kernel or a runtime will have to keep.
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::os::unix::fs::FileExt;
use std::path::Path;

use serde_json::{json, Value};
use sparkplug_core::error::ArchError;
use sparkplug_core::ids::{ArchId, RecipeId};
use sparkplug_core::numerics::{f32_to_bf16, round_bf16};
use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_format::chat::{ChatFormat, Request};
use sparkplug_format::convert::qwen4::{self as checkpoint, inventory, Form, Part, Source};
use sparkplug_format::convert::safetensors::Checkpoint;
use sparkplug_format::fixture::parts::Parts;
use sparkplug_format::fixture::qwen4 as fx;
use sparkplug_format::formats::int4::quantize;
use sparkplug_format::{convert, verify, ConvertOptions, MemStore, MmapStore, ResidencyPolicy, Tekken, VerifySources};
use sparkplug_models::qwen4::{Artifact, BlockState, Config, DraftLayer, Gate, MemoryTable, Model, NgramHash, NgramTable, Selection, State};

const SEED: u64 = 7;

fn source(dir: &Path, form: Form) -> Source {
    Source::open(&fx::write_checkpoint(dir, SEED, form).unwrap()).unwrap()
}

fn config(s: &Source) -> Config {
    Config::from_params(&serde_json::to_vec(&s.config.to_canonical()).unwrap()).unwrap()
}

/// Reads parameters from a checkpoint.
fn reader(s: &Source) -> impl FnMut(&str) -> Result<Vec<f32>, ArchError> + '_ {
    |name| s.read(name).map_err(|e| ArchError::MissingTensor(e.to_string()))
}

/// The n-gram table of a checkpoint, read row by row.
struct FromFile<'a>(&'a Source);

impl NgramTable for FromFile<'_> {
    fn gather(&self, rows: &[u64], out: &mut [f32]) -> Result<(), ArchError> {
        out.copy_from_slice(&self.0.ngram_rows(rows).map_err(|e| ArchError::MissingTensor(e.to_string()))?);
        Ok(())
    }
}

fn load(s: &Source) -> (Model, DraftLayer) {
    (Model::load(config(s), &mut reader(s)).unwrap(), DraftLayer::load(&config(s), &mut reader(s)).unwrap())
}

/// The streams after each of `tokens`, from an empty slot.
fn run(model: &Model, tokens: &[u32], table: &dyn NgramTable) -> Vec<Vec<f32>> {
    let mut st = model.start();
    tokens.iter().map(|&t| model.step(&mut st, t, table).unwrap()).collect()
}

/// The file `tests/data/qwen4_moe_ref.py` wrote.
struct Reference(Value);

impl Reference {
    fn read() -> Reference {
        let r: Value = serde_json::from_str(include_str!("data/qwen4_moe_ref.json")).unwrap();
        assert_eq!(r["seed"], SEED);
        Reference(r)
    }
    fn ints(&self, key: &str) -> Vec<usize> {
        self.0[key].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()
    }
    fn tokens(&self) -> Vec<u32> {
        self.ints("tokens").into_iter().map(|t| t as u32).collect()
    }
    /// The largest difference between `got` and one row of scores of the file.
    fn worst(&self, got: &[f32], want: &Value) -> f64 {
        self.ints("ids").iter().zip(want.as_array().unwrap()).map(|(&id, w)| (got[id] as f64 - w.as_f64().unwrap()).abs()).fold(0.0, f64::max)
    }
}

#[test]
fn the_model_is_the_reference_implementation() {
    let r = Reference::read();
    let dir = tempfile::tempdir().unwrap();
    let s = source(dir.path(), Form::Bf16);
    let (model, _) = load(&s);
    let mut st = model.start();
    let mut logits = vec![];
    for (p, &t) in r.tokens().iter().enumerate() {
        let (hash, context) = (&model.ngram.as_ref().unwrap().hash, &st.ngram.as_ref().unwrap().context);
        assert_eq!(json!(hash.rows(context, t)), r.0["ngram_rows"][p], "the n-grams that end at {p}");
        let streams = model.step(&mut st, t, &FromFile(&s)).unwrap();
        logits.push(model.logits(&streams));
        for (i, b) in r.ints("sparse_blocks").into_iter().enumerate() {
            let BlockState::Sparse(b) = &st.blocks[b] else { panic!("block {b} has no index") };
            assert_eq!(json!(b.selected.groups), r.0["groups"][i][p], "what position {p} attends to");
        }
    }
    let worst = r.ints("positions").iter().enumerate().map(|(i, &p)| r.worst(&logits[p], &r.0["logits"][i])).fold(0.0, f64::max);
    eprintln!("against transformers {}: at most {worst:.2e}; its own decoding differs from its own prompt by {}", r.0["commit"], r.0["decode_error"]);
    assert!(worst < 1e-4, "{worst}");
}

/// The draft layer over the target's streams, then a chain: over its own streams and a token it
/// proposed.
#[test]
fn the_draft_layer_is_the_one_the_engines_run() {
    let r = Reference::read();
    let dir = tempfile::tempdir().unwrap();
    let s = source(dir.path(), Form::Bf16);
    let (model, draft) = load(&s);
    let tokens = r.tokens();
    let streams = run(&model, &tokens, &FromFile(&s));
    let mut st = draft.start();
    let after: Vec<_> = tokens[1..].iter().zip(&streams).map(|(&next, h)| draft.step(&model, &mut st, h, next).unwrap()).collect();
    let mut worst = 0f64;
    for (i, p) in r.ints("draft_positions").into_iter().enumerate() {
        worst = worst.max(r.worst(&draft.logits(&model, &after[p]), &r.0["draft_logits"][i]));
    }
    let last = after.last().unwrap();
    let best = draft.logits(&model, last).iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    assert_eq!(best as u64, r.0["chain_token"]);
    let chained = draft.step(&model, &mut st, last, best as u32).unwrap();
    worst = worst.max(r.worst(&draft.logits(&model, &chained), &r.0["chain_logits"]));
    eprintln!("the draft layer against transformers' classes: at most {worst:.2e}");
    assert!(worst < 1e-4, "{worst}");
}

/// What the draft layer's block reads, and which norm is over what: with a block that adds nothing,
/// its streams are the two projections and no more.
#[test]
fn the_draft_layer_reads_the_streams_and_the_next_token() {
    let dir = tempfile::tempdir().unwrap();
    let s = source(dir.path(), Form::Bf16);
    let model = Model::load(config(&s), &mut reader(&s)).unwrap();
    let mut read = |name: &str| {
        let mut w = s.read(name).unwrap();
        // The ways out of its attention and of its experts.
        if name.starts_with("draft.blocks") && ["output", "out"].iter().any(|n| name.ends_with(n)) && !name.ends_with("mix_out") {
            w.fill(0.0);
        }
        Ok(w)
    };
    let draft = DraftLayer::load(&config(&s), &mut read).unwrap();
    let (d, next) = (fx::D, 77);
    let streams = run(&model, &[21, 74], &FromFile(&s)).pop().unwrap();
    let got = draft.step(&model, &mut draft.start(), &streams, next).unwrap();

    let norm = |x: &[f32], w: &str| -> Vec<f64> {
        let mean = x.iter().map(|&x| x as f64 * x as f64).sum::<f64>() / x.len() as f64;
        x.iter().zip(s.read(w).unwrap()).map(|(&x, w)| x as f64 / (mean + 1e-6).sqrt() * w as f64).collect()
    };
    let times = |w: &str, x: &[f64]| -> Vec<f64> { s.read(w).unwrap().chunks(d).map(|row| row.iter().zip(x).map(|(&w, x)| w as f64 * x).sum()).collect() };
    let embedding = &s.read("embed").unwrap()[next as usize * d..][..d];
    let e = times("draft.embed_proj", &norm(embedding, "draft.embed_norm"));
    // One mean over all four streams, not one for each.
    let h = norm(&streams, "draft.hidden_norm");
    let want: Vec<f64> = h.chunks(d).flat_map(|h| times("draft.hidden_proj", h).into_iter().zip(&e).map(|(h, e)| h + e).collect::<Vec<_>>()).collect();
    let worst = got.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
    assert!(got.len() == want.len() && worst < 1e-5, "{worst}");
}

/// The two released forms are one model, bit for bit, and the model has a use for every tensor: what
/// it asks for, the table's rows and the constants of their hash are the whole text checkpoint.
#[test]
fn both_forms_hold_one_model_and_nothing_else() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b) = (source(dir.path(), Form::Bf16), source(dir.path(), Form::Fp8));
    assert_eq!(config(&a), config(&b));
    for s in [&a, &b] {
        let asked = RefCell::new(BTreeSet::new());
        let mut read = |name: &str| {
            assert!(asked.borrow_mut().insert(name.to_string()), "{name} is asked for twice");
            let w = a.read(name).unwrap();
            assert_eq!(w, b.read(name).unwrap(), "{name}");
            Ok(w)
        };
        Model::load(config(s), &mut read).unwrap();
        DraftLayer::load(&config(s), &mut read).unwrap();
        let used: BTreeSet<String> = asked.borrow().iter().flat_map(|n| s.tensors_of(n).unwrap()).collect();
        let rest = inventory(&s.config, s.form).into_iter().filter(|t| t.dtype != "I64" && t.part != Part::NgramTable).map(|t| t.name).collect();
        assert_eq!(used, rest);
    }
    let tokens = Reference::read().tokens();
    let of = |s: &Source| run(&load(s).0, &tokens, &FromFile(s));
    assert_eq!(of(&a), of(&b));
}

/// The parameter `name` as an `int4-fp8` artifact holds it: a linear in INT4, each row in groups of 32,
/// and anything else in BF16. (The checkpoint has it so, but for norms: it says how far they are from 1.)
fn rounded(s: &Source, name: &str) -> Vec<f32> {
    let int4 = |w: &[f32], k: usize| -> Vec<f32> {
        let q = quantize(w, w.len() / k, k);
        (0..w.len()).map(|i| q.value(i / k, i % k)).collect()
    };
    let w = s.read(name).unwrap();
    match name.rsplit(['.', '_']).collect::<Vec<_>>()[..] {
        // Zeros fill up the low rank's group.
        ["out", "mix", ..] => {
            let whole: Vec<f32> = w.chunks(fx::RANK).flat_map(|r| r.iter().copied().chain([0.0; 32 - fx::RANK])).collect();
            int4(&whole, 32).chunks(32).flat_map(|r| r[..fx::RANK].to_vec()).collect()
        }
        ["in", "mix", ..] => int4(&w, fx::BRANCHES * fx::D),
        ["output", "net", ..] => int4(&w, fx::VALUE_HEADS * fx::VALUE_DIM),
        ["output", "attention", ..] => int4(&w, fx::Q_HEADS * fx::HEAD_DIM),
        ["out", "shared", ..] => int4(&w, fx::SHARED_HIDDEN),
        ["input", "ngram", ..] => int4(&w, fx::NGRAM_EMBED),
        ["head" | "input" | "proj", ..] | ["in", "shared", ..] => int4(&w, fx::D),
        _ => w.into_iter().map(round_bf16).collect(),
    }
}

/// An `fp8` artifact is its checkpoint: every parameter comes back from where the converter put it,
/// bit for bit, and so does every n-gram row. So the model of the artifact is transformers' as well.
#[test]
fn an_fp8_artifact_is_the_model_of_its_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let (ck, report) = fx::build_artifact(dir.path(), SEED, RecipeId::FP8).unwrap();
    let (s, store) = (Source::open(&ck).unwrap(), MmapStore::open(&report.output, ResidencyPolicy::Auto).unwrap());
    let a = Artifact::open(&store).unwrap();
    assert_eq!(a.config, config(&s));
    let mut read = |name: &str| {
        let got = a.read(name).unwrap();
        assert!(got == s.read(name).unwrap(), "{name}");
        Ok(got)
    };
    let model = Model::load(config(&s), &mut read).unwrap();
    DraftLayer::load(&config(&s), &mut read).unwrap();
    let all: Vec<u64> = (0..fx::NGRAM_ROWS as u64).collect();
    let mut rows = vec![0f32; fx::NGRAM_ROWS * fx::NGRAM_EMBED / fx::NGRAM_HEADS];
    a.gather(&all, &mut rows).unwrap();
    assert_eq!(rows, s.ngram_rows(&all).unwrap());

    let r = Reference::read();
    let streams = run(&model, &r.tokens(), &a);
    let worst = r.ints("positions").iter().enumerate().map(|(i, &p)| r.worst(&model.logits(&streams[p]), &r.0["logits"][i])).fold(0.0, f64::max);
    assert!(worst < 1e-4, "{worst}");
}

/// So is NVIDIA's release in NVFP4, artifact and checkpoint: every parameter comes back as the codes and
/// their scales say it. The model is transformers' with other experts, those of the blocks. And of the
/// checkpoint's tensors it leaves the scales of activations alone, for it does not quantize any.
#[test]
fn an_nvfp4_artifact_is_the_model_of_its_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let (ck, report) = fx::build_artifact(dir.path(), SEED, RecipeId::NVFP4).unwrap();
    let (s, plain) = (Source::open(&ck).unwrap(), source(dir.path(), Form::Bf16));
    let store = MmapStore::open(&report.output, ResidencyPolicy::Auto).unwrap();
    let a = Artifact::open(&store).unwrap();
    assert_eq!((&a.config, config(&s)), (&config(&plain), config(&plain)));
    let (mut used, mut others) = (BTreeSet::new(), BTreeSet::new());
    let mut read = |name: &str| {
        let got = a.read(name).unwrap();
        assert!(got == s.read(name).unwrap(), "{name}");
        used.extend(s.tensors_of(name).unwrap());
        if got != plain.read(name).unwrap() {
            others.insert(name.rsplit_once(".moe.experts.").unwrap_or_else(|| panic!("{name}")).0.to_string());
        }
        Ok(got)
    };
    let model = Model::load(config(&s), &mut read).unwrap();
    DraftLayer::load(&config(&s), &mut read).unwrap();
    assert_eq!(others, (0..fx::LAYERS).map(|l| format!("blocks.{l}")).collect());
    let all: Vec<u64> = (0..fx::NGRAM_ROWS as u64).collect();
    let mut rows = vec![0f32; fx::NGRAM_ROWS * fx::NGRAM_EMBED / fx::NGRAM_HEADS];
    a.gather(&all, &mut rows).unwrap();
    assert_eq!(rows, plain.ngram_rows(&all).unwrap());
    let left: Vec<String> = inventory(&s.config, s.form)
        .into_iter()
        .filter(|t| t.dtype != "I64" && t.part != Part::NgramTable && !used.contains(&t.name))
        .map(|t| t.name)
        .collect();
    assert_eq!(left.len(), 3 * fx::EXPERTS * fx::LAYERS);
    assert!(left.iter().all(|n| n.ends_with(".input_scale")), "{left:?}");

    // Codes of 4 bits move random weights a lot, but not as far as INT4 linears do.
    let cosine = cosine_to_transformers(&model, &a);
    eprintln!("NVFP4 experts against transformers' scores on the weights they were made of: cosine {cosine:.3}");
    assert!(cosine > 0.9, "{cosine}");
}

/// The cosine between the scores of `model` and transformers' on the BF16 checkpoint.
fn cosine_to_transformers(model: &Model, table: &dyn NgramTable) -> f64 {
    let r = Reference::read();
    let (mut got, mut want) = (vec![], vec![]);
    for (i, streams) in run(model, &r.tokens(), table).iter().enumerate() {
        let Some(at) = r.ints("positions").iter().position(|&p| p == i) else { continue };
        let logits = model.logits(streams);
        got.extend(r.ints("ids").iter().map(|&id| logits[id] as f64));
        want.extend(r.0["logits"][at].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()));
    }
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    dot(&got, &want) / (dot(&got, &got) * dot(&want, &want)).sqrt()
}

/// The model of an `int4-fp8` artifact is that of its checkpoint, but for the INT4 of the linears:
/// every parameter comes back from where the converter put it, bit for bit, and so does every n-gram
/// row.
#[test]
fn an_artifact_is_the_model_of_its_checkpoint_rounded() {
    let dir = tempfile::tempdir().unwrap();
    let (ck, report) = fx::build_artifact(dir.path(), SEED, RecipeId::INT4_FP8).unwrap();
    let (s, store) = (Source::open(&ck).unwrap(), MmapStore::open(&report.output, ResidencyPolicy::Auto).unwrap());
    let a = Artifact::open(&store).unwrap();
    assert_eq!(a.config, config(&s));
    let mut changed = BTreeSet::new();
    let mut read = |name: &str| {
        let (got, want) = (a.read(name).unwrap(), rounded(&s, name));
        assert!(got == want, "{name}: {:?}, expected {:?}", &got[..4], &want[..4]);
        if want != s.read(name).unwrap() {
            changed.insert(name.to_string());
        }
        Ok(got)
    };
    let model = Model::load(config(&s), &mut read).unwrap();
    DraftLayer::load(&config(&s), &mut read).unwrap();
    // Norms and linears are rounded. The FP8 experts, the router and whatever else is BF16 already are not.
    let kinds: BTreeSet<&str> = changed.iter().map(|n| n.rsplit_once('.').map_or(n.as_str(), |(_, kind)| kind)).collect();
    let norms = ["conv_norm", "embed_norm", "hidden_norm", "k_norm", "key_norm", "norm", "q_norm", "query_norm"];
    let linears = ["embed_proj", "head", "hidden_proj", "input", "mix_in", "mix_out", "output", "shared_in", "shared_out"];
    assert_eq!(kinds, norms.into_iter().chain(linears).collect());
    let all: Vec<u64> = (0..fx::NGRAM_ROWS as u64).collect();
    let mut rows = vec![0f32; fx::NGRAM_ROWS * fx::NGRAM_EMBED / fx::NGRAM_HEADS];
    a.gather(&all, &mut rows).unwrap();
    assert_eq!(rows, s.ngram_rows(&all).unwrap());
    assert!(a.gather(&[fx::NGRAM_ROWS as u64], &mut [0.0; 16]).is_err());

    // The model runs over it. INT4 costs random weights a lot, and a route or a group of tokens is
    // chosen by a hair: the scores are like transformers' (a cosine of 0.88) and no more than that. So
    // this would not notice a matrix whose rows are in another order. The comparison above does.
    let cosine = cosine_to_transformers(&model, &a);
    eprintln!("the artifact's scores against transformers' on the unrounded weights: cosine {cosine:.3}");
    assert!(cosine > 0.8, "{cosine}");
}

/// An artifact that lacks a tensor the model reads, or has another in its place, is refused by the
/// tensor's role and block.
#[test]
fn an_artifact_that_lacks_a_tensor_is_no_model() {
    let dir = tempfile::tempdir().unwrap();
    let artifact = |r| std::fs::read(fx::build_artifact(dir.path(), SEED, r).unwrap().1.output).unwrap();
    // The reference works out the frequencies of its rotations, and scores the whole vocabulary.
    lacks_a_tensor(&artifact(RecipeId::FP8), &["rope.inv_freq"]);
    lacks_a_tensor(&artifact(RecipeId::NVFP4), &["rope.inv_freq"]);
    lacks_a_tensor(&artifact(RecipeId::INT4_FP8), &["rope.inv_freq", "head.q2.codes", "head.q2.params"]);
}

fn lacks_a_tensor(artifact: &[u8], never_read: &[&str]) {
    let good = Parts::of(artifact).unwrap();
    let recipe = good.recipe;
    let whole = |p: &Parts| -> Result<(), ArchError> {
        let store = MemStore::from_bytes(&p.seal().unwrap()).unwrap();
        let a = Artifact::open(&store)?;
        a.model().and_then(|_| a.draft_layer()).and_then(|_| a.gather(&[0], &mut [0.0; 16]))
    };
    whole(&good).unwrap();
    // A block of each kind, and all that is not in a block.
    let names: Vec<String> = good.names().into_iter().filter(|n| !["blk.0.", "blk.3.", "blk.4."].iter().any(|b| n.starts_with(b))).collect();
    let unread = |names: &[String]| -> Vec<String> {
        let refused = |name: &&String| -> bool {
            let mut other = good.clone();
            let d = &mut other.tensor(name).0;
            let whose = format!("{:?} of {}", d.role().unwrap(), d.layer().map_or("the model".into(), |b| format!("block {b}")));
            d.shape[d.rank as usize - 1] += 32;
            match (whole(&good.clone().without(&[name])), whole(&other)) {
                (Ok(()), Ok(())) => false,
                (Err(ArchError::MissingTensor(a)), Err(ArchError::BadShape(b))) if a.starts_with(&whose) && b.starts_with(&whose) => true,
                other => panic!("{name}: {other:?}"),
            }
        };
        names.iter().filter(|n| !refused(n)).cloned().collect()
    };
    let (a, b) = names.split_at(names.len() / 2);
    let unread = std::thread::scope(|sc| {
        let a = sc.spawn(|| unread(a));
        let b = unread(b);
        [a.join().unwrap(), b].concat()
    });
    assert_eq!(unread, never_read);
    assert!(names.len() > 60, "{}", names.len());

    // A tensor whose bytes are not those of its shape, which no rule of the reader looks at.
    let mut short = good.clone();
    let (d, b) = short.tensor("blk.2.attn.qk_norm");
    let takes = if recipe == RecipeId::INT4_FP8 { "RAW_BF16 [2, 32] takes 128" } else { "RAW_F32 [2, 32] takes 256" };
    (d.bytes, *b) = (100, b[..100].to_vec());
    let e = whole(&short).unwrap_err().to_string();
    assert!(e.contains(&format!("blk.2.attn.qk_norm: 100 bytes, {takes}")), "{e}");
    // Another model's artifact.
    let e = whole(&Parts { arch: ArchId::QWEN4_MOE, ..good.clone() }).unwrap_err().to_string();
    assert!(e.contains("tiny_qwen4, in an artifact of qwen4_moe"), "{e}");
    let e = whole(&Parts { arch: ArchId::TINY_DENSE, ..good.clone() }).unwrap_err().to_string();
    assert!(e.contains(&format!("not a Qwen4 MoE artifact (tiny_dense, recipe {})", recipe.name())), "{e}");
}

/// Overwrites a BF16 tensor of a checkpoint with what `f` makes of its values.
fn edit(checkpoint: &Path, name: &str, f: impl FnOnce(&mut [f32])) {
    let c = Checkpoint::open(checkpoint).unwrap();
    let (e, mut v) = (c.entry(name).unwrap(), c.read_f32(name).unwrap());
    f(&mut v);
    let bytes: Vec<u8> = v.iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect();
    assert_eq!((e.dtype.as_str(), e.len), ("BF16", bytes.len() as u64));
    std::fs::OpenOptions::new().write(true).open(&c.shards[e.shard].path).unwrap().write_all_at(&bytes, e.start).unwrap();
}

/// Runs a slot on over `ids` and answers greedily, up to a token that ends the model's turn or `n`
/// tokens.
fn answer(model: &Model, st: &mut State, table: &dyn NgramTable, ids: &[u32], n: usize) -> Vec<u32> {
    let mut streams = vec![];
    ids.iter().for_each(|&t| streams = model.step(st, t, table).unwrap());
    let mut said = vec![];
    while said.len() < n && !said.last().is_some_and(|t| model.config.eos.contains(t)) {
        let logits = model.logits(&streams);
        let best = (0..logits.len()).rev().max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap() as u32;
        said.push(best);
        streams = model.step(st, best, table).unwrap();
    }
    said
}

/// From a chat request to a text and on to the next turn, by what the artifact holds and nothing
/// else: an FP8 checkpoint in the shape of the release, with its `tokenizer.json`, is converted, verified and
/// mapped,
/// the request is rendered in the model's format with the artifact's tokenizer, the reference model
/// answers up to its end of turn, and the tokens are text again. The next turn goes back to where the
/// two prompts part, which a recurrent state and an index can only do from a checkpoint.
#[test]
fn a_chat_request_is_answered_in_text_and_the_next_turn_goes_on_from_it() {
    let dir = tempfile::tempdir().unwrap();
    let ck = fx::write_checkpoint(dir.path(), SEED, Form::Fp8).unwrap();
    let served = |name: &str| {
        let mut o = ConvertOptions::new(&ck, dir.path().join(name));
        (o.recipe, o.reproducible) = (RecipeId::FP8, true);
        let r = convert(&o).unwrap();
        verify(&r.output, Some(&VerifySources { checkpoint: Some(ck.clone()), w25: None })).unwrap();
        let store = MmapStore::open(&r.output, ResidencyPolicy::Auto).unwrap();
        let tokenizer = Tekken::from_store(&store).unwrap();
        assert_eq!(ChatFormat::of(&store), Some(ChatFormat::Qwen4));
        (store, tokenizer)
    };
    let render = |tokenizer: &Tekken, messages: &[Value]| {
        let request = Request::from_json(&json!({"messages": messages, "reasoning_effort": "low"}).to_string()).unwrap();
        ChatFormat::Qwen4.render(&request).unwrap().tokens(tokenizer).unwrap()
    };
    let mut messages = vec![json!({"role": "system", "content": "Answer in one line."}), json!({"role": "user", "content": "Which lists are linked?"})];

    let (store, t) = served("random.splug");
    let ids = render(&t, &messages);
    let (start, turn_end) = (t.special("<|im_start|>").unwrap(), t.special("<|im_end|>").unwrap());
    assert_eq!((turn_end, ids.iter().filter(|&&id| id == start).count()), (fx::TURN_END, 4), "effort, system, user, assistant");
    let a = Artifact::open(&store).unwrap();
    assert!(a.config.eos.contains(&turn_end) && a.config.eos.contains(&fx::EOS));
    let model = a.model().unwrap();
    let said = answer(&model, &mut model.start(), &a, &ids, 24);
    // Random weights end no turn.
    assert_eq!(said.len(), 24);
    assert!(!said.iter().any(|t| a.config.eos.contains(t)), "{said:?}");

    // A model that ends its turn where this one says its sixth new token, or a later one: the two rows
    // of the head change places.
    let end = (5..24).find(|&i| !said[..i].contains(&said[i]) && !t.is_special(said[i])).unwrap();
    edit(&ck, "lm_head.weight", |v| (0..fx::D).for_each(|i| v.swap(said[end] as usize * fx::D + i, turn_end as usize * fx::D + i)));
    let (store, t) = served("ends.splug");
    let a = Artifact::open(&store).unwrap();
    let model = a.model().unwrap();
    let mut st = model.start();
    // The assistant's header is where the next prompt may first differ.
    let header = ids.iter().rposition(|&id| id == start).unwrap();
    ids[..header].iter().for_each(|&id| drop(model.step(&mut st, id, &a).unwrap()));
    let kept = model.checkpoint(&st);
    let out = answer(&model, &mut st, &a, &ids[header..], 24);
    assert_eq!(out.split_last(), Some((&turn_end, &said[..end])));
    let mut decoder = t.decode_stream();
    let mut text: String = out.iter().map(|&id| decoder.push(id)).collect();
    text += &decoder.finish();
    let bytes: Vec<u8> = said[..end].iter().flat_map(|&id| t.token_bytes(id)).collect();
    assert_eq!(text, String::from_utf8_lossy(&bytes));
    eprintln!("a prompt of {} tokens, answered with {text:?}", ids.len());
    assert!(!text.is_empty() && !text.contains("<|"), "{text:?}");

    messages.extend([json!({"role": "assistant", "content": text}), json!({"role": "user", "content": "And which are not?"})]);
    let more = render(&t, &messages);
    assert!(more.len() > ids.len() && more[..=header] == ids[..=header] && header > 40, "{header} of {} tokens, then {}", ids.len(), more.len());
    model.rewind(&mut st, &kept);
    let resumed = answer(&model, &mut st, &a, &more[header..], 12);
    assert_eq!(resumed, answer(&model, &mut model.start(), &a, &more, 12), "resumed and cold");
}

/// Without a part of the model its scores move by hundreds of times what the comparison with
/// transformers allows: that comparison would have noticed.
#[test]
fn every_part_shows_in_the_logits() {
    let r = Reference::read();
    let dir = tempfile::tempdir().unwrap();
    let s = source(dir.path(), Form::Bf16);
    let without = |name: &str, edit: &dyn Fn(&mut Config), weights: &dyn Fn(&str, &mut Vec<f32>)| {
        let mut c = config(&s);
        edit(&mut c);
        let mut read = |name: &str| {
            let mut w = s.read(name).unwrap();
            weights(name, &mut w);
            Ok(w)
        };
        let model = Model::load(c, &mut read).unwrap();
        let logits: Vec<_> = run(&model, &r.tokens(), &FromFile(&s)).iter().map(|h| model.logits(h)).collect();
        let worst = r.ints("positions").iter().enumerate().map(|(i, &p)| r.worst(&logits[p], &r.0["logits"][i])).fold(0.0, f64::max);
        eprintln!("without {name}: {worst:.3}");
        assert!(worst > 0.05, "{name} barely shows: {worst}");
    };
    let same = |_: &str, _: &mut Vec<f32>| {};
    let whole = |_: &mut Config| {};
    without("the index's budget", &|c| c.attention.index.budget = 64, &same);
    without("the sigmoid of the recurrent gate", &|c| c.delta_net.gate = Gate::Silu, &same);
    without("the end of a text in n-grams", &|c| c.ngram.as_mut().unwrap().eos = fx::TURN_END, &same);
    without("one of three routes", &|c| c.moe.top_k = 2, &same);
    // A stream's gain is 2σ(0) = 1 and its weight σ(0) = ½ when their matrices are zero.
    without("gains per stream", &whole, &|n, w| {
        if n.ends_with("mix_in") && !n.starts_with("final") {
            w[fx::RANK * fx::BRANCHES * fx::D..].fill(0.0)
        }
    });
    without("weights per element", &whole, &|n, w| {
        if n.ends_with("mix_out") {
            w.fill(0.0)
        }
    });
    without("the n-gram convolution", &whole, &|n, w| {
        if n.ends_with("ngram.conv") {
            w.fill(0.0)
        }
    });
    without("the n-gram keys", &whole, &|n, w| {
        if n.ends_with("key_norm") {
            w.fill(0.0)
        }
    });
    without("the recurrent convolution", &whole, &|n, w| {
        if n.ends_with("delta_net.conv") {
            w.chunks_mut(4).for_each(|t| t[..3].fill(0.0))
        }
    });
    without("the gate of the shared expert", &whole, &|n, w| {
        if n.ends_with("shared_gate") {
            w.fill(0.0)
        }
    });
    let gate = (2 * fx::Q_HEADS + 2 * fx::KV_HEADS) * fx::HEAD_DIM - fx::Q_HEADS * fx::HEAD_DIM;
    without("the attention's gate", &whole, &|n, w| {
        if n.ends_with("sparse_attention.input") {
            w[gate * fx::D..].fill(0.0)
        }
    });
}

#[test]
fn a_selection_is_the_best_groups_and_the_unfinished_one() {
    let of = |scores: &[f32], seen: usize| Selection::best(scores, seen, 4, 8);
    let at = |s: &Selection| s.positions(4).collect::<Vec<_>>();
    // Nothing is complete yet: the tail is everything.
    assert_eq!(at(&of(&[], 3)), [0, 1, 2]);
    // The token that completes a group sees it as a group.
    assert_eq!(of(&[0.0], 4), Selection { groups: vec![0], tail: 4..4 });
    // Two of three groups fit the budget of 8 tokens; the tail comes on top of it.
    assert_eq!(at(&of(&[3.0, 1.0, 2.0], 15)), [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14]);
    // Equal scores go to the older group, zeros included, whatever the sign of the zero.
    assert_eq!(of(&[0.0, 0.0, 5.0, 0.0], 16).groups, [0, 2]);
    assert_eq!(of(&[1.0, 2.0, 2.0, 2.0], 16).groups, [1, 2]);
}

/// Until the budget binds, sparse attention is attention.
#[test]
fn a_context_within_the_budget_is_attended_to_whole() {
    let dir = tempfile::tempdir().unwrap();
    let s = source(dir.path(), Form::Bf16);
    let (model, _) = load(&s);
    let mut c = config(&s);
    c.attention.index.budget = 64;
    let unbounded = Model::load(c, &mut reader(&s)).unwrap();
    let (mut a, mut b) = (model.start(), unbounded.start());
    for (p, &t) in Reference::read().tokens().iter().enumerate() {
        let (x, y) = (model.step(&mut a, t, &FromFile(&s)).unwrap(), unbounded.step(&mut b, t, &FromFile(&s)).unwrap());
        // The fifth complete group is the first that four groups and a tail cannot hold.
        assert_eq!(x == y, p + 1 < fx::IDX_BUDGET + fx::IDX_GROUP, "position {p}");
        for b in &a.blocks {
            let BlockState::Sparse(b) = b else { continue };
            let n = b.selected.positions(fx::IDX_GROUP).count();
            assert_eq!(n, (p + 1).min(fx::IDX_BUDGET + (p + 1) % fx::IDX_GROUP), "position {p}");
        }
    }
}

/// A slot that ran ahead of what was accepted goes back, to any position: into the middle of a group
/// whose key was already made, too.
#[test]
fn a_slot_rewinds_to_a_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let s = source(dir.path(), Form::Bf16);
    let (model, _) = load(&s);
    let (tokens, table) = (Reference::read().tokens(), FromFile(&s));
    let want = run(&model, &tokens, &table);
    let mut st: State = model.start();
    let mut p = 0;
    while p < tokens.len() {
        let kept = model.checkpoint(&st);
        // Up to six tokens of another text, an end of text among them, then back.
        for i in 0..p % 7 {
            model.step(&mut st, if i == 3 { fx::EOS } else { 100 + i as u32 }, &table).unwrap();
        }
        model.rewind(&mut st, &kept);
        assert_eq!(model.step(&mut st, tokens[p], &table).unwrap(), want[p], "position {p}");
        p += 1;
    }
}

/// The seam of the n-gram table: the rows of a token are named before they are gathered, once each,
/// and a table that cannot deliver them stops the step.
#[test]
fn the_ngram_table_is_told_before_it_is_asked() {
    #[derive(Default)]
    struct Log(RefCell<Vec<(&'static str, Vec<u64>)>>, bool);
    impl NgramTable for Log {
        fn gather(&self, rows: &[u64], out: &mut [f32]) -> Result<(), ArchError> {
            self.0.borrow_mut().push(("gather", rows.to_vec()));
            out.fill(0.5);
            if self.1 {
                Err(ArchError::Unsupported("the table is gone".into()))
            } else {
                Ok(())
            }
        }
        fn prefetch(&self, rows: &[u64]) {
            self.0.borrow_mut().push(("prefetch", rows.to_vec()));
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let s = source(dir.path(), Form::Bf16);
    let (model, _) = load(&s);
    let log = Log::default();
    run(&model, &[17, 40, 99], &log);
    let log = log.0.into_inner();
    assert_eq!(log.len(), 6);
    for pair in log.chunks(2) {
        assert_eq!((pair[0].0, pair[1].0, &pair[0].1), ("prefetch", "gather", &pair[1].1));
        assert_eq!(pair[0].1.len(), fx::NGRAM_HEADS);
    }
    let gone = Log(RefCell::default(), true);
    assert!(model.step(&mut model.start(), 17, &gone).is_err());
    // A token outside the vocabulary has no rows to name.
    let gone = Log::default();
    assert!(model.step(&mut model.start(), u32::MAX, &gone).is_err() && gone.0.into_inner().is_empty());

    // The same rows from memory, in one piece.
    let all: Vec<u64> = (0..fx::NGRAM_ROWS as u64).collect();
    let memory = MemoryTable { dim: fx::NGRAM_EMBED / fx::NGRAM_HEADS, values: s.ngram_rows(&all).unwrap() };
    assert_eq!(run(&model, &[17, 40, 99], &memory), run(&model, &[17, 40, 99], &FromFile(&s)));
    assert!(memory.gather(&[fx::NGRAM_ROWS as u64], &mut [0.0; 16]).is_err());
}

/// The rows of an n-gram depend on its tokens and on nothing before them, and no n-gram reaches
/// across the end of a text.
#[test]
fn ngrams_stop_at_the_end_of_a_text() {
    let dir = tempfile::tempdir().unwrap();
    let hash = NgramHash::new(config(&source(dir.path(), Form::Bf16)).ngram.unwrap());
    let rows = |before: &[u32], token: u32| {
        let mut c = hash.start();
        before.iter().for_each(|&t| hash.push(&mut c, t));
        hash.rows(&c, token)
    };
    let (two, three) = (0..fx::NGRAM_HEADS / 2, fx::NGRAM_HEADS / 2..fx::NGRAM_HEADS);
    assert_eq!(rows(&[5, 6, 7], 8), rows(&[9, 6, 7], 8), "three tokens back is out of reach");
    assert_eq!(rows(&[6, 7], 8)[two.clone()], rows(&[5, 7], 8)[two.clone()]);
    assert_ne!(rows(&[6, 7], 8)[three.clone()], rows(&[5, 7], 8)[three]);
    // Every head hashes into rows of its own.
    let d = config(&source(dir.path(), Form::Bf16)).ngram.unwrap();
    for (h, r) in rows(&[6, 7], 8).into_iter().enumerate() {
        assert!((d.head_offsets[h]..d.head_offsets[h] + d.head_rows[h]).contains(&r));
    }
    let eos = fx::EOS;
    assert_eq!(rows(&[5, 6, eos], 8), rows(&[], 8), "a text starts as if nothing came before");
    assert_eq!(rows(&[5, eos, 7], 8), rows(&[7], 8));
    // The end itself still belongs to the text it ends.
    assert_eq!(rows(&[6, 7], eos)[two.clone()], rows(&[5, 7], eos)[two]);
    assert_ne!(rows(&[6, 7], eos), rows(&[], eos));
    // The end of a chat turn is a token like any other.
    assert_ne!(rows(&[5, 6, fx::TURN_END], 8), rows(&[], 8));
}

/// What a slot of the released model costs (ADR-014 §4): a token, and a position to go back to.
#[test]
fn what_a_slot_of_the_released_model_holds() {
    let all: Value = serde_json::from_str(include_str!("../../sparkplug-format/tests/data/qwen4_35b_a3b.json")).unwrap();
    let r = &all["Qwen/Qwen4-35B-A3B"];
    let bytes = |v: &Value| serde_json::to_vec(v).unwrap();
    let c = checkpoint::Config::read(&bytes(&r["config"]), Some(&bytes(&r["generation_config"]))).unwrap();
    let c = Config::from_params(&bytes(&c.to_canonical())).unwrap();
    // Ten blocks: K and V of two heads of 256, and a quarter of a key of 128.
    assert_eq!(c.token_bytes(), 10 * (2 * 2 * 256 * 2 + 64));
    let recurrent = 30 * (32 * 128 * 128 * 4 + 8192 * 3 * 2);
    assert_eq!(c.checkpoint_bytes(), recurrent + 10 * 3 * 128 * 2 + 9 * 8192 * 2 + 8);
    assert_eq!((c.token_bytes(), c.checkpoint_bytes()), (21_120, 64_544_264));
}
