use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::{fs, io};

use clap::Parser;
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::backend::{Backend, KernelCall, MemClass, SpkStepCtl, SPK_DSA_APPEND, SPK_HEAD_FULL, SPK_RN_TAP};
use sparkplug_core::engine::{emitted_tokens, Engine, EngineConfig, EngineParts, GenerateRequest, HeadConfig, KPolicy, RouterConfig};
use sparkplug_core::numerics::{bf16_to_f32, f32_slice, f32_to_bf16, f32_to_f16};
use sparkplug_core::testing::{AfterLaunch, CallFilter, DemandBackend, InterposedBackend, SharedBackend};
use sparkplug_core::weights::{TensorFormat, TensorRole};
use sparkplug_core::{ByteTokenizer, HostStatePool, PoolConfig, RecipeId, StatePool};
use sparkplug_eagle3::forward::{rms_norm, unit_rms_bf16};
use sparkplug_eagle3::{extract_top_k_logits, LogitDtype, TapRowSink, TapSequence, TapShardReader};
use sparkplug_format::fixture::parts::Parts;
use sparkplug_format::fixture::{self, D, VOCAB};
use sparkplug_format::MemStore;
use sparkplug_models::model_with_window;

use super::*;
use crate::cli::{BackendChoice, Cli, Command};
use crate::fail::{DEVICE_UNSUPPORTED, IO, USAGE};

fn parse(extra: &[&str]) -> std::result::Result<ExportTapsArgs, clap::Error> {
    let base = ["sparkplug", "export-taps", "--model", "model.splug", "--input", "input.jsonl", "--output", "out"];
    let Command::ExportTaps(args) = Cli::try_parse_from(base.iter().chain(extra))?.command else { unreachable!() };
    Ok(args)
}

#[test]
fn defaults_and_overrides() {
    let args = parse(&[]).unwrap();
    assert_eq!((args.top_k.get(), args.shard_tokens.get()), (64, 262144));
    assert_eq!(args.taps, [2, 20, 39]);
    assert_eq!(args.logit_dtype, LogitDtype::Bf16);
    assert!(!args.raw_taps && args.max_sequences.is_none());
    assert_eq!((args.engine.backend, args.engine.max_context), (BackendChoice::Auto, 131_072), "the engine is that of `run`");

    let args = parse(&["--top-k", "3", "--shard-tokens", "10", "--taps", "0,2,4", "--logit-dtype", "f16", "--raw-taps", "--max-sequences", "2"]).unwrap();
    assert_eq!((args.top_k.get(), args.shard_tokens.get()), (3, 10));
    assert_eq!(args.taps, [0, 2, 4]);
    assert_eq!(args.logit_dtype, LogitDtype::F16);
    assert!(args.raw_taps);
    assert_eq!(args.max_sequences.unwrap().get(), 2);

    let args = parse(&["--backend", "reference", "--max-context", "128", "--router-min-k", "3", "--no-router-pruning"]).unwrap();
    assert_eq!((args.engine.backend, args.engine.max_context, args.engine.router_min_k), (BackendChoice::Reference, 128, 3));
    assert!(args.engine.no_router_pruning);
}

#[test]
fn invalid_options_fail_during_parsing() {
    assert!(Cli::try_parse_from(["sparkplug", "export-taps"]).is_err());
    for flags in [
        ["--top-k", "0"],
        ["--shard-tokens", "0"],
        ["--max-sequences", "0"],
        ["--logit-dtype", "f32"],
        ["--taps", "2,20"],
        ["--taps", "1,2,3,4"],
        ["--taps", "a,2,3"],
        ["--taps", "2,2,3"],
        ["--taps", "3,2,4"],
        ["--taps", "1,2,65536"],
        ["--backend", "gpu"],
        ["--max-context", "0"],
        ["--streams-after", "0,2"],
        ["--streams-out", "streams"],
    ] {
        assert!(parse(&flags).is_err(), "{flags:?}");
    }
}

fn config(layers: [u16; 3], top_k: u32, raw: bool, logit_dtype: LogitDtype) -> TapConfig {
    TapConfig { layers, hidden_size: D as u32, top_k, vocab_size: VOCAB as u32, unit_rms: !raw, logit_dtype }
}

#[test]
fn jsonl_fields_types_bounds_and_tokenizer() {
    let mut teacher = Teacher { config: TapConfig { vocab_size: 256, ..config([1, 3, 5], 2, false, LogitDtype::Bf16) }, max_tokens: 3, tokenizer: None };
    for field in ["token_ids", "tokens"] {
        assert_eq!(teacher.parse(&format!(r#"{{"{field}":[0,1,255]}}"#)).unwrap(), [0, 1, 255]);
    }
    for bad in [
        "{",
        "null",
        "[]",
        "{}",
        r#"{"tokens":[]}"#,
        r#"{"tokens":[-1]}"#,
        r#"{"tokens":[256]}"#,
        r#"{"tokens":[1,2,3,4]}"#,
        r#"{"token_ids":[1.2]}"#,
        r#"{"tokens":[4294967296]}"#,
        r#"{"text":1}"#,
        r#"{"tokens":[1],"prompt":"a"}"#,
    ] {
        assert!(teacher.parse(bad).is_err(), "{bad}");
    }
    assert!(teacher.parse(r#"{"text":"a"}"#).unwrap_err().contains("no tokenizer"));
    let tok = ByteTokenizer::default();
    teacher.tokenizer = Some(&tok);
    for line in [r#"{"text":"hi"}"#, r#"{"prompt":"hi"}"#] {
        assert_eq!(teacher.parse(line).unwrap(), crate::chat::raw(&tok, "hi"));
    }
}

#[test]
fn the_input_is_read_to_its_last_sequence_or_to_the_most_that_are_asked_for() {
    let teacher = Teacher { config: config([0, 1, 2], 2, false, LogitDtype::Bf16), max_tokens: 3, tokenizer: None };
    let read = |text: &str, most| teacher.read(io::Cursor::new(text.to_string()), most).map_err(|f| (f.code, f.message));
    let text = "{\"tokens\":[1,2]}\n \n{\"token_ids\":[3]}\n{\"tokens\":[4,5]}\n{bad";
    assert_eq!(read(text, Some(3)).unwrap(), [(1, vec![1, 2]), (3, vec![3]), (4, vec![4, 5])], "a line is known by its number in the file");
    let (code, why) = read(text, None).unwrap_err();
    assert!(code == USAGE && why.starts_with("--input line 5: invalid JSON"), "{why}");
    assert_eq!(read("\n   \n", None).unwrap_err(), (USAGE, "--input has no sequences".into()));
    assert_eq!(read("{\"tokens\":[1,2,3,4]}", None).unwrap_err(), (USAGE, "--input line 1: expected 1 to 3 tokens, got 4".into()));
}

/// A trunk of five layers in three blocks, whose mixers and experts are random numbers, so that no row is as another
/// and a prefill is not a step: two recurrent mixers, an attention, a dense FFN and routed experts.
fn trunk() -> Vec<u8> {
    let mut params: serde_json::Value = serde_json::from_str(&fixture::params_json()).unwrap();
    params["hybrid_layer_pattern"] = "M-M*E".into();
    params["n_layers"] = 5.into();
    fixture::wide::artifact(&params, RecipeId::MXFP4, 7).unwrap()
}

/// The layers of [`trunk`]: every one of them.
const LAYERS: [u16; 3] = [0, 1, 2];

/// [`trunk`] with a 3-tap drafter, which reads the taps that an export is to write.
fn with_drafter(trunk: &[u8]) -> Vec<u8> {
    Parts::of(trunk).unwrap().with_three_taps(TensorFormat::Int4G32T16, LAYERS.map(u32::from)).seal().unwrap()
}

/// What an engine computes that nobody captures from, by the position of the row.
#[derive(Default)]
struct Seen {
    /// The three vectors that the 3-tap drafter reads of a row, as the trunk left them.
    taps: BTreeMap<usize, Vec<u16>>,
    /// The logits of the full head.
    logits: BTreeMap<usize, Vec<f32>>,
}

/// Writes down what the drafter of a lone request reads, and what its head says.
fn watch(seen: Arc<Mutex<Seen>>) -> AfterLaunch {
    let mut taps = Vec::<Vec<u8>>::new();
    Box::new(move |call: &KernelCall<'_>, be: &mut dyn Backend| {
        let mut read = |at, bytes: usize| {
            let mut out = vec![0; bytes];
            be.read(at, &mut out).unwrap();
            out
        };
        match call {
            KernelCall::ResidNorm(k) if k.ops == SPK_RN_TAP => taps.push(read(k.plain_in, k.rows as usize * D * 2)),
            // Behind the third tap the next rows appended are the drafter's own.
            KernelCall::DsaIndex(k) if k.ops & SPK_DSA_APPEND != 0 && taps.len() == 3 => {
                let start = k.start_position + if k.from_ctl != 0 { SpkStepCtl::from_bytes(&read(k.ctl, SpkStepCtl::BYTES)).position } else { 0 };
                for r in 0..k.rows as usize {
                    let row = taps.iter().flat_map(|t| t[r * D * 2..(r + 1) * D * 2].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])));
                    seen.lock().unwrap().taps.insert(start as usize + r, row.collect());
                }
                taps.clear();
            }
            KernelCall::HeadScreen(k) if k.ops & SPK_HEAD_FULL != 0 && k.shortlist == 0 => {
                let position = SpkStepCtl::from_bytes(&read(k.ctl, SpkStepCtl::BYTES)).position as usize;
                for r in 0..k.rows as usize {
                    seen.lock().unwrap().logits.insert(position + r, f32_slice(&read(k.logits + (r * VOCAB * 4) as u64, VOCAB * 4)));
                }
            }
            _ => {}
        }
    })
}

/// An engine for one request at a time on `backend`, which reads the weights where `store` has them.
fn engine_on(store: Arc<MemStore>, shared: &mut SharedBackend, backend: Box<dyn Backend>, k: u8, max_prefill_rows: u32) -> Engine {
    let arch = model_with_window(store.as_ref(), &RouterConfig::default(), WindowLimits::for_k(k.max(2)).unwrap()).unwrap();
    let pool = PoolConfig { slots: 1, capacity_tokens: 256, checkpoint_budget: 1 << 20, turn_keep: 8 };
    let pool = HostStatePool::new(arch.state_geometry(), pool, shared).unwrap();
    let head = HeadConfig { screen: false, ..Default::default() };
    // With a fixed K the drafter drafts behind every row, whatever becomes of its drafts.
    let cfg = EngineConfig { max_context: 256, default_k: k, k_policy: KPolicy::Fixed, head, max_prefill_rows, ..Default::default() };
    Engine::open(cfg, EngineParts { arch, weights: store, backend, pool: Box::new(pool) }).unwrap()
}

/// The text that an engine without a capture writes behind `prompt`, `n` tokens of it, and what it computed on the way.
fn watched(artifact: &[u8], prompt: &[u32], n: u32, k: u8, max_prefill_rows: u32) -> (Vec<u32>, Seen) {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let mut shared = SharedBackend::new();
    let backend = InterposedBackend::new(shared.clone()).after(watch(seen.clone()));
    let engine = engine_on(Arc::new(MemStore::from_bytes(artifact).unwrap()), &mut shared, Box::new(backend), k, max_prefill_rows);
    let request = GenerateRequest { ignore_eos: true, ..GenerateRequest::greedy(prompt.to_vec(), n) };
    let mut text = prompt.to_vec();
    text.extend(emitted_tokens(&engine.submit(request).unwrap().collect_blocking()));
    drop(engine);
    let seen = std::mem::take(&mut *seen.lock().unwrap());
    (text, seen)
}

/// A [`Trunk`] made by hand: the engine on a capture around the reference backend, with `fail_on` between the two.
fn trunk_by_hand(artifact: &[u8], probed: &[u8], fail_on: Option<CallFilter>) -> Trunk {
    let store = Arc::new(MemStore::from_bytes(artifact).unwrap());
    // The capture looks for the weights of `probed`, which are those of the engine unless a test says otherwise.
    let probed = if probed.as_ptr() == artifact.as_ptr() { store.clone() } else { Arc::new(MemStore::from_bytes(probed).unwrap()) };
    let mut shared = SharedBackend::new();
    let mut inner = InterposedBackend::new(shared.clone());
    if let Some(fail_on) = fail_on {
        inner = inner.fail_on(fail_on);
    }
    let (backend, taps) = trunk::tap(Box::new(inner), probed.as_ref(), LAYERS, None).unwrap();
    Trunk::new(Arc::new(engine_on(store, &mut shared, Box::new(backend), 2, 8192)), taps)
}

/// A place for one export: the model, the input and the flags.
struct Bench {
    dir: tempfile::TempDir,
    args: ExportTapsArgs,
}

impl Bench {
    fn new(artifact: &[u8], extra: &[&str]) -> Bench {
        let dir = tempfile::tempdir().unwrap();
        let mut args = parse(&[&["--taps", "0,1,2", "--top-k", "4", "--max-context", "256"], extra].concat()).unwrap();
        args.model = dir.path().join("model.splug");
        args.input = dir.path().join("input.jsonl");
        args.output = dir.path().join("out");
        fs::write(&args.model, artifact).unwrap();
        Bench { dir, args }
    }

    fn input(&self, sequences: &[&[u32]]) {
        let lines: Vec<String> = sequences.iter().map(|ids| serde_json::json!({"token_ids": ids}).to_string()).collect();
        fs::write(&self.args.input, lines.join("\n")).unwrap();
    }

    /// The export of `sequences`, read back: the header of each shard with its sequences.
    fn export(&self, sequences: &[&[u32]], pool: &PoolArgs) -> Vec<(TapShardHeader, Vec<TapSequence>)> {
        self.input(sequences);
        let written = export_with(&self.args, pool).unwrap_or_else(|f| panic!("{}: {}", f.code, f.message));
        let read = shards(&self.args.output);
        assert_eq!(written, read.iter().map(|(header, _)| *header).collect::<Vec<_>>(), "what the command says of its shards is what is in them");
        read
    }

    fn refused(&self) -> (u8, String) {
        let f = export_with(&self.args, &PoolArgs::single()).unwrap_err();
        (f.code, f.message)
    }
}

/// Every shard of `dir` in the order of its number, read to its end.
fn shards(dir: &Path) -> Vec<(TapShardHeader, Vec<TapSequence>)> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    files.sort();
    let named: Vec<String> = files.iter().map(|f| f.file_name().unwrap().to_str().unwrap().to_string()).collect();
    assert_eq!(named, (0..files.len()).map(|i| format!("shard_{i:06}.spk3taps")).collect::<Vec<_>>(), "nothing but shards, numbered from 0");
    files
        .iter()
        .map(|file| {
            let mut reader = TapShardReader::open(file).unwrap();
            let sequences: Vec<TapSequence> = std::iter::from_fn(|| reader.read_sequence().unwrap()).collect();
            assert_eq!(reader.header().num_sequences, sequences.len() as u64);
            assert_eq!(reader.header().total_tokens, sequences.iter().map(|s| s.token_ids.len() as u64).sum::<u64>());
            (*reader.header(), sequences)
        })
        .collect()
}

/// A pool whose prefill has passes of `rows` rows at most.
fn passes_of(rows: u32) -> PoolArgs {
    PoolArgs { max_prefill_rows: rows, ..PoolArgs::single() }
}

/// The export against an engine that nobody captures from. The trunk writes a text token by token, and its 3-tap
/// drafter reads the taps of every row on the way; the head says what follows each. A shard of that text has to hold
/// the same bits, whether the rows come from one prefill pass, from many, or from an artifact without that drafter.
#[test]
fn a_shard_holds_what_the_drafter_reads_and_what_the_head_says() {
    let plain = trunk();
    let grafted = with_drafter(&plain);
    let (text, seen) = watched(&grafted, &[1], 48, 1, 8192);
    assert_eq!((text.len(), text.iter().collect::<std::collections::BTreeSet<_>>().len() > 8), (49, true), "a text of many tokens: {text:?}");
    // The last token is read by nobody: the rows are those of the 48 before it.
    let rows = text.len() - 1;
    let missing = |of: &dyn Fn(usize) -> bool| (0..rows).filter(|&p| !of(p)).collect::<Vec<_>>();
    let (taps, logits) = (missing(&|p| seen.taps.contains_key(&p)), missing(&|p| seen.logits.contains_key(&p)));
    assert!(taps.is_empty() && logits.is_empty(), "the engine was watched at every row, but for the taps of {taps:?} and the logits of {logits:?}");
    let prefix = &text[..17];
    for (artifact, pool) in [(&plain, PoolArgs::single()), (&plain, passes_of(7)), (&grafted, passes_of(5))] {
        let bench = Bench::new(artifact, &["--raw-taps"]);
        let exported = bench.export(&[&text[..rows], prefix, &text[..1], prefix], &pool);
        let [(header, sequences)] = &exported[..] else { panic!("one shard, not {}", exported.len()) };
        assert_eq!(header.config, config(LAYERS, 4, true, LogitDtype::Bf16));
        assert_eq!((header.num_sequences, header.total_tokens), (4, rows as u64 + 17 + 1 + 17));
        for (sequence, ids) in sequences.iter().zip([&text[..rows], prefix, &text[..1], prefix]) {
            assert_eq!(sequence.token_ids, ids);
            for p in 0..ids.len() {
                assert!(sequence.taps[p * 3 * D..(p + 1) * 3 * D] == seen.taps[&p][..], "the taps of row {p} of {} rows", ids.len());
                let (top, logits) = extract_top_k_logits(&seen.logits[&p], 4, LogitDtype::Bf16);
                assert_eq!((&sequence.top_k_ids[p * 4..(p + 1) * 4], &sequence.top_k_logits[p * 4..(p + 1) * 4]), (&top[..], &logits[..]), "row {p}");
                // Row p predicts the token behind it, and the text is the one the model wrote.
                assert_eq!(sequence.top_k_ids[p * 4], text[p + 1], "row {p}");
            }
        }
    }
}

/// The three vectors of a row are three different ones, and the taps of a shard are in the order of their layers.
#[test]
fn the_taps_of_a_row_are_three_layers_in_their_order() {
    let plain = trunk();
    let (text, _) = watched(&plain, &[1], 12, 0, 8192);
    let all = Bench::new(&plain, &["--raw-taps"]).export(&[&text], &PoolArgs::single());
    let row = |p: usize, tap: usize| all[0].1[0].taps[(p * 3 + tap) * D..][..D].to_vec();
    for p in 0..text.len() {
        assert!(row(p, 0) != row(p, 1) && row(p, 1) != row(p, 2) && row(p, 0) != row(p, 2), "row {p}");
    }
    // More predictions than there are tokens are all of them, best first.
    let mut capped = Bench::new(&plain, &["--raw-taps"]);
    capped.args.top_k = 1024.try_into().unwrap();
    let capped = capped.export(&[&text], &PoolArgs::single());
    assert_eq!(capped[0].0.config.top_k, VOCAB as u32, "no more predictions than the vocabulary has tokens");
    assert_eq!(capped[0].1[0].taps, all[0].1[0].taps);
    let ids = &capped[0].1[0].top_k_ids[..VOCAB];
    assert_eq!(ids.iter().collect::<std::collections::BTreeSet<_>>().len(), VOCAB, "every token once");
    assert_eq!(ids[..4], all[0].1[0].top_k_ids[..4]);
}

/// `--on-demand-kv`: the slots of an export are what they are in `serve`, on the backend that the capture is around. The
/// memory plan of the start counts on that.
#[test]
fn a_capture_leaves_memory_on_demand_to_the_backend_inside() {
    const CHUNK: u64 = 4096;
    let store = MemStore::from_bytes(&trunk()).unwrap();
    let inner = DemandBackend::new(SharedBackend::new(), CHUNK, 64 << 20);
    let memory = inner.memory();
    let committed = |dev| memory.committed(dev).iter().map(|r| (r.start, r.end)).collect::<Vec<_>>();
    let (mut tapped, _) = trunk::tap(Box::new(inner), &store, LAYERS, None).unwrap();

    let arch = model_with_window(&store, &RouterConfig::default(), WindowLimits::V1).unwrap();
    let pool = PoolConfig { slots: 1, capacity_tokens: 256, checkpoint_budget: 1 << 20, turn_keep: 8 };
    let pool = HostStatePool::new(arch.state_geometry(), pool, &mut tapped).unwrap();
    assert_eq!((pool.stats().kv_bytes_committed, memory.stats().committed_bytes), (0, 0), "a start takes nothing for the slots");
    assert!(pool.stats().kv_bytes_reserved > 0 && memory.stats().reserved_bytes == pool.stats().kv_bytes_reserved);

    let buf = tapped.alloc_demand(4 * CHUNK, MemClass::State).unwrap();
    tapped.commit_range(buf, 0, 2 * CHUNK).unwrap();
    assert_eq!((tapped.demand_memory_stats().committed_bytes, committed(buf.dev)), (2 * CHUNK, vec![(0, 2 * CHUNK)]));
    tapped.write(buf.dev, &[7; 2 * CHUNK as usize]).unwrap();
    tapped.zero_range(buf, 1, CHUNK).unwrap();
    let mut held = [0; 2 * CHUNK as usize];
    tapped.read(buf.dev, &mut held).unwrap();
    assert!(held.iter().enumerate().all(|(i, &b)| b == if (1..=CHUNK as usize).contains(&i) { 0 } else { 7 }));
    tapped.release_range(buf, CHUNK, 3 * CHUNK).unwrap();
    assert_eq!(committed(buf.dev), [(0, CHUNK)]);
}

/// `--streams-after`: the three streams behind a layer, a row for each token in the order of the input, whatever the
/// passes of the prefill. Those behind the last layer, read with the gains of `streams.json` and normed, are the third
/// tap of the shard to the bit.
#[test]
fn the_streams_behind_the_last_layer_read_and_normed_are_the_third_tap() {
    let plain = trunk();
    let (text, _) = watched(&plain, &[1], 24, 0, 8192);
    let prefix = &text[..9];
    let rows = text.len() + prefix.len();
    let store = MemStore::from_bytes(&plain).unwrap();
    let bf16s = |bytes: &[u8]| bytes.chunks_exact(2).map(|b| bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect::<Vec<f32>>();
    let weight = bf16s(&store.tensor(TensorRole::FinalNorm, None).unwrap().host[..2 * D]);
    let eps = sparkplug_models::arch_from_store(&store, &Default::default()).unwrap().dims.eps;
    let mut first_run = None;
    for pool in [PoolArgs::single(), passes_of(7)] {
        let place = tempfile::tempdir().unwrap();
        let out = place.path().join("streams");
        let bench = Bench::new(&plain, &["--raw-taps", "--streams-after", "0,2", "--streams-out", out.to_str().unwrap()]);
        let exported = bench.export(&[&text, prefix], &pool);
        let described: serde_json::Value = serde_json::from_slice(&fs::read(out.join("streams.json")).unwrap()).unwrap();
        assert_eq!(
            (&described["d_model"], &described["layers"], &described["dtype"]),
            (&serde_json::json!(D), &serde_json::json!([0, 2]), &serde_json::json!("bf16"))
        );
        let gains: Vec<f32> = serde_json::from_value(described["readout_gains"].clone()).unwrap();
        let read = |layer: u16| bf16s(&fs::read(out.join(format!("streams_after_{layer:02}.bf16"))).unwrap());
        let (first, last) = (read(0), read(2));
        assert_eq!((first.len(), last.len()), (rows * 3 * D, rows * 3 * D), "three streams for every token of both sequences");
        assert!(first != last, "two layers, two files");
        let taps: Vec<u16> = exported[0].1.iter().flat_map(|s| s.taps.iter().copied()).collect();
        for p in 0..rows {
            let streams = &last[p * 3 * D..(p + 1) * 3 * D];
            let x: Vec<f32> = (0..D).map(|i| gains[0] * streams[i] + gains[1] * streams[D + i] + gains[2] * streams[2 * D + i]).collect();
            let fin: Vec<u16> = rms_norm(&x, &weight, eps).into_iter().map(f32_to_bf16).collect();
            assert!(fin[..] == taps[(p * 3 + 2) * D..(p * 3 + 3) * D], "row {p}");
        }
        // One pass or many: the same rows.
        assert_eq!(*first_run.get_or_insert((first.clone(), last.clone())), (first, last));
        // A second export does not write into the first.
        let (code, why) = bench.refused();
        assert!(code == IO && why.contains("already exists"), "{code}: {why}");
    }
}

/// What `--streams-after` cannot mean is said before any weights are read, and leaves no directory for shards behind.
#[test]
fn streams_of_layers_that_are_not_there_or_out_of_order_are_refused() {
    let plain = trunk();
    for layers in ["0,3", "2,0", "1,1"] {
        let place = tempfile::tempdir().unwrap();
        let bench = Bench::new(&plain, &["--streams-after", layers, "--streams-out", place.path().join("streams").to_str().unwrap()]);
        bench.input(&[&[1, 2, 3]]);
        let (code, why) = bench.refused();
        assert!(code == USAGE && why.contains("--streams-after takes strictly increasing trunk layers up to the final one (2)"), "{layers}: {code}: {why}");
        assert!(!bench.args.output.exists() && !place.path().join("streams").exists(), "{layers}");
    }
}

/// `--raw-taps` leaves out one thing, the norm, and `--logit-dtype` changes one, the rounding.
#[test]
fn unit_rms_and_the_logit_type_change_nothing_else() {
    let plain = trunk();
    let (text, seen) = watched(&plain, &[3], 20, 0, 8192);
    let text = &text[..20];
    let export = |flags: &[&str]| Bench::new(&plain, flags).export(&[text], &passes_of(6)).remove(0);
    let (raw_header, raw) = export(&["--raw-taps"]);
    let (unit_header, unit) = export(&[]);
    let (f16_header, f16) = export(&["--logit-dtype", "f16"]);
    assert_eq!((raw_header.config.unit_rms, unit_header.config.unit_rms, f16_header.config.unit_rms), (false, true, true));
    assert_eq!(
        (raw_header.config.logit_dtype, unit_header.config.logit_dtype, f16_header.config.logit_dtype),
        (LogitDtype::Bf16, LogitDtype::Bf16, LogitDtype::F16)
    );
    let (raw, unit, f16) = (&raw[0], &unit[0], &f16[0]);
    let eps = 1e-5;
    let normed: Vec<u16> =
        raw.taps.chunks(D).flat_map(|tap| unit_rms_bf16(&tap.iter().map(|&b| bf16_to_f32(b)).collect::<Vec<_>>(), eps)).map(f32_to_bf16).collect();
    assert!(unit.taps == normed && unit.taps != raw.taps, "u(x) of every tap, and of nothing else");
    assert!(unit.taps == f16.taps);
    assert_eq!((&unit.top_k_ids, &unit.top_k_logits), (&raw.top_k_ids, &raw.top_k_logits), "the teacher is the same");
    assert_eq!(f16.top_k_ids, raw.top_k_ids);
    for p in 0..text.len() {
        let best: Vec<f32> = raw.top_k_ids[p * 4..(p + 1) * 4].iter().map(|&id| seen.logits[&p][id as usize]).collect();
        assert_eq!(f16.top_k_logits[p * 4..(p + 1) * 4], best.iter().map(|&l| f32_to_f16(l)).collect::<Vec<_>>(), "row {p}");
        assert_eq!(raw.top_k_logits[p * 4..(p + 1) * 4], best.iter().map(|&l| f32_to_bf16(l)).collect::<Vec<_>>(), "row {p}");
    }
}

#[test]
fn shards_rotate_behind_whole_sequences_and_text_is_tokenised() {
    let plain = trunk();
    let (text, _) = watched(&plain, &[5], 30, 0, 8192);
    let bench = Bench::new(&plain, &["--shard-tokens", "10", "--raw-taps"]);
    let lengths = [4, 7, 3, 12, 1];
    let sequences: Vec<&[u32]> = lengths.iter().map(|&n| &text[..n]).collect();
    let exported = bench.export(&sequences, &PoolArgs::single());
    let shape: Vec<Vec<usize>> = exported.iter().map(|(_, sequences)| sequences.iter().map(|s| s.token_ids.len()).collect()).collect();
    assert_eq!(shape, [vec![4, 7], vec![3, 12], vec![1]], "a shard ends behind the sequence that fills it");
    // A sequence is the same in whatever shard, behind whatever others: the engine reads each from its first row.
    let whole = &exported[1].1[1];
    for (_, sequences) in &exported {
        for s in sequences {
            let n = s.token_ids.len();
            assert!(s.taps == whole.taps[..n * 3 * D] && s.top_k_ids == whole.top_k_ids[..n * 4] && s.top_k_logits == whole.top_k_logits[..n * 4], "{n} rows");
        }
    }

    // The same again is refused: no shard is replaced, and none is added to those of another export.
    let (code, why) = bench.refused();
    assert!(code == IO && why.contains("shard_000000.spk3taps already exists"), "{why}");
    assert_eq!(shards(&bench.args.output).len(), 3);

    let mut two = Bench::new(&plain, &["--max-sequences", "2"]);
    let tokenizer = Tekken::from_store(&MemStore::from_bytes(&plain).unwrap()).unwrap();
    fs::write(&two.args.input, "{\"text\":\"The quick brown fox\"}\n\n{\"prompt\":\"jumps\"}\n{\"tokens\":[1]}\n{bad").unwrap();
    let written = export_with(&two.args, &PoolArgs::single()).unwrap();
    assert_eq!(written.len(), 1);
    let read = shards(&two.args.output).remove(0).1;
    assert_eq!(read.iter().map(|s| &s.token_ids[..]).collect::<Vec<_>>(), ["The quick brown fox", "jumps"].map(|t| crate::chat::raw(&tokenizer, t)));
    // Without the limit the last line is read, and refused before anything is written.
    two.args.max_sequences = None;
    two.args.output = two.dir.path().join("all");
    let (code, why) = two.refused();
    assert!(code == USAGE && why.starts_with("--input line 5: invalid JSON"), "{why}");
    assert!(!two.args.output.exists());
}

#[test]
fn the_model_the_input_and_the_output_are_checked_before_any_weights() {
    let plain = trunk();
    let mut bench = Bench::new(&plain, &[]);
    bench.input(&[&[1, 2, 3]]);
    let untouched = |bench: &Bench| assert!(!bench.args.output.exists(), "nothing is made for an export that cannot be");

    fs::write(&bench.args.model, b"broken").unwrap();
    assert_eq!(bench.refused().0, INVALID_ARTIFACT);
    fs::write(&bench.args.model, &plain).unwrap();
    bench.args.taps = [0, 1, 3];
    assert_eq!(bench.refused(), (USAGE, "--taps must end at the final trunk layer (2)".into()));
    bench.args.taps = LAYERS;
    untouched(&bench);

    fs::write(&bench.args.input, "\n   \n").unwrap();
    assert_eq!(bench.refused(), (USAGE, "--input has no sequences".into()));
    fs::write(&bench.args.input, "{\"prompt\":\"hi\"}\n\n{bad").unwrap();
    let (code, why) = bench.refused();
    assert!(code == USAGE && why.starts_with("--input line 3: invalid JSON"), "{why}");
    fs::remove_file(&bench.args.input).unwrap();
    let (code, why) = bench.refused();
    assert!(code == IO && why.starts_with("--input ") && why.contains("No such file"), "{why}");
    untouched(&bench);

    // A context of 64 tokens has room for 63 and one of an answer.
    bench.args.engine.max_context = 64;
    let longest = [7; 63];
    bench.input(&[&longest, &[7; 64]]);
    assert_eq!(bench.refused(), (USAGE, "--input line 2: expected 1 to 63 tokens, got 64".into()));
    bench.input(&[&longest, &[512]]);
    assert_eq!(bench.refused(), (USAGE, "--input line 2: token ID 512 outside vocabulary of 512".into()));
    untouched(&bench);
    assert_eq!(bench.export(&[&longest], &PoolArgs::single())[0].1[0].token_ids.len(), 63, "and the longest that fits is read");

    bench.args.output = bench.dir.path().join("a-file");
    fs::write(&bench.args.output, "kept").unwrap();
    assert_eq!(bench.refused(), (USAGE, "--output must be a directory".into()));
    assert_eq!(fs::read_to_string(&bench.args.output).unwrap(), "kept");
    bench.args.output = bench.dir.path().join("taken");
    fs::create_dir(&bench.args.output).unwrap();
    fs::write(bench.args.output.join("shard_000007.spk3taps"), "kept").unwrap();
    let (code, why) = bench.refused();
    assert!(code == IO && why.ends_with("shard_000007.spk3taps already exists, and no shard is replaced"), "{why}");
    assert_eq!(fs::read_dir(&bench.args.output).unwrap().count(), 1);
}

/// The engine that the flags name is the one that is asked. One that this build or this machine does not have is said
/// to be that, with exit code 4, and leaves nothing behind.
#[test]
fn a_backend_that_is_not_there_is_named() {
    let plain = trunk();
    let mut bench = Bench::new(&plain, &["--backend", "reference", "--residency", "device"]);
    bench.input(&[&[1, 2, 3]]);
    let (code, why) = bench.refused();
    assert!(code == DEVICE_UNSUPPORTED && why.contains("residency Device needs the CUDA backend"), "{why}");
    assert!(!bench.args.output.exists());
    // Nor the files of the streams: the same command would find them there the next time, and refuse them.
    let streams = bench.dir.path().join("streams");
    (bench.args.streams_after, bench.args.streams_out) = (vec![0], Some(streams.clone()));
    assert_eq!(bench.refused().0, DEVICE_UNSUPPORTED);
    assert!(!streams.exists());
    // Of a directory that was there, only what this command has put into it.
    fs::create_dir(&streams).unwrap();
    fs::write(streams.join("mine"), "x").unwrap();
    assert_eq!(bench.refused().0, DEVICE_UNSUPPORTED);
    assert_eq!(fs::read_dir(&streams).unwrap().map(|f| f.unwrap().file_name()).collect::<Vec<_>>(), ["mine"]);
    fs::write(streams.join("streams_after_00.bf16"), "of another").unwrap();
    assert_eq!(bench.refused().0, IO);
    assert_eq!(fs::read_dir(&streams).unwrap().count(), 2, "and no streams.json");
    (bench.args.streams_after, bench.args.streams_out) = (vec![], None);
    bench.args.engine.residency = crate::cli::Residency::Auto;
    if !sparkplug_cuda::compiled_with_cuda() {
        for (backend, says) in [(BackendChoice::Cuda, "the CUDA backend is not available"), (BackendChoice::Shadow, "needs a build with --features cuda")] {
            bench.args.engine.backend = backend;
            let (code, why) = bench.refused();
            assert!(code == DEVICE_UNSUPPORTED && why.contains(says), "{why}");
            assert!(!bench.args.output.exists());
        }
    }
    // The fixture runs on the reference backend, which `auto` knows.
    for backend in [BackendChoice::Auto, BackendChoice::Reference] {
        bench.args.engine.backend = backend;
        bench.args.output = bench.dir.path().join(format!("{backend:?}"));
        assert_eq!(bench.export(&[&[1, 2, 3]], &PoolArgs::single()).len(), 1);
    }
}

/// An engine on the capture is the engine: it has the same limits and writes the same text, with drafts or without.
#[test]
fn the_engine_does_not_notice_the_capture() {
    let grafted = with_drafter(&trunk());
    let (text, _) = watched(&grafted, &[9, 8, 7], 24, 2, 8192);
    let trunk = trunk_by_hand(&grafted, &grafted, None);
    assert_eq!((trunk.engine.info().max_k, trunk.engine.info().max_context), (2, 256));
    for k in [None, Some(0), Some(2)] {
        let request = GenerateRequest { ignore_eos: true, k, ..GenerateRequest::greedy(vec![9, 8, 7], 24) };
        let events = trunk.engine.submit(request).unwrap().collect_blocking();
        assert_eq!(emitted_tokens(&events), text[3..], "K = {k:?}");
    }
    let stats = trunk.engine.stats();
    assert_eq!(stats.step_graphs, 0, "it runs launch by launch: the capture has to see each");
    assert!(trunk.engine.telemetry().mtp_drafted(0) > 0, "and its drafter drafts: {stats:?}");
}

/// A capture that fails ends the export at its sequence. What was finished before it stays, whole.
#[test]
fn a_capture_that_fails_ends_the_export_with_its_line_and_keeps_what_is_finished() {
    let plain = trunk();
    let (text, _) = watched(&plain, &[2], 20, 0, 8192);
    let mut bench = Bench::new(&plain, &["--shard-tokens", "8", "--raw-taps"]);
    bench.args.output = bench.dir.path().join("out");
    let sequences = vec![(1, text[..9].to_vec()), (4, text[..5].to_vec()), (6, text[..7].to_vec())];
    let layout = config(LAYERS, 4, true, LogitDtype::Bf16);

    // The device gives up in the third trunk pass of the second sequence's engine: the first has a prefill and a step.
    let mut passes = 0;
    let fail_on: CallFilter = Box::new(move |call| {
        passes += matches!(call, KernelCall::EmbedGather(a) if a.streams != 0) as u32;
        passes == 3
    });
    let mut trunk = trunk_by_hand(&plain, &plain, Some(fail_on));
    let f = export(&bench.args, sequences.clone(), layout, 1e-5, &mut trunk, &mut || None).unwrap_err();
    assert!(f.code == DEVICE_FAULT && f.message.starts_with("prefill at line 4: ") && f.message.contains("injected fault"), "{}", f.message);
    let kept = shards(&bench.args.output);
    assert_eq!(kept.iter().map(|(header, _)| (header.num_sequences, header.total_tokens)).collect::<Vec<_>>(), [(1, 9)]);
    // An engine that has had a fault takes no more requests, and the export says so instead of waiting.
    let f = capture_sequence(&mut trunk, vec![1, 2], layout, 1e-5).unwrap_err();
    assert!(f.to_string().contains("stopped"), "{f}");

    // A capture that looks for other weights than the engine reads finds no row, and says that.
    bench.args.output = bench.dir.path().join("other");
    let mut blind = trunk_by_hand(&plain, &plain.clone(), None);
    let f = export(&bench.args, sequences.clone(), layout, 1e-5, &mut blind, &mut || None).unwrap_err();
    assert_eq!((f.code, f.message.as_str()), (DEVICE_FAULT, "prefill at line 1: the engine read 0 of 9 rows"));
    assert!(!bench.args.output.exists(), "no shard is begun for a sequence that was not captured");

    // Asked for other layers than it captures, it refuses; and a sound one goes on to the end.
    let mut sound = trunk_by_hand(&plain, &plain, None);
    let f = capture_sequence(&mut sound, vec![1, 2], TapConfig { layers: [0, 1, 3], ..layout }, 1e-5).unwrap_err();
    assert!(f.to_string().contains("not of [0, 1, 3]"), "{f}");
    let written = export(&bench.args, sequences, layout, 1e-5, &mut sound, &mut || None).unwrap();
    assert_eq!(written.iter().map(|h| (h.num_sequences, h.total_tokens)).collect::<Vec<_>>(), [(1, 9), (2, 12)]);
}

struct Mock;

impl TapPrefillProvider for Mock {
    fn prefill(&mut self, tokens: &[u32], layers: [u16; 3], emit: &mut TapRowSink<'_>) -> io::Result<()> {
        assert_eq!(layers, [1, 3, 5]);
        let taps: Vec<_> = [2.0, -3.0, 4.0].into_iter().flat_map(|x| vec![f32_to_bf16(x); D]).collect();
        for &id in tokens {
            let mut scores = vec![-5.0; VOCAB];
            scores[id as usize] = 2.5;
            emit(&taps, &scores)?;
        }
        Ok(())
    }
}

/// The writer alone, with rows that are known: what a provider emits is what a shard holds.
#[test]
fn every_row_of_a_provider_is_written() {
    let dir = tempfile::tempdir().unwrap();
    let mut args = parse(&["--shard-tokens", "3"]).unwrap();
    let sequences = vec![(1, vec![1, 2]), (3, vec![3]), (4, vec![4, 5])];
    for raw in [false, true] {
        args.output = dir.path().join(if raw { "raw" } else { "normalized" });
        let shards =
            export(&args, sequences.clone(), TapConfig { layers: [1, 3, 5], ..config(LAYERS, 2, raw, LogitDtype::F16) }, 1e-5, &mut Mock, &mut || None)
                .unwrap();
        assert_eq!(shards.len(), 2);
        let vectors = if raw { [2.0, -3.0, 4.0] } else { [1.0, -1.0, 1.0] };
        let row: Vec<_> = vectors.into_iter().flat_map(|v| vec![f32_to_bf16(v); D]).collect();
        for (i, records) in [vec![vec![1, 2], vec![3]], vec![vec![4, 5]]].into_iter().enumerate() {
            let mut reader = TapShardReader::open(args.output.join(format!("shard_{i:06}.spk3taps"))).unwrap();
            assert_eq!(reader.header(), &shards[i]);
            assert_eq!(reader.header().config.unit_rms, !raw);
            assert_eq!(reader.header().config.logit_dtype, LogitDtype::F16);
            for ids in records {
                let seq = reader.read_sequence().unwrap().unwrap();
                assert_eq!(seq.token_ids, ids);
                assert_eq!(seq.taps, row.repeat(ids.len()));
                assert_eq!(seq.top_k_ids, ids.iter().flat_map(|&id| [id, 0]).collect::<Vec<_>>());
                assert_eq!(seq.top_k_logits, [2.5, -5.0].map(f32_to_f16).repeat(ids.len()));
            }
            assert!(reader.read_sequence().unwrap().is_none());
        }
    }
}

/// `--backend shadow` counts a launch that is out of tolerance and goes on with the device's result. An export that
/// did not ask wrote that result into a shard and ended with 0: the run that was to say whether the device captures
/// what the reference computes said nothing.
#[test]
fn a_shadow_comparison_out_of_tolerance_ends_the_export_before_its_sequence_is_written() {
    let dir = tempfile::tempdir().unwrap();
    let mut args = parse(&["--shard-tokens", "2"]).unwrap();
    let sequences = vec![(1, vec![1, 2]), (3, vec![3]), (4, vec![4, 5])];
    let layout = TapConfig { layers: [1, 3, 5], ..config(LAYERS, 2, true, LogitDtype::F16) };
    let kept = |dir: &Path| shards(dir).iter().map(|(header, seqs)| (header.num_sequences, seqs[0].token_ids.clone())).collect::<Vec<_>>();
    let sound = Parity { launches: 40, table: "fam   output\n".into(), ..Default::default() };
    assert!(sound.held().is_ok());

    // The second sequence has a launch out of tolerance. The first, which had none, is the only one in a shard.
    args.output = dir.path().join("failed");
    let mut asked = 0;
    let mut report = || {
        asked += 1;
        let failures = if asked < 2 { vec![] } else { vec!["K13 logits: rel 3.1e-2 > 2.0e-3".to_string(), "K02 out_a: 2 BF16 steps".to_string()] };
        Some(Parity { failed: failures.len() as u64, failures, ..sound.clone() })
    };
    let f = export(&args, sequences.clone(), layout, 1e-5, &mut Mock, &mut report).unwrap_err();
    assert_eq!(f.code, DEVICE_FAULT);
    assert_eq!(f.message, "prefill at line 3: kernel parity: 2 comparisons out of tolerance, the first: K13 logits: rel 3.1e-2 > 2.0e-3");
    assert_eq!(asked, 2, "the third sequence is not read");
    assert_eq!(kept(&args.output), [(1, vec![1, 2])]);

    // A family that the device does not run has the reference backend's results, which are no capture of the device.
    args.output = dir.path().join("reference");
    let lacking = Parity { reference_only: vec!["K07", "K12"], ..sound.clone() };
    let f = export(&args, sequences.clone(), layout, 1e-5, &mut Mock, &mut || Some(lacking.clone())).unwrap_err();
    assert_eq!(
        (f.code, f.message.as_str()),
        (DEVICE_FAULT, "prefill at line 1: kernel parity: the device does not run K07, K12, so these are no taps of the device")
    );
    assert!(!args.output.exists(), "and nothing of it is written");

    // Comparisons that all held change nothing, and a backend that compares nothing is not asked for more.
    args.output = dir.path().join("held");
    let written = export(&args, sequences.clone(), layout, 1e-5, &mut Mock, &mut || Some(sound.clone())).unwrap();
    assert_eq!(written.iter().map(|h| (h.num_sequences, h.total_tokens)).collect::<Vec<_>>(), [(1, 2), (2, 3)]);
    assert_eq!(compared(&None), None);
}
