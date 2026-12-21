//! The CPU reference of Qwen4 MoE's text model against transformers' own, run on the same checkpoint
//! (`tests/data/qwen4_moe_ref.py`), and the rules a kernel or a runtime will have to keep.
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::path::Path;

use serde_json::{json, Value};
use sparkplug_core::error::ArchError;
use sparkplug_format::convert::qwen4::{self as checkpoint, inventory, Form, Part, Source};
use sparkplug_format::fixture::qwen4 as fx;
use sparkplug_models::qwen4::{BlockState, Config, DraftLayer, Gate, MemoryTable, Model, NgramHash, NgramTable, Selection, State};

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
