//! Qwen4 MoE's program in an engine that serves one request at a time or four, against the reference
//! model bit for bit, with FP32 rows and with a device's: the scores every token is chosen from, and what
//! each slot holds when its request ends (`common/qwen4.rs`).
//!
//! `tests/qwen4_program.rs` holds one slot to the reference, `tests/qwen4_state.rs` what a slot goes
//! through from one request to the next.
mod common;

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use common::fixed;
use common::qwen4::{text, Reference, BOTH, SEED};
use common::slots::{Done, Moment, Options};
use serde_json::json;
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::backend_v3::Elem;
use sparkplug_core::engine::{GenerateRequest, HostDrafter, HostDrafterFactory};
use sparkplug_core::ids::{RecipeId, TokenId};
use sparkplug_core::sampler::SamplingParams;
use sparkplug_format::fixture::wide;
use sparkplug_format::MemStore;

/// The tokens a slot holds here.
const CAPACITY: usize = 192;

fn options(max_prefill_rows: u32, concurrency: u32) -> Options {
    Options { concurrency, max_prefill_rows, capacity: CAPACITY as u32, ..Default::default() }
}

fn check_all(model: &Reference, what: &str, requests: &[GenerateRequest], done: &[Done]) {
    assert_eq!(requests.len(), done.len());
    for (i, (r, d)) in requests.iter().zip(done).enumerate() {
        model.check(&format!("{what}, request {i}"), r, d, CAPACITY);
    }
}

/// Requests of `(prompt, answer)` lengths, each about a text of its own.
fn requests(lengths: &[(usize, u32)]) -> Vec<GenerateRequest> {
    lengths.iter().zip(0..).map(|(&(prompt, answer), seed)| fixed(&text(seed, prompt), answer)).collect()
}

/// Four requests at a time, and the same ones one after another. Their prompts and answers are of all
/// lengths, so slots leave the batch while others go on.
#[test]
fn one_request_at_a_time_or_four_is_the_reference() {
    let requests = requests(&[(3, 70), (17, 50), (70, 30), (130, 12)]);
    for e in BOTH {
        let model = Reference::stock(e);
        for at_a_time in [1, 4] {
            let s = model.slots(options(512, at_a_time));
            let done = s.run_all(requests.clone());
            check_all(model, &format!("{at_a_time} at a time"), &requests, &done);
            assert_eq!(s.engine.stats().max_active, at_a_time);
            assert!(done.iter().all(|d| d.batch() == at_a_time), "{:?}", done.iter().map(Done::batch).collect::<Vec<_>>());
        }
    }
}

/// So it is as wide as the released model, in two blocks with one mixer each and with an index whose
/// budget a prompt of twelve tokens fills. (With a device's rows; `tests/qwen4_program.rs` runs one slot
/// with both.)
#[test]
fn at_the_released_widths_four_requests_are_the_reference_too() {
    let mut params = wide::qwen4();
    params["sparse_attention"]["index"]["budget"] = json!(8);
    let store = Arc::new(MemStore::from_bytes(&wide::artifact(&params, RecipeId::FP8, SEED).unwrap()).unwrap());
    let requests = requests(&[(1, 4), (3, 2), (12, 3), (2, 1)]);
    let model = Reference::of(store, Elem::Bf16);
    let s = model.slots(options(5, 4));
    let done = s.run_all(requests.clone());
    check_all(&model, "as wide as the released model", &requests, &done);
    assert_eq!(s.engine.stats().max_active, 4);
}

/// Prompts are read in passes of ten tokens, which begin anywhere in a group of the index, and between two
/// passes every slot that decodes takes a step. Three requests join the first at moments of its answer.
#[test]
fn prompts_are_read_in_passes_beside_slots_that_decode() {
    let requests = requests(&[(12, 80), (133, 20), (9, 50), (75, 30)]);
    for e in BOTH {
        let model = Reference::stock(e);
        let s = model.slots(options(10, 4));
        let held = [15, 18, 22].map(|n| s.hold(move |m| m == Moment::Commits(0, n)));
        let mut running = vec![s.submit(requests[0].clone())];
        for (held, r) in held.into_iter().zip(&requests[1..]) {
            held.wait();
            running.push(s.submit(r.clone()));
        }
        let done: Vec<Done> = running.into_iter().map(|r| s.finish(r)).collect();
        check_all(model, "in passes", &requests, &done);

        let commits = s.commits();
        let passes: Vec<usize> = (0..commits.len()).filter(|&i| commits[i].0 == 1 && commits[i].1 <= 133).collect();
        let ends: Vec<_> = passes.iter().map(|&i| commits[i].1).collect();
        assert!(ends[..13] == [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130] && ends.ends_with(&[133]), "{ends:?}");
        for between in passes.windows(2) {
            assert!(commits[between[0]..between[1]].iter().any(|c| c.0 == 0), "between two passes the first request takes a step: {commits:?}");
        }
    }
}

/// Drafts the answers it knows, one to three tokens at a time, but that every fifth token is wrong.
struct Drafts {
    /// Whole texts, by their prompts.
    texts: Arc<HashMap<Vec<TokenId>, Vec<TokenId>>>,
    text: Vec<TokenId>,
    at: usize,
    /// How many windows had so many drafts, and how many drafts were accepted.
    windows: Arc<[AtomicUsize; 4]>,
    accepted: Arc<AtomicUsize>,
}

impl HostDrafter for Drafts {
    fn begin(&mut self, prompt: &[TokenId]) {
        (self.text, self.at) = (self.texts[prompt].clone(), prompt.len());
    }
    fn extend(&mut self, emitted: &[TokenId]) {
        self.at += emitted.len();
    }
    fn propose(&mut self, out: &mut [TokenId]) -> usize {
        let n = out.len().min(1 + self.at % 3).min(self.text.len() - self.at);
        for (o, at) in out[..n].iter_mut().zip(self.at..) {
            *o = if at % 5 == 0 { (self.text[at] + 1) % 480 } else { self.text[at] };
        }
        self.windows[n].fetch_add(1, Ordering::SeqCst);
        n
    }
    fn observe(&mut self, _drafted: usize, accepted: usize, _refused: bool) {
        self.accepted.fetch_add(accepted, Ordering::SeqCst);
    }
}

/// Windows of up to three drafts in a ring of five entries, for as many requests at a time as the engine drafts
/// for: one or two here. Whatever is refused of a window, in whichever slot, no state remembers it.
#[test]
fn windows_of_drafts_are_the_reference_in_every_batch() {
    let requests = requests(&[(20, 90), (66, 40), (9, 25), (31, 70)]);
    for e in BOTH {
        let model = Reference::stock(e);
        let whole = |r: &GenerateRequest| (r.prompt.clone(), [r.prompt.as_slice(), &model.greedy(&r.prompt, r.max_new_tokens as usize)].concat());
        let texts = Arc::new(requests.iter().map(whole).collect::<HashMap<_, _>>());
        let (windows, accepted) = (Arc::new([const { AtomicUsize::new(0) }; 4]), Arc::new(AtomicUsize::new(0)));
        let (seen, count) = (windows.clone(), accepted.clone());
        let host: HostDrafterFactory =
            Arc::new(move || Box::new(Drafts { texts: texts.clone(), text: vec![], at: 0, windows: seen.clone(), accepted: count.clone() }));
        let s = model.slots_with_window(WindowLimits::for_k(3).unwrap(), Options { host: Some(host), ..options(512, 4) });
        let asked: Vec<GenerateRequest> = requests.iter().map(|r| GenerateRequest { k: Some(3), ..r.clone() }).collect();
        let done = s.run_all(asked.clone());
        check_all(model, "in windows", &asked, &done);
        let (windows, accepted) = (windows.each_ref().map(|w| w.load(Ordering::SeqCst)), accepted.load(Ordering::SeqCst));
        let steps: Vec<u32> = done.iter().map(|d| d.steps()).collect();
        eprintln!("{e:?}: {steps:?} steps for answers of 90, 40, 25 and 70 tokens; windows with 1, 2 and 3 drafts: {:?}, {accepted} accepted", &windows[1..]);
        assert!(windows[1..].iter().all(|&n| n >= 8) && accepted >= 40, "{windows:?}, {accepted} accepted");
    }
}

/// A greedy request, one whose tokens K14 draws, and two that want logprobs, for which the host chooses:
/// greedily for one, and hotter than K14 draws for the other.
#[test]
fn each_request_of_a_batch_is_sampled_as_it_asks() {
    let mut requests = requests(&[(30, 40), (12, 40), (60, 40), (8, 40)]);
    let drawn = SamplingParams { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.01, seed: 5, ..Default::default() };
    requests[1].sampling = drawn.clone();
    requests[2].logprobs = Some(255);
    requests[3].sampling = SamplingParams { temperature: 1.3, seed: 6, ..drawn };
    requests[3].logprobs = Some(4);
    let model = Reference::stock(Elem::Bf16);
    let s = model.slots(options(512, 4));
    let done = s.run_all(requests.clone());
    check_all(model, "sampled", &requests, &done);
    assert!(done.iter().all(|d| d.batch() == 4));
    let other = |i: usize| model.greedy(&requests[i].prompt, 40) != done[i].tokens;
    assert!(other(1) && other(3) && !other(0) && !other(2), "draws are not all the best token");
}
