//! What a slot of Qwen4 MoE's program goes through from one request to the next: another text, the next
//! turn of the same one, a copy into another slot, a way back, an end before the end.
//!
//! A token overwrites most of the model's state: the matrices and the convolution windows of the
//! DeltaNets, the unfinished groups of the indexes, the n-gram layer's window and the tokens before the
//! next one. So a slot goes on only from where a checkpoint of all that was kept: at the least, the last
//! position of a grid of 64 tokens that its request had read. The KV rows and the keys of whole groups are
//! added to, and what is behind a slot's position in them is another text's.
//!
//! Every request is held to the reference model bit for bit, which reads its whole text from the start
//! and knows nothing of slots: the scores, the rows, the keys, the recurrent state at the end, and each
//! checkpoint that is kept (`common/qwen4.rs`).
mod common;

use common::fixed;
use common::qwen4::{text, Reference, BOTH};
use common::slots::{Done, Moment, Options};
use sparkplug_core::backend_v3::Elem;
use sparkplug_core::engine::{finish_reason, FinishReason, GenerateRequest};
use sparkplug_core::ids::{Position, TokenId};
use sparkplug_core::{CachePolicy, StatePool};

/// The tokens a slot holds here.
const CAPACITY: usize = 256;

fn options(max_prefill_rows: u32) -> Options {
    Options { max_prefill_rows, capacity: CAPACITY as u32, ..Default::default() }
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

/// The last position of the grid within `n` tokens.
fn on_grid(n: usize) -> Position {
    n as Position / 64 * 64
}

/// The positions that are kept of a request's text.
fn kept(d: &Done) -> Vec<Position> {
    d.seen.checkpoints.iter().map(|c| c.0).collect()
}

fn restored(done: &[Done]) -> Vec<Position> {
    done.iter().map(|d| d.seen.restored).collect()
}

/// A prompt that goes on from an answer with `n` tokens more.
fn next(r: &GenerateRequest, d: &Done, seed: u32, n: usize) -> Vec<TokenId> {
    [r.prompt.as_slice(), &d.tokens, &text(seed, n)].concat()
}

/// Ten requests in four slots. Whoever gets a slot finds the state of another text in it, most of them of
/// a longer one than its own, and starts from nothing. One text fills its slot to the end, and some end
/// with a stop token.
#[test]
fn a_slot_starts_a_new_text_from_nothing() {
    let mut requests = requests(&[(150, 150), (60, 8), (70, 30), (90, 3), (7, 25), (3, 44), (33, 40), (1, 20), (40, 40), (2, 31)]);
    for i in [2, 6, 8] {
        let answer = Reference::stock(Elem::Bf16).greedy(&requests[i].prompt, 12);
        requests[i].stop_token_ids.push(answer[5 + i % 5]);
    }
    let model = Reference::stock(Elem::Bf16);
    let s = model.slots(options(512));
    let done = s.run_all(requests.clone());
    check_all(model, "ten in four slots", &requests, &done);
    assert_eq!(done[0].seen.history.len(), CAPACITY);
    assert_eq!(done.iter().filter(|d| finish_reason(&d.events) == Some(FinishReason::Stop)).count(), 3);
    assert_eq!((restored(&done), s.pool.stats().cold), (vec![0; 10], 10));
    let shorter = (4..10).filter(|&i| done[..i].iter().any(|d| d.seen.slot == done[i].seen.slot && d.seen.history.len() > done[i].seen.history.len()));
    assert!(shorter.count() >= 4, "{:?}", done.iter().map(|d| (d.seen.slot, d.seen.history.len())).collect::<Vec<_>>());
}

/// Four conversations of four turns, side by side. Each turn goes on in its own slot from the last position
/// that is kept of the turn before, whether that lay in its prompt or its answer.
#[test]
fn the_next_turn_goes_on_from_the_last_checkpoint() {
    for e in BOTH {
        let model = Reference::stock(e);
        let s = model.slots(options(512));
        let mut asked = requests(&[(40, 30), (63, 20), (5, 64), (90, 7)]);
        let mut said = s.run_all(asked.clone());
        check_all(model, "the first turn", &asked, &said);
        for turn in 1..4 {
            let more = |(i, (r, d)): (usize, (&GenerateRequest, &Done))| fixed(&next(r, d, 10 * turn + i as u32, 9 + 5 * i), 25);
            let then: Vec<GenerateRequest> = asked.iter().zip(&said).enumerate().map(more).collect();
            let answers = s.run_all(then.clone());
            check_all(model, &format!("turn {}", turn + 1), &then, &answers);
            for (before, after) in said.iter().zip(&answers) {
                assert!(before.seen.kept() >= on_grid(before.seen.history.len()));
                assert_eq!((after.seen.slot, after.seen.restored), (before.seen.slot, before.seen.kept()));
            }
            (asked, said) = (then, answers);
        }
        let stats = s.pool.stats();
        assert_eq!((stats.cold, stats.in_place, stats.forks), (4, 12, 0));
    }
}

/// What a busy slot has read of a text is copied out of it for another request, up to the last checkpoint
/// within what the two have in common: the rows, the keys and the recurrent state. The slot answers on, and
/// each copy goes its own way.
#[test]
fn a_text_is_copied_out_of_a_busy_slot() {
    let system = text(20, 140);
    let ask = |seed: u32, n: usize, answer: u32| fixed(&[system.as_slice(), &text(seed, n)].concat(), answer);
    let requests = [ask(21, 8, 70), ask(22, 5, 60), ask(23, 30, 20), ask(24, 1, 9)];
    for e in BOTH {
        let model = Reference::stock(e);
        let s = model.slots(options(32));
        let held = s.hold(|m| m == Moment::Commits(0, 160));
        let mut running = vec![s.submit(requests[0].clone())];
        held.wait();
        running.extend(requests[1..].iter().map(|r| s.submit(r.clone())));
        drop(held);
        let done: Vec<Done> = running.into_iter().map(|r| s.finish(r)).collect();
        check_all(model, "after one system prompt", &requests, &done);
        assert_eq!((restored(&done), s.pool.stats().forks), (vec![0, 128, 128, 128], 3));
        assert!(done.iter().all(|d| d.batch() == 4 && d.seen.kept() >= on_grid(d.seen.history.len())));

        let then: Vec<GenerateRequest> = requests.iter().zip(&done).map(|(r, d)| fixed(&next(r, d, 30, 11), 14)).collect();
        let answers = s.run_all(then.clone());
        check_all(model, "the turn after the copies", &then, &answers);
        for (before, after) in done.iter().zip(&answers) {
            assert_eq!((after.seen.slot, after.seen.restored), (before.seen.slot, before.seen.kept()));
        }
        assert_eq!(s.pool.stats().forks, 3);
    }
}

/// A text goes back and on another way: in its own slot when most of it stays, where nothing of the way it
/// had gone shows in the new one, its checkpoints included; and in another slot when little of it does, so
/// that the old text can still go on.
#[test]
fn a_text_goes_back_and_another_way() {
    for e in BOTH {
        let model = Reference::stock(e);
        let s = model.slots(options(512));
        let run = |what: &str, r: &GenerateRequest| {
            let d = s.run(r.clone());
            model.check(what, r, &d, CAPACITY);
            d
        };
        let first = fixed(&text(1, 40), 60);
        let second = fixed(&next(&first, &run("a text", &first), 2, 30), 70);
        let old = run("its second turn", &second);
        assert!(old.seen.history.len() == 199 && [64, 128, 192].iter().all(|p| kept(&old).contains(p)), "{:?}", kept(&old));

        // The second question is another one: 120 tokens of 199 stay.
        let edited = fixed(&[&old.seen.history[..120], &text(3, 50)].concat(), 60);
        let new = run("another second turn", &edited);
        assert_eq!((new.seen.slot, new.seen.restored), (old.seen.slot, 64));
        let of = |d: &Done, at: Position| d.seen.checkpoints.iter().find(|c| c.0 == at).unwrap().1.clone();
        assert!(of(&new, 64) == of(&old, 64) && of(&new, 128) != of(&old, 128) && of(&new, 192) != of(&old, 192));
        // The same again: all but the last token of the prompt can be known.
        let again = run("the same turn again", &edited);
        let known = new.seen.kept_within(edited.prompt.len() - 1);
        assert_eq!((again.seen.slot, again.seen.restored, &again.tokens), (new.seen.slot, known, &new.tokens));
        assert!(known >= 128);

        // Of 70 tokens in common with 229 the slot is not given up.
        let other = fixed(&[&new.seen.history[..70], &text(4, 20)].concat(), 50);
        let copy = run("a text with the same beginning", &other);
        assert_eq!((copy.seen.restored, s.pool.stats().forks), (64, 1));
        assert_ne!(copy.seen.slot, new.seen.slot);
        let on = run("the turn after", &fixed(&[&again.seen.history[..], &text(5, 5)].concat(), 9));
        assert_eq!((on.seen.slot, on.seen.restored), (new.seen.slot, 192));
    }
}

/// A request that is cancelled, while its prompt is read or while it answers, leaves the others alone. Its
/// text goes on from the last checkpoint of what its slot had read.
#[test]
fn a_cancelled_text_goes_on_from_its_last_checkpoint() {
    let requests = requests(&[(10, 60), (200, 10), (50, 80), (40, 45)]);
    for e in BOTH {
        let model = Reference::stock(e);
        let s = model.slots(options(48));
        let held = [(1, 144), (2, 100)].map(|(request, n)| (request, s.hold(move |m| m == Moment::Commits(request, n))));
        let running = s.submit_all(requests.clone());
        for (request, held) in held {
            held.wait();
            running[request].generation.cancel();
        }
        let done: Vec<Done> = running.into_iter().map(|r| s.finish(r)).collect();
        for i in [0, 3] {
            model.check(&format!("beside cancelled ones, request {i}"), &requests[i], &done[i], CAPACITY);
        }
        for (i, read, last) in [(1, 144, 128), (2, 100, 64)] {
            let (what, d) = (format!("{e:?}, cancelled request {i}"), &done[i]);
            assert_eq!((finish_reason(&d.events), d.seen.history.len(), d.seen.kept()), (Some(FinishReason::Cancelled), read, last));
            let want = model.read(&d.seen.history);
            model.check_slot(&what, &want, d);
            assert!(i == 1 || d.seen.state == want.at(read as Position), "{what}: the recurrent state");
        }
        // The prompt again, and what was said of the answer with more after it.
        let then = [requests[1].clone(), fixed(&[&done[2].seen.history[..], &text(30, 6)].concat(), 20)];
        let answers = s.run_all(then.to_vec());
        check_all(model, "after the cancelled ones", &then, &answers);
        assert_eq!(restored(&answers), [128, 64]);
        assert_eq!([0, 1].map(|i| answers[i].seen.slot), [1, 2].map(|i| done[i].seen.slot));
    }
}

/// A request that wants no cache reads its whole text though a slot has it, keeps nothing of it, and gives
/// its slot to the next new text. One that wants only to use the cache goes on from it, and leaves no more
/// than it went on from.
#[test]
fn a_request_uses_the_cache_and_adds_to_it_as_it_asks() {
    let model = Reference::stock(Elem::Bf16);
    let s = model.slots(options(512));
    let stored = fixed(&text(1, 100), 40);
    let with = |cache: CachePolicy| GenerateRequest { cache, ..stored.clone() };
    let asked = [stored.clone(), with(CachePolicy::Bypass), with(CachePolicy::UseOnly), stored.clone(), fixed(&text(2, 12), 10)];
    let done: Vec<Done> = asked.iter().map(|r| s.run(r.clone())).collect();
    check_all(model, "with and without the cache", &asked, &done);
    // All but the last token of the prompt can be known.
    let known = done[0].seen.kept_within(99);
    assert_eq!(restored(&done), [0, 0, known, known, 0]);
    let used: Vec<Position> = kept(&done[0]).into_iter().filter(|&p| p <= known).collect();
    assert!(known >= 64 && kept(&done[0]).contains(&128) && used != kept(&done[0]));
    assert_eq!((kept(&done[1]), kept(&done[2]), kept(&done[3])), (vec![], used, kept(&done[0])));
    let slot = |i: usize| done[i].seen.slot;
    assert!(slot(1) != slot(0) && slot(2) == slot(0) && slot(3) == slot(0) && slot(4) == slot(1), "{:?}", [0, 1, 2, 3, 4].map(slot));
}

/// With room for four states in all, four conversations lose some of theirs to each other. Each goes on from
/// what is left, or begins again, and says the same.
#[test]
fn with_room_for_few_checkpoints_every_turn_is_still_right() {
    let model = Reference::stock(Elem::Bf16);
    let s = model.slots(Options { checkpoint_budget: 0, ..options(512) });
    let mut asked = requests(&[(70, 30), (100, 50), (40, 20), (130, 10)]);
    let mut said = s.run_all(asked.clone());
    check_all(model, "the first turn", &asked, &said);
    let mut lost = 0;
    for turn in 1..3 {
        asked = asked.iter().zip(&said).zip(0..).map(|((r, d), i)| fixed(&next(r, d, 10 * turn + i, 12), 25)).collect();
        let answers = s.run_all(asked.clone());
        check_all(model, &format!("turn {}", turn + 1), &asked, &answers);
        lost += said.iter().zip(&answers).filter(|(before, after)| after.seen.restored < on_grid(before.seen.history.len())).count();
        said = answers;
    }
    let stats = s.pool.stats();
    eprintln!(
        "{lost} of 8 turns went further back than the last checkpoint; {} checkpoints and {} slots gave way",
        stats.checkpoints_evicted, stats.slots_evicted
    );
    assert!(stats.checkpoint_capacity == 4 && lost > 0 && lost < 8, "{lost}: {stats:?}");
}

/// A long prompt can keep a state at every position of the grid, more than one pass takes, and a text that
/// leaves it anywhere goes on from the one before.
#[test]
fn a_text_leaves_a_long_one_anywhere() {
    let model = Reference::stock(Elem::Bf16);
    let capacity = 448;
    let s = model.slots(Options { anchor_interval: 64, capacity: capacity as u32, ..options(512) });
    let long = text(1, 420);
    let asked = [(420, 0, 8), (200, 30, 12), (320, 1, 5), (70, 40, 30)].map(|(n, more, answer)| fixed(&[&long[..n], &text(2, more)].concat(), answer));
    let done: Vec<Done> = asked.iter().map(|r| s.run(r.clone())).collect();
    for (i, (r, d)) in asked.iter().zip(&done).enumerate() {
        model.check(&format!("of a long text, request {i}"), r, d, capacity);
    }
    assert!([64, 128, 192, 256, 320, 384].iter().all(|p| kept(&done[0]).contains(p)), "{:?}", kept(&done[0]));
    assert_eq!(restored(&done), [0, 192, 320, 64]);
}
