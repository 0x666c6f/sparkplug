//! Gate G-T5 on a CPU: the link between the two ranks is lost in the middle of a generation of the
//! tiny fixture, and the leader finishes the generation alone.
//!
//! - **In front of every message.** One generation for each message that the follower sends in it, and
//!   the link is cut in front of that message. The leader, adding on in the order of two ranks, has to
//!   give what one rank gives that never had a peer: tokens, counts, logits and state, bit for bit.
//! - **In every generation of gate G-X1**, somewhere. The leader goes on as the engine adds, and has to
//!   emit the engine's tokens.
//! - **In every way:** the loss is announced, or found by a wait that runs out; the follower gives up;
//!   the mirror alone stops arriving; the follower's process is killed; either rail of two is cut.
//! - **Also if the link holds** and what it brings cannot be used: any message of either rank is damaged
//!   behind a good flag, or the two ranks no longer compute the same. The seals show it
//!   (`sparkplug_tp::seal`), and nothing of it gets into the generation.
//! - **And TP = 2 comes back** for a later request, over a new link to a new follower.
mod common;

use common::*;
use sparkplug_tp::fixture::size::{D, VOCAB};
use sparkplug_tp::fixture::{Fixture, Values};
use sparkplug_tp::mirror::{self, GRID};
use sparkplug_tp::rankops::Rng;
use sparkplug_tp::rankview::{Collective, Head, Split, StepShape};
use sparkplug_tp::step::{mailboxes, Decoder, Fallback, Generated, KvRow, Schedule, Shown, State, Sums, MAX_ROWS};
use sparkplug_tp::{TpError, Transport};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const SCHEDULES: [Schedule; 2] = [Schedule::Blocking, Schedule::Overlapped];

/// A generation: `tokens` tokens of `run`. `truth` is its prompt with the engine's tokens after it.
#[derive(Clone, Copy)]
struct Case<'a> {
    run: &'a Run,
    truth: &'a [u32],
    tokens: usize,
}

impl Case<'_> {
    fn name(&self) -> String {
        format!("prompt {}, {} drafts, scripted {}", self.run.prompt, self.run.drafts, self.run.scripted)
    }

    fn play(&self, decoder: &mut Decoder<'_>) -> Result<Generated, TpError> {
        play(decoder, self.run, self.truth, self.tokens)
    }

    fn engine(&self) -> &[u32] {
        &self.truth[self.run.prompt..][..self.tokens]
    }
}

/// Every bit of a state.
fn digest_of(state: &State) -> u64 {
    let kv = state.kv.iter().flatten().flat_map(|KvRow { key, value, index }| [key, value, index]);
    let start = digest([state.position as u32, state.kv[0].len() as u32, state.kv[1].len() as u32]);
    [&state.gdp.s, &state.gdp.conv].into_iter().chain(kv).fold(start, |hash, values| digest_on(hash, bits(values)))
}

/// What one rank gives for a case that adds in the order of two and never had a peer.
struct Unbroken {
    out: Generated,
    state: u64,
    /// Of every pass that samples.
    logits: Vec<u64>,
    /// The points of its exchanges, in order. A leader sends a message for each.
    exchanges: Vec<usize>,
    /// Messages that a follower sends: those, and one per grid point.
    messages: usize,
}

impl Unbroken {
    fn of(case: &Case<'_>) -> Unbroken {
        let (mut logits, mut exchanges) = (Vec::new(), Vec::new());
        let mut decoder = Decoder::one(fixture(), plan(), Sums::RankRoot);
        decoder.observe(|shown, values| match shown {
            Shown::Logits => logits.push(digest(bits(values))),
            Shown::Point(point) => exchanges.push(point),
            _ => {}
        });
        let out = case.play(&mut decoder).unwrap();
        let (state, position) = (digest_of(decoder.state()), decoder.state().position);
        drop(decoder);
        let messages = exchanges.len() + position / GRID;
        Unbroken { out, state, logits, exchanges, messages }
    }
}

/// What the leader gives for a case.
struct Led {
    out: Generated,
    fallback: Option<Fallback>,
    state: u64,
    /// Of every pass in which it had the logits of both halves: those since it is alone.
    logits: Vec<u64>,
}

/// `case` on two ranks: what the leader gives, whose waits end after `timeout`, and what the follower says.
fn on_two(ranks: [&dyn Transport; 2], schedule: Schedule, alone: Sums, timeout: Duration, case: &Case<'_>) -> (Led, Result<Generated, TpError>) {
    let play = |decoder: &mut Decoder<'_>| case.play(decoder);
    on_two_that_part(ranks, schedule, alone, timeout, [&play, &play], |_, _, _| ())
}

/// What a rank does with its decoder.
type Plays<'a> = &'a (dyn Fn(&mut Decoder<'_>) -> Result<Generated, TpError> + Sync);

/// The same, but each rank does what `leads` or `follows` says. `meddle` gets the number of a rank with all
/// that this rank shows, and the rank goes on with what it leaves there.
fn on_two_that_part(
    ranks: [&dyn Transport; 2],
    schedule: Schedule,
    alone: Sums,
    timeout: Duration,
    [leads, follows]: [Plays<'_>; 2],
    meddle: impl Fn(usize, Shown, &mut [f32]) + Sync,
) -> (Led, Result<Generated, TpError>) {
    let meddle = &meddle;
    std::thread::scope(|scope| {
        let [zero, one] = ranks;
        let follower = scope.spawn(move || {
            let mut decoder = Decoder::rank(fixture(), plan(), one, WAIT).unwrap().with_schedule(schedule);
            decoder.observe(|shown, values| meddle(1, shown, values));
            follows(&mut decoder)
        });
        let logits = Mutex::new(Vec::new());
        let mut leader = Decoder::rank(fixture(), plan(), zero, timeout).unwrap().with_schedule(schedule).with_sums_alone(alone);
        leader.observe(|shown, values| {
            meddle(0, shown, values);
            if shown == Shown::Logits && values.iter().all(|v| !v.is_nan()) {
                logits.lock().unwrap().push(digest(bits(values)));
            }
        });
        let out = leads(&mut leader).unwrap();
        let (fallback, state) = (leader.fallback().cloned(), digest_of(leader.state()));
        drop(leader);
        (Led { out, fallback, state, logits: logits.into_inner().unwrap() }, follower.join().unwrap())
    })
}

/// Holds a leader that was left alone, and added on in the order of two ranks, to one rank that
/// never had a peer. Returns how it fell back.
fn check(led: &Led, want: &Unbroken, what: &str) -> Fallback {
    check_with([0, 0], led, want, what)
}

/// The same for a leader that had `wrong` KV rows of the trunk and of the drafter when it was left alone.
fn check_with(wrong: [usize; 2], led: &Led, want: &Unbroken, what: &str) -> Fallback {
    assert_eq!(led.out, want.out, "{what}");
    assert_eq!(led.state, want.state, "{what}: the state at the end");
    assert!(!led.logits.is_empty() && want.logits.ends_with(&led.logits), "{what}: the logits since the leader is alone");
    let fallback = led.fallback.clone().unwrap_or_else(|| panic!("{what}: the leader did not notice"));
    let Fallback { position, restored, changed, .. } = fallback;
    assert!(restored % GRID == 0 && restored <= position && position - restored < 2 * GRID, "{what}: {fallback:?}");
    assert_eq!(changed, wrong, "{what}: KV rows that the replay wrote otherwise than they were");
    fallback
}

/// How a follower ended that the leader has given up. If the last messages of the leader still reached
/// it, it does not know: then it has the whole generation too.
fn ended<'a>(other: &'a Result<Generated, TpError>, want: &Unbroken) -> Option<&'a TpError> {
    other.as_ref().inspect(|out| assert_eq!(**out, want.out, "the follower")).err()
}

/// The ranks no longer compute the same.
const DIVERGED: fn(&TpError) -> bool = |fault| matches!(fault, TpError::Diverged { .. });

/// One rank at least says that there was `such` a fault. The other says so too, or has heard of an end.
fn said(such: fn(&TpError) -> bool, fall: &Fallback, other: &Result<Generated, TpError>, what: &str) {
    let ends = [&fall.cause, other.as_ref().unwrap_err()];
    assert!(ends.iter().any(|end| such(end)) && ends.iter().all(|end| such(end) || **end == TpError::Aborted), "{what}: {ends:?}");
}

/// What happens in front of a message: it gets the mailbox that the message is for, and the message, of
/// which the link then carries what it leaves.
type Event<'t> = &'t (dyn Fn(usize, &mut [f32]) + Sync);

/// One rank's end of a link. In front of its message number `at`, from 0, something happens.
struct Trip<'t> {
    end: &'t dyn Transport,
    at: usize,
    sent: AtomicUsize,
    event: Event<'t>,
}

impl<'t> Trip<'t> {
    fn new(end: &'t dyn Transport, at: usize, event: Event<'t>) -> Trip<'t> {
        Trip { end, at, sent: AtomicUsize::new(0), event }
    }
}

impl Transport for Trip<'_> {
    fn rank(&self) -> usize {
        self.end.rank()
    }
    fn world(&self) -> usize {
        self.end.world()
    }
    fn put(&self, dst: usize, channel: usize, seq: u64, payload: &[f32]) -> Result<(), TpError> {
        let mut message = payload.to_vec();
        if self.sent.fetch_add(1, Ordering::Relaxed) == self.at {
            (self.event)(channel, &mut message);
        }
        self.end.put(dst, channel, seq, &message)
    }
    fn get(&self, src: usize, channel: usize, seq: u64, out: &mut [f32], timeout: Duration) -> Result<(), TpError> {
        self.end.get(src, channel, seq, out, timeout)
    }
    fn peek(&self, src: usize, channel: usize, out: &mut Vec<f32>) -> Option<u64> {
        self.end.peek(src, channel, out)
    }
    fn abort(&self) {
        self.end.abort()
    }
    fn is_aborted(&self) -> bool {
        self.end.is_aborted()
    }
}

/// The first mailbox of the mirror.
fn mirror_mailbox() -> usize {
    mailboxes(plan()).len() - mirror::REGIONS
}

#[test]
fn a_link_cut_in_front_of_any_message_changes_no_bit_of_the_generation() {
    // The prompt of 117 tokens passes the first grid point, the tokens behind it the second.
    let runs = &golden().runs[5];
    let truth = truth(runs);
    for (run, tokens) in [(&runs[0], 16), (&runs[3], 24)] {
        let case = Case { run, truth: &truth, tokens };
        let want = Unbroken::of(&case);
        for schedule in SCHEDULES {
            let what = format!("{}, {schedule:?}", case.name());
            let falls = Mutex::new(Vec::new());
            let cuts: Vec<usize> = (0..=want.messages).collect();
            on_threads(&cuts, |&at| {
                let what = format!("{what}, cut in front of message {at} of {}", want.messages);
                let fabric = fabric(plan());
                let lost = Mutex::new(None);
                let cut = |mailbox, _: &mut [f32]| {
                    *lost.lock().unwrap() = Some(mailbox);
                    fabric.sever();
                };
                let end = fabric.endpoint(1);
                let follower = Trip::new(&end, at, &cut);
                let (led, other) = on_two([&fabric.endpoint(0), &follower], schedule, Sums::RankRoot, WAIT, &case);
                if at == want.messages {
                    // There is no such message: the sweep has them all.
                    assert_eq!((follower.sent.into_inner(), led.fallback, &led.out, other.as_ref()), (at, None, &want.out, Ok(&want.out)), "{what}");
                    return;
                }
                let fall = check(&led, &want, &what);
                assert!(matches!(fall.cause, TpError::Unavailable(_)) && other.is_err(), "{what}: {fall:?}, {other:?}");
                falls.lock().unwrap().push((at, lost.into_inner().unwrap().unwrap(), fall));
            });
            let mut falls = falls.into_inner().unwrap();
            falls.sort_by_key(|&(at, ..)| at);
            assert_eq!(falls.len(), want.messages);
            // Every pass was the one that failed at some cut, and in order.
            let mut positions: Vec<usize> = falls.iter().map(|(.., fall)| fall.position).collect();
            assert!(positions[0] == 0 && positions.is_sorted(), "{what}: {positions:?}");
            positions.dedup();
            assert_eq!(positions.len(), run.prompt.div_ceil(16) + want.out.steps, "{what}: {positions:?}");
            // The leader misses a mirror only if it was the last message of a pass. With a drafter it is that
            // in the prompt alone: behind it the drafts come after the mirror.
            for (at, mailbox, Fallback { position, restored, .. }) in &falls {
                let missing = *mailbox >= mirror_mailbox() && (run.drafts == 0 || *position <= run.prompt);
                assert_eq!(position / GRID - restored / GRID, missing as usize, "{what}, message {at}: {position} tokens, back to {restored}");
            }
            let longest = falls.iter().map(|(.., fall)| fall.position - fall.restored).max().unwrap();
            println!("{what}: {} cuts in {} passes, up to {longest} tokens replayed", falls.len(), positions.len());
        }
    }
}

/// The 80 generations of 256 tokens, each cut once. A leader that goes on in the order of two ranks
/// gives every bit; one that goes on as built, as the engine at TP = 1 does, gives the engine's tokens.
#[test]
fn every_generation_of_the_gate_survives_a_cut_link() {
    let [alone, replayed, trunk, drafter] = [0; 4].map(AtomicUsize::new);
    on_threads(&golden().runs, |runs| {
        let truth = truth(runs);
        for (number, run) in runs.iter().enumerate() {
            let case = Case { run, truth: &truth, tokens: TOKENS };
            let want = Unbroken::of(&case);
            let mut rng = Rng::new((run.prompt * 4 + number) as u64);
            for (then, sums) in [Sums::RankRoot, Sums::AsBuilt].into_iter().enumerate() {
                let at = rng.below(want.messages as u64) as usize;
                let schedule = SCHEDULES[(run.prompt + number + then) % 2];
                let what = format!("{}, {schedule:?}, then {sums:?}, cut in front of message {at} of {}", case.name(), want.messages);
                let fabric = fabric(plan());
                let cut = |_, _: &mut [f32]| fabric.sever();
                let (led, _) = on_two([&fabric.endpoint(0), &Trip::new(&fabric.endpoint(1), at, &cut)], schedule, sums, WAIT, &case);
                assert_eq!(led.out.tokens, case.engine(), "{what}: other tokens than the engine's");
                if sums == Sums::RankRoot {
                    check(&led, &want, &what);
                    continue;
                }
                let fall = led.fallback.unwrap();
                alone.fetch_add((run.prompt + TOKENS - fall.position - 1).min(TOKENS), Ordering::Relaxed);
                replayed.fetch_add(fall.position - fall.restored, Ordering::Relaxed);
                [&trunk, &drafter].into_iter().zip(fall.changed).for_each(|(all, changed)| _ = all.fetch_add(changed, Ordering::Relaxed));
            }
        }
    });
    let [alone, replayed, trunk, drafter] = [alone, replayed, trunk, drafter].map(AtomicUsize::into_inner);
    let of = 80 * TOKENS;
    println!("as built: {alone} of {of} tokens given alone, {replayed} replayed with {trunk} other KV rows of the trunk and {drafter} of the drafter");
}

/// The first message, one in the prompt, the first after the first token, one in the middle, the last.
#[test]
fn a_silent_loss_and_a_follower_that_gives_up_are_faults_too() {
    let runs = &golden().runs[5];
    let truth = truth(runs);
    let case = Case { run: &runs[3], truth: &truth, tokens: 24 };
    let want = Unbroken::of(&case);
    for schedule in SCHEDULES {
        for at in [0, 31, 59, want.messages / 2, want.messages - 1] {
            let what = format!("{schedule:?}, message {at} of {}", want.messages);
            // Nothing says that the follower's messages go nowhere.
            let silent = fabric(plan());
            let kill = |_, _: &mut [f32]| silent.kill(1);
            let patience = Duration::from_millis(300);
            let (led, other) = on_two([&silent.endpoint(0), &Trip::new(&silent.endpoint(1), at, &kill)], schedule, Sums::RankRoot, patience, &case);
            let fall = check(&led, &want, &what);
            assert!(matches!(fall.cause, TpError::Timeout { src: 1, waited, .. } if waited >= patience), "{what}: {fall:?}");
            assert!(matches!(ended(&other, &want), None | Some(TpError::Aborted)), "{what}: {other:?}");

            let fabric = fabric(plan());
            let give_up = |_, _: &mut [f32]| fabric.endpoint(1).abort();
            let (led, other) = on_two([&fabric.endpoint(0), &Trip::new(&fabric.endpoint(1), at, &give_up)], schedule, Sums::RankRoot, WAIT, &case);
            assert_eq!((check(&led, &want, &what).cause, other), (TpError::Aborted, Err(TpError::Aborted)), "{what}");
        }
    }
}

/// Any message of either rank, damaged behind a good flag: one bit is another, or the second half of it or
/// all has not come, and the message before is still there. The rank that gets it says so.
#[test]
fn a_damaged_message_changes_no_bit_of_the_generation() {
    let runs = &golden().runs[5];
    let truth = truth(runs);
    for (run, tokens, schedule) in [(&runs[0], 16, Schedule::Blocking), (&runs[3], 24, Schedule::Overlapped)] {
        let case = Case { run, truth: &truth, tokens };
        let want = Unbroken::of(&case);
        let sent = [want.exchanges.len(), want.messages];
        // Damaged mirrors that the leader needed, and those that it did not.
        let [due, spare] = [0; 2].map(AtomicUsize::new);
        for from in [0, 1] {
            let messages: Vec<usize> = (0..sent[from]).collect();
            on_threads(&messages, |&at| {
                // How much of it has come. If all, then with another bit.
                let halves = (at + from) % 3;
                let what = format!("{}, {schedule:?}, message {at} of rank {from}'s {}, {halves} halves of it", case.name(), sent[from]);
                let fabric = fabric(plan());
                let mailbox = AtomicUsize::new(0);
                let damage = |channel, message: &mut [f32]| {
                    mailbox.store(channel, Ordering::Relaxed);
                    if halves < 2 {
                        let mut before = Vec::new();
                        fabric.endpoint(1 - from).peek(from, channel, &mut before);
                        before.resize(message.len(), 0.0);
                        let arrived = halves * message.len() / 2;
                        message[arrived..].copy_from_slice(&before[arrived..]);
                    } else {
                        let mut rng = Rng::new(at as u64);
                        let word = &mut message[rng.below(message.len() as u64) as usize];
                        *word = f32::from_bits(word.to_bits() ^ 1 << rng.below(32));
                    }
                };
                let ends = [0, 1].map(|rank| fabric.endpoint(rank));
                let trips = [0, 1].map(|rank| Trip::new(&ends[rank], if rank == from { at } else { usize::MAX }, &damage));
                let (led, other) = on_two([&trips[0], &trips[1]], schedule, Sums::RankRoot, WAIT, &case);
                let mailbox = mailbox.into_inner();
                let noticed = |error: &TpError| matches!(error, TpError::Damaged { src, channel, .. } if (*src, *channel) == (from, mailbox));
                if led.fallback.is_none() {
                    assert_eq!(led.out, want.out, "{what}");
                }
                if from == 0 {
                    // The leader hears of it, unless it was done.
                    assert!(noticed(other.as_ref().unwrap_err()), "{what}: {other:?}");
                    assert!(led.fallback.is_none() || check(&led, &want, &what).cause == TpError::Aborted, "{what}");
                } else if mailbox >= mirror_mailbox() && led.fallback.is_none() {
                    spare.fetch_add(1, Ordering::Relaxed);
                } else {
                    let fall = check(&led, &want, &what);
                    assert!(noticed(&fall.cause), "{what}: {fall:?}");
                    if mailbox >= mirror_mailbox() {
                        // Noticed when it was due, so the one before it counts.
                        assert!(fall.position - fall.restored >= GRID, "{what}: {fall:?}");
                        due.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        }
        // The first mirror is due in front of the second grid point, the second one after the end.
        assert_eq!([due, spare].map(AtomicUsize::into_inner), [1, 1], "{}", case.name());
    }
}

/// Teacher forcing over two ranks says what one rank says. If one of them cannot go on, the other hears of
/// it at once and does not wait until its patience ends; and then the leader can still generate alone.
#[test]
fn a_replay_that_ends_on_one_rank_ends_on_the_other() {
    let runs = &golden().runs[5];
    let truth = truth(runs);
    let want = Decoder::one(fixture(), plan(), Sums::RankRoot).replay(&truth[..40], 5).unwrap();
    let damage = |_: usize, message: &mut [f32]| message[0] = f32::from_bits(message[0].to_bits() ^ 1);
    for (from, at) in [(0, usize::MAX), (0, 0), (1, 0), (0, 9), (1, 9)] {
        let fabric = fabric(plan());
        let ends = [0, 1].map(|rank| fabric.endpoint(rank));
        let trips = [0, 1].map(|rank| Trip::new(&ends[rank], if rank == from { at } else { usize::MAX }, &damage));
        let said = std::thread::scope(|scope| {
            let ranks = [0, 1].map(|rank| {
                let (trip, truth) = (&trips[rank], &truth);
                scope.spawn(move || {
                    let mut decoder = Decoder::rank(fixture(), plan(), trip, WAIT).unwrap().with_sums_alone(Sums::RankRoot);
                    let said = decoder.replay(&truth[..40], 5);
                    if rank == 0 && said.is_err() {
                        let case = Case { run: &runs[0], truth, tokens: 8 };
                        let alone = Unbroken::of(&case);
                        assert_eq!(case.play(&mut decoder).unwrap(), alone.out, "the leader alone, after the replay");
                        assert_eq!(decoder.fallback().unwrap().cause, TpError::Aborted);
                    }
                    said
                })
            });
            ranks.map(|rank| rank.join().unwrap())
        });
        if at == usize::MAX {
            assert_eq!(said, [Ok(want.clone()), Ok(want.clone())], "nothing is damaged");
        } else {
            let (saw, heard) = (&said[1 - from], &said[from]);
            assert!(matches!(saw, Err(TpError::Damaged { src, .. }) if *src == from), "message {at} of rank {from}: {saw:?}");
            assert_eq!(*heard, Err(TpError::Aborted), "message {at} of rank {from}");
        }
    }
}

/// The follower was given something else than the leader, in a way that no size of a message shows.
#[test]
fn a_follower_with_another_request_is_refused_before_its_first_value_is_used() {
    let runs = &golden().runs[5];
    let truth = truth(runs);
    let case = Case { run: &runs[3], truth: &truth, tokens: 24 };
    let want = Unbroken::of(&case);
    let prompt = &golden().prompt[..case.run.prompt];
    let with = |index: usize| {
        let mut other = truth.clone();
        other[index] = (other[index] + 1) % VOCAB as u32;
        other
    };
    let (first, last, draft) = (with(3), with(prompt.len() - 2), with(126));
    // What it does, and the pass in which that shows, by its first token.
    let followers: [(&str, usize, Plays<'_>); 5] = [
        ("another token in the first window of the prompt", 0, &|d| d.generate(&first[..prompt.len()], 24, 2)),
        ("another token in the last window", 112, &|d| d.generate(&last[..prompt.len()], 24, 2)),
        ("one token less to give", 0, &|d| Case { tokens: 23, ..case }.play(d)),
        ("one draft instead of two", 0, &|d| Case { run: &runs[2], ..case }.play(d)),
        // The pass that makes it has another exchange, for the draft behind it.
        ("another draft", 122, &|d| Case { truth: &draft, ..case }.play(d)),
    ];
    for (name, position, follows) in followers {
        for schedule in SCHEDULES {
            let what = format!("{name}, {schedule:?}");
            let fabric = fabric(plan());
            let ends = [0, 1].map(|rank| fabric.endpoint(rank));
            let (led, other) = on_two_that_part([&ends[0], &ends[1]], schedule, Sums::RankRoot, WAIT, [&|d| case.play(d), follows], |_, _, _| ());
            let fall = check(&led, &want, &what);
            said(DIVERGED, &fall, &other, &what);
            assert_eq!(fall.position, position, "{what}: {fall:?}");
        }
    }
}

/// Both machines have the model, but on the follower one row of one tensor is another: every row in turn that
/// both ranks compute with, be it in a norm, a router, an indexer or the keys and values.
#[test]
fn a_follower_with_another_weight_is_refused() {
    let runs = &golden().runs[5];
    let truth = truth(runs);
    // The trunk's without a drafter, which would see some of it on the trunk's behalf.
    let [trunk, drafter] = [&runs[0], &runs[1]].map(|run| Case { run, truth: &truth, tokens: 8 });
    let wants = [&trunk, &drafter].map(Unbroken::of);
    let mut changes = Vec::new();
    for (name, role, _) in Fixture::clone(fixture()).tensors() {
        let tensor = plan().tensor(role);
        let rows = match &tensor.split {
            Split::Both => 0..tensor.rows,
            Split::Rows(runs) => runs.iter().find(|run| !run.halved).map_or(0..0, |run| run.first..run.first + run.rows),
            _ => 0..0,
        };
        match role {
            // On both ranks, but each uses what belongs to its own heads.
            "gdp.decay params" | "gdp.o_norm weight" => {}
            // All at once: most tokens do not occur.
            "embed.tok" => changes.push((name, rows)),
            _ => changes.extend(rows.map(|row| (name.clone(), row..row + 1))),
        }
    }
    // The read logits of the first mixer: its three streams are still equal, and the norm behind takes the scale away.
    changes.retain(|(name, rows)| (name.as_str(), rows.start) != ("blk.0.mixer_logits", 0));
    assert_eq!(changes.len(), 409, "rows that both ranks compute with");
    on_threads(&changes, |(name, rows)| {
        let (case, want) = if name.starts_with("mtp") { (&drafter, &wants[1]) } else { (&trunk, &wants[0]) };
        let schedule = SCHEDULES[rows.start as usize % 2];
        let what = format!("rows {rows:?} of {name}, {schedule:?}");
        let mut weights = Fixture::clone(fixture());
        for (_, _, values) in weights.tensors().into_iter().filter(|(other, ..)| other == name) {
            let (values, cols) = match values {
                Values::Grouped(m) => (&mut m.q, m.cols),
                Values::Raw(m) => (&mut m.values, m.cols),
                Values::Experts(_) => unreachable!("no expert is whole on both ranks"),
            };
            values[rows.start as usize * cols..rows.end as usize * cols].chunks_mut(cols).for_each(|row| row.reverse());
        }
        let weights = Arc::new(weights);
        let fabric = fabric(plan());
        let ends = [0, 1].map(|rank| fabric.endpoint(rank));
        let follows = |_: &mut Decoder<'_>| case.play(&mut Decoder::rank(&weights, plan(), &ends[1], WAIT).unwrap().with_schedule(schedule));
        let (led, other) = on_two_that_part([&ends[0], &ends[1]], schedule, Sums::RankRoot, WAIT, [&|d| case.play(d), &follows], |_, _, _| ());
        said(DIVERGED, &check(&led, want, &what), &other, &what);
    });
}

/// The smallest difference that a norm lets through for certain: one value of the weight in front of attention is
/// two steps of BF16 off, so one value of the input is at least one step off. The keys and values of a single
/// token, in FP8, can hide that. The queries are formed from it all the same.
#[test]
fn two_steps_of_bf16_in_one_value_are_a_difference() {
    let run = Run { scripted: false, drafts: 0, prompt: 1, tokens: 0, logits: 0, drafted: 0, first: Vec::new() };
    let case = Case { run: &run, truth: &[], tokens: 1 };
    let want = Unbroken::of(&case);
    for at in 0..D {
        let mut weights = Fixture::clone(fixture());
        let value = &mut weights.residual[1].mixer_norm.values[at];
        *value = f32::from_bits(value.to_bits() ^ 1 << 17);
        let weights = Arc::new(weights);
        let fabric = fabric(plan());
        let ends = [0, 1].map(|rank| fabric.endpoint(rank));
        let follows = |_: &mut Decoder<'_>| case.play(&mut Decoder::rank(&weights, plan(), &ends[1], WAIT).unwrap());
        let plays: [Plays<'_>; 2] = [&|d| case.play(d), &follows];
        let (led, other) = on_two_that_part([&ends[0], &ends[1]], Schedule::Blocking, Sums::RankRoot, WAIT, plays, |_, _, _| ());
        said(DIVERGED, &check(&led, &want, &format!("value {at}")), &other, &format!("value {at}"));
    }
}

/// What comes out of an exchange is the same on both ranks. Here it is not, once: on one of them a value in
/// every row of a sum is another, or the best candidate. The first message that rests on it is refused, and
/// whichever rank had it right, the leader gives every bit.
#[test]
fn ranks_that_go_on_with_other_values_refuse_each_other() {
    let runs = &golden().runs[5];
    let truth = truth(runs);
    let points = plan().exchange_points(&StepShape { name: "fixture", slots: 1, drafts: 2, head: Head::Full, context: 0 });
    for run in [&runs[0], &runs[1]] {
        let case = Case { run, truth: &truth, tokens: 16 };
        let want = Unbroken::of(&case);
        // The drafts are the drafter's own and none is right, so this is where each pass starts.
        assert_eq!((want.out.steps, want.out.accepted), (15, 0));
        let starts: Vec<usize> = (0..run.prompt).step_by(MAX_ROWS).chain(run.prompt..run.prompt + 15).collect();
        let changes: Vec<(usize, usize)> = (0..want.exchanges.len()).flat_map(|at| [(at, 0), (at, 1)]).collect();
        on_threads(&changes, |&(at, rank)| {
            let pass = want.exchanges[1..=at].iter().filter(|&&point| point == 0).count();
            let next = want.exchanges.get(at + 1);
            let last = next.is_none_or(|&point| point == 0);
            let point = &points[want.exchanges[at]];
            let candidates = point.collective == Collective::AllGather;
            // Without a drafter nothing rests on the last sum of a window of the prompt, nor on the last token.
            // And a token that the leader itself picks wrongly it has given out before the next message.
            if run.drafts == 0 && last && (!candidates || next.is_none() || rank == 0) {
                return;
            }
            let schedule = SCHEDULES[(pass + rank) % 2];
            let what = format!("{}, exchange {at} of {}, {:?} in pass {pass}, on rank {rank}, {schedule:?}", case.name(), want.exchanges.len(), point.site);
            let seen = AtomicUsize::new(0);
            let meddle = |of: usize, shown: Shown, values: &mut [f32]| {
                if of == rank && matches!(shown, Shown::Point(_)) && seen.fetch_add(1, Ordering::Relaxed) == at {
                    if candidates {
                        values.swap(0, 2);
                    } else {
                        values.iter_mut().skip(5).step_by(D).for_each(|value| *value += 1.0);
                    }
                }
            };
            // Nothing in the request rests on its last exchange. The request after it is refused.
            let play = |decoder: &mut Decoder<'_>| {
                let out = case.play(decoder)?;
                if next.is_some() {
                    Ok(out)
                } else {
                    case.play(decoder)
                }
            };
            let fabric = fabric(plan());
            let ends = [0, 1].map(|rank| fabric.endpoint(rank));
            let (mut led, other) = on_two_that_part([&ends[0], &ends[1]], schedule, Sums::RankRoot, WAIT, [&play, &play], meddle);
            // What the last exchange of a pass gave, the leader has kept.
            let mut wrong = 0;
            if rank == 0 && last && next.is_some() {
                if candidates {
                    // A draft, which is a guess like the other: the row behind it has other logits, and does not count.
                    led.logits.remove(0);
                } else {
                    // The drafter's KV rows of the pass.
                    wrong = starts[pass + 1] - starts[pass];
                }
            }
            let fall = check_with([0, wrong], &led, &want, &what);
            said(DIVERGED, &fall, &other, &what);
            assert_eq!(fall.position, if next.is_some() { starts[pass + last as usize] } else { 0 }, "{what}: {fall:?}");
        });
    }
}

/// One value of one sum is wrong on both ranks alike, in a row of the prompt, so nothing notices. The replay
/// writes the KV row that came of it anew and counts it, so a count of none means something elsewhere.
#[test]
fn a_replay_corrects_a_kv_row_and_counts_it() {
    let runs = &golden().runs[5];
    let truth = truth(runs);
    let case = Case { run: &runs[0], truth: &truth, tokens: 16 };
    let want = Unbroken::of(&case);
    let fabric = fabric(plan());
    let cut = |_, _: &mut [f32]| fabric.sever();
    let [zero, one] = [0, 1].map(|rank| fabric.endpoint(rank));
    // In the pass over the rows from 96 on.
    let one = Trip::new(&one, 33, &cut);
    let passes = [0; 2].map(AtomicUsize::new);
    let meddle = |rank: usize, shown: Shown, values: &mut [f32]| {
        if shown == Shown::Point(0) && passes[rank].fetch_add(1, Ordering::Relaxed) == 4 {
            // Row 70: the pass began at 64, a grid point.
            values[6 * D] += 1.0;
        }
    };
    let (led, _) = on_two_that_part([&zero, &one], Schedule::Blocking, Sums::RankRoot, WAIT, [&|d| case.play(d); 2], meddle);
    let fall = check_with([1, 0], &led, &want, "a wrong row");
    assert_eq!((fall.position, fall.restored), (96, 64));
}

/// The leader's end of a link whose second rail delivers nothing from mirror number `from` on, and
/// nobody says so. A wait for one runs out at once: the test need not sit through it.
struct WithoutMirror<'t> {
    end: &'t dyn Transport,
    from: u64,
}

impl WithoutMirror<'_> {
    fn misses(&self, channel: usize, seq: u64) -> bool {
        channel >= mirror_mailbox() && seq & 0xffff_ffff >= self.from
    }
}

impl Transport for WithoutMirror<'_> {
    fn rank(&self) -> usize {
        self.end.rank()
    }
    fn world(&self) -> usize {
        self.end.world()
    }
    fn put(&self, dst: usize, channel: usize, seq: u64, payload: &[f32]) -> Result<(), TpError> {
        self.end.put(dst, channel, seq, payload)
    }
    fn get(&self, src: usize, channel: usize, seq: u64, out: &mut [f32], timeout: Duration) -> Result<(), TpError> {
        if self.misses(channel, seq) {
            return Err(TpError::Timeout { src, channel, seq, waited: timeout });
        }
        self.end.get(src, channel, seq, out, timeout)
    }
    fn peek(&self, src: usize, channel: usize, out: &mut Vec<f32>) -> Option<u64> {
        self.end.peek(src, channel, out).filter(|&seq| !self.misses(channel, seq))
    }
    fn abort(&self) {
        self.end.abort()
    }
    fn is_aborted(&self) -> bool {
        self.end.is_aborted()
    }
}

/// The exchanges could go on for ever. The leader ends them before it has more to replay than it may.
#[test]
fn a_mirror_that_stops_arriving_ends_tp_2_within_127_tokens() {
    let runs = &golden().runs[5];
    let truth = truth(runs);
    for run in [&runs[0], &runs[3]] {
        let case = Case { run, truth: &truth, tokens: 150 };
        let want = Unbroken::of(&case);
        for from in [1, 2, 3] {
            let what = format!("{}, without mirror {from}", case.name());
            let fabric = fabric(plan());
            let leader = WithoutMirror { end: &fabric.endpoint(0), from };
            let (led, other) = on_two([&leader, &fabric.endpoint(1)], Schedule::Overlapped, Sums::RankRoot, WAIT, &case);
            let fall = check(&led, &want, &what);
            // Without drafts in the last pass in front of the next grid point; with them, in the first
            // one whose window reaches it.
            let next = (from as usize + 1) * GRID;
            let last = next - 1 - run.drafts..next;
            assert!(last.contains(&fall.position), "{what}: {fall:?}");
            assert_eq!(fall.restored, next - 2 * GRID, "{what}");
            assert!(matches!(fall.cause, TpError::Timeout { channel, waited: WAIT, .. } if channel >= mirror_mailbox()), "{what}: {fall:?}");
            assert_eq!(other, Err(TpError::Aborted), "{what}");
        }
    }
}

#[cfg(target_os = "linux")]
mod over_tcp {
    use super::*;
    use sparkplug_tp::{TcpOptions, TcpTransport};
    use std::net::{SocketAddr, TcpListener};
    use std::process::{Child, Command, Stdio};

    const CHILD: &str = "SPARKPLUG_TP_TEST_CHILD";
    const PROCESSES: &str = "over_tcp::a_killed_follower_is_replaced_between_two_requests";

    fn options() -> TcpOptions {
        let sizes = mailboxes(plan());
        TcpOptions { connect_timeout: WAIT, ..TcpOptions::new(sizes.len(), *sizes.iter().max().unwrap()) }
    }

    /// Either end is cut, in the prompt, at the first token and in the middle.
    #[test]
    fn a_severed_connection_changes_no_bit_of_the_generation() {
        let runs = &golden().runs[5];
        let truth = truth(runs);
        let case = Case { run: &runs[3], truth: &truth, tokens: 100 };
        let want = Unbroken::of(&case);
        for (number, at) in [0, 31, 58, 59, 400, want.messages - 1].into_iter().enumerate() {
            for rank in [0, 1] {
                let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                let address = listener.local_addr().unwrap();
                let ends = std::thread::scope(|scope| {
                    let follower = scope.spawn(|| TcpTransport::follower(address, &options()).unwrap());
                    [TcpTransport::leader(&listener, &options()).unwrap(), follower.join().unwrap()]
                });
                let cut = |_, _: &mut [f32]| ends[rank].sever();
                let schedule = SCHEDULES[number % 2];
                let (led, other) = on_two([&ends[0], &Trip::new(&ends[1], at, &cut)], schedule, Sums::RankRoot, WAIT, &case);
                let what = format!("{schedule:?}, rank {rank} severed in front of message {at} of {}", want.messages);
                let fall = check(&led, &want, &what);
                assert!(matches!(fall.cause, TpError::Unavailable(_)), "{what}: {fall:?}");
                assert!(matches!(ended(&other, &want), None | Some(TpError::Unavailable(_))), "{what}: {other:?}");
            }
        }
    }

    /// Rank 1 as a process. It dies with its owner, at the latest.
    struct Follower(Child);

    impl Drop for Follower {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    /// A server's life, each rank its own process as on two machines: this binary again, filtered to
    /// this test, is rank 1. It is killed in the middle of the second request. The leader finishes that
    /// one and the next alone, and has TP = 2 again when another follower has come.
    #[test]
    fn a_killed_follower_is_replaced_between_two_requests() {
        let runs = &golden().runs[5];
        let truth = truth(runs);
        let requests = [3, 1, 0, 2].map(|run| Case { run: &runs[run], truth: &truth, tokens: TOKENS });
        if let Ok(told) = std::env::var(CHILD) {
            let (leader, first) = told.split_once(' ').unwrap();
            let end = TcpTransport::follower(leader.parse::<SocketAddr>().unwrap(), &options()).unwrap();
            let mut decoder = Decoder::rank(fixture(), plan(), &end, WAIT).unwrap().with_schedule(Schedule::Overlapped);
            for request in &requests[first.parse().unwrap()..] {
                assert_eq!(request.play(&mut decoder).unwrap().tokens, request.engine());
            }
            drop(decoder);
            return end.close(WAIT).unwrap();
        }
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let follower = |first: usize| {
            let child = Command::new(std::env::current_exe().unwrap())
                .args([PROCESSES, "--exact", "--nocapture", "--test-threads", "1"])
                .env(CHILD, format!("{} {first}", listener.local_addr().unwrap()))
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::inherit())
                .spawn()
                .unwrap();
            (Follower(child), TcpTransport::leader(&listener, &options()).unwrap())
        };
        // In the prompt of the second request, at its first token, and far behind it.
        for pass in [3, 8, 60] {
            let what = format!("killed in pass {pass} of the second request");
            let (child, end) = follower(0);
            let (mut child, mut passes) = (Some(child), 0);
            let (request, kill) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let mut leader = Decoder::rank(fixture(), plan(), &end, WAIT).unwrap().with_schedule(Schedule::Overlapped);
            leader.observe(|shown, _| {
                if shown == Shown::Hidden && request.load(Ordering::Relaxed) == 1 && child.is_some() {
                    passes += 1;
                    if passes == pass {
                        child = None;
                        kill.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
            for (number, case) in requests[..3].iter().enumerate() {
                request.store(number, Ordering::Relaxed);
                assert_eq!(case.play(&mut leader).unwrap().tokens, case.engine(), "{what}, request {number}");
                assert_eq!((leader.fallback().is_some(), kill.load(Ordering::Relaxed)), (number > 0, (number > 0) as usize), "{what}, request {number}");
            }
            assert!(matches!(leader.fallback().unwrap().cause, TpError::Unavailable(_)), "{what}: {:?}", leader.fallback());
            drop(leader);

            let (mut child, end) = follower(3);
            let mut leader = Decoder::rank(fixture(), plan(), &end, WAIT).unwrap().with_schedule(Schedule::Overlapped);
            assert_eq!(requests[3].play(&mut leader).unwrap().tokens, requests[3].engine(), "{what}, with a new follower");
            assert_eq!(leader.fallback(), None, "{what}");
            drop(leader);
            end.close(WAIT).unwrap();
            assert!(child.0.wait().unwrap().success(), "{what}: the new follower");
        }
    }
}

/// So that a run without the feature says what it left out.
#[cfg(not(all(target_os = "linux", feature = "rdma")))]
#[test]
fn skipped_without_the_rdma_feature() {
    eprintln!("skipped: the fallback over the RDMA data plane on mock adapters, which needs `--features rdma`");
}

/// Two cables, as ADR-009 has them: the exchanges on one, the mirror on the other. Both ways of posting.
#[cfg(all(target_os = "linux", feature = "rdma"))]
mod over_rdma {
    use super::*;
    use sparkplug_tp::verbs::mock::{self, AdapterSpec, Delivery, Glitch, Net};
    use sparkplug_tp::verbs::{ffi, Posting};
    use sparkplug_tp::{RailSpec, RdmaOptions, RdmaTransport};
    use std::net::TcpListener;

    const POSTINGS: [Posting; 2] = [Posting::Direct, Posting::Proxy { cpu: None }];

    /// `case` on two ranks. `event` gets the cables in front of message `at` of the follower.
    fn on_two_rails(posting: Posting, at: usize, event: impl Fn(&[Net; 2]) + Sync, case: &Case<'_>) -> (Led, Result<Generated, TpError>) {
        let nets = [Net::new(Delivery::Immediate), Net::new(Delivery::Immediate)];
        let options = |label| {
            // Packets so small that every sum and every mirror takes several.
            let spec = AdapterSpec { mtu: ffi::IBV_MTU_256, ..Default::default() };
            let [exchanges, mirror] =
                nets.each_ref().map(|net| RailSpec { gid_index: Some(mock::GID_INDEX), ..RailSpec::new(net.adapter_with(label, spec.clone())) });
            let mut options = RdmaOptions { posting, ..RdmaOptions::new(exchanges, &mailboxes(plan())) };
            options.rails.push(mirror);
            options.mailboxes[mirror_mailbox()..].iter_mut().for_each(|mailbox| mailbox.rail = 1);
            options
        };
        let (zero, one) = (options("zero"), options("one"));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let verbs = mock::verbs();
        let ends = std::thread::scope(|scope| {
            let follower = scope.spawn(|| RdmaTransport::follower(&verbs, address, &one).unwrap());
            [RdmaTransport::leader(&verbs, &listener, &zero).unwrap(), follower.join().unwrap()]
        });
        nets.iter().for_each(|net| net.set_delivery(Delivery::Thread));
        let event = |_, _: &mut [f32]| event(&nets);
        let given = on_two([&ends[0], &Trip::new(&ends[1], at, &event)], Schedule::Overlapped, Sums::RankRoot, WAIT, case);
        drop(ends);
        nets.iter().for_each(|net| net.check().unwrap());
        given
    }

    /// An adapter that fails to write the mirror takes the session with it.
    #[test]
    fn either_rail_may_be_cut() {
        let runs = &golden().runs[5];
        let truth = truth(runs);
        let case = Case { run: &runs[3], truth: &truth, tokens: 100 };
        let want = Unbroken::of(&case);
        for posting in POSTINGS {
            for (rail, at) in [(0, 0), (0, 31), (0, 300), (1, 0), (1, 100)] {
                let what = format!("{posting:?}, rail {rail} cut in front of message {at} of {}", want.messages);
                let (led, other) = on_two_rails(posting, at, |nets| nets[rail].cut(), &case);
                let fall = check(&led, &want, &what);
                assert!(matches!(fall.cause, TpError::Unavailable(_)) && other.is_err(), "{what}: {fall:?}, {other:?}");
            }
        }
    }

    /// Behind a good flag the last packet of a message is missing, or a bit of it is flipped, on either cable. No
    /// transport can see that; gate G-T0 looks for it.
    #[test]
    fn a_message_that_an_adapter_damages_changes_no_bit_of_the_generation() {
        let runs = &golden().runs[5];
        let truth = truth(runs);
        let case = Case { run: &runs[3], truth: &truth, tokens: 100 };
        let want = Unbroken::of(&case);
        for posting in POSTINGS {
            for glitch in [Glitch::TailLost, Glitch::BitFlipped] {
                for (rail, at) in [(0, 0), (0, 31), (0, 300), (1, 0), (1, 100)] {
                    let what = format!("{posting:?}, {glitch:?} on rail {rail} in the first message from number {at} of {} on", want.messages);
                    let (led, other) = on_two_rails(posting, at, |nets| nets[rail].glitch(glitch), &case);
                    said(|fault| matches!(fault, TpError::Damaged { .. }), &check(&led, &want, &what), &other, &what);
                }
            }
        }
    }
}
