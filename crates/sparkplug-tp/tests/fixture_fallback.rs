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
//! - **And TP = 2 comes back** for a later request, over a new link to a new follower.
mod common;

use common::*;
use sparkplug_tp::fixture::size::D;
use sparkplug_tp::mirror::{self, GRID};
use sparkplug_tp::rankops::Rng;
use sparkplug_tp::step::{mailboxes, Decoder, Fallback, Generated, KvRow, Schedule, Shown, State, Sums};
use sparkplug_tp::{TpError, Transport};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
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
    /// Messages that a follower sends for the case: one per exchange and one per grid point.
    messages: usize,
}

impl Unbroken {
    fn of(case: &Case<'_>) -> Unbroken {
        let (logits, exchanges) = (Mutex::new(Vec::new()), AtomicUsize::new(0));
        let mut decoder = Decoder::one(fixture(), plan(), Sums::RankRoot);
        decoder.observe(|shown, values| match shown {
            Shown::Logits => logits.lock().unwrap().push(digest(bits(values))),
            Shown::Point(_) => _ = exchanges.fetch_add(1, Ordering::Relaxed),
            _ => {}
        });
        let out = case.play(&mut decoder).unwrap();
        let (state, position) = (digest_of(decoder.state()), decoder.state().position);
        drop(decoder);
        Unbroken { out, state, logits: logits.into_inner().unwrap(), messages: exchanges.into_inner() + position / GRID }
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
    std::thread::scope(|scope| {
        let [zero, one] = ranks;
        let follower = scope.spawn(move || case.play(&mut Decoder::rank(fixture(), plan(), one, WAIT).unwrap().with_schedule(schedule)));
        let logits = Mutex::new(Vec::new());
        let mut leader = Decoder::rank(fixture(), plan(), zero, timeout).unwrap().with_schedule(schedule).with_sums_alone(alone);
        leader.observe(|shown, values| {
            if shown == Shown::Logits && values.iter().all(|v| !v.is_nan()) {
                logits.lock().unwrap().push(digest(bits(values)));
            }
        });
        let out = case.play(&mut leader).unwrap();
        let (fallback, state) = (leader.fallback().cloned(), digest_of(leader.state()));
        drop(leader);
        (Led { out, fallback, state, logits: logits.into_inner().unwrap() }, follower.join().unwrap())
    })
}

/// Holds a leader that was left alone, and added on in the order of two ranks, to one rank that
/// never had a peer. Returns how it fell back.
fn check(led: &Led, want: &Unbroken, what: &str) -> Fallback {
    assert_eq!(led.out, want.out, "{what}");
    assert_eq!(led.state, want.state, "{what}: the state at the end");
    assert!(!led.logits.is_empty() && want.logits.ends_with(&led.logits), "{what}: the logits since the leader is alone");
    let fallback = led.fallback.clone().unwrap_or_else(|| panic!("{what}: the leader did not notice"));
    let Fallback { position, restored, changed, .. } = fallback;
    assert!(restored % GRID == 0 && restored <= position && position - restored < 2 * GRID, "{what}: {fallback:?}");
    assert_eq!(changed, 0, "{what}: the replay wrote other KV rows than two ranks did");
    fallback
}

/// How a follower ended that the leader has given up. If the last messages of the leader still reached
/// it, it does not know: then it has the whole generation too.
fn ended<'a>(other: &'a Result<Generated, TpError>, want: &Unbroken) -> Option<&'a TpError> {
    other.as_ref().inspect(|out| assert_eq!(**out, want.out, "the follower")).err()
}

/// Rank 1's end of a link. In front of its message number `at`, from 0, something happens: `event` gets
/// the mailbox that the message is for.
struct Trip<'t> {
    end: &'t dyn Transport,
    at: usize,
    sent: AtomicUsize,
    event: &'t (dyn Fn(usize) + Sync),
}

impl<'t> Trip<'t> {
    fn new(end: &'t dyn Transport, at: usize, event: &'t (dyn Fn(usize) + Sync)) -> Trip<'t> {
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
        if self.sent.fetch_add(1, Ordering::Relaxed) == self.at {
            (self.event)(channel);
        }
        self.end.put(dst, channel, seq, payload)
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
                let cut = |mailbox| {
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
            // The leader misses a mirror only if it was the last message of a pass, and with a drafter it
            // never is: the drafts come after it.
            for (at, mailbox, Fallback { position, restored, .. }) in &falls {
                let missing = *mailbox >= mirror_mailbox() && run.drafts == 0;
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
    let [alone, replayed, changed] = [0; 3].map(AtomicUsize::new);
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
                let cut = |_| fabric.sever();
                let (led, _) = on_two([&fabric.endpoint(0), &Trip::new(&fabric.endpoint(1), at, &cut)], schedule, sums, WAIT, &case);
                assert_eq!(led.out.tokens, case.engine(), "{what}: other tokens than the engine's");
                if sums == Sums::RankRoot {
                    check(&led, &want, &what);
                    continue;
                }
                let fall = led.fallback.unwrap();
                alone.fetch_add((run.prompt + TOKENS - fall.position - 1).min(TOKENS), Ordering::Relaxed);
                replayed.fetch_add(fall.position - fall.restored, Ordering::Relaxed);
                changed.fetch_add(fall.changed, Ordering::Relaxed);
            }
        }
    });
    let [alone, replayed, changed] = [alone, replayed, changed].map(AtomicUsize::into_inner);
    println!("as built: {alone} of {} tokens given alone, {replayed} replayed with {changed} other KV rows", 80 * TOKENS);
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
            let kill = |_| silent.kill(1);
            let patience = Duration::from_millis(300);
            let (led, other) = on_two([&silent.endpoint(0), &Trip::new(&silent.endpoint(1), at, &kill)], schedule, Sums::RankRoot, patience, &case);
            let fall = check(&led, &want, &what);
            assert!(matches!(fall.cause, TpError::Timeout { src: 1, waited, .. } if waited >= patience), "{what}: {fall:?}");
            assert!(matches!(ended(&other, &want), None | Some(TpError::Aborted)), "{what}: {other:?}");

            let fabric = fabric(plan());
            let give_up = |_| fabric.endpoint(1).abort();
            let (led, other) = on_two([&fabric.endpoint(0), &Trip::new(&fabric.endpoint(1), at, &give_up)], schedule, Sums::RankRoot, WAIT, &case);
            assert_eq!((check(&led, &want, &what).cause, other), (TpError::Aborted, Err(TpError::Aborted)), "{what}");
        }
    }
}

/// One value of one sum is wrong on the leader, in a row of the prompt, and nothing notices. The replay
/// writes the KV row that came of it anew and counts it, so a count of none means something elsewhere.
#[test]
fn a_replay_corrects_a_kv_row_and_counts_it() {
    let runs = &golden().runs[5];
    let truth = truth(runs);
    let case = Case { run: &runs[0], truth: &truth, tokens: 16 };
    let want = Unbroken::of(&case);
    let fabric = fabric(plan());
    let cut = |_| fabric.sever();
    let [zero, one] = [0, 1].map(|rank| fabric.endpoint(rank));
    // In the pass over the rows from 96 on.
    let one = Trip::new(&one, 33, &cut);
    std::thread::scope(|scope| {
        scope.spawn(|| case.play(&mut Decoder::rank(fixture(), plan(), &one, WAIT).unwrap()));
        let mut leader = Decoder::rank(fixture(), plan(), &zero, WAIT).unwrap().with_sums_alone(Sums::RankRoot);
        let mut passes = 0;
        leader.observe(move |shown, values| {
            passes += (shown == Shown::Point(0)) as usize;
            if shown == Shown::Point(0) && passes == 5 {
                // Row 70: the pass began at 64, a grid point.
                values[6 * D] += 1.0;
            }
        });
        let out = case.play(&mut leader).unwrap();
        let Fallback { position, restored, changed, .. } = *leader.fallback().unwrap();
        assert_eq!((position, restored, changed), (96, 64, 1));
        assert_eq!((out, digest_of(leader.state())), (want.out, want.state));
    });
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
                let cut = |_| ends[rank].sever();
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

/// Two cables, as ADR-009 has them: the exchanges on one, the mirror on the other. Either is cut, under
/// both ways of posting. An adapter that fails to write the mirror takes the session with it.
#[cfg(all(target_os = "linux", feature = "rdma"))]
#[test]
fn either_rail_may_be_cut() {
    use sparkplug_tp::verbs::mock::{self, Delivery, Net};
    use sparkplug_tp::verbs::Posting;
    use sparkplug_tp::{RailSpec, RdmaOptions, RdmaTransport};
    use std::net::TcpListener;
    let runs = &golden().runs[5];
    let truth = truth(runs);
    let case = Case { run: &runs[3], truth: &truth, tokens: 100 };
    let want = Unbroken::of(&case);
    for posting in [Posting::Direct, Posting::Proxy { cpu: None }] {
        for (rail, at) in [(0, 0), (0, 31), (0, 300), (1, 0), (1, 100)] {
            let what = format!("{posting:?}, rail {rail} cut in front of message {at} of {}", want.messages);
            let nets = [Net::new(Delivery::Immediate), Net::new(Delivery::Immediate)];
            let options = |label| {
                let [exchanges, mirror] = nets.each_ref().map(|net| RailSpec { gid_index: Some(mock::GID_INDEX), ..RailSpec::new(net.adapter(label)) });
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
            let cut = |_| nets[rail].cut();
            let (led, other) = on_two([&ends[0], &Trip::new(&ends[1], at, &cut)], Schedule::Overlapped, Sums::RankRoot, WAIT, &case);
            let fall = check(&led, &want, &what);
            assert!(matches!(fall.cause, TpError::Unavailable(_)) && other.is_err(), "{what}: {fall:?}, {other:?}");
            drop(ends);
            nets.iter().for_each(|net| net.check().unwrap());
        }
    }
}
