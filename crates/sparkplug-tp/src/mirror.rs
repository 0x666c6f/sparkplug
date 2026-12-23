//! The mirror of the recurrent state: what lets the leader finish a request after its follower is
//! lost (ADR-009 "Fallback to TP = 1").
//!
//! Two ranks have all state of a request in common but one part. Of the recurrent state of the GDP
//! mixers each computes the half of its own heads, and a follower that is gone takes its half with
//! it. So the follower sends it to the leader at every multiple of [`GRID`] tokens, and the leader
//! keeps its own half of the same moment until the other has come. The two are a [`Checkpoint`], from
//! which it can replay the tokens since.
//!
//! - **Sequence.** The mirror has [`REGIONS`] mailboxes of its own, one for the even grid points and one
//!   for the odd ones. The flag value has the number of the request above that of the grid point: a
//!   transport serves many requests, and the last mirror of one must not pass for the first of the next.
//! - **It has until the next one may be due.** It travels beside the exchanges, on a rail of its own, and
//!   nobody waits for it at first. But in front of a pass that may reach the next grid point the leader
//!   has to have it ([`Mirror::collect`]): it waits for it as for an exchange, and a wait that runs out is
//!   a fault. Without this rule nothing bounds the replay: the exchanges can go on over one rail for as
//!   long as they like while the other delivers nothing.
//! - **So a replay has at most 63 tokens** if the last mirror has arrived, and otherwise 127, as ADR-009
//!   has it. Behind a prefill window that is longer than the grid, the window rounded up to the grid
//!   takes the place of the 64.
//! - **A region is free when it is written again.** The follower reaches a grid point only in a pass
//!   that the leader began with the mirror before in hand.
//! - **After a fault** the leader looks for the last one too ([`Mirror::newest`]): it may have arrived
//!   without having been collected, and the memory is the leader's own.
//! - **Each has a seal** ([`crate::seal`]), with the witness of the grid point. One that was damaged, or
//!   that a follower sent which had gone another way, is as good as none: a fault when it is due, and
//!   after a fault the one before it counts.
use crate::fixture::size::*;
use crate::rankops::half;
use crate::seal::{self, Witness};
use crate::step::GdpState;
use crate::transport::Transport;
use crate::TpError;
use std::ops::Range;
use std::time::Duration;

/// Tokens between two mirrors: the grid of the GDP checkpoints of the prefix cache (ADR-006).
pub const GRID: usize = 64;
/// Mailboxes of the mirror, from the follower to the leader.
pub const REGIONS: usize = 2;
/// What the follower mirrors, in 32-bit words: a rank's half of the state in FP32, and of the
/// convolution inputs in BF16.
pub const WORDS: usize = STATE / 2 + INPUTS / 4;
/// The size of one message: that and its seal.
pub const MESSAGE: usize = WORDS + seal::WORDS;

const STATE: usize = GDP_HEADS * DV * DK;
const INPUTS: usize = CHANNELS * (CONV - 1);

/// The recurrent state of a request behind its first `tokens` tokens.
#[derive(Debug, Clone, PartialEq)]
pub struct Checkpoint {
    pub tokens: usize,
    pub gdp: GdpState,
}

impl Checkpoint {
    /// The leader's half with the follower's.
    fn joined(&self, words: &[f32]) -> Checkpoint {
        let mut whole = self.clone();
        unpack(words, 1, &mut whole.gdp);
        whole
    }
}

/// One rank's end of the mirror.
pub struct Mirror<'t> {
    transport: &'t dyn Transport,
    /// The first of its [`REGIONS`] mailboxes.
    first: usize,
    /// The number of the request, from 1.
    request: u64,
    /// The newest state of which the leader has both halves.
    whole: Checkpoint,
    /// The leader's own half at the grid point after that, and its witness there, until the
    /// follower's has come.
    pending: Option<(Checkpoint, Witness)>,
}

impl<'t> Mirror<'t> {
    /// `transport` has the mailboxes `first..first + `[`REGIONS`], of [`MESSAGE`] values each.
    pub fn new(transport: &'t dyn Transport, first: usize) -> Mirror<'t> {
        Mirror { transport, first, request: 0, whole: Checkpoint { tokens: 0, gdp: GdpState::new(&(0..GDP_HEADS)) }, pending: None }
    }

    /// Starts a request, on both ranks: its state is empty, and that both know.
    pub fn begin(&mut self) {
        *self = Mirror { request: self.request + 1, ..Mirror::new(self.transport, self.first) };
    }

    /// The mailbox and the flag value of the mirror behind `tokens` tokens.
    fn address(&self, tokens: usize) -> (usize, u64) {
        let point = tokens / GRID;
        (self.first + point % REGIONS, self.request << 32 | point as u64)
    }

    /// Takes this rank's state at a grid point, the last one that a pass has reached, and its witness.
    /// The follower sends its half, the leader keeps its own.
    pub fn record(&mut self, tokens: usize, gdp: &GdpState, witness: Witness) -> Result<(), TpError> {
        assert!(tokens > 0 && tokens % GRID == 0, "{tokens} tokens are no grid point");
        if self.transport.rank() == 0 {
            let before = self.pending.replace((Checkpoint { tokens, gdp: gdp.clone() }, witness));
            assert!(before.is_none(), "a grid point is passed without the mirror of the one before");
            return Ok(());
        }
        let (channel, seq) = self.address(tokens);
        let mut message = pack(gdp, 1);
        seal::close(&mut message, seq, witness);
        self.transport.put(0, channel, seq, &message)
    }

    /// In front of a pass that takes the request to `reach` tokens at most. If that may be the next grid
    /// point, the leader needs the mirror of the last one now: it waits for it up to `timeout`, and goes
    /// no further without it. The follower has nothing to do here.
    pub fn collect(&mut self, reach: usize, timeout: Duration) -> Result<(), TpError> {
        let Some((own, witness)) = self.pending.as_ref().filter(|(own, _)| reach >= own.tokens + GRID) else { return Ok(()) };
        let (channel, seq) = self.address(own.tokens);
        let mut message = [0.0; MESSAGE];
        self.transport.get(1, channel, seq, &mut message, timeout)?;
        self.whole = own.joined(seal::open(&message, 1, channel, seq, *witness)?);
        self.pending = None;
        Ok(())
    }

    /// On the leader, after a fault: the newest state with both halves behind no more than `at`
    /// tokens. Works after an abort. A pass that failed may have crossed a grid point past `at`;
    /// that state belongs to tokens that nobody was given.
    pub fn newest(&self, at: usize) -> Checkpoint {
        if let Some((own, witness)) = self.pending.as_ref().filter(|(own, _)| own.tokens <= at) {
            let (channel, seq) = self.address(own.tokens);
            let mut message = Vec::new();
            if self.transport.peek(1, channel, &mut message) == Some(seq) && message.len() == MESSAGE {
                if let Ok(words) = seal::open(&message, 1, channel, seq, *witness) {
                    return own.joined(words);
                }
            }
        }
        self.whole.clone()
    }
}

/// Where the state of rank `rank`'s heads lies in [`GdpState::s`].
fn state_of(rank: usize) -> Range<usize> {
    let heads = half(rank, GDP_HEADS);
    heads.start * DV * DK..heads.end * DV * DK
}

/// Where the convolution inputs of rank `rank`'s heads lie in [`GdpState::conv`].
fn inputs_of(rank: usize) -> impl Iterator<Item = usize> {
    let heads = half(rank, GDP_HEADS);
    (0..INPUTS).filter(move |i| heads.contains(&GdpState::head_of(i / (CONV - 1))))
}

/// Rank `rank`'s half of `gdp` as [`WORDS`] words: the state, then the convolution inputs, two to a
/// word. Those are BF16 already.
fn pack(gdp: &GdpState, rank: usize) -> Vec<f32> {
    let inputs: Vec<u32> = inputs_of(rank).map(|i| gdp.conv[i].to_bits()).collect();
    debug_assert!(inputs.iter().all(|bits| bits & 0xffff == 0), "a convolution input is not BF16");
    let pairs = inputs.chunks(2).map(|pair| f32::from_bits(pair[0] >> 16 | pair[1]));
    gdp.s[state_of(rank)].iter().copied().chain(pairs).collect()
}

/// Puts what [`pack`] made of rank `rank`'s half in its place in `gdp`.
fn unpack(words: &[f32], rank: usize, gdp: &mut GdpState) {
    let (state, pairs) = words.split_at(STATE / 2);
    gdp.s[state_of(rank)].copy_from_slice(state);
    let inputs = pairs.iter().flat_map(|pair| [pair.to_bits() << 16, pair.to_bits() & 0xffff_0000]);
    for (i, bits) in inputs_of(rank).zip(inputs) {
        gdp.conv[i] = f32::from_bits(bits);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rankops::{to_bf16, Rng};
    use crate::rankview::{Geometry, MoeSplit, Plan};
    use crate::transport::{Fabric, Link, MockEndpoint};
    use std::sync::Arc;

    const WAIT: Duration = Duration::from_secs(20);
    /// A mailbox in front of those of the mirror, so that `first` is not 0.
    const FIRST: usize = 1;

    fn fabric() -> (Arc<Fabric>, [MockEndpoint; 2]) {
        let fabric = Fabric::new(2, FIRST + REGIONS, MESSAGE, Link { latency: Duration::ZERO });
        let ends = [0, 1].map(|rank| fabric.endpoint(rank));
        (fabric, ends)
    }

    /// The whole state of request `request` behind `tokens` tokens: another one for each.
    fn state(request: u64, tokens: usize) -> GdpState {
        if tokens == 0 {
            return GdpState::new(&(0..GDP_HEADS));
        }
        let mut rng = Rng::new(request << 32 | tokens as u64);
        GdpState { s: rng.vector(STATE, 1.0), conv: rng.vector(INPUTS, 1.0).into_iter().map(to_bf16).collect() }
    }

    /// The witness of two ranks that are in step in request `request` behind `tokens` tokens.
    fn witness(request: u64, tokens: usize) -> Witness {
        let mut witness = Witness::default();
        witness.fold([request as u32, tokens as u32]);
        witness
    }

    /// What rank `rank` has of it.
    fn view(whole: &GdpState, rank: usize) -> GdpState {
        let mut view = GdpState { s: vec![f32::NAN; STATE], conv: vec![f32::NAN; INPUTS] };
        unpack(&pack(whole, rank), rank, &mut view);
        view
    }

    #[test]
    fn a_message_is_a_ranks_half_and_has_the_size_that_the_plan_counts() {
        let plan = Plan::new(Geometry::TINY_FIXTURE, MoeSplit::Hidden);
        assert_eq!((4 * WORDS as u64, 2 * plan.state().gdp_rank_bytes), (plan.state().gdp_rank_bytes, plan.state().gdp_slot_bytes));
        let whole = state(1, 64);
        for rank in [0, 1] {
            let words = pack(&whole, rank);
            assert_eq!(words.len(), WORDS);
            let view = view(&whole, rank);
            let heads = half(rank, GDP_HEADS);
            // Its own heads bit for bit, and nothing of the others.
            let own = |mine: &[f32], all: &[f32], head_of: &dyn Fn(usize) -> usize| {
                mine.iter().zip(all).enumerate().all(|(i, (a, b))| if heads.contains(&head_of(i)) { a.to_bits() == b.to_bits() } else { a.is_nan() })
            };
            assert!(own(&view.s, &whole.s, &|i| i / (DV * DK)), "rank {rank}: state");
            assert!(own(&view.conv, &whole.conv, &|i| GdpState::head_of(i / (CONV - 1))), "rank {rank}: convolution inputs");
            // The halves are the whole.
            let mut both = view;
            unpack(&pack(&whole, 1 - rank), 1 - rank, &mut both);
            assert_eq!(both, whole);
        }
    }

    /// The protocol without a decoder: passes of any length, a mirror that arrives any number of
    /// passes after it was sent, a fault in front of any pass.
    #[test]
    fn the_leader_always_has_a_state_to_go_back_to() {
        // The most rows of a pass: a decode step, a window of the fixture, a window longer than the grid.
        for window in [3usize, 16, 1_024] {
            // The longest replay with the last mirror, and without it.
            let mut longest = [0; 2];
            for seed in 0..100 {
                let mut rng = Rng::new(seed);
                let (_fabric, [a, b]) = fabric();
                let (mut leader, mut follower) = (Mirror::new(&a, FIRST), Mirror::new(&b, FIRST));
                for request in 1..=3 {
                    leader.begin();
                    follower.begin();
                    let mut send = |tokens: usize| follower.record(tokens, &view(&state(request, tokens), 1), witness(request, tokens)).unwrap();
                    // The tokens given, the grid points mirrored, and the pass in front of which the
                    // last mirror arrives.
                    let (mut at, mut points, mut arrives) = (0, vec![0], None);
                    for pass in 0..80 {
                        if arrives.is_some_and(|due| due <= pass) {
                            arrives = None;
                            send(points[points.len() - 1]);
                        }
                        // A fault here, or in the wait for a mirror that is late.
                        let missing = arrives.is_some() as usize;
                        let tokens = points[points.len() - 1 - missing];
                        assert_eq!(leader.newest(at), Checkpoint { tokens, gdp: state(request, tokens) }, "request {request}, {at} tokens");
                        longest[missing] = longest[missing].max(at - tokens);
                        // The pass. Some of its rows are kept.
                        let rows = 1 + rng.below(window as u64) as usize;
                        if missing > 0 && (at + rows) / GRID > at / GRID {
                            arrives = None;
                            send(points[points.len() - 1]);
                        }
                        leader.collect(at + rows, WAIT).unwrap();
                        let kept = 1 + rng.below(rows as u64) as usize;
                        let point = (at + kept) / GRID * GRID;
                        if point > at {
                            leader.record(point, &view(&state(request, point), 0), witness(request, point)).unwrap();
                            points.push(point);
                            arrives = Some(pass + 1 + rng.below(70) as usize);
                        }
                        at += kept;
                    }
                    assert!(points.len() > 1);
                    // A mirror that is still on its way arrives in the next request, in front of its own.
                    if arrives.is_some() {
                        send(points[points.len() - 1]);
                    }
                }
            }
            let without = window.div_ceil(GRID) * GRID + GRID - 1;
            assert!(longest[0] == 63 && longest[1] <= without && (window > GRID || longest[1] == 127), "up to {window} rows: {longest:?}, {without}");
        }
    }

    #[test]
    fn a_late_mirror_is_a_fault_and_one_that_is_not_late_is_none() {
        let (fabric, [a, _]) = fabric();
        let mut leader = Mirror::new(&a, FIRST);
        leader.begin();
        leader.record(64, &view(&state(1, 64), 0), witness(1, 64)).unwrap();
        leader.collect(127, WAIT).unwrap();
        let late = leader.collect(128, Duration::from_millis(5));
        assert!(matches!(late, Err(TpError::Timeout { src: 1, channel, seq, .. }) if (channel, seq) == (FIRST + 1, 1 << 32 | 1)), "{late:?}");
        // The wait ends with the link.
        fabric.sever();
        assert!(matches!(leader.collect(128, WAIT), Err(TpError::Unavailable(_))));
        assert_eq!(leader.newest(127), Checkpoint { tokens: 0, gdp: state(1, 0) });
    }

    #[test]
    fn after_a_fault_the_leader_still_finds_a_mirror_that_arrived() {
        let (_fabric, [a, b]) = fabric();
        let (mut leader, mut follower) = (Mirror::new(&a, FIRST), Mirror::new(&b, FIRST));
        leader.begin();
        follower.begin();
        for tokens in [64, 128] {
            leader.collect(tokens, WAIT).unwrap();
            leader.record(tokens, &view(&state(1, tokens), 0), witness(1, tokens)).unwrap();
            follower.record(tokens, &view(&state(1, tokens), 1), witness(1, tokens)).unwrap();
        }
        a.abort();
        assert_eq!(leader.collect(192, WAIT), Err(TpError::Aborted));
        assert_eq!(follower.record(192, &view(&state(1, 192), 1), witness(1, 192)), Err(TpError::Aborted));
        // The pass that failed had crossed the grid point; the request had not.
        assert_eq!(leader.newest(127), Checkpoint { tokens: 64, gdp: state(1, 64) });
        assert_eq!(leader.newest(128), Checkpoint { tokens: 128, gdp: state(1, 128) });
    }

    /// The second mirror was damaged on its way, or its sender has gone another way.
    #[test]
    fn a_mirror_behind_a_wrong_seal_is_as_good_as_none() {
        let (channel, seq) = (FIRST, 1 << 32 | 2);
        let faults = [(1, witness(1, 128), TpError::Damaged { src: 1, channel, seq }), (0, witness(1, 127), TpError::Diverged { src: 1, channel, seq })];
        for (flip, theirs, fault) in faults {
            let (_fabric, [a, b]) = fabric();
            let (mut leader, mut follower) = (Mirror::new(&a, FIRST), Mirror::new(&b, FIRST));
            leader.begin();
            follower.begin();
            leader.record(64, &view(&state(1, 64), 0), witness(1, 64)).unwrap();
            follower.record(64, &view(&state(1, 64), 1), witness(1, 64)).unwrap();
            leader.collect(128, WAIT).unwrap();
            leader.record(128, &view(&state(1, 128), 0), witness(1, 128)).unwrap();
            let mut message = pack(&state(1, 128), 1);
            seal::close(&mut message, seq, theirs);
            message[7] = f32::from_bits(message[7].to_bits() ^ flip);
            b.put(0, channel, seq, &message).unwrap();
            // Nobody has looked at it before it is due.
            leader.collect(191, WAIT).unwrap();
            assert_eq!(leader.collect(192, WAIT), Err(fault));
            assert_eq!(leader.newest(191), Checkpoint { tokens: 64, gdp: state(1, 64) });
        }
    }

    /// A request ends with a mirror that the leader never took. The next one reaches the same grid
    /// point, and what lies in the region is the state of another text.
    #[test]
    fn a_mirror_of_the_request_before_is_not_taken_for_one_of_this() {
        let (_fabric, [a, b]) = fabric();
        let (mut leader, mut follower) = (Mirror::new(&a, FIRST), Mirror::new(&b, FIRST));
        leader.begin();
        follower.begin();
        leader.record(64, &view(&state(1, 64), 0), witness(1, 64)).unwrap();
        follower.record(64, &view(&state(1, 64), 1), witness(1, 64)).unwrap();
        leader.begin();
        follower.begin();
        leader.record(64, &view(&state(2, 64), 0), witness(2, 64)).unwrap();
        assert!(matches!(leader.collect(128, Duration::ZERO), Err(TpError::Timeout { .. })));
        assert_eq!(leader.newest(127), Checkpoint { tokens: 0, gdp: state(2, 0) });
        follower.record(64, &view(&state(2, 64), 1), witness(2, 64)).unwrap();
        assert_eq!(leader.newest(127), Checkpoint { tokens: 64, gdp: state(2, 64) });
        leader.collect(128, WAIT).unwrap();
        assert_eq!(leader.newest(128), Checkpoint { tokens: 64, gdp: state(2, 64) });
    }
}
