//! A toy rank-split decode loop and its fallback to one rank (ADR-009 "Decision details:
//! faults"). It has the three properties of the real step that matter to the transport:
//!
//! - every rank holds all the weights and computes the part of each sublayer that its **rank
//!   view** selects (here: a contiguous range of input columns);
//! - every rank keeps state that never leaves it (here: one vector per exchange point; in the
//!   engine: the GDP state of its heads), so a lost rank takes state with it;
//! - the ranks meet at every exchange point in an all-reduce and then compute the same
//!   non-linearity on the same bits.
//!
//! The leader (rank 0) survives the loss of a follower: followers mirror their state to it
//! every `mirror_every` steps, into two alternating mailboxes (in the engine: the GDP
//! checkpoints of the 64-token grid); after a timeout the leader raises the abort flag, restores
//! every rank's state from the newest mirror all of them delivered, replays the steps since then
//! with all rank views on its own, and goes on alone.
use crate::allreduce::{all_reduce, Algorithm, CHANNELS_PER_POINT};
use crate::transport::{Fabric, Link, Transport};
use crate::TpError;
use std::ops::Range;
use std::time::Duration;

/// A chain of `points` square matrices of size `dim`, split by columns over `world` ranks.
#[derive(Debug, Clone)]
pub struct ToyModel {
    pub dim: usize,
    pub points: usize,
    pub world: usize,
    weights: Vec<f32>,
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn unit(state: &mut u64) -> f32 {
    (splitmix(state) >> 40) as f32 / 8_388_608.0 - 1.0
}

impl ToyModel {
    /// The weights depend on `seed`, `dim` and `points` only: two models that differ in `world` hold the same matrices.
    pub fn new(seed: u64, dim: usize, points: usize, world: usize) -> Self {
        assert!(world >= 1 && points >= 1 && dim >= world && dim % world == 0, "the columns must split evenly");
        let mut s = seed;
        let scale = 1.0 / (dim as f32).sqrt();
        ToyModel { dim, points, world, weights: (0..points * dim * dim).map(|_| unit(&mut s) * scale).collect() }
    }

    fn shard(&self, rank: usize) -> Range<usize> {
        let width = self.dim / self.world;
        rank * width..(rank + 1) * width
    }

    /// Values of one rank's local state.
    pub fn state_len(&self) -> usize {
        self.points * self.dim / self.world
    }

    /// The partial of `rank` at `point`, `W[:, shard] · (x[shard] + state)`, then `state ← (state + x[shard]) / 2`.
    pub fn partial(&self, point: usize, rank: usize, x: &[f32], state: &mut [f32], out: &mut [f32]) {
        let shard = self.shard(rank);
        let width = shard.len();
        let local = &mut state[point * width..(point + 1) * width];
        let matrix = &self.weights[point * self.dim * self.dim..(point + 1) * self.dim * self.dim];
        for (o, row) in out.iter_mut().zip(matrix.chunks_exact(self.dim)) {
            *o = row[shard.clone()].iter().zip(x[shard.clone()].iter()).zip(local.iter()).fold(0f32, |acc, ((&w, &xv), &sv)| acc + w * (xv + sv));
        }
        local.iter_mut().zip(x[shard].iter()).for_each(|(s, &xv)| *s = 0.5 * (*s + xv));
    }

    /// The non-linearity after every all-reduce.
    pub fn squash(y: &mut [f32]) {
        let peak = y.iter().fold(0f32, |m, v| m.max(v.abs()));
        y.iter_mut().for_each(|v| *v /= 1.0 + peak);
    }

    /// The input of `step`: half the previous output, half a value that depends on the step alone.
    pub fn input(&self, step: u64, previous: &[f32]) -> Vec<f32> {
        let mut s = step.wrapping_mul(0xD1B5_4A32_D192_ED03) ^ 0x5EED;
        previous.iter().map(|&p| 0.5 * p + 0.5 * unit(&mut s)).collect()
    }

    /// One step with every rank view computed here and added in rank order.
    fn local_step(&self, states: &mut [Vec<f32>], x: &mut [f32]) {
        let (mut sum, mut part) = (vec![0f32; self.dim], vec![0f32; self.dim]);
        for point in 0..self.points {
            for (rank, state) in states.iter_mut().enumerate() {
                self.partial(point, rank, x, state, &mut part);
                if rank == 0 {
                    sum.copy_from_slice(&part);
                } else {
                    sum.iter_mut().zip(part.iter()).for_each(|(s, &p)| *s += p);
                }
            }
            Self::squash(&mut sum);
            x.copy_from_slice(&sum);
        }
    }

    /// The outputs of `steps` steps computed in one place: what every rank of a faultless run must produce.
    pub fn reference(&self, steps: u64) -> Vec<Vec<f32>> {
        let mut states = vec![vec![0f32; self.state_len()]; self.world];
        let mut out = vec![0f32; self.dim];
        (0..steps)
            .map(|step| {
                let mut x = self.input(step, &out);
                self.local_step(&mut states, &mut x);
                out.clone_from(&x);
                x
            })
            .collect()
    }
}

/// Where a follower's link dies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fault {
    /// The follower that is lost (1..world).
    pub rank: usize,
    pub step: u64,
    /// The exchange point before which the link dies; `points` means after the last exchange of
    /// the step and before the mirror.
    pub point: usize,
}

/// Parameters of a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunConfig {
    pub steps: u64,
    pub algorithm: Algorithm,
    pub link: Link,
    /// Bound of every spin; must exceed the link latency.
    pub timeout: Duration,
    /// Followers mirror their state to the leader after every `mirror_every` steps.
    pub mirror_every: u64,
    pub fault: Option<Fault>,
}

/// How the leader left TP.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fallback {
    /// The step that was running when the exchange failed.
    pub at_step: u64,
    /// The step the state was restored to.
    pub restored_step: u64,
    /// Steps recomputed with all rank views on the leader, the failed step not counted.
    pub replayed_steps: u64,
    /// Replayed outputs that differ from what was emitted before the fault: must be 0.
    pub replay_mismatches: u64,
    pub cause: TpError,
}

/// What the ranks of a run computed.
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    /// The leader's output of every step.
    pub outputs: Vec<Vec<f32>>,
    /// Per follower, the outputs of the steps it completed.
    pub follower_outputs: Vec<Vec<Vec<f32>>>,
    pub fallback: Option<Fallback>,
}

/// The result of a run on the in-process fabric.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// The leader's output of every step.
    pub outputs: Vec<Vec<f32>>,
    /// Per follower, the outputs of the steps it completed.
    pub follower_outputs: Vec<Vec<Vec<f32>>>,
    pub fallback: Option<Fallback>,
    /// Messages and payload bytes the fabric delivered.
    pub puts: u64,
    pub bytes: u64,
}

fn exchange_seq(model: &ToyModel, step: u64, point: usize) -> u64 {
    step * model.points as u64 + point as u64 + 1
}

fn mirror_channel(model: &ToyModel, index: u64) -> usize {
    model.points * CHANNELS_PER_POINT + (index % 2) as usize
}

fn follower(model: &ToyModel, cfg: &RunConfig, t: &dyn Transport, cut: &dyn Fn(usize)) -> Vec<Vec<f32>> {
    let rank = t.rank();
    let mut state = vec![0f32; model.state_len()];
    let (mut out, mut part, mut sum) = (vec![0f32; model.dim], vec![0f32; model.dim], vec![0f32; model.dim]);
    let mut outputs = Vec::new();
    let dies_at = |step: u64, point: usize| cfg.fault == Some(Fault { rank, step, point });
    for step in 0..cfg.steps {
        let mut x = model.input(step, &out);
        for point in 0..model.points {
            if dies_at(step, point) {
                cut(rank);
            }
            model.partial(point, rank, &x, &mut state, &mut part);
            if all_reduce(t, cfg.algorithm, point, exchange_seq(model, step, point), &part, &mut sum, cfg.timeout).is_err() {
                return outputs;
            }
            ToyModel::squash(&mut sum);
            x.copy_from_slice(&sum);
        }
        out.clone_from(&x);
        outputs.push(x);
        if dies_at(step, model.points) {
            cut(rank);
        }
        if (step + 1) % cfg.mirror_every == 0 {
            let index = (step + 1) / cfg.mirror_every;
            if t.put(0, mirror_channel(model, index), index, &state).is_err() {
                return outputs;
            }
        }
    }
    outputs
}

/// The newest mirror index every follower has delivered, with the followers' states at it. The
/// leader has its own state up to index `newest` alone: a follower that finished a step the leader
/// did not may be one mirror ahead, and the one before that is still in its other mailbox.
fn common_mirror(model: &ToyModel, t: &dyn Transport, newest: u64) -> (u64, Vec<Vec<f32>>) {
    let mut delivered: Vec<Vec<(u64, Vec<f32>)>> = Vec::new();
    for src in 1..model.world {
        let mut found = Vec::new();
        for region in 0..2 {
            let mut state = Vec::new();
            if let Some(index) = t.peek(src, mirror_channel(model, region), &mut state).filter(|&index| index <= newest) {
                found.push((index, state));
            }
        }
        delivered.push(found);
    }
    let mut candidates: Vec<u64> = delivered.first().map(|f| f.iter().map(|c| c.0).collect()).unwrap_or_default();
    candidates.sort_unstable_by(|a, b| b.cmp(a));
    for index in candidates {
        let states: Vec<Vec<f32>> = delivered.iter().filter_map(|f| f.iter().find(|c| c.0 == index).map(|c| c.1.clone())).collect();
        if states.len() == delivered.len() {
            return (index, states);
        }
    }
    (0, vec![vec![0f32; model.state_len()]; model.world - 1])
}

fn leader(model: &ToyModel, cfg: &RunConfig, t: &dyn Transport) -> (Vec<Vec<f32>>, Option<Fallback>) {
    let mut state = vec![0f32; model.state_len()];
    // The leader's own state at every mirror: index 0 is the start.
    let mut own_mirrors = vec![state.clone()];
    let (mut part, mut sum) = (vec![0f32; model.dim], vec![0f32; model.dim]);
    let mut outputs: Vec<Vec<f32>> = Vec::new();
    let mut alone: Option<Vec<Vec<f32>>> = None;
    let mut fallback = None;
    let zero = vec![0f32; model.dim];
    for step in 0..cfg.steps {
        let mut x = model.input(step, outputs.last().unwrap_or(&zero));
        if let Some(states) = alone.as_mut() {
            model.local_step(states, &mut x);
            outputs.push(x);
            continue;
        }
        let exchanged = (0..model.points).try_for_each(|point| {
            model.partial(point, 0, &x, &mut state, &mut part);
            all_reduce(t, cfg.algorithm, point, exchange_seq(model, step, point), &part, &mut sum, cfg.timeout)?;
            ToyModel::squash(&mut sum);
            x.copy_from_slice(&sum);
            Ok::<(), TpError>(())
        });
        match exchanged {
            Ok(()) => {
                outputs.push(x);
                if (step + 1) % cfg.mirror_every == 0 {
                    own_mirrors.push(state.clone());
                }
            }
            Err(cause) => {
                // Every wait on every rank ends; the step in flight is discarded.
                t.abort();
                let (index, follower_states) = common_mirror(model, t, own_mirrors.len() as u64 - 1);
                let restored_step = index * cfg.mirror_every;
                let mut states = vec![own_mirrors[index as usize].clone()];
                states.extend(follower_states);
                let mut replay_mismatches = 0;
                for replayed in restored_step..step {
                    let previous = if replayed == 0 { &zero } else { &outputs[replayed as usize - 1] };
                    let mut again = model.input(replayed, previous);
                    model.local_step(&mut states, &mut again);
                    replay_mismatches += u64::from(again.iter().zip(outputs[replayed as usize].iter()).any(|(a, b)| a.to_bits() != b.to_bits()));
                }
                let mut x = model.input(step, outputs.last().unwrap_or(&zero));
                model.local_step(&mut states, &mut x);
                outputs.push(x);
                fallback = Some(Fallback { at_step: step, restored_step, replayed_steps: step - restored_step, replay_mismatches, cause });
                alone = Some(states);
            }
        }
    }
    (outputs, fallback)
}

/// Mailboxes per direction the loop needs, and the FP32 values each must hold.
pub fn mailboxes(model: &ToyModel) -> (usize, usize) {
    (model.points * CHANNELS_PER_POINT + 2, model.dim.max(model.state_len()))
}

/// Runs the toy decode loop on an in-process fabric, one thread per rank.
pub fn run(model: &ToyModel, cfg: &RunConfig) -> Report {
    assert!(cfg.timeout > cfg.link.latency);
    let (channels, capacity) = mailboxes(model);
    let fabric = Fabric::new(model.world, channels, capacity, cfg.link);
    let endpoints: Vec<_> = (0..model.world).map(|rank| fabric.endpoint(rank)).collect();
    let ranks: Vec<&(dyn Transport + Sync)> = endpoints.iter().map(|e| e as _).collect();
    let Outcome { outputs, follower_outputs, fallback } = run_over(model, cfg, &ranks, &|rank| fabric.kill(rank));
    Report { outputs, follower_outputs, fallback, puts: fabric.puts(), bytes: fabric.bytes() }
}

/// Runs the toy decode loop over any transports, one thread per rank: `ranks[r]` is rank `r`'s
/// end, with the [`mailboxes`] of the model. `cut(r)` loses the link of follower `r`; it is called
/// on that follower's thread where [`RunConfig::fault`] says. [`RunConfig::link`] is not used.
pub fn run_over(model: &ToyModel, cfg: &RunConfig, ranks: &[&(dyn Transport + Sync)], cut: &(dyn Fn(usize) + Sync)) -> Outcome {
    assert!(cfg.mirror_every >= 1 && ranks.len() == model.world);
    std::thread::scope(|scope| {
        let handles: Vec<_> = ranks[1..].iter().map(|&t| scope.spawn(move || follower(model, cfg, t, cut))).collect();
        let (outputs, fallback) = leader(model, cfg, ranks[0]);
        Outcome { outputs, follower_outputs: handles.into_iter().map(|h| h.join().expect("follower thread")).collect(), fallback }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(outputs: &[Vec<f32>]) -> Vec<Vec<u32>> {
        outputs.iter().map(|o| o.iter().map(|v| v.to_bits()).collect()).collect()
    }

    fn config(steps: u64, algorithm: Algorithm, fault: Option<Fault>) -> RunConfig {
        // Faultless runs never time out on a loaded machine; faulted runs find out quickly.
        let timeout = if fault.is_some() { Duration::from_millis(150) } else { Duration::from_secs(60) };
        RunConfig { steps, algorithm, link: Link { latency: Duration::ZERO }, timeout, mirror_every: 8, fault }
    }

    #[test]
    fn two_ranks_reproduce_the_reference_bit_for_bit() {
        let model = ToyModel::new(7, 48, 5, 2);
        let want = bits(&model.reference(40));
        for algorithm in [Algorithm::OneShot, Algorithm::Ring] {
            let report = run(&model, &config(40, algorithm, None));
            assert_eq!(bits(&report.outputs), want, "{algorithm:?}: leader");
            assert_eq!(bits(&report.follower_outputs[0]), want, "{algorithm:?}: follower");
            assert_eq!(report.fallback, None);
            // 40 steps × 5 exchange points × 2 writes, and 5 mirrors of the follower's state.
            assert_eq!(report.puts, 40 * 5 * 2 + 5);
            assert_eq!(report.bytes, (40 * 5 * 2 * 48 + 5 * model.state_len() as u64) * 4);
        }
    }

    #[test]
    fn more_ranks_reproduce_their_reference_too() {
        for world in [3usize, 4] {
            let model = ToyModel::new(11, 48, 3, world);
            let want = bits(&model.reference(20));
            for algorithm in [Algorithm::OneShot, Algorithm::Ring] {
                let report = run(&model, &config(20, algorithm, None));
                assert_eq!(bits(&report.outputs), want, "world {world}, {algorithm:?}");
                assert!(report.follower_outputs.iter().all(|f| bits(f) == want));
            }
        }
    }

    #[test]
    fn tp_equals_one_rank_within_a_tolerance_not_bit_for_bit() {
        // The same matrices in a world of one: each row is one sum over all columns instead of
        // two half sums added at the end. The association differs, so the bits do.
        let (split, whole) = (ToyModel::new(7, 48, 5, 2).reference(40), ToyModel::new(7, 48, 5, 1).reference(40));
        let worst = split.iter().flatten().zip(whole.iter().flatten()).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst > 0.0, "the two associations are expected to differ in the last bits");
        assert!(worst < 1e-4, "largest deviation {worst}");
    }

    #[test]
    fn the_leader_survives_a_lost_follower_at_any_point_of_a_step() {
        let model = ToyModel::new(3, 32, 4, 2);
        let want = bits(&model.reference(30));
        for (step, point) in [(0u64, 0usize), (5, 2), (8, 0), (15, 3), (16, 1), (29, 3)] {
            let report = run(&model, &config(30, Algorithm::OneShot, Some(Fault { rank: 1, step, point })));
            assert_eq!(bits(&report.outputs), want, "fault at step {step}, point {point}: the stream of outputs is unchanged");
            let fallback = report.fallback.expect("the leader must have fallen back");
            assert_eq!(
                (fallback.at_step, fallback.restored_step, fallback.replayed_steps),
                (step, step / 8 * 8, step % 8),
                "fault at step {step}, point {point}"
            );
            assert_eq!(fallback.replay_mismatches, 0);
            assert!(matches!(fallback.cause, TpError::Timeout { src: 1, .. }), "{:?}", fallback.cause);
            // The follower stops at the fault. When only the last exchange of the step was
            // cut, it still received the leader's partial and finished that step, correctly.
            let done = report.follower_outputs[0].len();
            assert_eq!(done as u64, step + u64::from(point == model.points - 1), "fault at step {step}, point {point}");
            assert_eq!(bits(&report.follower_outputs[0]), want[..done]);
        }
    }

    #[test]
    fn a_lost_mirror_costs_one_more_interval_of_replay() {
        let model = ToyModel::new(5, 32, 4, 2);
        let want = bits(&model.reference(30));
        // The link dies after the last exchange of step 15 and before the mirror of step 16.
        let report = run(&model, &config(30, Algorithm::OneShot, Some(Fault { rank: 1, step: 15, point: 4 })));
        assert_eq!(bits(&report.outputs), want);
        let fallback = report.fallback.unwrap();
        assert_eq!((fallback.at_step, fallback.restored_step, fallback.replayed_steps, fallback.replay_mismatches), (16, 8, 8, 0));
    }

    #[test]
    fn the_ring_and_three_ranks_fall_back_the_same_way() {
        let model = ToyModel::new(9, 48, 3, 3);
        let want = bits(&model.reference(24));
        for algorithm in [Algorithm::OneShot, Algorithm::Ring] {
            for rank in [1usize, 2] {
                let report = run(&model, &config(24, algorithm, Some(Fault { rank, step: 13, point: 1 })));
                assert_eq!(bits(&report.outputs), want, "{algorithm:?}, follower {rank} lost");
                let fallback = report.fallback.unwrap();
                assert_eq!((fallback.at_step, fallback.restored_step, fallback.replayed_steps, fallback.replay_mismatches), (13, 8, 5, 0));
            }
        }
    }

    /// The leader's end of a link that loses one exchange for the leader alone. The follower has the
    /// leader's part of it, finishes the step and mirrors its state before the leader gives up.
    struct LostBehindTheMirror<'t> {
        end: &'t (dyn Transport + Sync),
        /// The exchange, by its sequence number; then the mailbox and the index of the mirror behind it.
        exchange: u64,
        mirror: (usize, u64),
    }

    impl Transport for LostBehindTheMirror<'_> {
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
            if seq != self.exchange {
                return self.end.get(src, channel, seq, out, timeout);
            }
            let (mailbox, index) = self.mirror;
            let start = std::time::Instant::now();
            while self.end.peek(src, mailbox, &mut Vec::new()) != Some(index) {
                assert!(start.elapsed() < timeout, "the follower did not send mirror {index}");
                std::thread::yield_now();
            }
            Err(TpError::Timeout { src, channel, seq, waited: timeout })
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

    /// The newest mirror of the follower is then one the leader has no state of its own for: the one
    /// before it counts, which is still in the other mailbox.
    #[test]
    fn a_mirror_that_is_ahead_of_the_leader_is_not_restored() {
        let model = ToyModel::new(21, 32, 4, 2);
        let want = bits(&model.reference(20));
        let (channels, capacity) = mailboxes(&model);
        for (mirror_every, step) in [(8u64, 7u64), (8, 15), (3, 11), (1, 0), (1, 6)] {
            let what = format!("a mirror every {mirror_every} steps, the last exchange of step {step} lost");
            let index = (step + 1) / mirror_every;
            let fabric = Fabric::new(2, channels, capacity, Link { latency: Duration::ZERO });
            let (zero, one) = (fabric.endpoint(0), fabric.endpoint(1));
            let leader =
                LostBehindTheMirror { end: &zero, exchange: exchange_seq(&model, step, model.points - 1), mirror: (mirror_channel(&model, index), index) };
            let cfg = RunConfig { mirror_every, ..config(20, Algorithm::OneShot, None) };
            let done = run_over(&model, &cfg, &[&leader, &one], &|_| unreachable!("no fault is planned"));
            assert_eq!(bits(&done.outputs), want, "{what}");
            assert_eq!(done.follower_outputs[0].len() as u64, step + 1, "{what}: the follower finished the step");
            let fallback = done.fallback.expect("the leader must have fallen back");
            let restored = (index - 1) * mirror_every;
            assert_eq!(
                (fallback.at_step, fallback.restored_step, fallback.replayed_steps, fallback.replay_mismatches),
                (step, restored, step - restored, 0),
                "{what}"
            );
        }
    }

    /// The same loss on a transport that tells the leader, instead of leaving it to its timeout.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_severed_tcp_link_falls_back_the_same_way() {
        use crate::tcp::{TcpOptions, TcpTransport};
        let model = ToyModel::new(3, 32, 4, 2);
        let want = bits(&model.reference(30));
        let (channels, capacity) = mailboxes(&model);
        for (step, point) in [(0u64, 0usize), (13, 2), (15, 4), (29, 3)] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let (addr, options) = (listener.local_addr().unwrap(), TcpOptions::new(channels, capacity));
            let (a, b) = std::thread::scope(|scope| {
                let b = scope.spawn(|| TcpTransport::follower(addr, &options).unwrap());
                (TcpTransport::leader(&listener, &options).unwrap(), b.join().unwrap())
            });
            // Long: the loss must be found by the news of it.
            let cfg = RunConfig { timeout: Duration::from_secs(60), ..config(30, Algorithm::OneShot, Some(Fault { rank: 1, step, point })) };
            let done = run_over(&model, &cfg, &[&a, &b], &|_| b.sever());
            assert_eq!(bits(&done.outputs), want, "fault at step {step}, point {point}");
            let fallback = done.fallback.expect("the leader must have fallen back");
            assert_eq!(fallback.replay_mismatches, 0);
            assert!(matches!(&fallback.cause, TpError::Unavailable(why) if why.contains("rank 1 is gone")), "{:?}", fallback.cause);
        }
    }

    #[test]
    fn link_latency_changes_the_time_not_the_result() {
        let model = ToyModel::new(13, 16, 2, 2);
        let want = bits(&model.reference(6));
        let cfg = RunConfig { link: Link { latency: Duration::from_millis(3) }, ..config(6, Algorithm::OneShot, None) };
        let start = std::time::Instant::now();
        let report = run(&model, &cfg);
        assert_eq!(bits(&report.outputs), want);
        assert!(start.elapsed() >= 6 * 2 * Duration::from_millis(3), "12 exchanges of at least one latency each");
    }
}
