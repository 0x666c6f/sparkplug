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
//! every `checkpoint_every` steps, into two alternating mailboxes; after a timeout the leader
//! raises the abort flag, restores every rank's state from the newest checkpoint all of them
//! delivered, replays the steps since then with all rank views on its own, and goes on alone.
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
    /// the step and before the checkpoint.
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
    /// Followers mirror their state to the leader after every `checkpoint_every` steps.
    pub checkpoint_every: u64,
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

/// The result of a run.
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

fn checkpoint_channel(model: &ToyModel, index: u64) -> usize {
    model.points * CHANNELS_PER_POINT + (index % 2) as usize
}

fn follower(model: &ToyModel, cfg: &RunConfig, fabric: &Fabric, t: &dyn Transport) -> Vec<Vec<f32>> {
    let rank = t.rank();
    let mut state = vec![0f32; model.state_len()];
    let (mut out, mut part, mut sum) = (vec![0f32; model.dim], vec![0f32; model.dim], vec![0f32; model.dim]);
    let mut outputs = Vec::new();
    let dies_at = |step: u64, point: usize| cfg.fault == Some(Fault { rank, step, point });
    for step in 0..cfg.steps {
        let mut x = model.input(step, &out);
        for point in 0..model.points {
            if dies_at(step, point) {
                fabric.kill(rank);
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
            fabric.kill(rank);
        }
        if (step + 1) % cfg.checkpoint_every == 0 {
            let index = (step + 1) / cfg.checkpoint_every;
            if t.put(0, checkpoint_channel(model, index), index, &state).is_err() {
                return outputs;
            }
        }
    }
    outputs
}

/// The newest checkpoint index every follower has delivered, with the followers' states at it.
fn common_checkpoint(model: &ToyModel, t: &dyn Transport) -> (u64, Vec<Vec<f32>>) {
    let mut delivered: Vec<Vec<(u64, Vec<f32>)>> = Vec::new();
    for src in 1..model.world {
        let mut found = Vec::new();
        for region in 0..2 {
            let mut state = Vec::new();
            if let Some(index) = t.peek(src, checkpoint_channel(model, region), &mut state) {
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
    // The leader's own state at every checkpoint: index 0 is the start.
    let mut own_checkpoints = vec![state.clone()];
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
                if (step + 1) % cfg.checkpoint_every == 0 {
                    own_checkpoints.push(state.clone());
                }
            }
            Err(cause) => {
                // Every wait on every rank ends; the step in flight is discarded.
                t.abort();
                let (index, follower_states) = common_checkpoint(model, t);
                let restored_step = index * cfg.checkpoint_every;
                let mut states = vec![own_checkpoints[index as usize].clone()];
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

/// Runs the toy decode loop on an in-process fabric, one thread per rank.
pub fn run(model: &ToyModel, cfg: &RunConfig) -> Report {
    assert!(cfg.checkpoint_every >= 1 && cfg.timeout > cfg.link.latency);
    let fabric = Fabric::new(model.world, model.points * CHANNELS_PER_POINT + 2, model.dim.max(model.state_len()), cfg.link);
    let (leader_result, follower_outputs) = std::thread::scope(|scope| {
        let handles: Vec<_> = (1..model.world)
            .map(|rank| {
                let endpoint = fabric.endpoint(rank);
                let fabric = &fabric;
                scope.spawn(move || follower(model, cfg, fabric, &endpoint))
            })
            .collect();
        let leader_result = leader(model, cfg, &fabric.endpoint(0));
        (leader_result, handles.into_iter().map(|h| h.join().expect("follower thread")).collect::<Vec<_>>())
    });
    Report { outputs: leader_result.0, follower_outputs, fallback: leader_result.1, puts: fabric.puts(), bytes: fabric.bytes() }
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
        RunConfig { steps, algorithm, link: Link { latency: Duration::ZERO }, timeout, checkpoint_every: 8, fault }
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
            // 40 steps × 5 exchange points × 2 writes, and 5 checkpoints of the follower's state.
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
    fn a_lost_checkpoint_costs_one_more_interval_of_replay() {
        let model = ToyModel::new(5, 32, 4, 2);
        let want = bits(&model.reference(30));
        // The link dies after the last exchange of step 15 and before the checkpoint of step 16.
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
