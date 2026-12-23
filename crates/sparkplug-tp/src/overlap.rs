//! The ConnectX-7 timing and overlap simulator: what the exchanges of a TP = 2 step cost when
//! the kernels of the two ranks and the link between them are put on one time axis.
//!
//! [`crate::projection`] prices an exchange at a flat mean (11.9 µs) and adds it 111
//! times. That is the right first number and the wrong shape: an exchange costs a rank only
//! the time it *waits*, and a rank waits only when it reaches the consuming kernel before the
//! peer's partial has arrived. Here a step is a [`Program`] — per rank the kernels between
//! exchanges with their time, the posts and the waits — and two engines run it:
//!
//! - [`Recurrence`], a max-plus recurrence over the acts: a post stamps
//!   `max(clock, rail free) + payload ÷ rate + base`, a wait is `clock = max(clock, stamp)`;
//! - [`trace`], which executes the same program through the real [`Collectives`] over
//!   [`SimFabric`], so that the protocol — two banks, several points posted at once — runs under
//!   the schedule it was written for. The two agree to the picosecond.
//!
//! Two schedules ([`Schedule`]): the launch list of TP = 1 with every exchange waited for by
//! the next kernel, as ADR-009 first had it, and the same launches reordered inside a
//! latent MoE block so that what does not need a sum runs while that sum is on the wire.
//!
//! What the figures are: a kernel takes `bytes ÷ bandwidth + launches × 2.5 µs`, the step model
//! of SPEC.md §4.1 with the tool-exact bytes of [`crate::rankview`] — a `[ROOFLINE]`, the time
//! of a build that streams at the practical bandwidth and loses nothing else. The link is three
//! assumptions of ADR-009 (base time, rail rate, no loss), so every TP = 2 step time is an
//! `[ESTIMATE]` of a roofline. Nothing here was measured on two Sparks.
use crate::collective::{channels, Collectives, Op, Stats};
use crate::projection::PRACTICAL_GB_S;
use crate::rankops::Rng;
use crate::rankview::{
    stage_launches, stage_launches_head, Accounting, Collective, ExchangePoint, Ffn, Head, Mixer, Plan, Read, Site, Split, Stage, StepShape, Tensor,
    DRAFT_EXPERTS, RANKS,
};
use crate::simlink::{ms_from_ps, Ps, SimFabric, Wire};
use crate::TpError;
use std::time::Duration;

/// What a rank's kernels cost: the step model of SPEC.md §4.1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Machine {
    /// Bandwidth a kernel streams at, GB/s.
    pub gb_per_s: f64,
    /// Fixed cost of one launch inside the step graph.
    pub launch_ps: Ps,
}

impl Machine {
    /// The GB10 at the practical bandwidth the design is sized for (SPEC.md §2) and 2.5 µs per
    /// launch. `[ROOFLINE]`
    pub const GB10: Machine = Machine { gb_per_s: PRACTICAL_GB_S, launch_ps: 2_500_000 };

    /// Time of kernels that stream `bytes` in `launches` launches. Like every time here it ends at
    /// [`Ps::MAX`]: what takes for ever, as without bandwidth, must not come out short.
    pub fn work_ps(&self, bytes: f64, launches: u32) -> Ps {
        ((bytes * 1e3 / self.gb_per_s).round() as Ps).saturating_add((launches as Ps).saturating_mul(self.launch_ps))
    }
}

/// Share of the line rate that RoCEv2 leaves for payload at a path MTU of `mtu` bytes: per
/// packet, preamble and start delimiter 8, Ethernet 14, VLAN tag 4 (if any), IPv4 20, UDP 8,
/// BTH 12, ICRC 4, FCS 4 and an inter-frame gap of 12 travel beside the payload. The 16-byte
/// RETH of the first packet of a write is left out. `[ESTIMATE]`
pub fn roce_v2_payload_share(mtu: u32, vlan: bool) -> f64 {
    let beside = 8 + 14 + if vlan { 4 } else { 0 } + 20 + 8 + 12 + 4 + 4 + 12;
    mtu as f64 / (mtu as f64 + beside as f64)
}

/// How a rank orders its kernels around the exchanges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Schedule {
    /// The launch list of TP = 1: the kernel after a producing kernel is the consumer, so a
    /// rank waits at every exchange. ADR-009 as first written.
    Blocking,
    /// The same launches, reordered inside a latent MoE block: the routed path (router,
    /// `latent_down`, routed experts) needs the shortcut read only, which the block's first
    /// K02 took before the mixer ran, so it runs while the mixer's partials cross; the K02
    /// that needs the mixer's sum and the shared expert run while the latent partials cross.
    /// The last exchange of every block, the head merge and three of the five exchanges of a
    /// draft step stay: nothing of the same rank is left to do before them.
    Overlapped,
}

/// One thing both ranks do, in the order of the step graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    /// Kernels between two exchange halves: the time they take on each rank.
    Work([Ps; RANKS]),
    /// The epilogue of a producing kernel leaves the partial of an exchange point.
    Post(usize),
    /// The prologue of a consuming kernel waits for the peer's partial of an exchange point.
    Await(usize),
}

/// One step as both ranks run it.
#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub shape: StepShape,
    pub schedule: Schedule,
    pub points: Vec<ExchangePoint>,
    pub acts: Vec<Act>,
    /// Bytes each rank streams in the step: what the work was timed from.
    pub bytes: [f64; RANKS],
    pub launches: u32,
}

struct Builder<'a> {
    machine: &'a Machine,
    points: &'a [ExchangePoint],
    next: usize,
    acts: Vec<Act>,
    bytes: [f64; RANKS],
    launches: u32,
}

impl Builder<'_> {
    fn work(&mut self, launches: u32, bytes: [f64; RANKS]) {
        self.acts.push(Act::Work(bytes.map(|b| self.machine.work_ps(b, launches))));
        self.bytes = [self.bytes[0] + bytes[0], self.bytes[1] + bytes[1]];
        self.launches += launches;
    }

    fn post(&mut self, site: Site) -> usize {
        let p = self.points[self.next];
        assert_eq!(p.site, site, "the program and the plan disagree on exchange point {}", p.point);
        self.next += 1;
        self.acts.push(Act::Post(p.point));
        p.point
    }

    fn wait(&mut self, point: usize) {
        self.acts.push(Act::Await(point));
    }

    fn exchange(&mut self, site: Site) {
        let point = self.post(site);
        self.wait(point);
    }
}

/// A count with mean `mean` that is one of the two whole numbers around it.
fn draw_count(mean: f64, rng: &mut Rng) -> u32 {
    let floor = mean.floor();
    let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    floor as u32 + (u < mean - floor) as u32
}

/// Bytes each rank streams of the expert tensor `t` in a block that routes to `n` distinct
/// experts. By id, an expert is on either rank as a fair coin falls `[ASSUMPTION]`.
fn expert_bytes(plan: &Plan, t: &Tensor, n: u32, accounting: Accounting, rng: &mut Rng) -> [f64; RANKS] {
    let record = |rank: usize| {
        let view = t.record_view(rank, &plan.geometry);
        (if accounting == Accounting::Exact { view.exact } else { view.lines }) as f64
    };
    match t.split {
        Split::Hidden => [n as f64 * record(0), n as f64 * record(1)],
        Split::ExpertsById => {
            let even = (0..n).filter(|_| rng.next_u64() >> 63 == 0).count() as f64;
            [even * record(0), (n as f64 - even) * record(1)]
        }
        Split::ExpertsBalanced => [n.div_ceil(2) as f64 * record(0), (n / 2) as f64 * record(1)],
        _ => unreachable!("{} is not an expert tensor", t.role),
    }
}

impl Program {
    /// The step of `shape` with every block at its mean: the bytes of the plan's ledger, cut
    /// at the exchanges. `[ROOFLINE]`
    pub fn new(plan: &Plan, shape: &StepShape, schedule: Schedule, accounting: Accounting, machine: &Machine) -> Program {
        Self::build(plan, shape, schedule, accounting, machine, None)
    }

    /// The same step with the routed experts of every latent MoE drawn: a whole number of
    /// distinct experts around the occupancy model's mean, divided between the ranks as the
    /// plan's split divides them. This is where an expert-parallel split shows its imbalance.
    pub fn drawn(plan: &Plan, shape: &StepShape, schedule: Schedule, accounting: Accounting, machine: &Machine, rng: &mut Rng) -> Program {
        assert!(accounting != Accounting::Pace, "a drawn step has a load per rank, not a pace");
        Self::build(plan, shape, schedule, accounting, machine, Some(rng))
    }

    fn build(plan: &Plan, shape: &StepShape, schedule: Schedule, accounting: Accounting, machine: &Machine, mut rng: Option<&mut Rng>) -> Program {
        let g = &plan.geometry;
        let ledger = plan.ledger(shape);
        let points = plan.exchange_points(shape);
        // What one instance of a stage streams on each rank.
        let stage = |stage: Stage| -> [f64; RANKS] {
            let instances = plan.stage_instances(stage, shape) as f64;
            std::array::from_fn(|rank| if instances == 0.0 { 0.0 } else { ledger.stage_rank(stage, rank, accounting) / instances })
        };
        // The routed stage of one block: at its mean, or with its experts drawn.
        let mut routed = |at: Stage, role: &str| -> [f64; RANKS] {
            let all = stage(at);
            let Some(rng) = rng.as_deref_mut() else { return all };
            let t = plan.tensor(role);
            let instances = plan.stage_instances(at, shape) as f64;
            let mean: [f64; RANKS] =
                std::array::from_fn(|rank| ledger.entries.iter().filter(|e| e.name == role).map(|e| e.rank(rank, accounting)).sum::<f64>() / instances);
            let distinct =
                if t.read == Read::Experts { plan.distinct_experts(shape.rows()) } else { ((DRAFT_EXPERTS * shape.slots) as f64).min(t.rows as f64) };
            let drawn = expert_bytes(plan, t, draw_count(distinct, rng), accounting, rng);
            std::array::from_fn(|rank| (all[rank] - mean[rank]).max(0.0) + drawn[rank])
        };
        let mut b = Builder { machine, points: &points, next: 0, acts: Vec::new(), bytes: [0.0; RANKS], launches: 0 };
        let none = [0.0; RANKS];

        // K01: the embedding rows of the step.
        b.work(1, none);
        for block in g.blocks() {
            let (mixer, site) = if block.mixer == Mixer::Gdp { (Stage::GdpMixer, Site::GdpMixer) } else { (Stage::DsaMixer, Site::DsaMixer) };
            b.work(stage_launches(mixer), stage(mixer));
            let mixed = b.post(site);
            match (block.ffn, schedule) {
                (Ffn::None, _) => b.wait(mixed),
                (Ffn::DenseMlp, _) => {
                    b.wait(mixed);
                    b.work(stage_launches(Stage::Mlp), stage(Stage::Mlp));
                    b.exchange(Site::MlpUpdate);
                }
                (Ffn::LatentMoe, Schedule::Blocking) => {
                    b.wait(mixed);
                    b.work(stage_launches(Stage::MoeRouted), routed(Stage::MoeRouted, "moe.experts"));
                    b.exchange(Site::MoeLatent);
                    b.work(stage_launches(Stage::MoeLatentUp), stage(Stage::MoeLatentUp));
                    b.work(stage_launches(Stage::MoeShared), stage(Stage::MoeShared));
                    b.exchange(Site::MoeUpdate);
                }
                (Ffn::LatentMoe, Schedule::Overlapped) => {
                    // The routed path, on the shortcut read alone: all of its launches but the K02.
                    b.work(stage_launches(Stage::MoeRouted) - 1, routed(Stage::MoeRouted, "moe.experts"));
                    let latent = b.post(Site::MoeLatent);
                    b.wait(mixed);
                    // The K02 that writes the mixer's sum and takes the feed-forward read, then the shared expert.
                    b.work(1 + stage_launches(Stage::MoeShared), stage(Stage::MoeShared));
                    b.wait(latent);
                    b.work(stage_launches(Stage::MoeLatentUp), stage(Stage::MoeLatentUp));
                    b.exchange(Site::MoeUpdate);
                }
            }
        }
        // The final K02 and the head; K14 twice once the candidates are merged.
        b.work(1 + stage_launches_head(shape.head), stage(Stage::Head));
        b.exchange(Site::HeadCandidates);
        b.work(2, none);
        for _ in 0..shape.drafts {
            b.work(stage_launches(Stage::DraftEagle), stage(Stage::DraftEagle));
            b.exchange(Site::Eagle);
            b.work(stage_launches(Stage::DraftMixer), stage(Stage::DraftMixer));
            let mixed = b.post(Site::DraftMixer);
            match schedule {
                Schedule::Blocking => {
                    b.wait(mixed);
                    b.work(stage_launches(Stage::DraftRouted), routed(Stage::DraftRouted, "mtp.moe.experts"));
                    b.exchange(Site::DraftLatent);
                    b.work(stage_launches(Stage::DraftLatentUp), stage(Stage::DraftLatentUp));
                    b.work(stage_launches(Stage::DraftShared), stage(Stage::DraftShared));
                }
                Schedule::Overlapped => {
                    // The drafter's routed input is the norm of the pre-attention residual.
                    b.work(stage_launches(Stage::DraftRouted) - 1, routed(Stage::DraftRouted, "mtp.moe.experts"));
                    let latent = b.post(Site::DraftLatent);
                    b.wait(mixed);
                    b.work(1 + stage_launches(Stage::DraftShared), stage(Stage::DraftShared));
                    b.wait(latent);
                    b.work(stage_launches(Stage::DraftLatentUp), stage(Stage::DraftLatentUp));
                }
            }
            b.exchange(Site::DraftUpdate);
            b.work(stage_launches(Stage::DraftHead), stage(Stage::DraftHead));
            b.exchange(Site::DraftCandidates);
        }
        assert_eq!(b.next, points.len(), "the program leaves exchange points of the plan unused");
        let Builder { acts, bytes, launches, .. } = b;
        Program { shape: *shape, schedule, points, acts, bytes, launches }
    }

    /// A chain of `works.len()` stretches of work, each followed by one all-reduce of `values`
    /// values that the next stretch needs: the smallest program with the timing of a step.
    pub fn chain(works: &[[Ps; RANKS]], values: u32) -> Program {
        let shape = StepShape { name: "chain", slots: 1, drafts: 0, head: Head::Full, context: 0 };
        let points: Vec<ExchangePoint> = (0..works.len())
            .map(|point| ExchangePoint { point, site: Site::MlpUpdate, block: None, draft: None, collective: Collective::AllReduce, rows: 1, width: values })
            .collect();
        let acts = works.iter().enumerate().flat_map(|(point, &work)| [Act::Work(work), Act::Post(point), Act::Await(point)]).collect();
        Program { shape, schedule: Schedule::Blocking, points, acts, bytes: [0.0; RANKS], launches: 0 }
    }

    /// Adds to every stretch of work of every rank a time drawn evenly from `±amplitude`
    /// (work never becomes negative): kernels that do not take the same time twice.
    pub fn jitter(&mut self, amplitude: Ps, rng: &mut Rng) {
        for act in &mut self.acts {
            let Act::Work(ps) = act else { continue };
            for p in ps.iter_mut() {
                let drawn = rng.below(amplitude.saturating_mul(2).saturating_add(1));
                *p = p.saturating_add(drawn).saturating_sub(amplitude);
            }
        }
    }

    /// Stretches every piece of work of every rank by a factor drawn evenly from `1 ± share`:
    /// a bandwidth that is not the same from one kernel to the next.
    pub fn jitter_share(&mut self, share: f64, rng: &mut Rng) {
        for act in &mut self.acts {
            let Act::Work(ps) = act else { continue };
            for p in ps.iter_mut() {
                let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
                *p = (*p as f64 * (1.0 + share * (2.0 * u - 1.0))).round() as Ps;
            }
        }
    }

    /// Makes every piece of work of `rank` take `factor` times as long: one Spark that is
    /// slower than the other all the time.
    pub fn slow_down(&mut self, rank: usize, factor: f64) {
        for act in &mut self.acts {
            if let Act::Work(ps) = act {
                ps[rank] = (ps[rank] as f64 * factor).round() as Ps;
            }
        }
    }

    /// Time rank `rank` computes in the step.
    pub fn work_ps(&self, rank: usize) -> Ps {
        self.acts.iter().map(|act| if let Act::Work(ps) = act { ps[rank] } else { 0 }).fold(0, Ps::saturating_add)
    }

    /// Exchanges whose wait does not directly follow their post: something runs in between.
    pub fn hidden_exchanges(&self) -> usize {
        self.acts
            .windows(2)
            .filter(|pair| matches!(pair[0], Act::Post(_)) && pair[1] != Act::Await(if let Act::Post(point) = pair[0] { point } else { usize::MAX }))
            .count()
    }
}

/// Where the two ranks are after some steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Timing {
    pub steps: u32,
    /// The clock of each rank at the end.
    pub end_ps: [Ps; RANKS],
    pub work_ps: [Ps; RANKS],
    pub waited_ps: [Ps; RANKS],
    /// Waits that found the peer's values not yet there.
    pub waits: [u64; RANKS],
}

impl Timing {
    /// Mean time of a step in ms: both ranks are done.
    pub fn step_ms(&self) -> f64 {
        ms_from_ps(self.end_ps[0].max(self.end_ps[1])) / self.steps.max(1) as f64
    }

    /// Mean time per step the slower rank computes, in ms.
    pub fn work_ms(&self) -> f64 {
        ms_from_ps(self.work_ps[0].max(self.work_ps[1])) / self.steps.max(1) as f64
    }

    /// What the exchanges add to a step, in ms: the step beyond the slower rank's own work.
    pub fn exchange_ms(&self) -> f64 {
        self.step_ms() - self.work_ms()
    }

    /// 0 before the first step.
    pub fn tokens_per_second(&self, shape: &StepShape) -> f64 {
        if self.steps == 0 {
            return 0.0;
        }
        shape.tokens_per_step() * 1e3 / self.step_ms()
    }
}

/// The max-plus recurrence of two ranks and one link.
///
/// A rank's clock moves by its own work and, at a wait, up to the arrival of the peer's
/// partial; an arrival is the peer's clock at its post, the time the rail needs for what is
/// queued in front and for the payload, and the base time of the link. Nothing else couples
/// the ranks, so one pass over the acts of a step is exact. The clocks stop at [`Ps::MAX`], as
/// those of [`SimFabric`] do: over a link that carries nothing a step never ends.
#[derive(Debug, Clone, PartialEq)]
pub struct Recurrence {
    wire: Wire,
    clock: [Ps; RANKS],
    rail_free: [Ps; RANKS],
    timing: Timing,
}

impl Recurrence {
    pub fn new(wire: Wire) -> Recurrence {
        Recurrence { wire, clock: [0; RANKS], rail_free: [0; RANKS], timing: Timing::default() }
    }

    /// Both ranks run `program` from where the last step left them.
    pub fn step(&mut self, program: &Program) {
        let mut arrival = vec![[None::<Ps>; RANKS]; program.points.len()];
        for act in &program.acts {
            match *act {
                Act::Work(ps) => {
                    for (rank, ps) in ps.into_iter().enumerate() {
                        self.clock[rank] = self.clock[rank].saturating_add(ps);
                        self.timing.work_ps[rank] = self.timing.work_ps[rank].saturating_add(ps);
                    }
                }
                Act::Post(point) => {
                    let payload = self.wire.payload_ps(program.points[point].bytes());
                    for rank in 0..RANKS {
                        let leaves = self.clock[rank].max(self.rail_free[rank]).saturating_add(payload);
                        self.rail_free[rank] = leaves;
                        let before = arrival[point][1 - rank].replace(leaves.saturating_add(self.wire.base_ps));
                        assert!(before.is_none(), "exchange point {point} is posted twice in one step");
                    }
                }
                Act::Await(point) => {
                    for rank in 0..RANKS {
                        let at = arrival[point][rank].take().unwrap_or_else(|| panic!("exchange point {point} is awaited before it is posted"));
                        if at > self.clock[rank] {
                            self.timing.waited_ps[rank] = self.timing.waited_ps[rank].saturating_add(at - self.clock[rank]);
                            self.timing.waits[rank] += 1;
                            self.clock[rank] = at;
                        }
                    }
                }
            }
        }
        self.timing.steps += 1;
        self.timing.end_ps = self.clock;
    }

    /// `rank` puts `bytes` on the rail the exchanges use, beside them: a GDP mirror that does
    /// not go over the second rail.
    pub fn background_write(&mut self, rank: usize, bytes: u64) {
        self.rail_free[rank] = self.clock[rank].max(self.rail_free[rank]).saturating_add(self.wire.payload_ps(bytes));
    }

    pub fn timing(&self) -> Timing {
        self.timing
    }
}

/// `steps` steps of `program` in a row, by the recurrence.
pub fn run(program: &Program, wire: Wire, steps: u32) -> Timing {
    let mut recurrence = Recurrence::new(wire);
    for _ in 0..steps {
        recurrence.step(program);
    }
    recurrence.timing()
}

/// What a traced run leaves behind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Trace {
    pub timing: Timing,
    pub stats: [Stats; RANKS],
    /// Messages and payload bytes the link carried.
    pub puts: u64,
    pub payload_bytes: u64,
}

/// The values rank `rank` contributes at `point` in step `step` of a trace.
fn traced_partial(rank: usize, step: usize, point: usize, n: usize) -> Vec<f32> {
    (0..n).map(|i| (rank as f32 + 1.0) * 1e3 + ((step * 131 + point * 7 + i) % 4_093) as f32 * 0.37).collect()
}

/// Runs the steps `programs` through [`Collectives`] over a [`SimFabric`]: every post and every
/// wait of the programs is a real one, with values that are checked on arrival.
///
/// One thread plays both ranks. A rank runs until it would wait for something its peer has
/// not posted, then the other rank runs; the clocks do not depend on who went first.
pub fn trace(programs: &[Program], wire: Wire) -> Result<Trace, TpError> {
    const FOREVER: Duration = Duration::from_secs(3_600);
    let points: &[ExchangePoint] = programs.first().map_or(&[], |p| &p.points);
    let capacities: Vec<usize> = points.iter().map(ExchangePoint::values).collect();
    let widest = capacities.iter().copied().max().unwrap_or(0);
    let fabric = SimFabric::new(channels(points.len().max(1)), widest, wire);
    let ends = [fabric.endpoint(0), fabric.endpoint(1)];
    let [first, second] = &ends;
    let mut collectives = [Collectives::new(first, &capacities)?, Collectives::new(second, &capacities)?];
    let mut timing = Timing::default();
    let mut out = vec![0f32; 2 * widest];
    for (step, program) in programs.iter().enumerate() {
        if program.points != points {
            return Err(TpError::Protocol(format!("step {step} has other exchange points than step 0")));
        }
        let mut at = [0usize; RANKS];
        while at != [program.acts.len(); RANKS] {
            let mut progressed = false;
            for rank in 0..RANKS {
                while let Some(&act) = program.acts.get(at[rank]) {
                    match act {
                        Act::Work(ps) => {
                            fabric.advance(rank, ps[rank]);
                            timing.work_ps[rank] = timing.work_ps[rank].saturating_add(ps[rank]);
                        }
                        Act::Post(point) => {
                            let p = &points[point];
                            let op = if p.collective == Collective::AllGather { Op::AllGather } else { Op::AllReduce };
                            collectives[rank].post(point, op, &traced_partial(rank, step, point, p.values()))?;
                        }
                        Act::Await(point) => {
                            let p = &points[point];
                            let (channel, seq) = collectives[rank]
                                .awaiting(point)
                                .ok_or_else(|| TpError::Protocol(format!("exchange point {point} is awaited before it is posted")))?;
                            // The peer has not posted this round: it runs first.
                            if fabric.posted(rank, channel) < seq {
                                break;
                            }
                            let n = p.values();
                            let (mine, theirs) = (traced_partial(0, step, point, n), traced_partial(1, step, point, n));
                            let want: Vec<f32> = if p.collective == Collective::AllGather {
                                mine.iter().chain(&theirs).copied().collect()
                            } else {
                                mine.iter().zip(&theirs).map(|(a, b)| a + b).collect()
                            };
                            let before = fabric.now(rank);
                            collectives[rank].wait(point, &mut out[..want.len()], FOREVER)?;
                            timing.waits[rank] += (fabric.now(rank) > before) as u64;
                            if out[..want.len()].iter().zip(&want).any(|(got, want)| got.to_bits() != want.to_bits()) {
                                return Err(TpError::Protocol(format!(
                                    "rank {rank} got other values than the two ranks posted at exchange point {point} of step {step}"
                                )));
                            }
                        }
                    }
                    at[rank] += 1;
                    progressed = true;
                }
            }
            if !progressed {
                return Err(TpError::Protocol(format!("step {step}: both ranks wait for a post the other has not made")));
            }
        }
        timing.steps += 1;
    }
    timing.end_ps = [fabric.now(0), fabric.now(1)];
    timing.waited_ps = [fabric.waited(0), fabric.waited(1)];
    Ok(Trace { timing, stats: [collectives[0].stats(), collectives[1].stats()], puts: fabric.puts(), payload_bytes: fabric.bytes() })
}

/// The steady pace of `program`: the mean step of `steps` steps in a row. `[ESTIMATE]`
pub fn steady(plan: &Plan, shape: &StepShape, schedule: Schedule, accounting: Accounting, machine: &Machine, wire: Wire, steps: u32) -> Timing {
    run(&Program::new(plan, shape, schedule, accounting, machine), wire, steps)
}

/// What a sampled run is made of.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sampling {
    pub schedule: Schedule,
    pub accounting: Accounting,
    pub machine: Machine,
    pub wire: Wire,
    pub steps: u32,
    pub seed: u64,
}

/// The mean step over steps whose routed experts are drawn anew each step and which `perturb`
/// may change before they run (jitter, a slower rank). `[ESTIMATE]`
pub fn sampled(plan: &Plan, shape: &StepShape, sampling: &Sampling, mut perturb: impl FnMut(&mut Program, &mut Rng)) -> Timing {
    let mut rng = Rng::new(sampling.seed);
    let mut recurrence = Recurrence::new(sampling.wire);
    for _ in 0..sampling.steps {
        let mut program = Program::drawn(plan, shape, sampling.schedule, sampling.accounting, &sampling.machine, &mut rng);
        perturb(&mut program, &mut rng);
        recurrence.step(&program);
    }
    recurrence.timing()
}

/// The base time of the link, in µs, up to which the TP = 2 step of `shape` takes less than
/// `target_ms`; 0 if it does not even without a base time. `[ESTIMATE]`
pub fn base_us_at(plan: &Plan, shape: &StepShape, schedule: Schedule, accounting: Accounting, machine: &Machine, bits_per_s: f64, target_ms: f64) -> f64 {
    let program = Program::new(plan, shape, schedule, accounting, machine);
    greatest_base_us(target_ms, |base_ps| run(&program, Wire { base_ps, bits_per_s }, 4).step_ms())
}

/// The base time, in µs, up to which `step_ms` of it is less than `target_ms`: 0 if it is not even without
/// a base time, and infinite if it is with every base time that the clocks can count. Found by bisection,
/// because an exchange stops hiding once the link takes longer than the work in front of it.
pub(crate) fn greatest_base_us(target_ms: f64, step_ms: impl Fn(Ps) -> f64) -> f64 {
    // The step grows with the base time: bisect between no link time and 10 ms.
    let (mut low, mut high) = (0u64, 10_000_000_000u64);
    if step_ms(low) >= target_ms {
        return 0.0;
    }
    // Or between 10 ms and 20, and so on: a target that the step has not reached at the upper end is not
    // reached there, and the end is no answer.
    while step_ms(high) < target_ms {
        let Some(twice) = high.checked_mul(2) else { return f64::INFINITY };
        (low, high) = (high, twice);
    }
    while high - low > 1_000 {
        let middle = low + (high - low) / 2;
        if step_ms(middle) < target_ms {
            low = middle;
        } else {
            high = middle;
        }
    }
    low as f64 / 1e6
}

/// The base time of the link, in µs, at which the TP = 2 step of `shape` is as slow as the
/// TP = 1 step: beyond it a second Spark makes one request slower. `[ESTIMATE]`
pub fn break_even_base_us(plan: &Plan, shape: &StepShape, schedule: Schedule, accounting: Accounting, machine: &Machine, bits_per_s: f64) -> f64 {
    let ledger = plan.ledger(shape);
    let tp1_ms = ms_from_ps(machine.work_ps(ledger.tp1_bytes(), ledger.launches));
    base_us_at(plan, shape, schedule, accounting, machine, bits_per_s, tp1_ms)
}

/// The base time of the link, in µs, up to which the TP = 2 step of `shape` yields at least
/// `tokens_per_second`: the margin a gate of ADR-009 leaves to the link. `[ESTIMATE]`
pub fn base_us_for_rate(
    plan: &Plan,
    shape: &StepShape,
    schedule: Schedule,
    accounting: Accounting,
    machine: &Machine,
    bits_per_s: f64,
    tokens_per_second: f64,
) -> f64 {
    base_us_at(plan, shape, schedule, accounting, machine, bits_per_s, shape.tokens_per_step() * 1e3 / tokens_per_second)
}

/// One kind of sublayer on the time axis: what it computes and what its exchanges cost.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sublayer {
    pub what: &'static str,
    /// How many of them a step runs.
    pub count: u32,
    /// Kernel time of one of them at TP = 1, µs. `[ROOFLINE]`
    pub tp1_us: f64,
    /// Kernel time of one of them on the slower rank at TP = 2, µs. `[ROOFLINE]`
    pub rank_us: f64,
    pub exchanges: u32,
    /// Time a rank waits per instance when every exchange is waited for in full, µs. `[ESTIMATE]`
    pub blocking_us: f64,
    /// The same when the exchanges that can hide behind the rank's own work do, µs. `[ESTIMATE]`
    pub overlapped_us: f64,
}

impl Sublayer {
    /// How much faster two ranks run this sublayer than one.
    pub fn speedup(&self, schedule: Schedule) -> f64 {
        self.tp1_us / (self.rank_us + if schedule == Schedule::Blocking { self.blocking_us } else { self.overlapped_us })
    }
}

/// The sublayers of a step of `shape`, each against the link: the kernel time of the GB10
/// next to the time of the exchanges it needs. Balanced ranks, no jitter.
pub fn sublayers(plan: &Plan, shape: &StepShape, accounting: Accounting, machine: &Machine, wire: Wire) -> Vec<Sublayer> {
    let ledger = plan.ledger(shape);
    let points = plan.exchange_points(shape);
    let us = |bytes: f64, launches: u32| machine.work_ps(bytes, launches) as f64 / 1e6;
    let one_way = |p: &ExchangePoint| wire.base_ps.saturating_add(wire.payload_ps(p.bytes())) as f64 / 1e6;
    let of = |stages: &[Stage]| stages.iter().map(|&s| stage_launches(s)).sum::<u32>();
    let row = |what: &'static str, stages: &[Stage], count: u32, launches: u32, sites: &[Site]| -> Sublayer {
        let n = count.max(1) as f64;
        let tp1 = stages.iter().map(|&s| ledger.stage_tp1(s)).sum::<f64>() / n;
        let rank = (0..RANKS).map(|r| stages.iter().map(|&s| ledger.stage_rank(s, r, accounting)).sum::<f64>() / n).fold(0.0, f64::max);
        let mine: Vec<&ExchangePoint> = points.iter().filter(|p| sites.contains(&p.site)).collect();
        Sublayer {
            what,
            count,
            tp1_us: us(tp1, launches),
            rank_us: us(rank, launches),
            exchanges: (mine.len() as f64 / n).round() as u32,
            // `+ 0.0`: the sum of nothing is −0.
            blocking_us: mine.iter().map(|&p| one_way(p)).sum::<f64>() / n + 0.0,
            overlapped_us: mine.iter().filter(|&&p| !plan.hideable(p)).map(|&p| one_way(p)).sum::<f64>() / n + 0.0,
        }
    };
    let g = &plan.geometry;
    let moe = [Stage::MoeRouted, Stage::MoeLatentUp, Stage::MoeShared];
    let mut rows = vec![
        row("GDP mixer", &[Stage::GdpMixer], g.gdp_mixers(), of(&[Stage::GdpMixer]), &[Site::GdpMixer]),
        row("DSA mixer", &[Stage::DsaMixer], g.dsa_mixers(), of(&[Stage::DsaMixer]), &[Site::DsaMixer]),
        row("latent MoE", &moe, g.latent_moes(), of(&moe), &[Site::MoeLatent, Site::MoeUpdate]),
        row("dense MLP", &[Stage::Mlp], g.dense_mlps(), of(&[Stage::Mlp]), &[Site::MlpUpdate]),
        // K01, the final K02, the head, K14 twice.
        row("embedding, head, sampler", &[Stage::Head], 1, 4 + stage_launches_head(shape.head), &[Site::HeadCandidates]),
    ];
    if shape.drafts > 0 {
        let draft = [Stage::DraftEagle, Stage::DraftMixer, Stage::DraftRouted, Stage::DraftLatentUp, Stage::DraftShared, Stage::DraftHead];
        rows.push(row(
            "draft step",
            &draft,
            shape.drafts,
            of(&draft),
            &[Site::Eagle, Site::DraftMixer, Site::DraftLatent, Site::DraftUpdate, Site::DraftCandidates],
        ));
    }
    rows
}

/// TP = 2 on a build whose TP = 1 step takes `measured_ms`, of which `at_bound_ms` is streaming
/// at the memory bound: that part shrinks with the bytes of the slower rank, the rest is kept,
/// and the exchanges cost what `timing` says. The model of [`crate::projection::as_built_tp2_ms`]
/// with the exchanges of a schedule. `[ESTIMATE]`
pub fn as_built_ms(plan: &Plan, shape: &StepShape, accounting: Accounting, measured_ms: f64, at_bound_ms: f64, timing: &Timing) -> f64 {
    let ledger = plan.ledger(shape);
    let rank = (0..RANKS).map(|r| ledger.rank_bytes(r, accounting)).fold(0.0, f64::max);
    at_bound_ms * rank / ledger.tp1_bytes() + (measured_ms - at_bound_ms) + timing.exchange_ms()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::{self, LinkModel, LINK, LINK_FAST, LINK_SLOW};
    use crate::rankview::{Geometry, MoeSplit};
    use crate::simlink::ps_from_ms;

    fn close(got: f64, want: f64, tolerance: f64, what: &str) {
        assert!((got - want).abs() <= tolerance, "{what}: {got}, expected {want}");
    }

    const SHAPES: [StepShape; 3] = [StepShape::C1_K2, StepShape::C1_K0, StepShape::C8_K0];
    const SCHEDULES: [Schedule; 2] = [Schedule::Blocking, Schedule::Overlapped];
    const GB10: Machine = Machine::GB10;

    fn link() -> Wire {
        Wire::from_model(&LINK)
    }

    fn sampling(schedule: Schedule, accounting: Accounting, steps: u32, seed: u64) -> Sampling {
        Sampling { schedule, accounting, machine: GB10, wire: link(), steps, seed }
    }

    #[test]
    fn a_program_is_the_ledger_cut_at_the_exchanges() {
        let plan = Plan::nemochonk_nano();
        assert_eq!(GB10.launch_ps, ps_from_ms(projection::LAUNCH_MS));
        for shape in SHAPES {
            let ledger = plan.ledger(&shape);
            for schedule in SCHEDULES {
                for accounting in [Accounting::Exact, Accounting::Lines] {
                    let program = Program::new(&plan, &shape, schedule, accounting, &GB10);
                    let what = format!("{} {schedule:?} {accounting:?}", shape.name);
                    assert_eq!(program.launches, ledger.launches, "{what}");
                    for rank in 0..RANKS {
                        close(program.bytes[rank], ledger.rank_bytes(rank, accounting), 1.0, &what);
                        // The work of a rank is its bytes at the bandwidth and its launches.
                        close(
                            ms_from_ps(program.work_ps(rank)),
                            ledger.rank_bytes(rank, accounting) / 1e6 / PRACTICAL_GB_S + ledger.launches as f64 * 0.0025,
                            1e-6,
                            &what,
                        );
                    }
                    // Every exchange point of the plan is posted once and awaited once, post first.
                    for p in &program.points {
                        let post = program.acts.iter().position(|a| *a == Act::Post(p.point)).expect("posted");
                        let wait = program.acts.iter().position(|a| *a == Act::Await(p.point)).expect("awaited");
                        assert!(post < wait, "{what}: point {}", p.point);
                    }
                    assert_eq!(program.acts.iter().filter(|a| matches!(a, Act::Post(_) | Act::Await(_))).count(), 2 * ledger.exchanges);
                    let hidden = if schedule == Schedule::Blocking { 0 } else { ledger.exchanges - plan.hard_exchanges(&shape) };
                    assert_eq!(program.hidden_exchanges(), hidden, "{what}");
                }
            }
        }
        // 56 of 101 exchanges can hide at K = 0, 60 of 111 at K = 2.
        assert_eq!(Program::new(&plan, &StepShape::C1_K0, Schedule::Overlapped, Accounting::Exact, &GB10).hidden_exchanges(), 56);
        assert_eq!(Program::new(&plan, &StepShape::C1_K2, Schedule::Overlapped, Accounting::Exact, &GB10).hidden_exchanges(), 60);
    }

    #[test]
    fn roce_v2_framing() {
        // A 4,096-byte path MTU: 86 bytes beside the payload with a VLAN tag.
        close(roce_v2_payload_share(4_096, true), 4_096.0 / 4_182.0, 1e-12, "MTU 4096");
        close(200.0 * roce_v2_payload_share(4_096, true), 195.9, 0.05, "Gb/s of payload on 200 GbE");
        close(100.0 * roce_v2_payload_share(1_024, true), 92.3, 0.05, "Gb/s per rail at a 1,024-byte path MTU");
        close(roce_v2_payload_share(u32::MAX, true), 1.0, 1e-7, "no packet is long enough to have less than its payload in it");
        assert_eq!(roce_v2_payload_share(0, false), 0.0);
    }

    /// The schedule ADR-009 first had, with balanced ranks: every exchange is waited for in full,
    /// and the step is the figure it gave less its allowance for skew.
    #[test]
    fn the_blocking_schedule_is_adr_009_without_its_skew_allowance() {
        let plan = Plan::nemochonk_nano();
        for (shape, exact_ms, exact_tps, lines_ms, lines_tps) in
            [(StepShape::C1_K2, 12.078, 177.4, 12.221, 175.4), (StepShape::C1_K0, 9.580, 104.4, 9.632, 103.8), (StepShape::C8_K0, 15.757, 507.7, 16.054, 498.3)]
        {
            let ledger = plan.ledger(&shape);
            let t = steady(&plan, &shape, Schedule::Blocking, Accounting::Exact, &GB10, link(), 1);
            let n = ledger.exchanges as f64;
            assert_eq!(t.waits, [ledger.exchanges as u64; RANKS], "{}", shape.name);
            // 8.7 µs per exchange and the payload on one 98 Gb/s rail.
            close(t.exchange_ms(), n * 0.0087 + ledger.payload_bytes as f64 * 8.0 / 98e9 * 1e3, 1e-5, shape.name);
            close(t.step_ms(), ledger.tp2_ms(Accounting::Exact, PRACTICAL_GB_S, &LINK) - n * LINK.skew_us / 1e3, 1e-5, shape.name);
            close(t.step_ms(), exact_ms, 0.001, shape.name);
            close(t.tokens_per_second(&shape), exact_tps, 0.06, shape.name);
            // Many steps in a row are the same step.
            let many = steady(&plan, &shape, Schedule::Blocking, Accounting::Exact, &GB10, link(), 16);
            close(many.step_ms(), t.step_ms(), 1e-9, shape.name);
            let lines = steady(&plan, &shape, Schedule::Blocking, Accounting::Lines, &GB10, link(), 16);
            close(lines.step_ms(), lines_ms, 0.001, shape.name);
            close(lines.tokens_per_second(&shape), lines_tps, 0.06, shape.name);
        }
        // The exchanges of a K = 2 step at c1: 1.21 ms; ADR-009 first said 1.32 ms, with 1 µs of skew each.
        let t = steady(&plan, &StepShape::C1_K2, Schedule::Blocking, Accounting::Exact, &GB10, link(), 1);
        close(t.exchange_ms(), 1.210, 0.001, "exchanges of a K = 2 step");
        close(projection::c1_k2().exchange_ms(&LINK) - t.exchange_ms(), 0.111, 0.001, "the first ADR-009's allowance for skew");
        // Without a link the two ranks never wait: the step is the work of one.
        let free = steady(&plan, &StepShape::C1_K2, Schedule::Blocking, Accounting::Exact, &GB10, Wire::INSTANT, 1);
        assert_eq!((free.waits, free.waited_ps), ([0; RANKS], [0; RANKS]));
        close(free.step_ms(), free.work_ms(), 0.0, "no link");
    }

    /// Reordered, a rank waits only where it has nothing left to do.
    #[test]
    fn overlap_hides_the_exchanges_a_rank_has_work_for() {
        let plan = Plan::nemochonk_nano();
        for (shape, hard, exact_ms, exact_tps, lines_ms, lines_tps) in [
            (StepShape::C1_K2, 51u64, 11.448, 187.2, 11.591, 184.9),
            (StepShape::C1_K0, 45, 9.057, 110.4, 9.110, 109.8),
            (StepShape::C8_K0, 45, 14.989, 533.7, 15.285, 523.4),
        ] {
            let t = steady(&plan, &shape, Schedule::Overlapped, Accounting::Exact, &GB10, link(), 1);
            assert_eq!(t.waits, [hard; RANKS], "{}", shape.name);
            // What is left is the one-way time of the exchanges that cannot hide.
            let one_way: Ps = plan.exchange_points(&shape).iter().filter(|p| !plan.hideable(p)).map(|p| link().base_ps + link().payload_ps(p.bytes())).sum();
            assert_eq!(t.waited_ps, [one_way; RANKS], "{}", shape.name);
            assert_eq!(t.end_ps, [t.work_ps[0] + one_way; RANKS]);
            close(t.step_ms(), exact_ms, 0.001, shape.name);
            close(t.tokens_per_second(&shape), exact_tps, 0.06, shape.name);
            let lines = steady(&plan, &shape, Schedule::Overlapped, Accounting::Lines, &GB10, link(), 16);
            close(lines.step_ms(), lines_ms, 0.001, shape.name);
            close(lines.tokens_per_second(&shape), lines_tps, 0.06, shape.name);
            // Same work, same launches: only the waiting differs from the blocking schedule.
            let blocking = steady(&plan, &shape, Schedule::Blocking, Accounting::Exact, &GB10, link(), 1);
            assert_eq!(t.work_ps, blocking.work_ps);
            assert!(t.step_ms() < blocking.step_ms());
        }
        // c1, K = 2: 0.58 ms of exchanges instead of 1.21 ms; × 1.67 over one Spark instead of × 1.58.
        let (plan, shape) = (Plan::nemochonk_nano(), StepShape::C1_K2);
        let t = steady(&plan, &shape, Schedule::Overlapped, Accounting::Lines, &GB10, link(), 16);
        close(t.exchange_ms(), 0.580, 0.001, "exchanges that cannot hide");
        close(plan.ledger(&shape).tp1_ms(PRACTICAL_GB_S) / t.step_ms(), 1.666, 0.001, "against TP = 1");
    }

    /// The protocol under the schedule it was written for: the trace is the recurrence.
    #[test]
    fn the_trace_through_the_collectives_is_the_recurrence_to_the_picosecond() {
        let plan = Plan::nemochonk_nano();
        for shape in [StepShape::C1_K2, StepShape::C8_K0] {
            for schedule in SCHEDULES {
                let mut rng = Rng::new(0x7ace);
                let programs: Vec<Program> = (0..3)
                    .map(|_| {
                        let mut program = Program::drawn(&plan, &shape, schedule, Accounting::Lines, &GB10, &mut rng);
                        program.jitter(3_000_000, &mut rng);
                        program
                    })
                    .collect();
                let traced = trace(&programs, link()).expect("the trace completes");
                let mut recurrence = Recurrence::new(link());
                programs.iter().for_each(|p| recurrence.step(p));
                let what = format!("{} {schedule:?}", shape.name);
                assert_eq!(traced.timing, recurrence.timing(), "{what}");
                let ledger = plan.ledger(&shape);
                assert_eq!(traced.puts, 3 * 2 * ledger.exchanges as u64, "{what}");
                assert_eq!(traced.payload_bytes, 3 * 2 * ledger.payload_bytes, "{what}");
                for stats in traced.stats {
                    assert_eq!(stats.rounds, 3 * ledger.exchanges as u64, "{what}");
                    assert_eq!(stats.values_sent, 3 * ledger.payload_bytes / 4, "{what}");
                    // Overlapped, the mixer's and the latent exchange of a MoE block are posted at once.
                    assert_eq!(stats.max_outstanding, if schedule == Schedule::Blocking { 1 } else { 2 }, "{what}");
                }
            }
        }
        // A program that waits for what nobody posted is reported, not waited out.
        let mut broken = Program::chain(&[[1_000, 1_000]; 2], 4);
        broken.acts.swap(1, 2);
        assert!(matches!(trace(&[broken], link()), Err(TpError::Protocol(_))));
        // Steps of two different graphs do not share a window.
        let (a, b) = (Program::chain(&[[1_000, 1_000]; 2], 4), Program::chain(&[[1_000, 1_000]; 3], 4));
        assert!(matches!(trace(&[a, b], link()), Err(TpError::Protocol(_))));
        assert_eq!(trace(&[], link()).unwrap().timing, Timing::default());
    }

    /// Added up around the end of a `u64`, the slowest link and the slowest machine would be the fastest.
    #[test]
    fn what_takes_for_ever_does_not_come_out_short() {
        let works = [[4_000, 5_000], [6_000, 1_000]];
        let program = Program::chain(&works, 768);
        let dead = Wire { base_ps: 8_700_000, bits_per_s: 0.0 };
        let timing = run(&program, dead, 3);
        assert_eq!((timing.end_ps, timing.work_ps, timing.steps), ([Ps::MAX; 2], [30_000, 18_000], 3));
        assert!(timing.step_ms() > run(&program, link(), 3).step_ms());
        // The real exchanges do not get through it either.
        assert!(matches!(trace(std::slice::from_ref(&program), dead), Err(TpError::Timeout { .. })));
        // The mirror of a rank may be what blocks the rail.
        let mut blocked = Recurrence::new(dead);
        blocked.background_write(0, 1);
        blocked.background_write(0, 1);
        blocked.step(&program);
        assert_eq!(blocked.timing().end_ps, [Ps::MAX; 2]);
        // Work without end: in the program, in the recurrence and in the trace.
        let endless = Program::chain(&[[Ps::MAX, 1], [2, 1]], 1);
        assert_eq!((endless.work_ps(0), endless.work_ps(1)), (Ps::MAX, 2));
        assert_eq!(run(&endless, Wire::INSTANT, 2).work_ps, [Ps::MAX, 4]);

        let still = Machine { gb_per_s: 0.0, ..GB10 };
        assert_eq!((still.work_ps(1.0, 7), still.work_ps(0.0, 7)), (Ps::MAX, 7 * GB10.launch_ps));
        assert_eq!(Machine { launch_ps: Ps::MAX, ..GB10 }.work_ps(1e9, 2), Ps::MAX);
        let table = sublayers(&Plan::nemochonk_nano(), &StepShape::C1_K2, Accounting::Exact, &GB10, dead);
        assert!(table.iter().all(|row| row.blocking_us > 1e12 && row.speedup(Schedule::Blocking) < 1e-6), "{table:?}");
        assert_eq!(Timing::default().tokens_per_second(&StepShape::C1_K2), 0.0, "no step, no token");
    }

    #[test]
    fn jitter_is_the_draw_around_the_work_whatever_its_amplitude() {
        // Within the range of an `i64` it is what the sum with a sign gives.
        let (mut ours, mut theirs) = (Rng::new(5), Rng::new(5));
        for amplitude in [0u64, 1, 999, 3_000_000, 1 << 40] {
            let works: Vec<[Ps; RANKS]> = (0..40).map(|i| [i * 100_000, amplitude / 2 + i]).collect();
            let mut program = Program::chain(&works, 1);
            program.jitter(amplitude, &mut ours);
            let got: Vec<Ps> = program.acts.iter().flat_map(|act| if let Act::Work(ps) = act { ps.to_vec() } else { vec![] }).collect();
            let want = works.iter().flatten().map(|&ps| (ps as i64 + theirs.below(2 * amplitude + 1) as i64 - amplitude as i64).max(0) as Ps);
            assert_eq!(got, want.collect::<Vec<_>>(), "amplitude {amplitude}");
        }
        // Outside of it there is still a time.
        for amplitude in [1 << 63, Ps::MAX] {
            let mut program = Program::chain(&[[Ps::MAX, 0]], 1);
            program.jitter(amplitude, &mut ours);
            assert!(matches!(program.acts[0], Act::Work([long, _]) if long >= Ps::MAX - amplitude), "{:?}", program.acts[0]);
        }
    }

    /// Two ranks in lock-step move at the mean of their work plus the link time, until one is
    /// more than two link times slower per exchange; then at the pace of the slower one alone.
    #[test]
    fn two_ranks_in_lock_step_move_at_the_mean_of_their_work() {
        let us = |v: f64| (v * 1e6).round() as Ps;
        // 10 µs one way, no payload time.
        let wire = Wire { base_ps: us(10.0), bits_per_s: f64::INFINITY };
        let n = 200usize;
        for (slower_by, per_exchange) in [(0.0, 110.0), (4.0, 112.0), (10.0, 115.0), (16.0, 118.0), (20.0, 120.0), (30.0, 130.0), (50.0, 150.0)] {
            let program = Program::chain(&vec![[us(100.0), us(100.0 + slower_by)]; n], 16);
            let t = run(&program, wire, 1);
            let got = t.step_ms() * 1e3 / n as f64;
            close(got, per_exchange, 0.06, &format!("rank 1 slower by {slower_by} µs"));
            close(got, f64::max(100.0 + slower_by / 2.0 + 10.0, 100.0 + slower_by), 0.06, "max(mean + link, slower)");
            // The slower rank stops waiting once it is a link time behind.
            assert_eq!(t.waits[1] == 0, slower_by >= 20.0, "rank 1 slower by {slower_by} µs waits {} times", t.waits[1]);
        }
        // An imbalance that changes sides at every exchange is the worst case: the rank that
        // resumed later is the one with more to do, the gap grows to the link time, and the
        // pair moves at the pace of the heavier stretch.
        let alternating: Vec<[Ps; RANKS]> = (0..n).map(|i| if i % 2 == 0 { [us(100.0), us(108.0)] } else { [us(108.0), us(100.0)] }).collect();
        close(run(&Program::chain(&alternating, 16), wire, 1).step_ms() * 1e3 / n as f64, 108.0 + 10.0, 0.06, "alternating imbalance");
        // Changing sides at every second exchange it is absorbed again.
        let pairs: Vec<[Ps; RANKS]> = (0..n).map(|i| if i % 4 < 2 { [us(100.0), us(108.0)] } else { [us(108.0), us(100.0)] }).collect();
        close(run(&Program::chain(&pairs, 16), wire, 1).step_ms() * 1e3 / n as f64, 104.0 + 10.0, 0.06, "imbalance that changes sides every second exchange");
        // Jitter well below the link time is absorbed; jitter beyond it is paid.
        let jittered = |amplitude: f64| {
            let mut rng = Rng::new(0x1177e5);
            let mut program = Program::chain(&vec![[us(100.0); RANKS]; n], 16);
            program.jitter(us(amplitude), &mut rng);
            run(&program, wire, 1).step_ms() * 1e3 / n as f64
        };
        close(jittered(1.0), 110.0, 0.15, "±1 µs of jitter at a link time of 10 µs");
        assert!(jittered(40.0) > 115.0, "±40 µs of jitter: {}", jittered(40.0));
    }

    /// Kernel times that vary: what the first ADR-009's flat allowance of 1 µs per exchange stood for.
    #[test]
    fn jitter_costs_less_than_a_flat_allowance_until_it_nears_the_link_time() {
        let (plan, shape) = (Plan::nemochonk_nano(), StepShape::C1_K2);
        let step = |schedule: Schedule, amplitude_us: f64| {
            let amplitude = (amplitude_us * 1e6) as Ps;
            sampled(&plan, &shape, &sampling(schedule, Accounting::Lines, 200, 0x117), |program, rng| program.jitter(amplitude, rng)).step_ms()
        };
        for schedule in SCHEDULES {
            let quiet = step(schedule, 0.0);
            let extra = |amplitude_us: f64| (step(schedule, amplitude_us) - quiet) * 1e3;
            // ±1 µs per stretch of work: a few µs per step, where the allowance is 111 µs.
            assert!((0.0..6.0).contains(&extra(1.0)), "{schedule:?}: {}", extra(1.0));
            assert!(extra(5.0) < 60.0, "{schedule:?}: {}", extra(5.0));
            // ±20 µs, more than the 11.7 µs of an exchange: several times the allowance.
            assert!(extra(20.0) > 300.0, "{schedule:?}: {}", extra(20.0));
            assert!(extra(1.0) < extra(5.0) && extra(5.0) < extra(10.0) && extra(10.0) < extra(20.0));
        }
        // For the blocking schedule that allowance is met at about ±8 µs.
        let quiet = step(Schedule::Blocking, 0.0);
        assert!((step(Schedule::Blocking, 7.0) - quiet) * 1e3 < 111.0 && (step(Schedule::Blocking, 10.0) - quiet) * 1e3 > 111.0);
        // One Spark that is 2 % slower all the time costs 1 %: the pair moves at the mean.
        let slowed =
            |factor: f64| sampled(&plan, &shape, &sampling(Schedule::Blocking, Accounting::Lines, 50, 0x117), |program, _| program.slow_down(1, factor));
        let (even, slow) = (slowed(1.0), slowed(1.02));
        close((slow.step_ms() - even.step_ms()) / (even.work_ms() * 0.02), 0.5, 0.05, "share of a 2 % slowdown that is paid");
        // At 30 % slower the slower rank sets the pace nearly alone: it waits only after the
        // stretches that are too short to put it two link times behind.
        let very = slowed(1.3);
        println!("30 % slower: step {} ms, slower rank's work {} ms, waits {:?} of {}", very.step_ms(), very.work_ms(), very.waits, 50 * 111);
        assert!(very.step_ms() > very.work_ms() && very.step_ms() < very.work_ms() * 1.02, "{} against {}", very.step_ms(), very.work_ms());
        assert!(very.waits[1] < very.waits[0] / 2, "{:?}", very.waits);
    }

    /// The three ways to divide the routed experts, with the experts of every block drawn.
    #[test]
    fn the_three_expert_splits_on_the_time_axis() {
        let shape = StepShape::C1_K2;
        let g = Geometry::NEMOCHONK_NANO;
        let step = |split: MoeSplit, schedule: Schedule| {
            sampled(&Plan::new(g, split), &shape, &sampling(schedule, Accounting::Lines, 300, 0x5b117), |_, _| {}).step_ms()
        };
        for (schedule, hidden_ms) in [(Schedule::Blocking, 12.221), (Schedule::Overlapped, 11.591)] {
            let (hidden, by_id, balanced) =
                (step(MoeSplit::Hidden, schedule), step(MoeSplit::ExpertsById, schedule), step(MoeSplit::ExpertsBalanced, schedule));
            close(hidden, hidden_ms, 0.01, "the hidden split, drawn, is its mean");
            // Balanced experts save the lines of S2 that the hidden split reads for nothing;
            // their imbalance of one expert in a block with an odd count stays under the link time.
            close(hidden - balanced, 0.135, 0.015, &format!("{schedule:?}: balanced experts against the hidden split, ms"));
            // By id the imbalance is binomial and often beyond the link time: ADR-009 rejects it.
            close(by_id - hidden, 0.19, 0.04, &format!("{schedule:?}: experts by id against the hidden split, ms"));
            // The slower rank of every interval is a bound on each, and a loose one.
            for (split, got) in [(MoeSplit::ExpertsById, by_id), (MoeSplit::ExpertsBalanced, balanced)] {
                let bound = steady(&Plan::new(g, split), &shape, schedule, Accounting::Pace, &GB10, link(), 4).step_ms();
                assert!(got < bound, "{split:?} {schedule:?}: {got} against a bound of {bound}");
            }
        }
        let tps = |ms: f64| shape.tokens_per_step() * 1e3 / ms;
        close(tps(step(MoeSplit::ExpertsBalanced, Schedule::Overlapped)), 187.0, 0.3, "balanced experts, overlapped, tok/s");
    }

    #[test]
    fn sensitivity_to_the_link() {
        let (plan, shape) = (Plan::nemochonk_nano(), StepShape::C1_K2);
        let tps = |schedule: Schedule, model: &LinkModel| {
            steady(&plan, &shape, schedule, Accounting::Lines, &GB10, Wire::from_model(model), 16).tokens_per_second(&shape)
        };
        let striped = LinkModel { rail_gbit_s: 196.0, ..LINK };
        for (model, blocking, overlapped) in [(LINK, 175.4, 184.9), (striped, 177.1, 186.0), (LINK_FAST, 184.4, 189.6), (LINK_SLOW, 151.5, 171.8)] {
            close(tps(Schedule::Blocking, &model), blocking, 0.06, &format!("blocking, {model:?}"));
            close(tps(Schedule::Overlapped, &model), overlapped, 0.06, &format!("overlapped, {model:?}"));
        }
        // The base time at which a second Spark stops paying for one request.
        for (shape, blocking, overlapped) in [(StepShape::C1_K2, 72.6, 115.3), (StepShape::C1_K0, 63.2, 103.1), (StepShape::C8_K0, 106.5, 165.7)] {
            close(break_even_base_us(&plan, &shape, Schedule::Blocking, Accounting::Lines, &GB10, 98e9), blocking, 0.1, shape.name);
            close(break_even_base_us(&plan, &shape, Schedule::Overlapped, Accounting::Lines, &GB10, 98e9), overlapped, 0.1, shape.name);
        }
        // With exact bytes and the blocking schedule this is the first ADR-009's 76.2 µs per exchange, less the payload.
        let exact = break_even_base_us(&plan, &shape, Schedule::Blocking, Accounting::Exact, &GB10, 98e9);
        close(exact + 2_994_688.0 * 8.0 / 98e3 / 111.0, projection::c1_k2().break_even_exchange_us(PRACTICAL_GB_S), 0.2, "break-even per exchange");
    }

    /// The tables of ADR-009, whose exchanges carry two sums behind a latent MoE: whole lines, with
    /// the launch order of TP = 1 and with the one that hides exchanges.
    #[test]
    fn the_tables_of_adr_009() {
        let plan = Plan::nemochonk_nano().as_run();
        let both = [Schedule::Blocking, Schedule::Overlapped];
        let step = |shape: &StepShape, gb_per_s: f64, link: &LinkModel| {
            both.map(|s| steady(&plan, shape, s, Accounting::Lines, &Machine { gb_per_s, ..GB10 }, Wire::from_model(link), 16).step_ms())
        };
        let check = |ms: f64, tokens: f64, want: (f64, f64), what: &str| {
            close(ms, want.0, 0.006, what);
            close(tokens * 1e3 / ms, want.1, 0.06, what);
        };
        // The second row has the live acceptance of 52.71%. ms and tok/s of TP = 1, then of both orders.
        for (shape, gb_per_s, tokens, one, two) in [
            (StepShape::C1_K2, 225.0, 2.143, (19.31, 111.0), [(12.31, 174.1), (11.68, 183.5)]),
            (StepShape::C1_K2, 225.0, 2.054, (19.31, 106.4), [(12.31, 166.8), (11.68, 175.9)]),
            (StepShape::C1_K2, 273.0, 2.143, (16.15, 132.7), [(10.61, 202.0), (9.97, 214.8)]),
            (StepShape::C1_K0, 225.0, 1.0, (15.14, 66.1), [(9.66, 103.5), (9.14, 109.4)]),
            (StepShape::C8_K0, 225.0, 8.0, (25.93, 308.5), [(16.28, 491.5), (15.51, 515.8)]),
        ] {
            check(plan.ledger(&shape).tp1_ms(gb_per_s), tokens, one, "TP = 1");
            for (ms, want) in step(&shape, gb_per_s, &LINK).into_iter().zip(two) {
                check(ms, tokens, want, shape.name);
            }
        }
        let k2 = StepShape::C1_K2;
        for (link, two) in [(LINK_FAST, [(11.67, 183.7), (11.35, 188.8)]), (LINK_SLOW, [(14.23, 150.6), (12.56, 170.6)])] {
            for (ms, want) in step(&k2, 225.0, &link).into_iter().zip(two) {
                check(ms, 2.143, want, "another link");
            }
        }
        for (schedule, base_us) in both.into_iter().zip([71.8, 114.2]) {
            close(break_even_base_us(&plan, &k2, schedule, Accounting::Lines, &GB10, 98e9), base_us, 0.1, "break-even");
        }
        for (shape, rate, margins) in [(k2, 165.0, [14.8, 34.4]), (StepShape::C1_K0, 90.0, [23.1, 47.6])] {
            for (schedule, base_us) in both.into_iter().zip(margins) {
                let found = base_us_for_rate(&plan, &shape, schedule, Accounting::Lines, &GB10, 98e9, rate);
                close(found, base_us, 0.1, "gate G-T3");
            }
        }
        for (context, two) in [(131_072, [164.2, 172.6]), (524_288, [139.6, 145.6])] {
            for (ms, want) in step(&StepShape { context, ..k2 }, 225.0, &LINK).into_iter().zip(two) {
                close(2.143e3 / ms, want, 0.06, "a long context");
            }
        }
    }

    /// The search ended where it began, at 10 ms, and gave those out: as the margin of a rate that leaves 19 ms
    /// to an exchange, and of one that any link meets.
    #[test]
    fn a_margin_of_more_than_ten_milliseconds_is_found_and_one_without_end_is_infinite() {
        // A step of 1 ms of work and 100 exchanges that it waits for.
        let step_ms = |base_ps: Ps| 1.0 + 100.0 * ms_from_ps(base_ps);
        for (target_ms, base_us) in [(0.5, 0.0), (1.0, 0.0), (3.0, 20.0), (1_000.0, 9_990.0), (1_001.0, 10_000.0), (1_002.0, 10_010.0), (2e9, 2e10 - 10.0)] {
            let found = greatest_base_us(target_ms, step_ms);
            assert!((found - base_us).abs() <= 2e-3, "a step of {target_ms} ms: {found} µs, not {base_us}");
        }
        assert_eq!(greatest_base_us(f64::INFINITY, step_ms), f64::INFINITY);
        assert_eq!(greatest_base_us(1e30, step_ms), f64::INFINITY, "more than the clocks count");
        // One token a second: 2,143 ms for a step of 12 ms with 111 exchanges.
        let (plan, k2) = (Plan::nemochonk_nano(), StepShape::C1_K2);
        let found = base_us_for_rate(&plan, &k2, Schedule::Blocking, Accounting::Lines, &GB10, 98e9, 1.0);
        let step = |base_us: f64| {
            run(&Program::new(&plan, &k2, Schedule::Blocking, Accounting::Lines, &GB10), Wire { base_ps: (base_us * 1e6) as Ps, bits_per_s: 98e9 }, 4).step_ms()
        };
        let target_ms = k2.tokens_per_step() * 1e3;
        assert!(found > 19_000.0 && found < 19_500.0, "{found} µs");
        assert!(step(found) < target_ms && step(found + 0.01) >= target_ms, "{} ms and {} ms around {target_ms} ms", step(found), step(found + 0.01));
        assert_eq!(base_us_for_rate(&plan, &k2, Schedule::Overlapped, Accounting::Lines, &GB10, 98e9, 0.0), f64::INFINITY, "no rate at all is asked for");
    }

    /// Gate G-T3 of ADR-009 (c1: `speculative` ≥ 165 tok/s, `lossless_k0` ≥ 90 tok/s) in terms
    /// of the one number nobody has measured: the base time of an exchange.
    #[test]
    fn the_link_time_that_gate_g_t3_leaves() {
        let plan = Plan::nemochonk_nano();
        for (shape, rate, blocking, overlapped) in [(StepShape::C1_K2, 165.0, 15.6, 36.1), (StepShape::C1_K0, 90.0, 23.3, 48.0)] {
            let at = |schedule: Schedule| base_us_for_rate(&plan, &shape, schedule, Accounting::Lines, &GB10, 98e9, rate);
            close(at(Schedule::Blocking), blocking, 0.1, shape.name);
            close(at(Schedule::Overlapped), overlapped, 0.1, shape.name);
            // The assumption of ADR-009 is 8.7 µs: both schedules pass at the roofline.
            assert!(at(Schedule::Blocking) > 8.7 && at(Schedule::Overlapped) > 2.0 * at(Schedule::Blocking), "{}", shape.name);
        }
        // Blocking, a step grows by its exchanges times the base time: 111 × (15.6 − 8.7) µs on
        // 12.221 ms is the step of 165 tok/s.
        let k2 = StepShape::C1_K2;
        let step = |base_us: f64| {
            run(&Program::new(&plan, &k2, Schedule::Blocking, Accounting::Lines, &GB10), Wire { base_ps: (base_us * 1e6) as Ps, bits_per_s: 98e9 }, 4)
        };
        close(step(15.6).step_ms() - step(8.7).step_ms(), 111.0 * 6.9e-3, 1e-6, "blocking: linear in the base time");
        // Overlapped it is not linear: at K = 0 the latent exchange hides behind the 40 µs of
        // the K02 and the shared expert, and no longer does when the link takes longer than that.
        let k0 = StepShape::C1_K0;
        let waits = |base_us: f64| {
            run(&Program::new(&plan, &k0, Schedule::Overlapped, Accounting::Lines, &GB10), Wire { base_ps: (base_us * 1e6) as Ps, bits_per_s: 98e9 }, 1).waits
                [0]
        };
        assert_eq!((waits(8.7), waits(30.0), waits(48.0)), (45, 45, 45 + 28));
    }

    #[test]
    fn the_kernel_time_of_a_sublayer_against_its_exchanges() {
        let (plan, shape) = (Plan::nemochonk_nano(), StepShape::C1_K2);
        let rows = sublayers(&plan, &shape, Accounting::Lines, &GB10, link());
        let find = |what: &str| *rows.iter().find(|r| r.what == what).unwrap();
        // The rows add up to the step at TP = 1.
        close(rows.iter().map(|r| r.count as f64 * r.tp1_us).sum::<f64>() / 1e3, plan.ledger(&shape).tp1_ms(PRACTICAL_GB_S), 1e-3, "TP = 1 step");
        let (gdp, dsa, moe, mlp) = (find("GDP mixer"), find("DSA mixer"), find("latent MoE"), find("dense MLP"));
        close(gdp.tp1_us, 184.8, 0.1, "GDP mixer at TP = 1");
        close(gdp.rank_us, 97.5, 0.1, "GDP mixer on one rank");
        close(moe.tp1_us, 299.7, 0.1, "latent MoE at TP = 1");
        close(moe.rank_us, 179.6, 0.1, "latent MoE on one rank");
        // One exchange of [3, 3072] FP32 is 8.7 + 3.0 µs one way; of [3, 768], 8.7 + 0.75.
        close(mlp.blocking_us, 11.71, 0.01, "one exchange");
        close(moe.blocking_us, 11.71 + 9.45, 0.01, "the two exchanges of a latent MoE");
        close(moe.overlapped_us, 11.71, 0.01, "of which one cannot hide");
        // Every DSA mixer is followed by a latent MoE: its exchange always hides.
        assert_eq!((dsa.exchanges, dsa.overlapped_us), (1, 0.0));
        // 12 of the 32 GDP mixers are in blocks without a latent MoE.
        close(gdp.overlapped_us, 12.0 / 32.0 * 11.71, 0.01, "GDP mixers that wait");
        close(gdp.speedup(Schedule::Blocking), 1.69, 0.01, "GDP mixer");
        close(dsa.speedup(Schedule::Blocking), 1.37, 0.01, "DSA mixer: its k and v rows and the indexer are on both ranks");
        close(moe.speedup(Schedule::Overlapped), 1.57, 0.01, "latent MoE");
        assert_eq!(rows.len(), 6);
        assert_eq!(sublayers(&plan, &StepShape::C1_K0, Accounting::Lines, &GB10, link()).len(), 5);
    }

    /// The follower's GDP half on the 64-token grid must not share a queue with the exchanges.
    #[test]
    fn a_mirror_on_the_rail_of_the_exchanges_stalls_the_step() {
        let plan = Plan::nemochonk_nano();
        let program = Program::new(&plan, &StepShape::C1_K2, Schedule::Overlapped, Accounting::Lines, &GB10);
        let quiet = run(&program, link(), 1);
        let mirror = plan.state().gdp_rank_bytes;
        close(ms_from_ps(link().payload_ps(mirror)), 1.160, 0.001, "14.2 MB on one rail");
        let mut stalled = Recurrence::new(link());
        stalled.background_write(1, mirror);
        stalled.step(&program);
        // The leader waits for the follower's first partial behind the mirror.
        close(stalled.timing().step_ms() - quiet.step_ms(), 1.060, 0.005, "a step behind a mirror write");
        // Eight slots that checkpoint in the same step: past the 2 ms wait budget of ADR-009.
        assert!(ms_from_ps(link().payload_ps(8 * mirror)) > 2.0);
        // The direction does not matter: a rank whose partial leaves late keeps its peer waiting,
        // and then waits for that peer's partials in turn.
        let mut other = Recurrence::new(link());
        other.background_write(0, mirror);
        other.step(&program);
        close(other.timing().step_ms() - quiet.step_ms(), 1.060, 0.005, "a step behind a write of the leader");
        // A write of nothing, or one that has left the rail before the first partial, costs nothing.
        let mut early = Recurrence::new(link());
        early.background_write(1, 0);
        early.background_write(1, 1_024);
        early.step(&program);
        assert_eq!(early.timing(), quiet);
    }

    #[test]
    fn two_ranks_of_the_build_as_it_is() {
        let (plan, shape) = (Plan::nemochonk_nano(), StepShape::C1_K0);
        let timing = |schedule: Schedule| steady(&plan, &shape, schedule, Accounting::Lines, &GB10, link(), 16);
        // M1 today (M1_NOTES.md §3): 16.4 ms per K = 0 step, 12.7 ms of it streaming at the bound.
        let blocking = as_built_ms(&plan, &shape, Accounting::Lines, 16.4, 12.7, &timing(Schedule::Blocking));
        let overlapped = as_built_ms(&plan, &shape, Accounting::Lines, 16.4, 12.7, &timing(Schedule::Overlapped));
        close(blocking, 11.47, 0.01, "as built, blocking");
        close(1e3 / blocking, 87.2, 0.1, "as built, blocking, tok/s");
        close(overlapped, 10.95, 0.01, "as built, overlapped");
        close(1e3 / overlapped, 91.4, 0.1, "as built, overlapped, tok/s");
        // The formula of the projection, with its skew allowance and exact bytes, on the same build.
        close(projection::as_built_tp2_ms(&projection::c1_k0(), 16.4, 12.7, &LINK), 11.52, 0.01, "the first ADR-009's formula on M1's build");
    }
}
