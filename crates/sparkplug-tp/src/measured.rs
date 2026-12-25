//! A step on historical W25 kernel times: what the launches of that build took on a GB10, and what
//! two ranks would make of them.
//!
//! [`crate::overlap`] gives a kernel its bytes at 225 GB/s and 2.5 µs per launch: the build that the
//! design aims at. This module starts from the build there is. [`K2`] and [`K0`] have the time of
//! every launch of a step, `[MEASURED]` by the GPU lane on 2026-12-21 (build 2762403,
//! `bench --suite kernels`, a sync after every launch; docs/M2_NOTES.md §9 on `main` has the totals).
//! They are copied: nothing in this crate runs on a GPU.
//!
//! Four steps lead from there to TP = 2:
//!
//! 1. **A launch is a fixed time and its bytes at the rate of its [`Kernel`].** The rate is the slope
//!    through launches of different sizes; the fixed time is what is left of the launch.
//! 2. **In a step graph every launch costs [`GRAPH_CREDIT_US`] less** than with a sync behind it,
//!    because it starts while its predecessor ends. The one number is fitted to one step.
//! 3. **Two lanes share the memory** ([`Lanes::Two`]): the engine runs the routed experts beside the
//!    mixer. The bandwidth they get together is fitted to one step of a build.
//! 4. **A rank streams its part of the bytes, and every fixed time stays** ([`crate::rankview`]). That
//!    is on the safe side: of some of it a rank also has only half.
//!
//! The tests hold the first three against steps that nothing was fitted to. The fourth cannot be
//! checked on one Spark, and the link is still that of ADR-009: a time at TP = 2 is an `[ESTIMATE]`.
use crate::overlap::{greatest_base_us, Schedule};
use crate::rankview::{ExchangePoint, Ffn, Geometry, Head, Mixer, MoeSplit, Plan, StepShape};
use crate::simlink::Wire;

/// The kernels whose time grows with the weights they stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    /// K03 on INT4: a window of three rows, or one row.
    Int4Window,
    Int4Row,
    /// K03 on MXFP8.
    Mxfp8Window,
    Mxfp8Row,
    /// K06, the routed experts of the trunk.
    Experts,
    /// K08, those of the drafter.
    DraftExperts,
    /// K13's Q2 screen, of the head and of the draft head.
    Screen,
}

impl Kernel {
    /// GB/s at which its time grows with its bytes: the slope through launches of several sizes,
    /// for K03 those of the trunk (least squares of the relative errors), for K06 and the screen
    /// two. K08 was timed at one size and gets the fixed time of K06 `[ASSUMPTION]`.
    pub const fn gb_per_s(self) -> f64 {
        match self {
            Kernel::Int4Window => 225.4,
            Kernel::Int4Row => 221.4,
            Kernel::Mxfp8Window => 209.8,
            Kernel::Mxfp8Row => 232.4,
            Kernel::Experts => 192.7,
            Kernel::DraftExperts => 204.8,
            Kernel::Screen => 218.9,
        }
    }
}

/// One launch that streams weights, timed alone.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Timed {
    /// The tensor's role in the plan, which says what part of it a rank streams.
    pub role: &'static str,
    pub us: f64,
    /// MB it streams.
    pub mb: f64,
    pub kernel: Kernel,
}

const fn timed(role: &'static str, us: f64, mb: f64, kernel: Kernel) -> Timed {
    Timed { role, us, mb, kernel }
}

/// The launches of one kind of step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Profile {
    pub shape: StepShape,
    /// The step with a sync after every launch, ms.
    pub synced_ms: f64,
    pub tokens_per_step: f64,
    /// Kernels that stream no weights: µs per launch, the mean over a step.
    pub others: [(&'static str, f64); 7],
    pub trunk: &'static [Timed],
    pub drafts: &'static [[Timed; 10]],
}

impl Profile {
    pub fn tokens_per_second(&self, step_ms: f64) -> f64 {
        1e3 * self.tokens_per_step / step_ms
    }
}

/// c1, K = 2: 4,961 tokens of prompt and 256 generated, windows of three rows. `[MEASURED]`
pub const K2: Profile = Profile {
    shape: StepShape { name: "c1, K = 2", slots: 1, drafts: 2, head: Head::Screen, context: 4_961 },
    synced_ms: 23.880,
    tokens_per_step: 255.0 / 118.0,
    others: [("K01", 8.25), ("K02", 8.78), ("K05", 40.40), ("K09", 24.87), ("K11", 41.20), ("K12", 38.17), ("K14", 9.33)],
    trunk: &[
        timed("gdp.wqkv_gate", 155.5, 32.74, Kernel::Int4Window),
        timed("gdp.o_proj", 22.5, 2.73, Kernel::Int4Window),
        timed("dsa.qkv_proj", 78.7, 14.60, Kernel::Mxfp8Window),
        timed("dsa.indexer.wq_b", 20.6, 1.62, Kernel::Mxfp8Window),
        timed("dsa.o_proj", 75.9, 12.98, Kernel::Mxfp8Window),
        timed("mlp.w1", 106.2, 21.82, Kernel::Int4Window),
        // Too wide for the kernel of the others: an older one runs it, on one row too.
        timed("mlp.w2", 139.4, 21.82, Kernel::Int4Window),
        timed("moe.latent_down", 23.2, 2.43, Kernel::Mxfp8Window),
        timed("moe.experts", 191.4, 34.10, Kernel::Experts),
        timed("moe.latent_up", 18.3, 2.43, Kernel::Mxfp8Window),
        timed("moe.shared.w1", 43.6, 7.27, Kernel::Int4Window),
        timed("moe.shared.w2", 43.2, 7.27, Kernel::Int4Window),
        timed("head.q2.codes", 1_289.7, 251.66, Kernel::Screen),
    ],
    drafts: &[
        draft([
            // Two launches: its input for three rows does not fit the kernel's shared memory.
            timed("mtp.eagle", 112.1, 2.0 * 10.91, Kernel::Int4Window),
            timed("mtp.dsa.qkv_proj", 78.7, 14.60, Kernel::Mxfp8Window),
            timed("mtp.dsa.indexer.wq_b", 20.6, 1.62, Kernel::Mxfp8Window),
            // Three rows, as fast as one.
            timed("mtp.dsa.o_proj", 67.0, 12.98, Kernel::Mxfp8Row),
        ]),
        draft([
            timed("mtp.eagle", 57.7, 10.91, Kernel::Int4Row),
            timed("mtp.dsa.qkv_proj", 71.6, 14.60, Kernel::Mxfp8Row),
            timed("mtp.dsa.indexer.wq_b", 19.6, 1.62, Kernel::Mxfp8Row),
            timed("mtp.dsa.o_proj", 65.6, 12.98, Kernel::Mxfp8Row),
        ]),
    ],
};

/// A draft step: the fusion and the attention `fed` run over the rows it is given, the rest over one.
const fn draft(fed: [Timed; 4]) -> [Timed; 10] {
    let [eagle, qkv, wq_b, o_proj] = fed;
    [
        eagle,
        qkv,
        wq_b,
        o_proj,
        timed("mtp.moe.latent_down", 21.1, 2.43, Kernel::Mxfp8Row),
        timed("mtp.moe.experts", 177.6, 33.42, Kernel::DraftExperts),
        timed("mtp.moe.latent_up", 17.4, 2.43, Kernel::Mxfp8Row),
        timed("mtp.moe.shared.w1", 39.3, 7.27, Kernel::Int4Row),
        timed("mtp.moe.shared.w2", 40.3, 7.27, Kernel::Int4Row),
        // Through a Q2 copy of its rows, which the artifact does not have.
        timed("mtp.draft_head", 254.2, 43.01, Kernel::Screen),
    ]
}

/// c1, K = 0: 38 tokens of prompt and 256 generated, one row, the head through its screen. `[MEASURED]`
pub const K0: Profile = Profile {
    shape: StepShape { name: "c1, K = 0", slots: 1, drafts: 0, head: Head::Screen, context: 38 },
    synced_ms: 17.508,
    tokens_per_step: 1.0,
    others: [("K01", 10.81), ("K02", 8.80), ("K05", 35.71), ("K09", 18.74), ("K11", 14.24), ("K12", 17.10), ("K14", 8.89)],
    trunk: &[
        timed("gdp.wqkv_gate", 154.8, 32.74, Kernel::Int4Row),
        timed("gdp.o_proj", 19.4, 2.73, Kernel::Int4Row),
        timed("dsa.qkv_proj", 74.5, 14.60, Kernel::Mxfp8Row),
        timed("dsa.indexer.wq_b", 19.4, 1.62, Kernel::Mxfp8Row),
        timed("dsa.o_proj", 66.8, 12.98, Kernel::Mxfp8Row),
        timed("mlp.w1", 105.7, 21.82, Kernel::Int4Row),
        timed("mlp.w2", 127.4, 21.82, Kernel::Int4Row),
        timed("moe.latent_down", 21.7, 2.43, Kernel::Mxfp8Row),
        timed("moe.experts", 89.9, 14.54, Kernel::Experts),
        timed("moe.latent_up", 18.1, 2.43, Kernel::Mxfp8Row),
        timed("moe.shared.w1", 39.8, 7.27, Kernel::Int4Row),
        timed("moe.shared.w2", 40.0, 7.27, Kernel::Int4Row),
        timed("head.q2.codes", 1_207.2, 251.66, Kernel::Screen),
    ],
    drafts: &[],
};

/// How much less a launch costs in a step graph than with a sync behind it, µs. Fitted to a step
/// of 21.73 ms at K = 2 on one lane, `[MEASURED: nsys]` on the build before the drafter's experts got
/// the kernel timed here (0.585 ms of that step).
pub const GRAPH_CREDIT_US: f64 = 5.5;

/// How a build lays out a block with a latent MoE.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Lanes {
    /// Launch after launch.
    One(Schedule),
    /// The routed experts and `latent_up` beside the mixer and the shared expert (ADR-013 §3).
    Two {
        /// What both lanes get together while both stream, GB/s. A lane that streams alone does so
        /// at the rate of its kernel.
        gb_per_s: f64,
        /// Parts of it that go to the experts for each part that goes to the mixer.
        experts: f64,
    },
}

/// The build that [`K2`] and [`K0`] were timed on. The bandwidth is fitted to its step at K = 2: the
/// p50 of the time between events was 19.39 to 19.44 ms in five runs `[MEASURED]`. The experts have
/// the greater stream priority; with two parts to one, both lanes are at work for as long as in a
/// profile.
pub const A011A9B: Lanes = Lanes::Two { gb_per_s: 186.3, experts: 2.0 };
/// `main` at 411c82a, fitted to 18.45 ms at K = 2 `[MEASURED]`. Some of its kernels are faster than
/// the ones timed here; that is in the bandwidth too. The commits since then, up to e9a437f, were
/// measured at 18.50 ms and more, on a busier host.
pub const B809F2A: Lanes = Lanes::Two { gb_per_s: 213.8, experts: 2.0 };

/// What `main` at e9a437f serves to one, four and eight streams with different prompts, two drafts a
/// slot in the first case and one in the others `[MEASURED: docs/M2_NOTES.md §10 on `main`]`:
/// `(streams, drafts, decode tokens/s of all, median ms between the events of a stream)`.
pub const STREAMS: [(u32, u32, f64, f64); 3] = [(1, 2, 111.6, 19.18), (4, 1, 225.78, 29.25), (8, 1, 292.64, 45.55)];

/// What a launch costs in a step graph: a time in which it streams nothing, and MB at its rate.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Cost {
    fixed_us: f64,
    mb: f64,
    gb_per_s: f64,
}

impl Timed {
    /// The launch on a rank that streams `share` of its bytes; 1 is the launch as timed.
    fn cost(&self, share: f64) -> Cost {
        let gb_per_s = self.kernel.gb_per_s();
        let fixed_us = self.us - GRAPH_CREDIT_US - self.mb * 1e3 / gb_per_s;
        assert!(fixed_us >= 0.0, "{} took less time than its bytes at the rate of {:?}", self.role, self.kernel);
        Cost { fixed_us, mb: self.mb * share, gb_per_s }
    }
}

/// The part of a tensor that a rank streams, in whole lines: the same on both.
fn share(plan: &Plan, role: &str) -> f64 {
    let tensor = plan.tensor(role);
    tensor.view(0, &plan.geometry).lines as f64 / tensor.bytes as f64
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Act {
    Launch(Cost),
    /// A rank's partial of an exchange point goes on its way.
    Post(ExchangePoint),
    Await(ExchangePoint),
}

/// Two lanes that start together: the mixer's and the experts'. The later one ends the stretch.
type Stretch = [Vec<Act>; 2];

/// A step as one Spark runs it: alone, or as one of two.
struct Program {
    stretches: Vec<Stretch>,
}

struct Builder<'a> {
    profile: &'a Profile,
    lanes: Lanes,
    /// At TP = 2 the plan, and the exchange points of the step that are still to come.
    ranks: Option<(&'a Plan, std::vec::IntoIter<ExchangePoint>)>,
    stretches: Vec<Stretch>,
}

impl Builder<'_> {
    /// Launches of the trunk (`draft`: of that draft step), by the tensor they stream or by their kernel.
    fn launches(&self, draft: Option<usize>, names: &[&str]) -> Vec<Act> {
        let pass = draft.map_or(self.profile.trunk, |d| &self.profile.drafts[d]);
        let launch = |name: &str| {
            if let Some(&(_, us)) = self.profile.others.iter().find(|(kernel, _)| *kernel == name) {
                return Act::Launch(Cost { fixed_us: us - GRAPH_CREDIT_US, mb: 0.0, gb_per_s: 1.0 });
            }
            let timed = pass.iter().find(|t| t.role == name).unwrap_or_else(|| panic!("{name} was not timed"));
            Act::Launch(timed.cost(self.ranks.as_ref().map_or(1.0, |(plan, _)| share(plan, name))))
        };
        names.iter().map(|name| launch(name)).collect()
    }

    /// The next exchange point as its two halves; nothing at TP = 1.
    fn exchange(&mut self) -> [Vec<Act>; 2] {
        match &mut self.ranks {
            None => [Vec::new(), Vec::new()],
            Some((_, points)) => {
                let point = points.next().expect("the plan has a point for every exchange of the step");
                [vec![Act::Post(point)], vec![Act::Await(point)]]
            }
        }
    }

    fn run(&mut self, parts: &[&[Act]]) {
        self.stretches.push([parts.concat(), Vec::new()]);
    }

    /// Launches that end in an exchange the next one waits for.
    fn run_and_exchange(&mut self, launches: &[Act]) {
        let [post, wait] = self.exchange();
        self.run(&[launches, &post, &wait]);
    }

    /// A mixer and the latent MoE behind it.
    fn moe_block(&mut self, draft: Option<usize>, mixer: &[Act]) {
        let of = |name: &str| if draft.is_some() { format!("mtp.moe.{name}") } else { format!("moe.{name}") };
        let [down, experts, up, w1, w2] = ["latent_down", "experts", "latent_up", "shared.w1", "shared.w2"].map(of);
        let routed = self.launches(draft, &["K05", &down, &experts]);
        let up = self.launches(draft, &[&up]);
        let [read, w1, w2] = [["K02"].as_slice(), &[&w1], &[&w2]].map(|names| self.launches(draft, names));
        let [post_mixer, await_mixer] = self.exchange();
        let [post_latent, await_latent] = self.exchange();
        let [post_update, await_update] = self.exchange();
        match self.lanes {
            Lanes::One(Schedule::Blocking) => {
                self.run(&[mixer, &post_mixer, &await_mixer, &read, &routed, &post_latent, &await_latent, &up, &w1, &w2]);
            }
            Lanes::One(Schedule::Overlapped) => {
                self.run(&[mixer, &post_mixer, &routed, &post_latent, &await_mixer, &read, &w1, &w2, &await_latent, &up]);
            }
            // On 2762403 `w2` still waits for the other lane. That one ends first, so it is the same.
            Lanes::Two { .. } => {
                let routed = [routed, post_latent, await_latent, up].concat();
                self.stretches.push([[mixer, &post_mixer, &await_mixer, &read, &w1, &w2].concat(), routed]);
            }
        }
        self.run(&[&post_update, &await_update]);
    }
}

impl Program {
    fn new(profile: &Profile, lanes: Lanes, plan: Option<&Plan>) -> Program {
        const GDP: [&str; 3] = ["gdp.wqkv_gate", "K09", "gdp.o_proj"];
        const DSA: [&str; 6] = ["dsa.qkv_proj", "K11", "dsa.indexer.wq_b", "K11", "K12", "dsa.o_proj"];
        const DRAFT_DSA: [&str; 7] = ["K02", "mtp.dsa.qkv_proj", "K11", "mtp.dsa.indexer.wq_b", "K11", "K12", "mtp.dsa.o_proj"];
        assert!(lanes.can_stream(), "{lanes:?}: two lanes need a bandwidth above 0, and the experts a finite share of it");
        let blocks = plan.map_or(Geometry::NEMOCHONK_NANO, |p| p.geometry).blocks();
        assert!(plan.is_none_or(|p| p.moe == MoeSplit::Hidden), "only the hidden split gives both ranks the same work in every block");
        let ranks = plan.map(|p| (p, p.exchange_points(&profile.shape).into_iter()));
        let mut b = Builder { profile, lanes, ranks, stretches: Vec::new() };
        let read = b.launches(None, &["K02"]);
        b.run(&[&b.launches(None, &["K01"])]);
        for block in blocks {
            let mixer = b.launches(None, if block.mixer == Mixer::Gdp { &GDP } else { &DSA });
            b.run(&[&read]);
            match block.ffn {
                Ffn::LatentMoe => b.moe_block(None, &mixer),
                Ffn::None => b.run_and_exchange(&mixer),
                Ffn::DenseMlp => {
                    b.run_and_exchange(&mixer);
                    b.run_and_exchange(&b.launches(None, &["K02", "mlp.w1", "mlp.w2"]));
                }
            }
        }
        b.run_and_exchange(&b.launches(None, &["K02", "head.q2.codes"]));
        // The sampler; with drafts the verification too.
        b.run(&[&b.launches(None, if profile.drafts.is_empty() { &["K14"] } else { &["K14", "K14"] })]);
        for draft in 0..profile.drafts.len() {
            b.run_and_exchange(&b.launches(Some(draft), &["K01", "K02", "mtp.eagle"]));
            b.moe_block(Some(draft), &b.launches(Some(draft), &DRAFT_DSA));
            b.run_and_exchange(&b.launches(Some(draft), &["K02", "mtp.draft_head"]));
        }
        assert!(b.ranks.is_none_or(|(_, mut points)| points.next().is_none()), "the step leaves exchange points of the plan unused");
        Program { stretches: b.stretches }
    }

    /// Runs the step, with both ranks of TP = 2 in step: they do the same work at the same time, so
    /// a rank's own message and its peer's arrive together, and one rank stands for both.
    fn time(&self, lanes: Lanes, wire: Wire) -> StepTime {
        let mut clock = Clock { now: 0.0, rail_free: 0.0, arrivals: Vec::new(), wire };
        let mut time = StepTime::default();
        for stretch in &self.stretches {
            let mut running = [&stretch[0], &stretch[1]].map(|acts| Lane { acts, left: Vec::new() });
            loop {
                let at = [running[0].at(&mut clock), running[1].at(&mut clock)];
                let rates = lanes.rates(at.map(|phase| if let Some(Phase::Stream { gb_per_s, .. }) = phase { gb_per_s } else { 0.0 }));
                let ends = |lane: usize| {
                    at[lane].map(|phase| match phase {
                        Phase::Pass(us) | Phase::Wait(us) => us,
                        Phase::Stream { mb, .. } => mb * 1e3 / rates[lane],
                    })
                };
                let Some(us) = [ends(0), ends(1)].into_iter().flatten().reduce(f64::min) else { break };
                for (lane, rate) in running.iter_mut().zip(rates) {
                    lane.pass(us, rate);
                }
                clock.now += us;
                match at {
                    [Some(_), Some(_)] => time.both_ms += us / 1e3,
                    [Some(_), None] => time.mixer_ms += us / 1e3,
                    _ => time.experts_ms += us / 1e3,
                }
                if at.iter().flatten().all(|phase| matches!(phase, Phase::Wait(_))) {
                    time.idle_ms += us / 1e3;
                }
            }
        }
        time.ms = clock.now / 1e3;
        time
    }
}

/// How long a step takes, and who runs when.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct StepTime {
    pub ms: f64,
    /// Of it: both lanes are at work; the mixer's lane alone (all of the step that has one lane); the
    /// experts' lane alone. A lane that waits for the link counts as at work.
    pub both_ms: f64,
    pub mixer_ms: f64,
    pub experts_ms: f64,
    /// Every lane there is waits for the link.
    pub idle_ms: f64,
}

/// What a lane is at.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Phase {
    /// The fixed part of a launch, µs.
    Pass(f64),
    Stream {
        mb: f64,
        gb_per_s: f64,
    },
    /// For a message, µs.
    Wait(f64),
}

struct Lane<'a> {
    acts: &'a [Act],
    /// Of the act the lane is at, what is still to come, the last first.
    left: Vec<Phase>,
}

struct Clock {
    now: f64,
    /// When the rail has sent what was posted, and when each message arrives, µs.
    rail_free: f64,
    arrivals: Vec<(usize, f64)>,
    wire: Wire,
}

impl Lane<'_> {
    /// The phase the lane is in now, or `None` at its end. Posts take no time.
    fn at(&mut self, clock: &mut Clock) -> Option<Phase> {
        // What rounding leaves of a phase is not a phase.
        const NOTHING: f64 = 1e-9;
        loop {
            match self.left.last() {
                Some(Phase::Pass(rest) | Phase::Wait(rest) | Phase::Stream { mb: rest, .. }) if *rest <= NOTHING => drop(self.left.pop()),
                Some(&phase) => return Some(phase),
                None => {
                    let (act, rest) = self.acts.split_first()?;
                    self.acts = rest;
                    match act {
                        Act::Launch(cost) => self.left = vec![Phase::Stream { mb: cost.mb, gb_per_s: cost.gb_per_s }, Phase::Pass(cost.fixed_us)],
                        Act::Post(p) => {
                            clock.rail_free = clock.rail_free.max(clock.now) + clock.wire.payload_ps(p.bytes()) as f64 / 1e6;
                            clock.arrivals.push((p.point, clock.rail_free + clock.wire.base_ps as f64 / 1e6));
                        }
                        Act::Await(p) => {
                            let message = clock.arrivals.iter().position(|(point, _)| *point == p.point).expect("a message is posted before it is awaited");
                            self.left = vec![Phase::Wait(clock.arrivals.swap_remove(message).1 - clock.now)];
                        }
                    }
                }
            }
        }
    }

    fn pass(&mut self, us: f64, gb_per_s: f64) {
        match self.left.last_mut() {
            Some(Phase::Pass(rest) | Phase::Wait(rest)) => *rest -= us,
            Some(Phase::Stream { mb, .. }) => *mb -= us * gb_per_s / 1e3,
            None => {}
        }
    }
}

impl Lanes {
    /// Whether two lanes have a bandwidth to share, and shares of it that can be computed. If not, a
    /// step on them would never end, nor would the loop that runs it.
    fn can_stream(self) -> bool {
        match self {
            Lanes::One(_) => true,
            Lanes::Two { gb_per_s, experts } => gb_per_s > 0.0 && (0.0..f64::INFINITY).contains(&experts),
        }
    }

    /// GB/s at which the lanes stream when their kernels could at `wanted`: what one lane leaves of
    /// its parts goes to the other.
    fn rates(self, wanted: [f64; 2]) -> [f64; 2] {
        match self {
            Lanes::Two { gb_per_s, experts, .. } if wanted[0] > 0.0 && wanted[1] > 0.0 && wanted[0] + wanted[1] > gb_per_s => {
                let experts = (gb_per_s * experts / (1.0 + experts)).clamp(gb_per_s - wanted[0], wanted[1]);
                [gb_per_s - experts, experts]
            }
            _ => wanted,
        }
    }
}

/// The step of `profile` on one Spark.
pub fn one_spark(profile: &Profile, lanes: Lanes) -> StepTime {
    Program::new(profile, lanes, None).time(lanes, Wire::INSTANT)
}

/// The step of `profile` on two Sparks under `plan`. `[ESTIMATE]`
pub fn two_sparks(profile: &Profile, lanes: Lanes, plan: &Plan, wire: Wire) -> StepTime {
    Program::new(profile, lanes, Some(plan)).time(lanes, wire)
}

/// The base time of the link, in µs, up to which two Sparks take less than `target_ms` a step; 0 if
/// they do not even without a base time. `[ESTIMATE]`
pub fn base_us_at(profile: &Profile, lanes: Lanes, plan: &Plan, bits_per_s: f64, target_ms: f64) -> f64 {
    let program = Program::new(profile, lanes, Some(plan));
    greatest_base_us(target_ms, |base_ps| program.time(lanes, Wire { base_ps, bits_per_s }).ms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overlap::{self, steady, Machine};
    use crate::projection::LINK;
    use crate::rankview::{Accounting, Collective, Site};
    use crate::simlink::Ps;

    const ONE_LANE: Lanes = Lanes::One(Schedule::Blocking);

    #[track_caller]
    fn close(got: f64, want: f64, tolerance: f64) {
        assert!((got - want).abs() <= tolerance, "{got} is not {want} ± {tolerance}");
    }

    fn plan() -> Plan {
        Plan::nemochonk_nano().as_run()
    }

    /// Fixed time in µs and GB/s of a line through launches: least squares of the relative errors.
    fn line(launches: &[&Timed]) -> (f64, f64) {
        let sum = |f: &dyn Fn(&Timed) -> f64| launches.iter().map(|t| f(t) / (t.us * t.us)).sum::<f64>();
        let (n, x, y, xx, xy) = (sum(&|_| 1.0), sum(&|t| t.mb), sum(&|t| t.us), sum(&|t| t.mb * t.mb), sum(&|t| t.mb * t.us));
        let us_per_mb = (n * xy - x * y) / (n * xx - x * x);
        ((y - us_per_mb * x) / n, 1e3 / us_per_mb)
    }

    #[test]
    fn the_rate_of_a_kernel_is_the_slope_through_its_launches() {
        let of = |launches: &'static [Timed], kernel: Kernel| launches.iter().filter(|t| t.kernel == kernel && t.role != "mlp.w2").collect::<Vec<_>>();
        for (kernel, launches, fixed_us) in [
            (Kernel::Int4Window, of(K2.trunk, Kernel::Int4Window), 10.6),
            (Kernel::Int4Row, of(K0.trunk, Kernel::Int4Row), 7.1),
            (Kernel::Mxfp8Window, of(K2.trunk, Kernel::Mxfp8Window), 10.1),
            (Kernel::Mxfp8Row, of(K0.trunk, Kernel::Mxfp8Row), 10.3),
            (Kernel::Experts, [of(K2.trunk, Kernel::Experts), of(K0.trunk, Kernel::Experts)].concat(), 14.4),
            // Both on one row.
            (Kernel::Screen, [of(K0.trunk, Kernel::Screen), of(&K2.drafts[1], Kernel::Screen)].concat(), 57.7),
        ] {
            assert!(launches.len() >= 2, "{kernel:?} was timed at one size");
            let (fixed, rate) = line(&launches);
            close(rate, kernel.gb_per_s(), 0.06);
            close(fixed, fixed_us, 0.06);
            // INT4 lies on its line within 1.7%; small MXFP8 launches are up to a fifth off, so a
            // launch keeps its own time and takes only the rate from here.
            let off = launches.iter().map(|t| ((fixed + t.mb * 1e3 / rate) / t.us - 1.0).abs()).fold(0.0, f64::max);
            assert!(off < if matches!(kernel, Kernel::Mxfp8Window | Kernel::Mxfp8Row) { 0.19 } else { 0.018 }, "{kernel:?}: {off}");
        }
        let k08 = of(&K2.drafts[1], Kernel::DraftExperts)[0];
        close(k08.mb * 1e3 / (k08.us - 14.45), Kernel::DraftExperts.gb_per_s(), 0.06);
    }

    #[test]
    fn the_launches_stream_the_tensors_of_the_plan() {
        let plan = plan();
        let record = |role: &str| plan.tensor(role).unit_bytes(&plan.geometry) as f64 / 1e6;
        for t in [K2.trunk, K0.trunk, &K2.drafts[0], &K2.drafts[1]].concat() {
            let want = match t.role {
                // Distinct experts of a launch: a mean over the step for the trunk, ten for a draft.
                "moe.experts" => (t.mb / record(t.role) * 1e2).round() / 1e2 * record(t.role),
                "mtp.moe.experts" => 10.0 * record(t.role),
                "head.q2.codes" => (plan.tensor("head.q2.codes").bytes + plan.tensor("head.q2.params").bytes) as f64 / 1e6,
                // 2-bit codes and 4 bytes per 64 of them.
                "mtp.draft_head" => 44_800.0 * 3_072.0 * (0.25 + 4.0 / 64.0) / 1e6,
                "mtp.eagle" if t.kernel == Kernel::Int4Window => 2.0 * plan.tensor(t.role).bytes as f64 / 1e6,
                _ => plan.tensor(t.role).bytes as f64 / 1e6,
            };
            close(t.mb, want, 0.011);
            // One rank stands for both.
            let tensor = plan.tensor(t.role);
            assert_eq!(tensor.view(0, &plan.geometry).lines, tensor.view(1, &plan.geometry).lines, "{}", t.role);
        }
    }

    /// Launches of a program and their time with a sync behind each, ms.
    fn synced(program: &Program) -> (usize, f64) {
        let costs = program.stretches.iter().flat_map(|s| s.iter().flatten()).filter_map(|act| if let Act::Launch(c) = act { Some(c) } else { None });
        costs.fold((0, 0.0), |(n, ms), c| (n + 1, ms + (c.fixed_us + GRAPH_CREDIT_US + c.mb * 1e3 / c.gb_per_s) / 1e3))
    }

    #[test]
    fn the_launches_add_up_to_the_measured_steps() {
        // K = 0: the 396 launches of the run. Its full head ran twice in 255 steps: 0.016 ms per step.
        let (launches, ms) = synced(&Program::new(&K0, ONE_LANE, None));
        assert_eq!(launches, 396);
        close(ms + 0.016, K0.synced_ms, 0.002);
        // K = 2: the run had 438.5 per step, two K01 and two K02 more.
        let (launches, ms) = synced(&Program::new(&K2, ONE_LANE, None));
        assert_eq!(launches, 435);
        close(ms, K2.synced_ms, 0.012);
        // Lanes change who runs beside whom, not the launches.
        for lanes in [Lanes::One(Schedule::Overlapped), A011A9B, B809F2A] {
            assert_eq!(synced(&Program::new(&K2, lanes, None)).0, 435);
        }
    }

    #[test]
    fn lanes_that_get_nowhere_are_refused() {
        let two = |gb_per_s, experts| Lanes::Two { gb_per_s, experts };
        for lanes in [two(0.0, 2.0), two(-1.0, 2.0), two(f64::NAN, 2.0), two(186.3, -1.0), two(186.3, -0.5), two(186.3, f64::INFINITY), two(186.3, f64::NAN)] {
            assert!(!lanes.can_stream(), "{lanes:?}");
        }
        // No part for the experts while the mixer streams, or no limit at all: slow or fast, but a step.
        for lanes in [ONE_LANE, A011A9B, B809F2A, two(1e-3, 2.0), two(186.3, 0.0), two(f64::INFINITY, 2.0)] {
            let step = one_spark(&K2, lanes);
            assert!(step.ms.is_finite() && step.ms > 0.0, "{lanes:?}: {step:?}");
        }
        // A link that carries nothing makes a step long, not endless.
        assert!(two_sparks(&K2, A011A9B, &plan(), Wire { base_ps: 0, bits_per_s: 0.0 }).ms > 1e9);
    }

    #[test]
    #[should_panic(expected = "two lanes need a bandwidth above 0")]
    fn a_step_without_bandwidth_does_not_run_for_ever() {
        let _ = one_spark(&K2, Lanes::Two { gb_per_s: 0.0, experts: 2.0 });
    }

    #[test]
    fn one_number_takes_the_launches_into_the_graph() {
        // The step it is fitted to had another kernel for the drafter's experts: 0.585 ms, twice K08 here.
        let k08 = 2.0 * (177.6 - GRAPH_CREDIT_US) / 1e3;
        close(one_spark(&K2, ONE_LANE).ms - k08 + 0.585, 21.73, 0.02);
        // Not fitted: 15.03 to 15.08 ms at K = 0 on one lane (build 4e4c3c1) `[MEASURED]`.
        close(one_spark(&K0, ONE_LANE).ms, 15.31, 0.01);
        close(one_spark(&K0, ONE_LANE).ms / 15.055, 1.0, 0.02);
    }

    /// The same number holds in every part of the step: an nsys profile of the one-lane step
    /// `[MEASURED]`, 115 warm steps, µs per step from the end of the kernel before.
    #[test]
    fn the_graph_credit_holds_stage_by_stage() {
        let b = Builder { profile: &K2, lanes: ONE_LANE, ranks: None, stretches: Vec::new() };
        let us = |draft: Option<usize>, names: &[&str]| -> f64 {
            b.launches(draft, names).iter().map(|act| if let Act::Launch(c) = act { c.fixed_us + c.mb * 1e3 / c.gb_per_s } else { 0.0 }).sum()
        };
        let trunk: [(f64, f64, &[&str]); 6] = [
            (6_180.8, 32.0, &["K02", "gdp.wqkv_gate", "K09", "gdp.o_proj"]),
            (2_117.9, 8.0, &["K02", "dsa.qkv_proj", "K11", "dsa.indexer.wq_b", "K11", "K12", "dsa.o_proj"]),
            (7_119.4, 28.0, &["K02", "K05", "moe.latent_down", "moe.experts", "moe.latent_up"]),
            (2_122.0, 28.0, &["moe.shared.w1", "moe.shared.w2"]),
            (971.3, 4.0, &["K02", "mlp.w1", "mlp.w2"]),
            (1_305.6, 1.0, &["K01", "K02", "head.q2.codes", "K14", "K14"]),
        ];
        for (nsys, count, names) in trunk {
            close(count * us(None, names) / nsys, 1.0, 0.021);
        }
        // Without the drafter's routed experts, whose kernel is another one here.
        let rest = ["K01", "K02", "mtp.eagle", "K02", "mtp.dsa.qkv_proj", "K11", "mtp.dsa.indexer.wq_b", "K11", "K12", "mtp.dsa.o_proj"];
        let one_row = ["mtp.moe.latent_up", "mtp.moe.shared.w1", "mtp.moe.shared.w2", "K02", "mtp.draft_head"];
        for (draft, nsys) in [(0, 677.4), (1, 603.5)] {
            close((us(Some(draft), &rest) + us(Some(draft), &one_row)) / nsys, 1.0, 0.06);
        }
    }

    #[test]
    fn two_lanes_share_the_memory_as_the_engine_does() {
        close(one_spark(&K2, A011A9B).ms, 19.42, 0.01);
        close(one_spark(&K2, B809F2A).ms, 18.45, 0.01);
        // Not fitted: the same build at K = 0, 70.0 tok/s `[MEASURED]`.
        close(one_spark(&K0, A011A9B).ms, 14.20, 0.01);
        close(one_spark(&K0, A011A9B).ms / (1e3 / 70.0), 1.0, 0.007);
        // Not fitted but for the parts of a lane: an nsys profile shortly before 411c82a has both lanes
        // at work for 9.6 of 18.7 ms, the mixer's alone for 8.5 and the experts' for 0.6 `[MEASURED]`.
        let time = one_spark(&K2, B809F2A);
        close(time.both_ms, 9.29, 0.01);
        close(time.mixer_ms, 9.17, 0.01);
        assert_eq!((time.experts_ms, time.idle_ms), (0.0, 0.0));
    }

    #[test]
    fn a_lane_leaves_what_it_does_not_need() {
        let lanes = |gb_per_s, experts| Lanes::Two { gb_per_s, experts };
        assert_eq!(lanes(180.0, 2.0).rates([200.0, 200.0]), [60.0, 120.0]);
        assert_eq!(lanes(180.0, 2.0).rates([200.0, 100.0]), [80.0, 100.0], "the experts' kernel cannot take its two parts");
        assert_eq!(lanes(180.0, 1.0).rates([30.0, 200.0]), [30.0, 150.0], "the mixer's cannot take its one");
        assert_eq!(lanes(180.0, 2.0).rates([200.0, 0.0]), [200.0, 0.0], "alone, a kernel has its own rate");
        assert_eq!(lanes(450.0, 2.0).rates([200.0, 200.0]), [200.0, 200.0]);
        assert_eq!(ONE_LANE.rates([200.0, 0.0]), [200.0, 0.0]);
    }

    /// Two lanes by hand, with a message from each.
    #[test]
    fn a_stretch_of_two_lanes_by_hand() {
        let launch = |fixed_us, mb| Act::Launch(Cost { fixed_us, mb, gb_per_s: 200.0 });
        // 12,500 bytes: 1 µs on a rail of 100 Gb/s.
        let point = |point| ExchangePoint { point, site: Site::MlpUpdate, block: None, draft: None, collective: Collective::AllReduce, rows: 1, width: 3_125 };
        let lanes = Lanes::Two { gb_per_s: 240.0, experts: 2.0 };
        let run = |acts: [Vec<Act>; 2]| {
            let time = Program { stretches: vec![acts] }.time(lanes, Wire { base_ps: 10_000_000, bits_per_s: 100e9 });
            [time.ms, time.both_ms, time.mixer_ms, time.experts_ms, time.idle_ms].map(|ms| (ms * 1e9).round() / 1e6)
        };
        // 100 MB each: 80 and 160 GB/s until the experts are done after 625 µs, then 50 MB at 200.
        assert_eq!(run([vec![launch(0.0, 100.0)], vec![launch(0.0, 100.0)]]), [875.0, 625.0, 250.0, 0.0, 0.0]);
        // The experts start 100 µs late: the mixer has 20 MB by then.
        assert_eq!(run([vec![launch(0.0, 100.0)], vec![launch(100.0, 100.0)]]), [875.0, 725.0, 150.0, 0.0, 0.0]);
        // Both post at once: the second message leaves when the first has, 1 µs later.
        let send = |p| vec![launch(5.0, 0.0), Act::Post(point(p)), Act::Await(point(p))];
        assert_eq!(run([send(0), send(1)]), [17.0, 16.0, 0.0, 1.0, 12.0]);
        // One lane waits while the other works: nobody is idle.
        assert_eq!(run([vec![Act::Post(point(0)), Act::Await(point(0))], vec![launch(30.0, 0.0)]]), [30.0, 11.0, 0.0, 19.0, 0.0]);
        // Work behind a post hides the message: 11 µs of link behind 30 of work.
        assert_eq!(run([vec![Act::Post(point(0)), launch(30.0, 0.0), Act::Await(point(0))], vec![]]), [30.0, 0.0, 30.0, 0.0, 0.0]);
    }

    /// One lane on two Sparks is a program that the recurrence of [`overlap`] can run too.
    #[test]
    fn one_lane_takes_as_long_as_the_recurrence_says() {
        let wire = Wire::from_model(&LINK);
        for (profile, plan) in [(&K2, plan()), (&K0, plan()), (&K2, Plan::nemochonk_nano())] {
            for schedule in [Schedule::Blocking, Schedule::Overlapped] {
                let lanes = Lanes::One(schedule);
                let program = Program::new(profile, lanes, Some(&plan));
                let acts = program.stretches.iter().flat_map(|s| &s[0]).map(|act| match *act {
                    Act::Launch(c) => overlap::Act::Work([((c.fixed_us + c.mb * 1e3 / c.gb_per_s) * 1e6).round() as Ps; 2]),
                    Act::Post(p) => overlap::Act::Post(p.point),
                    Act::Await(p) => overlap::Act::Await(p.point),
                });
                let points = plan.exchange_points(&profile.shape);
                let same = overlap::Program { shape: profile.shape, schedule, points, acts: acts.collect(), bytes: [0.0; 2], launches: 0 };
                let (want, got) = (overlap::run(&same, wire, 1), program.time(lanes, wire));
                close(got.ms, want.step_ms(), 1e-6);
                close(got.idle_ms, want.exchange_ms(), 1e-6);
            }
        }
    }

    /// The figures of docs/V2_TP2_NOTES.md: ms per step and tok/s on two Sparks. `[ESTIMATE]`
    #[test]
    fn what_two_sparks_would_make_of_the_engine() {
        let (plan, wire) = (plan(), Wire::from_model(&LINK));
        for (profile, lanes, ms, rate) in [
            (&K2, ONE_LANE, 14.79, 146.1),
            (&K2, Lanes::One(Schedule::Overlapped), 14.16, 152.6),
            (&K2, A011A9B, 11.66, 185.3),
            (&K2, B809F2A, 11.31, 191.1),
            (&K0, ONE_LANE, 10.26, 97.5),
            (&K0, A011A9B, 8.63, 115.9),
            (&K0, B809F2A, 8.37, 119.5),
        ] {
            let time = two_sparks(profile, lanes, &plan, wire);
            close(time.ms, ms, 0.006);
            close(profile.tokens_per_second(time.ms), rate, 0.06);
        }
        // Two sums behind every latent MoE instead of one, and three rows to the first draft: 0.09 ms.
        let one_sum = two_sparks(&K2, B809F2A, &Plan::nemochonk_nano(), wire);
        close(two_sparks(&K2, B809F2A, &plan, wire).ms - one_sum.ms, 0.090, 0.001);
        // The link takes 0.99 ms of the step.
        close(two_sparks(&K2, B809F2A, &plan, wire).ms - two_sparks(&K2, B809F2A, &plan, Wire::INSTANT).ms, 0.99, 0.01);
    }

    #[test]
    fn how_slow_the_link_may_be() {
        let plan = plan();
        let base = |profile: &Profile, lanes, target_ms| base_us_at(profile, lanes, &plan, LINK.rail_gbit_s * 1e9, target_ms);
        // Gate G-T3, both clauses.
        close(base(&K2, A011A9B, 1e3 * K2.tokens_per_step / 165.0), 25.7, 0.1);
        close(base(&K2, B809F2A, 1e3 * K2.tokens_per_step / 165.0), 30.1, 0.1);
        close(base(&K0, B809F2A, 1e3 / 90.0), 47.0, 0.1);
        assert_eq!(base(&K2, Lanes::One(Schedule::Overlapped), 1e3 * K2.tokens_per_step / 165.0), 0.0, "one lane misses G-T3 on any link");
        // As fast as one Spark.
        close(base(&K2, B809F2A, one_spark(&K2, B809F2A).ms), 96.8, 0.1);
    }

    /// How the lanes share the memory is known from one profile only. With other parts, and the
    /// bandwidth fitted again, the estimate moves by a few per cent.
    #[test]
    fn the_estimate_with_other_parts_for_the_lanes() {
        let (plan, wire) = (plan(), Wire::from_model(&LINK));
        let mut rates = Vec::new();
        for ms in [19.42, 18.45] {
            for experts in [0.5, 1.0, 2.0, 4.0, 8.0] {
                let lanes = |gb_per_s| Lanes::Two { gb_per_s, experts };
                let (mut low, mut high) = (100.0, 300.0);
                for _ in 0..40 {
                    let middle = (low + high) / 2.0;
                    (low, high) = if one_spark(&K2, lanes(middle)).ms > ms { (middle, high) } else { (low, middle) };
                }
                rates.push(K2.tokens_per_second(two_sparks(&K2, lanes(low), &plan, wire).ms));
            }
        }
        close(rates.iter().copied().fold(f64::INFINITY, f64::min), 174.8, 0.1);
        close(rates.iter().copied().fold(0.0, f64::max), 193.2, 0.1);
    }

    /// Gate G-T4 wants c8 on two Sparks to be 1.5 times one Spark and 1.15 times two engines at c4.
    #[test]
    fn two_engines_are_hard_to_beat_at_c8() {
        let [(1, 2, _, c1_ms), (4, 1, c4, c4_ms), (8, 1, c8, c8_ms)] = STREAMS else { panic!("c1, c4 and c8") };
        let needed = 1.15 * 2.0 * c4 / c8;
        close(needed, 1.77, 0.005);
        // What two Sparks gain at c1 on measured kernels, and at this shape on the roofline.
        let (plan, wire) = (plan(), Wire::from_model(&LINK));
        for lanes in [A011A9B, B809F2A] {
            let gain = one_spark(&K2, lanes).ms / two_sparks(&K2, lanes, &plan, wire).ms;
            assert!((1.63..1.67).contains(&gain), "{gain}");
        }
        let shape = StepShape { slots: 8, drafts: 1, ..K2.shape };
        let gain = |schedule| {
            let step = steady(&plan, &shape, schedule, Accounting::Lines, &Machine::GB10, wire, 16);
            plan.ledger(&shape).tp1_ms(Machine::GB10.gb_per_s) / step.step_ms()
        };
        close(gain(Schedule::Blocking), 1.559, 0.001);
        close(gain(Schedule::Overlapped), 1.642, 0.001);
        // No step can do better than a perfect half and its payload on the rail.
        let payload: u64 = plan.exchange_points(&shape).iter().map(|p| p.bytes()).sum();
        let least = c8_ms / 2.0 + wire.payload_ps(payload) as f64 / 1e9;
        close(least, 24.54, 0.01);
        close(c8_ms / least, 1.86, 0.005);
        // Why two engines lose little by sharing the rows: a step is 12.95 ms and 2.04 ms a row, at
        // 3 rows as at 8 and 16.
        let per_row = (c8_ms - c4_ms) / 8.0;
        close(per_row, 2.04, 0.005);
        close((c4_ms - 5.0 * per_row) / c1_ms, 1.0, 0.007);
    }
}
