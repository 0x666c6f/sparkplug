//! Recorded requests on the streams of an engine, step by step (docs/V2_SPEC_TREE.md §7.6). The windows and
//! the programs are those of its own code, [`Drafting`] and [`plan_steps`], called as the engine calls them;
//! only the model is not there: its tokens are the recorded ones.
use sparkplug_core::arch::Drafter;
use sparkplug_core::engine::batch::{plan_steps, StepClass, StepEntry};
use sparkplug_core::engine::k::{Drafts, KRule, MAX_DRAFTS};
use sparkplug_core::engine::window::Drafting;
use sparkplug_core::engine::{HostDrafter, HostDrafterFactory, StepCosts};
use sparkplug_core::ids::RequestId;

use super::batch::{BatchReport, Request};
use super::{SimulatedDrafts, SimulatedMtp, StandIn};
use crate::{SpecError, TokenId};

/// An engine as far as its steps go.
pub struct Steps<'a> {
    pub streams: usize,
    /// `EngineConfig::step_batch` and the rows of a program (`Backend::max_program_rows`).
    pub step_batch: usize,
    pub step_rows: usize,
    /// The K of windows with MTP drafts, and of those the host writes.
    pub mtp_k: u8,
    pub host_k: u8,
    /// What the engine picks K by; `None` for a fixed one, which is one draft in a program over more than
    /// `full_k` slots.
    pub goes_by: Option<StepCosts>,
    pub full_k: usize,
    /// The slots with the most use for deep windows share a program, instead of those that waited longest.
    pub by_depth: bool,
    /// A row has to be worth what the last programs brought at least, not only what the next ones will: what a
    /// program's tokens and time still count once the next one is through. 0: only what the next ones will.
    pub floor: f64,
    /// Or what the slots would do with the MTP drafter, also while they copy.
    pub beside_mtp: bool,
    /// A request gets the drafter of one that has ended, with what that one's text taught it, instead of a
    /// new one.
    pub kept: bool,
    pub host: Option<&'a HostDrafterFactory>,
    /// What the steps take.
    pub costs: StepCosts,
}

impl Steps<'_> {
    /// What a program of its own takes besides its drafts: `hybrid::StepCosts::on_demand_ms`.
    pub const ON_DEMAND_MS: f64 = 0.1;
}

/// A request that has a stream.
struct Running {
    request: usize,
    drafting: Drafting,
    simulated: SimulatedDrafts,
    /// Position of the next token.
    at: usize,
    /// Its control block, as far as the drafter writes it.
    window_ids: [TokenId; MAX_DRAFTS + 1],
    stepped: u64,
}

impl Running {
    /// The drafter's `n` drafts for the tokens from here on.
    fn leave(&mut self, tokens: &[TokenId], n: u8) {
        let ahead = &tokens[self.at..];
        let n = n as usize;
        let known = n.min(ahead.len());
        self.window_ids[1..=n].fill(SimulatedMtp::WRONG_TOKEN);
        self.simulated.drafts(self.at, ahead, &mut self.window_ids[1..=known]);
        self.drafting.leave(&self.window_ids, n as u8);
    }
}

/// Replays `requests` as [`replay_batch`](super::replay_batch) does, on an engine: a request that ends makes
/// room for the next one at once, steps are counted while every stream is taken, and neither prefill nor
/// the step of a request's first token is.
pub fn replay_engine(e: &Steps<'_>, requests: &[Request<'_>], mtp: StandIn) -> Result<BatchReport, SpecError> {
    if requests.iter().any(|r| r.prompt_tokens > r.tokens.len()) {
        return Err(SpecError::Config("a prompt no longer than its request"));
    }
    const CLASS: StepClass = StepClass { host: false, screened: true, speculates: true, room: true };
    let fixed = |d: Drafts| Drafts { fixed: e.goes_by.is_none(), ..d };
    let mut waiting = (0..requests.len()).filter(|&r| requests[r].tokens.len() > requests[r].prompt_tokens + 1);
    let mut running: Vec<Running> = vec![];
    let mut idle: Vec<Box<dyn HostDrafter>> = vec![];
    let mut report = BatchReport::default();
    let mut programs = 0;
    let (mut won, mut spent) = (0.0, 0.0);
    loop {
        while running.len() < e.streams {
            let Some(request) = waiting.next() else { return Ok(report) };
            let r = &requests[request];
            let mut drafting = Drafting::new(e.mtp_k, e.host_k, None);
            drafting.host = e.host.map(|new| idle.pop().unwrap_or_else(|| new()));
            if let Some(h) = drafting.host.as_mut() {
                h.begin(&r.tokens[..r.prompt_tokens]);
                h.predict(r.prediction);
            }
            let simulated = mtp.of_request(request).over(r.tokens, r.prompt_tokens);
            let mut new = Running { request, drafting, simulated, at: r.prompt_tokens, window_ids: [0; MAX_DRAFTS + 1], stepped: programs };
            // The step that samples the first token drafts for the second.
            let (_, _, next) = new.drafting.look((r.tokens.len() - new.at) as u32, true, true);
            new.drafting.observe(0, 0, false, &r.tokens[new.at..=new.at]);
            new.at += 1;
            new.leave(r.tokens, next.most);
            running.push(new);
        }
        let look = |r: &mut Running| {
            let (at_hand, written, next) = r.drafting.look((requests[r.request].tokens.len() - r.at) as u32, true, false);
            StepEntry { id: RequestId(r.request as u64), class: CLASS, at_hand: fixed(at_hand), written, next: fixed(next), stepped: r.stepped }
        };
        let mut decoding: Vec<StepEntry> = running.iter_mut().map(look).collect();
        if e.by_depth {
            let gain = |s: &StepEntry| s.at_hand.chances[..s.at_hand.most as usize].iter().sum::<f32>();
            let mut order: Vec<usize> = (0..decoding.len()).collect();
            order.sort_by(|&a, &b| gain(&decoding[b]).total_cmp(&gain(&decoding[a])));
            // By this the plan fills its programs.
            order.into_iter().zip(0..).for_each(|(i, place)| decoding[i].stepped = place);
        }
        let costs = e.goes_by.clone().unwrap_or_default();
        let floor = if spent > 0.0 { won / spent } else { 0.0 };
        let rule = KRule { full: e.full_k, rows: e.step_rows, costs, programs, floor, mtp: if e.beside_mtp { e.mtp_k as usize } else { 0 } };
        report.steps += 1;
        for plan in &plan_steps(&decoding, e.step_batch, &rule) {
            programs += 1;
            let (entries, window) = (plan.entries(), plan.window());
            report.programs += 1;
            report.rows += (entries * window) as u64;
            report.depths[plan.k as usize] += 1;
            report.ms += e.costs.program_ms(entries, window, plan.drafter);
            (won, spent) = (won * e.floor, spent * e.floor + if e.floor > 0.0 { e.costs.program_ms(entries, window, plan.drafter) } else { 0.0 });
            let mut run: Vec<&mut Running> = running.iter_mut().filter(|r| plan.ids.contains(&RequestId(r.request as u64))).collect();
            let mut asked = vec![];
            for (r, &k) in run.iter_mut().zip(&plan.drafts) {
                let tokens = requests[r.request].tokens;
                r.drafting.write(&mut r.window_ids, k as usize);
                let ahead = &tokens[r.at..];
                let kept = r.window_ids[1..=k as usize].iter().zip(ahead).take_while(|(a, b)| a == b).count();
                match k as usize {
                    0 => report.plain += 1,
                    k if r.drafting.written(k) => report.lookup.add(k, kept),
                    k => report.mtp.add(k, kept),
                }
                r.drafting.observe(k as usize, kept, false, &ahead[..=kept]);
                r.at += kept + 1;
                won += (kept + 1) as f64;
                r.stepped = programs;
                let left = (tokens.len() - r.at) as u32;
                let behind = if plan.drafter == Drafter::Track && left > 0 { r.drafting.on_demand(k as usize, left) } else { Drafts::default() };
                asked.push(fixed(behind));
            }
            let made = if plan.drafter == Drafter::Track { rule.make(&asked, false).0 } else { plan.drafter.drafts() };
            if plan.drafter == Drafter::Track && made > 0 {
                let ms = |drafter| e.costs.program_ms(entries, window, drafter);
                report.on_demand += 1;
                report.ms += ms(Drafter::Draft(made)) - ms(Drafter::Track) + Steps::ON_DEMAND_MS;
            }
            run.iter_mut().for_each(|r| r.leave(requests[r.request].tokens, made));
        }
        let over = |r: &Running| r.at >= requests[r.request].tokens.len();
        if e.kept {
            idle.extend(running.iter_mut().filter(|r| over(r)).filter_map(|r| r.drafting.host.take()));
        }
        running.retain(|r| !over(r));
    }
}
