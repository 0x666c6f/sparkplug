//! Recorded requests on the streams of an engine, step by step (docs/V2_SPEC_TREE.md §7.6). The windows and
//! the programs are those of its own code, [`Drafting`] and [`plan_steps`], called as the engine calls them;
//! only the model is not there: its tokens are the recorded ones.
use sparkplug_core::arch::Drafter;
use sparkplug_core::backend::{SPK_MAX_ENTRIES, SPK_STEP_ROWS};
use sparkplug_core::engine::batch::{plan_steps, StepClass, StepEntry};
use sparkplug_core::engine::k::{KRule, Need, MAX_DRAFTS};
use sparkplug_core::engine::window::Drafting;
use sparkplug_core::engine::{HostDrafter, HostDrafterFactory, KPolicy, StepCosts};
use sparkplug_core::ids::RequestId;
use sparkplug_core::telemetry::DraftSource;

use super::batch::{BatchReport, Request, Served};
use super::{SimulatedDrafts, SimulatedMtp, StandIn};
use crate::{SpecError, TokenId};

/// An engine as far as its steps go.
#[derive(Clone)]
pub struct Steps<'a> {
    pub streams: usize,
    /// `EngineConfig::step_batch`, and the rows of a program (`Backend::max_program_rows`).
    pub step_batch: usize,
    pub step_rows: usize,
    /// The K of windows with MTP drafts, 0 for an engine without that drafter, and of those the host writes.
    pub mtp_k: u8,
    pub host_k: u8,
    /// Who picks the K of a program. Where nobody does, it is one draft over more than `full_k` slots.
    pub policy: KPolicy,
    pub full_k: usize,
    pub host: Option<&'a HostDrafterFactory>,
    /// What the steps take.
    pub costs: StepCosts,
}

impl<'a> Steps<'a> {
    /// What a program of its own takes besides its drafts: `hybrid::StepCosts::on_demand_ms`.
    const ON_DEMAND_MS: f64 = 0.1;

    /// The engine as `serve` opens it, on the device's programs: up to two MTP drafts a window, up to seven
    /// from the drafters of `host`, and of either as many as pay at `costs`, which is what the steps take.
    pub fn new(streams: usize, host: Option<&'a HostDrafterFactory>, costs: StepCosts) -> Self {
        let (step_batch, step_rows) = (SPK_MAX_ENTRIES as usize, SPK_STEP_ROWS as usize);
        Steps { streams, step_batch, step_rows, mtp_k: 2, host_k: 7, policy: KPolicy::Priced(costs), full_k: 3, host, costs }
    }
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
    /// The time when it began.
    since: f64,
}

impl Running {
    /// The drafter's `n` drafts for the tokens from here on.
    fn leave(&mut self, tokens: &[TokenId], n: usize) {
        let ahead = &tokens[self.at..];
        let known = n.min(ahead.len());
        self.window_ids[1..=n].fill(SimulatedMtp::WRONG_TOKEN);
        self.simulated.drafts(self.at, ahead, &mut self.window_ids[1..=known]);
        self.drafting.leave(&self.window_ids, n as u8);
    }
}

/// Replays `requests` on the streams of an engine, `mtp` standing in for the MTP drafter: a request that
/// ends makes room for the next one at once.
///
/// Steps are counted while every stream is taken, so the end, where requests run out, is left out; so are
/// prefill and the step of a request's first token. Of the requests, the draws of the MTP drafter depend on
/// their place in `requests` alone: every engine meets the same drafter.
pub fn replay_engine(e: &Steps<'_>, requests: &[Request<'_>], mtp: StandIn) -> Result<BatchReport, SpecError> {
    if e.streams == 0 {
        return Err(SpecError::Config("a stream or more: on none no request ever runs"));
    }
    if requests.iter().any(|r| r.prompt_tokens > r.tokens.len()) {
        return Err(SpecError::Config("a prompt no longer than its request"));
    }
    let class = StepClass { host: false, screened: true, speculates: e.mtp_k > 0, room: true };
    let (fixed, goes_by) = match e.policy {
        KPolicy::Fixed => (true, StepCosts::default()),
        KPolicy::Priced(costs) => (false, costs),
    };
    let mut waiting = (0..requests.len()).filter(|&r| requests[r].tokens.len() > requests[r].prompt_tokens + 1);
    let mut running: Vec<Running> = vec![];
    // A request gets the drafter of one that has ended, with what that one's text taught it.
    let mut idle: Vec<Box<dyn HostDrafter>> = vec![];
    let mut report = BatchReport::default();
    let mut programs = 0;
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
            let (at, window_ids) = (r.prompt_tokens, [0; MAX_DRAFTS + 1]);
            let mut new = Running { request, drafting, simulated, at, window_ids, stepped: programs, since: report.ms };
            // The step that samples the first token drafts for the second.
            let (_, next) = new.drafting.look((r.tokens.len() - at) as u32, true, true);
            new.drafting.observe(0, 0, false, &r.tokens[at..=at]);
            new.at += 1;
            new.leave(r.tokens, next.iter().filter(|right| **right > 0.0).count());
            running.push(new);
            programs += 1;
        }
        let look = |r: &mut Running| {
            let (windows, next) = r.drafting.look((requests[r.request].tokens.len() - r.at) as u32, true, false);
            StepEntry { id: RequestId(r.request as u64), class, windows, next, fixed, stepped: r.stepped }
        };
        let decoding: Vec<StepEntry> = running.iter_mut().map(look).collect();
        let rule = KRule { full: e.full_k, rows: e.step_rows, costs: goes_by, programs };
        report.steps += 1;
        for plan in &plan_steps(&decoding, e.step_batch, &rule) {
            programs += 1;
            let (entries, window) = (plan.entries(), plan.window());
            let ms = |drafter| e.costs.program_ms(entries, window, drafter);
            report.programs += 1;
            report.rows += (entries * window) as u64;
            report.depths[plan.k as usize] += 1;
            report.ms += ms(plan.drafter);
            let mut run: Vec<&mut Running> = running.iter_mut().filter(|r| plan.ids.contains(&RequestId(r.request as u64))).collect();
            let mut needs = vec![];
            for (r, &k) in run.iter_mut().zip(&plan.drafts) {
                let (tokens, k) = (requests[r.request].tokens, k as usize);
                r.drafting.write(&mut r.window_ids, k);
                let ahead = &tokens[r.at..];
                let kept = r.window_ids[1..=k].iter().zip(ahead).take_while(|(a, b)| a == b).count();
                r.drafting.observe(k, kept, false, &ahead[..=kept]);
                match r.drafting.ran().source {
                    DraftSource::None => report.plain += 1,
                    DraftSource::Mtp => report.mtp.add(k, kept),
                    _ => report.lookup.add(k, kept),
                }
                r.at += kept + 1;
                r.stepped = programs;
                if plan.drafter == Drafter::Track {
                    let (windows, right) = r.drafting.behind((tokens.len() - r.at) as u32, true);
                    needs.push(Need::behind(&windows, right, fixed));
                }
            }
            let made = if plan.drafter == Drafter::Track { rule.make(&needs, false) } else { plan.drafter.drafts() };
            if plan.drafter == Drafter::Track && made > 0 {
                report.on_demand += 1;
                report.ms += ms(Drafter::Draft(made)) - ms(Drafter::Track) + Steps::ON_DEMAND_MS;
            }
            run.iter_mut().for_each(|r| r.leave(requests[r.request].tokens, made as usize));
        }
        let over = |r: &Running| r.at >= requests[r.request].tokens.len();
        for r in running.iter_mut().filter(|r| over(r)) {
            let tokens = (r.at - requests[r.request].prompt_tokens - 1) as u64;
            report.served.push(Served { request: r.request, tokens, ms: report.ms - r.since });
            let Some(h) = r.drafting.host.take() else { continue };
            let came = h.predicted();
            report.predicted.accepted += u64::from(came.accepted);
            report.predicted.rejected += u64::from(came.rejected);
            idle.push(h);
        }
        running.retain(|r| !over(r));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::factory;
    use crate::hybrid::{HybridConfig, HybridDrafter};
    use crate::lookup::LookupConfig;
    use crate::replay::{replay_mtp, synth, HybridReport};
    use crate::trace::Predicted;

    fn hybrid() -> HostDrafterFactory {
        let lookup = LookupConfig { capacity: 1 << 12, ..Default::default() };
        factory(HybridDrafter::new(HybridConfig { lookup, ..Default::default() }).unwrap())
    }

    fn texts() -> Vec<synth::Sequence> {
        let mut texts = vec![];
        for seed in 0..6 {
            texts.extend([synth::records(seed, 40, 6), synth::code(seed, 200), synth::quoting(seed, 600, 4, 40, 0.1), synth::prose(seed, 900)]);
        }
        texts
    }

    fn requests(texts: &[synth::Sequence]) -> Vec<Request<'_>> {
        texts.iter().map(|(tokens, prompt_tokens)| Request::new(tokens, *prompt_tokens)).collect()
    }

    #[test]
    fn one_stream_with_the_mtp_drafter_runs_its_requests_one_after_the_other() {
        let texts = texts();
        let requests = requests(&texts);
        let engine = Steps { policy: KPolicy::Fixed, ..Steps::new(1, None, StepCosts::default()) };
        let mtp = StandIn::from(SimulatedMtp { seed: 3, ..SimulatedMtp::LIVE });
        let batch = replay_engine(&engine, &requests, mtp).unwrap();
        let mut one = HybridReport::default();
        for (i, r) in requests.iter().enumerate() {
            replay_mtp(r.tokens, r.prompt_tokens, mtp.of_request(i), &crate::StepCosts::default(), &mut one).unwrap();
        }
        assert_eq!((batch.emitted(), batch.steps, batch.lookup.steps), (one.emitted(), batch.programs, 0));
        // At the end of a request the engine makes the drafts that the next step can use whatever this one emits.
        assert!((one.steps()..=one.steps() + requests.len() as u64).contains(&batch.steps), "{} steps, {}", batch.steps, one.steps());
        assert!(batch.depths[3..].iter().all(|n| *n == 0) && (batch.ms / batch.steps as f64 - 18.2).abs() < 0.1, "{batch:?}");
    }

    #[test]
    fn copies_make_a_batch_faster_at_every_size() {
        let texts = texts();
        let requests = requests(&texts);
        let hybrid = hybrid();
        for streams in [1, 2, 4, 8, 16] {
            let serve = |host, mtp_k| replay_engine(&Steps { mtp_k, ..Steps::new(streams, host, StepCosts::default()) }, &requests, StandIn::LIVE).unwrap();
            let (alone, beside) = (serve(None, 2), serve(Some(&hybrid), 2));
            assert!(beside.tok_s() > 1.05 * alone.tok_s(), "{streams} streams: {:.1} tok/s and {:.1}", alone.tok_s(), beside.tok_s());
            assert!(alone.lookup.steps == 0 && beside.lookup.steps > 100 && beside.mtp.steps > 100);
            // Without the MTP drafter it is copies or nothing.
            let plain = serve(Some(&hybrid), 0);
            assert!(plain.mtp.steps == 0 && plain.on_demand == 0 && plain.lookup.steps > 100 && plain.plain > 100);
            let programs = streams.div_ceil(SPK_MAX_ENTRIES as usize) as u64;
            assert!([&alone, &beside, &plain].iter().all(|r| r.programs >= r.steps * programs && r.rows <= u64::from(SPK_STEP_ROWS) * r.programs));
        }
    }

    #[test]
    fn requests_that_do_not_fit_a_replay_are_refused_and_the_shortest_take_no_step() {
        let engine = Steps::new(1, None, StepCosts::default());
        assert!(replay_engine(&engine, &[Request::new(&[1, 2, 3], 4)], StandIn::LIVE).is_err());
        // An empty prompt is one, and a request that ends with its first token takes no step.
        let tokens = [5, 6, 5, 6, 5, 6];
        let report = replay_engine(&engine, &[Request::new(&tokens, 0), Request::new(&tokens, 5)], StandIn::LIVE).unwrap();
        assert_eq!(report.emitted(), 5);
        // An engine without a stream would wait for one for ever, whether there is a request or not.
        for requests in [vec![], vec![Request::new(&[5, 6, 5, 6], 1)]] {
            let none = Steps { streams: 0, ..engine.clone() };
            assert!(crate::within_a_minute(move || replay_engine(&none, &requests, StandIn::LIVE).is_err()));
        }
    }

    #[test]
    fn requests_that_predict_their_answers_take_the_deepest_windows() {
        let texts = texts();
        let mut requests = requests(&texts);
        let answers: Vec<usize> = requests.iter().map(|r| r.tokens.len() - r.prompt_tokens).collect();
        let hybrid = hybrid();
        let serve = |requests: &[Request<'_>]| replay_engine(&Steps::new(1, Some(&hybrid), StepCosts::default()), requests, StandIn::FITTED).unwrap();
        let without = serve(&requests);
        requests.iter_mut().for_each(|r| r.prediction = &r.tokens[r.prompt_tokens..]);
        let with = serve(&requests);
        assert_eq!((without.emitted(), without.predicted), (with.emitted(), Predicted::default()));
        // The first token is the prefill's. Behind it nearly every window holds 7 drafts, all of them right.
        let best = answers.iter().map(|n| (n - 1).div_ceil(8) as u64).sum::<u64>();
        assert!(with.steps * 100 <= best * 104 && with.tok_s() > 1.5 * without.tok_s(), "{best} steps at best, {with:?}, {without:?}");
        // The ring of 4,096 takes 2,048 tokens of a prediction, and every one it took came true.
        let (all, taken) = (answers.iter().sum::<usize>() as u64, answers.iter().map(|&n| n.min(2_048)).sum::<usize>() as u64);
        assert_eq!(with.predicted, Predicted { accepted: taken, rejected: all - taken });
        assert!(all > taken);
        // Somebody else's answer costs next to nothing.
        let others: Vec<_> = requests.iter().zip(requests.iter().cycle().skip(2)).map(|(r, other)| Request { prediction: other.prediction, ..*r }).collect();
        let wrong = serve(&others);
        assert!(wrong.predicted.accepted * 20 < wrong.predicted.rejected && wrong.tok_s() > 0.97 * without.tok_s(), "{wrong:?}, {without:?}");
    }
}
