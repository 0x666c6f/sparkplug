//! Recorded requests on the streams of a batch, step by step (docs/V2_SPEC_TREE.md §7.6).
use super::{SimulatedDrafts, SimulatedMtp, StandIn, Windows, MAX_WINDOW_DRAFTS};
use crate::batch::{Ask, Coordinator, Plan};
use crate::hybrid::MtpDrafts;
use crate::pool::Lease;
use crate::{SpecError, TokenId};

/// A recorded request: its prompt, then the tokens it emitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Request<'a> {
    pub tokens: &'a [TokenId],
    pub prompt_tokens: usize,
}

/// What [`replay_batch`] counted.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BatchReport {
    /// Steps of the batch, the programs they took, and the rows of those, padding included.
    pub steps: u64,
    pub programs: u64,
    pub rows: u64,
    /// `depths[k]`: programs whose windows hold up to `k` drafts.
    pub depths: [u64; MAX_WINDOW_DRAFTS + 1],
    /// Windows of its streams, by whose drafts they held.
    pub lookup: Windows,
    pub mtp: Windows,
    /// Windows without a draft.
    pub plain: u64,
    /// Modelled time of the programs.
    pub ms: f64,
}

impl BatchReport {
    /// Tokens the streams emitted.
    pub fn emitted(&self) -> u64 {
        self.lookup.steps + self.mtp.steps + self.plain + self.lookup.accepted + self.mtp.accepted
    }

    /// Tokens per second of all streams together, under the coordinator's costs `[ESTIMATE]`.
    pub fn tok_s(&self) -> f64 {
        self.emitted() as f64 * 1e3 / self.ms.max(f64::MIN_POSITIVE)
    }

    /// The mean depth of its programs.
    pub fn mean_k(&self) -> f64 {
        self.depths.iter().zip(0u64..).map(|(&n, k)| n * k).sum::<u64>() as f64 / self.programs.max(1) as f64
    }

    /// ms of a step: what a stream waits for its next tokens `[ESTIMATE]`.
    pub fn step_ms(&self) -> f64 {
        self.ms / self.steps.max(1) as f64
    }
}

/// A request that has a stream.
struct Running {
    request: usize,
    lease: Lease,
    /// Position of the next token.
    at: usize,
    /// MTP drafts made for it.
    at_hand: usize,
    simulated: Option<SimulatedDrafts>,
}

/// Replays `requests` on the streams of `coordinator`, `mtp` standing in for the MTP drafter: a
/// request that ends makes room for the next one at once. `plan` says what a step runs:
/// [`Coordinator::plan`], or whatever that is to be compared with; the coordinator's costs time it.
///
/// Steps are counted while every stream is taken, so the end, where requests run out, is left out;
/// so is prefill. Of the requests, the draws of the MTP drafter depend on their place in `requests`
/// alone: every plan meets the same drafter.
pub fn replay_batch(
    coordinator: &mut Coordinator,
    requests: &[Request<'_>],
    mtp: Option<impl Into<StandIn>>,
    mut plan: impl FnMut(&mut Coordinator, &[Ask<'_>], &mut Plan) -> Result<(), SpecError>,
) -> Result<BatchReport, SpecError> {
    if requests.iter().any(|r| r.prompt_tokens > r.tokens.len()) {
        return Err(SpecError::Config("a prompt no longer than its request"));
    }
    let (streams, costs) = (coordinator.config().streams, coordinator.config().costs);
    let mtp: Option<StandIn> = mtp.map(Into::into);
    // The most drafts the MTP drafter may make for a window that is to emit at most `left` tokens.
    let most = |left: usize| left.saturating_sub(1).min(SimulatedMtp::LIVE.acceptance.len());
    let mut waiting = (0..requests.len()).filter(|&r| requests[r].tokens.len() > requests[r].prompt_tokens + 1);
    let mut running: Vec<Running> = Vec::with_capacity(streams);
    let mut step = Plan::new(streams);
    let mut report = BatchReport::default();
    loop {
        while running.len() < streams {
            let Some(request) = waiting.next() else {
                for r in running {
                    coordinator.pool_mut().release(r.lease)?;
                }
                return Ok(report);
            };
            let r = &requests[request];
            let lease = coordinator.pool_mut().admit(&r.tokens[..r.prompt_tokens])?;
            // The first token is the prefill's, whose program makes drafts as a step's does.
            coordinator.extend(lease, &r.tokens[r.prompt_tokens..=r.prompt_tokens])?;
            let at = r.prompt_tokens + 1;
            let at_hand = if mtp.is_some() { most(r.tokens.len() - at) } else { 0 };
            let simulated = mtp.map(|m| m.of_request(request).over(r.tokens, r.prompt_tokens));
            running.push(Running { request, lease, at, at_hand, simulated });
        }
        let mut drafts = vec![[0 as TokenId; MAX_WINDOW_DRAFTS]; streams];
        let mut asks = Vec::with_capacity(streams);
        for (r, drafts) in running.iter().zip(&mut drafts) {
            let ahead = &requests[r.request].tokens[r.at..];
            let at_hand = &mut drafts[..r.at_hand.min(ahead.len() - 1)];
            if let Some(m) = &r.simulated {
                m.drafts(r.at, ahead, at_hand);
            }
            let mtp = mtp.map(|_| MtpDrafts { tokens: at_hand, most: most(ahead.len() - 1) });
            asks.push(Ask { lease: Some(r.lease), class: 0, room: (ahead.len() - 1).min(MAX_WINDOW_DRAFTS), mtp });
        }
        plan(coordinator, &asks, &mut step)?;
        report.steps += 1;
        for p in step.programs() {
            report.programs += 1;
            report.rows += p.rows as u64;
            report.depths[p.k] += 1;
            report.ms += costs.program_ms(p.rows, step.entries(p).len(), p.mtp);
            for e in step.entries(p) {
                let r = &mut running[e.ask];
                let ahead = &requests[r.request].tokens[r.at..];
                let verified = &e.window.tokens[..e.window.drafts];
                let accepted = verified.iter().zip(ahead).take_while(|(a, b)| a == b).count();
                match verified.len() {
                    0 => report.plain += 1,
                    n if e.copies() => report.lookup.add(n, accepted),
                    n => report.mtp.add(n, accepted),
                }
                coordinator.extend(r.lease, &ahead[..=accepted])?;
                r.at += accepted + 1;
                r.at_hand = p.mtp.unwrap_or(0);
            }
        }
        let ended = |r: &Running| r.at >= requests[r.request].tokens.len();
        for r in running.iter().filter(|r| ended(r)) {
            coordinator.pool_mut().release(r.lease)?;
        }
        running.retain(|r| !ended(r));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::{BatchConfig, Entry, Packing};
    use crate::hybrid::HybridConfig;
    use crate::lookup::LookupConfig;
    use crate::offer::{Chain, Source};
    use crate::pool::DrafterPool;
    use crate::replay::{replay_mtp, synth, HybridReport};

    fn coordinator(cfg: BatchConfig) -> Coordinator {
        let hybrid = HybridConfig { lookup: LookupConfig { capacity: 1 << 12, ..Default::default() }, ..Default::default() };
        Coordinator::new(DrafterPool::new(cfg.streams, hybrid).unwrap(), cfg).unwrap()
    }

    /// Two MTP drafts for every stream: what is served without lookup drafts.
    fn mtp_alone(_: &mut Coordinator, asks: &[Ask<'_>], plan: &mut Plan) -> Result<(), SpecError> {
        plan.clear();
        let most = asks.iter().map(|a| a.mtp.unwrap().most).max().unwrap();
        let entries = asks.iter().enumerate().map(|(ask, a)| {
            let at_hand = a.mtp.unwrap().tokens;
            let mut window = Chain { source: Source::Mtp, drafts: at_hand.len(), ..Chain::NONE };
            window.tokens[..at_hand.len()].copy_from_slice(at_hand);
            Entry { ask, window }
        });
        plan.push(0, Packing::Uniform, Some(most), entries);
        Ok(())
    }

    fn texts() -> Vec<synth::Sequence> {
        let mut texts = vec![];
        for seed in 0..6 {
            texts.extend([synth::records(seed, 40, 6), synth::code(seed, 200), synth::quoting(seed, 600, 4, 40, 0.1), synth::prose(seed, 900)]);
        }
        texts
    }

    #[test]
    fn a_batch_of_one_stream_is_the_replay_of_its_requests() {
        let texts = texts();
        let requests: Vec<_> = texts.iter().map(|(tokens, prompt_tokens)| Request { tokens, prompt_tokens: *prompt_tokens }).collect();
        let cfg = BatchConfig::new(1);
        let mut c = coordinator(cfg);
        let batch = replay_batch(&mut c, &requests, Some(SimulatedMtp { seed: 3, ..SimulatedMtp::LIVE }), mtp_alone).unwrap();
        let mut one = HybridReport::default();
        for (i, r) in requests.iter().enumerate() {
            let mtp = SimulatedMtp { seed: 3 << 32 | i as u64, ..SimulatedMtp::LIVE };
            replay_mtp(r.tokens, r.prompt_tokens, mtp, &cfg.costs.alone(), &mut one).unwrap();
        }
        assert_eq!((batch.mtp, batch.plain, batch.emitted()), (one.mtp, one.plain, one.emitted()));
        assert!((batch.ms - one.ms).abs() < 1e-6 * one.ms, "{} ms, {} ms", batch.ms, one.ms);
        assert_eq!((batch.steps, batch.programs, c.pool().held()), (one.steps(), one.steps(), 0));
        let drafts = one.mtp.drafted as f64 / one.steps() as f64;
        assert!(batch.depths[..3].iter().sum::<u64>() == batch.programs && (batch.mean_k() - drafts).abs() < 1e-9, "{:?}", batch.depths);
    }

    #[test]
    fn the_coordinator_emits_more_than_mtp_drafts_alone() {
        let texts = texts();
        let requests: Vec<_> = texts.iter().map(|(tokens, prompt_tokens)| Request { tokens, prompt_tokens: *prompt_tokens }).collect();
        for streams in [2, 4, 8] {
            let mtp = Some(SimulatedMtp::LIVE);
            let alone = replay_batch(&mut coordinator(BatchConfig::new(streams)), &requests, mtp, mtp_alone).unwrap();
            let [uniform, ragged] = [Packing::Uniform, Packing::Ragged].map(|packing| {
                let mut c = coordinator(BatchConfig { packing, ..BatchConfig::new(streams) });
                replay_batch(&mut c, &requests, mtp, Coordinator::plan).unwrap()
            });
            assert!(uniform.tok_s() > 1.1 * alone.tok_s() && ragged.tok_s() > uniform.tok_s(), "{streams} streams: {alone:?}, {uniform:?}, {ragged:?}");
            assert!(uniform.lookup.steps > 100 && uniform.mtp.steps > 100);
            // Without the MTP drafter it is lookup drafts or none.
            let plain = replay_batch(&mut coordinator(BatchConfig::new(streams)), &requests, None::<StandIn>, Coordinator::plan).unwrap();
            assert!(plain.mtp.steps == 0 && plain.lookup.steps > 100 && plain.plain > 100);
        }
        let short = [Request { tokens: &[1, 2, 3], prompt_tokens: 4 }];
        assert!(replay_batch(&mut coordinator(BatchConfig::new(1)), &short, None::<StandIn>, Coordinator::plan).is_err());
        // An empty prompt is one, and a request that ends with its first token takes no step.
        let tokens = [5, 6, 5, 6, 5, 6];
        let requests = [Request { tokens: &tokens, prompt_tokens: 0 }, Request { tokens: &tokens, prompt_tokens: 5 }];
        let report = replay_batch(&mut coordinator(BatchConfig::new(1)), &requests, None::<StandIn>, Coordinator::plan).unwrap();
        assert_eq!(report.emitted(), 5);
    }
}
