//! Offline replay (docs/V2_SPEC_TREE.md §8): what the lookup drafter would have drafted on a
//! recorded token sequence, and what the step model makes of it.
//!
//! Under the equality rule a draft is accepted exactly when it is the token the trunk emits, so a
//! transcript of emitted tokens is all that is needed to know which lookup drafts a run would
//! have accepted: no model, no device. The replay walks the transcript step by step as the engine
//! would — draft from the index, accept the leading drafts that match the recording, emit one
//! bonus token, push what was emitted — and adds up the step times of [`StepModel`].
//!
//! The drafts are those of [`LookupDrafter`], the engine's host drafter: the replay asks it for
//! a chain before each step and reports what the recording accepted, as the engine does after
//! verification.
//!
//! The acceptance it reports is measured on the transcript it is given. The tokens per second
//! are the step model's and so are `[ESTIMATE]`.
pub use crate::drafter::DraftPolicy;
use crate::drafter::LookupDrafter;
use crate::lookup::{LookupConfig, LookupIndex, LEN_BUCKETS};
use crate::projection::{Drafter, Head, Link, StepModel, Window};
use crate::rng::SplitMix64;
use crate::{SpecError, TokenId, MAX_ROWS};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReplayConfig {
    /// Tokens of the sequence that are the prompt: indexed, not emitted. At least 1.
    pub prompt_tokens: usize,
    /// The most drafts per step (at most 63).
    pub max_drafts: usize,
    pub policy: DraftPolicy,
    pub lookup: LookupConfig,
    pub model: StepModel,
    pub head: Head,
    /// `Some`: the steps are timed at TP = 2 over this link ([`StepModel::tp2_step_ms`]).
    pub link: Option<Link>,
}

impl ReplayConfig {
    /// Seven drafts at most (the 8 rows one launch holds), fixed, on the reference step model
    /// and one Spark.
    pub fn new(prompt_tokens: usize) -> Self {
        ReplayConfig {
            prompt_tokens,
            max_drafts: 7,
            policy: DraftPolicy::Fixed,
            lookup: LookupConfig::default(),
            model: StepModel::REFERENCE,
            head: Head::Screen,
            link: None,
        }
    }

    /// Modelled time in ms of a step whose window is row 0 and a chain of `drafts` lookup drafts.
    pub fn step_ms(&self, drafts: usize) -> f64 {
        let w = Window::chain(drafts);
        match &self.link {
            Some(link) => self.model.tp2_step_ms(&w, Drafter::None, self.head, link),
            None => self.model.step_ms(&w, Drafter::None, self.head),
        }
    }

    /// Modelled time in ms of one MTP draft step.
    pub fn draft_step_ms(&self) -> f64 {
        let w = Window::chain(2);
        let ms = |drafter| match &self.link {
            Some(link) => self.model.tp2_step_ms(&w, drafter, self.head, link),
            None => self.model.step_ms(&w, drafter, self.head),
        };
        ms(Drafter::Mtp { steps: 1 }) - ms(Drafter::None)
    }
}

/// What a replay measured.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReplayReport {
    /// Emitted tokens: the sequence after its prompt.
    pub emitted: u64,
    pub steps: u64,
    /// Steps that carried at least one draft, the tokens they emitted and their modelled time.
    pub draft_steps: u64,
    pub draft_tokens: u64,
    pub draft_ms: f64,
    /// Modelled time of the steps without a draft (one token each).
    pub plain_ms: f64,
    /// Steps without a draft right after a step with one. Beside the MTP drafter, as the engine
    /// is built, such a step has no MTP drafts at hand: the step before drafted none.
    pub resumes: u64,
    pub drafted: u64,
    pub accepted: u64,
    /// Rows over all steps.
    pub rows: u64,
    /// Drafts proposed and accepted at each depth (index 0 is depth 1).
    pub drafted_by_depth: [u64; MAX_ROWS],
    pub accepted_by_depth: [u64; MAX_ROWS],
    /// `(accepted, verified)` drafts by bucket of match length.
    pub by_match_len: [(u64, u64); LEN_BUCKETS],
}

impl ReplayReport {
    /// Tokens committed per step.
    pub fn mean_a(&self) -> f64 {
        self.emitted as f64 / self.steps.max(1) as f64
    }

    /// Accepted ÷ drafted.
    pub fn acceptance_rate(&self) -> f64 {
        self.accepted as f64 / self.drafted.max(1) as f64
    }

    /// Share of the steps that had a lookup draft.
    pub fn coverage(&self) -> f64 {
        self.draft_steps as f64 / self.steps.max(1) as f64
    }

    /// Mean rows per step.
    pub fn mean_rows(&self) -> f64 {
        self.rows as f64 / self.steps.max(1) as f64
    }

    /// Tokens per second with the lookup drafter alone `[ESTIMATE]`: steps without a match emit
    /// one token.
    pub fn tok_s(&self) -> f64 {
        self.emitted as f64 * 1e3 / (self.draft_ms + self.plain_ms).max(f64::MIN_POSITIVE)
    }

    /// Tokens per second when the tokens no lookup draft covered come from steps of another
    /// drafter instead, each `step_ms` long and committing `tokens_per_step` `[ESTIMATE]`: the MTP
    /// drafter of version 1 is 19.31 ms and 2.054 tokens. `upkeep_ms` is what every step with
    /// lookup drafts spends so that the other drafter can draft a later step: the MTP block keeps
    /// KV rows of its own for the positions a step commits, which costs at most one draft step
    /// ([`ReplayConfig::draft_step_ms`]). It assumes that drafter does as well on those tokens as
    /// on average, which only a run on the device can tell.
    pub fn blended_tok_s(&self, step_ms: f64, tokens_per_step: f64, upkeep_ms: f64) -> f64 {
        let plain_tokens = (self.emitted - self.draft_tokens) as f64;
        let ms = self.draft_ms + self.draft_steps as f64 * upkeep_ms + plain_tokens / tokens_per_step * step_ms;
        self.emitted as f64 * 1e3 / ms.max(f64::MIN_POSITIVE)
    }

    /// [`blended_tok_s`](Self::blended_tok_s) as the engine is built, without the MTP drafter on
    /// demand (docs/V2_SPEC_TREE.md §7.1): each step that resumes the other drafter after lookup
    /// drafts ([`resumes`](Self::resumes)) emits one token in `resume_ms`, the drafts it runs for
    /// the next step included `[ESTIMATE]`.
    pub fn blended_tok_s_as_built(&self, step_ms: f64, tokens_per_step: f64, upkeep_ms: f64, resume_ms: f64) -> f64 {
        let plain_tokens = (self.emitted - self.draft_tokens - self.resumes) as f64;
        let ms = self.draft_ms + self.draft_steps as f64 * upkeep_ms + self.resumes as f64 * resume_ms + plain_tokens / tokens_per_step * step_ms;
        self.emitted as f64 * 1e3 / ms.max(f64::MIN_POSITIVE)
    }
}

impl ReplayConfig {
    /// The drafter this configuration replays: a fresh index, `max_drafts`, the policy over the
    /// step model's times.
    pub fn drafter(&self) -> Result<LookupDrafter, SpecError> {
        let d = LookupDrafter::new(self.lookup, self.max_drafts)?;
        match self.policy {
            DraftPolicy::Fixed => Ok(d),
            DraftPolicy::Economic => {
                let mut step_ms = [0.0f64; MAX_ROWS];
                for (k, ms) in step_ms.iter_mut().enumerate() {
                    *ms = self.step_ms(k);
                }
                d.economic(&step_ms[..=self.max_drafts])
            }
        }
    }
}

/// Replays `tokens` (prompt, then the tokens the model emitted) through a fresh
/// [`LookupDrafter`].
pub fn replay(tokens: &[TokenId], cfg: &ReplayConfig) -> Result<ReplayReport, SpecError> {
    if cfg.prompt_tokens == 0 || cfg.prompt_tokens > tokens.len() {
        return Err(SpecError::Config("the prompt is 1 token to the whole sequence"));
    }
    if cfg.max_drafts >= MAX_ROWS {
        return Err(SpecError::Config("at most 63 drafts per step"));
    }
    let mut drafter = cfg.drafter()?;
    drafter.begin(&tokens[..cfg.prompt_tokens]);
    replay_with(&mut drafter, tokens, cfg)
}

/// [`replay`] through `drafter`, which has indexed the prompt: its calibration carries over from
/// earlier sequences, as it does from one request to the next in an engine slot.
pub fn replay_with(drafter: &mut LookupDrafter, tokens: &[TokenId], cfg: &ReplayConfig) -> Result<ReplayReport, SpecError> {
    if cfg.prompt_tokens == 0 || cfg.prompt_tokens > tokens.len() {
        return Err(SpecError::Config("the prompt is 1 token to the whole sequence"));
    }
    let max_drafts = cfg.max_drafts.min(drafter.max_drafts());
    let observed_before: [(u64, u64); LEN_BUCKETS] = std::array::from_fn(|b| drafter.index().calibrator().observed(b));
    let mut rep = ReplayReport {
        emitted: 0,
        steps: 0,
        draft_steps: 0,
        draft_tokens: 0,
        draft_ms: 0.0,
        plain_ms: 0.0,
        resumes: 0,
        drafted: 0,
        accepted: 0,
        rows: 0,
        drafted_by_depth: [0; MAX_ROWS],
        accepted_by_depth: [0; MAX_ROWS],
        by_match_len: [(0, 0); LEN_BUCKETS],
    };
    let mut drafted_last = false;
    let mut step_ms = [0.0f64; MAX_ROWS];
    for (k, ms) in step_ms.iter_mut().enumerate() {
        *ms = cfg.step_ms(k);
    }
    let mut drafts = [0 as TokenId; MAX_ROWS];
    let mut pos = cfg.prompt_tokens;
    while pos < tokens.len() {
        let left = tokens.len() - pos;
        // A draft past the end of the recording could not be checked.
        let room = max_drafts.min(left - 1);
        let n = drafter.propose(&mut drafts[..room]);
        let accepted = drafts[..n].iter().zip(&tokens[pos..]).take_while(|(d, t)| d == t).count();
        let emitted = accepted + 1;
        drafter.observe(accepted, accepted < n);
        drafter.extend(&tokens[pos..pos + emitted]);
        pos += emitted;
        rep.steps += 1;
        rep.emitted += emitted as u64;
        rep.rows += 1 + n as u64;
        rep.drafted += n as u64;
        rep.accepted += accepted as u64;
        for d in 0..n {
            rep.drafted_by_depth[d] += 1;
            rep.accepted_by_depth[d] += (d < accepted) as u64;
        }
        if n > 0 {
            rep.draft_steps += 1;
            rep.draft_tokens += emitted as u64;
            rep.draft_ms += step_ms[n];
        } else {
            rep.plain_ms += step_ms[0];
            rep.resumes += drafted_last as u64;
        }
        drafted_last = n > 0;
    }
    for (b, slot) in rep.by_match_len.iter_mut().enumerate() {
        let (a, v) = drafter.index().calibrator().observed(b);
        *slot = (a - observed_before[b].0, v - observed_before[b].1);
    }
    Ok(rep)
}

/// How often the first lookup draft is the next token, position by position and whatever K is:
/// `(positions with a match, of which the draft was right, positions)` over the emitted part.
pub fn next_token_hits(tokens: &[TokenId], prompt_tokens: usize, lookup: LookupConfig) -> Result<(u64, u64, u64), SpecError> {
    if prompt_tokens == 0 || prompt_tokens > tokens.len() {
        return Err(SpecError::Config("the prompt is 1 token to the whole sequence"));
    }
    let mut ix = LookupIndex::new(lookup)?;
    ix.extend(&tokens[..prompt_tokens]);
    let (mut matched, mut right) = (0u64, 0u64);
    let mut next = [(0, 0.0f32); 1];
    for &t in &tokens[prompt_tokens..] {
        if ix.draft(&mut next) == 1 {
            matched += 1;
            right += (next[0].0 == t) as u64;
        }
        ix.push(t);
    }
    Ok((matched, right, (tokens.len() - prompt_tokens) as u64))
}

/// Synthetic token sequences with the repetition structure of four kinds of text. They exercise
/// the index and the replay; they say nothing about the acceptance of real transcripts.
pub mod synth {
    use super::*;

    /// A sequence and how many of its first tokens are the prompt.
    pub type Sequence = (Vec<TokenId>, usize);

    const VOCAB: u64 = 50_000;

    /// An answer that quotes a retrieved document: the prompt is `doc_len` random tokens, the
    /// output alternates a few new tokens with a span of `span_len` tokens copied from the
    /// document, each copied token replaced by a new one with probability `noise`.
    pub fn quoting(seed: u64, doc_len: usize, spans: usize, span_len: usize, noise: f64) -> Sequence {
        let mut rng = SplitMix64(seed);
        let mut t: Vec<TokenId> = (0..doc_len).map(|_| rng.below(VOCAB) as TokenId).collect();
        for _ in 0..spans {
            for _ in 0..2 + rng.below(4) {
                t.push(rng.below(VOCAB) as TokenId);
            }
            let from = rng.below((doc_len - span_len) as u64) as usize;
            for k in 0..span_len {
                let copied = t[from + k];
                t.push(if rng.unit() < noise { rng.below(VOCAB) as TokenId } else { copied });
            }
        }
        (t, doc_len)
    }

    /// Records of one schema, as a tool emits JSON: every record repeats the same keys and
    /// punctuation around values that are an enumeration, a number or free text. The prompt holds
    /// two records.
    pub fn records(seed: u64, records: usize, fields: usize) -> Sequence {
        let mut rng = SplitMix64(seed);
        let (open, close, colon, comma, quote) = (1, 2, 3, 4, 5);
        let keys: Vec<Vec<TokenId>> = (0..fields).map(|_| (0..1 + rng.below(3)).map(|_| 100 + rng.below(2_000) as TokenId).collect()).collect();
        let enums: Vec<Vec<TokenId>> = (0..fields).map(|_| (0..2 + rng.below(4)).map(|_| 3_000 + rng.below(500) as TokenId).collect()).collect();
        let mut t = vec![];
        let mut prompt = 0;
        for r in 0..records + 2 {
            if r == 2 {
                prompt = t.len();
            }
            t.push(open);
            for f in 0..fields {
                t.push(quote);
                t.extend(&keys[f]);
                t.extend([quote, colon]);
                match f % 3 {
                    0 => t.push(enums[f][rng.below(enums[f].len() as u64) as usize]),
                    1 => t.extend((0..1 + rng.below(2)).map(|_| 10_000 + rng.below(1_000) as TokenId)),
                    _ => {
                        t.push(quote);
                        t.extend((0..2 + rng.below(4)).map(|_| 20_000 + rng.below(20_000) as TokenId));
                        t.push(quote);
                    }
                }
                t.push(if f + 1 == fields { close } else { comma });
            }
        }
        (t, prompt)
    }

    /// Statements over a small set of identifiers, as code has them: calls, assignments and
    /// blocks from a few templates, with identifiers drawn from a skewed distribution. The prompt
    /// is the first fifth.
    pub fn code(seed: u64, statements: usize) -> Sequence {
        let mut rng = SplitMix64(seed);
        let (lp, rp, semi, eq, dot, comma, lb, rb, kw_if, kw_let, kw_ret) = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
        let idents: Vec<TokenId> = (0..60).map(|_| 1_000 + rng.below(30_000) as TokenId).collect();
        // Skewed: the square of a uniform variate favours the first identifiers.
        let ident = |rng: &mut SplitMix64| idents[(rng.unit() * rng.unit() * idents.len() as f64) as usize];
        let mut t = vec![];
        for _ in 0..statements {
            match rng.below(5) {
                0 => {
                    let (a, b, c) = (ident(&mut rng), ident(&mut rng), ident(&mut rng));
                    t.extend([kw_let, a, eq, b, dot, c, lp, rp, semi]);
                }
                1 => {
                    let (a, b, c) = (ident(&mut rng), ident(&mut rng), ident(&mut rng));
                    t.extend([a, lp, b, comma, c, rp, semi]);
                }
                2 => {
                    let (a, b) = (ident(&mut rng), ident(&mut rng));
                    t.extend([kw_if, lp, a, dot, b, lp, rp, rp, lb, kw_ret, a, semi, rb]);
                }
                3 => {
                    let (a, b) = (ident(&mut rng), ident(&mut rng));
                    t.extend([a, dot, b, eq, a, dot, b, lp, rp, semi]);
                }
                _ => {
                    // The idiom every file has: the same line again.
                    t.extend([idents[0], dot, idents[1], lp, idents[2], rp, semi]);
                }
            }
        }
        let prompt = (t.len() / 5).max(1);
        (t, prompt)
    }

    /// Tokens with no structure: nothing here can be drafted from the sequence.
    pub fn prose(seed: u64, len: usize) -> Sequence {
        let mut rng = SplitMix64(seed);
        ((0..len).map(|_| rng.below(VOCAB) as TokenId).collect(), (len / 5).max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drafter::economic_prefix;

    fn run(seq: &synth::Sequence, policy: DraftPolicy) -> ReplayReport {
        replay(&seq.0, &ReplayConfig { policy, ..ReplayConfig::new(seq.1) }).unwrap()
    }

    fn check_accounts(rep: &ReplayReport, seq: &synth::Sequence) {
        assert_eq!(rep.emitted as usize, seq.0.len() - seq.1, "every token after the prompt is emitted once");
        assert_eq!(rep.emitted, rep.steps + rep.accepted, "a step emits its accepted drafts and one bonus token");
        assert_eq!(rep.rows, rep.steps + rep.drafted);
        assert_eq!((rep.drafted_by_depth.iter().sum::<u64>(), rep.accepted_by_depth.iter().sum::<u64>()), (rep.drafted, rep.accepted));
        assert!(rep.accepted_by_depth.iter().zip(&rep.drafted_by_depth).all(|(a, d)| a <= d));
        assert!(rep.accepted_by_depth.windows(2).all(|w| w[1] <= w[0]), "a draft is accepted only below an accepted draft");
        let verified: u64 = rep.by_match_len.iter().map(|b| b.1).sum();
        assert!(rep.by_match_len.iter().map(|b| b.0).sum::<u64>() == rep.accepted && verified >= rep.accepted && verified <= rep.drafted);
        assert!(rep.resumes <= rep.draft_steps && rep.resumes <= rep.steps - rep.draft_steps, "a resume ends a run of steps with drafts");
    }

    #[test]
    fn quoted_text_is_drafted_almost_entirely() {
        // 2,000 document tokens; 40 quotes of 48 tokens between a few new tokens.
        let s = synth::quoting(1, 2_000, 40, 48, 0.0);
        let rep = run(&s, DraftPolicy::Fixed);
        check_accounts(&rep, &s);
        let (matched, right, positions) = next_token_hits(&s.0, s.1, LookupConfig::default()).unwrap();
        // Inside a quote every next token is in the document; a match needs two quoted tokens to start.
        assert!(matched as f64 / positions as f64 > 0.85 && right as f64 / matched as f64 > 0.93, "{matched} {right} {positions}");
        assert!(rep.acceptance_rate() > 0.80 && rep.mean_a() > 4.5, "{rep:?}");
        assert!(rep.tok_s() > 200.0, "{} tok/s", rep.tok_s());
        // With one token in ten paraphrased the chains break more often but still pay.
        let noisy = synth::quoting(1, 2_000, 40, 48, 0.1);
        let rep10 = run(&noisy, DraftPolicy::Fixed);
        check_accounts(&rep10, &noisy);
        assert!(rep10.mean_a() > 2.2 && rep10.mean_a() < rep.mean_a() && rep10.tok_s() > 125.0, "{rep10:?}");
    }

    #[test]
    fn records_and_code_repeat_their_structure() {
        let json = synth::records(2, 60, 8);
        let rep = run(&json, DraftPolicy::Fixed);
        check_accounts(&rep, &json);
        // Keys and punctuation repeat; values do not: a chain runs until the next value.
        assert!(rep.coverage() > 0.35 && rep.mean_a() > 2.2 && rep.accepted_by_depth[0] * 10 > rep.drafted_by_depth[0] * 7, "{rep:?}");
        let code = synth::code(3, 600);
        let rep = run(&code, DraftPolicy::Fixed);
        check_accounts(&rep, &code);
        // Punctuation follows identifiers, but which identifier comes next is rarely the one that came last time.
        assert!(rep.coverage() > 0.7 && rep.mean_a() > 1.8 && rep.acceptance_rate() < 0.3, "{rep:?}");
    }

    #[test]
    fn text_that_does_not_repeat_is_left_alone() {
        let s = synth::prose(4, 5_000);
        let rep = run(&s, DraftPolicy::Fixed);
        check_accounts(&rep, &s);
        // Random tokens of a 50,000-token vocabulary: a bigram repeats by chance a few times.
        assert!(rep.coverage() < 0.01 && rep.mean_a() < 1.01, "{rep:?}");
        // Then the step is the K = 0 step and the rate its rate.
        let k0 = StepModel::REFERENCE.tok_s(&Window::chain(0), Drafter::None, Head::Screen, 1.0);
        assert!((rep.tok_s() - k0).abs() < 1.0, "{} against {k0}", rep.tok_s());
        // The blend hands those tokens to the MTP drafter of version 1: its 106.4 tok/s.
        assert!((rep.blended_tok_s(19.31, 2.054, 0.0) - 106.4).abs() < 1.0);
        // Upkeep is charged to the steps with lookup drafts: next to none here, most on a copy.
        let upkeep = ReplayConfig::new(s.1).draft_step_ms();
        assert!((upkeep - 0.85).abs() < 0.01, "{upkeep}");
        assert!(rep.blended_tok_s(19.31, 2.054, upkeep) > rep.blended_tok_s(19.31, 2.054, 0.0) - 0.1);
        let quote = synth::quoting(1, 2_000, 40, 48, 0.0);
        let rep = run(&quote, DraftPolicy::Fixed);
        let (with, without) = (rep.blended_tok_s(19.31, 2.054, upkeep), rep.blended_tok_s(19.31, 2.054, 0.0));
        let ms = |rate: f64| rep.emitted as f64 * 1e3 / rate;
        assert!((ms(with) - ms(without) - rep.draft_steps as f64 * upkeep).abs() < 1e-6);
        // Without the MTP drafter on demand, each of the 40 returns to new text resumes it with a
        // step of one token.
        assert!(rep.resumes > 30 && rep.resumes <= 41, "{}", rep.resumes);
        let resume_ms = 14.19 + 2.0 * upkeep;
        let built = rep.blended_tok_s_as_built(19.31, 2.054, upkeep, resume_ms);
        assert!((ms(built) - ms(with) - rep.resumes as f64 * (resume_ms - 19.31 / 2.054)).abs() < 1e-6);
        assert!(built < with);
    }

    #[test]
    fn the_economic_policy_spends_rows_where_they_pay() {
        // Text whose deep drafts mostly fail: seven-draft chains waste rows on them.
        let code = synth::code(3, 600);
        let (fixed, economic) = (run(&code, DraftPolicy::Fixed), run(&code, DraftPolicy::Economic));
        check_accounts(&economic, &code);
        assert!(fixed.mean_rows() > 6.5 && economic.mean_rows() < 3.5, "{} rows against {}", economic.mean_rows(), fixed.mean_rows());
        assert!(economic.acceptance_rate() > 2.0 * fixed.acceptance_rate());
        assert!(economic.tok_s() > 1.12 * fixed.tok_s(), "{} tok/s against {}", economic.tok_s(), fixed.tok_s());
        // Where the drafts hold, it keeps them.
        let quote = synth::quoting(1, 2_000, 40, 48, 0.0);
        let (fixed, economic) = (run(&quote, DraftPolicy::Fixed), run(&quote, DraftPolicy::Economic));
        assert!(economic.tok_s() > 0.98 * fixed.tok_s() && economic.mean_a() > 4.5);
    }

    #[test]
    fn the_economic_prefix_is_the_step_model_s_on_one_spark_and_longer_on_two() {
        let one = ReplayConfig::new(1);
        let two = ReplayConfig { link: Some(crate::projection::LINK), ..one };
        let ms = |cfg: &ReplayConfig| (0..MAX_ROWS).map(|k| cfg.step_ms(k)).collect::<Vec<_>>();
        let mut longer = 0;
        for a in [0.3f32, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97] {
            let path: Vec<f32> = (1..=7).map(|k| a.powi(k)).collect();
            let k = economic_prefix(&ms(&one), &path, 1e3 / one.step_ms(0));
            assert_eq!(k, StepModel::REFERENCE.best_prefix(&path, Drafter::None, Head::Screen).0, "acceptance {a}");
            // A step on two Sparks is shorter but a row costs half: drafts pay further down the chain.
            let k2 = economic_prefix(&ms(&two), &path, 1e3 / two.step_ms(0));
            assert!(k2 >= k, "acceptance {a}: {k2} drafts on two Sparks, {k} on one");
            longer += (k2 > k) as u32;
        }
        assert!(longer >= 1);
        assert!((two.step_ms(2) - 11.11).abs() < 0.01 && (one.step_ms(2) - 17.61).abs() < 0.01);
    }

    #[test]
    fn bad_inputs_are_refused() {
        let s = synth::prose(1, 100);
        assert!(replay(&s.0, &ReplayConfig::new(0)).is_err() && replay(&s.0, &ReplayConfig::new(101)).is_err());
        assert!(replay(&s.0, &ReplayConfig { max_drafts: 64, ..ReplayConfig::new(10) }).is_err());
        assert!(next_token_hits(&s.0, 0, LookupConfig::default()).is_err());
        // A sequence that is all prompt emits nothing.
        let rep = replay(&s.0, &ReplayConfig::new(100)).unwrap();
        assert_eq!((rep.steps, rep.emitted, rep.mean_a()), (0, 0, 0.0));
    }
}
