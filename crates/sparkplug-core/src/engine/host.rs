//! The host's side of a step's head: the logits of its rows, read from the device, and the tokens
//! and log-probabilities found in them. For several entries they are found side by side ([`Workers`]).
use std::sync::Arc;

use smallvec::SmallVec;

use super::constraint::{allowed, redrawn};
use super::fault::faulted;
use super::step::Active;
use super::workers::Workers;
use super::*;
use crate::backend::{Backend, Dev, SpkStepCtl, CTL_NUMERIC_FAULT};
use crate::ids::{Position, TokenId};
use crate::sampler::{model_logprobs, History, LogitRows, RowSampler, Sampler, SamplerSite};

/// The logits of a step on the host, and who draws tokens from them. Their memory is kept from one step to the
/// next: a row of 262,144 is a megabyte, and a step of eight slots at K = 2 has 24.
pub(super) struct HostHead {
    /// The logits as the device has them.
    bytes: Vec<u8>,
    logits: Arc<Logits>,
    /// Which of the rows read last are all numbers.
    finite: Vec<bool>,
    /// Samples the rows of requests whose sampler is K14.
    rows: RowSampler,
    workers: Workers,
}

/// The rows read last. While tokens are drawn from them, the workers have them too.
#[derive(Clone)]
pub(super) struct Logits {
    pub data: Vec<f32>,
    pub vocab: usize,
}

/// What the tokens of a request are drawn with.
pub(super) struct Drawing<'a> {
    pub req: &'a mut GenerateRequest,
    pub sampler: &'a mut Box<dyn Sampler>,
    pub constraint: &'a mut Option<Box<dyn Constraint>>,
    pub masks: &'a mut Vec<u64>,
    pub emitted: &'a mut Vec<TokenId>,
}

/// An entry of a step program whose tokens the host draws.
pub(super) struct Entry<'a> {
    /// The first row of its window among those read last.
    pub first: usize,
    /// Its control block when the program began.
    pub ctl: &'a SpkStepCtl,
    pub drawing: Drawing<'a>,
}

/// What the host found for an entry.
#[derive(Default)]
pub(super) struct Drawn {
    pub path: Path,
    /// About each token of the path, if the client asked for that.
    pub logprobs: Option<Vec<TokenLogprobs>>,
}

/// The tokens the host found for a window: one for each row that its step emits a token of. None: nobody drew any.
#[derive(Default)]
pub(super) struct Path {
    pub tokens: SmallVec<[TokenId; 8]>,
    /// The request's constraint allows none behind them.
    pub dead_end: bool,
    /// How many were drawn again, among the tokens it allows.
    pub redrawn: u64,
}

impl HostHead {
    pub fn new(vocab: usize) -> HostHead {
        let logits = Arc::new(Logits { data: vec![], vocab });
        HostHead { bytes: vec![], logits, finite: vec![], rows: RowSampler::default(), workers: Workers::new() }
    }

    /// Reads `rows` rows of the full head's logits from `src` on. Before anybody samples from them, they have to be
    /// numbers ([`sound`](Self::sound)).
    pub fn read(&mut self, backend: &mut dyn Backend, src: Dev, rows: usize) -> Result<(), EngineError> {
        // Nobody else has them between two steps, so nothing is copied here.
        let logits = Arc::make_mut(&mut self.logits);
        let n = rows * logits.vocab;
        // Never smaller again: what a shorter read leaves behind its end is not looked at.
        if logits.data.len() < n {
            self.bytes.resize(n * 4, 0);
            logits.data.resize(n, 0.0);
        }
        backend.read(src, &mut self.bytes[..n * 4])?;
        self.finite.clear();
        for (row, bytes) in logits.data[..n].chunks_exact_mut(logits.vocab).zip(self.bytes[..n * 4].chunks_exact(logits.vocab * 4)) {
            let mut finite = true;
            for (l, b) in row.iter_mut().zip(bytes.chunks_exact(4)) {
                *l = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                finite &= l.is_finite();
            }
            self.finite.push(finite);
        }
        Ok(())
    }

    /// Whether the entry of `ctl` can be sampled: its logits are numbers. The head has looked at them on the device; the
    /// host looks at `n` of the rows it read last, from row `first` on, and raises the same flag.
    pub fn sound(&self, first: usize, n: usize, ctl: &mut SpkStepCtl) -> bool {
        if self.finite[first..first + n].contains(&false) {
            ctl.flags_out |= CTL_NUMERIC_FAULT;
        }
        !faulted(ctl)
    }

    /// Asks the request's constraint what may come at each row of the window that `ctl` was the control block
    /// of ([`Drawing::ask`]). Who has launched what makes the logits asks here, while the device is at it.
    pub fn ask(&self, a: &mut Active, ctl: &SpkStepCtl) {
        a.drawing().ask(self.logits.vocab, ctl);
    }

    /// The token of row `row` for the position `at` ([`Logits::token`]).
    pub fn token(&mut self, row: usize, a: &mut Active, at: Position) -> TokenId {
        self.logits.token(&mut self.rows, row, &mut a.drawing(), at)
    }

    /// The tokens of the window that `ctl` was the control block of, from the rows read last
    /// ([`Logits::path`]).
    pub fn path(&mut self, known: &[TokenId], a: &mut Active, ctl: &SpkStepCtl) -> Path {
        self.logits.path(&mut self.rows, 0, known, &mut a.drawing(), ctl)
    }

    /// What the host finds for each entry of the program that began with the control blocks `pre`, in their
    /// order. Its windows have `window` rows, and the rows read last are all of theirs. Nobody draws for an entry whose
    /// logits are not numbers: its block in `ctls`, those that the head left, says so then ([`sound`](Self::sound)).
    pub fn draw(&mut self, run: &mut [&mut Active], pre: &[SpkStepCtl], ctls: &mut [SpkStepCtl], window: usize) -> SmallVec<[Drawn; MAX_STEP_BATCH as usize]> {
        let sound: SmallVec<[bool; MAX_STEP_BATCH as usize]> = ctls.iter_mut().enumerate().map(|(b, ctl)| self.sound(b * window, window, ctl)).collect();
        let entries = run.iter_mut().zip(pre).enumerate().filter(|&(b, _)| sound[b]);
        let entries = entries.map(|(b, (a, ctl))| Entry { first: b * window, ctl, drawing: a.drawing() });
        let drawn = self.workers.draw(&self.logits, &mut self.rows, &mut entries.collect::<SmallVec<[Entry<'_>; MAX_STEP_BATCH as usize]>>());
        let mut drawn = drawn.into_iter();
        sound.iter().map(|&sound| if sound { drawn.next().expect("one for each of them") } else { Drawn::default() }).collect()
    }
}

impl Entry<'_> {
    /// About how long it takes to draw its tokens, in looks at all the logits of a row. Log-probabilities take as long
    /// as twelve of them, and a draw that no `min_p` spares the whole vocabulary as long as twenty `[MEASURED-CPU]`.
    pub fn weight(&self) -> usize {
        let GenerateRequest { sampling: p, logprobs, .. } = &*self.drawing.req;
        let draw = if p.temperature > 0.0 && p.min_p == 0.0 { 20 } else { 1 };
        let about = if logprobs.is_some() { 12 } else { 0 };
        (1 + self.ctl.k_drafts as usize) * (draw + about)
    }
}

impl Drawing<'_> {
    /// Asks the request's constraint, if it has one, what may come at each row of the window that `ctl` was the
    /// control block of: of the whole window at once, since a row is reached only along its drafts.
    /// [`Logits::path`] needs to know where a token is refused, and asks by itself if nobody has.
    fn ask(&mut self, vocab: usize, ctl: &SpkStepCtl) {
        if let Some(c) = self.constraint {
            let rows = 1 + ctl.k_drafts as usize;
            self.masks.clear();
            self.masks.resize(rows * vocab.div_ceil(64), 0);
            c.masks(&ctl.window_ids[1..rows], self.masks);
        }
    }

    /// Each of the two has what the other one had.
    pub fn swap(&mut self, other: Drawing<'_>) {
        std::mem::swap(self.req, other.req);
        std::mem::swap(self.sampler, other.sampler);
        std::mem::swap(self.constraint, other.constraint);
        std::mem::swap(self.masks, other.masks);
        std::mem::swap(self.emitted, other.emitted);
    }
}

impl Logits {
    fn row(&self, row: usize) -> &[f32] {
        &self.data[row * self.vocab..(row + 1) * self.vocab]
    }

    /// The token of row `row` for the position `at`: by the request's sampler, or — for a request K14
    /// samples, whose parameters involve no history — by the same algorithm from the same seed.
    fn token(&self, rows: &mut RowSampler, row: usize, d: &mut Drawing<'_>, at: Position) -> TokenId {
        let logits = self.row(row);
        if d.sampler.site() == SamplerSite::InGraph {
            return rows.token(logits, &d.req.sampling, at);
        }
        d.sampler.tokens(LogitRows { data: logits, vocab: self.vocab }, &[at], History { prompt: &d.req.prompt, emitted: d.emitted })[0]
    }

    /// The same from the tokens of `mask` alone; `None` if it has none.
    fn token_among(&self, rows: &mut RowSampler, row: usize, mask: &[u64], d: &mut Drawing<'_>, at: Position) -> Option<TokenId> {
        let logits = self.row(row);
        if d.sampler.site() == SamplerSite::InGraph {
            return rows.token_among(logits, mask, &d.req.sampling, at);
        }
        d.sampler.token_among(logits, mask, at, History { prompt: &d.req.prompt, emitted: d.emitted })
    }

    /// The tokens of a window, whose rows are the ones from row `first` on and whose control block was
    /// `ctl` when its program began. Row by row, each token as if those before it had been emitted, and no
    /// further than the step emits any: what a row behind a wrong draft or a stop token holds is nobody's.
    /// `known`: what K14 drew for the first rows, in place of the host.
    ///
    /// A token the request's constraint does not allow is drawn again among those it does
    /// (`constraint`).
    fn path(&self, rows: &mut RowSampler, first: usize, known: &[TokenId], d: &mut Drawing<'_>, ctl: &SpkStepCtl) -> Path {
        let (drafts, stops) = (&ctl.window_ids[1..=ctl.k_drafts as usize], &ctl.stop_ids[..ctl.n_stop_ids as usize]);
        let words = self.vocab.div_ceil(64);
        let (before, mut again, mut dead_end) = (d.emitted.len(), 0, false);
        for r in 0..=drafts.len() {
            let at = ctl.position + 1 + r as Position;
            let mut token = known.get(r).copied().unwrap_or_else(|| self.token(rows, first + r, d, at));
            d.emitted.push(token);
            if let Some(c) = d.constraint.as_mut() {
                if allowed(c.as_mut(), &d.emitted[before..]) <= r {
                    if d.masks.is_empty() {
                        d.ask(self.vocab, ctl);
                    }
                    d.emitted.pop();
                    let masks = std::mem::take(d.masks);
                    let other = self.token_among(rows, first + r, &masks[r * words..][..words], d, redrawn(at));
                    *d.masks = masks;
                    let Some(other) = other else {
                        dead_end = true;
                        break;
                    };
                    (token, again) = (other, again + 1);
                    d.emitted.push(token);
                }
            }
            if drafts.get(r) != Some(&token) || stops.contains(&token) {
                break;
            }
        }
        Path { tokens: d.emitted.drain(before..).collect(), dead_end, redrawn: again }
    }

    /// What a client asked for with `logprobs` about `token`, drawn from row `row`.
    fn logprobs(&self, row: usize, token: TokenId, top: u8) -> TokenLogprobs {
        let (logprob, top) = model_logprobs(self.row(row), token, top as usize);
        TokenLogprobs { token, logprob, top }
    }

    /// What the host finds for `e`. That depends on nobody else's entry, nor on who draws it: `rows` is only the
    /// memory it is done in.
    pub fn draw(&self, rows: &mut RowSampler, e: &mut Entry<'_>) -> Drawn {
        let path = self.path(rows, e.first, &[], &mut e.drawing, e.ctl);
        let about = |top| path.tokens.iter().enumerate().map(|(r, &token)| self.logprobs(e.first + r, token, top)).collect();
        let logprobs = e.drawing.req.logprobs.map(about);
        Drawn { path, logprobs }
    }
}
