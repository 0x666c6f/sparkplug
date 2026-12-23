//! The host's side of a step's head: the logits of its rows, read from the device, and the tokens
//! and log-probabilities found in them.
use smallvec::SmallVec;

use super::constraint::{allowed, redrawn};
use super::fault::faulted;
use super::step::Active;
use super::*;
use crate::backend::{Backend, Dev, SpkStepCtl, CTL_NUMERIC_FAULT};
use crate::ids::{Position, TokenId};
use crate::sampler::{model_logprobs, History, LogitRows, RowSampler, SamplerSite};

/// The memory of a step's logits on the host, kept from one step to the next: a row of 262,144 is
/// a megabyte, and a step of eight slots at K = 2 has 24.
#[derive(Default)]
pub(super) struct HostHead {
    bytes: Vec<u8>,
    logits: Vec<f32>,
    /// Which of the rows read last are all numbers.
    finite: Vec<bool>,
    vocab: usize,
    /// Samples the rows of requests whose sampler is K14.
    rows: RowSampler,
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
        HostHead { vocab, ..Default::default() }
    }

    /// Reads `rows` rows of the full head's logits from `src` on. Before anybody samples from them, they have to be
    /// numbers ([`sound`](Self::sound)).
    pub fn read(&mut self, backend: &mut dyn Backend, src: Dev, rows: usize) -> Result<(), EngineError> {
        let n = rows * self.vocab;
        // Never smaller again: what a shorter read leaves behind its end is not looked at.
        if self.logits.len() < n {
            self.bytes.resize(n * 4, 0);
            self.logits.resize(n, 0.0);
        }
        backend.read(src, &mut self.bytes[..n * 4])?;
        self.finite.clear();
        for (row, bytes) in self.logits[..n].chunks_exact_mut(self.vocab).zip(self.bytes[..n * 4].chunks_exact(self.vocab * 4)) {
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

    /// `n` of the rows read last, from row `first` on.
    pub fn rows(&self, first: usize, n: usize) -> LogitRows<'_> {
        LogitRows { data: &self.logits[first * self.vocab..(first + n) * self.vocab], vocab: self.vocab }
    }

    /// The token of row `row` for the position `at`: by the request's sampler, or — for a request K14
    /// samples, whose parameters involve no history — by the same algorithm from the same seed.
    pub fn token(&mut self, row: usize, a: &mut Active, at: Position) -> TokenId {
        let logits = &self.logits[row * self.vocab..(row + 1) * self.vocab];
        if a.sampler.site() == SamplerSite::InGraph {
            return self.rows.token(logits, &a.q.req.sampling, at);
        }
        let history = History { prompt: &a.q.req.prompt, emitted: &a.emitted };
        a.sampler.tokens(LogitRows { data: logits, vocab: self.vocab }, &[at], history)[0]
    }

    /// The same from the tokens of `mask` alone; `None` if it has none.
    fn token_among(&mut self, row: usize, mask: &[u64], a: &mut Active, at: Position) -> Option<TokenId> {
        let logits = &self.logits[row * self.vocab..(row + 1) * self.vocab];
        if a.sampler.site() == SamplerSite::InGraph {
            return self.rows.token_among(logits, mask, &a.q.req.sampling, at);
        }
        a.sampler.token_among(logits, mask, at, History { prompt: &a.q.req.prompt, emitted: &a.emitted })
    }

    /// Asks the request's constraint, if it has one, what may come at each row of the window that `ctl` was the
    /// control block of: of the whole window at once, since a row is reached only along its drafts.
    /// [`path`](Self::path) needs to know where a token is refused, and asks by itself if nobody has. Who has
    /// launched what makes the logits asks here, while the device is at it.
    pub fn ask(&self, a: &mut Active, ctl: &SpkStepCtl) {
        if let Some(c) = a.drafting.constraint.as_mut() {
            let rows = 1 + ctl.k_drafts as usize;
            a.masks.clear();
            a.masks.resize(rows * self.vocab.div_ceil(64), 0);
            c.masks(&ctl.window_ids[1..rows], &mut a.masks);
        }
    }

    /// The tokens of a window, whose rows are the ones from row `first` on and whose control block was
    /// `ctl` when its program began. Row by row, each token as if those before it had been emitted, and no
    /// further than the step emits any: what a row behind a wrong draft or a stop token holds is nobody's.
    /// `known`: what K14 drew for the first rows, in place of the host.
    ///
    /// A token the request's constraint does not allow is drawn again among those it does
    /// (`constraint`).
    pub fn path(&mut self, first: usize, known: &[TokenId], a: &mut Active, ctl: &SpkStepCtl) -> Path {
        let (drafts, stops) = (&ctl.window_ids[1..=ctl.k_drafts as usize], &ctl.stop_ids[..ctl.n_stop_ids as usize]);
        let words = self.vocab.div_ceil(64);
        let (before, mut again, mut dead_end) = (a.emitted.len(), 0, false);
        for r in 0..=drafts.len() {
            let at = ctl.position + 1 + r as Position;
            let mut token = known.get(r).copied().unwrap_or_else(|| self.token(first + r, a, at));
            a.emitted.push(token);
            if let Some(c) = a.drafting.constraint.as_mut() {
                if allowed(c.as_mut(), &a.emitted[before..]) <= r {
                    if a.masks.is_empty() {
                        self.ask(a, ctl);
                    }
                    a.emitted.pop();
                    let masks = std::mem::take(&mut a.masks);
                    let other = self.token_among(first + r, &masks[r * words..][..words], a, redrawn(at));
                    a.masks = masks;
                    let Some(other) = other else {
                        dead_end = true;
                        break;
                    };
                    (token, again) = (other, again + 1);
                    a.emitted.push(token);
                }
            }
            if drafts.get(r) != Some(&token) || stops.contains(&token) {
                break;
            }
        }
        Path { tokens: a.emitted.drain(before..).collect(), dead_end, redrawn: again }
    }

    /// What a client asked for with `logprobs` about `token`, drawn from row `row`.
    pub fn logprobs(&self, row: usize, token: TokenId, top: u8) -> TokenLogprobs {
        let (logprob, top) = model_logprobs(self.rows(row, 1).data, token, top as usize);
        TokenLogprobs { token, logprob, top }
    }
}
