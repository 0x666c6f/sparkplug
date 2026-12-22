//! The host's side of a step's head: the logits of its rows, read from the device, and the tokens
//! and log-probabilities found in them.
use smallvec::SmallVec;

use super::constraint::{allowed, redrawn};
use super::step::Active;
use super::*;
use crate::backend::{Backend, Dev, SpkStepCtl};
use crate::ids::{Position, TokenId};
use crate::sampler::{model_logprobs, History, LogitRows, RowSampler, SamplerSite};

/// The memory of a step's logits on the host, kept from one step to the next: a row of 262,144 is
/// a megabyte, and a step of eight slots at K = 2 has 24.
#[derive(Default)]
pub(super) struct HostHead {
    bytes: Vec<u8>,
    logits: Vec<f32>,
    vocab: usize,
    /// Samples the rows of requests whose sampler is K14.
    rows: RowSampler,
    /// What a constraint allows at each row of a window.
    masks: Vec<u64>,
}

/// The tokens the host found for a window: one for each row that its step emits a token of.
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

    /// Reads `rows` rows of the full head's logits from `src` on. They have to be numbers.
    pub fn read(&mut self, backend: &mut dyn Backend, src: Dev, rows: usize) -> Result<(), EngineError> {
        let n = rows * self.vocab;
        // Never smaller again: what a shorter read leaves behind its end is not looked at.
        if self.logits.len() < n {
            self.bytes.resize(n * 4, 0);
            self.logits.resize(n, 0.0);
        }
        backend.read(src, &mut self.bytes[..n * 4])?;
        let mut finite = true;
        for (l, b) in self.logits[..n].iter_mut().zip(self.bytes[..n * 4].chunks_exact(4)) {
            *l = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            finite &= l.is_finite();
        }
        if finite {
            Ok(())
        } else {
            Err(numeric_fault())
        }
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

    /// The tokens of a window, whose rows are the ones from row `first` on and whose control block was
    /// `ctl` when its program began. Row by row, each token as if those before it had been emitted, and no
    /// further than the step emits any: what a row behind a wrong draft or a stop token holds is nobody's.
    /// `known`: what K14 drew for the first rows, in place of the host.
    ///
    /// A token the request's constraint does not allow is drawn again among those it does
    /// (`constraint`).
    pub fn path(&mut self, first: usize, known: &[TokenId], a: &mut Active, ctl: &SpkStepCtl) -> Path {
        let (drafts, stops) = (&ctl.window_ids[1..=ctl.k_drafts as usize], &ctl.stop_ids[..ctl.n_stop_ids as usize]);
        let (words, mut masks) = (self.vocab.div_ceil(64), std::mem::take(&mut self.masks));
        masks.clear();
        let (before, mut again, mut dead_end) = (a.emitted.len(), 0, false);
        for r in 0..=drafts.len() {
            let at = ctl.position + 1 + r as Position;
            let mut token = known.get(r).copied().unwrap_or_else(|| self.token(first + r, a, at));
            a.emitted.push(token);
            if let Some(c) = a.drafting.constraint.as_mut() {
                if allowed(c.as_mut(), &a.emitted[before..]) <= r {
                    if masks.is_empty() {
                        // Of the whole window at once: a row is reached only along its drafts.
                        masks.resize((1 + drafts.len()) * words, 0);
                        c.masks(drafts, &mut masks);
                    }
                    a.emitted.pop();
                    let Some(other) = self.token_among(first + r, &masks[r * words..][..words], a, redrawn(at)) else {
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
        self.masks = masks;
        Path { tokens: a.emitted.drain(before..).collect(), dead_end, redrawn: again }
    }

    /// What a client asked for with `logprobs` about `token`, drawn from row `row`.
    pub fn logprobs(&self, row: usize, token: TokenId, top: u8) -> TokenLogprobs {
        let (logprob, top) = model_logprobs(self.rows(row, 1).data, token, top as usize);
        TokenLogprobs { token, logprob, top }
    }
}

/// A head that gave something else than numbers.
pub(super) fn numeric_fault() -> EngineError {
    EngineError::Device("non-finite logits".into())
}
