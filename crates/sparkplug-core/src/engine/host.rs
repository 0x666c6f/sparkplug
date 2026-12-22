//! The host's side of a step's head: the logits of its rows, read from the device, and the tokens
//! and log-probabilities found in them.
use smallvec::SmallVec;

use super::*;
use crate::backend::{Backend, Dev};
use crate::ids::{Position, TokenId};
use crate::sampler::{model_logprobs, History, LogitRows, RowSampler, Sampler, SamplerSite};

/// The memory of a step's logits on the host, kept from one step to the next: a row of 262,144 is
/// a megabyte, and a step of eight slots at K = 2 has 24.
#[derive(Default)]
pub(super) struct HostHead {
    bytes: Vec<u8>,
    logits: Vec<f32>,
    vocab: usize,
    /// Samples the rows of requests whose sampler is K14.
    rows: RowSampler,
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

    /// One token for each of `n` rows from row `first` on, for the positions from `at` on: by
    /// `sampler`, or — for a request K14 samples, whose parameters involve no history — by the same
    /// algorithm from the same seed and positions.
    pub fn sample(
        &mut self,
        first: usize,
        n: usize,
        sampler: &mut dyn Sampler,
        req: &GenerateRequest,
        emitted: &[TokenId],
        at: Position,
    ) -> SmallVec<[TokenId; 8]> {
        let row = |r: usize| (first + r) * self.vocab..(first + r + 1) * self.vocab;
        if sampler.site() == SamplerSite::Host {
            let positions: SmallVec<[Position; 8]> = (0..n as Position).map(|r| at + r).collect();
            return sampler.tokens(self.rows(first, n), &positions, History { prompt: &req.prompt, emitted });
        }
        (0..n).map(|r| self.rows.token(&self.logits[row(r)], &req.sampling, at + r as Position)).collect()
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
