//! What a replay on the streams of an engine takes, and what it counts (`replay_engine`, with feature
//! `engine`).
use super::{Windows, MAX_WINDOW_DRAFTS};
use crate::trace::Predicted;
use crate::TokenId;

/// A recorded request: its prompt, then the tokens it emitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Request<'a> {
    pub tokens: &'a [TokenId],
    pub prompt_tokens: usize,
    /// What it said it would emit ([`HybridDrafter::predict`](crate::HybridDrafter::predict)).
    pub prediction: &'a [TokenId],
}

impl<'a> Request<'a> {
    /// One that predicts nothing.
    pub fn new(tokens: &'a [TokenId], prompt_tokens: usize) -> Self {
        Request { tokens, prompt_tokens, prediction: &[] }
    }
}

/// A request that ended in a batch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Served {
    /// Its place among those that were replayed.
    pub request: usize,
    /// What it emitted behind its first token, and the time from that one to the last `[ESTIMATE]`.
    pub tokens: u64,
    pub ms: f64,
}

/// What such a replay counted.
#[derive(Debug, Clone, PartialEq, Default)]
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
    /// Programs that made MTP drafts behind a step that made none.
    pub on_demand: u64,
    /// What came of the predictions of the requests that ended.
    pub predicted: Predicted,
    /// Modelled time of the programs.
    pub ms: f64,
    /// The requests that ended, one after the other.
    pub served: Vec<Served>,
}

impl BatchReport {
    /// Tokens the streams emitted.
    pub fn emitted(&self) -> u64 {
        self.lookup.steps + self.mtp.steps + self.plain + self.lookup.accepted + self.mtp.accepted
    }

    /// Tokens per second of all streams together, at the costs of the replay `[ESTIMATE]`.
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
