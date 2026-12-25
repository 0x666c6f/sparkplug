//! Request types of the engine seam S1 (ARCHITECTURE.md §3.1, §7.2).
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use smallvec::SmallVec;

use crate::constraint::Constraint;
use crate::error::EngineError;
use crate::ids::{RequestId, TokenId};
use crate::picture::Picture;
use crate::sampler::SamplingParams;
use crate::state::{CachePolicy, CacheRetention};
use crate::telemetry::{CacheOutcome, Mode, Quantiles, TraceContext};

/// A fully rendered token prompt and how to continue it.
#[derive(Debug, Clone)]
pub struct GenerateRequest {
    /// BOS included.
    pub prompt: Vec<TokenId>,
    /// The pictures whose runs of `[IMG]`, `[IMG_BREAK]` and `[IMG_END]` the prompt has, in order. Only for an engine
    /// whose backend has an image encoder open ([`ModelInfo::pictures`](super::ModelInfo::pictures)).
    pub pictures: Vec<Picture>,
    /// The answer the request expects, or a text it will repeat in large parts, such as the file it edits;
    /// empty if there is none. It is for the host drafter (`HostDrafter::predict`), so it changes how many
    /// tokens a step emits, never which.
    pub prediction: Vec<TokenId>,
    pub max_new_tokens: u32,
    pub sampling: SamplingParams,
    /// The answer ends with any of these, however many there are. A step looks for 16, the architecture's EOS among
    /// them unless it is ignored: a request with more runs at K = 0.
    pub stop_token_ids: SmallVec<[TokenId; 4]>,
    /// The K of every step, as far as the architecture's goes and as many slots share a program
    /// (`EngineConfig::full_k_batch`). `None` leaves it to the engine (`EngineConfig::k_policy`), up to
    /// `EngineConfig::default_k`. A backend whose kernels do not run the drafter's program runs every
    /// request at K = 0.
    ///
    /// It bounds the drafts the host writes as well (`EngineConfig::host_drafts`): at 0 there are none of
    /// any kind. For `None` their windows are as long as they can be, or as pays.
    pub k: Option<u8>,
    /// Top-N logprobs per emitted token; forces the host sampler.
    pub logprobs: Option<u8>,
    pub cache: CachePolicy,
    /// What the request says about keeping its state in the prefix cache once it has ended: how much it
    /// matters beside that of others, for how long, and which requests belong together. A preference, which
    /// changes the order in which idle state is given up and never which tokens anybody gets; the default asks
    /// for nothing.
    pub retention: CacheRetention,
    /// Prefer a cheaper idle slot to continuing a protected conversation in place.
    pub fork_parent: bool,
    /// Do not stop at the architecture's EOS (fixed-budget benchmarks; `stop_token_ids` still apply).
    pub ignore_eos: bool,
    /// What the text may be, for structured output. It ends with a stop token, where the constraint
    /// allows one, so `ignore_eos` does not go with it, except behind a text that is `dictated` and with a
    /// constraint that [has no end](Constraint::has_an_end).
    pub constraint: Option<Box<dyn Constraint>>,
    /// If the constraint is a [`Dictation`](super::Dictation): how many tokens it dictates. They are a part of
    /// `max_new_tokens`, and rows of the slot like those of a prompt. The answer behind them is free. 0: it is another
    /// constraint, or none.
    pub dictated: u32,
    /// Count dictated tokens as prompt for presence and frequency penalties.
    pub output_penalties_only: bool,
    /// The caller's span, which the exported trace of this request continues (ADR-007).
    pub trace: Option<TraceContext>,
    /// The client reads the answer while it is written. For the telemetry; the engine does nothing else with it.
    pub stream: bool,
}

impl GenerateRequest {
    pub fn greedy(prompt: Vec<TokenId>, max_new_tokens: u32) -> Self {
        GenerateRequest {
            prompt,
            pictures: vec![],
            prediction: vec![],
            max_new_tokens,
            sampling: SamplingParams::greedy(),
            stop_token_ids: SmallVec::new(),
            k: None,
            logprobs: None,
            cache: CachePolicy::UseAndStore,
            retention: CacheRetention::default(),
            fork_parent: false,
            ignore_eos: false,
            constraint: None,
            dictated: 0,
            output_penalties_only: false,
            trace: None,
            stream: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprobs {
    pub token: TokenId,
    pub logprob: f32,
    pub top: Vec<(TokenId, f32)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cached_tokens: u32,
    /// How many tokens of the request's `prediction` the answer said too, and how many it did not. The host
    /// drafter counts them (`HostDrafter::predicted`): where none drafted for the request nobody looked at its
    /// prediction, and both are 0.
    pub accepted_prediction_tokens: u32,
    pub rejected_prediction_tokens: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Timings {
    pub queue_wait: Duration,
    pub prefill: Duration,
    /// From the submission to the first token, the time in the queue included.
    pub ttft: Duration,
    /// From the first token to the end; zero without one.
    pub decode: Duration,
    pub steps: u32,
    /// What these numbers were measured under (ADR-007): never mix `lossless_k0` with the others.
    pub mode: Mode,
    /// Mean tokens emitted per decode step, excluding the first-token step. Zero without decode steps.
    pub mean_a: f64,
    /// Engine-side inter-token latency, µs (exact quantiles over this request).
    pub itl: Quantiles,
    pub cache: CacheOutcome,
    /// The largest batch any of the request's decode steps ran in.
    pub max_batch: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Started {
        prompt_tokens: u32,
        cached_tokens: u32,
        queue_wait: Duration,
    },
    /// One per step.
    Tokens {
        /// Up to the 8 rows of a window, inline.
        ids: SmallVec<[TokenId; 8]>,
        logprobs: Option<Vec<TokenLogprobs>>,
    },
    Finished {
        reason: FinishReason,
        usage: Usage,
        timings: Timings,
    },
    Failed(EngineError),
}

/// The request state machine of ARCHITECTURE.md §7.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestState {
    Queued,
    Admitted,
    Restoring,
    Prefilling,
    Decoding,
    Finalizing,
    Done(DoneReason),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DoneReason {
    Stop,
    Length,
    Cancelled,
    Failed,
    /// The engine could not go on with it, and no fault is the reason: it asked for what cannot be had.
    Rejected,
}

/// A handle to a submitted request. Dropping it cancels the request.
pub struct Generation {
    pub id: RequestId,
    pub events: tokio::sync::mpsc::Receiver<Event>,
    pub(crate) cancel: Arc<AtomicBool>,
}

impl Generation {
    /// Cancels the request; the engine finishes it with `FinishReason::Cancelled`.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    /// Blocks until the next event (for synchronous callers and tests).
    pub fn next_blocking(&mut self) -> Option<Event> {
        self.events.blocking_recv()
    }

    /// Collects every event until the stream ends.
    pub fn collect_blocking(mut self) -> Vec<Event> {
        let mut v = vec![];
        while let Some(e) = self.events.blocking_recv() {
            v.push(e);
        }
        v
    }
}

impl Drop for Generation {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::SeqCst);
    }
}

/// The emitted token ids of a finished event list.
pub fn emitted_tokens(events: &[Event]) -> Vec<TokenId> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Tokens { ids, .. } => Some(ids.to_vec()),
            _ => None,
        })
        .flatten()
        .collect()
}

/// The finish reason of an event list, if it finished.
pub fn finish_reason(events: &[Event]) -> Option<FinishReason> {
    events.iter().find_map(|e| match e {
        Event::Finished { reason, .. } => Some(*reason),
        _ => None,
    })
}
