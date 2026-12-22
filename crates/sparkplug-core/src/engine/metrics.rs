//! Engine counters (ARCHITECTURE.md §10). Written by the engine thread, read by `/metrics`.
use std::collections::VecDeque;

use super::request::RequestState;
use crate::ids::RequestId;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct EngineStats {
    pub submitted: u64,
    pub rejected_queue_full: u64,
    pub admitted: u64,
    pub completed: u64,
    pub cancelled: u64,
    pub failed: u64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub generated_tokens: u64,
    pub prefill_passes: u64,
    pub steps: u64,
    pub host_sampler_steps: u64,
    /// Steps whose window held host drafts (`HostDrafter`), the drafts they verified and those
    /// accepted.
    pub host_draft_steps: u64,
    pub host_drafted: u64,
    pub host_accepted: u64,
    /// Programs that made MTP drafts behind a step of host drafts (`HostDrafter::mtp_on_demand`).
    pub mtp_on_demand: u64,
    /// Step programs captured as graphs (one per shape that ran), and step programs run as the
    /// replay of one; the others ran launch by launch. `graph_capture_us` is the time the captures
    /// took, failed ones included: what the first step of each shape paid on top of its launches.
    pub step_graphs: u64,
    pub graph_programs: u64,
    pub graph_capture_us: u64,
    /// The largest number of requests ever between `Admitted` and `Finalizing` at once (I1: 1).
    pub max_active: u32,
    /// The requests with a slot and the ones waiting, at one moment: together at most the requests
    /// active at once plus `queue_capacity`.
    pub active: u32,
    pub queued: u32,
    pub step_time_total_s: f64,
}

/// A bounded log of request state transitions, for observability and the E-tests.
#[derive(Debug, Default)]
pub struct TransitionLog {
    entries: VecDeque<(RequestId, RequestState)>,
}

impl TransitionLog {
    const CAP: usize = 4096;

    pub fn push(&mut self, id: RequestId, s: RequestState) {
        if self.entries.len() == Self::CAP {
            self.entries.pop_front();
        }
        self.entries.push_back((id, s));
    }

    pub fn of(&self, id: RequestId) -> Vec<RequestState> {
        self.entries.iter().filter(|e| e.0 == id).map(|e| e.1).collect()
    }

    pub fn all(&self) -> Vec<(RequestId, RequestState)> {
        self.entries.iter().copied().collect()
    }
}
