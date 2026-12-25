//! Engine counters (ARCHITECTURE.md §10). Written by the engine thread, read by `/metrics`.
use std::collections::VecDeque;

use super::request::RequestState;
use crate::arch::{PackedScales, W2Columns};
use crate::ids::RequestId;
use crate::state::PageStats;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct EngineStats {
    pub submitted: u64,
    pub rejected_queue_full: u64,
    pub admitted: u64,
    pub completed: u64,
    pub cancelled: u64,
    pub failed: u64,
    /// Of these, the ones that no fault ended: their constraint allowed no token, or their slot found no memory to
    /// grow. Counted together with `failed`, so `failed - refused` never goes down.
    pub refused: u64,
    /// Of the failed ones, the requests whose logits were not numbers: each ended by itself ([`EngineError::Numeric`](crate::error::EngineError::Numeric)).
    pub numeric_faults: u64,
    /// And those whose slot found no memory to grow: each ended by itself ([`EngineError::OutOfMemory`](crate::error::EngineError::OutOfMemory)).
    pub out_of_memory: u64,
    /// What the backend holds as memory on demand now ([`DemandMemoryStats`](crate::backend::DemandMemoryStats)):
    /// the addresses reserved for KV rows and indexer keys, and the bytes of them that have memory. Both 0 on a
    /// backend that has no such memory.
    pub kv_on_demand_reserved_bytes: u64,
    pub kv_on_demand_mapped_bytes: u64,
    /// The shared pool of KV pages (ADR-017), as it was when a request last began or ended, or up to 32 step programs
    /// ago; all zeros where every slot has an arena.
    pub kv_pages: PageStats,
    /// Requests that found too few free pages to begin, and waited until another one ended.
    pub waited_for_pages: u64,
    /// Answers that ended with the pool's last free page, as at the context limit ([`FinishReason::Length`](super::FinishReason::Length)).
    pub ended_for_pages: u64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub generated_tokens: u64,
    pub prefill_passes: u64,
    /// Pictures whose pass through the image encoder has ended, and the turns of the engine these passes took.
    pub pictures_encoded: u64,
    pub picture_turns: u64,
    /// Pictures whose rows a prompt needed and that were kept from an earlier one, those that were not and went to the
    /// encoder, and the bytes of the rows that are kept now ([`EngineConfig::picture_cache`](super::EngineConfig::picture_cache)).
    pub picture_cache_hits: u64,
    pub picture_cache_misses: u64,
    pub picture_cache_bytes: u64,
    pub steps: u64,
    /// Steps of a request whose tokens the host drew: of one that needs its sampler, of one that shared a
    /// program with such a request, and of one that K14 could not serve in that step.
    pub host_sampler_steps: u64,
    /// Tokens drawn again because a [`Constraint`](super::Constraint) does not allow the first one. `/metrics`
    /// has them as `sparkplug_constraint_redrawn_total` (ADR-015).
    pub redrawn: u64,
    /// Steps with drafts of a [`HostDrafter`](super::HostDrafter), the drafts that ran and the ones kept.
    pub host_draft_steps: u64,
    pub host_drafted: u64,
    pub host_accepted: u64,
    /// Of these, the ones copied from what their request said it would answer
    /// (`GenerateRequest::prediction`).
    pub predicted_drafted: u64,
    pub predicted_accepted: u64,
    /// The same of the tokens a [`Constraint`](super::Constraint) was certain of. They are counted by
    /// themselves: nearly all are kept, which says nothing of the drafters.
    pub forced_drafted: u64,
    pub forced_accepted: u64,
    /// Programs that made MTP drafts behind a step whose windows were all copies, for the slots that then
    /// had nothing better for the next one.
    pub mtp_on_demand: u64,
    /// Step programs captured as graphs, of which several shapes can share one, and step programs run as the
    /// replay of one; the others ran launch by launch. `graph_capture_us` is the time the captures
    /// took, failed ones included: what the first step of each program paid on top of its launches.
    pub step_graphs: u64,
    pub graph_programs: u64,
    pub graph_capture_us: u64,
    /// The host memory that these graphs take, as the backend estimates it ([`Backend::graph_host_bytes`](crate::backend::Backend::graph_host_bytes)).
    pub step_graph_host_bytes: u64,
    /// What `EngineConfig::packed_scales` did when the engine started.
    pub packed_scales: PackedScales,
    /// What `EngineConfig::w2_columns` did when the engine started.
    pub w2_columns: W2Columns,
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
