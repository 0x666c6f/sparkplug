//! The memory of a slot that comes with its request (`StatePool::ensure_kv`): asked for before a pass or a step
//! writes the positions, and what becomes of a request for which the machine has none.
//!
//! Such a request ends by itself, as one whose logits were not numbers does ([`super::fault`]), with
//! [`EngineError::OutOfMemory`]: its slot goes back to the pool, and the engine and every other request go on.
//! A pool whose slots have their memory from the start answers every call with `Ok`, and none of this happens.
//!
//! **A shared pool of pages** (ADR-017) has another answer, [`StateError::NoPages`]: other requests have the pages,
//! and will give them back. A request that has not begun waits for that, and those behind it with it
//! ([`Runner::wake`]). One that decodes ends with what it has said, as at the context limit.
use super::step::{Active, Phase, Runner};
use super::{FinishReason, Shared};
use crate::error::{BackendError, EngineError, StateError};
use crate::ids::{Position, RequestId};

/// What a request hears whose slot found no memory, and what the engine does about any other error of the pool.
pub(super) fn starved(e: StateError) -> EngineError {
    match e {
        StateError::Backend(BackendError::OutOfMemory(bytes)) => EngineError::OutOfMemory(format!(
            "no memory left for the state of this request ({bytes} more bytes of KV rows); retry later, or with a shorter prompt"
        )),
        StateError::NoPages { needed, available } => EngineError::OutOfMemory(format!(
            "no memory left for the state of this request ({needed} pages of the KV pool, of which {available} are free); retry later, or with a shorter prompt"
        )),
        other => other.into(),
    }
}

impl Runner {
    /// The positions that the next step of a request at `position` may write: its window, and the rows of the
    /// passes that draft for the window after it (`Runner::room_to_speculate`).
    pub(super) fn reach(&self, position: Position) -> Position {
        (position + 2 * self.k_max.max(self.host_k_max) as Position + 3).min(self.capacity)
    }

    /// Gives each decoding slot outside `blocked` the memory its next step writes. One that finds none ends
    /// here, before the plan of the round is made without it.
    pub(super) fn grow_slots(&mut self, sh: &Shared, active: &mut Vec<Active>, blocked: &[RequestId]) -> Result<(), EngineError> {
        let mut i = 0;
        while i < active.len() {
            let a = &mut active[i];
            let (Phase::Decode, Some(lease)) = (a.phase, a.lease.as_ref()) else {
                i += 1;
                continue;
            };
            if blocked.contains(&a.q.id) {
                i += 1;
                continue;
            }
            let upto = self.reach(a.ctl.position);
            let mut grown = self.pool.ensure_kv(lease, upto, self.backend.as_mut());
            a.cramped = matches!(grown, Err(StateError::NoPages { .. }));
            if a.cramped {
                // It may have a page for its next row, and goes on without drafts to the last one, as at the end of the context.
                grown = self.pool.ensure_kv(lease, a.ctl.position + 1, self.backend.as_mut());
            }
            match grown {
                Ok(()) => i += 1,
                // The pool is as long as it is, and the answer gets no longer: as at the end of the context.
                Err(StateError::NoPages { .. }) => {
                    let a = active.remove(i);
                    sh.stat(|s| s.ended_for_pages += 1);
                    self.finalize(sh, a, FinishReason::Length);
                }
                Err(e) => match starved(e) {
                    e @ EngineError::OutOfMemory(_) => {
                        let a = active.remove(i);
                        self.starve(sh, a, &e);
                    }
                    e => return Err(e),
                },
            }
        }
        self.publish_memory(sh);
        if self.paged && self.programs % 32 == 0 {
            sh.stat(|s| s.kv_pages = self.pool.stats().pages);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_lack_of_memory_is_the_requests_own() {
        let e = starved(StateError::Backend(BackendError::OutOfMemory(4096)));
        assert!(matches!(&e, EngineError::OutOfMemory(m) if m.contains("4096") && m.contains("retry later")), "{e:?}");
        assert!(matches!(starved(StateError::Backend(BackendError::Device("x".into()))), EngineError::Device(_)));
        assert!(matches!(starved(StateError::Exhausted("x".into())), EngineError::Config(_)));
        let e = starved(StateError::NoPages { needed: 9, available: 4 });
        assert!(matches!(&e, EngineError::OutOfMemory(m) if m.contains("9 pages") && m.contains("4 are free")), "{e:?}");
    }
}
