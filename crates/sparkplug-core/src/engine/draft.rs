//! Drafts the host proposes for a request's windows (docs/V2_SPEC_TREE.md §7.1): the lookup
//! drafter of `sparkplug-spec`, or any other program over the request's tokens.
//!
//! A host window is a window like the MTP drafter's — the request's last token and up to K drafts
//! behind it in `SpkStepCtl::window_ids` — that the host wrote. The step runs the trunk, the head
//! and K14's sampling and verification over its `1 + K` rows and no draft step: the drafter
//! program is `Off`, or `Track` for a request whose MTP block keeps its KV rows for a later MTP
//! window. The commit is that of any window. Verification keeps a draft only when it is the token
//! sampled for its row, so a host drafter changes how many tokens a step emits, never which.
//!
//! The engine builds one drafter per request it can hold active, once, and lends one to each
//! admitted request: [`HostDrafter::begin`] with its prompt, [`HostDrafter::extend`] with every
//! token it emits, [`HostDrafter::propose_beside`] before each decode step and
//! [`HostDrafter::observe`] after a step that ran the proposal. The calls take and fill borrowed
//! slices; a drafter that allocates nothing in them keeps the decode loop's host turn free of
//! allocation.
//!
//! **Beside the MTP drafter.** For a request that runs both, the host drafter is the one that
//! sees the text, so the engine also asks it how deep the MTP drafter should draft
//! ([`HostDrafter::mtp_drafts`]), whether it should make up drafts behind a step of host drafts,
//! which made none ([`HostDrafter::mtp_on_demand`]), and tells it what came of them
//! ([`HostDrafter::observe_mtp`]). The defaults leave the MTP drafter as it runs alone, except
//! that a step after a host window has no MTP drafts to verify.
use std::sync::Arc;

use crate::arch::{ArchSpec, WindowLimits};
use crate::backend::{Backend, SPK_MTP_MAX_BATCH};
use crate::ids::TokenId;

/// Drafts for the windows of one request at a time.
pub trait HostDrafter: Send {
    /// A new request: forgets the last one and takes its prompt.
    fn begin(&mut self, prompt: &[TokenId]);
    /// Tokens the request emitted, in order: the first token, then each step's.
    fn extend(&mut self, emitted: &[TokenId]);
    /// Up to `out.len()` drafts for the tokens after the last one given; returns how many were
    /// written. With none, the step's window is the MTP drafter's (its drafts at hand), or row 0.
    /// A proposal takes the step from the MTP drafter, so beside it a drafter should propose only
    /// what beats an MTP step (docs/V2_LOOKUP_ACCEPTANCE.md).
    fn propose(&mut self, out: &mut [TokenId]) -> usize;
    /// What verification made of the last proposal, whose `drafted` drafts all ran: the leading
    /// `accepted` were the tokens sampled for their rows, and `refused` tells whether the next one
    /// was tested and refused (it was not when the window ended, or a stop token ended the step,
    /// before it).
    fn observe(&mut self, drafted: usize, accepted: usize, refused: bool);
    /// [`propose`](Self::propose) with what the step does if nothing is proposed: `mtp` is the MTP
    /// drafter's window, `None` for a request that runs without the MTP drafter. This is what the
    /// engine calls.
    fn propose_beside(&mut self, mtp: Option<MtpWindow<'_>>, out: &mut [TokenId]) -> usize {
        let _ = mtp;
        self.propose(out)
    }
    /// How many drafts, at most `most`, the MTP drafter makes in the program that emits the first
    /// token, or in a step without host drafts, for the step after it. 0 only keeps its KV rows.
    fn mtp_drafts(&mut self, most: u8) -> u8 {
        most
    }
    /// Behind a step of host drafts, after [`observe`](Self::observe) and with its tokens given
    /// ([`extend`](Self::extend)): how many drafts, at most `most`, the MTP drafter makes for the
    /// next step, in a program of its own. 0 makes none: a next step without a proposal then
    /// emits one token.
    fn mtp_on_demand(&mut self, most: u8) -> u8 {
        let _ = most;
        0
    }
    /// What verification made of a window of `drafted` MTP drafts, as [`observe`](Self::observe)
    /// says it of the host's; before the step's tokens are given.
    fn observe_mtp(&mut self, drafted: usize, accepted: usize, refused: bool) {
        let _ = (drafted, accepted, refused);
    }
}

/// The MTP drafter's side of a step the host may take from it ([`HostDrafter::propose_beside`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpWindow<'a> {
    /// The drafts the step verifies when the host proposes none: those the last program left,
    /// within the request's K, its tokens left and its room. Empty when there are none.
    pub drafts: &'a [TokenId],
    /// The most drafts the MTP drafter would make in that step for the next one.
    pub most: u8,
}

/// Builds the host drafters of an engine (`Engine::open_with_drafter`).
pub type HostDrafterFactory = Arc<dyn Fn() -> Box<dyn HostDrafter> + Send + Sync>;

/// Host drafts (`EngineConfig::host_drafts`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostDraftConfig {
    /// The most host drafts a window holds, 1 ..= 7. The architecture's windows
    /// (`ArchSpec::max_window_k`), the rows the backend computes exactly
    /// (`Backend::max_window_rows`: 3 drafts on the CUDA kernels) and the request's K bound it as
    /// well.
    pub max_k: u8,
}

impl Default for HostDraftConfig {
    fn default() -> Self {
        HostDraftConfig { max_k: WindowLimits::MAX_ROWS as u8 - 1 }
    }
}

impl HostDraftConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_k == 0 || self.max_k as u32 >= WindowLimits::MAX_ROWS {
            return Err(format!("host_drafts.max_k must be in 1..={}", WindowLimits::MAX_ROWS - 1));
        }
        Ok(())
    }
}

/// The largest K of a step on `backend`, for the windows of the MTP drafter and for the host's:
/// the architecture's and, for the host's, `host_max_k` (`None` without a host drafter), within
/// the rows the backend's window kernels compute exactly ([`Backend::max_window_rows`]). Both are
/// 0 on a backend whose kernels cannot verify drafts (`DeviceCaps::mtp_drafter`).
pub(super) fn window_ks(spec: &ArchSpec, backend: &dyn Backend, host_max_k: Option<u8>) -> (u8, u8) {
    if !backend.caps().mtp_drafter {
        return (0, 0);
    }
    let exact = backend.max_window_rows().saturating_sub(1).min(u8::MAX as u32) as u8;
    (spec.max_k.min(exact), host_max_k.map_or(0, |k| k.min(spec.max_window_k).min(exact)))
}

/// K of a host window in a batch of `batch` decoding slots: the windows of a batch share the
/// [`WindowLimits::MAX_ROWS`] rows of a launch, so B = 2 leaves K ≤ 3, and past
/// `SPK_MTP_MAX_BATCH` the batch fills the step with useful rows and windows stay at row 0 (the
/// MTP drafter's policy, `batch::mtp_k_for_batch`).
pub fn host_k_for_batch(k: u8, batch: u32) -> u8 {
    match batch {
        0 | 1 => k,
        b if b <= SPK_MTP_MAX_BATCH => k.min((WindowLimits::MAX_ROWS / b - 1) as u8),
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_batch_shares_the_rows_of_a_launch() {
        assert_eq!(host_k_for_batch(7, 1), 7);
        assert_eq!(host_k_for_batch(7, 2), 3);
        assert_eq!(host_k_for_batch(2, 2), 2);
        assert_eq!(host_k_for_batch(7, 3), 0);
        assert_eq!(host_k_for_batch(5, 0), 5, "a lone request's first window");
    }

    #[test]
    fn host_drafts_fit_the_step_control_block() {
        assert_eq!(HostDraftConfig::default().max_k, 7);
        assert!(HostDraftConfig { max_k: 8 }.validate().is_err());
        assert!(HostDraftConfig { max_k: 0 }.validate().is_err());
        assert!(HostDraftConfig { max_k: 1 }.validate().is_ok());
    }
}
