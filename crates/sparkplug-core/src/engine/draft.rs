//! Drafts the host proposes for a request's windows (docs/V2_SPEC_TREE.md §7.1): the lookup drafter of
//! `sparkplug-spec`, or any other program over the request's tokens.
//!
//! A host window is a window like the MTP drafter's — the request's last token and up to K drafts
//! behind it in `SpkStepCtl::window_ids` — that the host wrote. The commit is that of any window:
//! verification keeps a draft only if it is the token sampled for its row, so a host drafter changes how
//! many tokens a step emits and never which.
//!
//! The engine builds one drafter for every request that can be active, once, and lends one to each
//! request it admits: [`HostDrafter::begin`] with its prompt, [`HostDrafter::extend`] with every token it
//! emits, [`HostDrafter::propose_beside`] before each step, and [`HostDrafter::observe`] after a step that
//! ran the proposal. The step that emits the first token has no drafts, and nobody is asked for any, unless
//! the request says what it expects to answer ([`HostDrafter::predict`]). The calls take and fill borrowed
//! slices: with a drafter that allocates nothing in them, nothing is allocated between two launches.
//!
//! **In a program over several slots.** A draft has a row in the window of every slot, so the engine runs
//! as many of a proposal's drafts as pay there (`k`), and that can be none. What the drafter hears of is
//! what ran; the tokens tell it of the others. If it knows how likely its drafts are right it says so
//! ([`HostDrafter::chances`]).
//!
//! **Beside the MTP drafter.** For a request that runs both, the host drafter is the one that sees the
//! text, so the engine also asks it how deep the MTP drafter should draft ([`HostDrafter::mtp_drafts`]),
//! whether it should make up drafts behind a step of host drafts, which made none
//! ([`HostDrafter::mtp_on_demand`]), and tells it what came of them ([`HostDrafter::observe_mtp`]). The
//! defaults leave the MTP drafter as it runs alone, except that a step after a host window has no MTP
//! drafts to verify, unless other slots of the program had some made.
use std::sync::Arc;

use super::k::MAX_DRAFTS;
use crate::arch::ArchSpec;
use crate::backend::Backend;
use crate::ids::TokenId;

/// What came of the tokens of a request's prediction: the answer said them too, or it did not.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Predicted {
    pub accepted: u32,
    pub rejected: u32,
}

/// Drafts for the windows of one request at a time.
pub trait HostDrafter: Send {
    /// A new request: forgets the last one and takes its prompt.
    fn begin(&mut self, prompt: &[TokenId]);
    /// The answer that a request expects behind the tokens given so far (`GenerateRequest::prediction`),
    /// after [`begin`](Self::begin) if it has one. A drafter that copies from what came before takes it like
    /// that; one that has no use for it leaves it out, as here.
    fn predict(&mut self, prediction: &[TokenId]) {
        let _ = prediction;
    }
    /// What came of that prediction so far, for the request's usage. Nothing from a drafter that does not
    /// count it.
    fn predicted(&self) -> Predicted {
        Predicted::default()
    }
    /// Tokens the request emitted, in order: each step's, the first token's among them.
    fn extend(&mut self, emitted: &[TokenId]);
    /// Up to `out.len()` drafts for the tokens after the last one given; returns how many were written.
    /// With none, the step's window is the MTP drafter's (its drafts at hand), or one row. A proposal
    /// takes the step from the MTP drafter, so beside it a drafter should propose only what beats an
    /// MTP step (docs/V2_LOOKUP_ACCEPTANCE.md).
    fn propose(&mut self, out: &mut [TokenId]) -> usize;
    /// What verification made of the last proposal, whose first `drafted` drafts ran: the leading
    /// `accepted` were the tokens sampled for their rows, and `refused` tells whether the next one was
    /// tested and refused (it was not if the window ended, or a stop token ended the step, before it).
    fn observe(&mut self, drafted: usize, accepted: usize, refused: bool);
    /// [`propose`](Self::propose) with what the step does if nothing is proposed: `mtp` is the MTP
    /// drafter's window, `None` for a request that runs without the MTP drafter. This is what the engine
    /// calls.
    fn propose_beside(&mut self, mtp: Option<MtpWindow<'_>>, out: &mut [TokenId]) -> usize {
        let _ = mtp;
        self.propose(out)
    }
    /// How likely the drafts of the last proposal are right: the first, the first two, and so on, into
    /// `out`, which is as long as the proposal. False if the drafter cannot tell: then the engine goes by
    /// how often its drafts for the request were right so far.
    fn chances(&mut self, out: &mut [f32]) -> bool {
        let _ = out;
        false
    }
    /// Whether the last proposal is copied from the request's prediction: for the counters.
    fn from_prediction(&self) -> bool {
        false
    }
    /// How many drafts, at most `most`, the MTP drafter makes in the step that emits the first token, or
    /// in one the drafter proposed nothing for, for the step after it. 0 only keeps its KV rows. A
    /// program over several slots may make more, for another one.
    fn mtp_drafts(&mut self, most: u8) -> u8 {
        most
    }
    /// Behind a step of host drafts, after [`observe`](Self::observe) and with its tokens given
    /// ([`extend`](Self::extend)): how many drafts, at most `most`, the MTP drafter makes for the next
    /// step, in a program of its own. 0 makes none: a next step without a proposal then emits one token.
    fn mtp_on_demand(&mut self, most: u8) -> u8 {
        let _ = most;
        0
    }
    /// What verification made of a window of `drafted` MTP drafts, as [`observe`](Self::observe) says it
    /// of the host's; before the step's tokens are given.
    fn observe_mtp(&mut self, drafted: usize, accepted: usize, refused: bool) {
        let _ = (drafted, accepted, refused);
    }
}

/// The MTP drafter's side of a step the host may take from it ([`HostDrafter::propose_beside`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpWindow<'a> {
    /// The drafts the step can verify if the host proposes none: those the last program left, within the
    /// request's K, its tokens left and its room. Empty when there are none.
    pub drafts: &'a [TokenId],
    /// The most drafts the MTP drafter would make in that step for the next one.
    pub most: u8,
}

/// Builds the host drafters of an engine (`Engine::open_with_drafter`).
pub type HostDrafterFactory = Arc<dyn Fn() -> Box<dyn HostDrafter> + Send + Sync>;

/// Drafts the host writes (`EngineConfig::host_drafts`): a [`HostDrafter`]'s, and the tokens a
/// [`Constraint`](super::Constraint) forces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostDraftConfig {
    /// The most of them a window holds, 1 ..= 7. The architecture's windows
    /// ([`ArchSpec::max_window_k`]), the rows the backend computes exactly ([`Backend::max_window_rows`])
    /// and the request's K bound it as well.
    pub max_k: u8,
}

impl Default for HostDraftConfig {
    fn default() -> Self {
        HostDraftConfig { max_k: MAX_DRAFTS as u8 }
    }
}

impl HostDraftConfig {
    pub fn validate(&self) -> Result<(), String> {
        if (1..=MAX_DRAFTS as u8).contains(&self.max_k) {
            Ok(())
        } else {
            Err(format!("host_drafts.max_k must be in 1..={MAX_DRAFTS}"))
        }
    }
}

/// The largest K of a step on `backend`, for windows of the MTP drafter and for the host's: the
/// architecture's, and `host_max_k` within its windows; both within the rows the kernels compute as they
/// do one alone, and 0 on a backend whose kernels cannot verify drafts
/// (`DeviceCaps::mtp_drafter`).
pub(super) fn window_ks(spec: &ArchSpec, backend: &dyn Backend, host_max_k: u8) -> (u8, u8) {
    if !backend.caps().mtp_drafter {
        return (0, 0);
    }
    let exact = backend.max_window_rows().saturating_sub(1).min(MAX_DRAFTS as u32) as u8;
    (spec.max_k.min(exact), host_max_k.min(spec.max_window_k).min(exact))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_drafts_fit_the_step_control_block() {
        assert_eq!(HostDraftConfig::default().max_k, 7);
        assert!([0, 8].iter().all(|&max_k| HostDraftConfig { max_k }.validate().is_err()));
        assert!([1, 7].iter().all(|&max_k| HostDraftConfig { max_k }.validate().is_ok()));
    }
}
