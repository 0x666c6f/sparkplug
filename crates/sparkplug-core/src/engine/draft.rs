//! Drafts the host proposes for a request's windows (docs/V2_SPEC_TREE.md §7.1): the lookup drafter of
//! `sparkplug-spec`, or any other program over the request's tokens.
//!
//! A host window is a window like the MTP drafter's — the request's last token and up to K drafts
//! behind it in `SpkStepCtl::window_ids` — that the host wrote. The commit is that of any window:
//! verification keeps a draft only if it is the token sampled for its row, so a host drafter changes how
//! many tokens a step emits and never which.
//!
//! The engine builds one drafter for every request that can be active, once, and lends one to each request
//! it admits: [`HostDrafter::begin`] with its prompt, [`HostDrafter::extend`] with every token it emits,
//! [`HostDrafter::proposals`] for each step, and [`HostDrafter::observe`] after a step that ran one of
//! them. The step that emits the first token has no drafts, and nobody is asked for any, unless the request
//! says what it expects to answer ([`HostDrafter::predict`]). The calls take and fill borrowed slices: with
//! a drafter that allocates nothing in them, nothing is allocated between two launches.
//!
//! **A drafter proposes, the engine decides** (`window`, `batch`). A draft takes a row in the window of
//! every slot of a program, and a window that holds host drafts holds no others. So whether a proposal runs,
//! how deep, and what the MTP drafter makes behind it hangs on what the other slots have and on what the
//! rows cost; a drafter knows neither. What it does know is how likely its drafts are right, and it says so
//! ([`Proposal::given`]). It hears of the drafts that ran; the tokens tell it of the others.
use std::sync::Arc;

use super::k::{Chances, MAX_DRAFTS};
use crate::arch::ArchSpec;
use crate::backend::Backend;
use crate::ids::TokenId;

/// The most proposals of a drafter for one window.
pub const MAX_PROPOSALS: usize = 2;

/// Drafts for the tokens after the last one, one behind the other.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Proposal {
    pub tokens: [TokenId; MAX_DRAFTS],
    /// How many of them there are.
    pub drafts: usize,
    /// How likely each of them is right if the ones before it are. `None` if the drafter cannot tell: then the
    /// engine goes by how often its drafts for the request were right so far.
    pub given: Option<Chances>,
    /// They are copied from the request's prediction: for the counters.
    pub predicted: bool,
}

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
    fn propose(&mut self, out: &mut [TokenId]) -> usize;
    /// All there is for the next window, one proposal beside the other, each of up to `most` drafts; returns
    /// how many there are. Of these and the MTP drafts the engine runs whichever is expected to emit the most.
    /// It asks once for every step, and calls nothing but this. The default is the one of
    /// [`propose`](Self::propose), from a drafter that cannot tell how likely it is right.
    fn proposals(&mut self, most: usize, out: &mut [Proposal; MAX_PROPOSALS]) -> usize {
        out[0] = Proposal::default();
        out[0].drafts = self.propose(&mut out[0].tokens[..most]).min(most);
        (out[0].drafts > 0) as usize
    }
    /// What verification made of a proposal whose first `drafted` drafts ran: the leading
    /// `accepted` were the tokens sampled for their rows, and `refused` tells whether the next one was
    /// tested and refused (it was not if the window ended, or a stop token ended the step, before it).
    fn observe(&mut self, drafted: usize, accepted: usize, refused: bool);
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
