//! The lookup drafter as the engine's host drafter (feature `engine`): `Engine::open_with_drafter`
//! takes [`factory`], and the engine fills windows of up to `EngineConfig::host_drafts.max_k`
//! drafts from it (docs/V2_SPEC_TREE.md §7.1).
use std::sync::Arc;

use sparkplug_core::engine::{HostDrafter, HostDrafterFactory};

use crate::drafter::LookupDrafter;
use crate::TokenId;

impl HostDrafter for LookupDrafter {
    fn begin(&mut self, prompt: &[TokenId]) {
        LookupDrafter::begin(self, prompt);
    }

    fn extend(&mut self, emitted: &[TokenId]) {
        LookupDrafter::extend(self, emitted);
    }

    fn propose(&mut self, out: &mut [TokenId]) -> usize {
        LookupDrafter::propose(self, out)
    }

    fn observe(&mut self, _drafted: usize, accepted: usize, refused: bool) {
        LookupDrafter::observe(self, accepted, refused);
    }
}

/// Builds copies of `proto` for the engine, one per request it can hold active: an index each,
/// of `proto`'s size, with its policy and calibration.
///
/// A proposal takes its step from the MTP drafter, so for requests that also speculate with it
/// `proto` should be [`LookupDrafter::economic_over`] the MTP drafter's rate: on new code and
/// prose, drafting whenever there is a match runs below the MTP drafter alone
/// (docs/V2_LOOKUP_ACCEPTANCE.md).
pub fn factory(proto: LookupDrafter) -> HostDrafterFactory {
    Arc::new(move || Box::new(proto.clone()))
}
