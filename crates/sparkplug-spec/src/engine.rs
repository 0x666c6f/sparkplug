//! The drafters of this crate as the engine's host drafters (feature `engine`):
//! `Engine::open_with_drafter` takes a [`factory`] of one, and the engine fills windows of up to
//! `EngineConfig::host_drafts.max_k` drafts from it (docs/V2_SPEC_TREE.md §7.1, §7.4).
use std::sync::Arc;

use sparkplug_core::engine::{HostDrafter, HostDrafterFactory, MtpWindow};

use crate::drafter::LookupDrafter;
use crate::hybrid::{HybridDrafter, MtpDrafts, MAX_WINDOW_DRAFTS};
use crate::TokenId;

// The hybrid drafter's deepest window is the engine's.
const _: () = assert!(MAX_WINDOW_DRAFTS + 1 == sparkplug_core::arch::WindowLimits::MAX_ROWS as usize);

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

impl HostDrafter for HybridDrafter {
    fn begin(&mut self, prompt: &[TokenId]) {
        HybridDrafter::begin(self, prompt);
    }

    fn extend(&mut self, emitted: &[TokenId]) {
        HybridDrafter::extend(self, emitted);
    }

    fn propose(&mut self, out: &mut [TokenId]) -> usize {
        HybridDrafter::propose(self, None, out)
    }

    fn propose_beside(&mut self, mtp: Option<MtpWindow<'_>>, out: &mut [TokenId]) -> usize {
        HybridDrafter::propose_chain(self, mtp.map(|m| MtpDrafts { tokens: m.drafts, most: m.most as usize }), out)
    }

    /// Nothing: [`HybridDrafter::extend`] compares the drafts with the tokens emitted, those of
    /// steps that did not run them included, and the MTP drafts of a window that held some.
    fn observe(&mut self, _drafted: usize, _accepted: usize, _refused: bool) {}

    fn mtp_drafts(&mut self, most: u8) -> u8 {
        HybridDrafter::mtp_drafts(self, most as usize) as u8
    }

    fn mtp_on_demand(&mut self, most: u8) -> u8 {
        HybridDrafter::mtp_on_demand(self, most as usize) as u8
    }

    fn observe_mtp(&mut self, _drafted: usize, accepted: usize, refused: bool) {
        HybridDrafter::observe_mtp(self, accepted, refused);
    }
}

/// Builds copies of `proto` for the engine, one per request it can hold active: an index each,
/// of `proto`'s size, with its policy and calibration.
///
/// [`HybridDrafter`] is the one to run beside the MTP drafter. A [`LookupDrafter`] proposal takes
/// its step from the MTP drafter too, but knows nothing of it: for requests that speculate with
/// both it should be [`LookupDrafter::economic_over`] the MTP drafter's rate, because on new code
/// and prose, drafting whenever there is a match runs below the MTP drafter alone
/// (docs/V2_LOOKUP_ACCEPTANCE.md).
pub fn factory<D: HostDrafter + Clone + Sync + 'static>(proto: D) -> HostDrafterFactory {
    Arc::new(move || Box::new(proto.clone()))
}
