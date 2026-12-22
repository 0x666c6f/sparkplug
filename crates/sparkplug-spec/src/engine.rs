//! The drafters of this crate as the engine's host drafters (feature `engine`):
//! `Engine::open_with_drafter` takes a [`factory`] of one, and the engine fills windows of up to
//! `EngineConfig::host_drafts.max_k` drafts from it (docs/V2_SPEC_TREE.md §7.1, §7.4).
use std::sync::Arc;

use sparkplug_core::engine::{HostDrafter, HostDrafterFactory, MtpWindow, Predicted};

use crate::drafter::LookupDrafter;
use crate::hybrid::{HybridDrafter, MtpDrafts, MAX_WINDOW_DRAFTS};
use crate::TokenId;

// The hybrid drafter's deepest window is the engine's.
const _: () = assert!(MAX_WINDOW_DRAFTS + 1 == sparkplug_core::arch::WindowLimits::MAX_ROWS as usize);

impl HostDrafter for LookupDrafter {
    fn begin(&mut self, prompt: &[TokenId]) {
        LookupDrafter::begin(self, prompt);
    }

    fn predict(&mut self, prediction: &[TokenId]) {
        LookupDrafter::predict(self, prediction);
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

    fn predict(&mut self, prediction: &[TokenId]) {
        HybridDrafter::predict(self, prediction);
    }

    fn predicted(&self) -> Predicted {
        let came = self.copies().trace().predicted();
        Predicted { accepted: came.accepted as u32, rejected: came.rejected as u32 }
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

    /// Unless the window is joined from several chains.
    fn chances(&mut self, out: &mut [f32]) -> bool {
        let chain = self.proposal();
        let mut path = 1.0;
        for (chance, given) in out.iter_mut().zip(&chain.given[..chain.drafts]) {
            path *= given;
            *chance = path as f32;
        }
        chain.drafts == out.len()
    }

    fn from_prediction(&self) -> bool {
        self.proposal().predicted
    }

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hybrid::{HybridConfig, StepCosts};
    use crate::lookup::LookupConfig;
    use crate::projection::{Head, StepModel};
    use crate::shape::Shape;

    #[test]
    fn a_joined_window_holds_the_mtp_drafts_the_engine_hands_over() {
        // At the prices of the step model. By the line a third draft pays behind no match this short, and
        // behind a longer one the copy needs no MTP drafts to be worth the step.
        let costs = StepCosts::of(&StepModel::REFERENCE, Head::Screen);
        let propose = |shape, mtp: &[TokenId]| {
            let lookup = LookupConfig { capacity: 1 << 12, ..Default::default() };
            let mut d = HybridDrafter::new(HybridConfig { lookup, shape, costs, ..Default::default() }).unwrap();
            HostDrafter::begin(&mut d, &[7, 8, 9, 10, 11, 12, 13, 14, 15, 1, 2, 7, 8]);
            let mut out = [0; MAX_WINDOW_DRAFTS];
            let n = d.propose_beside(Some(MtpWindow { drafts: mtp, most: 2 }), &mut out);
            (d, out[..n].to_vec())
        };
        // Behind a match of two tokens lookup drafts are not worth the step of two MTP drafts.
        assert_eq!(propose(Shape::Chain, &[9, 10]).1, []);
        assert_eq!(propose(Shape::Joined, &[30, 31]).1, []);
        // Where these say the same they are, and the window goes on where the MTP drafts end.
        let (mut d, window) = propose(Shape::Joined, &[9, 10]);
        assert!(window.len() > 2 && [9, 10, 11, 12, 13, 14, 15].starts_with(&window), "{window:?}");
        // What became of the MTP drafts in it is seen from the tokens, once.
        let acceptance = |d: &HybridDrafter| [0, 1].map(|i| d.mtp_acceptance(i));
        let before = acceptance(&d);
        HostDrafter::observe(&mut d, window.len(), 2, true);
        assert_eq!(acceptance(&d), before);
        HostDrafter::extend(&mut d, &[9, 50]);
        assert!(acceptance(&d)[0] > before[0] && acceptance(&d)[1] < before[1]);
    }
}
