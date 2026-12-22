//! The drafters of this crate as the engine's host drafters (feature `engine`):
//! `Engine::open_with_drafter` takes a [`factory`] of one, and the engine fills windows of up to
//! `EngineConfig::host_drafts.max_k` drafts from it (docs/V2_SPEC_TREE.md §7.1, §7.4). [`step_costs`] reads
//! what the engine picks the depth of its windows by from a file.
use std::sync::Arc;

use sparkplug_core::engine::{HostDrafter, HostDrafterFactory, MtpWindow, Predicted, ShapeCosts, StepCosts, TimedStep};

use crate::drafter::LookupDrafter;
use crate::hybrid::{HybridDrafter, MtpDrafts, MAX_WINDOW_DRAFTS};
use crate::json::Json;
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

/// The table in a file of `tools/step_sim --json`: the steps the model of the device has (`steps`), and in
/// place of its times those that were `measured`, as far as there are any (ADR-003).
pub fn step_costs(file: &str) -> Result<StepCosts, String> {
    const FORMAT: &str = "sparkplug-step-costs/1";
    let file = Json::parse(file).map_err(|e| e.to_string())?;
    let said = |name: &str| file.get(name).and_then(Json::str).unwrap_or("nothing");
    if (said("format"), said("unit")) != (FORMAT, "ms") {
        return Err(format!(
            "not a table of step costs: its format has to be {FORMAT:?} and its unit \"ms\", and they are {:?} and {:?}",
            said("format"),
            said("unit")
        ));
    }
    // `at`: the entry of the list `list` that lacks it.
    let ms = |of: &Json, name: &str, list: &str, at: usize| {
        of.get(name).and_then(Json::number).ok_or_else(|| format!("{name:?} is not a number in entry {at} of {list:?}"))
    };
    let count = |of: &Json, name: &str, list: &str, at: usize| {
        let n = of.get(name).and_then(Json::number).filter(|n| n.fract() == 0.0 && (0.0..1e6).contains(n));
        n.map(|n| n as usize).ok_or_else(|| format!("{name:?} is not a count in entry {at} of {list:?}"))
    };
    let shape = |(at, s): (usize, &Json)| {
        let draft = s.get("draft").and_then(Json::array).and_then(|d| d.iter().map(Json::number).collect());
        Ok(ShapeCosts {
            slots: count(s, "streams", "steps", at)?,
            window: count(s, "window", "steps", at)?,
            off: ms(s, "off", "steps", at)?,
            track: ms(s, "track", "steps", at)?,
            draft: draft.ok_or_else(|| format!("\"draft\" is not a list of ms in entry {at} of \"steps\""))?,
        })
    };
    let timed = |(at, m): (usize, &Json)| {
        let count = |name| count(m, name, "measured", at);
        Ok(TimedStep { slots: count("streams")?, window: count("window")?, drafts: count("drafts")?, ms: ms(m, "ms", "measured", at)? })
    };
    let steps = file.get("steps").and_then(Json::array).ok_or("it has no \"steps\"")?;
    let shapes = steps.iter().enumerate().map(shape).collect::<Result<Vec<_>, String>>()?;
    let measured = file.get("measured").and_then(Json::array).unwrap_or_default();
    let measured = measured.iter().enumerate().map(timed).collect::<Result<Vec<_>, String>>()?;
    StepCosts::of(&shapes, &measured)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hybrid::{self, HybridConfig};
    use crate::lookup::LookupConfig;
    use crate::projection::{Head, StepModel};
    use crate::shape::Shape;
    use sparkplug_core::arch::Drafter;
    use sparkplug_core::engine::CostLine;

    #[test]
    fn a_joined_window_holds_the_mtp_drafts_the_engine_hands_over() {
        // At the prices of the step model. By the line a third draft pays behind no match this short, and
        // behind a longer one the copy needs no MTP drafts to be worth the step.
        let costs = hybrid::StepCosts::of(&StepModel::REFERENCE, Head::Screen);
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

    /// A file as `tools/step_sim --json` writes it, of steps that take what the line of ADR-003 has for them.
    /// `change` has the word on every line of it.
    fn file(change: impl Fn(String) -> String) -> String {
        let ms = |slots, window, drafter| CostLine::default().program_ms(slots, window, drafter);
        let step = |(slots, window): (usize, usize)| {
            let draft: Vec<String> = (1..=2).map(|n| ms(slots, window, Drafter::Draft(n)).to_string()).collect();
            let (off, track) = (ms(slots, window, Drafter::Off), ms(slots, window, Drafter::Track));
            format!(r#"{{"streams": {slots}, "window": {window}, "rows": 9, "off": {off}, "track": {track}, "draft": [{}]}}"#, draft.join(", "))
        };
        let steps: Vec<String> = (1..=8).flat_map(|slots| (1..=8.min(24 / slots)).map(move |window| (slots, window))).map(step).collect();
        let head = [r#"{"format": "sparkplug-step-costs/1", "unit": "ms", "kind": "[ESTIMATE]","#, r#""measured": [],"#, r#""steps": ["#];
        let lines = head.map(String::from).into_iter().chain([steps.join(",\n"), "]}".into()]);
        lines.map(change).collect::<Vec<_>>().join("\n")
    }

    #[test]
    fn step_costs_come_from_a_file_of_the_step_model() {
        let (table, line) = (step_costs(&file(|l| l)).unwrap(), CostLine::default());
        for (slots, window, drafter) in [(1, 8, Drafter::Track), (1, 3, Drafter::Draft(2)), (8, 2, Drafter::Draft(1)), (3, 8, Drafter::Off)] {
            assert_eq!(table.program_ms(slots, window, drafter), line.program_ms(slots, window, drafter));
        }
        // A step that was timed takes what it took.
        let timed = r#""measured": [{"streams": 1, "window": 3, "drafts": 2, "ms": 17.94, "load": "2–5", "source": "docs/PERF_LEDGER.md"}],"#;
        let table = step_costs(&file(|l| if l.starts_with(r#""measured""#) { timed.into() } else { l })).unwrap();
        assert!((table.program_ms(1, 3, Drafter::Draft(2)) - 17.94).abs() < 1e-9);
        // What is wrong with one it says.
        let refused = |old: &str, new: &str| step_costs(&file(|l| l.replacen(old, new, 1))).unwrap_err();
        assert!(refused("costs/1", "costs/2").contains("not a table of step costs"));
        assert!(refused(r#""unit": "ms""#, r#""unit": "us""#).contains(r#"and they are "sparkplug-step-costs/1" and "us""#));
        assert!(refused(r#""window": 1,"#, r#""window": 9,"#).contains("1 streams with windows of 9 rows"));
        assert_eq!(refused(r#""off": "#, r#""off": null, "of": "#), "\"off\" is not a number in entry 0 of \"steps\"");
        assert!(refused(r#""draft": ["#, r#""draft": [null, "#).contains("\"draft\" is not a list of ms"));
        assert!(refused(r#""measured": []"#, r#""measured": [{"streams": 1, "window": 1.5, "ms": 17}]"#).contains("\"window\" is not a count in entry 0"));
        assert!(refused(r#""steps""#, r#""stops""#).contains("it has no \"steps\""));
        assert!(step_costs("{").unwrap_err().starts_with("byte 1: expected"));
    }
}
