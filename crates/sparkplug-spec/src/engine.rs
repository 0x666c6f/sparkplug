//! The drafters of this crate as the engine's host drafters (feature `engine`):
//! `Engine::open_with_drafter` takes a [`factory`] of one, and the engine fills windows of up to
//! `EngineConfig::host_drafts.max_k` drafts from it (docs/V2_SPEC_TREE.md §7.1, §7.4). [`step_costs`] reads
//! what the engine picks the depth of its windows by from a file.
use std::sync::Arc;

use sparkplug_core::engine::{HostDrafter, HostDrafterFactory, Predicted, Proposal, ShapeCosts, StepCosts, TimedStep, MAX_PROPOSALS};

use crate::drafter::LookupDrafter;
use crate::hybrid::{HybridDrafter, MAX_WINDOW_DRAFTS};
use crate::json::Json;
use crate::offer::MAX_CHAINS;
use crate::TokenId;

// The hybrid drafter's deepest window is the engine's, which takes every chain that it can offer.
const _: () = assert!(MAX_WINDOW_DRAFTS + 1 == sparkplug_core::arch::WindowLimits::MAX_ROWS as usize && MAX_CHAINS <= MAX_PROPOSALS);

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

    /// Every chain that the text offers, and how likely each of its drafts is right. Which of them run, and
    /// how many, is the engine's to say, who knows what the rows of a program cost at the moment: the drafter's own
    /// prices ([`HybridConfig::costs`](crate::HybridConfig::costs)) are for whoever asks it for windows.
    fn proposals(&mut self, most: usize, out: &mut [Proposal; MAX_PROPOSALS]) -> usize {
        let chains = self.offer();
        for (p, c) in out.iter_mut().zip(chains) {
            *p = Proposal { tokens: c.tokens, drafts: c.drafts.min(most), given: Some(c.given.map(|given| given as f32)), predicted: c.predicted };
        }
        chains.len()
    }

    /// Nothing: [`HybridDrafter::extend`] compares every chain that was on offer with the tokens emitted, the
    /// drafts that did not run included.
    fn observe(&mut self, _drafted: usize, _accepted: usize, _refused: bool) {}
}

/// Builds copies of `proto` for the engine, one per request it can hold active: an index each,
/// of `proto`'s size, with its policy and calibration.
///
/// [`HybridDrafter`] is the one to run beside the MTP drafter: it says of each draft how likely it is right,
/// so that the engine can tell which of the two has more to offer for the next window. A [`LookupDrafter`]
/// cannot say, and is taken to be right as often as copies are on average and as its drafts were for the request
/// so far, although a match of two tokens in new prose is right far less often than one of twenty in a
/// quotation (docs/V2_LOOKUP_ACCEPTANCE.md).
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
    let list = |name: &str| file.get(name).map(|l| l.array().ok_or_else(|| format!("{name:?} is not a list"))).transpose();
    let steps = list("steps")?.ok_or("it has no \"steps\"")?;
    let shapes = steps.iter().enumerate().map(shape).collect::<Result<Vec<_>, String>>()?;
    let measured = list("measured")?.unwrap_or_default();
    let measured = measured.iter().enumerate().map(timed).collect::<Result<Vec<_>, String>>()?;
    StepCosts::of(&shapes, &measured)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hybrid::HybridConfig;
    use crate::lookup::LookupConfig;
    use sparkplug_core::arch::Drafter;
    use sparkplug_core::engine::CostLine;

    #[test]
    fn the_engine_gets_every_chain_on_offer_and_how_sure_the_drafter_is_of_it() {
        let lookup = LookupConfig { capacity: 1 << 12, ..Default::default() };
        let mut d = HybridDrafter::new(HybridConfig { lookup, ..Default::default() }).unwrap();
        let mut out = [Proposal::default(); MAX_PROPOSALS];
        HostDrafter::begin(&mut d, &[7, 8, 9]);
        assert_eq!(d.proposals(7, &mut out), 0, "nothing comes again");
        // A copy that went on is surer than one that has just begun, and no price keeps it back.
        HostDrafter::extend(&mut d, &[10, 11, 12, 13, 14, 15, 1, 2, 7, 8]);
        assert_eq!((d.proposals(7, &mut out), out[0].drafts, out[0].tokens), (1, 7, [9, 10, 11, 12, 13, 14, 15]));
        let begun = out[0].given.unwrap();
        HostDrafter::extend(&mut d, &[9, 10, 11]);
        assert_eq!((d.proposals(3, &mut out), out[0].drafts, &out[0].tokens[..3]), (1, 3, &[12, 13, 14][..]), "within the room there is");
        assert!(out[0].given.unwrap()[0] > begun[0] && !out[0].predicted);
        // It learns from the tokens, whatever ran of the drafts.
        let before = d.copies().acceptance().clone();
        HostDrafter::observe(&mut d, 3, 3, false);
        assert_eq!(d.copies().acceptance(), &before);
        HostDrafter::extend(&mut d, &[12, 13]);
        assert_ne!(d.copies().acceptance(), &before);
        // What the request said it would answer says so.
        HostDrafter::predict(&mut d, &[40, 41, 42]);
        let n = d.proposals(7, &mut out);
        assert!(out[..n].iter().any(|p| p.predicted && p.drafts >= 3 && p.tokens[..3] == [40, 41, 42]), "{:?}", &out[..n]);
        HostDrafter::extend(&mut d, &[40, 41]);
        assert_eq!(HostDrafter::predicted(&d), Predicted { accepted: 2, rejected: 1 });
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
        // A list that is none is not one that is missing: only the steps that were timed can be.
        assert_eq!(refused(r#""steps": ["#, r#""steps": {}, "stops": ["#), "\"steps\" is not a list");
        for none in ["3", "null", r#"{"streams": 1, "window": 3, "drafts": 2, "ms": 17.94}"#] {
            assert_eq!(refused(r#""measured": []"#, &format!(r#""measured": {none}"#)), "\"measured\" is not a list", "{none}");
        }
        assert!(step_costs(&file(|l| l.replacen(r#""measured""#, r#""timed""#, 1))) == step_costs(&file(|l| l)));
        assert!(step_costs("{").unwrap_err().starts_with("byte 1: expected"));
    }
}
