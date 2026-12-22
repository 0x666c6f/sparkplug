//! How the steps of an engine get their drafts: the rule that picks K, what a step costs on this machine
//! (ADR-003), and who drafts: the model's MTP drafter alone, or beside it one on the host that copies on
//! where a text repeats itself (docs/V2_SPEC_TREE.md §7.4). None of it changes a token, only how many tokens
//! a step commits.
use clap::{Args, ValueEnum};
use serde_json::Value;
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::engine::{CostLine, EngineConfig, HostDraftConfig, HostDrafterFactory, KPolicy, ShapeCosts, StepCosts, TimedStep};
use sparkplug_spec::{HybridConfig, HybridDrafter};

use crate::fail::{Fail, Result};

/// `--k-policy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum KPolicyArg {
    /// A draft gets a row in a step where it is right more often than the row costs.
    Auto,
    /// Every step makes `--mtp-k` drafts a slot, or one over more than `--mtp-full-batch` slots.
    Fixed,
}

/// `--drafter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DrafterArg {
    /// The model's own MTP drafter.
    #[value(alias = "off")]
    Mtp,
    /// The MTP drafter, and the text itself: where a request repeats what it has seen, the host drafts how
    /// that went on.
    Hybrid,
}

/// `--step-costs`: the table, and the words it was given in, for a server that a command starts.
#[derive(Debug, Clone)]
pub struct StepCostsArg {
    given: String,
    costs: StepCosts,
}

impl StepCostsArg {
    fn parse(given: &str) -> std::result::Result<StepCostsArg, String> {
        let costs = if given.contains('=') { line_of(given)?.costs()? } else { table_of(given)? };
        Ok(StepCostsArg { given: given.into(), costs })
    }
}

/// The flags of `serve`, `run` and `bench` about drafts, besides `--mtp-k` and `--mtp-full-batch`.
#[derive(Debug, Clone, Args)]
pub struct DraftArgs {
    /// Who picks how many drafts a step verifies: `auto`, the engine for each step, up to `--mtp-k`; or
    /// `fixed`. A request that names its K has that one. Default: `auto` for `serve`, `fixed` for `run`
    /// and `bench`, which are there to compare. The tokens are the same either way.
    #[arg(long, env = "SPARKPLUG_K_POLICY", value_name = "WHO")]
    pub k_policy: Option<KPolicyArg>,
    /// What the steps take on this machine, for `--k-policy auto`: a JSON file of them, as `tools/step_sim
    /// --json` writes it, or a line through them in ms, any of `pass`, `row`, `batch`, `entry`, `draft` and
    /// `draft-entry` (ADR-003), as `row=1.6,pass=10.9`, where the others are a GB10's. Default: the steps of a
    /// GB10 with the stock artifact.
    #[arg(long, env = "SPARKPLUG_STEP_COSTS", value_name = "FILE|NAME=MS,…", value_parser = StepCostsArg::parse)]
    pub step_costs: Option<StepCostsArg>,
    /// Who drafts: `mtp`, the model's own drafter, or `hybrid`, beside it the text a request has seen so far:
    /// where it repeats itself, the host drafts how it went on. The tokens are the same either way.
    #[arg(long, alias = "host-drafter", env = "SPARKPLUG_DRAFTER", value_name = "WHO", default_value = "mtp")]
    pub drafter: DrafterArg,
    /// The most drafts of a window that the host writes: the host drafter's, and the text a response
    /// format leaves no choice about. Beyond 2, a slot's state ring has an entry more for each. Default: 7
    /// with `--drafter hybrid`, and as many as `--mtp-k`, but at least 2, with `mtp`.
    #[arg(long, env = "SPARKPLUG_HOST_DRAFTS", value_name = "N", value_parser = clap::value_parser!(u8).range(1..=7))]
    pub host_drafts: Option<u8>,
}

impl DraftArgs {
    /// Changes nothing: what a command without these flags has.
    #[cfg(test)]
    fn none() -> DraftArgs {
        DraftArgs { k_policy: None, step_costs: None, drafter: DrafterArg::Mtp, host_drafts: None }
    }

    fn host_max_k(&self) -> Option<u8> {
        self.host_drafts.or((self.drafter == DrafterArg::Hybrid).then_some(HostDraftConfig::default().max_k))
    }

    /// The windows the model's program is built for. A request may ask for those of version 1 whatever
    /// the flags say.
    pub fn window(&self, mtp_k: u8) -> Result<WindowLimits> {
        let k = mtp_k.max(self.host_max_k().unwrap_or(0));
        Ok(WindowLimits::for_k(k.max(WindowLimits::V1.max_k))?)
    }

    /// Writes the rule and the bound into `cfg`; `command` is the rule of a command that was given none.
    pub fn configure(&self, cfg: &mut EngineConfig, command: KPolicyArg) {
        cfg.k_policy = match self.k_policy.unwrap_or(command) {
            KPolicyArg::Auto => KPolicy::Priced(self.costs()),
            KPolicyArg::Fixed => KPolicy::Fixed,
        };
        if let Some(max_k) = self.host_max_k() {
            cfg.host_drafts = HostDraftConfig { max_k };
        }
    }

    fn costs(&self) -> StepCosts {
        self.step_costs.as_ref().map(|c| c.costs.clone()).unwrap_or_default()
    }

    /// What `Engine::open_with_drafter` builds the host drafters with, one for every active request.
    pub fn factory(&self) -> Result<Option<HostDrafterFactory>> {
        let max_drafts = self.host_max_k().unwrap_or(0) as usize;
        match self.drafter {
            DrafterArg::Mtp => Ok(None),
            DrafterArg::Hybrid => {
                let proto = HybridDrafter::new(HybridConfig { max_drafts, ..Default::default() }).map_err(|e| Fail::usage(format!("--drafter: {e}")))?;
                Ok(Some(sparkplug_spec::engine::factory(proto)))
            }
        }
    }

    /// The flags as `serve` takes them, for a server that a command starts.
    pub fn argv(&self) -> Vec<String> {
        let name = |v: Option<clap::builder::PossibleValue>| v.map(|p| p.get_name().to_string()).unwrap_or_default();
        let mut v = vec!["--drafter".into(), name(self.drafter.to_possible_value())];
        v.extend(self.k_policy.into_iter().flat_map(|p| ["--k-policy".into(), name(p.to_possible_value())]));
        v.extend(self.host_drafts.into_iter().flat_map(|n| ["--host-drafts".into(), n.to_string()]));
        v.extend(self.step_costs.iter().flat_map(|c| ["--step-costs".into(), c.given.clone()]));
        v
    }

    /// The flags that were given something else than a command has without them. `--k-policy` is not among
    /// them: with `--mtp-k` it says at which K a bench measures, and the gates have a rule for that
    /// (`bench::k::K::is_gated`).
    pub fn changed(&self) -> [(&'static str, bool); 3] {
        [
            ("--step-costs", self.step_costs.is_some()),
            ("--drafter", self.drafter != DrafterArg::Mtp),
            ("--host-drafts", self.host_drafts.is_some()),
        ]
    }
}

/// The K every step runs at, as reports and `/v1/models` state it; `None` where the engine picks it.
/// `mtp_k` is what the engine makes of `--mtp-k`.
pub fn stated_k(cfg: &EngineConfig, mtp_k: u8) -> Option<u8> {
    (mtp_k == 0 || cfg.k_policy == KPolicy::Fixed).then_some(mtp_k)
}

/// The numbers of a line by their names on the command line.
fn by_name(line: &mut CostLine) -> [(&'static str, &mut f64); 6] {
    let CostLine { pass_ms, row_ms, batch_ms, entry_ms, draft_ms, draft_entry_ms } = line;
    [("pass", pass_ms), ("row", row_ms), ("batch", batch_ms), ("entry", entry_ms), ("draft", draft_ms), ("draft-entry", draft_entry_ms)]
}

fn line_of(s: &str) -> std::result::Result<CostLine, String> {
    let mut line = CostLine::default();
    for part in s.split(',') {
        let (name, ms) = part.split_once('=').ok_or_else(|| format!("{part:?} is not NAME=MS"))?;
        let (name, ms) = (name.trim(), ms.trim());
        let (_, cost) = by_name(&mut line)
            .into_iter()
            .find(|c| c.0 == name)
            .ok_or_else(|| format!("{name:?} is none of pass, row, batch, entry, draft and draft-entry"))?;
        *cost = ms.parse().map_err(|_| format!("{ms:?} is not a number of ms"))?;
    }
    Ok(line)
}

fn table_of(path: &str) -> std::result::Result<StepCosts, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path:?}: {e}"))?;
    let file = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    table_in(&file).map_err(|e| format!("{path}: {e}"))
}

/// The table in a file of `tools/step_sim`: the steps the model of the device has (`steps`), and in place of
/// its times those that were `measured`, as far as there are any.
fn table_in(file: &Value) -> std::result::Result<StepCosts, String> {
    const FORMAT: &str = "sparkplug-step-costs/1";
    if file["format"] != FORMAT || file["unit"] != "ms" {
        return Err(format!("not a table of step costs: its format has to be {FORMAT:?} and its unit \"ms\", and they are {} and {}", file["format"], file["unit"]));
    }
    let ms = |of: &Value, name: &str| of[name].as_f64().ok_or_else(|| format!("{name:?} is not a number in {of}"));
    let count = |of: &Value, name: &str| of[name].as_u64().map(|n| n as usize).ok_or_else(|| format!("{name:?} is not a count in {of}"));
    let shape = |s: &Value| {
        let draft = s["draft"].as_array().and_then(|d| d.iter().map(Value::as_f64).collect()).ok_or_else(|| format!("\"draft\" is not a list of ms in {s}"))?;
        Ok(ShapeCosts { slots: count(s, "streams")?, window: count(s, "window")?, off: ms(s, "off")?, track: ms(s, "track")?, draft })
    };
    let timed = |m: &Value| Ok(TimedStep { slots: count(m, "streams")?, window: count(m, "window")?, drafts: count(m, "drafts")?, ms: ms(m, "ms")? });
    let steps = file["steps"].as_array().ok_or("it has no \"steps\"")?;
    let shapes = steps.iter().map(shape).collect::<std::result::Result<Vec<_>, String>>()?;
    let measured = file["measured"].as_array().into_iter().flatten().map(timed).collect::<std::result::Result<Vec<_>, String>>()?;
    StepCosts::of(&shapes, &measured)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use serde_json::json;
    use sparkplug_core::arch::Drafter;

    #[derive(Debug, Parser)]
    struct Command {
        #[command(flatten)]
        drafts: DraftArgs,
    }

    fn given(args: &[&str]) -> std::result::Result<DraftArgs, clap::Error> {
        Command::try_parse_from(["serve"].iter().chain(args)).map(|c| c.drafts)
    }

    /// The engine's configuration for a command that has `--mtp-k 2`.
    fn configured(d: &DraftArgs, command: KPolicyArg) -> EngineConfig {
        let mut cfg = EngineConfig { default_k: 2, ..Default::default() };
        d.configure(&mut cfg, command);
        cfg.host_drafts.validate().unwrap();
        cfg
    }

    #[test]
    fn without_a_flag_a_command_has_its_own_rule_and_version_1_s_windows() {
        let d = given(&[]).unwrap();
        assert_eq!(format!("{d:?}"), format!("{:?}", DraftArgs::none()));
        assert_eq!(configured(&d, KPolicyArg::Auto), EngineConfig { default_k: 2, ..Default::default() }, "what the engine does unless told");
        assert_eq!(configured(&d, KPolicyArg::Fixed).k_policy, KPolicy::Fixed);
        assert_eq!([0, 2, 5].map(|k| d.window(k).unwrap()), [WindowLimits::V1, WindowLimits::V1, WindowLimits::for_k(5).unwrap()]);
        assert!(d.factory().unwrap().is_none() && d.changed().iter().all(|c| !c.1));
    }

    #[test]
    fn the_hybrid_drafter_has_windows_of_eight_rows_unless_told() {
        let d = given(&["--drafter", "hybrid"]).unwrap();
        assert_eq!((d.window(2).unwrap(), configured(&d, KPolicyArg::Auto).host_drafts.max_k), (WindowLimits::for_k(7).unwrap(), 7));
        let mut drafter = d.factory().unwrap().expect("one for every active request")();
        // It goes on as the text did the last time.
        drafter.begin(&[5, 6, 7, 8, 9, 10, 11, 12, 13, 5, 6, 7]);
        let mut out = [0; 7];
        let n = drafter.propose(&mut out);
        assert!(n > 0 && [8, 9, 10, 11, 12, 13, 5].starts_with(&out[..n]), "{out:?}");
        let d = given(&["--drafter", "hybrid", "--host-drafts", "3"]).unwrap();
        assert_eq!((d.window(2).unwrap(), configured(&d, KPolicyArg::Auto).host_drafts.max_k), (WindowLimits::for_k(3).unwrap(), 3));
        assert_eq!(d.window(7).unwrap(), WindowLimits::for_k(7).unwrap(), "--mtp-k may ask for more");
        // Alone, for the text a response format is certain of.
        let d = given(&["--host-drafts", "7"]).unwrap();
        assert!(d.factory().unwrap().is_none() && d.window(2).unwrap() == WindowLimits::for_k(7).unwrap());
        assert!(given(&["--host-drafts", "0"]).is_err() && given(&["--host-drafts", "8"]).is_err());
    }

    #[test]
    fn the_drafter_goes_by_its_old_names_too() {
        let of = |args: &[&str]| given(args).unwrap().drafter;
        assert_eq!([of(&[]), of(&["--drafter", "mtp"]), of(&["--drafter", "hybrid"])], [DrafterArg::Mtp, DrafterArg::Mtp, DrafterArg::Hybrid]);
        assert_eq!([of(&["--host-drafter", "off"]), of(&["--host-drafter", "hybrid"])], [DrafterArg::Mtp, DrafterArg::Hybrid]);
        assert!(given(&["--drafter", "lookup"]).is_err());
        assert_eq!(given(&["--drafter", "hybrid"]).unwrap().changed()[1], ("--drafter", true));
    }

    #[test]
    fn step_costs_are_those_named_and_the_gb10_s() {
        let d = given(&["--step-costs", "row=1.6, pass=10.9"]).unwrap();
        let costs = CostLine { row_ms: 1.6, pass_ms: 10.9, ..Default::default() }.costs().unwrap();
        assert_eq!(configured(&d, KPolicyArg::Auto).k_policy, KPolicy::Priced(costs));
        assert_eq!(configured(&d, KPolicyArg::Fixed).k_policy, KPolicy::Fixed);
        for bad in ["", "1.6", "row", "row=", "row=fast", "rows=1.6", "row=-1", "row=NaN", "pass=0,row=0"] {
            assert!(given(&["--step-costs", bad]).is_err(), "{bad:?}");
        }
    }

    /// A file as `tools/step_sim --json` writes it, of steps that take what the line has for them.
    fn step_sim() -> Value {
        let line = CostLine::default();
        let ms = |slots, window, drafter| line.program_ms(slots, window, drafter);
        let steps = (1..=8).flat_map(|slots| (1..=8.min(24 / slots)).map(move |window| (slots, window))).map(|(slots, window)| {
            let draft: Vec<f64> = (1..=24 / slots - 1).take(7).map(|n| ms(slots, window, Drafter::Draft(n as u8))).collect();
            let draft = if draft.len() < 2 { vec![draft[0], draft[0] + 1.0] } else { draft };
            json!({"streams": slots, "window": window, "rows": slots * window, "off": ms(slots, window, Drafter::Off), "track": ms(slots, window, Drafter::Track), "draft": draft})
        });
        json!({"format": "sparkplug-step-costs/1", "unit": "ms", "kind": "[ESTIMATE]", "measured": [], "steps": steps.collect::<Vec<_>>()})
    }

    #[test]
    fn step_costs_come_from_a_file_of_the_step_model() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("costs.json");
        let of = |file: &Value| {
            std::fs::write(&path, file.to_string()).unwrap();
            given(&["--step-costs", path.to_str().unwrap()]).map(|d| d.costs())
        };
        let (table, line) = (of(&step_sim()).unwrap(), CostLine::default());
        for (slots, window, drafter) in [(1, 8, Drafter::Track), (1, 3, Drafter::Draft(2)), (8, 2, Drafter::Draft(1)), (3, 8, Drafter::Off)] {
            assert_eq!(table.program_ms(slots, window, drafter), line.program_ms(slots, window, drafter));
        }
        // A step that was timed takes what it took.
        let mut timed = step_sim();
        timed["measured"] = json!([{"streams": 1, "window": 3, "drafts": 2, "ms": 17.94, "load": "2–5", "source": "docs/PERF_LEDGER.md"}]);
        assert!((of(&timed).unwrap().program_ms(1, 3, Drafter::Draft(2)) - 17.94).abs() < 1e-9);
        // The command line says what is wrong with a file.
        let refused = |change: fn(&mut Value)| {
            let mut file = step_sim();
            change(&mut file);
            of(&file).unwrap_err().to_string()
        };
        assert!(refused(|f| f["format"] = json!("sparkplug-step-costs/2")).contains("not a table of step costs"));
        assert!(refused(|f| f["unit"] = json!("us")).contains("not a table of step costs"));
        assert!(refused(|f| drop(f["steps"].as_array_mut().unwrap().remove(0))).contains("no step of 1 streams with windows of 1 rows"));
        assert!(refused(|f| f["steps"][3]["off"] = json!("fast")).contains("\"off\" is not a number"));
        assert!(refused(|f| f["steps"][3]["draft"] = json!([1.0, null])).contains("\"draft\" is not a list of ms"));
        assert!(refused(|f| f["measured"] = json!([{"streams": 1, "window": 3, "ms": 17.94}])).contains("\"drafts\" is not a count"));
        std::fs::write(&path, "{").unwrap();
        assert!(given(&["--step-costs", path.to_str().unwrap()]).unwrap_err().to_string().contains("costs.json: EOF"));
        assert!(given(&["--step-costs", "no-such-file.json"]).unwrap_err().to_string().contains("cannot read \"no-such-file.json\""));
    }

    #[test]
    fn a_server_that_a_command_starts_gets_the_same_flags() {
        for args in [
            &[][..],
            &["--k-policy", "fixed"],
            &["--drafter", "hybrid", "--host-drafts", "5", "--k-policy", "auto", "--step-costs", "draft-entry=0.2,batch=0"],
        ] {
            let d = given(args).unwrap();
            let again = given(&d.argv().iter().map(String::as_str).collect::<Vec<_>>()).unwrap();
            assert_eq!(format!("{again:?}"), format!("{d:?}"));
        }
    }

    #[test]
    fn a_k_is_stated_where_it_is_one() {
        let of = |rule, k| stated_k(&configured(&DraftArgs { k_policy: Some(rule), ..DraftArgs::none() }, KPolicyArg::Auto), k);
        assert_eq!([of(KPolicyArg::Fixed, 2), of(KPolicyArg::Auto, 0), of(KPolicyArg::Auto, 2)], [Some(2), Some(0), None]);
    }
}
