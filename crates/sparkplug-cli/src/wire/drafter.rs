//! How the steps of an engine get their drafts: the rule that picks K, what a step costs on this machine
//! (ADR-003), and who drafts: the model's MTP drafter alone, or beside it one on the host that copies on
//! where a text repeats itself (docs/V2_SPEC_TREE.md §7.4). Greedy drafting preserves seeded tokens.
//! With residual sampling the tokens can depend on the draft depth.
use std::path::Path;

use clap::{Args, ValueEnum};
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::engine::{CostLine, DraftRule, EngineConfig, HostDraftConfig, HostDrafterFactory, KPolicy, StepCosts};
use sparkplug_spec::{HybridConfig, HybridDrafter};

use crate::fail::{Fail, Result};

/// `--k-policy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum KPolicyArg {
    /// The engine, for each step program, by what a row brings and costs.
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

/// `--draft-rule`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DraftRuleArg {
    /// The draft head's most likely token, kept where the model samples the same one.
    Greedy,
    /// A draft sampled from the draft head, kept by rejection sampling against the model's distribution.
    Residual,
}

/// `--draft-temp-scale`: a factor above 0, up to 4.
fn temp_scale(given: &str) -> std::result::Result<f32, String> {
    match given.parse::<f32>() {
        Ok(scale) if scale > 0.0 && scale <= 4.0 => Ok(scale),
        _ => Err("a factor above 0, up to 4".into()),
    }
}

/// `--step-costs`: the table, and the words it was given in, for a server that a command starts.
#[derive(Debug, Clone)]
pub struct StepCostsArg {
    given: String,
    costs: StepCosts,
}

impl StepCostsArg {
    fn parse(given: &str) -> std::result::Result<StepCostsArg, String> {
        let costs = if is_line(given) { line_of(given)?.costs()? } else { table_of(given)? };
        Ok(StepCostsArg { given: given.into(), costs })
    }
}

/// The flags of `serve`, `run` and `bench` about drafts, besides `--mtp-k` and `--mtp-full-batch`.
#[derive(Debug, Clone, Args)]
pub struct DraftArgs {
    /// Who picks how many drafts a step verifies: `auto`, the engine for each step, up to `--mtp-k`; or
    /// `fixed`. A request that names its K has that one. Default: `auto` for `serve`, `fixed` for `run`
    /// and `bench`, which are there to compare. Greedy drafting preserves seeded tokens. See `--draft-rule` for residual sampling.
    #[arg(long, env = "SPARKPLUG_K_POLICY", value_name = "WHO")]
    pub k_policy: Option<KPolicyArg>,
    /// What the steps take on this machine, for `--k-policy auto`: a JSON file of them, as `tools/step_sim
    /// --json` writes it, or a line through them in ms, any of `pass`, `row`, `batch`, `entry`, `draft` and
    /// `draft-entry` (ADR-003), as `row=1.6,pass=10.9`, where the others are a GB10's. Default: the steps of a
    /// GB10 with an artifact of recipe w25-int4-mxfp8.
    #[arg(long, env = "SPARKPLUG_STEP_COSTS", value_name = "FILE|NAME=MS,…", value_parser = StepCostsArg::parse)]
    pub step_costs: Option<StepCostsArg>,
    /// Who drafts: `mtp`, the model's own drafter, or `hybrid`, beside it the text a request has seen so far:
    /// where it repeats itself, the host drafts how it went on. Greedy drafting preserves seeded tokens. See `--draft-rule` for residual sampling.
    #[arg(long, alias = "host-drafter", env = "SPARKPLUG_DRAFTER", value_name = "WHO", default_value = "mtp")]
    pub drafter: DrafterArg,
    /// The most drafts of a window that the host writes: the host drafter's, and the text a response
    /// format leaves no choice about. Beyond 2, a slot's state ring has an entry more for each. Default: 7
    /// with `--drafter hybrid`, and as many as `--mtp-k`, but at least 2, with `mtp`.
    #[arg(long, env = "SPARKPLUG_HOST_DRAFTS", value_name = "N", value_parser = clap::value_parser!(u8).range(1..=7))]
    pub host_drafts: Option<u8>,
    /// How the MTP drafter's drafts are made and kept. `greedy`: the draft head's most likely token, kept
    /// where the model samples the same one; a seed gives the tokens it gives without drafts (K = 0),
    /// which is invariant I8. `residual`: at a temperature above 0 the draft is sampled, and kept by
    /// rejection sampling against the model's distribution, which keeps more drafts. That preserves the
    /// distribution of the text exactly, the one of K = 0, and NOT its tokens: I8 does not hold. The
    /// tokens of a seed are others than with `greedy` or at K = 0, and they depend on which positions had
    /// a draft: on K, and so on the requests that run beside it. At temperature 0 the tokens are the
    /// same either way. `residual` leaves a request as it is with `greedy` if it has a
    /// response format, a grammar or strict tools, asks for logprobs, a logit bias, penalties, a
    /// temperature above 1 or a `min_p` under 0.005, or names more than 16 stop tokens; and every request
    /// with `--drafter hybrid`, `--no-head-screen` or `--no-draft-screen`.
    #[arg(long, env = "SPARKPLUG_DRAFT_RULE", value_name = "RULE", default_value = "greedy")]
    pub draft_rule: DraftRuleArg,
    /// With `--draft-rule residual`: the drafter's temperature, as a factor of the request's. Under 1 the
    /// drafter is the surer of the two, which keeps a few more drafts; the distribution of the text is
    /// the same for every factor.
    #[arg(long, env = "SPARKPLUG_DRAFT_TEMP_SCALE", value_name = "FACTOR", default_value_t = DraftRule::DEFAULT_SCALE, value_parser = temp_scale)]
    pub draft_temp_scale: f32,
}

impl DraftArgs {
    /// Changes nothing: what a command without these flags has.
    #[cfg(test)]
    fn none() -> DraftArgs {
        DraftArgs {
            k_policy: None,
            step_costs: None,
            drafter: DrafterArg::Mtp,
            host_drafts: None,
            draft_rule: DraftRuleArg::Greedy,
            draft_temp_scale: DraftRule::DEFAULT_SCALE,
        }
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
        cfg.draft_rule = match self.draft_rule {
            DraftRuleArg::Greedy => DraftRule::Greedy,
            DraftRuleArg::Residual => DraftRule::Residual { scale: self.draft_temp_scale },
        };
    }

    /// The file of `--step-costs`, unless that gives a line.
    pub fn step_costs_file(&self) -> Option<&Path> {
        self.step_costs.as_ref().map(|c| c.given.as_str()).filter(|given| !is_line(given)).map(Path::new)
    }

    fn costs(&self) -> StepCosts {
        self.step_costs.as_ref().map(|c| c.costs).unwrap_or_default()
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
        if self.draft_rule == DraftRuleArg::Residual {
            v.extend(["--draft-rule".into(), name(self.draft_rule.to_possible_value()), "--draft-temp-scale".into(), self.draft_temp_scale.to_string()]);
        }
        v
    }

    /// The flags that were given something else than a command has without them. `--k-policy` is not among
    /// them: with `--mtp-k` it says at which K a bench measures, and the gates have a rule for that
    /// (`bench::k::K::is_gated`).
    pub fn changed(&self) -> [(&'static str, bool); 4] {
        [
            ("--step-costs", self.step_costs.is_some()),
            ("--drafter", self.drafter != DrafterArg::Mtp),
            ("--host-drafts", self.host_drafts.is_some()),
            ("--draft-rule", self.draft_rule != DraftRuleArg::Greedy),
        ]
    }
}

/// The numbers of a line by their names on the command line.
fn by_name(line: &mut CostLine) -> [(&'static str, &mut f64); 6] {
    let CostLine { pass_ms, row_ms, batch_ms, entry_ms, draft_ms, draft_entry_ms } = line;
    [("pass", pass_ms), ("row", row_ms), ("batch", batch_ms), ("entry", entry_ms), ("draft", draft_ms), ("draft-entry", draft_entry_ms)]
}

/// Whether `--step-costs` was given a line, and not a file.
fn is_line(given: &str) -> bool {
    given.contains('=')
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
    sparkplug_spec::engine::step_costs(&text).map_err(|e| format!("{path}: {e}"))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use clap::Parser;
    use serde_json::{json, Value};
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
    fn drafts_are_greedy_unless_the_residual_rule_is_asked_for() {
        let d = given(&[]).unwrap();
        assert_eq!(configured(&d, KPolicyArg::Auto).draft_rule, DraftRule::Greedy);
        assert_eq!(EngineConfig::default().draft_rule, DraftRule::Greedy, "an engine nobody configured");
        assert_eq!(d.argv(), ["--drafter", "mtp"], "a server that a command starts is not told about a rule");
        assert!(d.changed().iter().all(|c| !c.1));
        // A factor alone asks for nothing.
        let d = given(&["--draft-temp-scale", "0.5"]).unwrap();
        assert_eq!(configured(&d, KPolicyArg::Fixed).draft_rule, DraftRule::Greedy);
        let d = given(&["--draft-rule", "residual"]).unwrap();
        assert_eq!(configured(&d, KPolicyArg::Auto).draft_rule, DraftRule::Residual { scale: 0.8 });
        assert_eq!(d.changed()[3], ("--draft-rule", true), "a bench says that its run left the default");
        let d = given(&["--draft-rule", "residual", "--draft-temp-scale", "1"]).unwrap();
        assert_eq!(configured(&d, KPolicyArg::Fixed).draft_rule, DraftRule::Residual { scale: 1.0 });
        // A server that a command starts gets the rule and the factor.
        assert_eq!(given(&d.argv().iter().map(String::as_str).collect::<Vec<_>>()).unwrap().draft_temp_scale, 1.0);
        assert_eq!(d.argv(), ["--drafter", "mtp", "--draft-rule", "residual", "--draft-temp-scale", "1"]);
        for bad in ["0", "-1", "4.5", "NaN", "inf", "warm"] {
            assert!(given(&["--draft-rule", "residual", "--draft-temp-scale", bad]).is_err(), "{bad:?}");
        }
        assert!(given(&["--draft-rule", "coupled"]).is_err(), "coupled drafts are not implemented");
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
    pub(crate) fn step_sim() -> Value {
        let line = CostLine::default();
        let ms = |slots, window, drafter| line.program_ms(slots, window, drafter);
        let steps = (1..=16).flat_map(|slots| (1..=8.min(32 / slots)).map(move |window| (slots, window))).map(|(slots, window)| {
            let draft: Vec<f64> = (1..=32 / slots - 1).take(7).map(|n| ms(slots, window, Drafter::Draft(n as u8))).collect();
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
        assert_eq!(given(&["--step-costs", path.to_str().unwrap()]).unwrap().step_costs_file(), Some(path.as_path()));
        assert_eq!(given(&["--step-costs", "row=1.6"]).unwrap().step_costs_file(), None, "no file is named");
        for (slots, window, drafter) in
            [(1, 8, Drafter::Track), (1, 3, Drafter::Draft(2)), (8, 2, Drafter::Draft(1)), (16, 2, Drafter::Draft(1)), (3, 8, Drafter::Off)]
        {
            assert_eq!(table.program_ms(slots, window, drafter), line.program_ms(slots, window, drafter));
        }
        // A step that was timed takes what it took.
        let mut timed = step_sim();
        timed["measured"] = json!([{"streams": 1, "window": 3, "drafts": 2, "ms": 17.94, "load": "2–5", "source": "docs/PERF_LEDGER.md"}]);
        assert!((of(&timed).unwrap().program_ms(1, 3, Drafter::Draft(2)) - 17.94).abs() < 1e-9);
        // The command line says which file is wrong, and what is wrong with it.
        timed["unit"] = json!("us");
        let refused = of(&timed).unwrap_err().to_string();
        assert!(refused.contains("costs.json: not a table of step costs"), "{refused}");
        std::fs::write(&path, "{").unwrap();
        assert!(given(&["--step-costs", path.to_str().unwrap()]).unwrap_err().to_string().contains("costs.json: byte 1: expected"));
        assert!(given(&["--step-costs", "no-such-file.json"]).unwrap_err().to_string().contains("cannot read \"no-such-file.json\""));
    }

    #[test]
    fn a_server_that_a_command_starts_gets_the_same_flags() {
        for args in
            [&[][..], &["--k-policy", "fixed"], &["--drafter", "hybrid", "--host-drafts", "5", "--k-policy", "auto", "--step-costs", "draft-entry=0.2,batch=0"]]
        {
            let d = given(args).unwrap();
            let again = given(&d.argv().iter().map(String::as_str).collect::<Vec<_>>()).unwrap();
            assert_eq!(format!("{again:?}"), format!("{d:?}"));
        }
    }
}
