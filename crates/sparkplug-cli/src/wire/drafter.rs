//! How the steps of an engine get their drafts: the rule that picks K, what a step costs on this machine
//! (ADR-003), and a host drafter beside the MTP drafter (docs/V2_SPEC_TREE.md §7.4). None of it changes a
//! token, only how many tokens a step commits.
use clap::{Args, ValueEnum};
use sparkplug_core::arch::WindowLimits;
use sparkplug_core::engine::{EngineConfig, HostDraftConfig, HostDrafterFactory, KPolicy, StepCosts};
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

/// `--host-drafter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum HostDrafterArg {
    Off,
    /// Copies on where a request's text repeats itself, and leaves the rest to the MTP drafter.
    Hybrid,
}

/// The flags of `serve`, `run` and `bench` about drafts, besides `--mtp-k` and `--mtp-full-batch`.
#[derive(Debug, Clone, Args)]
pub struct DraftArgs {
    /// Who picks how many drafts a step verifies: `auto`, the engine for each step, up to `--mtp-k`; or
    /// `fixed`. A request that names its K has that one. Default: `auto` for `serve`, `fixed` for `run`
    /// and `bench`, which are there to compare. The tokens are the same either way.
    #[arg(long, env = "SPARKPLUG_K_POLICY", value_name = "WHO")]
    pub k_policy: Option<KPolicyArg>,
    /// What a step takes on this machine, in ms, for `--k-policy auto`: any of `pass`, `row`, `batch`,
    /// `entry`, `draft` and `draft-entry` (ADR-003), as `row=1.6,pass=10.9`. The others are those of a
    /// GB10 with the stock artifact.
    #[arg(long, env = "SPARKPLUG_STEP_COSTS", value_name = "NAME=MS,…", value_parser = parse_costs)]
    pub step_costs: Option<StepCosts>,
    /// A drafter on the host, beside the MTP drafter. The tokens are the same with and without.
    #[arg(long, env = "SPARKPLUG_HOST_DRAFTER", default_value = "off")]
    pub host_drafter: HostDrafterArg,
    /// The most drafts of a window that the host writes: the host drafter's, and the text a response
    /// format leaves no choice about. Beyond 2, a slot's state ring has an entry more for each. Default: 7
    /// with a host drafter, and as many as `--mtp-k`, but at least 2, without one.
    #[arg(long, env = "SPARKPLUG_HOST_DRAFTS", value_name = "N", value_parser = clap::value_parser!(u8).range(1..=7))]
    pub host_drafts: Option<u8>,
}

impl DraftArgs {
    /// Changes nothing: what a command without these flags has.
    #[cfg(test)]
    fn none() -> DraftArgs {
        DraftArgs { k_policy: None, step_costs: None, host_drafter: HostDrafterArg::Off, host_drafts: None }
    }

    fn host_max_k(&self) -> Option<u8> {
        self.host_drafts.or((self.host_drafter != HostDrafterArg::Off).then_some(HostDraftConfig::default().max_k))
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
            KPolicyArg::Auto => KPolicy::Priced(self.step_costs.unwrap_or_default()),
            KPolicyArg::Fixed => KPolicy::Fixed,
        };
        if let Some(max_k) = self.host_max_k() {
            cfg.host_drafts = HostDraftConfig { max_k };
        }
    }

    /// What `Engine::open_with_drafter` builds the host drafters with, one for every active request.
    pub fn factory(&self) -> Result<Option<HostDrafterFactory>> {
        let max_drafts = self.host_max_k().unwrap_or(0) as usize;
        match self.host_drafter {
            HostDrafterArg::Off => Ok(None),
            HostDrafterArg::Hybrid => {
                let proto = HybridDrafter::new(HybridConfig { max_drafts, ..Default::default() }).map_err(|e| Fail::usage(format!("--host-drafter: {e}")))?;
                Ok(Some(sparkplug_spec::engine::factory(proto)))
            }
        }
    }

    /// The flags as `serve` takes them, for a server that a command starts.
    pub fn argv(&self) -> Vec<String> {
        let name = |v: Option<clap::builder::PossibleValue>| v.map(|p| p.get_name().to_string()).unwrap_or_default();
        let mut v = vec!["--host-drafter".into(), name(self.host_drafter.to_possible_value())];
        v.extend(self.k_policy.into_iter().flat_map(|p| ["--k-policy".into(), name(p.to_possible_value())]));
        v.extend(self.host_drafts.into_iter().flat_map(|n| ["--host-drafts".into(), n.to_string()]));
        v.extend(self.step_costs.iter().flat_map(|c| ["--step-costs".into(), costs_text(c)]));
        v
    }

    /// The flags that were given something else than a command has without them. `--k-policy` is not among
    /// them: with `--mtp-k` it says at which K a bench measures, and the gates have a rule for that
    /// (`bench::k::K::is_gated`).
    pub fn changed(&self) -> [(&'static str, bool); 3] {
        [
            ("--step-costs", self.step_costs.is_some()),
            ("--host-drafter", self.host_drafter != HostDrafterArg::Off),
            ("--host-drafts", self.host_drafts.is_some()),
        ]
    }
}

/// The K every step runs at, as reports and `/v1/models` state it; `None` where the engine picks it.
/// `mtp_k` is what the engine makes of `--mtp-k`.
pub fn stated_k(cfg: &EngineConfig, mtp_k: u8) -> Option<u8> {
    (mtp_k == 0 || cfg.k_policy == KPolicy::Fixed).then_some(mtp_k)
}

/// The costs by their names on the command line.
fn costs_by_name(c: &mut StepCosts) -> [(&'static str, &mut f64); 6] {
    let StepCosts { pass_ms, row_ms, batch_ms, entry_ms, draft_ms, draft_entry_ms } = c;
    [("pass", pass_ms), ("row", row_ms), ("batch", batch_ms), ("entry", entry_ms), ("draft", draft_ms), ("draft-entry", draft_entry_ms)]
}

fn costs_text(c: &StepCosts) -> String {
    costs_by_name(&mut c.clone()).map(|(name, ms)| format!("{name}={ms}")).join(",")
}

fn parse_costs(s: &str) -> std::result::Result<StepCosts, String> {
    let mut costs = StepCosts::default();
    for part in s.split(',') {
        let (name, ms) = part.split_once('=').ok_or_else(|| format!("{part:?} is not NAME=MS"))?;
        let (name, ms) = (name.trim(), ms.trim());
        let (_, cost) = costs_by_name(&mut costs)
            .into_iter()
            .find(|c| c.0 == name)
            .ok_or_else(|| format!("{name:?} is none of pass, row, batch, entry, draft and draft-entry"))?;
        *cost = ms.parse().map_err(|_| format!("{ms:?} is not a number of ms"))?;
    }
    costs.validate()?;
    Ok(costs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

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
    fn a_host_drafter_has_windows_of_eight_rows_unless_told() {
        let d = given(&["--host-drafter", "hybrid"]).unwrap();
        assert_eq!((d.window(2).unwrap(), configured(&d, KPolicyArg::Auto).host_drafts.max_k), (WindowLimits::for_k(7).unwrap(), 7));
        let mut drafter = d.factory().unwrap().expect("one for every active request")();
        // It goes on as the text did the last time.
        drafter.begin(&[5, 6, 7, 8, 9, 10, 11, 12, 13, 5, 6, 7]);
        let mut out = [0; 7];
        let n = drafter.propose(&mut out);
        assert!(n > 0 && [8, 9, 10, 11, 12, 13, 5].starts_with(&out[..n]), "{out:?}");
        let d = given(&["--host-drafter", "hybrid", "--host-drafts", "3"]).unwrap();
        assert_eq!((d.window(2).unwrap(), configured(&d, KPolicyArg::Auto).host_drafts.max_k), (WindowLimits::for_k(3).unwrap(), 3));
        assert_eq!(d.window(7).unwrap(), WindowLimits::for_k(7).unwrap(), "--mtp-k may ask for more");
        // Alone, for the text a response format is certain of.
        let d = given(&["--host-drafts", "7"]).unwrap();
        assert!(d.factory().unwrap().is_none() && d.window(2).unwrap() == WindowLimits::for_k(7).unwrap());
        assert!(given(&["--host-drafts", "0"]).is_err() && given(&["--host-drafts", "8"]).is_err());
    }

    #[test]
    fn step_costs_are_those_named_and_the_gb10_s() {
        let d = given(&["--step-costs", "row=1.6, pass=10.9"]).unwrap();
        let costs = StepCosts { row_ms: 1.6, pass_ms: 10.9, ..Default::default() };
        assert_eq!(configured(&d, KPolicyArg::Auto).k_policy, KPolicy::Priced(costs));
        assert_eq!(configured(&d, KPolicyArg::Fixed).k_policy, KPolicy::Fixed);
        for bad in ["", "1.6", "row", "row=", "row=fast", "rows=1.6", "row=-1", "row=NaN", "pass=0,row=0"] {
            assert!(given(&["--step-costs", bad]).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_server_that_a_command_starts_gets_the_same_flags() {
        for args in [
            &[][..],
            &["--k-policy", "fixed"],
            &["--host-drafter", "hybrid", "--host-drafts", "5", "--k-policy", "auto", "--step-costs", "draft-entry=0.2,batch=0"],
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
