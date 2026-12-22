//! K, the most drafts a step verifies, as the suites ask for it and report it: a number, or `auto`
//! where the engine picks it for each program.
//!
//! `SPARKPLUG_BENCH_K=0,1,2,auto` makes K an axis of the decode suite. The suite then runs once for
//! each, as sections `decode-k0`, `decode-k1` and so on: in process on an engine opened as `--mtp-k`
//! and `--k-policy` would open it, over HTTP with the K in every request (`x_mtp_k`). A request cannot
//! ask for the engine's choice, it gets that by naming no K. So `auto` is refused where the engine does
//! not choose: a section called `auto` that ran at K = 2 would mislead.
//!
//! The speed gates promise a rate, not a K. They are judged at K = 2, and at the engine's choice where
//! it makes one, because that is what its users get.
use std::fmt;
use std::str::FromStr;

use serde_json::{json, Value};

use crate::cli::EngineArgs;
use crate::fail::{Fail, Result, USAGE};
use crate::wire::drafter::KPolicyArg;

/// The environment variable that names the axis.
pub const AXIS: &str = "SPARKPLUG_BENCH_K";
/// The largest K a request may name.
const MAX: u8 = 2;
/// The K of the gates on an engine that is given one: the default of `--mtp-k`.
pub const GATE_K: K = K::Fixed(2);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum K {
    Fixed(u8),
    /// The engine chooses.
    Auto,
}

impl K {
    /// What `--mtp-k` and `--k-policy` of this command come to: a bench runs the K it is given unless told
    /// otherwise. This and [`K::configure`] are all that knows the two flags here.
    pub fn of(e: &EngineArgs) -> K {
        match e.drafts.k_policy {
            Some(KPolicyArg::Auto) if e.mtp_k > 0 => K::Auto,
            _ => K::Fixed(e.mtp_k),
        }
    }

    /// Gives an engine this K. Its own choice goes up to the `--mtp-k` of `e`.
    pub fn configure(self, e: &mut EngineArgs) -> Result<()> {
        e.drafts.k_policy = Some(match self {
            K::Fixed(k) => {
                e.mtp_k = k;
                KPolicyArg::Fixed
            }
            K::Auto if e.mtp_k == 0 => return Err(Fail::new(USAGE, format!("{AXIS}: --mtp-k 0 leaves the engine nothing to choose, so there is no `auto`"))),
            K::Auto => KPolicyArg::Auto,
        });
        Ok(())
    }

    /// What an engine makes of it: at most `max_k`, the largest K its artifact and backend run
    /// (`ModelInfo::max_k`), and without a drafter there is nothing to choose.
    pub fn on(self, max_k: u8) -> K {
        match self {
            K::Fixed(k) => K::Fixed(k.min(max_k)),
            K::Auto if max_k == 0 => K::Fixed(0),
            K::Auto => K::Auto,
        }
    }

    /// The K of a request; `None` leaves the choice to the engine.
    pub fn field(self) -> Option<u8> {
        match self {
            K::Fixed(k) => Some(k),
            K::Auto => None,
        }
    }

    /// As reports and `/v1/models` write it: a number, or `"auto"`.
    pub fn json(self) -> Value {
        match self {
            K::Fixed(k) => json!(k),
            K::Auto => json!("auto"),
        }
    }

    /// Reads back what [`K::json`] wrote; `None` for anything else.
    pub fn from_json(v: &Value) -> Option<K> {
        match v {
            Value::String(s) if s == "auto" => Some(K::Auto),
            v => v.as_u64().and_then(|k| u8::try_from(k).ok()).map(K::Fixed),
        }
    }

    /// Whether the gates of a speculating engine are judged on it.
    pub fn is_gated(self) -> bool {
        self == GATE_K || self == K::Auto
    }

    /// Whether requests at this K carry this mode tag. The engine may find that no draft pays.
    pub fn allows_mode(self, mode: &str) -> bool {
        match self {
            K::Fixed(0) => mode == "lossless_k0",
            K::Fixed(_) => mode == "speculative",
            K::Auto => mode == "lossless_k0" || mode == "speculative",
        }
    }
}

impl fmt::Display for K {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            K::Fixed(k) => write!(f, "{k}"),
            K::Auto => f.write_str("auto"),
        }
    }
}

impl FromStr for K {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<K, String> {
        match s.parse() {
            _ if s == "auto" => Ok(K::Auto),
            Ok(k) if k <= MAX => Ok(K::Fixed(k)),
            _ => Err(format!("`{s}` is not one of 0 to {MAX}, or auto")),
        }
    }
}

/// `?` for a target that does not say which K it runs.
pub fn show(k: Option<K>) -> String {
    k.map_or("?".into(), |k| k.to_string())
}

/// The K a run is reported at. `wanted` is the one its requests named, else the one the target says it
/// runs; `ran` is the furthest draft its steps verified, if they were counted.
///
/// What was counted is what ran, but for one case: in a program over several streams the engine makes
/// fewer drafts than it is asked for, because the second does not pay there (ADR-003). That is what
/// becomes of such a K, not another K.
pub fn of_run(wanted: Option<K>, ran: Option<u8>, streams: u32) -> Option<K> {
    match (wanted, ran) {
        (Some(K::Auto), _) => Some(K::Auto),
        (Some(K::Fixed(k)), Some(ran)) if streams > 1 && (1..k).contains(&ran) => Some(K::Fixed(k)),
        (_, Some(ran)) => Some(K::Fixed(ran)),
        (wanted, None) => wanted,
    }
}

/// The K of an axis its gate is judged at: the engine's choice, else the gates' K, else K = 0, which has
/// a gate of its own.
pub fn gated_of(axis: &[K]) -> Option<K> {
    [K::Auto, GATE_K, K::Fixed(0)].into_iter().find(|k| axis.contains(k))
}

/// The axis this command was given; empty for none, when every suite runs at the K of its target.
pub fn axis() -> Result<Vec<K>> {
    std::env::var(AXIS).map_or(Ok(vec![]), |v| parse(&v))
}

fn parse(text: &str) -> Result<Vec<K>> {
    let usage = |why: String| Fail::new(USAGE, format!("{AXIS}={text}: {why}"));
    let mut axis: Vec<K> = vec![];
    for k in text.split(',') {
        let k = k.trim().parse().map_err(usage)?;
        if axis.contains(&k) {
            return Err(usage(format!("each K once, and {k} is there twice")));
        }
        axis.push(k);
    }
    Ok(axis)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_axis_is_a_list_of_numbers_and_the_engines_choice() {
        assert_eq!(parse("0,1, 2,auto").unwrap(), [K::Fixed(0), K::Fixed(1), GATE_K, K::Auto]);
        for (bad, says) in [("3", "`3` is not one of 0 to 2, or auto"), ("", "`` is not one of"), ("0,,2", "`` is not one of"), ("2,0,2", "2 is there twice")] {
            let e = parse(bad).unwrap_err();
            assert!(e.code == USAGE && e.message.starts_with(&format!("SPARKPLUG_BENCH_K={bad}: ")) && e.message.contains(says), "{}", e.message);
        }
        for k in parse("0,1,2,auto").unwrap() {
            assert_eq!((K::from_json(&k.json()), k.to_string().parse()), (Some(k), Ok(k)));
        }
        assert_eq!([json!(null), json!("2"), json!(-1), json!(300)].map(|v| K::from_json(&v)), [None; 4]);
        assert_eq!((K::Fixed(0).field(), K::Auto.field()), (Some(0), None), "K = 0 is asked for; the engine's choice is what no K gets");
    }

    #[test]
    fn what_was_counted_is_what_ran_unless_a_batch_made_fewer_drafts() {
        let two = Some(GATE_K);
        assert_eq!([of_run(two, Some(2), 1), of_run(two, None, 1), of_run(None, Some(2), 1), of_run(None, None, 1)], [two, two, two, None]);
        // A stream alone gets its K; what ran at another one is reported at that.
        assert_eq!((of_run(two, Some(1), 1), of_run(two, Some(1), 8)), (Some(K::Fixed(1)), two));
        for streams in [1, 8] {
            assert_eq!(of_run(two, Some(0), streams), Some(K::Fixed(0)), "no draft at all");
            assert_eq!(of_run(Some(K::Fixed(1)), Some(2), streams), two, "more than it was asked for");
            assert_eq!(of_run(Some(K::Auto), Some(1), streams), Some(K::Auto));
        }
    }

    #[test]
    fn an_axis_carries_the_gate_of_the_k_its_users_get() {
        let of = |axis: &str| gated_of(&parse(axis).unwrap());
        assert_eq!([of("0,1,2,auto"), of("0,1,2"), of("1,0"), of("1")], [Some(K::Auto), Some(GATE_K), Some(K::Fixed(0)), None]);
        assert_eq!([K::Fixed(0), K::Fixed(1), GATE_K, K::Auto].map(K::is_gated), [false, false, true, true]);
    }

    /// The two flags and a K are the same thing said twice, and one K does not leave anything to the next.
    #[test]
    fn an_engine_gets_the_k_it_is_configured_with() {
        use clap::Parser;
        let given = |flags: &[&str]| match crate::cli::Cli::parse_from([&["sparkplug", "bench", "x.splug"], flags].concat()).command {
            crate::cli::Command::Bench(a) => a.engine,
            other => panic!("{other:?}"),
        };
        let auto = ["--k-policy", "auto"];
        assert_eq!([given(&[]), given(&auto), given(&["--k-policy", "fixed", "--mtp-k", "1"])].map(|e| K::of(&e)), [GATE_K, K::Auto, K::Fixed(1)]);
        assert_eq!(K::of(&given(&["--k-policy", "auto", "--mtp-k", "0"])), K::Fixed(0));
        for k in [K::Fixed(0), K::Fixed(1), GATE_K, K::Auto] {
            for own in [&[][..], &auto] {
                let mut e = given(own);
                k.configure(&mut e).unwrap();
                assert_eq!(K::of(&e), k, "{own:?}");
            }
        }
        let e = K::Auto.configure(&mut given(&["--mtp-k", "0"])).unwrap_err();
        assert!(e.code == USAGE && e.message.contains("--mtp-k 0 leaves the engine nothing to choose"), "{}", e.message);
    }

    #[test]
    fn an_engine_without_a_drafter_has_nothing_to_choose() {
        assert_eq!([GATE_K.on(2), GATE_K.on(0), K::Auto.on(2), K::Auto.on(0)], [GATE_K, K::Fixed(0), K::Auto, K::Fixed(0)]);
        let modes = ["lossless_k0", "speculative", "lossy"];
        let allowed = |k: K| modes.map(|m| k.allows_mode(m));
        assert_eq!((allowed(K::Fixed(0)), allowed(K::Fixed(1)), allowed(K::Auto)), ([true, false, false], [false, true, false], [true, true, false]));
    }
}
