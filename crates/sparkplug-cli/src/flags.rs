//! What a command was started with, flag by flag: for whoever asks a server that runs how it is set (`/debug/config`).
use std::any::Any;

use clap::parser::ValueSource;
use clap::{Arg, ArgAction, ArgMatches, Command};
use serde_json::{Map, Value};
use sparkplug_core::arch::PrefillFp8;
use sparkplug_core::cpu_affinity::CpuAffinity;

use crate::cli::serve::guard::SelfCheckArg;
use crate::config::key_of;

/// In the place of a value that is not said.
const SET: &str = "set";

/// Every flag of the command `name` and every global one, by its key in a configuration file. `null`: it was not given,
/// and it has no default of its own.
///
/// The list is clap's, so a new flag is on it. Its value is said if it can be nothing but a number, a switch or one of
/// a few words, and also if it is the default that `--help` says. Of any other it says that there is one: it may be a
/// key, a path, an address or a name.
pub fn flags(root: &Command, name: &str, given: &ArgMatches) -> Map<String, Value> {
    let own = root.find_subcommand(name).into_iter().flat_map(Command::get_arguments);
    let asks = |arg: &&Arg| matches!(arg.get_action(), ArgAction::Help | ArgAction::HelpShort | ArgAction::HelpLong | ArgAction::Version);
    own.chain(root.get_arguments()).filter(|arg| !asks(arg)).map(|arg| (key_of(arg), value(arg, given))).collect()
}

fn value(arg: &Arg, given: &ArgMatches) -> Value {
    let id = arg.get_id().as_str();
    let Some(raw) = given.get_raw(id) else { return Value::Null };
    let raw = raw.map(|text| text.to_string_lossy());
    let is_default = given.value_source(id) == Some(ValueSource::DefaultValue);
    let words = arg.get_possible_values();
    let said: Vec<Value> = if let Some(said) = plain(id, given) {
        said
    } else if !words.is_empty() {
        // By its first name: `--drafter off` is `mtp`.
        raw.map(|text| words.iter().find(|word| word.matches(&text, arg.is_ignore_case_set())).map_or(SET, |word| word.get_name()).into()).collect()
    } else if is_default {
        raw.map(Value::from).collect()
    } else {
        raw.map(|_| SET.into()).collect()
    };
    match (arg.get_action(), <[Value; 1]>::try_from(said)) {
        (ArgAction::Append, Ok(one)) => one.to_vec().into(),
        (_, Ok([one])) => one,
        (_, Err(many)) => many.into(),
    }
}

/// The values of a flag whose type leaves no room for anything private; `None` for any other type.
fn plain(id: &str, given: &ArgMatches) -> Option<Vec<Value>> {
    fn of<T: Any + Clone + Send + Sync>(id: &str, given: &ArgMatches, say: impl Fn(&T) -> Value) -> Option<Vec<Value>> {
        Some(given.try_get_many::<T>(id).ok()??.map(say).collect())
    }
    of::<bool>(id, given, |on| (*on).into())
        .or_else(|| of::<u8>(id, given, |n| (*n).into()))
        .or_else(|| of::<u16>(id, given, |n| (*n).into()))
        .or_else(|| of::<u32>(id, given, |n| (*n).into()))
        .or_else(|| of::<u64>(id, given, |n| (*n).into()))
        .or_else(|| of::<usize>(id, given, |n| (*n).into()))
        .or_else(|| of::<f32>(id, given, |n| shortest(*n)))
        .or_else(|| of::<CpuAffinity>(id, given, |cpus| cpus.to_string().into()))
        .or_else(|| of::<PrefillFp8>(id, given, |classes| classes.to_string().into()))
        .or_else(|| {
            let word = |arg: &SelfCheckArg| match arg {
                SelfCheckArg::Auto => "auto",
                SelfCheckArg::Off => "off",
                SelfCheckArg::File(_) => SET,
            };
            of::<SelfCheckArg>(id, given, |arg| word(arg).into())
        })
}

/// A number as it was typed, not as an `f32` is nearest to it.
pub fn shortest(x: f32) -> Value {
    x.to_string().parse::<f64>().unwrap_or(f64::from(x)).into()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use clap::CommandFactory;
    use serde_json::json;

    use super::*;
    use crate::cli::Cli;

    /// What `/debug/config` says of these flags of `serve`.
    fn said(argv: &[&str]) -> Map<String, Value> {
        let root = Cli::command();
        let given = root.clone().try_get_matches_from(["sparkplug", "serve"].iter().chain(argv)).unwrap_or_else(|e| panic!("{e}"));
        let (name, given) = given.subcommand().unwrap();
        flags(&root, name, given)
    }

    /// Every flag is there, given or not. What was not given has the default that `--help` says, or is `null`.
    #[test]
    fn every_flag_is_said_with_what_it_was_given() {
        let all = said(&["m.splug"]);
        let root = Cli::command();
        let serve = root.find_subcommand("serve").unwrap();
        let want: BTreeSet<String> = serve.get_arguments().chain(root.get_arguments()).map(key_of).collect();
        assert_eq!(all.keys().cloned().collect::<BTreeSet<_>>(), want);
        for (key, value) in [
            ("port", json!(8000)),
            ("host", json!("127.0.0.1")),
            ("served_model_name", json!(["nemochonk-nano"])),
            ("checkpoint_budget", json!(4u64 << 30)),
            ("router_cum_mass", json!(0.9)),
            ("router_unpruned_blocks", json!([27])),
            ("vision", json!(false)),
            ("vision_max_pixels", json!(1_036 * 1_036)),
            ("vision_cache_budget", json!(256 << 20)),
            ("drafter", json!("mtp")),
            ("cpu_affinity", json!("off")),
            ("prefill_fp8", json!("off")),
            ("self_check", json!("auto")),
            ("log_level", json!("info")),
            ("k_policy", json!(null)),
            ("stall_timeout", json!(null)),
            ("api_key", json!(null)),
            ("ssd_cache", json!(null)),
        ] {
            assert_eq!(all[key], value, "{key}");
        }
        let given = "m.splug --vision --vision-max-pixels 784 --router-unpruned-blocks 3,27 --drafter off --k-policy fixed --cpu-affinity 5-6,7 \
            --prefill-fp8 copy-free --self-check off --router-cum-mass 0.35 --memory-reserve 1GiB --log-level debug";
        let all = said(&given.split_whitespace().collect::<Vec<_>>());
        for (key, value) in [
            ("vision", json!(true)),
            ("vision_max_pixels", json!(784)),
            ("router_unpruned_blocks", json!([3, 27])),
            ("drafter", json!("mtp")),
            ("k_policy", json!("fixed")),
            ("cpu_affinity", json!("5-7")),
            ("prefill_fp8", json!("dsa.qkv_proj,dsa.o_proj,moe.latent_up")),
            ("self_check", json!("off")),
            ("router_cum_mass", json!(0.35)),
            ("memory_reserve", json!(1 << 30)),
            ("log_level", json!("debug")),
        ] {
            assert_eq!(all[key], value, "{key}");
        }
    }

    /// A flag that can hold any text says only that it was given. Which flags those are is worked out from what each one takes,
    /// so one that is new is tried here as well: with a text that nobody else has.
    #[test]
    fn what_may_be_private_is_never_said() {
        const PRIVATE: &str = "quokka-4711";
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join(PRIVATE);
        std::fs::write(&file, "{}").unwrap();
        let root = Cli::command();
        let serve = root.find_subcommand("serve").unwrap();
        let mut tried = BTreeSet::new();
        for arg in serve.get_arguments().chain(root.get_arguments()) {
            let key = key_of(arg);
            // A table of times is a file, or one line. The file has to be right, and what the line says is no secret.
            let texts = if key == "step_costs" { vec!["row=1.6,pass=10.9"] } else { vec![PRIVATE, file.to_str().unwrap()] };
            for text in texts {
                let flag = arg.get_long().map(|long| format!("--{long}={text}"));
                let argv: Vec<&str> = match &flag {
                    Some(flag) => vec!["m.splug", flag],
                    None => vec![text],
                };
                let Ok(given) = root.clone().try_get_matches_from(["sparkplug", "serve"].iter().chain(&argv)) else { continue };
                let (name, given) = given.subcommand().unwrap();
                let all = flags(&root, name, given);
                assert!(all[&key] == json!("set") || all[&key] == json!(["set"]), "{key}: {}", all[&key]);
                let all = Value::from(all).to_string();
                assert!(!all.contains(PRIVATE) && !all.contains("10.9"), "{key}: {all}");
                tried.insert(key.clone());
            }
        }
        for key in ["artifact", "host", "served_model_name", "api_key", "otlp_endpoint", "self_check", "step_costs", "trace_out", "ssd_cache", "config"] {
            assert!(tried.contains(key), "{key} was not tried: {tried:?}");
        }
    }
}
