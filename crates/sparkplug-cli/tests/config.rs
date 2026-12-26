//! `--config FILE` with the real binary (API_AND_CLI.md §1.1): flag, then environment, then file,
//! then built-in default. What a file may contain is tested in `src/config.rs`.
mod common;

use std::path::{Path, PathBuf};
use std::time::Duration;

use common::{bin, code, fixture, run, s, stderr, stdout, Server};
use serde_json::Value;

fn write(dir: &Path, text: &str) -> PathBuf {
    let path = dir.join("sparkplug.toml");
    std::fs::write(&path, text).unwrap();
    path
}

/// One flag, given in each of the four places in turn: the nearest one counts.
#[test]
fn flag_then_environment_then_file_then_default() {
    let dir = tempfile::tempdir().unwrap();
    let file = write(
        dir.path(),
        &format!("[run]\nartifact = {:?}\nraw = true\nprompt = \"The quick brown fox\"\ntemperature = 0\nmax_tokens = 12\nmtp_k = 0\n", fixture().artifact),
    );
    let mode = |variable: Option<&str>, args: &[&str]| {
        let mut c = bin();
        if let Some(k) = variable {
            c.env("SPARKPLUG_MTP_K", k);
        }
        let o = c.args(["run", "--json", "--config", s(&file)]).args(args).output().unwrap();
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        let v: Value = serde_json::from_slice(&o.stdout).unwrap();
        assert_eq!(v["usage"]["completion_tokens"], if args.contains(&"--max-tokens") { 9 } else { 12 });
        v["timings"]["mode"].as_str().unwrap().to_string()
    };
    assert_eq!(mode(None, &[]), "lossless_k0", "the file's");
    assert_eq!(mode(Some("2"), &[]), "speculative", "the variable's");
    assert_eq!(mode(Some("2"), &["--mtp-k", "0"]), "lossless_k0", "the flag's");
    assert_eq!(mode(None, &["--mtp-k=2", "--max-tokens", "9"]), "speculative", "the flag's");
    std::fs::write(&file, std::fs::read_to_string(&file).unwrap().replace("mtp_k = 0\n", "")).unwrap();
    assert_eq!(mode(None, &[]), "speculative", "the default");
}

/// A server that gets everything from the file but what the test overrides, and says so.
#[test]
fn serve_starts_from_the_file_and_names_what_the_environment_overrides() {
    let dir = tempfile::tempdir().unwrap();
    let file = write(
        dir.path(),
        "log_level = \"error\" # SPARKPLUG_LOG_LEVEL of the test wins\n\n[serve]\nserved_model_name = [\"spark\", \"nano\"]\nmax_context = 4096\nwarmup = true\napi_key = \"s3cret\"\n\n[run]\nmax_tokens = 3\n",
    );
    let server = Server::start(&["--config", s(&file)]);
    let line = server.log.iter().find(|l| l.contains("sparkplug.toml")).unwrap_or_else(|| panic!("{:?}", server.log)).clone();
    assert!(line.contains("[serve] sets served_model_name, warmup, api_key"), "max_context is typed, max_tokens is run's: {line}");
    assert!(line.contains("the environment overrides log_level (SPARKPLUG_LOG_LEVEL)"), "{line}");
    assert!(!server.log.iter().any(|l| l.contains("s3cret")), "{:?}", server.log);
    assert_eq!(server.get("/v1/models").0, 401, "the key of the file");
    let body = {
        use std::io::{Read, Write};
        let mut c = std::net::TcpStream::connect(&server.addr).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        write!(c, "GET /v1/models HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer s3cret\r\nConnection: close\r\n\r\n").unwrap();
        let mut r = String::new();
        c.read_to_string(&mut r).unwrap();
        r
    };
    assert!(body.contains("\"id\":\"spark\"") && body.contains("\"id\":\"nano\"") && body.contains("\"max_model_len\":1024"), "{body}");
}

#[test]
fn the_variable_names_the_file_and_help_needs_none() {
    let dir = tempfile::tempdir().unwrap();
    let file = write(dir.path(), "[serve]\nport = \"eight thousand\"\n");
    let with = |path: &Path, args: &[&str]| bin().env("SPARKPLUG_CONFIG", path).args(args).output().unwrap();
    let o = with(&file, &["run", s(&fixture().artifact), "-p", "x"]);
    assert_eq!(code(&o), 2, "the whole file is checked, whichever command runs");
    assert!(stderr(&o).contains(&format!("{}:2: port: ", s(&file))), "{}", stderr(&o));
    let missing = dir.path().join("missing.toml");
    let o = with(&missing, &["run", s(&fixture().artifact), "-p", "x"]);
    assert_eq!(code(&o), 6, "{}", stderr(&o));
    assert!(stderr(&o).contains("missing.toml"), "{}", stderr(&o));
    for args in [&["--help"][..], &["serve", "--help"], &["--version"]] {
        let o = with(&missing, args);
        assert_eq!((code(&o), stderr(&o).as_str()), (0, ""), "{args:?}");
        assert!(stdout(&o).contains("sparkplug"));
    }
}

/// `deploy/systemd/sparkplug.toml.example` as it is shipped, with nothing typed but what this machine
/// needs: the tiny artifact and a free port.
#[test]
fn the_shipped_example_configures_serve() {
    let example = concat!(env!("CARGO_MANIFEST_DIR"), "/../../deploy/systemd/sparkplug.toml.example");
    let o = run(&["doctor", s(&fixture().artifact), "--port", "0", "--json", "--config", example]);
    assert_eq!(code(&o), 0, "{}{}", stdout(&o), stderr(&o));
    let server = Server::start(&["--config", example]);
    let line = server.log.iter().find(|l| l.contains("sparkplug.toml.example")).unwrap_or_else(|| panic!("{:?}", server.log));
    // `Server::start` types the rest: the artifact, --max-context and --checkpoint-budget.
    assert!(line.ends_with("[serve] sets served_model_name, max_concurrency, mtp_k, residency, mlock"), "{line}");
    assert_eq!(server.log.iter().position(|l| l == line), Some(0), "the first line of the log, as the example says: {:?}", server.log);
    let models = server.get("/v1/models").1;
    assert!(models.contains("\"id\":\"nemochonk-nano\"") && models.contains("\"id\":\"spark\""), "{models}");
}

/// What the example leaves commented out, a `#key = value` a line, is as good as the rest once the `#` is gone.
#[test]
fn what_the_shipped_example_leaves_out_works_as_well() {
    let dir = tempfile::tempdir().unwrap();
    let example = include_str!("../../../deploy/systemd/sparkplug.toml.example").replace("/var/cache/sparkplug", s(dir.path()));
    let left_out = |line: &&str| line.strip_prefix('#').is_some_and(|l| l.starts_with(|c: char| c.is_ascii_lowercase()) && l.contains(" = "));
    let keys: Vec<&str> = example.lines().filter(left_out).map(|l| l[1..].split(" = ").next().unwrap()).collect();
    assert_eq!(keys, ["ssd_cache", "ssd_cache_budget"]);
    let all: Vec<&str> = example.lines().map(|l| if left_out(&l) { &l[1..] } else { l }).collect();
    let file = dir.path().join("sparkplug.toml");
    std::fs::write(&file, all.join("\n")).unwrap();
    let server = Server::start(&["--config", s(&file)]);
    let sets = server.log.iter().find(|l| l.contains("[serve] sets")).unwrap_or_else(|| panic!("{:?}", server.log));
    assert!(keys.iter().all(|key| sets.contains(key)), "{sets}");
    assert!(server.log.iter().any(|l| l.contains("SSD prefix cache")), "{:?}", server.log);
}

/// `SPARKPLUG_NO_TELEMETRY=0` overrides the file, and that is all: it is no `--no-telemetry`, which excludes a collector.
#[test]
fn a_variable_that_is_off_excludes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let doctor = |variables: &[(&str, &str)], settings: &str, flags: &[&str]| {
        let file = write(dir.path(), &format!("[serve]\nport = 0\n{settings}\n"));
        let o = bin()
            .env("SPARKPLUG_LOG_LEVEL", "info")
            .envs(variables.iter().copied())
            .args(["doctor", s(&fixture().artifact), "--config", s(&file)])
            .args(flags)
            .output()
            .unwrap();
        (code(&o), stderr(&o))
    };
    let (off, on) = (("SPARKPLUG_NO_TELEMETRY", "0"), ("SPARKPLUG_NO_TELEMETRY", "1"));
    let (address, collector) = ("collector:4318", "otlp_endpoint = \"collector:4318\"");
    for (variables, settings, flags, says) in [
        (&[off][..], "", &["--otlp-endpoint", address][..], "[serve] sets port\n"),
        (&[off, ("SPARKPLUG_OTLP_ENDPOINT", address)], "", &[], "[serve] sets port\n"),
        (&[off], collector, &[], "[serve] sets port, otlp_endpoint\n"),
        (&[off], "no_telemetry = true", &["--otlp-endpoint", address], "[serve] sets port\n"),
        (&[off], "no_telemetry = true", &[], "[serve] sets port; the environment overrides no_telemetry (SPARKPLUG_NO_TELEMETRY)\n"),
        // The one that is on is stronger than the collector of the file, as the flag is.
        (&[on], collector, &[], "[serve] sets port\n"),
    ] {
        let (exit, said) = doctor(variables, settings, flags);
        assert!(exit == 0 && said.contains(says), "{variables:?} {settings:?} {flags:?}, exit {exit}: {said}");
    }
    let (exit, said) = doctor(&[on], "", &["--otlp-endpoint", address]);
    assert!(exit == 2 && said.contains("cannot be used with"), "exit {exit}: {said}");
    let (exit, said) = doctor(&[("SPARKPLUG_NO_TELEMETRY", "maybe")], "", &[]);
    assert!(exit == 2 && said.contains("invalid value 'maybe' for '--no-telemetry'"), "exit {exit}: {said}");
}

/// The report of `bench --suite cold-start` lists the flags its servers ran with. They get no others:
/// `[serve]` of the file is not read behind its back, and neither are the variables of the shell.
#[test]
fn the_servers_of_bench_run_with_the_flags_its_report_lists() {
    let dir = tempfile::tempdir().unwrap();
    let (report, trace, artifact) = (dir.path().join("report.json"), dir.path().join("trace.jsonl"), dir.path().join("own.splug"));
    std::fs::copy(&fixture().artifact, &artifact).unwrap();
    let bench = "[bench]\nsuite = \"cold-start\"\nwarm_passes = 1\nno_cold_disk = true\nmax_context = 1024\n";
    let file = write(dir.path(), &format!("{bench}\n[serve]\ntrace_out = {trace:?}\n"));
    let o = bin()
        .env("SPARKPLUG_CONFIG", &file)
        .envs([("SPARKPLUG_TRACE_OUT", s(&trace)), ("SPARKPLUG_WARMUP", "1"), ("SPARKPLUG_SELF_CHECK_RECORD", "1")])
        .args(["bench", s(&artifact), "--report", s(&report)])
        .output()
        .unwrap();
    assert_eq!(code(&o), 0, "{}\n{}", stdout(&o), stderr(&o));
    let r: Value = serde_json::from_slice(&std::fs::read(&report).unwrap()).unwrap();
    let argv: Vec<&str> = r["serve_argv"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
    assert!(argv.windows(2).any(|w| w == ["--max-context", "1024"]) && !argv.contains(&"--trace-out"), "{argv:?}");
    assert!(!trace.exists(), "a server of the bench wrote the trace of [serve]");
    assert!(!dir.path().join("own.selfcheck.json").exists(), "a server of the bench recorded known answers");
}

/// The flags in it are in use by then. The next start wants them again.
#[test]
fn nothing_is_written_over_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let text = "[serve]\nport = 0\n[run]\nmax_tokens = 2\n[bench]\nmax_context = 512\n";
    let file = write(dir.path(), text);
    let link = dir.path().join("link");
    std::os::unix::fs::symlink(&file, &link).unwrap();
    let artifact = s(&fixture().artifact);
    let cases = [
        (&["run", artifact, "-p", "hello"][..], "--trace-out"),
        (&["bench", artifact, "--suite", "decode"], "--trace-out"),
        (&["bench", artifact, "--suite", "decode"], "--report"),
        (&["serve", artifact], "--trace-out"),
    ];
    for (command, flag) in cases {
        for (named, written) in [(&file, &file), (&file, &link)] {
            let mut c = bin();
            c.env("SPARKPLUG_CONFIG", named).args(command).args([flag, s(written)]);
            // One that serves never ends by itself.
            let (exit, said) = Server::try_start(c).err().unwrap_or_else(|| panic!("{command:?} serves, and has written over its flags"));
            let says = format!("sparkplug: {flag} {}: this is also --config, and would overwrite it", s(written));
            assert_eq!((exit, said.as_str()), (Some(2), says.as_str()), "{command:?}");
            assert_eq!(std::fs::read_to_string(&file).unwrap(), text, "{command:?}");
        }
    }
    let o = run(&["doctor", artifact, "--config", s(&file), "--trace-out", s(&link)]);
    assert!(code(&o) == 2 && stdout(&o).contains("link: this is also --config, and would overwrite it"), "exit {}: {}", code(&o), stdout(&o));
}

#[test]
fn a_file_that_is_not_a_configuration_exits_2() {
    let dir = tempfile::tempdir().unwrap();
    for (text, says) in [
        (&b"[serve\nport = 1"[..], ":1: "),
        (b"[serve]\nport = 1\nport = 2", ":3: `port` is there twice (line 2)"),
        (b"[serve]\nmax_kontext = 1", ":2: there is no key `max_kontext` in [serve]; did you mean `max_context`?"),
        (b"\xff\xfe[\0", "UTF-8"),
    ] {
        let path = dir.path().join("sparkplug.toml");
        std::fs::write(&path, text).unwrap();
        let o = run(&["serve", s(&fixture().artifact), "--config", s(&path)]);
        assert_eq!(code(&o), 2, "{}", stderr(&o));
        assert!(stderr(&o).contains(says) && stderr(&o).contains(s(&path)), "{}", stderr(&o));
    }
}

#[test]
fn parallel_encode_and_grammar_cache_are_independent_opt_ins_in_debug_flags() {
    const GRAMMARS: (&str, &str, &str) = ("cache_grammars", "SPARKPLUG_CACHE_GRAMMARS", "--cache-grammars");
    const ENCODE: (&str, &str, &str) = ("parallel_encode", "SPARKPLUG_PARALLEL_ENCODE", "--parallel-encode");
    let dir = tempfile::tempdir().unwrap();
    // (TOML value, environment value, flag present, expected). Keep all existing grammar
    // cases while exercising both settings independently and with the same precedence.
    let grammar_cases = [
        (None, None, false, false),
        (Some(true), None, false, true),
        (Some(false), None, false, false),
        (Some(false), Some("1"), false, true),
        (Some(true), Some("0"), false, false),
        (Some(false), Some("0"), true, true),
    ];
    let encode_cases = [
        (None, None, false, false),
        (Some(true), Some("0"), false, false),
        (Some(false), Some("1"), false, true),
        (Some(true), None, false, true),
        (Some(false), Some("0"), true, true),
        (Some(false), None, false, false),
    ];

    for (grammar, encode) in grammar_cases.into_iter().zip(encode_cases) {
        let cases = [(GRAMMARS, grammar), (ENCODE, encode)];
        let mut command = bin();
        command.env_remove("SPARKPLUG_FORK_SUB_AGENTS");
        let mut settings = String::from("[serve]\n");
        let mut flags = Vec::new();
        for ((key, env, flag), (file, variable, typed, _)) in cases {
            if let Some(value) = file {
                settings.push_str(&format!("{key} = {value}\n"));
            }
            command.env_remove(env);
            if let Some(value) = variable {
                command.env(env, value);
            }
            if typed {
                flags.push(flag);
            }
        }
        let file = write(dir.path(), &settings);
        command.args([
            "serve",
            s(&fixture().artifact),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--max-context",
            "1024",
            "--checkpoint-budget",
            "64MiB",
            "--dashboard",
            "--config",
            s(&file),
        ]);
        command.args(flags);
        let server = Server::try_start(command).unwrap();
        let (status, text) = server.get("/debug/config");
        assert_eq!(status, 200, "{text}");
        let debug: Value = serde_json::from_str(&text).unwrap();
        for ((key, _, _), (_, _, _, expected)) in cases {
            assert_eq!(debug["flags"][key].as_bool(), Some(expected), "{grammar:?}, {encode:?}");
        }
        assert_eq!(debug["flags"]["fork_sub_agents"].as_bool(), Some(false));
    }
}
