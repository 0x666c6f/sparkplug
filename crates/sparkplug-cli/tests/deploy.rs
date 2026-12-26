//! The shipped deployment (`deploy/systemd/`) against the real binary. Nothing here repeats the
//! unit's settings: the tests read the unit and the environment example as systemd does and hand
//! what they say to `sparkplug serve`, so a flag, a value or an exit code that changes on one side
//! only fails here and not on a Spark.
mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use common::{
    bin, code, faulty_artifact, fixture, free_port, http_get_with, http_post, long_answer, metric, s, stderr, stdout, try_write_end, Running, Server,
};

const UNIT: &str = include_str!("../../../deploy/systemd/sparkplug.service");
const ENV_EXAMPLE: &str = include_str!("../../../deploy/systemd/sparkplug.env.example");
const DASHBOARD: &str = include_str!("../../../deploy/observability/grafana/sparkplug.json");
const RULES: &str = include_str!("../../../deploy/observability/prometheus/sparkplug.rules.yml");
const WAIT_READY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../deploy/systemd/sparkplug-wait-ready");

const GIB: f64 = (1u64 << 30) as f64;

type Env = BTreeMap<String, String>;

/// The values of `key=` in one section of the unit, in file order.
fn directives(section: &str, key: &str) -> Vec<&'static str> {
    let mut inside = false;
    let mut found = vec![];
    for line in UNIT.lines().map(str::trim) {
        if line.starts_with('[') {
            inside = line == format!("[{section}]");
        } else if let Some(value) = line.strip_prefix(key).and_then(|l| l.strip_prefix('=')) {
            if inside {
                found.push(value);
            }
        }
    }
    found
}

/// The one value of `key=` in `[Service]`.
fn service(key: &str) -> &'static str {
    match directives("Service", key)[..] {
        [one] => one,
        ref other => panic!("{key}= appears {} times in [Service]", other.len()),
    }
}

/// `KEY=VALUE`, with the quotes systemd takes off a value.
fn assignment(line: &str) -> (String, String) {
    let (key, value) = line.split_once('=').unwrap_or_else(|| panic!("not an assignment: {line:?}"));
    let value = value.strip_prefix('"').and_then(|v| v.strip_suffix('"')).unwrap_or(value);
    (key.to_string(), value.to_string())
}

/// What the example leaves commented out, for an operator to turn on: its `#SPARKPLUG_…=…` lines.
fn commented_examples() -> Vec<(String, String)> {
    ENV_EXAMPLE.lines().filter_map(|l| l.strip_prefix('#')).filter(|l| l.starts_with("SPARKPLUG_")).map(assignment).collect()
}

/// The environment of the service: the unit's `Environment=`, overridden by the environment file.
fn shipped_environment() -> Env {
    let mut env: Env = directives("Service", "Environment").into_iter().map(assignment).collect();
    env.extend(ENV_EXAMPLE.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).map(assignment));
    env
}

/// `ExecStart=` without its program, split as systemd splits it: a word `$VAR` becomes the words of
/// the variable's value, none if it is empty.
fn exec_start_args(env: &Env) -> Vec<String> {
    let mut words = service("ExecStart").split_whitespace();
    assert_eq!(words.next(), Some("/opt/sparkplug/bin/sparkplug"));
    words
        .flat_map(|w| match w.strip_prefix('$') {
            Some(var) => env[var].split_whitespace().map(str::to_string).collect(),
            None => vec![w.to_string()],
        })
        .collect()
}

/// `serve` as the unit runs it in `env`.
fn unit_command(env: &Env) -> Command {
    let mut c = bin();
    c.args(exec_start_args(env)).envs(env);
    c
}

/// `env` on this machine: the tiny artifact, and a port of the kernel's choosing.
fn here(mut env: Env) -> Env {
    env.insert("SPARKPLUG_MODEL".into(), s(&fixture().artifact).into());
    env.insert("SPARKPLUG_PORT".into(), "0".into());
    env
}

/// The unit's own readiness probe against `srv`, as `ExecStartPost=` runs it.
fn wait_ready(srv: &Server, env: &Env, seconds: &str) -> (i32, String) {
    let port = srv.addr.rsplit(':').next().unwrap();
    let o = Command::new(WAIT_READY).arg(seconds).envs(env).env("SPARKPLUG_PORT", port).stdin(Stdio::null()).output().unwrap();
    (code(&o), format!("{}{}", stdout(&o), stderr(&o)))
}

/// The point of this file: `systemctl start sparkplug` with the files as shipped. The server comes
/// up, the probe the unit waits on says so, the warm-up step has run, and `systemctl stop` ends in
/// exit 0.
#[test]
fn the_unit_as_shipped_starts_the_server_and_stops_it_cleanly() {
    let env = here(shipped_environment());
    let mut srv = Server::try_start(unit_command(&env)).unwrap_or_else(|(code, log)| panic!("the unit's command exits with {code:?}:\n{log}"));
    assert_eq!(srv.get("/healthz").0, 200);
    let (exit, said) = wait_ready(&srv, &env, "10");
    assert_eq!(exit, 0, "{said}");
    assert_eq!(metric(&srv.get("/metrics").1, "sparkplug_generation_tokens_total"), Some(1.0), "SPARKPLUG_WARMUP runs one decode step before ready");
    assert_eq!(service("KillSignal"), "SIGTERM");
    srv.signal(libc::SIGTERM);
    assert_eq!(srv.wait(Duration::from_secs(20)), Some(0), "{}", srv.log.join("\n"));
}

/// Every line of the example an operator may uncomment, all at once: the server starts with them
/// and does what they say.
#[test]
fn every_commented_example_works_when_it_is_uncommented() {
    let dir = tempfile::tempdir().unwrap();
    let mut env = here(shipped_environment());
    let examples = commented_examples();
    assert!(examples.len() >= 8, "{examples:?}");
    env.extend(examples);
    // What only the operator can fill in, and directories the unit creates (`LogsDirectory=`, `CacheDirectory=`).
    assert_eq!(env.insert("SPARKPLUG_API_KEY".into(), "s3cret".into()).as_deref(), Some(""));
    let (trace_out, ssd_cache) = (dir.path().join("trace.jsonl"), dir.path().join("prefix"));
    for (variable, unit_creates, here) in
        [("SPARKPLUG_TRACE_OUT", "/var/log/sparkplug/", &trace_out), ("SPARKPLUG_SSD_CACHE", "/var/cache/sparkplug/", &ssd_cache)]
    {
        let example = env.insert(variable.into(), s(here).into()).unwrap_or_else(|| panic!("no example of {variable}"));
        assert!(example.starts_with(unit_creates), "{variable}={example}");
    }
    assert_eq!((service("LogsDirectory"), service("CacheDirectory")), ("sparkplug", "sparkplug"));
    // Taken at the start, and this machine has other uses for it.
    assert!(env.insert("SPARKPLUG_RAM_TIER".into(), "64MiB".into()).is_some());

    let srv = Server::try_start(unit_command(&env)).unwrap_or_else(|(code, log)| panic!("serve exits with {code:?}:\n{log}"));
    assert_eq!(srv.get("/v1/models").0, 401, "the API key is on");
    let (status, models) = http_get_with(&srv.addr, "/v1/models", "Authorization: Bearer s3cret\r\n");
    assert_eq!(status, 200, "{models}");
    for name in ["nemochonk-nano", "spark"] {
        assert!(models.contains(&format!("\"id\":\"{name}\"")), "SPARKPLUG_EXTRA_ARGS serves both names: {models}");
    }
    assert!(trace_out.exists(), "SPARKPLUG_TRACE_OUT is written");
    let page = srv.get("/metrics").1;
    let is = |series: &str| metric(&page, series).unwrap_or_else(|| panic!("no {series} in\n{page}"));
    assert_eq!(is("sparkplug_ssd_prefix_cache_budget_bytes"), 64.0 * GIB, "SPARKPLUG_SSD_CACHE_BUDGET");
    assert_eq!(is("sparkplug_ssd_prefix_cache_write_rate_limit_bytes"), GIB / 4.0, "SPARKPLUG_SSD_CACHE_WRITE_RATE");
    assert_eq!(is("sparkplug_memory_reserve_bytes"), 2.0 * GIB, "SPARKPLUG_MEMORY_RESERVE");
}

/// A variable `serve` does not read is ignored without a word, so a renamed flag would silently
/// drop its setting: each one the deployment names has to be in `sparkplug serve --help`, where the
/// unit and the example send their reader.
#[test]
fn every_variable_of_the_deployment_is_one_serve_reads() {
    let o = bin().args(["serve", "--help"]).output().unwrap();
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let help = stdout(&o);
    let mut names: Vec<String> = shipped_environment().into_keys().chain(commented_examples().into_iter().map(|e| e.0)).collect();
    names.retain(|n| n.starts_with("SPARKPLUG_"));
    assert!(names.iter().any(|n| n == "SPARKPLUG_WARMUP") && names.iter().any(|n| n == "SPARKPLUG_STRICT_REQUESTS"), "{names:?}");
    for name in names {
        // Not a flag's: the unit expands it on its command line.
        if name == "SPARKPLUG_EXTRA_ARGS" {
            assert!(service("ExecStart").split_whitespace().any(|w| w == "$SPARKPLUG_EXTRA_ARGS"));
            continue;
        }
        assert!(help.contains(&format!("[env: {name}=")) || help.contains(&format!("[env: {name}]")), "serve reads no {name}:\n{help}");
    }
}

/// What the dashboard and the alert rules read is on the page of the program. The server's own tests check the
/// queries (`sparkplug-server`, `--test metrics`); some of the series come from outside that crate.
#[test]
fn every_series_the_dashboard_and_the_alerts_read_is_on_the_page() {
    let dir = tempfile::tempdir().unwrap();
    let mut env = here(shipped_environment());
    env.insert("SPARKPLUG_SSD_CACHE".into(), s(dir.path()).into());
    let srv = Server::try_start(unit_command(&env)).unwrap_or_else(|(code, log)| panic!("serve exits with {code:?}:\n{log}"));
    let (status, answer) = http_post(&srv.addr, "/v1/chat/completions", &long_answer(24, false));
    assert_eq!(status, 200, "{answer}");
    // The last step of an answer is counted after the answer has gone out.
    let idle = |page: &str| metric(page, "sparkplug_engine_state{state=\"ready\"}") == Some(1.0);
    let since = Instant::now();
    let mut page = srv.get("/metrics").1;
    while !idle(&page) {
        assert!(since.elapsed() < Duration::from_secs(20), "the engine is still busy with an answer that has ended");
        page = srv.get("/metrics").1;
    }
    let on_the_page = |series: &str| page.lines().any(|l| l.strip_prefix(series).is_some_and(|rest| rest.starts_with(['{', ' '])));
    let name = |text: &str| text.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect::<String>();
    let read: BTreeSet<String> = [DASHBOARD, RULES].iter().flat_map(|file| file.match_indices("sparkplug_").map(|(at, _)| name(&file[at..]))).collect();
    assert!(read.len() > 40 && read.contains("sparkplug_ssd_prefix_cache_writes_disabled"), "{read:?}");
    let missing: Vec<&String> = read.iter().filter(|series| !on_the_page(series)).collect();
    assert!(missing.is_empty(), "{missing:?} are not in\n{page}");
}

/// The unit's restart rules against the exit codes of API_AND_CLI.md §1.3: what a restart cannot
/// fix stays down, a device fault (9) and an unclassified failure (1) come back.
#[test]
fn the_unit_restarts_a_faulted_server_and_not_a_misconfigured_one() {
    assert_eq!(service("Restart"), "on-failure");
    let stay_down: Vec<i32> = service("RestartPreventExitStatus").split_whitespace().map(|c| c.parse().unwrap()).collect();
    assert_eq!(stay_down, [2, 3, 4, 5, 6, 7], "usage, artifact, device unsupported, memory, I/O, source mismatch");
    // Two of them as the binary really exits, from the unit's own command line.
    let exits = |env: &Env| match Server::try_start(unit_command(env)) {
        Err((exit, log)) => (exit.unwrap_or_else(|| panic!("neither listening nor gone:\n{log}")), log),
        Ok(_) => panic!("the server came up"),
    };
    let missing = fixture().dir.path().join("missing.splug");
    for (variable, value, exit) in [("SPARKPLUG_MODEL", s(&missing), 6), ("SPARKPLUG_WARMUP", "maybe", 2), ("SPARKPLUG_EXTRA_ARGS", "--no-such-flag", 2)] {
        let mut env = here(shipped_environment());
        env.insert(variable.into(), value.into());
        let (got, log) = exits(&env);
        assert_eq!(got, exit, "{variable}={value}: {log}");
        assert!(stay_down.contains(&got));
    }
    // A device that faults is worth another start: here in the warm-up step the unit asks for.
    let dir = tempfile::tempdir().unwrap();
    let mut env = here(shipped_environment());
    env.insert("SPARKPLUG_MODEL".into(), s(&faulty_artifact(dir.path())).into());
    let (got, log) = exits(&env);
    assert_eq!(got, 9, "{log}");
    assert!(!stay_down.contains(&got));
}

/// The probe watches the process it waits for (systemd names it in `$MAINPID`): when a start fails
/// after the server ran — a fault in the warm-up step — the probe ends with it, instead of
/// holding the restart back until its own limit. That limit is so long that three failed starts would never
/// fall inside the interval that bounds them.
#[test]
fn the_probe_gives_up_when_the_server_is_gone() {
    let env = here(shipped_environment());
    let probe = |pid: u32, seconds: &str| {
        // A port nobody listens on: the server is not up yet, or not any more.
        let mut c = Command::new(WAIT_READY);
        c.arg(seconds).envs(&env).env("SPARKPLUG_PORT", "1").env("MAINPID", pid.to_string()).stdin(Stdio::null());
        let t = Instant::now();
        let o = c.output().unwrap();
        (code(&o), stderr(&o), t.elapsed())
    };
    let mut gone = Command::new("true").spawn().unwrap();
    gone.wait().unwrap();
    let (exit, said, took) = probe(gone.id(), "60");
    assert_eq!(exit, 1, "{said}");
    assert!(said.contains("exited"), "{said}");
    assert!(took < Duration::from_secs(10), "{took:?}");
    // While the process lives, the probe waits for as long as it was told.
    let (exit, said, took) = probe(std::process::id(), "2");
    assert_eq!(exit, 1, "{said}");
    assert!(said.contains("not ready after 2 s"), "{said}");
    assert!(took >= Duration::from_secs(1), "{took:?}");
    // The bound the unit promises holds with room to spare: three such starts, each with the pause before it.
    let seconds = |section: &str, key: &str| directives(section, key).last().unwrap().parse::<u64>().unwrap();
    assert!(seconds("Unit", "StartLimitBurst") * (seconds("Service", "RestartSec") + 30) < seconds("Unit", "StartLimitIntervalSec"));
}

fn artifact_pipe(dir: &tempfile::TempDir) -> std::path::PathBuf {
    let pipe = dir.path().join("slow.splug");
    let path = std::ffi::CString::new(s(&pipe)).unwrap();
    // SAFETY: the path is a string that lives until the call returns.
    assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);
    pipe
}

// No unread stderr pipe to fill, no wait for EOF while a child is alive.
fn logged(command: &mut Command) -> (Running, File) {
    let log = tempfile::tempfile().unwrap();
    let child = command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(log.try_clone().unwrap()).spawn().unwrap();
    (Running(child), log)
}

fn tail(log: &File) -> String {
    use std::os::unix::fs::FileExt;
    let size = log.metadata().unwrap().len();
    let offset = size.saturating_sub(8192);
    let mut bytes = vec![0; (size - offset) as usize];
    log.read_exact_at(&mut bytes, offset).unwrap();
    String::from_utf8_lossy(&bytes).into_owned()
}

// The shipped Bash probe clears the reply on curl failure. It also sleeps on an early 200,
// so seeing a sleep alone would not prove it took the retry branch.
fn saw_retry(trace: &str) -> bool {
    let mut no_reply = false;
    for line in trace.split_inclusive('\n') {
        if let Some(code) = line.strip_prefix("+ code=") {
            no_reply = matches!(code, "\n" | "''\n");
        } else if no_reply && line == "+ sleep 1\n" {
            return true;
        }
    }
    false
}

// An xtrace line showing the call to fail is not the diagnostic itself.
fn probe_message(trace: &str) -> &str {
    trace.lines().rev().find(|line| line.starts_with("sparkplug-wait-ready: ")).unwrap_or("no probe diagnostic")
}

#[test]
fn the_probe_must_retry_after_a_failed_lookup() {
    assert!(!saw_retry("+ sleep 1\n+ code=\n"));
    assert!(!saw_retry("+ code=200\n+ sleep 1\n"));
    assert!(!saw_retry("+ code=\n+ code=200\n+ sleep 1\n"));
    assert!(saw_retry("+ code=''\n+ sleep 1\n"));
    assert!(!saw_retry("+ code=\n+ sleep 1"));
    assert!(saw_retry("+ code=\n+ (( waited >= limit ))\n+ sleep 1\n"));
    assert_eq!(probe_message("+ echo 'sparkplug-wait-ready: exited'\n"), "no probe diagnostic");
}

#[test]
fn an_exit_before_fifo_handoff_keeps_its_status_and_diagnostic() {
    let dir = tempfile::tempdir().unwrap();
    let pipe = artifact_pipe(&dir);
    let (mut child, log) = logged(Command::new("cat").arg(dir.path().join("absent")));
    // Make the exit observable before the first poll, even at a zero deadline.
    assert!(child.wait(Duration::from_secs(10)).is_some_and(|code| code != 0));
    let status = child.0.try_wait().unwrap().unwrap();
    let error = try_write_end(&pipe, &mut child.0, Duration::ZERO).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::Other);
    assert!(error.to_string().contains(&status.to_string()), "{error}");
    assert!(tail(&log).contains("absent"));
}

#[test]
fn a_live_nonreader_times_out_and_is_stopped() {
    use std::io::Read;
    use std::os::fd::OwnedFd;
    use std::os::unix::net::UnixStream;
    let dir = tempfile::tempdir().unwrap();
    let pipe = artifact_pipe(&dir);
    let (input, mut held) = UnixStream::pair().unwrap();
    let mut child = Running(Command::new("cat").stdin(OwnedFd::from(input)).stdout(Stdio::null()).spawn().unwrap());
    let missing = try_write_end(&dir.path().join("missing"), &mut child.0, Duration::ZERO).unwrap_err();
    assert_eq!(missing.kind(), std::io::ErrorKind::NotFound);
    let error = try_write_end(&pipe, &mut child.0, Duration::ZERO).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::TimedOut);
    assert!(child.0.try_wait().unwrap().is_none());
    drop(child);
    held.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    assert_eq!(held.read(&mut [0]).unwrap(), 0, "the reader still holds its input");
}

#[test]
fn a_fifo_reader_waits_for_the_writer_to_close() {
    let dir = tempfile::tempdir().unwrap();
    let pipe = artifact_pipe(&dir);
    let (mut child, log) = logged(Command::new("cat").arg(&pipe));
    let writer = try_write_end(&pipe, &mut child.0, common::HANGS).unwrap();
    assert!(child.0.try_wait().unwrap().is_none());
    drop(writer);
    assert_eq!(child.wait(Duration::from_secs(10)), Some(0), "{}", tail(&log));
}

/// A server still reading its artifact when the probe first looks. Only this test can give it EOF.
#[test]
fn the_probe_gives_up_when_the_server_dies_while_it_waits() {
    let dir = tempfile::tempdir().unwrap();
    let pipe = artifact_pipe(&dir);
    let mut env = shipped_environment();
    env.insert("SPARKPLUG_MODEL".into(), s(&pipe).into());
    let port = free_port();
    env.insert("SPARKPLUG_PORT".into(), port.to_string());
    let (mut server, server_log) = logged(&mut unit_command(&env));
    let artifact = try_write_end(&pipe, &mut server.0, common::HANGS).unwrap_or_else(|e| panic!("serve on port {port}: {e}\n{}", tail(&server_log)));
    let pid = server.0.id();
    let mut command = Command::new(WAIT_READY);
    // Observe the actual probe and curl, with no inherited shell startup file or trace options.
    command.env_clear().env("PATH", std::env::var_os("PATH").unwrap()).envs(&env);
    command.arg("60").env("MAINPID", pid.to_string()).env("SHELLOPTS", "xtrace");
    let (mut probe, probe_log) = logged(&mut command);
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let trace = tail(&probe_log);
        if let Some(status) = server.0.try_wait().unwrap() {
            panic!("serve exited before FIFO release: {status}\n{}", tail(&server_log));
        }
        if let Some(status) = probe.0.try_wait().unwrap() {
            panic!("probe exited before FIFO release: {status}\n{}", probe_message(&tail(&probe_log)));
        }
        assert!(Instant::now() < deadline, "no failed readiness lookup followed by a retry, pid {pid}, port {port}");
        if saw_retry(&trace) {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    drop(artifact);
    assert_eq!(server.wait(common::HANGS), Some(3), "an empty artifact\n{}", tail(&server_log));
    let t = Instant::now();
    let exit = probe.wait(Duration::from_secs(30));
    let took = t.elapsed();
    let said = tail(&probe_log);
    assert!(tail(&server_log).contains("shorter than a .splug header"), "{}", tail(&server_log));
    assert_eq!(exit, Some(1), "{}", probe_message(&said));
    assert_eq!(probe_message(&said), format!("sparkplug-wait-ready: the server (pid {pid}) exited before it was ready"));
    assert!(took < Duration::from_secs(30), "{took:?}");
}

/// The unit's time limits leave room for what they bound: the end of a server before SIGKILL, also of one whose
/// engine hangs at the worst moment (the grace, twenty seconds to save, five for the self-check, two until nobody
/// waits for the engine any more, and ten for the process to end), and the readiness probe before the start times out.
#[test]
fn the_units_time_limits_leave_room_for_what_they_bound() {
    let seconds = |v: &str| v.parse::<u64>().unwrap_or_else(|_| panic!("{v:?} is not a number of seconds"));
    let unit_only: Env = directives("Service", "Environment").into_iter().map(assignment).collect();
    for env in [unit_only, shipped_environment()] {
        let grace = seconds(&env["SPARKPLUG_SHUTDOWN_GRACE"]);
        assert!(seconds(service("TimeoutStopSec")) >= grace + 40, "a drain of {grace} s may be cut short");
    }
    let mut probe = service("ExecStartPost").split_whitespace();
    assert_eq!(probe.next(), Some("/opt/sparkplug/bin/sparkplug-wait-ready"));
    assert!(seconds(probe.next().unwrap()) < seconds(service("TimeoutStartSec")));
}
