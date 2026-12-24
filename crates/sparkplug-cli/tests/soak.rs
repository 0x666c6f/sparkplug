//! `deploy/soak/soak.py` against the real binary, on the reference backend and the tiny model: the clients, the
//! accidents and the restarts of the 30-minute soak in half a minute, so that a flag, a series or an exit code that
//! changes fails here and not at the end of a night. `SPARKPLUG_SOAK_MINUTES=5` makes it the soak for a machine
//! without a GPU (docs/OPS_DEPLOY.md §11).
mod common;

use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;

use common::{faulty_artifact, fixture, http_post, long_answer, s, stderr, stdout, turn, Server};
use serde_json::Value;

const SCRIPT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../deploy/soak/soak.py");

/// The soak of `artifact` with `minutes` of steady load; its files go to `out`. A short one has half the clients: a stop
/// saves a conversation for each, and a disk that builds keep busy needs two seconds for one.
fn soak(artifact: &Path, out: &Path, minutes: &str) -> Command {
    let clients = if minutes.parse::<f64>().unwrap() < 1.0 { "4" } else { "8" };
    let mut c = Command::new("python3");
    c.args(["-IB", SCRIPT, s(artifact), "--sparkplug", env!("CARGO_BIN_EXE_sparkplug"), "--minutes", minutes, "--clients", clients, "--out", s(out)]);
    c.args(["--", "--max-context", "4096", "--checkpoint-budget", "64MiB", "--ram-tier", "64MiB"]);
    c
}

/// What was looked at, and what came of it: `ok`, `note` or `FAIL`.
fn verdicts(out: &Path) -> Vec<(String, String)> {
    let result = std::fs::read_to_string(out.join("soak.json")).unwrap();
    let result: Value = serde_json::from_str(&result).unwrap();
    let text = |v: &Value| v.as_str().unwrap().to_owned();
    result["checks"].as_array().unwrap().iter().map(|c| (text(&c["check"]), text(&c["verdict"]))).collect()
}

#[test]
fn a_server_lives_through_everything_at_once() {
    let minutes = std::env::var("SPARKPLUG_SOAK_MINUTES").unwrap_or("0.4".into());
    let dir = tempfile::tempdir().unwrap();
    let o = soak(&fixture().artifact, dir.path(), &minutes).output().unwrap();
    print!("{}", stdout(&o));
    assert_eq!(o.status.code(), Some(0), "{}\n{}", stdout(&o), stderr(&o));
    let verdicts = verdicts(dir.path());
    assert!(verdicts.iter().all(|(_, v)| v != "FAIL"), "{verdicts:?}");
    let found = |what: &str, held: bool| verdicts.iter().any(|(name, v)| name == what && (v == "ok" || !held));
    for looked_at in ["errors", "invariants", "committed memory", "self-checks", "trace collector", "drain", "streams in a drain"] {
        assert!(found(looked_at, true), "{looked_at}: {verdicts:?}");
    }
    for looked_at in ["answers after a restart", "answers after a kill"] {
        assert!(found(looked_at, true), "{looked_at}: {verdicts:?}");
    }
    // No more than notes where the disk has less room than the SSD prefix cache leaves free.
    for looked_at in ["full disk", "prefix cache after a restart", "prefix cache after a kill"] {
        assert!(found(looked_at, false), "{looked_at}: {verdicts:?}");
    }
}

/// Runs a soak and shows each of its lines to `see`. Its exit code, and all that it said.
fn watch(mut soak: Command, mut see: impl FnMut(&str)) -> (Option<i32>, String) {
    let mut running = soak.stdout(Stdio::piped()).spawn().unwrap();
    let mut said = String::new();
    for line in BufReader::new(running.stdout.take().unwrap()).lines().map_while(Result::ok) {
        said.extend([line.as_str(), "\n"]);
        see(&line);
    }
    (running.wait().unwrap().code(), said)
}

/// A soak that cannot fail says nothing. In the middle of this one the server begins to give other answers.
#[test]
fn a_soak_of_a_server_that_goes_wrong_fails() {
    let dir = tempfile::tempdir().unwrap();
    let (artifact, out) = (dir.path().join("tiny.splug"), dir.path().join("out"));
    std::fs::copy(&fixture().artifact, &artifact).unwrap();
    let (code, said) = watch(soak(&artifact, &out, "0.2"), |line| {
        if line.contains("server 1 is ready") {
            turn(&artifact);
        }
    });
    assert_eq!(code, Some(1), "{said}");
    assert!(verdicts(&out).contains(&("the server lives".into(), "FAIL".into())), "{said}");
    assert!(said.contains("exit code 9: sparkplug: the self-check failed: the answer to the prompt"), "{said}");
}

/// The server can be gone in the middle of a request of the soak. That is a result too.
#[test]
fn a_soak_whose_server_is_killed_says_so() {
    let dir = tempfile::tempdir().unwrap();
    let mut server = None;
    let (code, said) = watch(soak(&fixture().artifact, dir.path(), "0.1"), |line| {
        if line.contains("server 1 is ready") {
            server = line.rsplit(' ').next().and_then(|pid| pid.parse().ok());
        }
        if line.ends_with("somebody asks for a self-check") {
            // SAFETY: a signal to a process that the soak has started and has not waited for.
            assert_eq!(unsafe { libc::kill(server.expect("the soak names its process"), libc::SIGKILL) }, 0);
        }
    });
    assert_eq!(code, Some(1), "{said}");
    assert!(verdicts(dir.path()).contains(&("the server lives".into(), "FAIL".into())), "{said}");
    assert!(said.contains("server 1, signal 9: no reason given"), "{said}");
}

/// A failed server ends within 10 s, also if something on its way out hangs: here the flight record, which goes into a pipe
/// that is full. It said nothing then of what had failed. Beside the soaks, which take longer than these 10 s.
#[test]
fn a_fault_is_said_also_where_the_way_out_hangs() {
    let dir = tempfile::tempdir().unwrap();
    let pipe = dir.path().join("trace.jsonl");
    let path = std::ffi::CString::new(s(&pipe)).unwrap();
    // SAFETY: the path is a string that lives until the call returns.
    assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);
    let mut nobody_reads = std::fs::File::options().read(true).write(true).custom_flags(libc::O_NONBLOCK).open(&pipe).unwrap();
    let mut srv = Server::try_start_on(&faulty_artifact(dir.path()), &["--trace-out", s(&pipe)]).unwrap_or_else(|e| panic!("{e:?}"));
    while nobody_reads.write(b"x").is_ok() {}
    for _ in 0..4 {
        assert_eq!(http_post(&srv.addr, "/v1/chat/completions", &long_answer(1, false)).0, 500);
    }
    assert_eq!(srv.wait(Duration::from_secs(60)), Some(9), "{}", srv.log.join("\n"));
    let log = srv.log.join("\n");
    assert!(log.contains("sparkplug: the device did not shut down within 10 s of its fault"), "nothing hung: {log}");
    assert!(log.contains("sparkplug: the engine failed: non-finite logits, again and again"), "{log}");
}
