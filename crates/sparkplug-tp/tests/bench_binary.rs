//! The `sparkplug-tp-bench` binary as a user runs it: two processes over 127.0.0.1 started by
//! one command, the `--listen` / `--connect` pair of the two-machine setup, the mock fabric, the
//! RDMA data plane on mock adapters, what is said without an adapter, and `devinfo`. The numbers are not checked, only that every case ran, every
//! exchange passed its bit-for-bit check and the output has the documented shape: timing belongs
//! to a quiet machine and a release build (docs/V2_RDMA_TRANSPORT.md).
#![cfg(target_os = "linux")]

use std::io::{BufRead, BufReader, Read};
use std::process::{Child, Command, Output, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const BENCH: &str = env!("CARGO_BIN_EXE_sparkplug-tp-bench");
/// Bound of every run here; a healthy one takes well under a second.
const DEADLINE: Duration = Duration::from_secs(120);

/// Waits for `child` until [`DEADLINE`]; kills it after.
fn wait(mut child: Child, what: &str) -> Output {
    let start = Instant::now();
    loop {
        match child.try_wait().expect("try_wait") {
            Some(_) => return child.wait_with_output().expect("the output of a finished child"),
            None if start.elapsed() < DEADLINE => std::thread::sleep(Duration::from_millis(5)),
            None => {
                let _ = child.kill();
                let out = child.wait_with_output().expect("the output of a killed child");
                panic!("{what} did not finish within {DEADLINE:?}; stderr:\n{}", String::from_utf8_lossy(&out.stderr));
            }
        }
    }
}

fn start(args: &[&str]) -> Child {
    Command::new(BENCH).args(args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().expect("sparkplug-tp-bench starts")
}

fn run(args: &[&str]) -> Output {
    wait(start(args), &format!("sparkplug-tp-bench {}", args.join(" ")))
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// The raw value of `key` in a flat JSON object line: a number, `null` or a quoted string.
fn field<'a>(line: &'a str, key: &str) -> &'a str {
    let tag = format!("\"{key}\":");
    let at = line.find(&tag).unwrap_or_else(|| panic!("no {key:?} in {line}")) + tag.len();
    let rest = &line[at..];
    let end = rest.find([',', '}']).unwrap_or_else(|| panic!("unterminated {key:?} in {line}"));
    &rest[..end]
}

fn number(line: &str, key: &str) -> f64 {
    field(line, key).parse().unwrap_or_else(|_| panic!("{key:?} is not a number in {line}"))
}

/// One JSON line per row, each a flat object with the documented fields in a sane order.
fn rows(out: &Output) -> Vec<String> {
    let stdout = text(&out.stdout);
    let rows: Vec<String> = stdout.lines().map(str::to_owned).collect();
    for row in &rows {
        assert!(row.starts_with('{') && row.ends_with('}'), "not a JSON object: {row}");
        let (min, p50, p90, p99, p999, max) =
            (number(row, "min_us"), number(row, "p50_us"), number(row, "p90_us"), number(row, "p99_us"), number(row, "p999_us"), number(row, "max_us"));
        assert!(0.0 < min && min <= p50 && p50 <= p90 && p90 <= p99 && p99 <= p999 && p999 <= max, "percentiles out of order: {row}");
        let mean = number(row, "mean_us");
        assert!(min <= mean && mean <= max, "{row}");
        let rate = number(row, "gbit_s_p50");
        let expected = number(row, "bytes") * 8.0 / (p50 * 1_000.0);
        assert!((rate - expected).abs() <= 1e-3 * expected.max(1.0) + 2e-3, "Gb/s is not bytes over p50: {row}");
    }
    rows
}

fn assert_success(out: &Output, what: &str) {
    assert!(out.status.success(), "{what} failed with {}; stderr:\n{}\nstdout:\n{}", out.status, text(&out.stderr), text(&out.stdout));
}

#[test]
fn one_command_measures_both_patterns_between_two_processes() {
    for recv in ["spin", "block"] {
        let out = run(&["--json", "--sizes", "4,36864", "--iters", "60", "--warmup", "6", "--recv", recv, "--spin-us", "50", "--timeout-ms", "30000"]);
        assert_success(&out, recv);
        let rows = rows(&out);
        let shape: Vec<(String, String)> = rows.iter().map(|r| (field(r, "pattern").to_owned(), field(r, "bytes").to_owned())).collect();
        let expected: Vec<(String, String)> = [("\"pingpong\"", "4"), ("\"pingpong\"", "36864"), ("\"allreduce\"", "4"), ("\"allreduce\"", "36864")]
            .iter()
            .map(|(p, b)| (p.to_string(), b.to_string()))
            .collect();
        assert_eq!(shape, expected, "{recv}");
        for row in &rows {
            assert_eq!((field(row, "transport"), field(row, "iters"), field(row, "warmup")), ("\"tcp\"", "60", "6"), "{row}");
            assert_eq!((field(row, "recv"), field(row, "spin_us")), (format!("\"{recv}\"").as_str(), "50"), "{row}");
            assert_eq!((field(row, "posting"), field(row, "idle")), ("null", "null"), "{row}");
        }
    }
}

#[test]
fn the_table_says_what_was_measured() {
    let out = run(&["--sizes", "1536", "--iters", "40", "--warmup", "4", "--pattern", "allreduce", "--recv", "block", "--spin-us", "forever"]);
    assert_success(&out, "the table");
    let stdout = text(&out.stdout);
    for needle in [
        "tcp between two processes over 127.0.0.1:",
        "sleeps in recv",
        "spins for the whole wait",
        "load average at start",
        "checked bit for bit",
        "p99.9",
        "Gb/s",
    ] {
        assert!(stdout.contains(needle), "{needle:?} missing from:\n{stdout}");
    }
    let row = stdout.lines().find(|l| l.starts_with("allreduce")).unwrap_or_else(|| panic!("no allreduce row in:\n{stdout}"));
    let columns: Vec<&str> = row.split_whitespace().collect();
    assert_eq!((columns.len(), columns[1], columns[2]), (11, "1536", "40"), "{row}");
}

/// Starts a rank 0 that listens on a free port of 127.0.0.1. Returns it with the address it
/// prints first on stderr and a thread that collects the rest of its stderr; the line is read on
/// that thread, so a leader that says nothing fails the test instead of hanging it.
fn listen(plan: &[&str]) -> (Child, String, std::thread::JoinHandle<String>) {
    let mut leader = start(&[&["--listen", "127.0.0.1:0"], plan].concat());
    let stderr = leader.stderr.take().expect("piped stderr");
    let (lines, first) = mpsc::channel();
    let reader = std::thread::spawn(move || {
        let mut stderr = BufReader::new(stderr);
        let mut line = String::new();
        let _ = stderr.read_line(&mut line);
        let _ = lines.send(line);
        let mut rest = String::new();
        let _ = stderr.read_to_string(&mut rest);
        rest
    });
    let Ok(line) = first.recv_timeout(DEADLINE) else {
        let _ = leader.kill();
        let _ = leader.wait();
        panic!("the leader did not say where it listens within {DEADLINE:?}");
    };
    let Some(addr) = line.trim().strip_prefix("listening on ").map(str::to_owned) else {
        let _ = leader.kill();
        let _ = leader.wait();
        panic!("unexpected first line {line:?}; then:\n{}", reader.join().unwrap_or_default());
    };
    assert!(addr.starts_with("127.0.0.1:") && !addr.ends_with(":0"), "{addr}");
    (leader, addr, reader)
}

#[test]
fn a_listening_rank_and_a_dialing_rank_measure_together() {
    let plan = ["--json", "--sizes", "4,9216", "--iters", "50", "--warmup", "5", "--recv", "block", "--spin-us", "100", "--timeout-ms", "30000"];
    let (leader, addr, leader_stderr) = listen(&plan);
    let follower = run(&[&["--connect", addr.as_str()], &plan[..]].concat());
    let leader = wait(leader, "the leader");
    let leader_stderr = leader_stderr.join().expect("the stderr reader");
    assert!(leader.status.success(), "the leader failed with {}:\n{leader_stderr}", leader.status);
    assert_success(&follower, "the follower");
    let (ours, theirs) = (rows(&leader), rows(&follower));
    let patterns = |rows: &[String]| rows.iter().map(|r| format!("{} {}", field(r, "pattern"), field(r, "bytes"))).collect::<Vec<_>>();
    assert_eq!(patterns(&ours), ["\"pingpong\" 4", "\"pingpong\" 9216", "\"allreduce\" 4", "\"allreduce\" 9216"]);
    // Rank 1 only echoes in ping-pong. Of the all-reduce both ranks have the samples: the mean of their two calls.
    assert_eq!(patterns(&theirs), ["\"allreduce\" 4", "\"allreduce\" 9216"]);
}

/// A CPU that this process may run on, so that a rank can be pinned to it.
fn a_cpu() -> String {
    let status = std::fs::read_to_string("/proc/self/status").expect("/proc/self/status");
    let allowed = status.lines().find_map(|line| line.strip_prefix("Cpus_allowed_list:")).expect("the CPUs of this process");
    allowed.trim().split([',', '-']).next().expect("a CPU").to_owned()
}

/// The line of the pins had rank 0 for whoever printed it. A rank 1 that dialed, pinned to CPU 3, said
/// "rank 0 main 3, receive -, rank 1 unpinned": of itself that it was not pinned, and its own pin of the other.
#[test]
fn a_rank_says_whose_pins_it_knows() {
    let cpu = a_cpu();
    let pins = |out: &Output| text(&out.stdout).lines().find(|line| line.starts_with("pins: ")).map(str::to_owned).unwrap_or_default();
    let plan = ["--sizes", "4", "--iters", "20", "--pattern", "allreduce", "--recv", "block", "--timeout-ms", "30000"];
    let (leader, addr, leader_stderr) = listen(&plan);
    let follower = run(&[&["--connect", addr.as_str(), "--pin", cpu.as_str()], &plan[..]].concat());
    let leader = wait(leader, "the leader");
    let leader_stderr = leader_stderr.join().expect("the stderr reader");
    assert!(leader.status.success(), "the leader failed with {}:\n{leader_stderr}", leader.status);
    assert_success(&follower, "the follower");
    assert_eq!(pins(&follower), format!("pins: rank 1 main {cpu}, receive -, rank 0 as its own run says; timeout 30000 ms"));
    assert_eq!(pins(&leader), "pins: rank 0 unpinned, rank 1 as its own run says; timeout 30000 ms");
    // One command knows both, and names no thread that a rank does not have.
    let both = run(&["--transport", "mock", "--sizes", "4", "--iters", "20", "--pin", &cpu, "--peer-pin", &cpu]);
    assert_success(&both, "mock");
    assert_eq!(pins(&both), format!("pins: rank 0 main {cpu}, rank 1 main {cpu}; timeout 10000 ms"));
    let both = run(&["--sizes", "4", "--iters", "20", "--peer-pin", &format!("{cpu},{cpu}")]);
    assert_success(&both, "tcp");
    assert_eq!(pins(&both), format!("pins: rank 0 unpinned, rank 1 main {cpu}, receive {cpu}; timeout 10000 ms"));
}

#[test]
fn ranks_with_different_plans_refuse_each_other() {
    let (leader, addr, leader_stderr) = listen(&["--sizes", "4", "--iters", "50", "--json"]);
    // One more iteration on the follower: another plan, another digest.
    let follower = run(&["--connect", &addr, "--sizes", "4", "--iters", "51", "--json", "--timeout-ms", "5000"]);
    let leader = wait(leader, "the leader");
    let leader_stderr = leader_stderr.join().expect("the stderr reader");
    let follower_stderr = text(&follower.stderr);
    assert_eq!((leader.status.code(), follower.status.code()), (Some(1), Some(1)), "leader:\n{leader_stderr}\nfollower:\n{follower_stderr}");
    assert!(follower_stderr.contains("the digest differs"), "{follower_stderr}");
    assert!(leader_stderr.contains("the digest differs"), "{leader_stderr}");
    assert!(follower.stdout.is_empty() && leader.stdout.is_empty(), "no case may run");
}

#[test]
fn the_mock_fabric_runs_without_a_network() {
    let out = run(&["--transport", "mock", "--json", "--sizes", "4,147456", "--iters", "30", "--warmup", "3"]);
    assert_success(&out, "mock");
    let rows = rows(&out);
    assert_eq!(rows.len(), 4, "{rows:?}");
    for row in &rows {
        assert_eq!((field(row, "transport"), field(row, "recv"), field(row, "spin_us")), ("\"mock\"", "null", "null"), "{row}");
    }
    let refused = run(&["--transport", "mock", "--connect", "127.0.0.1:9"]);
    assert_eq!(refused.status.code(), Some(1));
    assert!(text(&refused.stderr).contains("both ranks in this process"), "{}", text(&refused.stderr));
}

/// Without an adapter that is up, or without the feature, `--transport rdma` prints what there is
/// and why that is not enough; with one it measures.
#[test]
fn rdma_measures_on_an_adapter_or_says_what_is_missing() {
    let devinfo = run(&["devinfo"]);
    assert_success(&devinfo, "devinfo");
    let report = text(&devinfo.stdout);
    // With the feature: the PCIe scan and the verbs devices; without: the provider probe.
    let expected = if cfg!(feature = "rdma") { "PCIe functions of vendor 0x15b3" } else { "plan for two ranks" };
    assert!(report.contains(expected), "{report}");

    let rdma = run(&["--transport", "rdma", "--sizes", "4", "--iters", "50", "--warmup", "5", "--json"]);
    if rdma.status.success() {
        assert!(report.contains("rails that are up: ro"), "{report}");
        assert_eq!(rows(&rdma).len(), 2);
    } else {
        let why = text(&rdma.stderr);
        assert_eq!(rdma.status.code(), Some(2), "{why}");
        assert!(why.contains(if cfg!(feature = "rdma") { "no ConnectX-7 port is up" } else { "rebuild with `--features rdma`" }), "{why}");
        assert_eq!(text(&rdma.stdout), report, "--transport rdma prints the same probe");
    }
}

/// The data plane between two processes gets as far as this machine lets it: the rail is looked
/// for on the real libibverbs, and both ranks end with the reason.
#[cfg(feature = "rdma")]
#[test]
fn a_rail_that_is_not_there_is_an_error_of_the_run() {
    let out = run(&["--transport", "rdma", "--rail", "nosuch0:1", "--sizes", "4", "--iters", "50"]);
    let why = text(&out.stderr);
    if out.status.code() == Some(2) {
        assert!(why.contains("NotFound"), "only a machine without libibverbs may refuse: {why}");
        return eprintln!("bench_binary: skipped the missing rail, libibverbs does not load here");
    }
    assert_eq!(out.status.code(), Some(1), "{why}");
    assert!(why.contains("nosuch0"), "{why}");
    assert_eq!(why.matches("no verbs device is called").count(), 2, "both ranks say so: {why}");
}

#[cfg(feature = "rdma")]
#[test]
fn the_rdma_data_plane_runs_on_mock_adapters() {
    for (posting, idle) in [("direct", "0"), ("proxy", "220")] {
        let plan = ["--transport", "rdma-mock", "--posting", posting, "--idle", idle];
        let out = run(&[&plan[..], &["--json", "--sizes", "4,36864", "--iters", "60", "--warmup", "6"]].concat());
        assert_success(&out, posting);
        let rows = rows(&out);
        assert_eq!(rows.len(), 4, "{rows:?}");
        for row in &rows {
            assert_eq!((field(row, "transport"), field(row, "recv"), field(row, "iters")), ("\"rdma-mock\"", "null", "60"), "{row}");
            assert_eq!((field(row, "posting"), field(row, "idle")), (format!("\"{posting}\"").as_str(), idle), "{row}");
        }
        let table = text(&run(&[&plan[..], &["--sizes", "4", "--iters", "20"]].concat()).stdout);
        assert!(table.contains("mock adapters") && table.contains(&format!("{idle} idle mailboxes")), "{table}");
    }
}

/// Rank 1 could not start, and rank 0 waited for its first message until the timeout: an hour, if that was asked for.
#[test]
fn a_rank_that_gives_up_ends_the_wait_of_the_other() {
    let networks: &[&str] = if cfg!(feature = "rdma") { &["mock", "rdma-mock"] } else { &["mock"] };
    for network in networks {
        for pattern in ["pingpong", "allreduce"] {
            let start = Instant::now();
            // No machine has a CPU 1023 for the thread of rank 1.
            let out =
                run(&["--transport", network, "--json", "--pattern", pattern, "--sizes", "4", "--iters", "20", "--peer-pin", "1023", "--timeout-ms", "40000"]);
            let (why, took) = (text(&out.stderr), start.elapsed());
            assert_eq!(out.status.code(), Some(1), "{network}, {pattern}: {why}");
            assert!(why.contains("pinning rank 1 to CPU 1023"), "{network}, {pattern}: {why}");
            assert!(took < Duration::from_secs(20), "{network}, {pattern}: rank 0 waited {took:?} for a rank that had given up");
            assert!(out.stdout.is_empty(), "{network}, {pattern}: a row of a case that failed");
        }
    }
}

/// The rank that this command starts could not start, and rank 0 waited a minute for it to dial, whatever the timeout.
#[test]
fn a_rank_that_ends_before_it_dials_is_not_waited_for() {
    let start = Instant::now();
    // No machine has a CPU 1023 for the main thread of rank 1.
    let out = run(&["--transport", "tcp", "--json", "--sizes", "4", "--iters", "20", "--peer-pin", "1023", "--timeout-ms", "2000"]);
    let (why, took) = (text(&out.stderr), start.elapsed());
    assert_eq!(out.status.code(), Some(1), "{why}");
    assert!(why.contains("to CPU 1023") && why.contains("rank 1 ended with exit status: 1 before it had met rank 0"), "{why}");
    assert!(took < Duration::from_secs(20), "rank 0 waited {took:?} for a rank that had ended");
    assert!(out.stdout.is_empty(), "a row of a case that failed");
}

/// Added up around the end of a `usize` they were no iterations at all: no row, and exit code 0.
#[test]
fn a_run_of_more_iterations_than_can_be_counted_fails() {
    let most = usize::MAX.to_string();
    for (iters, warmup) in [(most.as_str(), None), ("1", Some(most.as_str()))] {
        let warmup: Vec<&str> = warmup.map_or(vec![], |n| vec!["--warmup", n]);
        let out = run(&[&["--transport", "mock", "--sizes", "4", "--iters", iters], &warmup[..]].concat());
        assert_eq!(out.status.code(), Some(1), "{}", text(&out.stderr));
        assert!(text(&out.stderr).contains("more than can be counted"), "{}", text(&out.stderr));
    }
}

#[test]
fn bad_arguments_print_the_usage_and_exit_2() {
    for args in [
        &["--sizes", "3"][..],
        &["--sizes", "0"],
        &["--pattern", "broadcast"],
        &["--iters", "0"],
        &["--recv", "poll"],
        &["--pin", "1,2,3"],
        &["--listen"],
        &["--frobnicate"],
        &["--transport", "ib"],
        &["--rail", ""],
        &["--posting", "kernel"],
    ] {
        let out = run(args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(text(&out.stderr).contains("usage: sparkplug-tp-bench"), "{args:?}: {}", text(&out.stderr));
        assert!(out.stdout.is_empty(), "{args:?}");
    }
    let help = run(&["--help"]);
    assert_eq!(help.status.code(), Some(2));
    assert!(text(&help.stderr).starts_with("usage: sparkplug-tp-bench"));
}

/// Each of these was accepted, and the run went on without it: `--posting proxy --idle 220` gave the rows of
/// TCP, and `--transport mock --spin-us 50` rows that say `"spin_us":50` of waits that only ever spin.
#[test]
fn an_option_that_the_run_would_not_use_is_refused() {
    const PLAN: [&str; 6] = ["--json", "--sizes", "4", "--iters", "20", "--timeout-ms"];
    for (args, names) in [
        (&["--transport", "mock", "--spin-us", "50"][..], "--spin-us"),
        (&["--transport", "mock", "--recv", "block"], "--recv"),
        (&["--transport", "rdma-mock", "--recv", "spin"], "--recv"),
        (&["--transport", "rdma-mock", "--spin-us", "forever"], "--spin-us"),
        (&["--posting", "proxy"], "--posting"),
        (&["--posting", "direct"], "--posting"),
        (&["--idle", "220"], "--idle"),
        (&["--transport", "mock", "--idle", "0"], "--idle"),
        (&["--rail", "mlx5_0"], "--rail"),
        (&["--peer-rail", "mlx5_0"], "--peer-rail"),
        (&["--transport", "mock", "--rail", "mlx5_0"], "--rail"),
        (&["--transport", "rdma-mock", "--rail", "mlx5_0"], "--rail"),
        (&["--transport", "rdma-mock", "--peer-rail", "mlx5_0"], "--peer-rail"),
        (&["--transport", "mock", "--pin", "0,1"], "--pin: the second CPU"),
        (&["--transport", "mock", "--peer-pin", "0,1"], "--peer-pin: the second CPU"),
        (&["--transport", "rdma-mock", "--pin", "0,1"], "--pin: the second CPU"),
        (&["--transport", "rdma-mock", "--posting", "direct", "--peer-pin", "0,1"], "--peer-pin: the second CPU"),
        // Before, these two went on to wait for a rank 1, and to dial a rank 0.
        (&["--listen", "127.0.0.1:0", "--peer-pin", "0"], "--peer-pin"),
        (&["--connect", "127.0.0.1:9", "--listen", "127.0.0.1:0"], "--listen and --connect"),
    ] {
        let out = run(&[args, &PLAN[..], &["2000"]].concat());
        let why = text(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {why}");
        assert!(why.starts_with(&format!("sparkplug-tp-bench: {names}")) && why.contains("usage: sparkplug-tp-bench"), "{args:?}: {why}");
        assert!(out.stdout.is_empty(), "{args:?}: {}", text(&out.stdout));
    }
    // What a run does use is taken as before: wherever the option stands, and with the other rank's share of it.
    for args in [
        &["--spin-us", "50", "--recv", "block", "--pin", "0,0", "--peer-pin", "0,0"][..],
        &["--pin", "0", "--transport", "mock", "--peer-pin", "0"],
        &["--idle", "3", "--pin", "0,0", "--posting", "proxy", "--peer-pin", "0,0", "--transport", "rdma-mock"],
        &["--transport", "rdma-mock", "--posting", "direct", "--idle", "3", "--pin", "0", "--peer-pin", "0"],
    ] {
        let out = run(&[args, &PLAN[..], &["30000"]].concat());
        // Without the feature there is no rdma-mock, and a machine may keep CPU 0 from this process: both are said.
        let refused = text(&out.stderr).contains("rebuild with `--features rdma`") || text(&out.stderr).contains("pinning");
        assert!(out.status.success() || refused, "{args:?}: {}", text(&out.stderr));
        assert!(!text(&out.stderr).contains("usage:"), "{args:?}: {}", text(&out.stderr));
        if out.status.success() {
            let rows = rows(&out);
            assert_eq!(rows.len(), 2, "{args:?}: {rows:?}");
            let tcp = !args.contains(&"--transport");
            assert!(rows.iter().all(|row| field(row, "spin_us") == if tcp { "50" } else { "null" }), "{args:?}: {rows:?}");
        }
    }
}

/// The binary, like the library, links no provider (tests/no_link_dependency.rs): the dynamic
/// section names libc and its kin only, with or without the `rdma` feature.
#[test]
fn the_binary_links_no_provider() {
    let out = match Command::new("readelf").args(["-d", BENCH]).output() {
        Ok(out) if out.status.success() => out,
        _ => return eprintln!("bench_binary: skipped the link check, readelf did not run"),
    };
    let needed: Vec<String> = text(&out.stdout).lines().filter(|l| l.contains("(NEEDED)")).map(|l| l.trim().to_owned()).collect();
    assert!(needed.iter().any(|n| n.contains("libc.so")), "a dynamic executable needs libc: {needed:?}");
    for library in ["libibverbs", "libnccl", "libmlx5", "librdmacm", "libcuda"] {
        assert!(needed.iter().all(|n| !n.contains(library)), "{library} in {needed:?}");
    }
}
