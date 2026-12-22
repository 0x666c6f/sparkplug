//! `sparkplug-tp-bench`: latency and payload rate of a two-rank link, measured between two
//! processes with the code of `sparkplug_tp::bench` (docs/V2_RDMA_TRANSPORT.md).
//!
//! ```text
//! sparkplug-tp-bench                          two processes on 127.0.0.1; this one is rank 0
//! sparkplug-tp-bench --listen 0.0.0.0:7400    rank 0 on this machine, waits for rank 1
//! sparkplug-tp-bench --connect HOST:7400      rank 1, dials rank 0 (same plan options on both)
//! sparkplug-tp-bench --transport mock         two threads on the in-process fabric: no network
//! sparkplug-tp-bench --transport rdma         the verbs data plane: not written yet, prints the probe
//! sparkplug-tp-bench devinfo                  what this machine offers to RDMA
//! ```

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("sparkplug-tp-bench runs on Linux only");
    std::process::exit(2);
}

#[cfg(target_os = "linux")]
fn main() {
    std::process::exit(linux::main());
}

#[cfg(target_os = "linux")]
mod linux {
    use sparkplug_tp::bench::{self, Case, Pattern, Summary};
    use sparkplug_tp::tcp::{pin_current_thread, wire::digest_of, RecvMode, TcpOptions, TcpTransport};
    use sparkplug_tp::transport::{Fabric, Link, Transport};
    use std::net::{SocketAddr, TcpListener};
    use std::process::{Child, Command, Stdio};
    use std::time::{Duration, Instant};

    const USAGE: &str = "\
usage: sparkplug-tp-bench [devinfo] [--listen ADDR | --connect ADDR] [--transport tcp|mock|rdma]
                          [--pattern pingpong,allreduce] [--sizes BYTES,...] [--iters N] [--warmup N]
                          [--recv spin|block] [--spin-us N|forever] [--pin MAIN[,RECV]] [--peer-pin MAIN[,RECV]]
                          [--timeout-ms N] [--json] [--quiet]

Without --listen or --connect, rank 1 is this program started again on 127.0.0.1.
Sizes are payload bytes, multiples of 4. Defaults: both patterns; 4, 1536, 9216, 36864, 40448,
147456, 1048576 and 4194304 bytes (ADR-009's exchanges, then rates); 20,000 iterations up to
64 KiB and about 2 GB of payload per case above; a tenth of that to warm up, at most 100,000; the
receive thread polls (spin) and a wait spins for as long as it lasts. Memory does not grow with
--iters: gate G-T0's 10^9 checked exchanges are --pattern pingpong --iters 500000000.";

    /// ADR-009's exchanges at c1 — a flag's worth, the head's candidates, the latent sum, a mixer or MLP
    /// update (G-T1), a draft step's exchanges together — and an update at c4, K = 2; then two sizes
    /// for the payload rate.
    const DEFAULT_SIZES: [usize; 8] = [4, 1_536, 9_216, 36_864, 40_448, 147_456, 1 << 20, 4 << 20];

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Role {
        Spawn,
        Listen(SocketAddr),
        Connect(SocketAddr),
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Network {
        Tcp,
        Mock,
        Rdma,
    }

    #[derive(Debug, Clone)]
    struct Args {
        devinfo: bool,
        role: Role,
        network: Network,
        patterns: Vec<Pattern>,
        sizes: Vec<usize>,
        iters: Option<usize>,
        warmup: Option<usize>,
        recv: RecvMode,
        spin: Duration,
        pin: [Option<usize>; 2],
        peer_pin: [Option<usize>; 2],
        timeout: Duration,
        json: bool,
        quiet: bool,
    }

    fn list<T>(value: &str, item: impl Fn(&str) -> Option<T>) -> Option<Vec<T>> {
        value.split(',').map(str::trim).filter(|s| !s.is_empty()).map(item).collect::<Option<Vec<T>>>().filter(|v| !v.is_empty())
    }

    fn pins(value: &str) -> Option<[Option<usize>; 2]> {
        let cpus = list(value, |s| s.parse::<usize>().ok())?;
        (cpus.len() <= 2).then(|| [cpus.first().copied(), cpus.get(1).copied()])
    }

    fn parse(raw: &[String]) -> Result<Args, String> {
        let mut args = Args {
            devinfo: false,
            role: Role::Spawn,
            network: Network::Tcp,
            patterns: Pattern::ALL.to_vec(),
            sizes: DEFAULT_SIZES.to_vec(),
            iters: None,
            warmup: None,
            recv: RecvMode::Spin,
            spin: Duration::MAX,
            pin: [None; 2],
            peer_pin: [None; 2],
            timeout: Duration::from_secs(10),
            json: false,
            quiet: false,
        };
        let mut words = raw.iter().flat_map(|w| match w.split_once('=') {
            Some((k, v)) if k.starts_with("--") => vec![k.to_string(), v.to_string()],
            _ => vec![w.clone()],
        });
        while let Some(word) = words.next() {
            let mut value = |name: &str| words.next().ok_or_else(|| format!("{name} needs a value"));
            let bad = |name: &str, v: &str| format!("{name}: cannot use {v:?}");
            match word.as_str() {
                "devinfo" => args.devinfo = true,
                "-h" | "--help" => return Err(String::new()),
                "--json" => args.json = true,
                "--quiet" => args.quiet = true,
                "--listen" | "--connect" => {
                    let v = value(&word)?;
                    let addr = std::net::ToSocketAddrs::to_socket_addrs(&v).ok().and_then(|mut a| a.next()).ok_or_else(|| bad(&word, &v))?;
                    args.role = if word == "--listen" { Role::Listen(addr) } else { Role::Connect(addr) };
                }
                "--transport" => {
                    let v = value(&word)?;
                    args.network = match v.as_str() {
                        "tcp" => Network::Tcp,
                        "mock" => Network::Mock,
                        "rdma" => Network::Rdma,
                        _ => return Err(bad(&word, &v)),
                    };
                }
                "--pattern" => {
                    let v = value(&word)?;
                    args.patterns = list(&v, Pattern::parse).ok_or_else(|| bad(&word, &v))?;
                }
                "--sizes" => {
                    let v = value(&word)?;
                    args.sizes = list(&v, |s| s.parse::<usize>().ok().filter(|&b| b >= 4 && b % 4 == 0 && b <= 1 << 30)).ok_or_else(|| bad(&word, &v))?;
                }
                "--iters" | "--warmup" | "--timeout-ms" => {
                    let v = value(&word)?;
                    let n = v.parse::<usize>().map_err(|_| bad(&word, &v))?;
                    match word.as_str() {
                        "--iters" if n > 0 => args.iters = Some(n),
                        "--warmup" => args.warmup = Some(n),
                        "--timeout-ms" if n > 0 => args.timeout = Duration::from_millis(n as u64),
                        _ => return Err(bad(&word, &v)),
                    }
                }
                "--recv" => {
                    let v = value(&word)?;
                    args.recv = match v.as_str() {
                        "spin" => RecvMode::Spin,
                        "block" => RecvMode::Block,
                        _ => return Err(bad(&word, &v)),
                    };
                }
                "--spin-us" => {
                    let v = value(&word)?;
                    args.spin = if v == "forever" { Duration::MAX } else { Duration::from_micros(v.parse().map_err(|_| bad(&word, &v))?) };
                }
                "--pin" | "--peer-pin" => {
                    let v = value(&word)?;
                    let cpus = pins(&v).ok_or_else(|| bad(&word, &v))?;
                    if word == "--pin" {
                        args.pin = cpus;
                    } else {
                        args.peer_pin = cpus;
                    }
                }
                other => return Err(format!("unknown argument {other:?}")),
            }
        }
        Ok(args)
    }

    fn cases(args: &Args) -> Vec<Case> {
        let mut cases = Vec::new();
        for &pattern in &args.patterns {
            for &bytes in &args.sizes {
                let iters = args.iters.unwrap_or_else(|| bench::default_iters(bytes));
                cases.push(Case { pattern, values: bytes / 4, warmup: args.warmup.unwrap_or((iters / 10).clamp(10, 100_000)), iters });
            }
        }
        cases
    }

    /// The options a run passes on to the rank it starts: the plan and the timing, canonically.
    fn forwarded(args: &Args) -> Vec<String> {
        let mut out = vec![
            "--pattern".into(),
            args.patterns.iter().map(|p| p.name()).collect::<Vec<_>>().join(","),
            "--sizes".into(),
            args.sizes.iter().map(usize::to_string).collect::<Vec<_>>().join(","),
            "--recv".into(),
            if args.recv == RecvMode::Spin { "spin".into() } else { "block".into() },
            "--spin-us".into(),
            if args.spin == Duration::MAX { "forever".into() } else { args.spin.as_micros().to_string() },
            "--timeout-ms".into(),
            args.timeout.as_millis().to_string(),
        ];
        if let Some(n) = args.iters {
            out.extend(["--iters".into(), n.to_string()]);
        }
        if let Some(n) = args.warmup {
            out.extend(["--warmup".into(), n.to_string()]);
        }
        let peer: Vec<String> = args.peer_pin.iter().map_while(|c| c.map(|c| c.to_string())).collect();
        if !peer.is_empty() {
            out.extend(["--pin".into(), peer.join(",")]);
        }
        out
    }

    fn pin_text(pin: [Option<usize>; 2]) -> String {
        match pin {
            [None, None] => "unpinned".into(),
            [main, recv] => format!("main {}, receive {}", main.map_or("-".into(), |c| c.to_string()), recv.map_or("-".into(), |c| c.to_string())),
        }
    }

    fn print_preamble(args: &Args, link: &str) {
        if args.json || args.quiet {
            return;
        }
        let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
        let cpus = std::thread::available_parallelism().map_or(0, |n| n.get());
        let spin = if args.spin == Duration::MAX { "for the whole wait".to_string() } else { format!("{} µs, then sleeps", args.spin.as_micros()) };
        println!("sparkplug-tp-bench: {link}");
        if args.network == Network::Tcp {
            let recv = match args.recv {
                RecvMode::Spin => "polls recv without blocking (--recv spin: a core per connection)",
                RecvMode::Block => "sleeps in recv (--recv block: a wake-up per message)",
            };
            println!("receive thread {recv}; a wait spins {spin}");
        }
        println!("pins: rank 0 {}, rank 1 {}; timeout {} ms", pin_text(args.pin), pin_text(args.peer_pin), args.timeout.as_millis());
        println!("load average at start: {} ({cpus} CPUs)", load.split_whitespace().take(3).collect::<Vec<_>>().join(" "));
        println!("every exchange is checked bit for bit; µs per exchange (pingpong: half the round trip); Gb/s: payload of one direction at p50\n");
        println!(
            "{:<10} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>8}",
            "pattern", "bytes", "iters", "min", "p50", "p90", "p99", "p99.9", "max", "mean", "Gb/s"
        );
    }

    fn print_row(args: &Args, network: &str, case: &Case, s: &Summary) {
        let us = |ns: f64| ns / 1_000.0;
        if args.json {
            let recv = if args.network == Network::Tcp { format!("\"{}\"", if args.recv == RecvMode::Spin { "spin" } else { "block" }) } else { "null".into() };
            let spin = if args.spin == Duration::MAX { "null".to_string() } else { args.spin.as_micros().to_string() };
            println!(
                "{{\"transport\":\"{network}\",\"pattern\":\"{}\",\"bytes\":{},\"warmup\":{},\"iters\":{},\"recv\":{recv},\"spin_us\":{spin},\
                 \"min_us\":{:.3},\"p50_us\":{:.3},\"p90_us\":{:.3},\"p99_us\":{:.3},\"p999_us\":{:.3},\"max_us\":{:.3},\"mean_us\":{:.3},\"gbit_s_p50\":{:.3}}}",
                case.pattern.name(),
                case.bytes(),
                case.warmup,
                case.iters,
                us(s.min),
                us(s.p50),
                us(s.p90),
                us(s.p99),
                us(s.p999),
                us(s.max),
                us(s.mean),
                s.gbit_s(case.bytes())
            );
        } else if !args.quiet {
            println!(
                "{:<10} {:>9} {:>9} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>8.2}",
                case.pattern.name(),
                case.bytes(),
                s.samples,
                us(s.min),
                us(s.p50),
                us(s.p90),
                us(s.p99),
                us(s.p999),
                us(s.max),
                us(s.mean),
                s.gbit_s(case.bytes())
            );
        }
    }

    fn pin_main(args: &Args) -> Result<(), String> {
        match args.pin[0] {
            Some(cpu) => pin_current_thread(cpu).map_err(|e| format!("pinning the main thread to CPU {cpu}: {e}")),
            None => Ok(()),
        }
    }

    /// Every case on its own connection: sequence numbers start at 1 and the hello's digest
    /// holds the case, so two ranks with different plans stop at the first case they disagree on.
    fn run_tcp(args: &Args, listener: Option<&TcpListener>, leader: Option<SocketAddr>) -> Result<(), String> {
        pin_main(args)?;
        let rank = usize::from(leader.is_some());
        for (index, case) in cases(args).iter().enumerate() {
            let options = TcpOptions {
                recv: args.recv,
                spin: args.spin,
                connect_timeout: Duration::from_secs(60),
                send_timeout: args.timeout,
                digest: digest_of(&[b"sparkplug-tp-bench", &index.to_le_bytes(), case.describe().as_bytes()]),
                recv_cpu: args.pin[1],
                ..TcpOptions::new(case.channels(), case.values)
            };
            let t = match (listener, leader) {
                (Some(listener), _) => TcpTransport::leader(listener, &options),
                (None, Some(addr)) => TcpTransport::follower(addr, &options),
                (None, None) => unreachable!("a rank either listens or dials"),
            }
            .map_err(|e| format!("case {index} ({}): {e}", case.describe()))?;
            let samples = bench::run(&t, case, args.timeout).map_err(|e| format!("case {index} ({}), rank {rank}: {e}", case.describe()))?;
            t.close(args.timeout).map_err(|e| format!("closing case {index}: {e}"))?;
            if let Some(summary) = Summary::of(&samples) {
                print_row(args, "tcp", case, &summary);
            }
        }
        Ok(())
    }

    fn finish(mut child: Child, timeout: Duration) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        loop {
            match child.try_wait() {
                Ok(Some(status)) if status.success() => return Ok(()),
                Ok(Some(status)) => return Err(format!("rank 1 ended with {status}")),
                Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(5)),
                Ok(None) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err("rank 1 did not finish in time and was killed".into());
                }
                Err(e) => return Err(format!("waiting for rank 1: {e}")),
            }
        }
    }

    fn spawn(args: &Args) -> Result<(), String> {
        let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("binding 127.0.0.1: {e}"))?;
        let addr = listener.local_addr().map_err(|e| e.to_string())?;
        let exe = std::env::current_exe().map_err(|e| format!("finding this program: {e}"))?;
        let child = Command::new(exe)
            .args(["--connect".to_string(), addr.to_string(), "--quiet".to_string()])
            .args(forwarded(args))
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("starting rank 1: {e}"))?;
        print_preamble(args, &format!("tcp between two processes over {addr}; rank 1 is process {}", child.id()));
        match run_tcp(args, Some(&listener), None) {
            Ok(()) => finish(child, args.timeout + Duration::from_secs(10)),
            Err(e) => {
                let _ = finish(child, Duration::from_secs(5));
                Err(e)
            }
        }
    }

    fn run_mock(args: &Args) -> Result<(), String> {
        print_preamble(args, "the in-process fabric between two threads (no network: the floor of the protocol)");
        pin_main(args)?;
        for case in cases(args) {
            let fabric = Fabric::new(2, case.channels(), case.values, Link { latency: Duration::ZERO });
            let (a, b) = (fabric.endpoint(0), fabric.endpoint(1));
            let peer_cpu = args.peer_pin[0];
            let samples = std::thread::scope(|scope| {
                let peer = scope.spawn(|| {
                    if let Some(cpu) = peer_cpu {
                        pin_current_thread(cpu).map_err(|e| format!("pinning rank 1 to CPU {cpu}: {e}"))?;
                    }
                    bench::run(&b, &case, args.timeout).map_err(|e| format!("rank 1: {e}"))
                });
                let ours = bench::run(&a, &case, args.timeout).map_err(|e| format!("rank 0: {e}"));
                if ours.is_err() {
                    a.abort();
                }
                let theirs = peer.join().map_err(|_| "rank 1 panicked".to_string())?;
                theirs.and(ours)
            })?;
            if let Some(summary) = Summary::of(&samples) {
                print_row(args, "mock", &case, &summary);
            }
        }
        Ok(())
    }

    #[cfg(feature = "rdma")]
    fn devinfo() -> String {
        sparkplug_tp::verbs::discover().to_string()
    }

    #[cfg(not(feature = "rdma"))]
    fn devinfo() -> String {
        let found = sparkplug_tp::provider::probe();
        format!(
            "verbs: {:?}\nnccl:  {:?}\nplan for two ranks: {:?}\n(built without the `rdma` feature: rebuild with `--features rdma` for the device, port and PCIe query)",
            found.verbs,
            found.nccl,
            sparkplug_tp::provider::plan(2, &found)
        )
    }

    pub fn main() -> i32 {
        let raw: Vec<String> = std::env::args().skip(1).collect();
        let args = match parse(&raw) {
            Ok(args) => args,
            Err(e) => {
                if !e.is_empty() {
                    eprintln!("sparkplug-tp-bench: {e}\n");
                }
                eprintln!("{USAGE}");
                return 2;
            }
        };
        if args.devinfo {
            println!("{}", devinfo());
            return 0;
        }
        let result = match (args.network, args.role) {
            (Network::Rdma, _) => {
                println!("{}", devinfo());
                eprintln!(
                    "sparkplug-tp-bench: the verbs data plane behind `Transport` is not written yet (docs/V2_RDMA_TRANSPORT.md); measure TCP or the mock"
                );
                return 2;
            }
            (Network::Mock, Role::Spawn) => run_mock(&args),
            (Network::Mock, _) => Err("the mock fabric runs both ranks in this process: drop --listen and --connect".into()),
            (Network::Tcp, Role::Spawn) => spawn(&args),
            (Network::Tcp, Role::Listen(addr)) => TcpListener::bind(addr).map_err(|e| format!("binding {addr}: {e}")).and_then(|listener| {
                let bound = listener.local_addr().map_err(|e| e.to_string())?;
                // The first line on stderr, so that a script can start rank 1 against it.
                eprintln!("listening on {bound}");
                print_preamble(&args, &format!("tcp, rank 0 listening on {bound}"));
                run_tcp(&args, Some(&listener), None)
            }),
            (Network::Tcp, Role::Connect(addr)) => {
                print_preamble(&args, &format!("tcp, rank 1 dialing {addr} (rows: this rank's samples; pingpong has none here)"));
                run_tcp(&args, None, Some(addr))
            }
        };
        match result {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("sparkplug-tp-bench: {e}");
                1
            }
        }
    }
}
