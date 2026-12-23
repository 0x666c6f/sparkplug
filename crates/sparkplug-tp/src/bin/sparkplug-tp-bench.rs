//! `sparkplug-tp-bench`: latency and payload rate of a two-rank link, measured between two
//! processes with the code of `sparkplug_tp::bench` (docs/V2_RDMA_TRANSPORT.md).
//!
//! ```text
//! sparkplug-tp-bench                          two processes on 127.0.0.1; this one is rank 0
//! sparkplug-tp-bench --listen 0.0.0.0:7400    rank 0 on this machine, waits for rank 1
//! sparkplug-tp-bench --connect HOST:7400      rank 1, dials rank 0 (same plan options on both)
//! sparkplug-tp-bench --transport mock         two threads on the in-process fabric: no network
//! sparkplug-tp-bench --transport rdma ...     the RDMA data plane, in the same three ways; the TCP
//!                                             connection only sets it up
//! sparkplug-tp-bench --transport rdma-mock    the RDMA data plane on mock adapters in this process
//! sparkplug-tp-bench devinfo                  what this machine offers to RDMA
//! ```
//!
//! The two `rdma` transports need a build with the `rdma` feature.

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
    #[cfg(feature = "rdma")]
    use sparkplug_tp::verbs;
    use sparkplug_tp::{Histogram, TpError};
    use std::net::{SocketAddr, TcpListener};
    use std::process::{Child, Command, Stdio};
    use std::time::{Duration, Instant};

    const USAGE: &str = "\
usage: sparkplug-tp-bench [devinfo] [--listen ADDR | --connect ADDR] [--transport tcp|mock|rdma|rdma-mock]
                          [--pattern pingpong,allreduce] [--sizes BYTES,...] [--iters N] [--warmup N]
                          [--pin MAIN[,SECOND]] [--peer-pin MAIN[,SECOND]] [--timeout-ms N] [--json] [--quiet]
                    tcp:  [--recv spin|block] [--spin-us N|forever]
                    rdma: [--rail DEVICE[:PORT[:GID_INDEX]]] [--peer-rail ...] [--posting direct|proxy] [--idle N]

Without --listen or --connect, rank 1 is this program started again on 127.0.0.1.
Sizes are payload bytes, multiples of 4. Defaults: both patterns; 4, 1536, 9216, 36864, 40448,
147456, 1048576 and 4194304 bytes (ADR-009's exchanges, then rates); 20,000 iterations up to
64 KiB and about 2 GB of payload per case above; a tenth of that to warm up, at most 100,000; the
receive thread polls (spin) and a wait spins for as long as it lasts. Memory does not grow with
--iters: gate G-T0's 10^9 checked exchanges are --pattern pingpong --iters 500000000.
The second CPU of a pin is the receive thread's (tcp) or the proxy's (rdma --posting proxy).
--rail defaults to the first ConnectX-7 port that is up. With --posting proxy a thread watches the
doorbells and posts, as for a CUDA graph; --idle adds mailboxes that it watches for nothing (a step
graph has 222 in all).
An option that the run would not use is refused: the rows would be those of another run than the one
asked for. --peer-pin and --peer-rail are for the rank that this command starts.";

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
        RdmaMock,
    }

    impl Network {
        const ALL: [Network; 4] = [Network::Tcp, Network::Mock, Network::Rdma, Network::RdmaMock];

        const fn name(self) -> &'static str {
            match self {
                Network::Tcp => "tcp",
                Network::Mock => "mock",
                Network::Rdma => "rdma",
                Network::RdmaMock => "rdma-mock",
            }
        }

        fn is_rdma(self) -> bool {
            matches!(self, Network::Rdma | Network::RdmaMock)
        }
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
        /// As given; `rail_is_valid` has seen them.
        rail: Option<String>,
        peer_rail: Option<String>,
        /// A proxy thread posts, not the caller.
        proxy: bool,
        idle: usize,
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
            rail: None,
            peer_rail: None,
            proxy: false,
            idle: 0,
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
        let mut given: Vec<String> = Vec::new();
        while let Some(word) = words.next() {
            given.push(word.clone());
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
                    args.network = Network::ALL.into_iter().find(|n| n.name() == v).ok_or_else(|| bad(&word, &v))?;
                }
                "--rail" | "--peer-rail" => {
                    let v = value(&word)?;
                    if !rail_is_valid(&v) {
                        return Err(bad(&word, &v));
                    }
                    *(if word == "--rail" { &mut args.rail } else { &mut args.peer_rail }) = Some(v);
                }
                "--posting" => {
                    let v = value(&word)?;
                    args.proxy = match v.as_str() {
                        "direct" => false,
                        "proxy" => true,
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
                "--iters" | "--warmup" | "--timeout-ms" | "--idle" => {
                    let v = value(&word)?;
                    let n = v.parse::<usize>().map_err(|_| bad(&word, &v))?;
                    match word.as_str() {
                        "--iters" if n > 0 => args.iters = Some(n),
                        "--warmup" => args.warmup = Some(n),
                        "--idle" if n <= 1 << 16 => args.idle = n,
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
        unused(&args, &given).map_or(Ok(args), Err)
    }

    /// Whether a run has a second thread per rank that the second CPU of a pin is for: the receive thread
    /// of TCP, the proxy of the RDMA data plane.
    fn has_second_thread(args: &Args) -> bool {
        match args.network {
            Network::Tcp => true,
            Network::Mock => false,
            Network::Rdma | Network::RdmaMock => args.proxy,
        }
    }

    /// The first of the options `given` that this run has no use for, and why. Such a run went on without the
    /// option and gave the rows of another configuration than the one that was asked for.
    fn unused(args: &Args, given: &[String]) -> Option<String> {
        let has = |name: &str| given.iter().any(|g| g == name);
        let network = args.network.name();
        if has("--listen") && has("--connect") {
            return Some("--listen and --connect: a run is one rank or the other".into());
        }
        let own_run = args.role != Role::Spawn;
        let stray = [
            ("--recv", args.network != Network::Tcp, "is for the receive thread of --transport tcp"),
            ("--spin-us", args.network != Network::Tcp, "is for the waits of --transport tcp"),
            ("--posting", !args.network.is_rdma(), "is for --transport rdma and rdma-mock"),
            ("--idle", !args.network.is_rdma(), "is for --transport rdma and rdma-mock"),
            ("--rail", args.network != Network::Rdma, "names the adapter of --transport rdma"),
            ("--peer-rail", args.network != Network::Rdma, "names the adapter of the rank that --transport rdma starts"),
            ("--peer-rail", own_run, "is for the rank that this command starts: with --listen or --connect each rank has its own --rail"),
            ("--peer-pin", own_run, "is for the rank that this command starts: with --listen or --connect each rank has its own --pin"),
        ];
        if let Some((name, _, why)) = stray.into_iter().find(|&(name, stray, _)| stray && has(name)) {
            return Some(format!("{name} {why}; this run is {network}{}", if own_run { ", one rank of two" } else { "" }));
        }
        let second = [("--pin", args.pin), ("--peer-pin", args.peer_pin)].into_iter().find(|(_, pin)| pin[1].is_some() && !has_second_thread(args));
        second.map(|(name, _)| {
            let which = if args.network.is_rdma() { " with --posting direct" } else { "" };
            format!("{name}: the second CPU is for a receive thread (tcp) or a proxy thread (--posting proxy), and {network}{which} has neither")
        })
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
            "--transport".into(),
            args.network.name().into(),
            "--pattern".into(),
            args.patterns.iter().map(|p| p.name()).collect::<Vec<_>>().join(","),
            "--sizes".into(),
            args.sizes.iter().map(usize::to_string).collect::<Vec<_>>().join(","),
            "--timeout-ms".into(),
            args.timeout.as_millis().to_string(),
        ];
        if args.network == Network::Tcp {
            out.extend(["--recv".into(), if args.recv == RecvMode::Spin { "spin".into() } else { "block".into() }]);
            out.extend(["--spin-us".into(), if args.spin == Duration::MAX { "forever".into() } else { args.spin.as_micros().to_string() }]);
        }
        if let Some(n) = args.iters {
            out.extend(["--iters".into(), n.to_string()]);
        }
        if let Some(n) = args.warmup {
            out.extend(["--warmup".into(), n.to_string()]);
        }
        if args.network == Network::Rdma {
            out.extend(["--posting".into(), posting_name(args).into(), "--idle".into(), args.idle.to_string()]);
            // The same adapter for both ranks, unless told otherwise: it carries its own traffic.
            if let Some(rail) = args.peer_rail.as_ref().or(args.rail.as_ref()) {
                out.extend(["--rail".into(), rail.clone()]);
            }
        }
        let peer: Vec<String> = args.peer_pin.iter().map_while(|c| c.map(|c| c.to_string())).collect();
        if !peer.is_empty() {
            out.extend(["--pin".into(), peer.join(",")]);
        }
        out
    }

    fn posting_name(args: &Args) -> &'static str {
        if args.proxy {
            "proxy"
        } else {
            "direct"
        }
    }

    fn pin_text(args: &Args, pin: [Option<usize>; 2]) -> String {
        let second = if args.network.is_rdma() { "proxy" } else { "receive" };
        let cpu = |cpu: Option<usize>| cpu.map_or("-".into(), |c| c.to_string());
        match pin {
            [None, None] => "unpinned".into(),
            [main, other] if has_second_thread(args) => format!("main {}, {second} {}", cpu(main), cpu(other)),
            [main, _] => format!("main {}", cpu(main)),
        }
    }

    /// The pins of the ranks that this run knows of. One that listens or dials is one rank, and `--pin` is its own.
    fn pins_text(args: &Args) -> String {
        let (own, elsewhere) = (pin_text(args, args.pin), "as its own run says");
        match args.role {
            Role::Spawn => format!("rank 0 {own}, rank 1 {}", pin_text(args, args.peer_pin)),
            Role::Listen(_) => format!("rank 0 {own}, rank 1 {elsewhere}"),
            Role::Connect(_) => format!("rank 1 {own}, rank 0 {elsewhere}"),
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
        if args.network.is_rdma() {
            let who = if args.proxy { "a proxy thread posts (a core per rank)" } else { "the thread that puts also posts" };
            println!("{who}; {} idle mailboxes", args.idle);
        }
        println!("pins: {}; timeout {} ms", pins_text(args), args.timeout.as_millis());
        println!("load average at start: {} ({cpus} CPUs)", load.split_whitespace().take(3).collect::<Vec<_>>().join(" "));
        println!("every exchange is checked bit for bit; µs per exchange (pingpong: half the round trip; allreduce: the mean of the two ranks' calls); Gb/s: payload of one direction at p50\n");
        println!(
            "{:<10} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>8}",
            "pattern", "bytes", "iters", "min", "p50", "p90", "p99", "p99.9", "max", "mean", "Gb/s"
        );
    }

    fn print_row(args: &Args, case: &Case, s: &Summary) {
        let (us, network) = (|ns: f64| ns / 1_000.0, args.network.name());
        if args.json {
            let recv = if args.network == Network::Tcp { format!("\"{}\"", if args.recv == RecvMode::Spin { "spin" } else { "block" }) } else { "null".into() };
            let spin = if args.network != Network::Tcp || args.spin == Duration::MAX { "null".to_string() } else { args.spin.as_micros().to_string() };
            let (posting, idle) =
                if args.network.is_rdma() { (format!("\"{}\"", posting_name(args)), args.idle.to_string()) } else { ("null".into(), "null".into()) };
            println!(
                "{{\"transport\":\"{network}\",\"pattern\":\"{}\",\"bytes\":{},\"warmup\":{},\"iters\":{},\"recv\":{recv},\"spin_us\":{spin},\
                 \"posting\":{posting},\"idle\":{idle},\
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

    /// The rail of `--transport rdma`.
    #[cfg(feature = "rdma")]
    struct Adapter {
        verbs: verbs::Verbs,
        rail: verbs::RailSpec,
    }

    /// Without the feature there is none.
    #[cfg(not(feature = "rdma"))]
    enum Adapter {}

    #[cfg(feature = "rdma")]
    fn rail_is_valid(text: &str) -> bool {
        verbs::RailSpec::parse(text).is_some()
    }

    #[cfg(not(feature = "rdma"))]
    fn rail_is_valid(text: &str) -> bool {
        !text.is_empty()
    }

    /// The rail the arguments name, or the first one that is up.
    #[cfg(feature = "rdma")]
    fn adapter(args: &Args) -> Result<Adapter, String> {
        let verbs = verbs::Verbs::load().map_err(|e| e.to_string())?;
        let named = args.rail.as_deref().and_then(verbs::RailSpec::parse);
        let rail = named.or_else(|| verbs::discover().rails().into_iter().next()).ok_or(
            "no ConnectX-7 port is up on this machine, so there is no rail to measure; name another verbs device with --rail, \
             or measure --transport tcp or rdma-mock",
        )?;
        Ok(Adapter { verbs, rail })
    }

    #[cfg(not(feature = "rdma"))]
    fn adapter(_: &Args) -> Result<Adapter, String> {
        Err(NO_FEATURE.into())
    }

    #[cfg(not(feature = "rdma"))]
    const NO_FEATURE: &str = "this build has no RDMA data plane: rebuild with `--features rdma`, or measure --transport tcp or mock";

    /// One rank's end of the link.
    enum Rank {
        Tcp(TcpTransport),
        #[cfg(feature = "rdma")]
        Rdma(verbs::RdmaTransport),
    }

    impl Rank {
        fn transport(&self) -> &dyn Transport {
            match self {
                Rank::Tcp(t) => t,
                #[cfg(feature = "rdma")]
                Rank::Rdma(t) => t,
            }
        }

        fn close(self, timeout: Duration) -> Result<(), TpError> {
            match self {
                Rank::Tcp(t) => t.close(timeout),
                #[cfg(feature = "rdma")]
                Rank::Rdma(t) => t.close(timeout),
            }
        }
    }

    /// What two ranks have to agree on for a case.
    fn case_digest(index: usize, case: &Case) -> [u8; 32] {
        digest_of(&[b"sparkplug-tp-bench", &index.to_le_bytes(), case.describe().as_bytes()])
    }

    /// The mailboxes of a case, then the idle ones.
    #[cfg(feature = "rdma")]
    fn rdma_options(args: &Args, rail: &verbs::RailSpec, index: usize, case: &Case, proxy_cpu: Option<usize>) -> verbs::RdmaOptions {
        let mut options = verbs::RdmaOptions::new(rail.clone(), &vec![case.values; case.channels()]);
        options.mailboxes.extend(std::iter::repeat_n(verbs::Mailbox { capacity: 1, rail: 0 }, args.idle));
        if args.proxy {
            options.posting = verbs::Posting::Proxy { cpu: proxy_cpu };
        }
        verbs::RdmaOptions { connect_timeout: CONNECT_TIMEOUT, send_timeout: args.timeout, digest: case_digest(index, case), ..options }
    }

    /// How long a rank waits for the other to meet it for a case.
    const CONNECT_TIMEOUT: Duration = Duration::from_secs(60);

    /// Meets the other rank for one case. A rank that listens waits for the other until [`CONNECT_TIMEOUT`],
    /// or until `gone` says why it will not come.
    fn connect(
        args: &Args,
        adapter: Option<&Adapter>,
        index: usize,
        case: &Case,
        end: End<'_>,
        gone: &mut dyn FnMut() -> Option<String>,
    ) -> Result<Rank, TpError> {
        match adapter {
            None => {
                let options = TcpOptions {
                    recv: args.recv,
                    spin: args.spin,
                    connect_timeout: CONNECT_TIMEOUT,
                    send_timeout: args.timeout,
                    digest: case_digest(index, case),
                    recv_cpu: args.pin[1],
                    ..TcpOptions::new(case.channels(), case.values)
                };
                Ok(Rank::Tcp(match end {
                    End::Leader(listener) => TcpTransport::leader_unless(listener, &options, gone)?,
                    End::Follower(addr) => TcpTransport::follower(addr, &options)?,
                }))
            }
            #[cfg(feature = "rdma")]
            Some(Adapter { verbs, rail }) => {
                let options = rdma_options(args, rail, index, case, args.pin[1]);
                Ok(Rank::Rdma(match end {
                    End::Leader(listener) => verbs::RdmaTransport::leader_unless(verbs, listener, &options, gone)?,
                    End::Follower(addr) => verbs::RdmaTransport::follower(verbs, addr, &options)?,
                }))
            }
            #[cfg(not(feature = "rdma"))]
            Some(never) => match *never {},
        }
    }

    /// Rank 0 listens, rank 1 dials.
    #[derive(Clone, Copy)]
    enum End<'a> {
        Leader(&'a TcpListener),
        Follower(SocketAddr),
    }

    /// Every case on its own connection: sequence numbers start at 1 and the hello's digest
    /// holds the case, so two ranks with different plans stop at the first case they disagree on.
    /// `gone` is asked while rank 0 waits for rank 1 to meet it for a case: what became of rank 1,
    /// once it is known that it will not come. The wait ends there, and the error says it. What
    /// this rank's own side of the meeting lacks is found before the wait, and said as before.
    fn run_rank(args: &Args, adapter: Option<&Adapter>, end: End<'_>, gone: &mut dyn FnMut() -> Option<String>) -> Result<(), String> {
        pin_main(args)?;
        for (index, case) in cases(args).iter().enumerate() {
            let rank = connect(args, adapter, index, case, end, gone).map_err(|e| format!("case {index} ({}): {e}", case.describe()))?;
            let number = rank.transport().rank();
            let samples = bench::run(rank.transport(), case, args.timeout).map_err(|e| format!("case {index} ({}), rank {number}: {e}", case.describe()))?;
            rank.close(args.timeout).map_err(|e| format!("closing case {index}: {e}"))?;
            if let Some(summary) = Summary::of(&samples) {
                print_row(args, case, &summary);
            }
        }
        Ok(())
    }

    /// What became of `child`, the rank that this command started, if it has ended. Asked while rank 0
    /// waits for it: the handshake would wait its whole minute for a rank that failed before it dialed, and
    /// as long for one that dialed and ended before its hello, whose connection it takes for a stray one.
    fn ended(child: &mut Child) -> Option<String> {
        match child.try_wait() {
            Ok(Some(status)) => Some(format!("rank 1 ended with {status} before it had met rank 0")),
            _ => None,
        }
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

    /// Rank 0 of a run whose rank 1 is `child`, the process that this command started.
    fn lead(args: &Args, adapter: Option<&Adapter>, listener: &TcpListener, child: &mut Child) -> Result<(), String> {
        run_rank(args, adapter, End::Leader(listener), &mut || ended(child))
    }

    fn spawn(args: &Args, adapter: Option<&Adapter>) -> Result<(), String> {
        let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("binding 127.0.0.1: {e}"))?;
        let addr = listener.local_addr().map_err(|e| e.to_string())?;
        let exe = std::env::current_exe().map_err(|e| format!("finding this program: {e}"))?;
        let mut child = Command::new(exe)
            .args(["--connect".to_string(), addr.to_string(), "--quiet".to_string()])
            .args(forwarded(args))
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("starting rank 1: {e}"))?;
        print_preamble(args, &format!("{} between two processes over {addr}{}; rank 1 is process {}", args.network.name(), rail_text(adapter), child.id()));
        let ours = lead(args, adapter, &listener, &mut child);
        match ours {
            Ok(()) => finish(child, args.timeout + Duration::from_secs(10)),
            Err(e) => {
                let _ = finish(child, Duration::from_secs(5));
                Err(e)
            }
        }
    }

    #[cfg(feature = "rdma")]
    fn rail_text(adapter: Option<&Adapter>) -> String {
        adapter.map_or(String::new(), |a| format!(", rail {}", a.rail))
    }

    #[cfg(not(feature = "rdma"))]
    fn rail_text(_: Option<&Adapter>) -> String {
        String::new()
    }

    /// Runs a case on two ranks in this process and returns rank 0's samples.
    fn run_both(args: &Args, case: &Case, zero: &(dyn Transport + Sync), one: &(dyn Transport + Sync)) -> Result<Histogram, String> {
        std::thread::scope(|scope| {
            let peer = scope.spawn(|| {
                let theirs = match args.peer_pin[0].map(pin_current_thread) {
                    Some(Err(e)) => Err(format!("pinning rank 1 to CPU {}: {e}", args.peer_pin[0].unwrap_or_default())),
                    _ => bench::run(one, case, args.timeout).map_err(|e| format!("rank 1: {e}")),
                };
                if theirs.is_err() {
                    // Rank 0 waits for a message of this rank, for as long as the timeout allows.
                    one.abort();
                }
                theirs
            });
            let ours = bench::run(zero, case, args.timeout).map_err(|e| format!("rank 0: {e}"));
            if ours.is_err() {
                zero.abort();
            }
            let theirs = peer.join().map_err(|_| "rank 1 panicked".to_string())?;
            theirs.and(ours)
        })
    }

    fn run_mock(args: &Args) -> Result<(), String> {
        print_preamble(args, "the in-process fabric between two threads (no network: the floor of the protocol)");
        pin_main(args)?;
        for case in cases(args) {
            let fabric = Fabric::new(2, case.channels(), case.values, Link { latency: Duration::ZERO });
            let samples = run_both(args, &case, &fabric.endpoint(0), &fabric.endpoint(1))?;
            if let Some(summary) = Summary::of(&samples) {
                print_row(args, &case, &summary);
            }
        }
        Ok(())
    }

    /// The RDMA data plane, all but the adapter: both ranks in this process, each with a mock
    /// adapter that carries a write out inside the post.
    #[cfg(feature = "rdma")]
    fn run_rdma_mock(args: &Args) -> Result<(), String> {
        use sparkplug_tp::verbs::mock::{self, Delivery, Net};
        print_preamble(args, "the RDMA data plane on mock adapters (two memory copies for a write: no adapter, no PCIe, no cable)");
        pin_main(args)?;
        let verbs = mock::verbs();
        for (index, case) in cases(args).iter().enumerate() {
            let net = Net::new(Delivery::Immediate);
            let options = [("zero", args.pin[1]), ("one", args.peer_pin[1])].map(|(label, cpu)| {
                let rail = verbs::RailSpec { gid_index: Some(mock::GID_INDEX), ..verbs::RailSpec::new(net.adapter(label)) };
                rdma_options(args, &rail, index, case, cpu)
            });
            let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("binding 127.0.0.1: {e}"))?;
            let addr = listener.local_addr().map_err(|e| e.to_string())?;
            let (zero, one) = std::thread::scope(|scope| {
                let one = scope.spawn(|| verbs::RdmaTransport::follower(&verbs, addr, &options[1]));
                (verbs::RdmaTransport::leader(&verbs, &listener, &options[0]), one.join())
            });
            let (zero, one) = (zero.map_err(|e| format!("rank 0: {e}"))?, one.map_err(|_| "rank 1 panicked")?.map_err(|e| format!("rank 1: {e}"))?);
            let samples = run_both(args, case, &zero, &one)?;
            drop((zero, one));
            net.check().map_err(|e| format!("case {index}: the mock adapters object: {e}"))?;
            if let Some(summary) = Summary::of(&samples) {
                print_row(args, case, &summary);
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
        // What this build or this machine cannot do is no failed measurement: exit code 2.
        let refuse = |why: &str| {
            println!("{}", devinfo());
            eprintln!("sparkplug-tp-bench: {why}");
            2
        };
        let adapter = match (args.network == Network::Rdma).then(|| adapter(&args)).transpose() {
            Ok(adapter) => adapter,
            Err(why) => return refuse(&why),
        };
        let adapter = adapter.as_ref();
        let network = args.network.name();
        let result = match (args.network, args.role) {
            (Network::Mock | Network::RdmaMock, Role::Listen(_) | Role::Connect(_)) => {
                Err(format!("{network} runs both ranks in this process: drop --listen and --connect"))
            }
            (Network::Mock, Role::Spawn) => run_mock(&args),
            #[cfg(feature = "rdma")]
            (Network::RdmaMock, Role::Spawn) => run_rdma_mock(&args),
            #[cfg(not(feature = "rdma"))]
            (Network::RdmaMock, Role::Spawn) => return refuse(NO_FEATURE),
            (Network::Tcp | Network::Rdma, Role::Spawn) => spawn(&args, adapter),
            (Network::Tcp | Network::Rdma, Role::Listen(addr)) => {
                TcpListener::bind(addr).map_err(|e| format!("binding {addr}: {e}")).and_then(|listener| {
                    let bound = listener.local_addr().map_err(|e| e.to_string())?;
                    // The first line on stderr, so that a script can start rank 1 against it.
                    eprintln!("listening on {bound}");
                    print_preamble(&args, &format!("{network}, rank 0 listening on {bound}{}", rail_text(adapter)));
                    run_rank(&args, adapter, End::Leader(&listener), &mut || None)
                })
            }
            (Network::Tcp | Network::Rdma, Role::Connect(addr)) => {
                let rail = rail_text(adapter);
                print_preamble(
                    &args,
                    &format!("{network}, rank 1 dialing {addr}{rail} (rows: the all-reduce, as on rank 0; the samples of pingpong are there)"),
                );
                run_rank(&args, adapter, End::Follower(addr), &mut || None)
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

    #[cfg(test)]
    mod tests {
        use super::*;

        /// What is left of a rank 1 that dialed rank 0 and ended before its hello: a connection that says
        /// nothing more, and an exit status. Rank 0 took the connection for a rank that had come, and waited
        /// for its hello through the minute of the handshake.
        #[test]
        fn a_rank_that_ended_after_it_dialed_is_not_waited_for() {
            let plan = ["--sizes", "4", "--iters", "20", "--timeout-ms", "2000", "--quiet"].map(String::from);
            let args = parse(&plan).unwrap();
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            drop(std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap());
            // Any process that has ended will do for the rank: this one, asked for its usage.
            let mut child =
                Command::new(std::env::current_exe().unwrap()).arg("--help").stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
            child.wait().unwrap();
            let start = Instant::now();
            let why = lead(&args, None, &listener, &mut child).unwrap_err();
            let took = start.elapsed();
            assert!(
                took < Duration::from_secs(20) && why.contains("rank 1 ended with exit status: 0"),
                "rank 0 waited {took:?} for a rank that had ended: {why}"
            );
        }
    }
}
