//! The TCP transport between two processes on 127.0.0.1. Each test runs this test binary again,
//! filtered to itself, as rank 1: the environment variable `SPARKPLUG_TP_TEST_CHILD` tells the
//! second process which test it is in and where rank 0 listens. Rank 0 is the test that spawned
//! it, and it fails if rank 1 does.
#![cfg(target_os = "linux")]

use sparkplug_tp::allreduce::{self, Algorithm, CHANNELS_PER_POINT};
use sparkplug_tp::collective::{self, Collectives, Op};
use sparkplug_tp::tcp::{wire, RecvMode, TcpOptions, TcpTransport};
use sparkplug_tp::{TpError, Transport};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const CHILD: &str = "SPARKPLUG_TP_TEST_CHILD";
const WAIT: Duration = Duration::from_secs(60);

/// In rank 1: the address of rank 0 if this process was started for `test`.
fn rank_one_of(test: &str) -> Option<SocketAddr> {
    let value = std::env::var(CHILD).ok()?;
    let (name, addr) = value.split_once(' ')?;
    (name == test).then(|| addr.parse().expect("rank 0's address"))
}

/// Rank 1, a second process of this test binary.
struct Peer {
    child: Option<Child>,
    test: &'static str,
}

impl Peer {
    fn spawn(test: &'static str, leader: SocketAddr) -> Peer {
        let child = Command::new(std::env::current_exe().expect("this test binary"))
            .args([test, "--exact", "--nocapture", "--test-threads", "1"])
            .env(CHILD, format!("{test} {leader}"))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start rank 1");
        Peer { child: Some(child), test }
    }

    fn pid(&self) -> u32 {
        self.child.as_ref().expect("running").id()
    }

    /// Waits for rank 1 and returns whether it passed, with what it printed.
    fn finish(mut self) -> (bool, String) {
        let mut child = self.child.take().expect("running");
        let deadline = Instant::now() + WAIT;
        let status = loop {
            if let Some(status) = child.try_wait().expect("wait for rank 1") {
                break Some(status);
            }
            if Instant::now() > deadline {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        let mut output = String::new();
        for stream in
            [child.stdout.take().map(|s| Box::new(s) as Box<dyn Read>), child.stderr.take().map(|s| Box::new(s) as Box<dyn Read>)].into_iter().flatten()
        {
            let mut stream = stream;
            let _ = stream.read_to_string(&mut output);
        }
        (status.is_some_and(|s| s.success()), output)
    }

    fn passed(self) {
        let test = self.test;
        let (ok, output) = self.finish();
        assert!(ok, "rank 1 of {test} failed:\n{output}");
    }

    /// Rank 1 is killed: the cable pull of ADR-009's fallback, from the other machine's side.
    fn kill(&mut self) {
        let child = self.child.as_mut().expect("running");
        child.kill().expect("kill rank 1");
        child.wait().expect("reap rank 1");
    }
}

impl Drop for Peer {
    fn drop(&mut self) {
        if let Some(child) = self.child.as_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn listen() -> TcpListener {
    TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1")
}

fn options(channels: usize, capacity: usize) -> TcpOptions {
    TcpOptions { connect_timeout: WAIT, ..TcpOptions::new(channels, capacity) }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Values of very different magnitude, so that the order of an addition shows in the bits.
fn partial(rank: usize, round: u64, n: usize) -> Vec<f32> {
    (0..n).map(|i| ((rank * 7919 + i * 104_729 + round as usize * 31) % 1000) as f32 * 10f32.powi(rank as i32 * 3 - 4) + 1e-3 * i as f32).collect()
}

fn sum(round: u64, n: usize) -> Vec<f32> {
    partial(0, round, n).iter().zip(partial(1, round, n)).map(|(a, b)| a + b).collect()
}

const EXCHANGES: u64 = 400;
const CHANNELS: usize = 8;
const CAPACITY: usize = 4096;

fn message(i: u64) -> (usize, Vec<f32>) {
    let len = (i as usize * 37) % (CAPACITY + 1);
    ((i as usize) % CHANNELS, (0..len).map(|j| (i * 1_000 + j as u64) as f32).collect())
}

/// Every size from 0 to the capacity on every channel, in both directions, in both receive modes:
/// rank 1 answers each message with every value doubled.
#[test]
fn messages_of_every_size_cross_on_every_channel() {
    const TEST: &str = "messages_of_every_size_cross_on_every_channel";
    if let Some(leader) = rank_one_of(TEST) {
        for recv in [RecvMode::Block, RecvMode::Spin] {
            let t = TcpTransport::follower(leader, &TcpOptions { recv, ..options(CHANNELS, CAPACITY) }).unwrap();
            let mut got = vec![0f32; CAPACITY];
            for i in 1..=EXCHANGES {
                let (channel, want) = message(i);
                t.get(0, channel, i, &mut got[..want.len()], WAIT).unwrap();
                assert_eq!(bits(&got[..want.len()]), bits(&want), "message {i}");
                let doubled: Vec<f32> = want.iter().map(|v| 2.0 * v).collect();
                t.put(0, channel, i, &doubled).unwrap();
            }
            t.close(WAIT).unwrap();
        }
        return;
    }
    let listener = listen();
    let peer = Peer::spawn(TEST, listener.local_addr().unwrap());
    for recv in [RecvMode::Block, RecvMode::Spin] {
        let t = TcpTransport::leader(&listener, &TcpOptions { recv, ..options(CHANNELS, CAPACITY) }).unwrap();
        assert_eq!(t.peer_addr(1).map(|a| a.ip()), Some("127.0.0.1".parse().unwrap()));
        let mut got = vec![0f32; CAPACITY];
        let mut bytes = 0;
        for i in 1..=EXCHANGES {
            let (channel, sent) = message(i);
            t.put(1, channel, i, &sent).unwrap();
            t.get(1, channel, i, &mut got[..sent.len()], WAIT).unwrap();
            assert_eq!(bits(&got[..sent.len()]), bits(&sent.iter().map(|v| 2.0 * v).collect::<Vec<_>>()), "answer {i}");
            bytes += 4 * sent.len() as u64;
        }
        let mut last = Vec::new();
        assert_eq!(t.peek(1, (EXCHANGES as usize) % CHANNELS, &mut last), Some(EXCHANGES));
        // The receive thread counts a message just after it raises the flag.
        let start = Instant::now();
        while t.delivered() < EXCHANGES && start.elapsed() < WAIT {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!((t.puts(), t.bytes_sent(), t.delivered(), t.bytes_received()), (EXCHANGES, bytes, EXCHANGES, bytes));
        t.close(WAIT).unwrap();
    }
    peer.passed();
}

/// The three collectives of `collective` at three exchange points, then the one-shot and ring
/// all-reduce of `allreduce`: both processes check every result bit for bit.
#[test]
fn the_collectives_are_bit_exact_between_processes() {
    const TEST: &str = "the_collectives_are_bit_exact_between_processes";
    const ROUNDS: u64 = 1_500;
    const POINTS: [usize; 3] = [96, 1_536, 9_216];
    let channels = collective::channels(POINTS.len()) + 2 * CHANNELS_PER_POINT;
    let capacity = 9_216;
    let body = |t: &TcpTransport| {
        let rank = t.rank();
        let mut c = Collectives::new(t, &POINTS).unwrap();
        for round in 0..ROUNDS {
            let point = (round % 3) as usize;
            let n = POINTS[point];
            let mine = partial(rank, round, n);
            let want = sum(round, n);
            match round % 9 / 3 {
                0 => {
                    let mut out = vec![0f32; n];
                    c.all_reduce(point, &mine, &mut out, WAIT).unwrap();
                    assert_eq!(bits(&out), bits(&want), "all-reduce, round {round}");
                }
                1 => {
                    let split = n / 3;
                    let range = collective::own_range(rank, split, n);
                    let mut out = vec![0f32; range.len()];
                    c.reduce_scatter(point, split, &mine, &mut out, WAIT).unwrap();
                    assert_eq!(bits(&out), bits(&want[range]), "reduce-scatter, round {round}");
                }
                _ => {
                    let half = collective::own_range(rank, n / 2, n);
                    let mut out = vec![0f32; n];
                    c.all_gather(point, &mine[half], &mut out, WAIT).unwrap();
                    let gathered: Vec<f32> = partial(0, round, n)[..n / 2].iter().chain(&partial(1, round, n)[n / 2..]).copied().collect();
                    assert_eq!(bits(&out), bits(&gathered), "all-gather, round {round}");
                }
            }
        }
        assert_eq!(c.stats().rounds, ROUNDS);
        // The older one-shot mailboxes, on the channels after the collectives'.
        let base = collective::channels(POINTS.len()) / CHANNELS_PER_POINT;
        for (offset, algorithm) in [(0, Algorithm::OneShot), (300, Algorithm::Ring)] {
            for round in 1..=300u64 {
                let mut out = vec![0f32; 128];
                allreduce::all_reduce(t, algorithm, base + (round % 2) as usize, offset + round, &partial(rank, round, 128), &mut out, WAIT).unwrap();
                assert_eq!(bits(&out), bits(&sum(round, 128)), "{algorithm:?}, round {round}");
            }
        }
    };
    if let Some(leader) = rank_one_of(TEST) {
        let t = TcpTransport::follower(leader, &options(channels, capacity)).unwrap();
        body(&t);
        t.close(WAIT).unwrap();
        return;
    }
    let listener = listen();
    let peer = Peer::spawn(TEST, listener.local_addr().unwrap());
    let t = TcpTransport::leader(&listener, &options(channels, capacity)).unwrap();
    body(&t);
    t.close(WAIT).unwrap();
    peer.passed();
}

/// An abort raised in one process ends a wait in the other, in both directions.
#[test]
fn an_abort_crosses_the_process_boundary() {
    const TEST: &str = "an_abort_crosses_the_process_boundary";
    let expect_abort = |t: &TcpTransport, src: usize| {
        let mut out = [0f32; 2];
        assert_eq!(t.get(src, 0, 1, &mut out, WAIT), Err(TpError::Aborted));
        assert!(t.is_aborted());
        assert_eq!(t.put(src, 0, 1, &[1.0, 2.0]), Err(TpError::Aborted));
    };
    if let Some(leader) = rank_one_of(TEST) {
        // First rank 0 aborts while this rank waits; then this rank aborts while rank 0 waits.
        let t = TcpTransport::follower(leader, &options(1, 2)).unwrap();
        expect_abort(&t, 0);
        drop(t);
        let t = TcpTransport::follower(leader, &options(1, 2)).unwrap();
        std::thread::sleep(Duration::from_millis(50));
        t.abort();
        assert_eq!(t.put(0, 0, 1, &[0.0]), Err(TpError::Aborted));
        t.close(WAIT).unwrap();
        return;
    }
    let listener = listen();
    let peer = Peer::spawn(TEST, listener.local_addr().unwrap());
    let t = TcpTransport::leader(&listener, &options(1, 2)).unwrap();
    std::thread::sleep(Duration::from_millis(50));
    t.abort();
    // The follower's drop says goodbye after the abort reached it.
    let mut out = [0f32; 2];
    assert!(matches!(t.get(1, 0, 1, &mut out, WAIT), Err(TpError::Aborted)));
    drop(t);
    let t = TcpTransport::leader(&listener, &options(1, 2)).unwrap();
    expect_abort(&t, 1);
    t.close(WAIT).unwrap();
    peer.passed();
}

/// Rank 1 is killed in the middle of a run: rank 0's wait ends at once with the loss, long
/// before its timeout, and what arrived before stays readable.
#[test]
fn a_killed_peer_ends_the_wait_at_once() {
    const TEST: &str = "a_killed_peer_ends_the_wait_at_once";
    const ROUNDS: u64 = 50;
    if let Some(leader) = rank_one_of(TEST) {
        let t = TcpTransport::follower(leader, &options(1, 4)).unwrap();
        let mut got = [0f32; 4];
        for i in 1..=ROUNDS {
            t.get(0, 0, i, &mut got, WAIT).unwrap();
            t.put(0, 0, i, &got).unwrap();
        }
        // Rank 0 kills this process while it waits here.
        let _ = t.get(0, 0, ROUNDS + 1, &mut got, WAIT);
        unreachable!("rank 0 kills this process before it sends message {}", ROUNDS + 1);
    }
    let listener = listen();
    let mut peer = Peer::spawn(TEST, listener.local_addr().unwrap());
    let t = TcpTransport::leader(&listener, &options(1, 4)).unwrap();
    let mut got = [0f32; 4];
    for i in 1..=ROUNDS {
        t.put(1, 0, i, &[i as f32; 4]).unwrap();
        t.get(1, 0, i, &mut got, WAIT).unwrap();
        assert_eq!(got, [i as f32; 4]);
    }
    let pid = peer.pid();
    let start = Instant::now();
    std::thread::scope(|scope| {
        let waiter = scope.spawn(|| t.get(1, 0, ROUNDS + 1, &mut [0f32; 4], WAIT));
        std::thread::sleep(Duration::from_millis(50));
        peer.kill();
        let result = waiter.join().unwrap();
        assert!(matches!(&result, Err(TpError::Unavailable(why)) if why.contains("rank 1 is gone")), "process {pid}: {result:?}");
    });
    assert!(start.elapsed() < WAIT / 4, "the loss took {:?} to show; the timeout is {WAIT:?}", start.elapsed());
    let mut last = Vec::new();
    assert_eq!((t.peek(1, 0, &mut last), last), (Some(ROUNDS), vec![ROUNDS as f32; 4]), "memory is local");
    assert!(!t.is_aborted(), "the transport reports the loss; the leader decides to abort");
    assert!(matches!(t.close(Duration::from_millis(100)), Err(TpError::Unavailable(_))), "a killed peer does not say goodbye");
    drop(peer);
}

/// Two builds whose digests differ refuse each other, on both sides: ADR-009's handshake.
#[test]
fn a_peer_with_another_digest_is_refused_on_both_sides() {
    const TEST: &str = "a_peer_with_another_digest_is_refused_on_both_sides";
    let digest = |who: &[u8]| TcpOptions { digest: wire::digest_of(&[b"payload_blake3 engine kernels plan", who]), ..options(4, 16) };
    if let Some(leader) = rank_one_of(TEST) {
        match TcpTransport::follower(leader, &digest(b"rank 1's build")) {
            Err(TpError::Unavailable(why)) => assert!(why.contains("digest differs"), "{why}"),
            other => panic!("connected to a different build: {other:?}"),
        }
        return;
    }
    let listener = listen();
    let peer = Peer::spawn(TEST, listener.local_addr().unwrap());
    match TcpTransport::leader(&listener, &digest(b"rank 0's build")) {
        Err(TpError::Unavailable(why)) => assert!(why.contains("handshake with rank 1") && why.contains("digest differs"), "{why}"),
        other => panic!("accepted a different build: {other:?}"),
    }
    peer.passed();
}

/// A rank that posts a reduce-scatter keeps only its part: half the bytes of an all-reduce
/// cross the socket, as ADR-009's split counts them.
#[test]
fn a_reduce_scatter_sends_half_the_bytes_of_an_all_reduce() {
    const TEST: &str = "a_reduce_scatter_sends_half_the_bytes_of_an_all_reduce";
    const N: usize = 3_072;
    let body = |t: &TcpTransport| {
        let mut c = Collectives::new(t, &[N]).unwrap();
        let mine = partial(t.rank(), 1, N);
        let mut out = vec![0f32; N];
        c.all_reduce(0, &mine, &mut out, WAIT).unwrap();
        let after_all_reduce = t.bytes_sent();
        c.post(0, Op::ReduceScatter { split: N / 2 }, &mine).unwrap();
        c.wait(0, &mut out[..N / 2], WAIT).unwrap();
        assert_eq!((after_all_reduce, t.bytes_sent() - after_all_reduce), (4 * N as u64, 2 * N as u64));
    };
    if let Some(leader) = rank_one_of(TEST) {
        let t = TcpTransport::follower(leader, &options(collective::channels(1), N)).unwrap();
        body(&t);
        t.close(WAIT).unwrap();
        return;
    }
    let listener = listen();
    let peer = Peer::spawn(TEST, listener.local_addr().unwrap());
    let t = TcpTransport::leader(&listener, &options(collective::channels(1), N)).unwrap();
    body(&t);
    t.close(WAIT).unwrap();
    peer.passed();
}

/// `accept` fails while a process has no descriptor left, and the connection stays in the queue:
/// the rendezvous goes on when one is free again, and one is enough. The limit is one of the
/// process, so this time the second process is rank 0 and the test is rank 1.
#[test]
fn a_leader_that_runs_out_of_descriptors_accepts_when_it_has_one_again() {
    const TEST: &str = "a_leader_that_runs_out_of_descriptors_accepts_when_it_has_one_again";
    if let Some(test) = rank_one_of(TEST) {
        let listener = listen();
        let mut line = std::net::TcpStream::connect(test).unwrap();
        // SAFETY: `limit` is a live `rlimit`, which both calls only read or fill.
        unsafe {
            let mut limit: libc::rlimit = std::mem::zeroed();
            assert_eq!(libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit), 0);
            limit.rlim_cur = 64;
            assert_eq!(libc::setrlimit(libc::RLIMIT_NOFILE, &limit), 0);
        }
        let mut held = Vec::new();
        while let Ok(file) = std::fs::File::open("/dev/null") {
            held.push(file);
        }
        assert_eq!(listener.try_clone().unwrap_err().raw_os_error(), Some(libc::EMFILE), "no descriptor is left for `accept` either");
        line.write_all(&listener.local_addr().unwrap().port().to_le_bytes()).unwrap();
        let t = std::thread::scope(|scope| {
            let leader = scope.spawn(|| TcpTransport::leader(&listener, &options(1, 1)));
            // The other rank has connected and sent its hello by now.
            std::thread::sleep(Duration::from_millis(100));
            assert!(!leader.is_finished(), "{:?}", leader.join().unwrap());
            drop(held.pop());
            leader.join().unwrap().unwrap()
        });
        return t.close(WAIT).unwrap();
    }
    let ours = listen();
    let leader = Peer::spawn(TEST, ours.local_addr().unwrap());
    let (mut line, _) = ours.accept().unwrap();
    let mut port = [0u8; 2];
    line.read_exact(&mut port).unwrap();
    let t = TcpTransport::follower(SocketAddr::from(([127, 0, 0, 1], u16::from_le_bytes(port))), &options(1, 1)).unwrap();
    let closed = t.close(WAIT);
    leader.passed();
    closed.unwrap();
}
