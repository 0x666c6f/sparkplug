//! The TCP transport between threads of one process, over 127.0.0.1: the checks of the mock
//! fabric's tests, and what only a real connection has (handshake, loss, order of close).
//! `tests/tcp_two_process.rs` runs the same protocol between two processes.
use super::*;
use crate::allreduce::{self, Algorithm, CHANNELS_PER_POINT};
use crate::collective::{self, Collectives, Op, Poll};

const WAIT: Duration = Duration::from_secs(30);
const SHORT: Duration = Duration::from_millis(20);

fn options(channels: usize, capacity: usize) -> TcpOptions {
    TcpOptions { connect_timeout: WAIT, ..TcpOptions::new(channels, capacity) }
}

fn pair(options: &TcpOptions) -> (TcpTransport, TcpTransport) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::scope(|scope| {
        let follower = scope.spawn(|| TcpTransport::follower(addr, options).unwrap());
        let leader = TcpTransport::leader(&listener, options).unwrap();
        (leader, follower.join().unwrap())
    })
}

/// A world of `world` ranks in threads: every rank but the last listens on its own port.
fn mesh(world: usize, options: &TcpOptions) -> Vec<TcpTransport> {
    let listeners: Vec<TcpListener> = (0..world - 1).map(|_| TcpListener::bind("127.0.0.1:0").unwrap()).collect();
    let addrs: Vec<SocketAddr> = listeners.iter().map(|l| l.local_addr().unwrap()).collect();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..world)
            .map(|rank| (rank, listeners.get(rank), &addrs[..rank]))
            .map(|(rank, l, lower)| scope.spawn(move || TcpTransport::establish(rank, world, l, lower, options).unwrap()))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

fn eventually(what: &str, mut condition: impl FnMut() -> bool) {
    let start = Instant::now();
    while !condition() {
        assert!(start.elapsed() < WAIT, "{what}: still false after {WAIT:?}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn a_put_is_seen_by_the_peer_and_only_at_its_sequence_number() {
    for recv in [RecvMode::Block, RecvMode::Spin] {
        let (a, b) = pair(&TcpOptions { recv, ..options(2, 4) });
        assert_eq!((a.rank(), a.world(), b.rank(), b.world()), (0, 2, 1, 2));
        a.put(1, 0, 1, &[1.0, 2.0, 3.0]).unwrap();
        let mut out = [0f32; 3];
        b.get(0, 0, 1, &mut out, WAIT).unwrap();
        assert_eq!(out, [1.0, 2.0, 3.0]);
        assert_eq!((a.puts(), a.bytes_sent()), (1, 12));
        eventually("delivered", || (b.delivered(), b.bytes_received()) == (1, 12));
        // The other channel and the other direction are untouched.
        assert!(matches!(b.get(0, 1, 1, &mut out, SHORT), Err(TpError::Timeout { .. })));
        assert!(matches!(a.get(1, 0, 1, &mut out, SHORT), Err(TpError::Timeout { .. })));
        // A consumer that waits for a number the producer has passed is told so.
        a.put(1, 0, 2, &[4.0, 5.0, 6.0]).unwrap();
        eventually("second message", || b.peek(0, 0, &mut Vec::new()) == Some(2));
        assert!(matches!(b.get(0, 0, 1, &mut out, WAIT), Err(TpError::Protocol(_))));
        b.get(0, 0, 2, &mut out, WAIT).unwrap();
        assert_eq!(out, [4.0, 5.0, 6.0]);
        // A poll does not wait.
        assert!(matches!(b.get(0, 0, 3, &mut out, Duration::ZERO), Err(TpError::Timeout { .. })));
    }
}

#[test]
fn the_protocol_is_checked() {
    let (a, b) = pair(&options(1, 2));
    assert!(matches!(a.put(1, 0, 0, &[1.0]), Err(TpError::Protocol(_))), "sequence 0 means nothing was published");
    a.put(1, 0, 5, &[1.0]).unwrap();
    assert!(matches!(a.put(1, 0, 5, &[1.0]), Err(TpError::Protocol(_))), "a sequence number is used once");
    assert!(matches!(a.put(1, 0, 4, &[1.0]), Err(TpError::Protocol(_))), "and never goes back");
    assert!(matches!(a.put(1, 0, 6, &[1.0, 2.0, 3.0]), Err(TpError::Protocol(_))), "larger than the mailbox");
    assert!(matches!(a.put(0, 0, 6, &[1.0]), Err(TpError::Protocol(_))), "no mailbox to oneself");
    assert!(matches!(a.put(2, 0, 6, &[1.0]), Err(TpError::Protocol(_))));
    assert!(matches!(a.put(1, 1, 6, &[1.0]), Err(TpError::Protocol(_))), "no such channel");
    let mut wrong = [0f32; 2];
    assert!(matches!(b.get(0, 0, 5, &mut wrong, WAIT), Err(TpError::Protocol(_))), "size mismatch");
    assert!(matches!(b.get(1, 0, 5, &mut wrong, WAIT), Err(TpError::Protocol(_))), "no mailbox from oneself");
    assert!(matches!(b.get(0, 3, 5, &mut wrong, WAIT), Err(TpError::Protocol(_))));
    assert!(matches!(b.get(0, 0, 0, &mut [], WAIT), Err(TpError::Protocol(why)) if why.contains("sequence number 0")), "no message to wait for");
    let mut right = [0f32; 1];
    b.get(0, 0, 5, &mut right, WAIT).unwrap();
    assert_eq!(right, [1.0]);
    assert_eq!(b.peek(0, 3, &mut Vec::new()), None);
}

#[test]
fn an_abort_crosses_the_link_and_ends_a_wait_on_the_other_side() {
    let (a, b) = pair(&TcpOptions { spin: Duration::ZERO, ..options(1, 1) });
    std::thread::scope(|scope| {
        let waiter = scope.spawn(|| {
            let mut out = [0f32; 1];
            b.get(0, 0, 1, &mut out, WAIT)
        });
        std::thread::sleep(Duration::from_millis(20));
        a.abort();
        assert_eq!(waiter.join().unwrap(), Err(TpError::Aborted));
    });
    assert!(a.is_aborted() && b.is_aborted());
    assert_eq!(a.put(1, 0, 1, &[1.0]), Err(TpError::Aborted));
    assert_eq!(b.put(0, 0, 1, &[1.0]), Err(TpError::Aborted));
    // Once up, the flag stays up; a second abort sends nothing and changes nothing.
    b.abort();
    assert!(a.is_aborted() && b.is_aborted());
}

/// Pins a buffer of `stream`, `SO_SNDBUF` or `SO_RCVBUF`, to about `bytes`.
fn pin_buffer(stream: &TcpStream, which: libc::c_int, bytes: libc::c_int) {
    // SAFETY: the option value is a live `c_int` of the size passed.
    let status = unsafe {
        libc::setsockopt(stream.as_raw_fd(), libc::SOL_SOCKET, which, (&raw const bytes).cast(), std::mem::size_of::<libc::c_int>() as libc::socklen_t)
    };
    assert_eq!(status, 0, "{}", io::Error::last_os_error());
}

/// A peer that completes the handshake as rank 1 of two and then never reads, with a receive
/// buffer pinned small so that the kernel cannot soak up what the leader sends.
fn silent_peer(addr: SocketAddr, options: &TcpOptions) -> TcpStream {
    let stream = TcpStream::connect(addr).unwrap();
    pin_buffer(&stream, libc::SO_RCVBUF, 4096);
    (&stream).write_all(&options.hello(1, 2, false).encode()).unwrap();
    let mut welcome = [0u8; HELLO_BYTES];
    (&stream).read_exact(&mut welcome).unwrap();
    assert!(Hello::decode(&welcome).unwrap().welcome);
    stream
}

#[test]
fn an_abort_does_not_wait_for_a_put_stuck_on_a_peer_that_stopped_reading() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    // 32 MB: far more than the send buffer and the pinned receive buffer hold.
    let values = 8 << 20;
    let opts = TcpOptions { send_timeout: WAIT, ..options(1, values) };
    let (leader, silent) = std::thread::scope(|scope| {
        let peer = scope.spawn(|| silent_peer(addr, &opts));
        (TcpTransport::leader(&listener, &opts).unwrap(), peer.join().unwrap())
    });
    let payload = vec![1.0f32; values];
    std::thread::scope(|scope| {
        let put = scope.spawn(|| leader.put(1, 0, 1, &payload));
        std::thread::sleep(Duration::from_millis(200));
        assert!(!put.is_finished(), "the put should be stuck on the full socket");
        let start = Instant::now();
        leader.abort();
        let took = start.elapsed();
        assert!(took < Duration::from_millis(500), "abort waited {took:?} for the stuck put");
        assert!(leader.is_aborted());
        // The peer goes away: the stuck put fails at once, and the abort frame with it.
        drop(silent);
        let result = put.join().unwrap();
        assert!(matches!(&result, Err(TpError::Unavailable(_))), "{result:?}");
    });
    assert_eq!(leader.put(1, 0, 2, &[1.0]), Err(TpError::Aborted));
}

/// Fills the socket to `peer` past the transport until it takes nothing more: no put is in flight.
fn jam(transport: &TcpTransport, peer: usize) {
    let stream = &transport.connections[peer].as_ref().unwrap().stream;
    pin_buffer(stream, libc::SO_SNDBUF, 1 << 14);
    let (fd, zeros) = (stream.as_raw_fd(), [0u8; 1 << 16]);
    let mut refused = 0;
    // Packets on their way to the peer's small buffer make room once or twice more.
    while refused < 10 {
        // SAFETY: `zeros` is readable for its length.
        let sent = unsafe { libc::send(fd, zeros.as_ptr().cast(), zeros.len(), libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL) };
        if sent < 0 {
            assert_eq!(io::Error::last_os_error().kind(), io::ErrorKind::WouldBlock);
            refused += 1;
            std::thread::sleep(Duration::from_millis(5));
        } else {
            refused = 0;
        }
    }
}

/// The last words of a rank to a peer that has stopped reading: nobody holds the send lock, and the
/// socket has no room. Neither an abort nor a goodbye takes the send timeout for it.
#[test]
fn an_abort_and_a_close_do_not_wait_for_room_in_a_full_socket() {
    let opts = TcpOptions { send_timeout: WAIT, ..options(1, 1) };
    for ending in ["abort", "close"] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (leader, mut silent) = std::thread::scope(|scope| {
            let peer = scope.spawn(|| silent_peer(addr, &opts));
            (TcpTransport::leader(&listener, &opts).unwrap(), peer.join().unwrap())
        });
        jam(&leader, 1);
        let start = Instant::now();
        if ending == "abort" {
            leader.abort();
            assert!(leader.is_aborted());
            drop(leader);
        } else {
            let result = leader.close(Duration::from_millis(50));
            assert!(matches!(&result, Err(TpError::Unavailable(_))), "{result:?}");
        }
        assert!(start.elapsed() < WAIT / 6, "the {ending} waited {:?} for a peer that does not read", start.elapsed());
        // When the peer reads again it finds the end of the connection behind what was sent.
        pin_buffer(&silent, libc::SO_RCVBUF, 1 << 20);
        silent.set_read_timeout(Some(WAIT)).unwrap();
        assert!(silent.read_to_end(&mut Vec::new()).unwrap() > 0, "{ending}");
    }
}

#[test]
fn an_abort_posted_during_a_put_is_never_lost() {
    for round in 0..100u64 {
        let (a, b) = pair(&options(1, 16 << 10));
        let payload = vec![0.5f32; 16 << 10];
        std::thread::scope(|scope| {
            let putter = scope.spawn(|| {
                let mut seq = 1;
                while a.put(1, 0, seq, &payload).is_ok() {
                    seq += 1;
                }
                seq
            });
            std::thread::sleep(Duration::from_micros(10 * (round % 13)));
            a.abort();
            assert!(putter.join().unwrap() >= 1);
        });
        eventually("the peer sees the abort", || b.is_aborted());
    }
}

#[test]
fn a_severed_link_ends_waits_at_once_on_both_sides_and_keeps_what_arrived() {
    for recv in [RecvMode::Block, RecvMode::Spin] {
        let (a, b) = pair(&TcpOptions { recv, ..options(2, 4) });
        a.put(1, 0, 1, &[1.0, 2.0]).unwrap();
        let mut two = [0f32; 2];
        b.get(0, 0, 1, &mut two, WAIT).unwrap();
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                let start = Instant::now();
                let mut out = [0f32; 1];
                (b.get(0, 1, 1, &mut out, WAIT), start.elapsed())
            });
            std::thread::sleep(Duration::from_millis(20));
            a.sever();
            let (result, waited) = waiter.join().unwrap();
            assert!(matches!(&result, Err(TpError::Unavailable(why)) if why.contains("rank 0")), "{result:?}");
            assert!(waited < WAIT / 2, "the loss is seen at once, not after the timeout: {waited:?}");
        });
        let mut one = [0f32; 1];
        assert!(matches!(a.get(1, 0, 1, &mut one, WAIT), Err(TpError::Unavailable(why)) if why.contains("severed")));
        assert!(matches!(a.put(1, 1, 1, &[1.0]), Err(TpError::Unavailable(_))));
        // Memory is local: what arrived before the cut is still there.
        b.get(0, 0, 1, &mut two, WAIT).unwrap();
        let mut seen = Vec::new();
        assert_eq!((b.peek(0, 0, &mut seen), seen), (Some(1), vec![1.0, 2.0]));
        // The first puts after the cut may still land in the local send buffer; then they fail.
        let mut seq = 0;
        eventually("the follower's puts fail", || {
            seq += 1;
            b.put(0, 0, seq, &[0.0]).is_err()
        });
        assert!(!a.is_aborted() && !b.is_aborted(), "a lost link is not an abort: the leader decides");
    }
}

#[test]
fn a_reused_mailbox_is_reported_not_summed() {
    let (slow, fast) = pair(&options(CHANNELS_PER_POINT, 2));
    // Round 1: the slow rank has written its partial and is held up before it reads.
    slow.put(1, 0, 1, &[1.0, 1.0]).unwrap();
    let mut out = [0f32; 2];
    allreduce::all_reduce(&fast, Algorithm::OneShot, 0, 1, &[10.0, 10.0], &mut out, WAIT).unwrap();
    assert_eq!(out, [11.0, 11.0]);
    // The fast rank is back at the same exchange point and overwrites its round-1 partial.
    fast.put(0, 0, 2, &[20.0, 20.0]).unwrap();
    eventually("the second partial", || slow.peek(1, 0, &mut Vec::new()) == Some(2));
    let late = slow.get(1, 0, 1, &mut out, Duration::from_millis(50));
    assert!(matches!(late, Err(TpError::Protocol(_))), "{late:?}");
}

#[test]
fn peek_returns_the_newest_whole_message_while_messages_stream_in() {
    const MESSAGES: u64 = 3_000;
    const CAPACITY: usize = 4_096;
    let length = |seq: u64| 1 + (seq as usize * 7919) % CAPACITY;
    let (a, b) = pair(&options(1, CAPACITY));
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let peeker = scope.spawn(|| {
            let (mut seen, mut last, mut values) = (0u64, 0u64, Vec::new());
            while !done.load(SeqCst) {
                if let Some(seq) = b.peek(0, 0, &mut values) {
                    assert_eq!(values.len(), length(seq), "message {seq}");
                    assert!(values.iter().all(|&v| v == seq as f32), "message {seq} is torn");
                    assert!(seq >= last);
                    (seen, last) = (seen + 1, seq);
                }
            }
            seen
        });
        let payload: Vec<f32> = vec![0.0; CAPACITY];
        let mut message = payload.clone();
        for seq in 1..=MESSAGES {
            message[..length(seq)].fill(seq as f32);
            a.put(1, 0, seq, &message[..length(seq)]).unwrap();
        }
        eventually("every message", || b.peek(0, 0, &mut Vec::new()) == Some(MESSAGES));
        done.store(true, SeqCst);
        assert!(peeker.join().unwrap() > 0);
    });
    a.abort();
    let mut last = Vec::new();
    assert_eq!(b.peek(0, 0, &mut last), Some(MESSAGES), "peek works after an abort");
    assert_eq!(last.len(), length(MESSAGES));
}

fn partial(rank: usize, round: u64, n: usize) -> Vec<f32> {
    (0..n).map(|i| ((rank * 7919 + i * 104_729 + round as usize * 31) % 1000) as f32 * 10f32.powi(rank as i32 * 3 - 4) + 1e-3 * i as f32).collect()
}

fn sum_bits(round: u64, n: usize) -> Vec<u32> {
    partial(0, round, n).iter().zip(partial(1, round, n)).map(|(a, b)| (a + b).to_bits()).collect()
}

/// The loop of gate G-T1 on a real socket: one double-buffered exchange point, two free-running
/// threads, every result checked bit for bit, in both receive modes.
#[test]
fn a_loop_over_one_exchange_point_is_bit_exact_over_tcp() {
    const ROUNDS: u64 = 3_000;
    const N: usize = 96;
    for recv in [RecvMode::Block, RecvMode::Spin] {
        let (a, b) = pair(&TcpOptions { recv, ..options(collective::channels(1), N) });
        std::thread::scope(|scope| {
            for t in [&a, &b] {
                scope.spawn(move || {
                    let mut c = Collectives::new(t, &[N]).unwrap();
                    let mut out = vec![0f32; N];
                    for round in 0..ROUNDS {
                        c.all_reduce(0, &partial(t.rank(), round, N), &mut out, WAIT).unwrap();
                        assert_eq!(out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), sum_bits(round, N), "{recv:?}, rank {}, round {round}", t.rank());
                    }
                });
            }
        });
        assert_eq!((a.puts(), b.puts()), (ROUNDS, ROUNDS));
    }
}

#[test]
fn reduce_scatter_and_all_gather_cross_the_socket() {
    const N: usize = 10;
    let (a, b) = pair(&options(collective::channels(2), N));
    std::thread::scope(|scope| {
        for t in [&a, &b] {
            scope.spawn(move || {
                let rank = t.rank();
                let mut c = Collectives::new(t, &[N, N]).unwrap();
                let mine = partial(rank, 7, N);
                let mut part = vec![0f32; collective::own_range(rank, 4, N).len()];
                c.reduce_scatter(0, 4, &mine, &mut part, WAIT).unwrap();
                let want = sum_bits(7, N);
                assert_eq!(part.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want[collective::own_range(rank, 4, N)]);
                let mut whole = vec![0f32; N];
                c.all_gather(1, &part, &mut whole, WAIT).unwrap();
                assert_eq!(whole.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want);
                // A poll before the peer posts is pending, and changes nothing.
                c.post(0, Op::AllReduce, &mine).unwrap();
                if rank == 0 {
                    let mut out = vec![0f32; N];
                    while c.poll(0, &mut out).unwrap() == Poll::Pending {}
                    assert_eq!(out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), sum_bits(7, N));
                } else {
                    let mut out = vec![0f32; N];
                    c.wait(0, &mut out, WAIT).unwrap();
                }
            });
        }
    });
}

#[test]
fn three_ranks_get_the_same_bits_from_both_algorithms() {
    const ROUNDS: u64 = 200;
    const N: usize = 33;
    let world = 3;
    let ranks = mesh(world, &options(2 * CHANNELS_PER_POINT, N));
    for algorithm in [Algorithm::OneShot, Algorithm::Ring] {
        let offset = if algorithm == Algorithm::OneShot { 0 } else { ROUNDS };
        let results = std::thread::scope(|scope| {
            let handles: Vec<_> = ranks
                .iter()
                .map(|t| {
                    scope.spawn(move || {
                        (1..=ROUNDS)
                            .map(|round| {
                                let mut out = vec![0f32; N];
                                let seq = offset + round;
                                allreduce::all_reduce(t, algorithm, (round % 2) as usize, seq, &partial(t.rank(), round, N), &mut out, WAIT).unwrap();
                                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
        });
        for round in 1..=ROUNDS {
            let mut want = partial(0, round, N);
            for rank in 1..world {
                want.iter_mut().zip(partial(rank, round, N)).for_each(|(w, v)| *w += v);
            }
            let want: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
            for (rank, got) in results.iter().enumerate() {
                assert_eq!(got[round as usize - 1], want, "{algorithm:?}, rank {rank}, round {round}");
            }
        }
    }
    let writes: u64 = ranks.iter().map(TcpTransport::puts).sum();
    assert_eq!(writes, ROUNDS * (Algorithm::OneShot.writes(world) + Algorithm::Ring.writes(world)) as u64);
}

#[test]
fn large_messages_arrive_whole() {
    const N: usize = 1 << 20;
    // One mailbox per message: the producer does not wait for the consumer here.
    let (a, b) = pair(&options(4, N));
    let big: Vec<f32> = (0..N).map(|i| i as f32 * 0.25).collect();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for seq in 1..=4 {
                a.put(1, seq as usize - 1, seq, &big[..N - seq as usize]).unwrap();
            }
        });
        let mut out = vec![0f32; N];
        for seq in 1..=4u64 {
            let len = N - seq as usize;
            b.get(0, seq as usize - 1, seq, &mut out[..len], WAIT).unwrap();
            assert!(out[..len] == big[..len], "message {seq}");
        }
    });
    assert_eq!(a.bytes_sent(), 4 * (4 * N as u64) - 4 * (1 + 2 + 3 + 4));
}

#[test]
fn mismatched_peers_do_not_connect() {
    let base = TcpOptions { connect_timeout: Duration::from_secs(5), ..options(2, 8) };
    let cases = [
        (TcpOptions { digest: wire::digest_of(&[b"other artifact"]), ..base.clone() }, "digest"),
        (TcpOptions { capacity: 9, ..base.clone() }, "values per mailbox"),
        (TcpOptions { channels: 3, ..base.clone() }, "mailboxes per peer"),
    ];
    for (theirs, what) in cases {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (leader, follower) = std::thread::scope(|scope| {
            let follower = scope.spawn(|| TcpTransport::follower(addr, &theirs));
            (TcpTransport::leader(&listener, &base), follower.join().unwrap())
        });
        for (side, result) in [("leader", leader), ("follower", follower)] {
            match result {
                Err(TpError::Unavailable(why)) => assert!(why.contains(what), "{side}: {why}"),
                other => panic!("{side} connected to a peer whose {what} differs: {other:?}"),
            }
        }
    }
    // A world of three is not a world of two.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::scope(|scope| {
        let follower = scope.spawn(|| TcpTransport::establish(1, 3, Some(&TcpListener::bind("127.0.0.1:0").unwrap()), &[addr], &base));
        assert!(matches!(TcpTransport::leader(&listener, &base), Err(TpError::Unavailable(why)) if why.contains("world")));
        assert!(matches!(follower.join().unwrap(), Err(TpError::Unavailable(why)) if why.contains("world")));
    });
}

#[test]
fn a_stray_client_does_not_take_the_place_of_a_rank() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let options = options(1, 1);
    let mut stray = TcpStream::connect(addr).unwrap();
    stray.write_all(&[b'x'; HELLO_BYTES]).unwrap();
    let (a, b) = std::thread::scope(|scope| {
        let follower = scope.spawn(|| TcpTransport::follower(addr, &options).unwrap());
        (TcpTransport::leader(&listener, &options).unwrap(), follower.join().unwrap())
    });
    a.put(1, 0, 1, &[3.0]).unwrap();
    let mut out = [0f32];
    b.get(0, 0, 1, &mut out, WAIT).unwrap();
    assert_eq!(out, [3.0]);
}

/// A rank that dialed and ended before its hello leaves a connection that says nothing more. To the handshake
/// that is a stray client, and the rank may still come: it waits on. Who started the rank and saw it end knows
/// better, and its word ends the wait.
#[test]
fn the_wait_for_a_rank_ends_when_its_caller_says_that_it_will_not_come() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    drop(TcpStream::connect(listener.local_addr().unwrap()).unwrap());
    let (start, mut asked) = (Instant::now(), 0);
    let mut gone = || {
        asked += 1;
        (asked == 3).then(|| "rank 1 was seen to end".to_string())
    };
    let refused = TcpTransport::leader_unless(&listener, &options(1, 1), &mut gone);
    assert!(matches!(&refused, Err(TpError::Unavailable(why)) if why == "ranks [1] did not connect to rank 0: rank 1 was seen to end"), "{refused:?}");
    assert!(start.elapsed() < WAIT / 3, "after {:?}, of the {WAIT:?} to connect", start.elapsed());
    assert_eq!(asked, 3, "asked until it said so, and not again");
    // Nobody asked, nobody answers: the listener is as it was, and two ranks meet on it.
    meet_and_exchange(&listener, &options(1, 1));
}

/// A connection to `addr` whose client has said `hello` and not yet read the answer.
fn dial_as(addr: SocketAddr, hello: &Hello) -> TcpStream {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.write_all(&hello.encode()).unwrap();
    stream
}

/// Both ranks of two meet on `listener`, and a message goes through.
fn meet_and_exchange(listener: &TcpListener, options: &TcpOptions) {
    let addr = listener.local_addr().unwrap();
    let (a, b) = std::thread::scope(|scope| {
        let follower = scope.spawn(|| TcpTransport::follower(addr, options));
        (TcpTransport::leader(listener, options), follower.join().unwrap())
    });
    let (a, b) = (a.unwrap(), b.unwrap());
    a.put(1, 0, 1, &[3.0]).unwrap();
    let mut out = [0f32];
    b.get(0, 0, 1, &mut out, WAIT).unwrap();
    assert_eq!(out, [3.0]);
}

/// A follower that dialed before the leader served its listener, and was gone by then: its whole hello
/// is there to be read. The follower that lives gets the place.
#[test]
fn a_rank_that_has_left_does_not_take_its_place() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let options = TcpOptions { connect_timeout: WAIT / 6, ..options(1, 1) };
    for _ in 0..3 {
        drop(dial_as(listener.local_addr().unwrap(), &options.hello(1, 2, false)));
    }
    meet_and_exchange(&listener, &options);
}

/// Rank 2 of three is let in, dies while rank 1 is still waited for, and is started again.
#[test]
fn a_rank_that_comes_again_takes_the_place_of_its_dead_connection() {
    let options = &TcpOptions { connect_timeout: WAIT / 6, ..options(1, 1) };
    let listeners = &[(); 2].map(|()| TcpListener::bind("127.0.0.1:0").unwrap());
    let addrs = &listeners.each_ref().map(|l| l.local_addr().unwrap());
    // Whoever of the two comes first, the last to come completes the mesh.
    for late in [1, 2] {
        let ranks = std::thread::scope(|scope| {
            let zero = scope.spawn(|| TcpTransport::establish(0, 3, Some(&listeners[0]), &[], options));
            let mut first_life = dial_as(addrs[0], &options.hello(2, 3, false));
            first_life.read_exact(&mut [0u8; HELLO_BYTES]).unwrap();
            drop(first_life);
            let establish = move |rank: usize| {
                std::thread::sleep(if rank == late { SHORT } else { Duration::ZERO });
                TcpTransport::establish(rank, 3, listeners.get(rank), &addrs[..rank], options)
            };
            let (one, two) = (scope.spawn(move || establish(1)), scope.spawn(move || establish(2)));
            [zero, one, two].map(|r| r.join().unwrap().unwrap())
        });
        ranks[2].put(0, 0, 1, &[2.0]).unwrap();
        let mut out = [0f32];
        ranks[0].get(2, 0, 1, &mut out, WAIT).unwrap();
        assert_eq!(out, [2.0]);
    }
}

/// The version is compared like the rest of a hello: a refusal on both sides, with the reason, and
/// long before the connect timeout. A later version may have a shorter hello and wait for the answer.
#[test]
fn another_version_of_the_format_is_refused_on_both_sides_at_once() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let options = TcpOptions { hello_timeout: WAIT, ..options(1, 1) };
    let next_version = |welcome: bool| {
        let mut bytes = options.hello(usize::from(!welcome), 2, welcome).encode();
        bytes[4] = 2;
        bytes
    };
    let refused = |result: Result<TcpTransport, TpError>, start: Instant| {
        assert!(matches!(&result, Err(TpError::Unavailable(why)) if why.contains("format version 2, this side speaks 1")), "{result:?}");
        assert!(start.elapsed() < WAIT / 3, "after {:?}", start.elapsed());
    };
    for sent in [HELLO_BYTES, 8] {
        let mut dialer = TcpStream::connect(addr).unwrap();
        dialer.write_all(&next_version(false)[..sent]).unwrap();
        refused(TcpTransport::leader(&listener, &options), Instant::now());
        let mut answer = [0u8; HELLO_BYTES];
        dialer.read_exact(&mut answer).unwrap();
        assert!(Hello::decode(&answer).unwrap().welcome, "the other side learns what this one speaks");

        let start = Instant::now();
        std::thread::scope(|scope| {
            let follower = scope.spawn(|| TcpTransport::follower(addr, &options));
            let (mut dialed, _) = listener.accept().unwrap();
            dialed.write_all(&next_version(true)[..sent]).unwrap();
            refused(follower.join().unwrap(), start);
        });
    }
}

/// A socket connected to itself: bound first, then connected to its own address. The system makes one
/// when nobody listens on a port of the ephemeral range and it gives a dialer that very port.
fn self_connected() -> TcpStream {
    use std::os::fd::FromRawFd;
    let mut len = std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t;
    // SAFETY: the descriptor is new and gets one owner; every address is a live `sockaddr_in` of `len`
    // bytes, for which all-zero is valid.
    unsafe {
        let fd = libc::socket(libc::AF_INET, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0);
        assert!(fd >= 0, "{}", io::Error::last_os_error());
        let stream = TcpStream::from_raw_fd(fd);
        let mut addr: libc::sockaddr_in = std::mem::zeroed();
        addr.sin_family = libc::AF_INET as libc::sa_family_t;
        addr.sin_addr.s_addr = u32::from(std::net::Ipv4Addr::LOCALHOST).to_be();
        assert_eq!(libc::bind(fd, (&raw const addr).cast(), len), 0, "{}", io::Error::last_os_error());
        assert_eq!(libc::getsockname(fd, (&raw mut addr).cast(), &mut len), 0, "{}", io::Error::last_os_error());
        assert_eq!(libc::connect(fd, (&raw const addr).cast(), len), 0, "{}", io::Error::last_os_error());
        stream
    }
}

/// A rank that dials before anyone listens can reach itself. Its own hello is not the answer of a rank
/// that refuses it: it dials again.
#[test]
fn a_rank_that_hears_its_own_hello_dials_again() {
    let options = TcpOptions { connect_timeout: WAIT / 6, ..options(1, 1) };
    let own = self_connected();
    assert_eq!(own.local_addr().unwrap(), own.peer_addr().unwrap());
    let heard = exchange_hellos(&own, &options.hello(1, 2, false), Deadline::after(WAIT));
    assert!(matches!(&heard, Err(why) if why.contains("own hello")), "{heard:?}");

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::scope(|scope| {
        let follower = scope.spawn(|| TcpTransport::follower(addr, &options));
        let mut echo = listener.accept().unwrap().0;
        let mut hello = [0u8; HELLO_BYTES];
        echo.read_exact(&mut hello).unwrap();
        echo.write_all(&hello).unwrap();
        TcpTransport::leader(&listener, &options).unwrap();
        follower.join().unwrap().unwrap();
    });
}

/// The connect timeout is for the whole hello, not for each of its bytes.
#[test]
fn an_answer_that_trickles_in_does_not_stretch_the_connect_timeout() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let options = TcpOptions { connect_timeout: Duration::from_millis(300), ..options(1, 1) };
    let welcome = options.hello(0, 2, true).encode();
    let (result, took) = std::thread::scope(|scope| {
        let follower = scope.spawn(|| {
            let start = Instant::now();
            (TcpTransport::follower(addr, &options), start.elapsed())
        });
        let mut dialed = listener.accept().unwrap().0;
        for byte in welcome {
            std::thread::sleep(Duration::from_millis(50));
            // The follower has hung up.
            if dialed.write_all(&[byte]).is_err() {
                break;
            }
        }
        follower.join().unwrap()
    });
    assert!(matches!(&result, Err(TpError::Unavailable(why)) if why.contains("no hello in time")), "{result:?}");
    assert!(took >= options.connect_timeout && took < Duration::from_secs(2), "{took:?}");
}

#[test]
fn the_listener_is_left_as_it_was_found() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let options = TcpOptions { connect_timeout: SHORT, ..options(1, 1) };
    for nonblocking in [true, false] {
        listener.set_nonblocking(nonblocking).unwrap();
        assert!(TcpTransport::leader(&listener, &options).is_err(), "nobody dials");
        assert_eq!(is_nonblocking(&listener).unwrap(), nonblocking);
    }
}

/// `Duration::MAX` is "no bound" wherever a duration is taken: no clock overflows on it.
#[test]
fn waits_without_end_are_allowed() {
    const MAX: Duration = Duration::MAX;
    for spin in [Duration::ZERO, MAX] {
        let (a, b) = pair(&TcpOptions { connect_timeout: MAX, hello_timeout: MAX, send_timeout: MAX, spin, ..options(1, 1) });
        let mut out = [0f32];
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| b.get(0, 0, 1, &mut out, MAX));
            std::thread::sleep(SHORT);
            a.put(1, 0, 1, &[2.0]).unwrap();
            waiter.join().unwrap().unwrap();
        });
        assert_eq!(out, [2.0]);
        std::thread::scope(|scope| {
            let closing = scope.spawn(|| b.close(MAX));
            a.close(MAX).unwrap();
            closing.join().unwrap().unwrap();
        });
    }
}

/// Options that cannot work are refused before a peer is dialed or waited for.
#[test]
fn a_send_timeout_of_zero_is_refused_at_once() {
    let options = TcpOptions { send_timeout: Duration::ZERO, ..options(1, 1) };
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let start = Instant::now();
    for result in [TcpTransport::leader(&listener, &options), TcpTransport::follower(listener.local_addr().unwrap(), &options)] {
        assert!(matches!(&result, Err(TpError::Protocol(why)) if why.contains("send timeout")), "{result:?}");
    }
    assert!(start.elapsed() < WAIT / 3);
}

/// Connections that reach the listener before any rank does and never finish a hello: one says
/// nothing at all, the others stop in the middle of one.
fn unfinished_hellos(addr: SocketAddr, hello: &Hello) -> Vec<TcpStream> {
    [0, 1, HELLO_BYTES / 2, HELLO_BYTES - 1]
        .map(|sent| {
            let mut stray = TcpStream::connect(addr).unwrap();
            stray.write_all(&hello.encode()[..sent]).unwrap();
            stray
        })
        .into()
}

/// P2-21: the leader read the hello of one connection at a time and gave each the whole connect
/// timeout, so a single silent client kept every rank out.
#[test]
fn a_silent_connection_does_not_block_the_rendezvous() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    // The strays keep their places all the time, so that waiting for one would show.
    let options = TcpOptions { hello_timeout: WAIT, ..options(1, 1) };
    let strays = unfinished_hellos(addr, &options.hello(1, 2, false));
    let start = Instant::now();
    let (a, b) = std::thread::scope(|scope| {
        let follower = scope.spawn(|| TcpTransport::follower(addr, &options));
        (TcpTransport::leader(&listener, &options), follower.join().unwrap())
    });
    let (a, b) = (a.unwrap(), b.unwrap());
    assert!(start.elapsed() < WAIT / 3, "the rendezvous waited {:?} with {} silent connections", start.elapsed(), strays.len());
    a.put(1, 0, 1, &[3.0]).unwrap();
    let mut out = [0f32];
    b.get(0, 0, 1, &mut out, WAIT).unwrap();
    assert_eq!(out, [3.0]);
}

/// The same with more than one rank to wait for: every listener of a mesh has its strays.
#[test]
fn silent_connections_do_not_block_a_mesh() {
    let world = 3;
    let listeners: Vec<TcpListener> = (0..world - 1).map(|_| TcpListener::bind("127.0.0.1:0").unwrap()).collect();
    let addrs: Vec<SocketAddr> = listeners.iter().map(|l| l.local_addr().unwrap()).collect();
    let options = TcpOptions { hello_timeout: WAIT, ..options(1, 1) };
    let _strays: Vec<_> = addrs.iter().map(|&addr| unfinished_hellos(addr, &options.hello(2, world, false))).collect();
    let start = Instant::now();
    let ranks: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..world)
            .map(|rank| (rank, listeners.get(rank), &addrs[..rank]))
            .map(|(rank, l, lower)| {
                let options = &options;
                scope.spawn(move || TcpTransport::establish(rank, world, l, lower, options))
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (rank, end) in ranks.into_iter().enumerate() {
        assert_eq!(end.map(|t| t.rank()), Ok(rank));
    }
    assert!(start.elapsed() < WAIT / 3, "the mesh waited {:?}", start.elapsed());
}

/// Whether the other side has closed `stream`.
fn is_closed(mut stream: &TcpStream) -> bool {
    stream.set_nonblocking(true).unwrap();
    match stream.read(&mut [0u8]) {
        Ok(0) => true,
        Err(e) if e.kind() == io::ErrorKind::WouldBlock => false,
        Err(e) if e.kind() == io::ErrorKind::ConnectionReset => true,
        other => panic!("{other:?}"),
    }
}

/// Every connection has its own time for its hello: a stray loses its place while the leader
/// still waits, and a rank whose hello arrives in pieces within that time is let in.
#[test]
fn an_accepted_connection_has_its_own_time_for_its_hello() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let options = TcpOptions { hello_timeout: Duration::from_secs(1), ..options(1, 1) };
    let hello = options.hello(1, 2, false).encode();
    let strays = unfinished_hellos(addr, &options.hello(1, 2, false));
    std::thread::scope(|scope| {
        let leader = scope.spawn(|| TcpTransport::leader(&listener, &options));
        eventually("the strays are dropped", || strays.iter().all(is_closed));
        assert!(!leader.is_finished(), "the leader goes on waiting for its rank");
        let mut rank = TcpStream::connect(addr).unwrap();
        for piece in hello.chunks(HELLO_BYTES / 4) {
            rank.write_all(piece).unwrap();
            std::thread::sleep(Duration::from_millis(10));
        }
        let mut welcome = [0u8; HELLO_BYTES];
        rank.read_exact(&mut welcome).unwrap();
        assert!(Hello::decode(&welcome).unwrap().welcome);
        assert_eq!(leader.join().unwrap().unwrap().peer_addr(1), Some(rank.local_addr().unwrap()));
    });
    // The listener is handed back as it came: `accept` waits again.
    let late = std::thread::scope(|scope| {
        let accepting = scope.spawn(|| listener.accept());
        std::thread::sleep(Duration::from_millis(20));
        let waits = !accepting.is_finished();
        let _wake = TcpStream::connect(addr).unwrap();
        accepting.join().unwrap().unwrap();
        waits
    });
    assert!(late, "the listener was left non-blocking");
}

/// More silent connections than the leader keeps: the oldest make room, and the rank gets in.
#[test]
fn a_flood_of_silent_connections_is_bounded() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    // A hello timeout that never runs out here: only the bound can drop a stray.
    let options = TcpOptions { hello_timeout: WAIT, ..options(1, 1) };
    std::thread::scope(|scope| {
        let leader = scope.spawn(|| TcpTransport::leader(&listener, &options));
        let strays: Vec<TcpStream> = (0..MAX_GREETINGS + 8).map(|_| TcpStream::connect(addr).unwrap()).collect();
        eventually("the oldest strays are dropped", || strays[..8].iter().all(is_closed));
        assert!(!strays[8..].iter().any(is_closed), "the others keep their place");
        TcpTransport::follower(addr, &options).unwrap();
        leader.join().unwrap().unwrap();
    });
}

/// A connection that ends before the answer says nothing about the rank at that address, whether
/// the hello was read or not: the follower dials again until its time is over.
#[test]
fn a_connection_that_ends_before_the_answer_is_dialed_again() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let accept = || {
        let mut dialed = None;
        eventually("the follower dials", || {
            dialed = listener.accept().ok();
            dialed.is_some()
        });
        dialed.unwrap().0
    };
    let options = options(1, 1);
    let (a, b) = std::thread::scope(|scope| {
        let follower = scope.spawn(|| TcpTransport::follower(addr, &options));
        drop(accept());
        accept().read_exact(&mut [0u8; HELLO_BYTES]).unwrap();
        (TcpTransport::leader(&listener, &options).unwrap(), follower.join().unwrap().unwrap())
    });
    a.put(1, 0, 1, &[3.0]).unwrap();
    let mut out = [0f32];
    b.get(0, 0, 1, &mut out, WAIT).unwrap();
    assert_eq!(out, [3.0]);
    // An address that hangs up every time is given up with the connect timeout, not before.
    listener.set_nonblocking(true).unwrap();
    let options = TcpOptions { connect_timeout: Duration::from_millis(200), ..options };
    let start = Instant::now();
    let (result, dialed) = std::thread::scope(|scope| {
        let follower = scope.spawn(|| TcpTransport::follower(addr, &options));
        let mut dialed = 0;
        while !follower.is_finished() {
            dialed += usize::from(listener.accept().is_ok());
            std::thread::sleep(Duration::from_millis(1));
        }
        (follower.join().unwrap(), dialed)
    });
    assert!(matches!(&result, Err(TpError::Unavailable(why)) if why.starts_with(&format!("rank 0 at {addr}: "))), "{result:?}");
    assert!(start.elapsed() >= options.connect_timeout && dialed > 0, "{dialed} connections in {:?}", start.elapsed());
}

#[test]
fn nobody_listening_is_unavailable_after_the_connect_timeout() {
    // Port 1 lies below the ports the system hands out, so no other test's listener gets it.
    let addr = SocketAddr::from(([127, 0, 0, 1], 1));
    let start = Instant::now();
    let result = TcpTransport::follower(addr, &TcpOptions { connect_timeout: Duration::from_millis(200), ..TcpOptions::new(1, 1) });
    assert!(matches!(&result, Err(TpError::Unavailable(why)) if why.contains("did not accept")), "{result:?}");
    assert!(start.elapsed() >= Duration::from_millis(200));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let result = TcpTransport::leader(&listener, &TcpOptions { connect_timeout: Duration::from_millis(100), ..TcpOptions::new(1, 1) });
    assert!(matches!(&result, Err(TpError::Unavailable(why)) if why.contains("did not connect")), "{result:?}");
    assert!(matches!(TcpTransport::establish(0, 2, None, &[], &TcpOptions::new(1, 1)), Err(TpError::Protocol(_))), "rank 0 of two needs a listener");
    assert!(matches!(TcpTransport::establish(2, 2, None, &[], &TcpOptions::new(1, 1)), Err(TpError::Protocol(_))));
}

#[test]
fn close_is_orderly_and_a_drop_ends_the_peers_waits() {
    let (a, b) = pair(&options(1, 1));
    a.put(1, 0, 1, &[1.0]).unwrap();
    std::thread::scope(|scope| {
        let closing = scope.spawn(|| b.close(WAIT));
        a.close(WAIT).unwrap();
        closing.join().unwrap().unwrap();
    });
    let (a, b) = pair(&options(1, 1));
    a.put(1, 0, 1, &[5.0]).unwrap();
    drop(a);
    let mut out = [0f32];
    b.get(0, 0, 1, &mut out, WAIT).unwrap();
    assert_eq!(out, [5.0], "what was sent before the drop arrives");
    let result = b.get(0, 0, 2, &mut out, WAIT);
    assert!(matches!(&result, Err(TpError::Unavailable(why)) if why.contains("closed its end")), "{result:?}");
    // A drop says goodbye too; only a process that dies does not (tests/tcp_two_process.rs).
    b.close(Duration::from_millis(50)).unwrap();
}

#[test]
fn close_after_a_lost_link_reports_the_loss_at_once() {
    let (a, b) = pair(&options(1, 1));
    a.sever();
    eventually("the follower sees the cut", || matches!(b.get(0, 0, 1, &mut [0f32], Duration::ZERO), Err(TpError::Unavailable(_))));
    for (t, expected) in [(a, "severed"), (b, "rank 0 is gone")] {
        let start = Instant::now();
        let result = t.close(WAIT);
        assert!(matches!(&result, Err(TpError::Unavailable(why)) if why.contains(expected)), "{result:?}");
        assert!(start.elapsed() < WAIT / 2, "the end was known already: {:?}", start.elapsed());
    }
}

/// Rank 0 of two, and the connection of a peer that has said hello as rank 1: what it sends from here on is the test's.
fn with_raw_peer(options: &TcpOptions) -> (TcpTransport, TcpStream) {
    let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::scope(|scope| {
        let peer = scope.spawn(|| silent_peer(addr, options));
        (TcpTransport::leader(&listener, options).unwrap(), peer.join().unwrap())
    })
}

/// A data frame as a rank writes it.
fn frame(channel: u32, seq: u64, values: &[f32]) -> Vec<u8> {
    let header = Header { kind: Kind::Data, channel, len: values.len() as u32, seq };
    [&header.encode()[..], as_bytes(values)].concat()
}

/// After the hello a header is checked like one: its magic, its version, its kind, its reserved bytes, and that
/// it names a mailbox, a length and a sequence number that the receiver has. The first one that does not ends the
/// connection with the reason, for the waits and for the peer. What arrived before it stays.
#[test]
fn a_damaged_frame_header_ends_the_connection_and_says_why() {
    let good = Header { kind: Kind::Data, channel: 0, len: 1, seq: 2 }.encode();
    let with = |at: usize, byte: u8| {
        let mut bytes = good;
        bytes[at] = byte;
        bytes
    };
    let of = |channel, len, seq| Header { kind: Kind::Data, channel, len, seq }.encode();
    let damaged = [
        (with(0, b'X'), "bad magic [58, 50, 54, 50]: the peer does not speak this format, or the stream lost its framing"),
        (with(4, 2), "format version 2, this side speaks 1"),
        (with(6, 9), "unknown frame kind 9"),
        (with(31, 1), "the reserved bytes of a frame header are not zero"),
        (of(2, 1, 2), "1 values for mailbox 2, of 2 mailboxes of 4 values"),
        (of(0, 5, 2), "5 values for mailbox 0, of 2 mailboxes of 4 values"),
        (of(0, 1, 1), "sequence 1 does not advance mailbox 0 from 1"),
        (of(0, 1, 0), "sequence 0 does not advance mailbox 0 from 1"),
        (Header { kind: Kind::Bye, channel: 0, len: 0, seq: 3 }.encode(), "a Bye frame with channel 0, 0 values and sequence 3"),
        (Header { kind: Kind::Abort, channel: 0, len: 1, seq: 0 }.encode(), "a Abort frame with channel 0, 1 values and sequence 0"),
    ];
    for recv in [RecvMode::Block, RecvMode::Spin] {
        for (header, reason) in damaged {
            let (leader, mut peer) = with_raw_peer(&TcpOptions { recv, ..options(2, 4) });
            peer.write_all(&frame(0, 1, &[1.0, 2.0])).unwrap();
            // The values that a frame of this header would have: they are not read.
            peer.write_all(&[&header[..], as_bytes(&[9.0f32; 4])].concat()).unwrap();
            let mut out = [0f32; 2];
            leader.get(1, 0, 1, &mut out, WAIT).unwrap();
            let start = Instant::now();
            let refused = leader.get(1, 0, 2, &mut [0f32], WAIT);
            assert_eq!(refused, Err(TpError::Protocol(format!("rank 1 broke the wire format: {reason}"))), "{recv:?}");
            assert!(start.elapsed() < WAIT / 3, "{reason}: known after {:?}", start.elapsed());
            assert!(!leader.is_aborted(), "{reason}: a broken connection is not an abort");
            // The other mailbox of the peer has the same end, and the message before it is still there.
            assert!(matches!(leader.get(1, 1, 1, &mut [0f32], WAIT), Err(TpError::Protocol(_))), "{reason}");
            let mut seen = Vec::new();
            assert_eq!((leader.peek(1, 0, &mut seen), &seen[..], leader.delivered()), (Some(1), &[1.0, 2.0][..], 1), "{reason}");
            // The connection is cut: the peer finds its end, and nothing is put into it any more.
            eventually("the peer is cut off", || is_closed(&peer));
            assert!(matches!(leader.put(1, 0, 1, &[1.0]), Err(TpError::Unavailable(_))), "{reason}");
            let closed = leader.close(WAIT);
            assert!(matches!(&closed, Err(TpError::Unavailable(why)) if why.contains(reason)), "{closed:?}");
        }
    }
}

/// The frame has no checksum of its own: TCP has one for the bytes, and a message that needs more has a seal
/// (`crate::seal`). So a payload that the sender wrote wrongly is delivered as it came, and the seal refuses it.
#[test]
fn a_damaged_payload_is_delivered_and_refused_by_its_seal() {
    use crate::seal::{self, Witness};
    let (leader, mut peer) = with_raw_peer(&options(1, 8));
    let mut message = vec![1.0f32, 2.0, 3.0];
    seal::close(&mut message, 1, Witness::default());
    let mut damaged = message.clone();
    damaged[1] = f32::from_bits(damaged[1].to_bits() ^ 1);
    peer.write_all(&frame(0, 1, &damaged)).unwrap();
    let mut out = vec![0f32; message.len()];
    leader.get(1, 0, 1, &mut out, WAIT).unwrap();
    assert_eq!(out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), damaged.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    assert_eq!(seal::open(&out, 1, 0, 1, Witness::default()), Err(TpError::Damaged { src: 1, channel: 0, seq: 1 }));
    assert_eq!(seal::open(&message, 1, 0, 1, Witness::default()), Ok(&[1.0, 2.0, 3.0][..]));
}

/// A frame of which only a part has come is no message: no flag is raised for it, a wait for it runs out, and
/// the message before it is still the newest. When the rest comes it is one.
#[test]
fn half_a_frame_is_no_message_until_the_rest_has_come() {
    let second = frame(0, 2, &[5.0, 6.0, 7.0, 8.0]);
    for recv in [RecvMode::Block, RecvMode::Spin] {
        // In the header, at its end, and in the payload.
        for sent in [HEADER_BYTES / 2, HEADER_BYTES, HEADER_BYTES + 6] {
            let (leader, mut peer) = with_raw_peer(&TcpOptions { recv, ..options(1, 4) });
            peer.write_all(&frame(0, 1, &[1.0, 2.0])).unwrap();
            peer.write_all(&second[..sent]).unwrap();
            let mut out = [0f32; 4];
            leader.get(1, 0, 1, &mut out[..2], WAIT).unwrap();
            let waited = leader.get(1, 0, 2, &mut out, SHORT);
            assert!(matches!(waited, Err(TpError::Timeout { src: 1, channel: 0, seq: 2, .. })), "{recv:?}, {sent} bytes: {waited:?}");
            let mut seen = Vec::new();
            assert_eq!((leader.peek(1, 0, &mut seen), &seen[..], leader.delivered()), (Some(1), &[1.0, 2.0][..], 1), "{recv:?}, {sent} bytes");
            peer.write_all(&second[sent..]).unwrap();
            leader.get(1, 0, 2, &mut out, WAIT).unwrap();
            assert_eq!((out, leader.delivered(), leader.bytes_received()), ([5.0, 6.0, 7.0, 8.0], 2, 24), "{recv:?}, {sent} bytes");
        }
    }
}

/// A connection that ends in the middle of a frame has lost its peer, and that is what a wait is told: at once,
/// and not that a message has come. The half of the payload that arrived is in no mailbox.
#[test]
fn a_frame_that_is_cut_off_is_the_loss_of_the_peer() {
    let second = frame(0, 2, &[5.0, 6.0, 7.0, 8.0]);
    for recv in [RecvMode::Block, RecvMode::Spin] {
        for sent in [1, HEADER_BYTES - 1, HEADER_BYTES, HEADER_BYTES + 6, second.len() - 1] {
            let (leader, mut peer) = with_raw_peer(&TcpOptions { recv, ..options(1, 4) });
            peer.write_all(&frame(0, 1, &[1.0, 2.0])).unwrap();
            peer.write_all(&second[..sent]).unwrap();
            drop(peer);
            let start = Instant::now();
            let lost = leader.get(1, 0, 2, &mut [0f32; 4], WAIT);
            assert!(matches!(&lost, Err(TpError::Unavailable(why)) if why.starts_with("rank 1 is gone: ")), "{recv:?}, {sent} bytes: {lost:?}");
            assert!(start.elapsed() < WAIT / 3, "{recv:?}, {sent} bytes: known after {:?}", start.elapsed());
            let mut seen = Vec::new();
            assert_eq!((leader.peek(1, 0, &mut seen), &seen[..], leader.delivered()), (Some(1), &[1.0, 2.0][..], 1), "{recv:?}, {sent} bytes");
            let mut out = [0f32; 2];
            leader.get(1, 0, 1, &mut out, WAIT).unwrap();
            assert_eq!(out, [1.0, 2.0]);
        }
    }
}

/// `send_timeout` runs out: a put into a peer that has stopped reading fails after it, and no later than twice
/// that. The connection has lost its framing with the frame that was cut off, so it is cut, for the puts after it
/// and for the peer.
#[test]
fn a_put_into_a_peer_that_has_stopped_reading_fails_when_the_send_timeout_runs_out() {
    let send_timeout = Duration::from_millis(300);
    // 32 MB: far more than the send buffer and the pinned receive buffer hold.
    let values = 8 << 20;
    let (leader, mut silent) = with_raw_peer(&TcpOptions { send_timeout, ..options(1, values) });
    pin_buffer(&silent, libc::SO_RCVBUF, 1 << 18);
    let payload = vec![1.0f32; values];
    let start = Instant::now();
    let result = leader.put(1, 0, 1, &payload);
    let took = start.elapsed();
    let timed_out =
        |result: &Result<(), TpError>| matches!(result, Err(TpError::Unavailable(why)) if why.ends_with("the peer stopped reading: the send timed out"));
    assert!(timed_out(&result), "{result:?}");
    assert!(took >= send_timeout && took < WAIT / 3, "a send timeout of {send_timeout:?} ran out after {took:?}");
    assert_eq!((leader.puts(), leader.bytes_sent()), (0, 0), "a frame that was cut off is no put");
    assert!(!leader.is_aborted());
    // The next put does not wait for the timeout again, and says the same.
    let start = Instant::now();
    let result = leader.put(1, 0, 1, &[1.0]);
    assert!(timed_out(&result) && start.elapsed() < send_timeout, "{result:?} after {:?}", start.elapsed());
    // A wait for the peer ends too: there is no connection to hear it on.
    let waited = leader.get(1, 0, 1, &mut [0f32], WAIT);
    assert!(matches!(&waited, Err(TpError::Unavailable(_))), "{waited:?}");
    // When the peer reads again it finds the part of the frame that was sent, and then the end.
    silent.set_read_timeout(Some(WAIT)).unwrap();
    let mut read = Vec::new();
    let end = silent.read_to_end(&mut read);
    assert!(matches!(end, Ok(n) if n > 0 && n < HEADER_BYTES + 4 * values), "{end:?}");
    assert_eq!(Header::decode(read[..HEADER_BYTES].try_into().unwrap()), Ok(Header { kind: Kind::Data, channel: 0, len: values as u32, seq: 1 }));
}

/// The send timeout is for a write that moves nothing, not for a frame: a peer that reads slowly, so that the
/// frame takes several times as long, gets all of it.
#[test]
fn a_peer_that_reads_slowly_is_not_cut_off_by_the_send_timeout() {
    let send_timeout = Duration::from_secs(1);
    let values = 8 << 20;
    let (leader, mut slow) = with_raw_peer(&TcpOptions { send_timeout, ..options(1, values) });
    pin_buffer(&slow, libc::SO_RCVBUF, 1 << 18);
    slow.set_read_timeout(Some(WAIT)).unwrap();
    let payload: Vec<f32> = (0..values).map(|i| i as f32).collect();
    let (took, read) = std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            // 1 MB, then a pause: thirty-two of them are several times the send timeout.
            let mut read = vec![0u8; HEADER_BYTES + 4 * values];
            for part in read.chunks_mut(1 << 20) {
                slow.read_exact(part).unwrap();
                std::thread::sleep(Duration::from_millis(100));
            }
            read
        });
        let start = Instant::now();
        leader.put(1, 0, 1, &payload).unwrap();
        (start.elapsed(), reader.join().unwrap())
    });
    assert!(took > send_timeout, "the put took {took:?}: no longer than the send timeout of {send_timeout:?}, so nothing was shown");
    assert_eq!((leader.puts(), leader.bytes_sent()), (1, 4 * values as u64));
    assert!(read == frame(0, 1, &payload), "the frame arrived whole");
}

#[test]
fn a_long_wait_sleeps_and_is_woken() {
    let (a, b) = pair(&TcpOptions { spin: Duration::ZERO, ..options(1, 1) });
    std::thread::scope(|scope| {
        let waiter = scope.spawn(|| {
            let mut out = [0f32];
            b.get(0, 0, 1, &mut out, WAIT).map(|()| out)
        });
        std::thread::sleep(Duration::from_millis(30));
        a.put(1, 0, 1, &[8.0]).unwrap();
        assert_eq!(waiter.join().unwrap(), Ok([8.0]));
    });
}

#[test]
fn a_thread_can_be_pinned() {
    std::thread::spawn(|| {
        // SAFETY: `sched_getcpu` has no arguments and no preconditions.
        let here = unsafe { libc::sched_getcpu() };
        pin_current_thread(usize::try_from(here).expect("a CPU number")).unwrap();
        assert!(pin_current_thread(libc::CPU_SETSIZE as usize).is_err());
    })
    .join()
    .unwrap();
}
