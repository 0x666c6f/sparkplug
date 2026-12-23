//! The RDMA data plane end to end: two `RdmaTransport`s that meet over 127.0.0.1 and exchange
//! over the mock adapters of `sparkplug_tp::verbs::mock`, whose rules are those of `verbs.h`. After
//! every test that ends in order, the net must be clean: no rule broken, every object released.

/// So that a run without the feature says what it left out.
#[cfg(not(all(target_os = "linux", feature = "rdma")))]
#[test]
fn skipped_without_the_rdma_feature() {
    eprintln!("skipped: the RDMA data plane on mock adapters, which needs `--features rdma`");
}

#[cfg(all(target_os = "linux", feature = "rdma"))]
mod mock_adapters {
    use sparkplug_tp::bench::{self, Case, Pattern};
    use sparkplug_tp::verbs::mock::{self, AdapterSpec, Call, Delivery, Glitch, Live, Net};
    use sparkplug_tp::verbs::window::{Layout, Taken};
    use sparkplug_tp::verbs::{ffi, Mailbox, Posting, RailSpec, RdmaOptions, RdmaTransport};
    use sparkplug_tp::{Collectives, TpError, Transport};
    use std::ffi::c_int;
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::OnceLock;
    use std::time::{Duration, Instant};

    const WAIT: Duration = Duration::from_secs(20);
    const POSTINGS: [Posting; 2] = [Posting::Direct, Posting::Proxy { cpu: None }];

    /// The mock has no sysfs, so a rail names its GID.
    fn rail(device: &str) -> RailSpec {
        RailSpec { gid_index: Some(mock::GID_INDEX), ..RailSpec::new(device) }
    }

    fn meet(zero: &RdmaOptions, one: &RdmaOptions) -> [Result<RdmaTransport, TpError>; 2] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let verbs = mock::verbs();
        std::thread::scope(|scope| {
            let follower = scope.spawn(|| RdmaTransport::follower(&verbs, addr, one));
            [RdmaTransport::leader(&verbs, &listener, zero), follower.join().unwrap()]
        })
    }

    /// Two ranks on a net of two adapters, connected under immediate delivery and then left to
    /// `delivery`; `change` edits the options of both.
    fn pair(net: &Net, capacities: &[usize], delivery: Delivery, change: impl Fn(&mut RdmaOptions)) -> [RdmaTransport; 2] {
        let options = |label| {
            let mut options = RdmaOptions::new(rail(&net.adapter(label)), capacities);
            change(&mut options);
            options
        };
        let (zero, one) = (options("zero"), options("one"));
        let ranks = meet(&zero, &one).map(|r| r.unwrap());
        net.set_delivery(delivery);
        ranks
    }

    /// Both ranks close in order and leave a clean net.
    fn close(net: &Net, [a, b]: [RdmaTransport; 2]) {
        std::thread::scope(|scope| {
            let other = scope.spawn(|| b.close(WAIT));
            a.close(WAIT).unwrap();
            other.join().unwrap().unwrap();
        });
        net.check().unwrap();
    }

    /// Values that differ in every bit pattern, NaNs and subnormals included.
    fn values(n: usize, salt: u32) -> Vec<f32> {
        (0..n as u32).map(|i| f32::from_bits((i ^ salt).wrapping_mul(0x9E37_79B9) ^ i.rotate_left(13))).collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn get(t: &RdmaTransport, channel: usize, seq: u64, n: usize) -> Result<Vec<u32>, TpError> {
        let mut out = vec![0f32; n];
        t.get(1 - t.rank(), channel, seq, &mut out, WAIT).map(|()| bits(&out))
    }

    #[test]
    fn messages_of_every_size_arrive_whole_on_every_mailbox() {
        // Around a word, a line and the packets of a 4,096 B MTU (992 values follow a descriptor).
        let sizes = [0, 1, 2, 3, 31, 32, 33, 991, 992, 993, 2_016, 9_216];
        for posting in POSTINGS {
            for delivery in [Delivery::Immediate, Delivery::Thread] {
                let net = Net::new(Delivery::Immediate);
                let ranks = pair(&net, &sizes, delivery, |o| o.posting = posting);
                for round in 1..=3u64 {
                    for (m, &n) in sizes.iter().enumerate() {
                        for (from, to) in [(0, 1), (1, 0)] {
                            // The first round fills a mailbox, the others leave room.
                            let sent = values(n >> (round - 1), 1 + 2 * m as u32 + from as u32 + 77 * round as u32);
                            ranks[from].put(to, m, 5 * round, &sent).unwrap();
                            assert_eq!(get(&ranks[to], m, 5 * round, sent.len()).unwrap(), bits(&sent), "{posting:?} {delivery:?}: {n} values");
                        }
                    }
                }
                let sent: usize = sizes.iter().map(|&n| 4 * (n + n / 2 + n / 4)).sum();
                for rank in &ranks {
                    assert_eq!((rank.puts(), rank.bytes_sent()), (3 * sizes.len() as u64, sent as u64));
                }
                close(&net, ranks);
            }
        }
    }

    #[test]
    fn the_protocol_is_checked() {
        for posting in POSTINGS {
            let net = Net::new(Delivery::Immediate);
            let [a, b] = pair(&net, &[2, 2], Delivery::Immediate, |o| o.posting = posting);
            let refused = |r: Result<(), TpError>, why: &str| assert!(matches!(&r, Err(TpError::Protocol(text)) if text.contains(why)), "{why:?}: {r:?}");
            refused(a.put(1, 0, 0, &[1.0]), "sequence 0");
            // 0 is what the flag shows before the first message: nothing has arrived.
            refused(b.get(0, 0, 0, &mut [], WAIT), "no message has sequence number 0");
            a.put(1, 0, 5, &[1.0]).unwrap();
            refused(a.put(1, 0, 5, &[1.0]), "sequence 5");
            refused(a.put(1, 0, 6, &[1.0, 2.0, 3.0]), "3 values into a mailbox of 2");
            refused(a.put(0, 0, 6, &[1.0]), "no mailbox");
            refused(a.put(2, 0, 6, &[1.0]), "no mailbox");
            refused(a.put(1, 2, 6, &[1.0]), "channel 2");
            refused(b.get(0, 0, 5, &mut [0.0; 2], WAIT), "holds 1 values, 2 expected");
            refused(b.get(1, 0, 5, &mut [0.0], WAIT), "no mailbox");
            // Nothing on the other mailbox and in the other direction; a zero timeout is a poll.
            assert!(matches!(b.get(0, 1, 1, &mut [0.0], Duration::ZERO), Err(TpError::Timeout { src: 0, channel: 1, seq: 1, .. })));
            assert!(matches!(a.get(1, 0, 5, &mut [0.0], Duration::from_millis(5)), Err(TpError::Timeout { .. })));
            a.put(1, 0, 6, &[2.0]).unwrap();
            while b.peek(0, 0, &mut Vec::new()) != Some(6) {}
            refused(b.get(0, 0, 5, &mut [0.0], WAIT), "is at 6, past 5");
            assert_eq!(get(&b, 0, 6, 1).unwrap(), bits(&[2.0]));
            assert_eq!((a.world(), a.rank(), b.rank()), (2, 0, 1));
            close(&net, [a, b]);
        }
    }

    /// `Duration::MAX` is "no bound" wherever a duration is taken: no clock overflows on it.
    #[test]
    fn waits_without_end_are_allowed() {
        for posting in POSTINGS {
            let net = Net::new(Delivery::Immediate);
            let [a, b] = pair(&net, &[1], Delivery::Immediate, |o| (o.posting, o.connect_timeout, o.send_timeout) = (posting, Duration::MAX, Duration::MAX));
            let mut out = [0f32];
            for seq in 1..=2 {
                a.put(1, 0, seq, &[seq as f32]).unwrap();
                b.get(0, 0, seq, &mut out, Duration::MAX).unwrap();
            }
            assert_eq!(out, [2.0]);
            std::thread::scope(|scope| {
                let other = scope.spawn(|| b.close(Duration::MAX));
                a.close(Duration::MAX).unwrap();
                other.join().unwrap().unwrap();
            });
            net.check().unwrap();
        }
    }

    /// A transport that is returned has moved data both ways: the greeting of the peer is here, and the
    /// peer's adapter has acknowledged the own one. Here every acknowledgement is held back.
    #[test]
    fn a_rank_is_connected_only_when_its_own_greeting_is_acknowledged() {
        static NET: OnceLock<Net> = OnceLock::new();
        static CONNECTED: AtomicU32 = AtomicU32::new(0);
        /// Each rank connects a queue pair to itself for its test. The third one is the first to the peer:
        /// both tests are over, and no greeting is posted yet.
        unsafe extern "C" fn hold_from_the_third(qp: *mut ffi::ibv_qp, attr: *mut ffi::ibv_qp_attr, mask: c_int) -> c_int {
            // SAFETY: the contract of the mock's function is that of this one.
            let (status, state) = unsafe { ((mock::verbs().modify_qp)(qp, attr, mask), (*attr).qp_state) };
            if state == ffi::IBV_QPS_RTS && CONNECTED.fetch_add(1, Ordering::SeqCst) == 2 {
                NET.get().unwrap().hold_completions(true);
            }
            status
        }
        let net = NET.get_or_init(|| Net::new(Delivery::Immediate));
        let mut verbs = mock::verbs();
        verbs.modify_qp = hold_from_the_third;
        for (released, connect_timeout) in [(true, WAIT), (false, Duration::from_millis(100))] {
            CONNECTED.store(0, Ordering::SeqCst);
            let before = net.traffic().writes;
            let options = ["zero", "one"].map(|label| RdmaOptions { connect_timeout, ..RdmaOptions::new(rail(&net.adapter(label)), &[4]) });
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let results = std::thread::scope(|scope| {
                let leader = scope.spawn(|| RdmaTransport::leader(&verbs, &listener, &options[0]));
                let follower = scope.spawn(|| RdmaTransport::follower(&verbs, addr, &options[1]));
                if released {
                    let start = Instant::now();
                    while net.traffic().writes < before + 4 {
                        assert!(start.elapsed() < WAIT, "two writes to itself and two greetings");
                    }
                    std::thread::sleep(Duration::from_millis(50));
                    assert!(!leader.is_finished() && !follower.is_finished(), "a rank did not wait for its acknowledgement");
                    net.hold_completions(false);
                }
                [leader, follower].map(|r| r.join().unwrap())
            });
            if released {
                close(net, results.map(|r| r.unwrap()));
            } else {
                net.hold_completions(false);
                let whys = results.map(|r| r.unwrap_err().to_string());
                // The first to give up cuts the control connection, which may be all the other hears of it.
                assert!(whys.iter().any(|why| why.contains("the peer's adapter has not acknowledged a write within 100ms")), "{whys:?}");
                net.check().unwrap();
            }
        }
    }

    /// The exchanges of a step, posted several at a time, against the sums formed in one place.
    #[test]
    fn collectives_are_bit_for_bit_p0_plus_p1() {
        let capacities = [9_216, 2_304, 1, 333];
        let partial = |rank: usize, round: usize, n: usize| -> Vec<f32> {
            (0..n).map(|i| ((rank * 7_919 + i * 104_729 + round * 31) % 1_000) as f32 * 10f32.powi(rank as i32 * 3 - 4) + 1e-3 * i as f32).collect()
        };
        for posting in POSTINGS {
            let net = Net::new(Delivery::Immediate);
            let mailboxes: Vec<usize> = capacities.iter().flat_map(|&c| [c, c]).collect();
            let ranks = pair(&net, &mailboxes, Delivery::Thread, |o| o.posting = posting);
            std::thread::scope(|scope| {
                for t in &ranks {
                    scope.spawn(move || {
                        let mut c = Collectives::new(t, &capacities).unwrap();
                        for round in 0..40 {
                            for (p, &n) in capacities.iter().enumerate() {
                                c.post(p, sparkplug_tp::Op::AllReduce, &partial(t.rank(), round, n)).unwrap();
                            }
                            for (p, &n) in capacities.iter().enumerate().rev() {
                                let mut out = vec![0f32; n];
                                c.wait(p, &mut out, WAIT).unwrap();
                                let sum: Vec<f32> = partial(0, round, n).iter().zip(partial(1, round, n)).map(|(a, b)| a + b).collect();
                                assert_eq!(bits(&out), bits(&sum), "round {round}, point {p}");
                            }
                        }
                        assert_eq!(c.stats().max_outstanding, capacities.len());
                    });
                }
            });
            close(&net, ranks);
        }
    }

    /// The loop of gate G-T1, a single exchange point, and a ping-pong, by the benchmark's code.
    #[test]
    fn the_benchmark_checks_thousands_of_exchanges() {
        for posting in POSTINGS {
            for (pattern, values, iters) in [(Pattern::AllReduce, 9_216, 1_500), (Pattern::PingPong, 1, 4_000), (Pattern::PingPong, 2_304, 1_500)] {
                let case = Case { pattern, values, warmup: 0, iters };
                let net = Net::new(Delivery::Immediate);
                let ranks = pair(&net, &vec![values; case.channels()], Delivery::Thread, |o| o.posting = posting);
                let counts = std::thread::scope(|scope| {
                    let runs = ranks.each_ref().map(|t| scope.spawn(move || bench::run(t, &case, WAIT).unwrap().count()));
                    runs.map(|r| r.join().unwrap())
                });
                assert_eq!(counts, if pattern == Pattern::PingPong { [iters as u64, 0] } else { [iters as u64; 2] });
                close(&net, ranks);
            }
        }
    }

    /// Packet by packet: nothing of a message can be read before its flag is there.
    #[test]
    fn a_message_is_invisible_until_its_flag_has_landed() {
        let net = Net::new(Delivery::Immediate);
        let [a, b] = pair(&net, &[2_100], Delivery::Manual, |_| ());
        let sent = values(2_100, 3);
        a.put(1, 0, 1, &sent).unwrap();
        // 128 + 8,400 B in packets of 4,096 B, then the flag.
        for packet in 0..4 {
            assert!(matches!(b.get(0, 0, 1, &mut [0.0; 2_100], Duration::ZERO), Err(TpError::Timeout { .. })), "after {packet} packets");
            assert_eq!(b.peek(0, 0, &mut Vec::new()), None, "after {packet} packets");
            assert!(net.step());
        }
        assert!(!net.step(), "a message and its flag are four packets");
        assert_eq!(get(&b, 0, 1, 2_100).unwrap(), bits(&sent));
        close(&net, [a, b]);
    }

    /// A mailbox that is written again before it was read, which `Collectives` never does: the reader
    /// is told, whatever has arrived of the newer message.
    #[test]
    fn a_message_that_is_being_overwritten_is_never_returned() {
        let net = Net::new(Delivery::Immediate);
        let [a, b] = pair(&net, &[2_000], Delivery::Manual, |_| ());
        let (first, second) = (values(2_000, 1), values(1_999, 2));
        a.put(1, 0, 1, &first).unwrap();
        net.run();
        let mut seen = Vec::new();
        assert_eq!((b.peek(0, 0, &mut seen), bits(&seen)), (Some(1), bits(&first)));
        a.put(1, 0, 2, &second).unwrap();
        assert_eq!(b.peek(0, 0, &mut seen), Some(1), "posted, not yet on its way");
        for _ in 0..2 {
            assert!(net.step());
            assert_eq!(b.peek(0, 0, &mut seen), None);
            let moved = b.get(0, 0, 1, &mut [0.0; 2_000], WAIT);
            assert!(matches!(&moved, Err(TpError::Protocol(why)) if why.contains("moved from 1 to 2 while it was read")), "{moved:?}");
            assert!(matches!(b.get(0, 0, 2, &mut [0.0; 1_999], Duration::ZERO), Err(TpError::Timeout { .. })));
        }
        net.run();
        assert_eq!((b.peek(0, 0, &mut seen), bits(&seen)), (Some(2), bits(&second)));
        close(&net, [a, b]);
    }

    /// `peek` against a writer that never waits for the reader: whatever it returns is one message.
    #[test]
    fn peeking_at_a_mailbox_in_use_gives_whole_messages_or_none() {
        let net = Net::new(Delivery::Immediate);
        let [a, b] = pair(&net, &[1_500], Delivery::Thread, |_| ());
        let last = 3_000u64;
        let (mut whole, mut out, mut newest) = (0, Vec::new(), 0);
        std::thread::scope(|scope| {
            scope.spawn(|| (1..=last).for_each(|seq| a.put(1, 0, seq, &vec![seq as f32; 1 + seq as usize % 1_500]).unwrap()));
            while newest < last {
                if let Some(seq) = b.peek(0, 0, &mut out) {
                    assert!(out.len() == 1 + seq as usize % 1_500 && out.iter().all(|&v| v == seq as f32), "message {seq} is mixed with another");
                    assert!(seq >= newest, "message {seq} after {newest}");
                    (whole, newest) = (whole + 1, seq);
                }
            }
        });
        assert!(whole > 0);
        close(&net, [a, b]);
    }

    /// The adapter reads the send area when the packet leaves: a `put` must wait for that.
    #[test]
    fn a_send_area_is_not_refilled_before_the_adapter_is_done_with_it() {
        for posting in POSTINGS {
            let net = Net::new(Delivery::Immediate);
            let [a, b] = pair(&net, &[1_200, 8], Delivery::Manual, |o| (o.posting, o.send_timeout) = (posting, Duration::from_millis(60)));
            let first = values(1_200, 1);
            a.put(1, 0, 1, &first).unwrap();
            let early = a.put(1, 0, 2, &values(1_200, 2));
            assert!(matches!(&early, Err(TpError::Unavailable(why)) if why.contains("has not completed message 1 of mailbox 0")), "{early:?}");
            // Another mailbox is not held up, and the refused message left no trace.
            a.put(1, 1, 1, &[4.0; 8]).unwrap();
            let start = Instant::now();
            while b.window().flag(1) != 1 {
                net.run();
                assert!(start.elapsed() < WAIT);
            }
            assert_eq!(get(&b, 1, 1, 8).unwrap(), bits(&[4.0; 8]));
            assert_eq!(get(&b, 0, 1, 1_200).unwrap(), bits(&first));
            // Delivered, but the completion is late: still not free. Then it is.
            net.set_delivery(Delivery::Immediate);
            net.hold_completions(true);
            a.put(1, 0, 2, &values(1_200, 2)).unwrap();
            assert_eq!(get(&b, 0, 2, 1_200).unwrap(), bits(&values(1_200, 2)));
            assert!(matches!(a.put(1, 0, 3, &first), Err(TpError::Unavailable(_))));
            net.hold_completions(false);
            a.put(1, 0, 3, &first).unwrap();
            assert_eq!(get(&b, 0, 3, 1_200).unwrap(), bits(&first));
            close(&net, [a, b]);
        }
    }

    #[test]
    fn an_abort_is_written_into_the_peers_window_and_ends_its_waits() {
        for posting in POSTINGS {
            let net = Net::new(Delivery::Immediate);
            let [a, b] = pair(&net, &[4], Delivery::Immediate, |o| o.posting = posting);
            a.put(1, 0, 1, &[1.0; 4]).unwrap();
            assert_eq!(get(&b, 0, 1, 4).unwrap(), bits(&[1.0; 4]));
            let word = |t: &RdmaTransport| t.window().word(t.window().layout().abort()).load(Ordering::Acquire);
            assert_eq!((word(&a), word(&b), a.is_aborted() || b.is_aborted()), (0, 0, false));
            std::thread::scope(|scope| {
                let waiter = scope.spawn(|| get(&b, 0, 2, 4));
                std::thread::sleep(Duration::from_millis(10));
                a.abort();
                // Immediate delivery: the write is done when the abort returns, whatever TCP does.
                assert_eq!(word(&b), 1);
                assert_eq!(waiter.join().unwrap(), Err(TpError::Aborted));
            });
            assert!(a.is_aborted() && b.is_aborted());
            b.abort();
            assert_eq!((a.put(1, 0, 2, &[1.0]), b.put(0, 0, 1, &[1.0])), (Err(TpError::Aborted), Err(TpError::Aborted)));
            let mut seen = Vec::new();
            assert_eq!((b.peek(0, 0, &mut seen), seen), (Some(1), vec![1.0; 4]), "what arrived stays readable");
            close(&net, [a, b]);
        }
    }

    /// The rail is what failed: the abort still arrives, and the word the peer's kernels watch is set.
    #[test]
    fn an_abort_without_a_rail_goes_over_the_control_connection() {
        for posting in POSTINGS {
            let net = Net::new(Delivery::Immediate);
            let [a, b] = pair(&net, &[4], Delivery::Manual, |o| o.posting = posting);
            a.abort();
            let start = Instant::now();
            let word = || b.window().word(b.window().layout().abort()).load(Ordering::Acquire);
            // The proxy passes it on by itself; without one, whoever asks does.
            while word() == 0 {
                assert!(start.elapsed() < WAIT, "{posting:?}");
                if posting == Posting::Direct {
                    b.is_aborted();
                }
            }
            assert_eq!(net.traffic().writes, 4, "two writes to itself and two greetings: the abort word was not carried");
            assert_eq!(get(&b, 0, 1, 4), Err(TpError::Aborted));
            drop((a, b));
            net.check().unwrap();
        }
    }

    /// The cable is pulled: the sender's adapter reports it, both ranks hear of it long before any
    /// timeout, and what had arrived can still be read.
    #[test]
    fn a_cut_cable_ends_the_waits_of_both_ranks_and_keeps_what_arrived() {
        for posting in POSTINGS {
            for delivery in [Delivery::Immediate, Delivery::Thread] {
                let net = Net::new(Delivery::Immediate);
                let [a, b] = pair(&net, &[600, 600], delivery, |o| o.posting = posting);
                let arrived = values(600, 9);
                a.put(1, 0, 1, &arrived).unwrap();
                while b.peek(0, 0, &mut Vec::new()).is_none() {}
                net.cut();
                let start = Instant::now();
                let gone = |r: Result<Vec<u32>, TpError>| match r {
                    Err(TpError::Unavailable(why)) => why,
                    other => panic!("{posting:?} {delivery:?}: {other:?}"),
                };
                std::thread::scope(|scope| {
                    let waits = [scope.spawn(|| get(&a, 1, 1, 600)), scope.spawn(|| get(&b, 1, 1, 600))];
                    // The post succeeds or meets the failure: a sender learns of it by a completion.
                    assert!(matches!(a.put(1, 1, 1, &arrived), Ok(()) | Err(TpError::Unavailable(_))));
                    let [ours, theirs] = waits.map(|w| gone(w.join().unwrap()));
                    assert!(ours.contains("IBV_WC_RETRY_EXC_ERR") && ours.contains("port 1"), "{ours}");
                    assert!(theirs.contains("rank 0 is gone"), "{theirs}");
                });
                assert!(start.elapsed() < WAIT / 2, "found by the completion, not by a timeout");
                assert_eq!(get(&b, 0, 1, 600).unwrap(), bits(&arrived));
                assert!(matches!(a.put(1, 0, 2, &[1.0]), Err(TpError::Unavailable(_))));
                assert!(a.close(WAIT).is_err() && b.close(WAIT).is_err());
                net.check().unwrap();
            }
        }
    }

    /// ADR-009's fallback over this data plane: the cable is pulled in the middle of a step, the leader
    /// restores the follower's state from its mirror in the window, replays, and goes on alone with
    /// the same output.
    #[test]
    fn a_session_survives_a_cut_cable_with_its_output_unchanged() {
        use sparkplug_tp::session::{mailboxes, run_over, Fault, RunConfig, ToyModel};
        let model = ToyModel::new(3, 32, 4, 2);
        let want: Vec<Vec<u32>> = model.reference(30).iter().map(|o| bits(o)).collect();
        let (channels, capacity) = mailboxes(&model);
        for posting in POSTINGS {
            // The last exchange of all: with direct posting the follower makes no further call that
            // would tell it, and the leader, of its failed write. The proxy sees it.
            let last = (posting != Posting::Direct).then_some((29, 3));
            for fault in [None, Some((0, 0)), Some((13, 2)), Some((15, 4)), last] {
                let net = Net::new(Delivery::Immediate);
                let [a, b] = pair(&net, &vec![capacity; channels], Delivery::Thread, |o| o.posting = posting);
                let cfg = RunConfig {
                    steps: 30,
                    algorithm: sparkplug_tp::Algorithm::OneShot,
                    link: sparkplug_tp::Link { latency: Duration::ZERO },
                    // Long: the loss must be found by the news of it.
                    timeout: WAIT,
                    mirror_every: 8,
                    fault: fault.map(|(step, point)| Fault { rank: 1, step, point }),
                };
                let done = run_over(&model, &cfg, &[&a, &b], &|_| net.cut());
                assert_eq!(done.outputs.iter().map(|o| bits(o)).collect::<Vec<_>>(), want, "{posting:?}, {fault:?}");
                assert_eq!(done.fallback.is_some(), fault.is_some());
                if let Some(fallback) = done.fallback {
                    assert_eq!(fallback.replay_mismatches, 0, "{posting:?}, {fault:?}");
                    assert!(matches!(fallback.cause, TpError::Unavailable(_)), "{:?}", fallback.cause);
                }
                drop((a, b));
                net.check().unwrap();
            }
        }
    }

    /// The three ways a peer goes away, seen by a rank that only polls: an orderly end, a plain drop,
    /// which says goodbye too, and a death.
    #[test]
    fn a_peer_that_goes_away_shows_in_polls_and_in_waits() {
        for (ending, said) in [("close", "has closed its end"), ("drop", "has closed its end"), ("death", "is gone")] {
            let net = Net::new(Delivery::Immediate);
            let [a, b] = pair(&net, &[4], Delivery::Immediate, |_| ());
            b.put(0, 0, 1, &[7.0]).unwrap();
            let start = Instant::now();
            std::thread::scope(|scope| {
                scope.spawn(|| match ending {
                    "close" => b.close(WAIT).unwrap(),
                    "drop" => drop(b),
                    _ => {
                        b.sever();
                        assert!(matches!(b.put(0, 0, 2, &[8.0]), Err(TpError::Unavailable(why)) if why.contains("severed")));
                        assert!(b.close(WAIT).is_err());
                    }
                });
                let why = loop {
                    match a.get(1, 0, 2, &mut [0.0], Duration::ZERO) {
                        Err(TpError::Timeout { .. }) => assert!(start.elapsed() < WAIT),
                        Err(TpError::Unavailable(why)) => break why,
                        other => panic!("{other:?}"),
                    }
                };
                assert!(why.contains(said), "{ending}: {why}");
                assert_eq!(get(&a, 0, 1, 1).unwrap(), bits(&[7.0]), "its last message is here");
                assert_eq!(a.close(WAIT).is_ok(), ending != "death", "{ending}");
            });
            net.check().unwrap();
        }
    }

    /// A rank may close as soon as it has put its last message: `close` waits for the adapter.
    #[test]
    fn close_delivers_what_was_put() {
        for posting in POSTINGS {
            let net = Net::new(Delivery::Immediate);
            let [a, b] = pair(&net, &[9_216; 8], Delivery::Thread, |o| o.posting = posting);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    (0..8).for_each(|m| a.put(1, m, 1, &values(9_216, m as u32)).unwrap());
                    a.close(WAIT).unwrap();
                });
                for m in 0..8 {
                    assert_eq!(get(&b, m, 1, 9_216).unwrap(), bits(&values(9_216, m as u32)));
                }
                b.close(WAIT).unwrap();
            });
            net.check().unwrap();
        }
    }

    /// A rank that is dropped after its last `put` has sent what it put, as over TCP: the peer finds every
    /// message behind the goodbye. The drop took the proxy's thread before it had seen the doorbells, and the
    /// queue pair from under the writes that the adapter had not carried out yet.
    #[test]
    fn a_plain_drop_delivers_what_was_put() {
        // SAFETY: no arguments, and it changes nothing.
        let here = usize::try_from(unsafe { libc::sched_getcpu() }).ok();
        // Last, a proxy that shares its CPU with the thread that puts and drops, which then stays there as
        // well: a doorbell rings, and the drop comes before the proxy has run. Where pinning is not allowed
        // the proxy runs where it likes, as in the case before.
        let cases = [
            (POSTINGS[0], Delivery::Immediate),
            (POSTINGS[0], Delivery::Thread),
            (POSTINGS[1], Delivery::Immediate),
            (POSTINGS[1], Delivery::Thread),
            (Posting::Proxy { cpu: here }, Delivery::Immediate),
        ];
        let mut lost = Vec::new();
        for (posting, delivery) in cases {
            if let Posting::Proxy { cpu: Some(cpu) } = posting {
                let _ = sparkplug_tp::tcp::pin_current_thread(cpu);
            }
            let net = Net::new(Delivery::Immediate);
            let [a, b] = pair(&net, &[9_216; 8], delivery, |o| o.posting = posting);
            (0..8).for_each(|m| a.put(1, m, 1, &values(9_216, m as u32)).unwrap());
            drop(a);
            let start = Instant::now();
            while !matches!(b.get(0, 0, 2, &mut [0.0], Duration::ZERO), Err(TpError::Unavailable(why)) if why.contains("has closed its end")) {
                assert!(start.elapsed() < WAIT, "{posting:?} {delivery:?}: the goodbye of the rank that was dropped did not arrive");
                std::thread::yield_now();
            }
            let missing: Vec<usize> = (0..8).filter(|&m| get(&b, m, 1, 9_216) != Ok(bits(&values(9_216, m as u32)))).collect();
            if !missing.is_empty() {
                lost.push(format!("{posting:?}, {delivery:?}: mailboxes {missing:?}"));
            }
            b.close(WAIT).unwrap();
            net.check().unwrap();
        }
        assert!(lost.is_empty(), "`put` returned Ok for each, and behind the goodbye of the rank they were not there: {lost:#?}");
    }

    /// A close that may not wait, of a rank whose last message the adapter has completed: with direct posting
    /// nobody had asked the adapter yet. The close asked, was told, and then looked at its clock alone.
    #[test]
    fn a_close_without_time_counts_what_the_adapter_has_completed() {
        let net = Net::new(Delivery::Immediate);
        let [a, b] = pair(&net, &[4], Delivery::Immediate, |_| ());
        std::thread::scope(|scope| {
            // The peer says goodbye, keeps its window and waits for this rank.
            let other = scope.spawn(|| b.close(WAIT));
            let start = Instant::now();
            while !matches!(a.get(1, 0, 1, &mut [0.0], Duration::ZERO), Err(TpError::Unavailable(_))) {
                assert!(start.elapsed() < WAIT, "the goodbye of the peer did not arrive");
                std::thread::yield_now();
            }
            // It lands inside the post, and its completion lies with the adapter.
            a.put(1, 0, 1, &[3.0; 4]).unwrap();
            assert_eq!(a.close(Duration::ZERO), Ok(()));
            other.join().unwrap().unwrap();
        });
        net.check().unwrap();
    }

    /// The peer has read all it wants and says goodbye while a message to it has not left yet. It keeps
    /// its window until this rank is done, so the goodbye is no reason to give the message up.
    #[test]
    fn a_goodbye_does_not_stop_the_messages_on_their_way_to_it() {
        for posting in POSTINGS {
            let net = Net::new(Delivery::Immediate);
            let [a, b] = pair(&net, &[4], Delivery::Manual, |o| o.posting = posting);
            a.put(1, 0, 1, &[3.0; 4]).unwrap();
            std::thread::scope(|scope| {
                let closing = [scope.spawn(|| b.close(WAIT)), scope.spawn(|| a.close(WAIT))];
                std::thread::sleep(Duration::from_millis(20));
                assert!(closing.iter().all(|c| !c.is_finished()), "{posting:?}: the message is still with the adapter");
                while closing.iter().any(|c| !c.is_finished()) {
                    net.run();
                }
                for c in closing {
                    c.join().unwrap().unwrap();
                }
            });
            net.check().unwrap();
        }
    }

    /// The mirror of ADR-009 on the second rail: each mailbox uses the rail it is given, and the loss
    /// of one rail ends the session with that rail's name.
    #[test]
    fn two_rails_carry_their_own_mailboxes() {
        for posting in POSTINGS {
            // Two cables: the adapters of one net do not reach those of the other.
            let nets = [Net::new(Delivery::Immediate), Net::new(Delivery::Immediate)];
            let options = || {
                let mut o = RdmaOptions::new(rail(&nets[0].adapter("exchange")), &[1_000]);
                o.rails.push(rail(&nets[1].adapter("mirror")));
                // Larger than the message: only what is sent travels.
                o.mailboxes.push(Mailbox { capacity: 60_000, rail: 1 });
                o.posting = posting;
                o
            };
            let (zero, one) = (options(), options());
            let [a, b] = meet(&zero, &one).map(|r| r.unwrap());
            let before = nets.each_ref().map(|n| n.traffic().bytes);
            a.put(1, 1, 1, &values(50_000, 1)).unwrap();
            a.put(1, 0, 1, &values(1_000, 2)).unwrap();
            assert_eq!(get(&b, 0, 1, 1_000).unwrap(), bits(&values(1_000, 2)));
            assert_eq!(get(&b, 1, 1, 50_000).unwrap(), bits(&values(50_000, 1)));
            let carried = [nets[0].traffic().bytes - before[0], nets[1].traffic().bytes - before[1]];
            assert_eq!(carried, [1_000, 50_000].map(|n| Layout::message_bytes(n) as u64 + 8));
            nets[1].cut();
            let _ = a.put(1, 1, 2, &[1.0]);
            let why = get(&a, 0, 1, 1).unwrap_err().to_string();
            assert!(why.contains(&zero.rails[1].device), "{why}");
            assert!(matches!(get(&b, 0, 2, 1), Err(TpError::Unavailable(_))));
            drop((a, b));
            nets.iter().for_each(|n| n.check().unwrap());
        }
    }

    /// What a CUDA graph does with the window: a kernel's epilogue leaves a message and rings the
    /// doorbell, the next kernel's prologue spins on the flag. Neither calls the transport.
    #[test]
    fn a_kernel_sends_and_receives_through_the_window_alone() {
        let net = Net::new(Delivery::Immediate);
        let ranks = pair(&net, &[9_216, 9_216], Delivery::Thread, |o| o.posting = Posting::Proxy { cpu: None });
        let rounds = 500u64;
        std::thread::scope(|scope| {
            for t in &ranks {
                scope.spawn(move || {
                    let window = t.window();
                    let mut theirs = vec![0f32; 9_216];
                    for round in 0..rounds {
                        let (m, seq) = ((round % 2) as usize, round + 1);
                        window.fill(m, seq, &values(9_216, (seq * 2 + t.rank() as u64) as u32));
                        let start = Instant::now();
                        while window.flag(m) != seq {
                            assert!(start.elapsed() < WAIT, "round {round}");
                            std::hint::spin_loop();
                        }
                        assert_eq!(window.take(m, seq, &mut theirs), Taken::Whole);
                        assert_eq!(bits(&theirs), bits(&values(9_216, (seq * 2 + 1 - t.rank() as u64) as u32)));
                    }
                });
            }
        });
        close(&net, ranks);
    }

    /// A kernel may ring again as soon as the peer has the message before, which is earlier than the
    /// adapter's completion. The proxy keeps the new message back until then.
    #[test]
    fn a_doorbell_that_rings_before_the_completion_waits_for_it() {
        let net = Net::new(Delivery::Immediate);
        let [a, b] = pair(&net, &[4], Delivery::Immediate, |o| o.posting = Posting::Proxy { cpu: None });
        let arrives = |seq: u64, within: Duration| {
            let start = Instant::now();
            while b.window().flag(0) != seq && start.elapsed() < within {
                std::hint::spin_loop();
            }
            b.window().flag(0) == seq
        };
        net.hold_completions(true);
        a.window().fill(0, 1, &[1.0; 4]);
        assert!(arrives(1, WAIT));
        a.window().fill(0, 2, &[2.0; 4]);
        assert!(!arrives(2, Duration::from_millis(20)), "posted while the adapter may still read message 1");
        net.hold_completions(false);
        assert!(arrives(2, WAIT));
        assert_eq!(get(&b, 0, 2, 4).unwrap(), bits(&[2.0; 4]));
        close(&net, [a, b]);
    }

    /// A kernel that writes nonsense into its descriptor stops the session, not the adapter.
    #[test]
    fn a_doorbell_with_an_impossible_message_is_refused() {
        let net = Net::new(Delivery::Immediate);
        let [a, b] = pair(&net, &[16], Delivery::Immediate, |o| o.posting = Posting::Proxy { cpu: None });
        let (w, l) = (a.window(), a.window().layout());
        w.word(l.send(0) + 8).store(17, Ordering::Relaxed);
        w.word(l.doorbell(0)).store(1, Ordering::Release);
        let why = get(&a, 0, 1, 1).unwrap_err().to_string();
        assert!(why.contains("announces message 1 of 17 values"), "{why}");
        assert!(matches!(get(&b, 0, 1, 1), Err(TpError::Unavailable(_))), "the peer hears of it");
        drop((a, b));
        net.check().unwrap();
    }

    /// What the data plane must never do, done by the adapter: the reader notices.
    #[test]
    fn a_flag_that_overtakes_its_message_is_an_error_not_a_stale_read() {
        let net = Net::new(Delivery::Immediate);
        let [a, b] = pair(&net, &[100], Delivery::Manual, |_| ());
        a.put(1, 0, 1, &[1.0; 100]).unwrap();
        net.run();
        assert_eq!(get(&b, 0, 1, 100).unwrap(), bits(&[1.0; 100]));
        net.glitch(Glitch::Overtaken);
        a.put(1, 0, 2, &[2.0; 100]).unwrap();
        net.step();
        let stale = get(&b, 0, 2, 100);
        assert!(matches!(&stale, Err(TpError::Protocol(why)) if why.contains("the flag of message 2 came before the message; the area holds 1")), "{stale:?}");
        assert_eq!(b.peek(0, 0, &mut Vec::new()), None);
        close(&net, [a, b]);
    }

    /// Damage the transport cannot see, a lost packet or a flipped bit behind a good flag, is found by
    /// the benchmark, which is what gate G-T0 counts on.
    #[test]
    fn the_benchmark_finds_a_torn_and_a_corrupted_message() {
        for (glitch, kind) in [(Glitch::TailLost, "a torn read"), (Glitch::BitFlipped, "corrupted")] {
            let net = Net::new(Delivery::Immediate);
            let ranks = pair(&net, &[2_000], Delivery::Immediate, |_| ());
            let case = Case { pattern: Pattern::PingPong, values: 2_000, warmup: 0, iters: 1_000_000 };
            let start = Instant::now();
            std::thread::scope(|scope| {
                let echo = scope.spawn(|| bench::run(&ranks[1], &case, WAIT));
                let origin = scope.spawn(|| {
                    let result = bench::run(&ranks[0], &case, WAIT);
                    ranks[0].abort();
                    result
                });
                while net.traffic().writes < 100 {
                    assert!(start.elapsed() < WAIT);
                }
                net.glitch(glitch);
                let found = origin.join().unwrap().unwrap_err().to_string();
                assert!(found.contains(kind), "{glitch:?}: {found}");
                assert_eq!(echo.join().unwrap(), Err(TpError::Aborted));
            });
            close(&net, ranks);
        }
    }

    /// Every reason not to start, before a peer is involved, with nothing left behind.
    #[test]
    fn a_rail_that_cannot_work_says_why() {
        let net = Net::new(Delivery::Immediate);
        let verbs = mock::verbs();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let refused = |options: &RdmaOptions, needle: &str| {
            let start = Instant::now();
            let error = RdmaTransport::leader(&verbs, &listener, options).unwrap_err();
            assert!(matches!(&error, TpError::Unavailable(why) if why.contains(needle)), "{needle:?}: {error}");
            assert!(start.elapsed() < Duration::from_secs(3), "no peer was waited for");
            net.check().unwrap();
        };
        let with = |spec: AdapterSpec| RdmaOptions::new(rail(&net.adapter_with("odd", spec)), &[64]);
        refused(&with(AdapterSpec { state: ffi::IBV_PORT_DOWN, ..Default::default() }), "PORT_DOWN");
        refused(&with(AdapterSpec { link_layer: ffi::IBV_LINK_LAYER_INFINIBAND, ..Default::default() }), "not Ethernet");
        refused(&with(AdapterSpec { max_qp_wr: 3, ..Default::default() }), "1 mailboxes need 4 work requests, the device takes 3");
        let good = net.adapter("good");
        refused(&RdmaOptions::new(RailSpec { port: 2, ..rail(&good) }, &[64]), "has 1 ports");
        refused(&RdmaOptions::new(RailSpec { gid_index: Some(9), ..rail(&good) }, &[64]), "entry 9 of the GID table is empty");
        refused(&RdmaOptions::new(RailSpec::new(&*good), &[64]), "no RoCE v2 entry");
        refused(&RdmaOptions::new(rail("rocep1s0f0"), &[64]), "no verbs device is called \"rocep1s0f0\"");
        for (call, errno, needle) in [
            (Call::OpenDevice, libc::EACCES, "Permission denied"),
            (Call::AllocPd, libc::ENOMEM, "ibv_alloc_pd: Cannot allocate memory"),
            (Call::RegMr, libc::ENOMEM, "B of window"),
            (Call::CreateCq, libc::EINVAL, "ibv_create_cq: Invalid argument"),
            (Call::CreateQp, libc::EOPNOTSUPP, "ibv_create_qp: Operation not supported"),
            (Call::ModifyQp, libc::ETIMEDOUT, "ibv_modify_qp to INIT: Connection timed out"),
            (Call::PostSend, libc::EIO, "a write to itself failed: ibv_post_send: Input/output error"),
        ] {
            net.fail_next(call, errno);
            refused(&RdmaOptions::new(rail(&good), &[64]), needle);
        }
        // An adapter that accepts everything and does nothing: the write to itself finds it.
        net.set_delivery(Delivery::Manual);
        refused(&RdmaOptions::new(rail(&good), &[64]), "no completion within a second");
        net.set_delivery(Delivery::Immediate);

        let malformed = |change: &dyn Fn(&mut RdmaOptions)| {
            let mut options = RdmaOptions::new(rail(&good), &[64]);
            change(&mut options);
            assert!(matches!(RdmaTransport::leader(&verbs, &listener, &options), Err(TpError::Protocol(_))), "{options:?}");
        };
        malformed(&|o| o.rails.clear());
        malformed(&|o| o.rails = vec![rail(&good); 5]);
        malformed(&|o| o.mailboxes.clear());
        malformed(&|o| o.mailboxes[0].rail = 1);
        malformed(&|o| o.mailboxes[0].capacity = 1 << 31);
        malformed(&|o| o.mailboxes[0].capacity = usize::MAX);
        // Fields of 5 and 3 bits in the queue pair; an acknowledgement timeout of 0 is a wait without end.
        malformed(&|o| o.persistence.ack_timeout = 0);
        malformed(&|o| o.persistence.ack_timeout = 32);
        malformed(&|o| o.persistence.retries = 8);
        malformed(&|o| o.send_timeout = Duration::ZERO);
        net.check().unwrap();
    }

    /// Two ranks that do not fit together find out before anything is written.
    #[test]
    fn ranks_with_different_windows_or_digests_refuse_each_other() {
        let net = Net::new(Delivery::Immediate);
        let base = || RdmaOptions::new(rail(&net.adapter("rank")), &[64, 128]);
        let both = |change: &dyn Fn(&mut RdmaOptions), needles: [&str; 2]| {
            let (zero, mut one) = (base(), base());
            change(&mut one);
            for (result, needle) in meet(&zero, &one).into_iter().zip(needles) {
                let why = result.unwrap_err().to_string();
                assert!(why.contains(needle), "{needle:?}: {why}");
            }
            net.check().unwrap();
        };
        both(
            &|o| o.mailboxes.push(Mailbox { capacity: 1, rail: 0 }),
            ["2 mailboxes on 1 rails in 0 pages, version 1 here, 3 mailboxes", "2 mailboxes on 1 rails"],
        );
        // The same size and number of mailboxes, in another order.
        both(&|o| o.mailboxes.reverse(), ["the exchange windows differ"; 2]);
        // What can be counted is the same then, and the refusal does not show it twice as if it were not.
        let same = "the exchange windows differ: both have 2 mailboxes on 1 rails in 0 pages, version 1, and the sizes of the mailboxes or their rails are not the same";
        both(&|o| o.mailboxes.reverse(), [same; 2]);
        both(&|o| o.mailboxes[0].capacity = 65, [same; 2]);
        both(&|o| o.digest = [1; 32], ["the digest differs"; 2]);
    }

    /// The path MTU is the smaller of the two ports'; the messages arrive all the same.
    #[test]
    fn ports_with_different_mtus_meet_at_the_smaller_one() {
        let net = Net::new(Delivery::Immediate);
        let small = net.adapter_with("small", AdapterSpec { mtu: ffi::IBV_MTU_1024, ..Default::default() });
        let (zero, one) = (RdmaOptions::new(rail(&net.adapter("large")), &[2_000]), RdmaOptions::new(rail(&small), &[2_000]));
        let [a, b] = meet(&zero, &one).map(|r| r.unwrap());
        let before = net.traffic().packets;
        a.put(1, 0, 1, &values(2_000, 5)).unwrap();
        assert_eq!(get(&b, 0, 1, 2_000).unwrap(), bits(&values(2_000, 5)));
        assert_eq!(net.traffic().packets - before, (Layout::message_bytes(2_000) as u64).div_ceil(1_024) + 1);
        close(&net, [a, b]);
    }

    /// With the sysfs of a real adapter a rail finds its GID by itself: the RoCE v2 entry with the
    /// IPv4 address. With an entry of the other RoCE version on one side, no packet gets through.
    #[test]
    fn a_rail_picks_the_routable_gid_and_a_wrong_one_does_not_connect() {
        let root = std::env::temp_dir().join(format!("sparkplug-tp-rdma-{}", std::process::id()));
        let types = root.join("ports/1/gid_attrs/types");
        std::fs::create_dir_all(&types).unwrap();
        for (index, kind) in ["IB/RoCE v1", "RoCE v2", "IB/RoCE v1", "RoCE v2"].iter().enumerate() {
            std::fs::write(types.join(index.to_string()), kind).unwrap();
        }
        let net = Net::new(Delivery::Immediate);
        let adapter = |label| net.adapter_with(label, AdapterSpec { sysfs: Some(root.clone()), ..Default::default() });
        let (zero, one) = (RdmaOptions::new(RailSpec::new(adapter("zero")), &[8]), RdmaOptions::new(RailSpec::new(adapter("one")), &[8]));
        let port = &mock::verbs().device(&zero.rails[0].device).unwrap().ports[0];
        assert_eq!(port.roce_v2_gid().map(|g| g.index), Some(mock::GID_INDEX));
        let ranks = meet(&zero, &one).map(|r| r.unwrap());
        std::fs::remove_dir_all(&root).unwrap();
        close(&net, ranks);

        let (zero, mut one) = (RdmaOptions::new(rail(&net.adapter("v2")), &[8]), RdmaOptions::new(rail(&net.adapter("v1")), &[8]));
        one.rails[0].gid_index = Some(mock::GID_INDEX - 1);
        for result in meet(&zero, &one) {
            assert!(matches!(result, Err(TpError::Unavailable(_))), "{result:?}");
        }
        assert!(net.lost().iter().any(|why| why.contains("connected to another one")), "{:?}", net.lost());
        net.check().unwrap();
    }

    /// The step graph's window, 222 mailboxes: the queue pair holds all of them in flight at once.
    #[test]
    fn every_mailbox_of_a_step_can_be_in_flight_at_once() {
        use sparkplug_tp::rankview::{Plan, StepShape};
        let points = Plan::nemochonk_nano().exchange_points(&StepShape::C1_K2);
        let capacities: Vec<usize> = points.iter().flat_map(|p| [p.values(); 2]).collect();
        for posting in POSTINGS {
            let net = Net::new(Delivery::Immediate);
            let [a, b] = pair(&net, &capacities, Delivery::Manual, |o| o.posting = posting);
            for round in 1..=2u64 {
                for t in [&a, &b] {
                    capacities.iter().enumerate().for_each(|(m, &n)| t.put(1 - t.rank(), m, round, &values(n, m as u32 + round as u32)).unwrap());
                }
                // The proxy posts on its own time.
                let start = Instant::now();
                for t in [&a, &b] {
                    for (m, &n) in capacities.iter().enumerate() {
                        while t.window().flag(m) != round {
                            net.run();
                            assert!(start.elapsed() < WAIT);
                        }
                        assert_eq!(get(t, m, round, n).unwrap(), bits(&values(n, m as u32 + round as u32)));
                    }
                }
            }
            assert_eq!(net.live(), Live { contexts: 2, pds: 2, mrs: 2, cqs: 2, qps: 2 });
            close(&net, [a, b]);
        }
    }
}
