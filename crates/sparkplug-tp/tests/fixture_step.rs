//! Gate G-T2 on a CPU: the decode step of the tiny fixture on two ranks against one rank, and one
//! rank against the engine.
//!
//! `data/fixture_golden.txt` holds what the engine's reference backend computed: digests of every
//! tensor, and of the tokens, logits and drafts of the 32 prompts of gate G-X1, 256 tokens each,
//! without drafts and with two per step; on eight of them also with drafts that are often right.
//!
//! - One rank in the order of the engine's sums has to give those digests, bit for bit.
//! - Two ranks have to give what one rank gives that adds in their order: every exchanged sum, every
//!   hidden state, their halves of the logits and of the state, bit for bit — over the
//!   in-process fabric, over TCP between threads and between processes, and over the RDMA data
//!   plane on mock adapters.
//! - They have to emit the engine's tokens, and the two orders have to agree on equal inputs within
//!   the tolerances of CUDA_KERNELS.md §6.1.
use sparkplug_tp::fixture::{size::*, Fixture, Values, SEED};
use sparkplug_tp::rankops::{half, to_bf16, Drift};
use sparkplug_tp::rankview::{Geometry, Head, MoeSplit, Plan, Site, StepShape};
use sparkplug_tp::step::{mailboxes, Decoder, GdpState, Generated, Schedule, Shown, State, Sums};
use sparkplug_tp::{Fabric, Link, Transport};
use std::collections::BTreeMap;
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

const WAIT: Duration = Duration::from_secs(60);
const TOKENS: usize = 256;

/// FNV-1a over 32-bit words, little-endian.
fn digest(words: impl IntoIterator<Item = u32>) -> u64 {
    digest_on(0xcbf2_9ce4_8422_2325, words)
}

fn digest_on(start: u64, words: impl IntoIterator<Item = u32>) -> u64 {
    words.into_iter().flat_map(u32::to_le_bytes).fold(start, |hash, b| (hash ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3))
}

fn bits(values: &[f32]) -> impl Iterator<Item = u32> + '_ {
    values.iter().map(|v| v.to_bits())
}

/// One generation of the golden file.
struct Run {
    /// The drafts are [`scripted`].
    scripted: bool,
    drafts: usize,
    prompt: usize,
    /// Digests of the tokens, of all logits of the head, of all drafts the drafter made.
    tokens: u64,
    logits: u64,
    drafted: u64,
    first: Vec<u32>,
}

struct Golden {
    /// The digest of [`math`] on the machine that wrote the file.
    math: u64,
    /// Bytes and digest of the values, by name.
    tensors: BTreeMap<&'static str, (u64, u64)>,
    prompt: Vec<u32>,
    /// The generations of each prompt; the first is the one without drafts.
    runs: Vec<Vec<Run>>,
}

fn golden() -> &'static Golden {
    static GOLDEN: OnceLock<Golden> = OnceLock::new();
    GOLDEN.get_or_init(|| {
        let mut g = Golden { math: 0, tensors: BTreeMap::new(), prompt: Vec::new(), runs: Vec::new() };
        let hex = |s: &str| u64::from_str_radix(s, 16).expect("a digest");
        let ids = |s: &[&str]| s.iter().map(|id| id.parse().expect("a token id")).collect::<Vec<u32>>();
        for line in include_str!("data/fixture_golden.txt").lines().filter(|l| !l.starts_with('#')) {
            match line.split(' ').collect::<Vec<_>>()[..] {
                ["math", value] => g.math = hex(value),
                ["tensor", name, bytes, value] => assert!(g.tensors.insert(name, (bytes.parse().unwrap(), hex(value))).is_none()),
                ["prompt", ref tokens @ ..] => g.prompt = ids(tokens),
                [kind @ ("run" | "scripted"), drafts, prompt, tokens, logits, drafted, ref first @ ..] => {
                    let run = Run {
                        scripted: kind == "scripted",
                        drafts: drafts.parse().unwrap(),
                        prompt: prompt.parse().unwrap(),
                        tokens: hex(tokens),
                        logits: hex(logits),
                        drafted: hex(drafted),
                        first: ids(first),
                    };
                    match g.runs.last_mut() {
                        Some(runs) if runs[0].prompt == run.prompt => runs.push(run),
                        _ => g.runs.push(vec![run]),
                    }
                }
                _ => panic!("a line of the golden file: {line}"),
            }
        }
        assert_eq!((g.tensors.len(), g.prompt.len(), g.runs.len()), (51, 715, 32));
        assert!(g.runs.iter().enumerate().all(|(i, runs)| runs[0].prompt == 2 + 23 * i && runs[0].drafts == 0 && !runs[0].scripted));
        g
    })
}

/// The functions of `libm` that the step calls, as the golden file has them. On a machine where they
/// round otherwise, the last bits of the logits may differ from the file with nothing wrong.
fn math() -> u64 {
    let x = |i: u32| (i as f32 - 2_048.0) / 128.0;
    digest((0..4_096).flat_map(|i| [x(i).exp(), x(i).tanh(), x(i).exp().ln_1p()].map(f32::to_bits)))
}

fn fixture() -> &'static Arc<Fixture> {
    static FIXTURE: OnceLock<Arc<Fixture>> = OnceLock::new();
    FIXTURE.get_or_init(|| Arc::new(Fixture::new(SEED)))
}

fn plan() -> &'static Plan {
    static PLAN: OnceLock<Plan> = OnceLock::new();
    PLAN.get_or_init(|| Plan::new(Geometry::TINY_FIXTURE, MoeSplit::Hidden).as_run())
}

/// `work` on every item, on four threads.
fn on_threads<T: Sync>(items: &[T], work: impl Fn(&T) + Sync) {
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                while let Some(item) = items.get(next.fetch_add(1, Ordering::Relaxed)) {
                    work(item);
                }
            });
        }
    });
}

/// What a scripted draft is: the token that follows, except at these places.
fn scripted(truth: &[u32], index: usize) -> Option<u32> {
    let token = *truth.get(index)?;
    Some(if index % 5 == 0 || index % 7 == 3 { (token + 1) % VOCAB as u32 } else { token })
}

/// Runs `run` on `decoder`. `truth` is the prompt with the tokens after it, for scripted drafts.
fn play(decoder: &mut Decoder<'_>, run: &Run, truth: &[u32]) -> Generated {
    let script = if run.scripted { truth.to_vec() } else { Vec::new() };
    decoder.rewrite_drafts(move |index, draft| scripted(&script, index).unwrap_or(draft));
    decoder.generate(&golden().prompt[..run.prompt], TOKENS, run.drafts).unwrap()
}

/// The prompt of `runs` with the tokens after it.
fn truth(runs: &[Run]) -> Vec<u32> {
    let tokens = play(&mut Decoder::one(fixture(), plan(), Sums::AsBuilt), &runs[0], &[]).tokens;
    [&golden().prompt[..runs[0].prompt], &tokens[..]].concat()
}

#[test]
fn the_weights_are_those_of_the_artifact() {
    let mut left = golden().tensors.clone();
    let mut fixture = Fixture::clone(fixture());
    let mut norms = Vec::new();
    for (name, role, values) in fixture.tensors() {
        if let ("mtp.dsa.indexer norms", Values::Raw(norm)) = (role, &values) {
            // One tensor in the artifact: row by row, the norm of the query beside that of the key.
            norms.push((*norm).clone());
            continue;
        }
        let (bytes, want) = left.remove(name.as_str()).unwrap_or_else(|| panic!("{name} is not in the artifact"));
        assert_eq!(digest(bits(&values.flat())), want, "{name}");
        assert_eq!(plan().tensor(role).bytes, bytes, "{name}: the plan's size");
    }
    let (bytes, want) = left.remove("mtp.dsa.indexer.norms").unwrap();
    assert_eq!(digest((0..2).flat_map(|row| norms.iter().flat_map(move |n| n.row(row).to_vec())).map(f32::to_bits)), want);
    assert_eq!(plan().tensor("mtp.dsa.indexer norms").bytes, bytes);
    assert!(left.is_empty(), "not in the fixture: {left:?}");
}

/// One rank with the sums as built, against the engine: 80 generations of 256 tokens, every bit of
/// every logit.
#[test]
fn one_rank_as_built_is_the_engine() {
    let same_math = math() == golden().math;
    if !same_math {
        eprintln!("fixture_step: this machine's exp, tanh or ln_1p are not those of the golden file: ONLY THE FIRST TOKENS ARE COMPARED WITH THE ENGINE");
    }
    on_threads(&golden().runs, |runs| {
        let truth = truth(runs);
        for run in runs {
            let what = format!("prompt {}, {} drafts, scripted {}", run.prompt, run.drafts, run.scripted);
            let (logits, drafted) = (Mutex::new(digest([])), Mutex::new(digest([])));
            let mut decoder = Decoder::one(fixture(), plan(), Sums::AsBuilt);
            decoder.observe(|shown, values| {
                if shown == Shown::Logits {
                    let mut hash = logits.lock().unwrap();
                    *hash = digest_on(*hash, bits(values));
                }
            });
            decoder.rewrite_drafts(|index, draft| {
                let mut hash = drafted.lock().unwrap();
                *hash = digest_on(*hash, [draft]);
                scripted(&truth, index).filter(|_| run.scripted).unwrap_or(draft)
            });
            let out = decoder.generate(&golden().prompt[..run.prompt], TOKENS, run.drafts).unwrap();
            drop(decoder);
            assert_eq!(out.tokens[..8], run.first, "{what}");
            if same_math {
                assert_eq!(digest(out.tokens.iter().copied()), run.tokens, "{what}: tokens");
                assert_eq!(logits.into_inner().unwrap(), run.logits, "{what}: logits");
                assert_eq!(drafted.into_inner().unwrap(), run.drafted, "{what}: drafts");
            }
            // The scripts are there to have windows with none, one and all of their drafts accepted.
            assert!(!run.scripted || (out.accepted * 2 > out.drafted && out.accepted < out.drafted), "{what}: {out:?}");
        }
    });
}

/// What a generation shows, in order, as digests: what rank 0 has to know of it, and what rank 1 has to.
type Trace = Vec<(Shown, [u64; 2])>;

/// The part of a shown value that rank `rank` computes: of the logits its own half, all of anything else.
fn part(shown: Shown, values: &[f32], rank: usize) -> Vec<f32> {
    let half_of = |n: usize| values.chunks(n).flat_map(|row| row[half(rank, n)].to_vec()).collect();
    match shown {
        Shown::Logits => half_of(VOCAB),
        Shown::DraftLogits => half_of(SHORTLIST),
        _ => values.to_vec(),
    }
}

/// One generation and all that one rank gives for it, adding in the order of two.
struct Case<'a> {
    run: &'a Run,
    truth: &'a [u32],
    out: Generated,
    trace: Trace,
    state: State,
}

impl<'a> Case<'a> {
    fn new(plan: &Plan, run: &'a Run, truth: &'a [u32]) -> Case<'a> {
        let trace = Mutex::new(Trace::new());
        let mut decoder = Decoder::one(fixture(), plan, Sums::RankRoot);
        decoder.observe(|shown, values| trace.lock().unwrap().push((shown, [0, 1].map(|rank| digest(bits(&part(shown, values, rank)))))));
        let out = play(&mut decoder, run, truth);
        let state = decoder.state().clone();
        drop(decoder);
        Case { run, truth, out, trace: trace.into_inner().unwrap(), state }
    }
}

/// One rank of two over `transport`: the generations of `cases`, one after the other as the requests
/// of a server come, held to what one rank gave.
fn check_rank(transport: &dyn Transport, plan: &Plan, schedule: Schedule, cases: &[Case<'_>]) {
    let rank = transport.rank();
    let seen = Mutex::new(Trace::new());
    let mut decoder = Decoder::rank(fixture(), plan, transport, WAIT).unwrap().with_schedule(schedule);
    decoder.observe(|shown, values| {
        let (mine, other) = (part(shown, values, rank), part(shown, values, 1 - rank));
        assert!(mine.iter().all(|v| v.is_finite()), "rank {rank}: {shown:?} is not finite");
        assert!(!matches!(shown, Shown::Logits | Shown::DraftLogits) || other.iter().all(|v| v.is_nan()), "rank {rank}: a logit of the other rank");
        seen.lock().unwrap().push((shown, [digest(bits(&mine)); 2]));
    });
    for Case { run, truth, out, trace, state } in cases {
        let what = format!("rank {rank}, {schedule:?}, prompt {}, {} drafts, scripted {}", run.prompt, run.drafts, run.scripted);
        assert_eq!(&play(&mut decoder, run, truth), out, "{what}");
        let seen = std::mem::take(&mut *seen.lock().unwrap());
        // With two exchanges in flight the points end in another order; each has its own sequence.
        let by_point = |trace: &Trace| {
            let mut points: BTreeMap<Shown, Vec<u64>> = BTreeMap::new();
            trace.iter().for_each(|(shown, digests)| points.entry(*shown).or_default().push(digests[rank]));
            points
        };
        assert_eq!(seen.len(), trace.len(), "{what}");
        for ((shown, mine), (_, one)) in by_point(&seen).iter().zip(&by_point(trace)) {
            let first = mine.iter().zip(one).position(|(a, b)| a != b);
            assert!(first.is_none() && mine.len() == one.len(), "{what}: {shown:?} differs from one rank, first at {first:?} of {}", one.len());
        }
        // The state: all KV rows, and the rank's heads of the recurrent state — nothing of the others.
        let own = decoder.state();
        assert_eq!(own.position, state.position, "{what}");
        for (layer, (mine, one)) in own.kv.iter().zip(&state.kv).enumerate() {
            assert_eq!(mine, one, "{what}: KV layer {layer}");
        }
        let heads = half(rank, GDP_HEADS);
        let check = |name: &str, mine: &[f32], one: &[f32], head_of: &dyn Fn(usize) -> usize| {
            assert_eq!(mine.len(), one.len());
            for (i, (a, b)) in mine.iter().zip(one).enumerate() {
                let same = if heads.contains(&head_of(i)) { a.to_bits() == b.to_bits() } else { a.is_nan() };
                assert!(same, "{what}: {name} {i} of head {}: {a} against {b}", head_of(i));
            }
        };
        check("state", &own.gdp.s, &state.gdp.s, &|i| i / (DV * DK));
        check("convolution input", &own.gdp.conv, &state.gdp.conv, &|i| GdpState::head_of(i / (CONV - 1)));
    }
}

/// Both ranks on two threads.
fn check_two(ranks: [&dyn Transport; 2], plan: &Plan, schedule: Schedule, cases: &[Case<'_>]) {
    std::thread::scope(|scope| {
        for transport in ranks {
            scope.spawn(move || check_rank(transport, plan, schedule, cases));
        }
    });
}

fn fabric(plan: &Plan) -> Arc<Fabric> {
    let sizes = mailboxes(plan);
    Fabric::new(2, sizes.len(), *sizes.iter().max().unwrap(), Link { latency: Duration::ZERO })
}

/// Gate G-T2 on the whole set of G-X1: two ranks give every bit of one rank that adds in their
/// order, and the tokens that the engine emits.
#[test]
fn two_ranks_give_every_bit_of_one_rank_and_the_tokens_of_the_engine() {
    let same_math = math() == golden().math;
    on_threads(&golden().runs, |runs| {
        let truth = truth(runs);
        let cases: Vec<Case<'_>> = runs.iter().map(|run| Case::new(plan(), run, &truth)).collect();
        for case in &cases {
            assert_eq!(case.out.tokens, truth[case.run.prompt..], "prompt {}, {} drafts: another token than as built", case.run.prompt, case.run.drafts);
            assert!(!same_math || digest(case.out.tokens.iter().copied()) == case.run.tokens);
        }
        // The schedules take turns over the lengths. The one that hides exchanges changes no bit either.
        let schedule = if runs[0].prompt / 23 % 2 == 0 { Schedule::Blocking } else { Schedule::Overlapped };
        let fabric = fabric(plan());
        check_two([&fabric.endpoint(0), &fabric.endpoint(1)], plan(), schedule, &cases);
    });
}

/// The prompt of 117 tokens: without drafts, with the drafter's own, and with scripted ones.
fn cases() -> &'static [Case<'static>] {
    static TRUTH: OnceLock<Vec<u32>> = OnceLock::new();
    static CASES: OnceLock<Vec<Case<'static>>> = OnceLock::new();
    CASES.get_or_init(|| {
        let runs = &golden().runs[5];
        assert_eq!(runs.iter().map(|r| (r.scripted, r.drafts)).collect::<Vec<_>>(), [(false, 0), (false, 2), (true, 1), (true, 2)]);
        let truth = TRUTH.get_or_init(|| truth(runs));
        runs.iter().map(|run| Case::new(plan(), run, truth)).collect()
    })
}

#[cfg(target_os = "linux")]
mod over_tcp {
    use super::*;
    use sparkplug_tp::{TcpOptions, TcpTransport};
    use std::net::SocketAddr;
    use std::process::{Command, Stdio};

    const CHILD: &str = "SPARKPLUG_TP_TEST_CHILD";
    const PROCESSES: &str = "over_tcp::two_processes_give_every_bit_of_one_rank";

    fn options() -> TcpOptions {
        let sizes = mailboxes(plan());
        TcpOptions { connect_timeout: WAIT, ..TcpOptions::new(sizes.len(), *sizes.iter().max().unwrap()) }
    }

    #[test]
    fn two_ranks_on_two_threads_give_every_bit_of_one_rank() {
        for schedule in [Schedule::Blocking, Schedule::Overlapped] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let leader = listener.local_addr().unwrap();
            std::thread::scope(|scope| {
                scope.spawn(|| check_rank(&TcpTransport::follower(leader, &options()).unwrap(), plan(), schedule, cases()));
                check_rank(&TcpTransport::leader(&listener, &options()).unwrap(), plan(), schedule, cases());
            });
        }
    }

    /// Each rank its own process, as on two machines: this binary again, filtered to this test, is
    /// rank 1. Each compares itself with one rank that it runs alone.
    #[test]
    fn two_processes_give_every_bit_of_one_rank() {
        if let Ok(leader) = std::env::var(CHILD) {
            let leader: SocketAddr = leader.parse().unwrap();
            check_rank(&TcpTransport::follower(leader, &options()).unwrap(), plan(), Schedule::Overlapped, cases());
            return;
        }
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let rank_one = Command::new(std::env::current_exe().unwrap())
            .args([PROCESSES, "--exact", "--nocapture", "--test-threads", "1"])
            .env(CHILD, listener.local_addr().unwrap().to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        check_rank(&TcpTransport::leader(&listener, &options()).unwrap(), plan(), Schedule::Overlapped, cases());
        let done = rank_one.wait_with_output().unwrap();
        let said = String::from_utf8_lossy(&done.stdout) + String::from_utf8_lossy(&done.stderr);
        assert!(done.status.success() && said.contains("1 passed"), "rank 1: {said}");
    }
}

/// So that a run without the feature says what it left out.
#[cfg(not(all(target_os = "linux", feature = "rdma")))]
#[test]
fn skipped_without_the_rdma_feature() {
    eprintln!("skipped: the fixture's step over the RDMA data plane on mock adapters, which needs `--features rdma`");
}

/// The step over the data plane that a ConnectX-7 will run, both ways of posting.
#[cfg(all(target_os = "linux", feature = "rdma"))]
#[test]
fn two_ranks_over_mock_rdma_adapters_give_every_bit_of_one_rank() {
    use sparkplug_tp::verbs::mock::{self, Delivery, Net};
    use sparkplug_tp::verbs::Posting;
    use sparkplug_tp::{RailSpec, RdmaOptions, RdmaTransport};
    for (posting, schedule) in [(Posting::Direct, Schedule::Blocking), (Posting::Proxy { cpu: None }, Schedule::Overlapped)] {
        let net = Net::new(Delivery::Immediate);
        let options = |label| {
            let rail = RailSpec { gid_index: Some(mock::GID_INDEX), ..RailSpec::new(net.adapter(label)) };
            RdmaOptions { posting, ..RdmaOptions::new(rail, &mailboxes(plan())) }
        };
        let (zero, one) = (options("zero"), options("one"));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let leader = listener.local_addr().unwrap();
        let verbs = mock::verbs();
        std::thread::scope(|scope| {
            let follower = scope.spawn(|| {
                let transport = RdmaTransport::follower(&verbs, leader, &one).unwrap();
                check_rank(&transport, plan(), schedule, cases());
                transport.close(WAIT).unwrap();
            });
            let transport = RdmaTransport::leader(&verbs, &listener, &zero).unwrap();
            net.set_delivery(Delivery::Thread);
            check_rank(&transport, plan(), schedule, cases());
            transport.close(WAIT).unwrap();
            follower.join().unwrap();
        });
        net.check().unwrap();
    }
}

/// What the order of the additions alone does, and to what: at every exchange point the sums of both
/// orders **from the same inputs**, over all positions of the 32 prompts and their 256 tokens.
#[test]
fn on_equal_inputs_the_two_orders_agree_within_the_kernel_tolerances() {
    #[derive(Default, Clone, Copy)]
    struct Row {
        drift: Drift,
        /// Values that round to another BF16 value.
        moved: usize,
    }
    let points = plan().exchange_points(&StepShape { name: "fixture", slots: 1, drafts: 2, head: Head::Full, context: 0 });
    let table: Mutex<BTreeMap<Shown, Row>> = Mutex::default();
    let positions = AtomicUsize::new(0);
    on_threads(&golden().runs, |runs| {
        let truth = truth(runs);
        let as_built = Mutex::new(Vec::new());
        let mut decoder = Decoder::one(fixture(), plan(), Sums::AsBuilt);
        decoder.observe(|shown, values| as_built.lock().unwrap().push((shown, values.to_vec())));
        let said = decoder.replay(&truth, 0).unwrap();
        drop(decoder);
        assert_eq!(said[runs[0].prompt - 1..truth.len() - 1], truth[runs[0].prompt..], "the replay says what the generation did");
        let mut as_built = as_built.into_inner().unwrap().into_iter();
        let mut decoder = Decoder::one(fixture(), plan(), Sums::RankRoot);
        decoder.observe(|shown, values| {
            let (same, reference) = as_built.next().unwrap();
            assert_eq!(same, shown);
            if !matches!(shown, Shown::Point(p) if points[p].site == Site::HeadCandidates) {
                let mut drift = Drift::of(&reference, values, None);
                // The largest `rel` is that of a row, not of a whole pass.
                let row = match shown {
                    Shown::Logits => VOCAB,
                    Shown::Point(p) => points[p].width as usize,
                    _ => D,
                };
                drift.rel = reference.chunks(row).zip(values.chunks(row)).map(|(a, b)| Drift::of(a, b, None).rel).fold(0.0, f64::max);
                let mut table = table.lock().unwrap();
                let entry = table.entry(shown).or_default();
                entry.drift = entry.drift.merge(drift);
                entry.moved += reference.iter().zip(&*values).filter(|(a, b)| to_bf16(**a) != to_bf16(**b)).count();
            }
            // The next kernel reads what it reads as built.
            values.copy_from_slice(&reference);
        });
        positions.fetch_add(decoder.replay(&truth, 0).unwrap().len(), Ordering::Relaxed);
    });
    println!("{} positions", positions.into_inner());
    for (shown, Row { drift, moved }) in table.into_inner().unwrap() {
        let (name, tolerance) = match shown {
            // K03's and K13's, and K06's for the experts.
            Shown::Point(p) if points[p].site == Site::MoeLatent => ("MoeLatent".into(), 5e-3),
            Shown::Point(p) => (format!("{:?}", points[p].site), 2e-3),
            other => (format!("{other:?}"), 2e-3),
        };
        println!(
            "{name:>10}: {} values, {:.1}% bit-identical, max rel of a row {:.1e}, {moved} round to another BF16 value",
            drift.values,
            100.0 * drift.identical as f64 / drift.values as f64,
            drift.rel
        );
        assert!(drift.rel < tolerance / 100.0, "{name}: rel {}", drift.rel);
    }
}

/// Why the exchange behind a latent MoE carries two sums. With one sum of `latent_up` and the shared
/// expert, as ADR-009 first had it, two ranks are still bit for bit one rank in their order — but
/// that one rounds once where the engine rounds twice, and most prompts end in other tokens.
#[test]
fn one_sum_for_the_update_of_a_latent_moe_changes_the_tokens() {
    let one_sum = Plan::new(Geometry::TINY_FIXTURE, MoeSplit::Hidden);
    let (kept, agree, positions) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let two_sums_agree = AtomicUsize::new(0);
    on_threads(&golden().runs, |runs| {
        let truth = truth(runs);
        let case = Case::new(&one_sum, &runs[0], &truth);
        kept.fetch_add((case.out.tokens == truth[runs[0].prompt..]) as usize, Ordering::Relaxed);
        if runs[0].prompt == 117 {
            let fabric = fabric(&one_sum);
            check_two([&fabric.endpoint(0), &fabric.endpoint(1)], &one_sum, Schedule::Blocking, std::slice::from_ref(&case));
        }
        // Teacher-forced: the most likely token at every position, all else equal.
        let said = |plan: &Plan, sums: Sums| Decoder::one(fixture(), plan, sums).replay(&truth[..truth.len() - 1], 0).unwrap();
        let as_built = said(plan(), Sums::AsBuilt);
        let same = |other: Vec<u32>| as_built.iter().zip(&other).filter(|(a, b)| a == b).count();
        agree.fetch_add(same(said(&one_sum, Sums::RankRoot)), Ordering::Relaxed);
        two_sums_agree.fetch_add(same(said(plan(), Sums::RankRoot)), Ordering::Relaxed);
        positions.fetch_add(as_built.len(), Ordering::Relaxed);
    });
    let [kept, agree, two_sums_agree, positions] = [kept, agree, two_sums_agree, positions].map(AtomicUsize::into_inner);
    println!("one sum: {kept} of 32 prompts keep their tokens, {agree} of {positions} positions agree; two sums: {two_sums_agree}");
    assert!(kept < 32 && agree < positions);
    if math() == golden().math {
        assert_eq!((kept, agree, two_sums_agree, positions), (14, 19_346, 19_632, 19_632));
    }
}
