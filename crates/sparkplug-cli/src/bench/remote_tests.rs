//! The `--url` half of the suites, run against the stub server of `tests/common/stub.rs`: what a
//! client measures, which gate it may judge, and that it notices a server breaking a rule.
use std::time::Duration;

use clap::Parser;

use super::k::{self, K};
use super::outputs::Results;
use super::report::{gate_outcome, GateOutcome, Section, Verdict, Why};
use super::room::Room;
use super::stub::{Fault, Options, Stub};
use super::{check_axis, decode, decode_over, prefill, smoothness, soak};
use crate::cli::{BenchArgs, Cli, Command};
use crate::fail::{IO, UNCLASSIFIED, USAGE};

/// The prompt of G-D1 and G-D2.
const C1: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/bench/baseline_c1.txt");

fn args(url: &str, extra: &[&str]) -> BenchArgs {
    let mut argv = vec!["sparkplug", "bench", "--url", url];
    argv.extend_from_slice(extra);
    match Cli::parse_from(argv).command {
        Command::Bench(a) => a,
        _ => unreachable!(),
    }
}

/// A soak of `seconds` from four clients. What comes up in that time depends on the machine: it is repeated, longer, until it
/// has `seen` enough, and the last one counts whatever it has seen.
fn soak_of(options: Options, seconds: u32, seen: impl Fn(&Stub, &Section) -> bool) -> (Stub, Section) {
    let soak = |seconds: u32| {
        let stub = Stub::start(options.clone());
        let argv = ["--suite", "soak", "--duration", &seconds.to_string(), "--max-concurrency", "4"];
        let s = soak::run(&args(&stub.url, &argv), &mut Room::new()).expect("the soak runs");
        (stub, s)
    };
    [seconds, 8 * seconds].into_iter().map(soak).find(|(stub, s)| seen(stub, s)).unwrap_or_else(|| soak(60 * seconds))
}

fn count(s: &Section, key: &str) -> u64 {
    s.body[key].as_u64().unwrap_or_else(|| panic!("{key} in {:?}", s.body.keys().collect::<Vec<_>>()))
}

#[test]
fn decode_over_http_times_every_pass_and_judges_the_gate_of_what_ran() {
    let stub = Stub::start(Options::default());
    let s = decode::run(&args(&stub.url, &["--suite", "decode", "--prompt-file", C1]), None, 0.0, "decode", &mut Room::new()).unwrap();
    assert_eq!(stub.completions(), 6, "one cold and five warm passes");
    assert_eq!((s.mode.as_str(), s.k), ("speculative", Some(k::GATE_K)), "read from /metrics and x_sparkplug");
    assert!(s.headline.contains(&format!("{} (model stub-model) · backend sparkplug, over HTTP · mode speculative · k 2", stub.url)), "{}", s.headline);
    let passes = s.body["passes"].as_array().unwrap();
    assert_eq!(passes.len(), 6);
    let words = include_str!("baseline_c1.txt").split_whitespace().count() as u64;
    for p in passes {
        assert_eq!(
            (p["completion_tokens"].as_u64(), p["prompt_tokens"].as_u64(), p["tokens_counted"].as_bool()),
            (Some(256), Some(words + 4), Some(true)),
            "{p}"
        );
        assert_eq!(p["event_gap_us"]["count"], 255, "one event per token, timed as it arrived");
        assert!(p["itl_us"].is_null() && p["mean_a"].is_null(), "engine-side numbers are not a client's to report");
        assert_eq!(p["finish"], "length");
    }
    assert_eq!(s.body["mean_accepted_tokens"], 2.25);
    // Of the steps of these six passes alone, whatever the server had counted before them: 28.5 routes in 4 rows.
    let k = s.body["mean_active_k"].as_f64().unwrap();
    assert!((7.0..=7.125).contains(&k) && k != 7.0, "{k}");
    // K = 2 at temperature 0, five warm passes of 256 tokens of the gate's prompt: G-D1, judged.
    assert_eq!((s.gates.len(), s.gates[0].id, s.gates[0].verdict()), (1, "G-D1", Verdict::Pass), "{}", s.gates[0].line());
    assert_eq!(gate_outcome(std::slice::from_ref(&s)), GateOutcome::Passed(1));
    // The same server at 0.6: G-D2.
    let sampled = decode::run(&args(&stub.url, &["--suite", "decode", "--prompt-file", C1]), None, 0.6, "decode-t0.6", &mut Room::new()).unwrap();
    assert_eq!((sampled.name.as_str(), sampled.gates[0].id, sampled.gates[0].verdict()), ("decode-t0.6", "G-D2", Verdict::Pass));
    // Another prompt, the built-in one: as fast, and not the gate.
    let other = decode::run(&args(&stub.url, &["--suite", "decode"]), None, 0.0, "decode", &mut Room::new()).unwrap();
    assert_eq!(other.gates[0].verdict(), Verdict::NotJudged);
    assert!(other.gates[0].line().contains("the gate's prompt is the baseline's at c1"), "{}", other.gates[0].line());
    // Fewer tokens than the protocol: the number is reported, the gate is not judged.
    let short = decode::run(&args(&stub.url, &["--suite", "decode", "--max-tokens", "16", "--passes", "1"]), None, 0.0, "decode", &mut Room::new()).unwrap();
    assert_eq!(short.gates[0].verdict(), Verdict::NotJudged);
    assert!(matches!(gate_outcome(std::slice::from_ref(&short)), GateOutcome::NotEstablished(_)));
}

#[test]
fn a_first_pass_from_the_prefix_cache_is_not_called_cold() {
    let stub = Stub::start(Options { prefix_cache: true, ..Options::default() });
    let of = |temperature: f32, name: &str| {
        decode::run(&args(&stub.url, &["--suite", "decode", "--prompt-file", C1]), None, temperature, name, &mut Room::new()).unwrap()
    };
    let kinds = |s: &Section| s.body["passes"].as_array().unwrap().iter().map(|p| p["kind"].as_str().unwrap().to_string()).collect::<Vec<_>>();
    let cold = |s: &Section| s.metrics.iter().filter(|(name, _)| name.contains(".cold.")).count();
    let says = |s: &Section| s.notes.iter().any(|n| n.starts_with("no pass was cold: "));
    let once = of(0.0, "decode");
    assert_eq!((kinds(&once)[0].as_str(), cold(&once), says(&once)), ("cold", 2, false), "{:?}", once.metrics);
    // As the second run of `--suite all` does, and every K of an axis after the first.
    let again = of(0.6, "decode-t0.6");
    assert_eq!((kinds(&again)[0].as_str(), cold(&again), says(&again)), ("first", 0, true), "{:?}", again.metrics);
    assert!(kinds(&again)[1..].iter().all(|k| k == "warm") && again.gates[0].verdict() == Verdict::Pass, "{}", again.gates[0].line());
}

#[test]
fn accepted_tokens_are_those_of_the_steps_measured() {
    let stub = Stub::start(Options { past_steps: 100_000, ..Options::default() });
    let s = decode::run(&args(&stub.url, &["--suite", "decode", "--passes", "1"]), None, 0.0, "decode", &mut Room::new()).unwrap();
    let of = s.body["mean_accepted_tokens"].as_f64().unwrap();
    assert!((of - 2.25).abs() < 1e-6, "{of}: the server's own mean is over the steps of everybody before");
}

#[test]
fn a_run_without_a_warm_pass_has_no_warm_mean() {
    let stub = Stub::start(Options::default());
    let s = decode::run(&args(&stub.url, &["--suite", "decode", "--prompt-file", C1, "--warm-passes", "0"]), None, 0.0, "decode", &mut Room::new()).unwrap();
    assert_eq!(s.body["warm_mean"], serde_json::json!({"ttft_ms": null, "tok_s_incl_ttft": null, "decode_tok_s": null}));
    assert!(s.notes.iter().any(|n| n.starts_with("no warm pass was run")) && !s.notes.iter().any(|n| n.contains("warm mean (")), "{:?}", s.notes);
    assert!(s.gates[0].verdict() == Verdict::NotJudged && !s.gates[0].line().contains("measured: "), "{}", s.gates[0].line());
}

/// The first token of a model that reasons has no text. One that answers with that token alone never shows when it came.
#[test]
fn a_first_token_without_text_is_timed_where_the_server_says_that_it_came() {
    let slow = Options { marked: true, token_delay: Duration::from_millis(200), ..Options::default() };
    let of = |options: Options, tokens: &str| {
        let stub = Stub::start(options);
        decode::run(&args(&stub.url, &["--suite", "decode", "--passes", "1", "--max-tokens", tokens]), None, 0.0, "decode", &mut Room::new()).unwrap()
    };
    // Three tokens take 400 ms after the first, whatever else the machine does.
    let after_the_first = |s: &Section| {
        let p = &s.body["passes"][1];
        p["total_s"].as_f64().unwrap() - p["ttft_ms"].as_f64().unwrap() / 1e3
    };
    let ours = after_the_first(&of(slow.clone(), "3"));
    assert!(ours > 0.3, "{ours} s of decoding: the first token was taken for the second");
    // Another server sends its role before there is a token: the first text is the first sign of one.
    let external = Options { residency: None, ..slow };
    let theirs = of(external.clone(), "3");
    assert!(after_the_first(&theirs) < ours && !theirs.notes.iter().any(|n| n.contains("streamed no text")), "{:?}", theirs.notes);
    let silent = of(external.clone(), "1");
    assert!(silent.notes.iter().any(|n| n.starts_with("2 pass(es) streamed no text")), "{:?}", silent.notes);
    let stub = Stub::start(Options { token_delay: Duration::ZERO, ..external });
    let s = prefill::run(&args(&stub.url, &["--suite", "prefill", "--prefill-tokens", "64", "--passes", "2"]), &mut Room::new()).unwrap();
    assert!(s.notes.iter().any(|n| n.starts_with("probe 64: 2 run(s) streamed no text")), "{:?}", s.notes);
}

/// The decode suite over an axis of K, one section for each.
fn over(mut a: BenchArgs, axis: &[K]) -> Vec<Section> {
    check_axis(&a, axis).expect("the server takes the axis");
    let mut text = std::io::sink();
    let mut results = Results::new(&a, &mut text);
    decode_over(&mut a, axis, 0.0, "decode", &mut Room::new(), &mut results).expect("the suite runs");
    results.sections
}

fn asked(stub: &Stub) -> Vec<Option<u64>> {
    stub.counters.asked_k.lock().unwrap().clone()
}

#[test]
fn an_axis_asks_each_request_for_its_k_and_gates_the_one_users_get() {
    let gates = |s: &Section| s.gates.iter().map(|g| (g.id, g.verdict())).collect::<Vec<_>>();
    let next_to = |s: &Section, k: &str| s.notes.iter().any(|n| *n == format!("measured next to K = {k}, which carries the gate"));
    // A server at a K of its own, K = 0: what a request names is what it gets.
    let stub = Stub::start(Options { mtp_k: Some(0), ..Options::default() });
    let of = over(args(&stub.url, &["--suite", "decode", "--prompt-file", C1]), &[K::Fixed(0), K::Fixed(1), K::Fixed(2)]);
    assert_eq!(asked(&stub), [0, 1, 2].map(|k| [Some(k); 6]).concat(), "one cold and five warm passes at each");
    let ran: Vec<_> = of.iter().map(|s| (s.name.as_str(), s.mode.as_str(), s.k, s.body["mtp"]["drafts_per_step"].as_f64())).collect();
    let row = |name, mode, k: u8| (name, mode, Some(K::Fixed(k)), Some(k as f64));
    assert_eq!(ran, [row("decode-k0", "lossless_k0", 0), row("decode-k1", "speculative", 1), row("decode-k2", "speculative", 2)]);
    assert_eq!((gates(&of[0]), gates(&of[1]), gates(&of[2])), (vec![], vec![], vec![("G-D1", Verdict::Pass)]));
    assert!(next_to(&of[0], "2") && !next_to(&of[1], "2") && !next_to(&of[2], "2"), "K = 1 has no gate to give up");
    assert_eq!(gate_outcome(&of), GateOutcome::Passed(1), "a K beside the gate's does not leave --gate open");
    // One whose engine chooses: `auto` is what a request gets that names no K, and carries the gate.
    let choosing = Stub::start(Options { mtp_k: None, ..Options::default() });
    let of = over(args(&choosing.url, &["--suite", "decode", "--prompt-file", C1]), &[K::Auto, K::Fixed(2)]);
    assert_eq!(asked(&choosing), [[None; 6], [Some(2); 6]].concat());
    assert_eq!((of[0].name.as_str(), of[0].k, gates(&of[0])), ("decode-kauto", Some(K::Auto), vec![("G-D1", Verdict::Pass)]));
    assert!(of[0].notes.iter().any(|n| n == "the engine chose K: 1.33 drafts a step"), "{:?}", of[0].notes);
    assert!(gates(&of[1]).is_empty() && next_to(&of[1], "auto"), "{:?}", of[1].notes);
    // Without an axis its own choice is what is measured, under the suite's own name.
    let own = over(args(&choosing.url, &["--suite", "decode", "--prompt-file", C1]), &[]);
    assert_eq!((own.len(), own[0].name.as_str(), own[0].k, gates(&own[0])), (1, "decode", Some(K::Auto), vec![("G-D1", Verdict::Pass)]));
}

#[test]
fn a_k_nobody_would_run_is_refused_before_the_first_request() {
    let refused = |o: Options, suite: &str, k: K| {
        let stub = Stub::start(o);
        let e = check_axis(&args(&stub.url, &["--suite", suite]), &[K::Fixed(0), k]).unwrap_err();
        assert_eq!((e.code, stub.completions()), (USAGE, 0), "{}", e.message);
        e.message
    };
    let says = refused(Options::default(), "decode", K::Auto);
    assert!(says.contains("the server does not choose K: a request that names none runs at K = 2"), "{says}");
    let external = || Options { residency: None, ..Options::default() };
    assert!(refused(external(), "decode", K::Fixed(1)).contains("only a sparkplug server takes a K from a request"));
    let says = refused(Options::default(), "prefill", K::Fixed(2));
    assert!(says.contains("goes with --suite decode or all, not prefill"), "{says}");
    let stub = Stub::start(external());
    assert!(check_axis(&args(&stub.url, &["--suite", "soak"]), &[]).is_ok(), "no axis asks nothing of anybody");
}

/// What it calls `decode-k0` would else be a K = 2 number.
#[test]
fn a_server_that_ignores_the_k_of_a_request_is_found_out() {
    let stub = Stub::start(Options { fault: Fault::IgnoresK, ..Options::default() });
    let of = over(args(&stub.url, &["--suite", "decode", "--prompt-file", C1]), &[K::Fixed(0), K::Fixed(1)]);
    assert_eq!(asked(&stub), [[Some(0); 6], [Some(1); 6]].concat());
    for (s, k) in of.iter().zip([0, 1]) {
        let says = format!("the requests asked for K = {k}, and its counters show it drafted at K = 2");
        assert!(s.k == Some(k::GATE_K) && s.notes.contains(&says), "{:?}: {:?}", s.k, s.notes);
    }
}

#[test]
fn a_server_is_named_for_what_it_says_it_is() {
    // No x_sparkplug, no /metrics: an external server. It is measured against the bound of the K = 2
    // gate, as the baseline is, and passes no gate of a model and a K it does not name.
    let external = Stub::start(Options { residency: None, ..Options::default() });
    let s = decode::run(&args(&external.url, &["--suite", "decode", "--prompt-file", C1]), None, 0.0, "decode", &mut Room::new()).unwrap();
    assert_eq!((s.mode.as_str(), s.k, s.target.backend.as_str(), s.target.judged), ("external", None, "external server, over HTTP", true));
    assert_eq!((s.gates[0].id, s.gates[0].verdict()), ("G-D1", Verdict::NotJudged));
    for says in ["which model and recipe it runs", "which K it runs", "in which mode it answered", "measured: tok/s incl. TTFT, warm mean"] {
        assert!(s.gates[0].line().contains(says), "{says:?} in {}", s.gates[0].line());
    }
    assert!(matches!(gate_outcome(std::slice::from_ref(&s)), GateOutcome::NotEstablished(_)));
    assert!(s.body.get("mean_accepted_tokens").is_none() && s.body.get("mean_active_k").is_none(), "what a server does not count is not made up");
    // A sparkplug server on the reference backend: measured, never judged.
    let reference = Stub::start(Options { residency: Some("host"), mtp_k: Some(0), ..Options::default() });
    let s = decode::run(&args(&reference.url, &["--suite", "decode"]), None, 0.0, "decode", &mut Room::new()).unwrap();
    assert_eq!((s.mode.as_str(), s.k, s.target.judged), ("lossless_k0", Some(K::Fixed(0)), false));
    assert_eq!((s.gates[0].id, s.gates[0].verdict(), s.gates[0].why()), ("G-D0", Verdict::NotJudged, Some(Why::Backend)));
    assert!(matches!(gate_outcome(std::slice::from_ref(&s)), GateOutcome::Backend(_)));
    assert_eq!(s.target.artifact_uuid.as_deref(), Some("00112233445566778899aabbccddeeff"));
}

#[test]
fn prefill_over_http_sizes_each_prompt_from_the_servers_own_count() {
    let stub = Stub::start(Options::default());
    let s = prefill::run(&args(&stub.url, &["--suite", "prefill", "--prefill-tokens", "64,5960", "--passes", "2"]), &mut Room::new()).unwrap();
    let probes = s.body["probes"].as_array().unwrap();
    assert_eq!(probes.len(), 2);
    for (probe, tokens) in probes.iter().zip([64u64, 5960]) {
        assert_eq!((probe["tokens"].as_u64(), probe["exact"].as_bool()), (Some(tokens), Some(true)), "{probe}");
        let runs = probe["runs"].as_array().unwrap();
        assert_eq!(runs.len(), 2);
        assert!(runs.iter().all(|r| r["prompt_tokens"] == tokens && r["cached_tokens"] == 0), "{runs:?}");
        // Three words are not four tokens to this server: the first request missed, and is reported as sizing.
        assert!(!probe["sizing_runs"].as_array().unwrap().is_empty());
        assert!(probe["ttft_s"]["median"].as_f64().unwrap() > 0.0);
    }
    assert_eq!((s.gates.len(), s.gates[0].id, s.gates[0].verdict()), (1, "G-P1", Verdict::Pass), "{}", s.gates[0].line());
    assert!(s.metrics.iter().any(|(k, _)| k == "prefill.5960.ttft_median_s"));
    // A probe that cannot fit the model is skipped; its gate is then not established, not absent.
    let small = Stub::start(Options { max_model_len: 4096, ..Options::default() });
    let s = prefill::run(&args(&small.url, &["--suite", "prefill", "--prefill-tokens", "5960", "--passes", "1"]), &mut Room::new()).unwrap();
    assert!(s.notes.iter().any(|n| n.contains("probe 5960 skipped")), "{:?}", s.notes);
    assert_eq!((s.gates[0].id, s.gates[0].verdict()), ("G-P1", Verdict::NotJudged));
    assert!(s.gates[0].line().contains("not judged (the probe was skipped: 5960 tokens and one generated do not fit"), "{}", s.gates[0].line());
    assert!(matches!(gate_outcome(std::slice::from_ref(&s)), GateOutcome::NotEstablished(_)));
    assert_eq!(small.completions(), 0);
}

#[test]
fn a_prefill_slower_than_its_bound_fails_its_gate() {
    // 5,960 tokens at 0.32 ms each: 1.9 s to the first token, past the 1.703 s of G-P1.
    let stub = Stub::start(Options { prompt_token_delay: Duration::from_micros(320), ..Options::default() });
    let s = prefill::run(&args(&stub.url, &["--suite", "prefill", "--prefill-tokens", "5960", "--passes", "1"]), &mut Room::new()).unwrap();
    assert_eq!((s.gates[0].id, s.gates[0].verdict()), ("G-P1", Verdict::Fail), "{}", s.gates[0].line());
    assert!(matches!(gate_outcome(std::slice::from_ref(&s)), GateOutcome::Failed(l) if l[0].contains("G-P1") && l[0].contains("FAIL")));
    // A server that prunes its router further is fast enough, and its prefill is another one.
    let lossy = Stub::start(Options { lossy: true, ..Options::default() });
    let s = prefill::run(&args(&lossy.url, &["--suite", "prefill", "--prefill-tokens", "5960", "--passes", "1"]), &mut Room::new()).unwrap();
    assert_eq!((s.mode.as_str(), s.gates[0].verdict()), ("lossy", Verdict::NotJudged));
    assert!(s.gates[0].line().contains("this server answered in mode lossy"), "{}", s.gates[0].line());
}

#[test]
fn soak_over_http_runs_every_scenario_and_finds_nothing_on_a_sound_server() {
    const KINDS: [&str; 8] = ["short", "long", "sampled", "turn", "stop", "cancel", "tools", "plain"];
    let of = |s: &Section, kind: &str, outcome: &str| s.body["scenarios"][kind][outcome].as_u64().unwrap_or(0);
    let (stub, s) = soak_of(Options { token_delay: Duration::from_micros(200), ..Options::default() }, 2, |stub, s| {
        KINDS.iter().all(|kind| of(s, kind, "completed") + of(s, kind, "cancelled") > 0) && stub.disconnects() > 0 && count(s, "requests") > 20
    });
    assert_eq!((count(&s, "errors"), count(&s, "invariant_violations")), (0, 0), "{:#?}", s.notes);
    assert!(count(&s, "invariant_checks") > 100 && count(&s, "requests") > 20);
    for kind in KINDS {
        assert!(of(&s, kind, "completed") + of(&s, kind, "cancelled") > 0, "scenario {kind}: {}", s.body["scenarios"]);
        assert_eq!(s.body["scenarios"][kind]["failed"], 0);
    }
    // The client hung up mid-stream, and the server saw it go.
    assert!(s.body["scenarios"]["cancel"]["cancelled"].as_u64().unwrap() > 0);
    assert!(stub.disconnects() > 0);
    assert_eq!((s.mode.as_str(), s.k), ("speculative", Some(k::GATE_K)));
    // A few clean seconds are not G-S1, and a client does not see the server's memory.
    let g = &s.gates[0];
    assert_eq!((g.id, g.verdict()), ("G-S1", Verdict::NotJudged));
    let short = format!("G-S1 is a soak of 1800 s; this one ran {} s", s.body["duration_s"]);
    for says in [&short, "has 8 client streams (--max-concurrency), this one 4", "the memory clause is judged in-process"] {
        assert!(g.line().contains(says), "{says:?} in {}", g.line());
    }
    assert_eq!(s.body["windows"].as_array().unwrap().len(), soak::WINDOWS);
    assert!(matches!(gate_outcome(std::slice::from_ref(&s)), GateOutcome::NotEstablished(_)));
}

/// One engine reads 20 µs for each prompt token, and the streams wait. All sums are done by hand.
#[test]
fn smoothness_over_http_finds_what_held_up_the_streams() {
    let options = Options { one_engine: true, prompt_token_delay: Duration::from_micros(20), token_delay: Duration::from_micros(100), ..Options::default() };
    let stub = Stub::start(options);
    let s = smoothness::run(&args(&stub.url, &["--suite", "smoothness", "--streams", "1,3"])).expect("the suite runs");
    assert!(s.headline.contains("suite smoothness") && s.headline.ends_with("mode speculative · k 2 · streams 1,3 · seed 42"), "{}", s.headline);
    assert!(s.gates.is_empty() && s.notes.is_empty(), "{:?}", s.notes);
    let near = |a: &serde_json::Value, b: f64| (a.as_f64().unwrap() - b).abs() < 1e-6;
    let stages = s.body["stages"].as_array().unwrap();
    assert_eq!(stages.len(), 2);
    for (stage, streams) in stages.iter().zip([1u64, 3]) {
        assert_eq!((stage["streams"].as_u64(), stage["pieces"].as_array().unwrap().len()), (Some(streams), streams as usize));
        // Every prompt has four tokens besides its words. New ones share nothing.
        let new = 2 * (256 + 1024 + 4096 + 8192) + 8 * 4;
        assert_eq!(stage["cache"]["new"], serde_json::json!({"requests": 8, "prompt_tokens": new, "cached_tokens": 0}));
        // 516 tokens, and with every turn 35 of the answer before and 67 of its own. All that came before is there
        // again, up to the checkpoint below: 512, 576, 704, 768, 896.
        let turns: u64 = (0..6).map(|i| 516 + i * 102).sum();
        assert_eq!(stage["cache"]["turn"], serde_json::json!({"requests": 6, "prompt_tokens": turns, "cached_tokens": 3456}));
        // 132 of 1,164 tokens stay as they were.
        assert_eq!(stage["cache"]["edited"], serde_json::json!({"requests": 4, "prompt_tokens": 4 * 1164, "cached_tokens": 3 * 128}));
        assert!(near(&stage["cached_ratio"], 3840.0 / (new + turns + 4656) as f64), "{}", stage["cached_ratio"]);
        // Eight new prompts, the first turn and the first of the edited ones.
        assert_eq!((stage["ttft_us"]["miss"]["count"].as_u64(), stage["ttft_us"]["continuation"]["count"].as_u64()), (Some(10), Some(8)));
        // 8,196 tokens take 164 ms, 4,100 only 82: two long pauses for every stream, and nothing else is one.
        let told = &stage["server"];
        assert_eq!(told["long_pauses"], serde_json::json!({"prompt": 2.0 * streams as f64, "unknown": 0.0}));
        let lost = 2.0 * streams as f64 * 0.16392;
        assert!(near(&told["lost_s"]["prompt"], lost) && near(&told["lost_s"]["unknown"], 0.0), "{told}");
        assert!(near(&told["lost_pct"]["prompt"], 100.0 * lost / told["written_s"].as_f64().unwrap()), "{told}");
        let q = &stage["pause_us"];
        assert!(q["max"].as_u64().unwrap() >= 163_920 && q["p50"].as_u64().unwrap() < 82_000, "{q}");
        assert!(q["count"].as_u64().unwrap() >= 18 * 32 * streams, "{q}");
        assert!(stage["ttft_us"]["miss"]["max"].as_u64().unwrap() >= 163_920);
        // The visitors read this much; no answer of a stream ended meanwhile.
        assert!(told["read_tokens"]["never_seen"].as_f64().unwrap() >= (new + turns + 4656 - 3840) as f64, "{told}");
        assert_eq!((told["tokens_per_piece"].as_f64(), &told["fairness"]), (Some(1.0), &serde_json::Value::Null));
    }
    assert!(stages[0]["pieces_least_of_median"].is_null() && stages[1]["pieces_least_of_median"].as_f64().unwrap() <= 1.0);
    let metric = |name: &str| s.metrics.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("{name} in {:?}", s.metrics)).1;
    assert!(metric("smoothness.c1.pause_max_ms") >= 163.92 && metric("smoothness.c3.lost_pct") == metric("smoothness.c3.lost_pct.prompt"));
    assert!(metric("smoothness.c3.ttft_continuation_p50_ms") > 0.0 && metric("smoothness.c3.read_tokens.never_seen") > 0.0);
    // The same seed on the same server: nothing is new any more, and the report says so.
    let again = smoothness::run(&args(&stub.url, &["--suite", "smoothness", "--streams", "1"])).unwrap();
    assert!(again.notes.iter().any(|n| n.starts_with("the server knew 8 of the 8 new prompts")), "{:?}", again.notes);
    let other = smoothness::run(&args(&stub.url, &["--suite", "smoothness", "--streams", "1", "--seeds", "7"])).unwrap();
    assert_eq!(other.body["stages"][0]["cache"], stages[0]["cache"], "another seed is as much work");
    assert!(other.notes.is_empty(), "{:?}", other.notes);
}

#[test]
fn smoothness_measures_a_server_that_says_nothing_of_itself() {
    let external = Stub::start(Options { residency: None, max_model_len: 32_768, ..Options::default() });
    let s = smoothness::run(&args(&external.url, &["--suite", "smoothness", "--streams", "2"])).unwrap();
    let stage = &s.body["stages"][0];
    assert!(stage["server"].is_null() && stage["pause_us"]["count"].as_u64().unwrap() > 0 && s.mode == "external");
    // Half the context, half the words.
    assert_eq!(stage["cache"]["new"]["prompt_tokens"], 256 + 1024 + 4096 + 8192 + 8 * 4);
    for says in ["the server's context is 32768 tokens and not 65536 or more", "the server does not say what its streams waited for"] {
        assert!(s.notes.iter().any(|n| n.contains(says)), "{says:?} in {:?}", s.notes);
    }
}

#[test]
fn smoothness_says_what_it_cannot_measure() {
    let full = Stub::start(Options { max_active: 8, ..Options::default() });
    let e = smoothness::run(&args(&full.url, &["--suite", "smoothness"])).unwrap_err();
    assert_eq!((e.code, full.completions()), (USAGE, 0), "{}", e.message);
    assert!(e.message.contains("decodes 8 requests at once, and 8 streams beside a new prompt are 9") && e.message.contains("--max-concurrency 9"));
    // What ends a stream or a visitor ends the run, and does not leave it waiting.
    for fault in [Fault::Broken, Fault::BrokenAfter(3), Fault::NoDone] {
        let stub = Stub::start(Options { fault, ..Options::default() });
        let e = smoothness::run(&args(&stub.url, &["--suite", "smoothness", "--streams", "2"])).unwrap_err();
        assert!(e.code == UNCLASSIFIED && e.message.starts_with("2 streams: "), "{fault:?}: {}", e.message);
    }
}

#[test]
fn a_soak_says_when_its_tokens_were_not_counted_by_the_server() {
    let says = |s: &Section| s.notes.iter().any(|n| n.contains(" streams came without usage: "));
    let (_, s) = soak_of(Options { fault: Fault::NoUsage, ..Options::default() }, 1, |_, s| says(s));
    assert!(says(&s) && count(&s, "invariant_violations") == 0, "{:#?}", s.notes);
    let (_, s) = soak_of(Options::default(), 1, |_, s| count(s, "requests") > 0);
    assert!(!says(&s), "{:#?}", s.notes);
}

#[test]
fn backpressure_is_not_an_error() {
    let refused = |s: &Section| s.body["scenarios"].as_object().unwrap().values().map(|k| k["rejected"].as_u64().unwrap()).sum::<u64>();
    let options = Options { max_active: 2, token_delay: Duration::from_micros(500), ..Options::default() };
    let (stub, s) = soak_of(options, 1, |_, s| refused(s) > 0);
    assert!(stub.refused() > 0, "four clients on a server of two: some were refused");
    assert_eq!((count(&s, "errors"), count(&s, "invariant_violations")), (0, 0), "{:#?}", s.notes);
    // Each of them came again, and is one request: in the windows as in the total.
    let windows = s.body["windows"].as_array().unwrap();
    let of_all = |key: &str| windows.iter().map(|w| w[key].as_u64().unwrap()).sum::<u64>();
    assert!(of_all("rejected") > 0 && of_all("requests") == of_all("completed") + of_all("cancelled") + of_all("failed"), "{windows:?}");
    assert!(of_all("requests") <= count(&s, "requests"), "{windows:?}");
    let refused = refused(&s);
    assert!(refused > 0 && refused <= stub.refused(), "a request that waits is counted as refused once");
    assert!(stub.counters.max_active_seen.load(std::sync::atomic::Ordering::SeqCst) <= 2);
}

#[test]
fn a_turn_from_the_prefix_cache_may_go_another_way_where_two_tokens_are_as_likely() {
    let soak_with = |less: f64, seen: &str| {
        let options = Options { prefix_cache: true, cache_moves: Some(less), ..Options::default() };
        soak_of(options, 1, |_, s| count(s, seen) > 0).1
    };
    let counts = |s: &Section| ["answers_undecided", "answers_differing", "invariant_violations", "errors"].map(|key| count(s, key) > 0);
    let s = soak_with(0.02, "answers_undecided");
    assert_eq!((counts(&s), s.gates[0].verdict()), ([true, false, false, false], Verdict::NotJudged), "{:#?}", s.notes);
    assert!(s.notes.iter().any(|n| n.contains(" more went another way where the model holds two tokens for equally likely")), "{:#?}", s.notes);
    // One that the model holds for less likely is a state that is wrong.
    let s = soak_with(1.0, "answers_differing");
    assert_eq!((counts(&s), s.gates[0].verdict()), ([false, true, true, false], Verdict::Fail), "{:#?}", s.notes);
}

#[test]
fn a_server_that_breaks_a_rule_fails_the_soak_whatever_its_length() {
    let failed = |s: &Section| s.gates[0].verdict() == Verdict::Fail && matches!(gate_outcome(std::slice::from_ref(s)), GateOutcome::Failed(_));
    let violation = |s: &Section, needle: &str| s.notes.iter().any(|n| n.starts_with("violation: ") && n.contains(needle));
    let soak_with = |fault: Fault, needle: &str| soak_of(Options { fault, ..Options::default() }, 1, |_, s| violation(s, needle)).1;
    // The same request, another answer.
    let s = soak_with(Fault::Unstable, "the same request answered differently");
    assert!(count(&s, "invariant_violations") > 0 && failed(&s), "{:#?}", s.notes);
    assert!(violation(&s, "the same request answered differently"), "{:#?}", s.notes);
    // A stop string that does not stop.
    let s = soak_with(Fault::IgnoresStop, "stop: with stop");
    assert!(violation(&s, "stop: with stop") && failed(&s), "{:#?}", s.notes);
    // A stream that just ends.
    let s = soak_with(Fault::NoDone, "the stream ended without [DONE]");
    assert!(violation(&s, "the stream ended without [DONE]") && failed(&s), "{:#?}", s.notes);
    // More tokens billed than asked for.
    let s = soak_with(Fault::Overcount, "completion tokens with max_tokens");
    assert!(violation(&s, "completion tokens with max_tokens") && failed(&s), "{:#?}", s.notes);
    // A server that fails every request: errors, not violations.
    let (_, s) = soak_of(Options { fault: Fault::Broken, ..Options::default() }, 1, |_, s| count(s, "errors") > 0);
    assert!(count(&s, "errors") > 0 && failed(&s), "{:#?}", s.notes);
    assert!(s.notes.iter().any(|n| n.starts_with("error: ") && n.contains("HTTP 500")), "{:#?}", s.notes);
}

#[test]
fn a_target_that_cannot_be_measured_says_why() {
    let stub = Stub::start(Options { api_key: Some("sekrit"), ..Options::default() });
    let no_key = decode::run(&args(&stub.url, &["--suite", "decode", "--passes", "1"]), None, 0.0, "decode", &mut Room::new()).unwrap_err();
    assert_eq!(no_key.code, USAGE, "{}", no_key.message);
    assert!(no_key.message.contains("HTTP 401"), "{}", no_key.message);
    let keyed = ["--suite", "decode", "--passes", "1", "--max-tokens", "4", "--api-key", "sekrit"];
    assert!(decode::run(&args(&stub.url, &keyed), None, 0.0, "decode", &mut Room::new()).is_ok());
    let mut other = keyed.to_vec();
    other.extend(["--model", "other-model"]);
    assert!(decode::run(&args(&stub.url, &other), None, 0.0, "decode", &mut Room::new()).unwrap().headline.contains("(model other-model)"));
    let mut unknown = keyed.to_vec();
    unknown.extend(["--model", "nope"]);
    let e = decode::run(&args(&stub.url, &unknown), None, 0.0, "decode", &mut Room::new()).unwrap_err();
    assert_eq!(e.code, USAGE);
    assert!(e.message.contains("--model nope") && e.message.contains("stub-model"), "{}", e.message);
    // Nobody listening.
    let e = decode::run(&args("http://127.0.0.1:1", &["--suite", "decode"]), None, 0.0, "decode", &mut Room::new()).unwrap_err();
    assert_eq!(e.code, IO, "{}", e.message);
    assert_eq!(decode::run(&args("https://example.invalid", &["--suite", "decode"]), None, 0.0, "decode", &mut Room::new()).unwrap_err().code, USAGE);
    // A stream without [DONE] is not a measurement.
    let cut = Stub::start(Options { fault: Fault::NoDone, ..Options::default() });
    let e = decode::run(&args(&cut.url, &["--suite", "decode", "--passes", "1", "--max-tokens", "4"]), None, 0.0, "decode", &mut Room::new()).unwrap_err();
    assert_eq!(e.code, UNCLASSIFIED);
    assert!(e.message.contains("bench pass 0") && e.message.contains("without [DONE]"), "{}", e.message);
    let broken = Stub::start(Options { fault: Fault::Broken, ..Options::default() });
    let e = prefill::run(&args(&broken.url, &["--suite", "prefill", "--prefill-tokens", "64"]), &mut Room::new()).unwrap_err();
    assert!(e.message.contains("prefill probe 64") && e.message.contains("HTTP 500"), "{}", e.message);
}
