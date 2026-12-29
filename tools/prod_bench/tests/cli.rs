//! End-to-end tests of the `prod-bench` binary against the mock server: CPU only, no model, no GPU,
//! no network beyond 127.0.0.1. The mock runs in this process (so that the tests can read what it
//! received) or, for `mock-serve`, as a child process killed through its handle.
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::Path;
use std::process::{Child, Command, Output, Stdio};

use prod_bench::gsm8k::{self, INSTRUCTION};
use prod_bench::k::K;
use prod_bench::mock::{Flavor, MockConfig, MockServer};
use prod_bench::prompts;
use prod_bench::report::{self, Control, GATE_ARCH, GATE_RECIPE};
use prod_bench::stats::mcnemar_exact;
use serde_json::{json, Value};

const BIN: &str = env!("CARGO_BIN_EXE_prod-bench");

/// The binary with no target or key leaking in from the caller's environment.
fn command() -> Command {
    let mut c = Command::new(BIN);
    for v in ["PROD_BENCH_URL", "PROD_BENCH_API_KEY", "PROD_BENCH_MOCK_API_KEY"] {
        c.env_remove(v);
    }
    c
}

fn run(args: &[&str]) -> Output {
    command().args(args).output().expect("prod-bench runs")
}

fn code(o: &Output) -> i32 {
    o.status.code().unwrap_or(-1)
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn path(p: &Path) -> &str {
    p.to_str().expect("a UTF-8 temp path")
}

fn read_json(p: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))).expect("JSON")
}

/// A mock fast enough for tests: 3 ms to the first token, 1 ms a chunk. It says it runs the model
/// the gates are defined on.
fn quick() -> MockConfig {
    MockConfig { arch: GATE_ARCH.into(), recipe: GATE_RECIPE.into(), first_token_ms: 3, chunk_ms: 1, ..MockConfig::default() }
}

fn values(v: &Value) -> Vec<f64> {
    v.as_array().expect("an array").iter().map(|x| x.as_f64().expect("a number")).collect()
}

/// How many a list holds.
fn list(v: &Value) -> usize {
    v.as_array().expect("an array").len()
}

/// `question`/`gold` rows whose question ends with the number the mock answers: correct where
/// `right[i]`, otherwise the gold is one more than the answer.
fn dataset(dir: &Path, right: &[bool]) -> std::path::PathBuf {
    let rows: Vec<String> = right
        .iter()
        .enumerate()
        .map(|(i, &ok)| {
            let answer = 10 + i as u64;
            json!({"idx": i, "question": format!("Item {i}: how many? The count is {answer}"), "gold": (answer + u64::from(!ok)).to_string()}).to_string()
        })
        .collect();
    let p = dir.join("gsm8k-test.jsonl");
    std::fs::write(&p, rows.join("\n") + "\n").unwrap();
    p
}

/// Rows in the baseline harness's schema, right on `right[i]`.
fn baseline(dir: &Path, gold_of: &Path, right: &[bool]) -> std::path::PathBuf {
    let gold: Vec<String> =
        std::fs::read_to_string(gold_of).unwrap().lines().map(|l| serde_json::from_str::<Value>(l).unwrap()["gold"].as_str().unwrap().to_string()).collect();
    let rows: Vec<String> = right
        .iter()
        .enumerate()
        .map(|(i, &ok)| {
            json!({"idx": i, "gold": gold[i], "pred": if ok { gold[i].clone() } else { "0".into() }, "correct": ok, "method": "hash", "finish_reason": "stop"})
                .to_string()
        })
        .collect();
    let p = dir.join("baseline-gsm.jsonl");
    std::fs::write(&p, rows.join("\n") + "\n").unwrap();
    p
}

#[test]
fn decode_follows_the_protocol_at_c1_and_c4() {
    // Chunks of 3 tokens: the first token, then 1 + 2 accepted drafts, as K = 2 MTP sends them.
    let m = MockServer::start(MockConfig { tokens_per_chunk: 3, first_token_ms: 20, ..quick() }, 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let (out, md) = (dir.path().join("decode.json"), dir.path().join("decode.md"));
    let o = run(&[
        "decode",
        "--url",
        &m.url(),
        "--concurrency",
        "1,4",
        "--warm-passes",
        "2",
        "--seeds",
        "42,43",
        "--max-tokens",
        "32",
        "--out",
        path(&out),
        "--out-md",
        path(&md),
    ]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let e = read_json(&out);
    assert_eq!((e["tool"].as_str(), e["kind"].as_str()), (Some("prod-bench"), Some("decode")));
    assert_eq!((e["target"]["server"].as_str(), e["target"]["mtp_k"].as_u64()), (Some("sparkplug"), Some(2)));
    assert_eq!(e["config"]["prompt_blake3_16"].as_str(), Some(prompts::fingerprint(&prompts::bench_prompt()).as_str()));
    let settings = e["results"]["settings"].as_array().unwrap();
    assert_eq!(settings.iter().map(|s| s["key"].as_str().unwrap()).collect::<Vec<_>>(), ["c1_t0", "c4_t0"]);
    for s in settings {
        let sum = &s["summary"];
        assert_eq!(sum["warm_passes"], 2);
        let c = &sum["conformance"];
        assert_eq!(c["ok"], true, "{c}");
        assert_eq!(c["prompt_tokens"], json!([prompts::BENCH_PROMPT_TOKENS]));
        assert!(c["min_cached_ratio"].as_f64().unwrap() > 0.99, "the warm-up pass cached the prompt: {c}");
        let decode = values(&sum["decode_tok_s"]["values"]);
        assert_eq!(decode.len(), 2);
        assert!(decode.iter().all(|v| *v > 0.0), "{decode:?}");
        for k in ["ttft_ms", "itl_ms", "tpot_ms"] {
            for q in ["p50", "p95", "p99"] {
                assert!(sum[k][q].as_f64().is_some(), "{k} {q}: {sum}");
            }
        }
        let drafts = sum["drafts_per_step"].as_f64().unwrap();
        if s["concurrency"] == 1 {
            // 32 tokens in 12 chunks; 20 of 22 drafts accepted (the last chunk carries one token).
            assert!(sum["tokens_per_chunk"].as_f64().unwrap() > 2.5, "{sum}");
            assert!((sum["acceptance"].as_f64().unwrap() - 20.0 / 22.0).abs() < 1e-9, "{sum}");
            assert_eq!(drafts, 2.0, "the K that ran, from the server's counters");
        } else {
            assert!((1.0..1.5).contains(&drafts), "one draft a stream, and two once some have ended: {drafts}");
        }
        assert_eq!(sum["modes"], json!(["speculative"]));
        assert_eq!(s["passes"].as_array().unwrap().len(), 3, "one warm-up pass and two warm passes");
        for p in s["passes"].as_array().unwrap() {
            for st in p["streams"].as_array().unwrap() {
                assert_eq!((st["completion_tokens"].as_u64(), st["finish_reason"].as_str()), (Some(32), Some("length")));
            }
        }
    }
    let bodies = m.bodies();
    assert_eq!(bodies.len(), 3 * (1 + 4));
    let bench = prompts::bench_prompt();
    for b in &bodies {
        assert_eq!(b["model"], "mock-model");
        assert_eq!(b["messages"][0]["content"].as_str(), Some(bench.as_str()));
        assert_eq!((b["stream"].as_bool(), b["stream_options"]["include_usage"].as_bool(), b["ignore_eos"].as_bool()), (Some(true), Some(true), Some(true)));
        assert_eq!((b["max_tokens"].as_u64(), b["temperature"].as_f64()), (Some(32), Some(0.0)));
    }
    let seeds: Vec<u64> = bodies.iter().map(|b| b["seed"].as_u64().unwrap()).collect();
    assert_eq!(seeds, [vec![42; 10], vec![43; 5]].concat(), "the warm-up and warm pass 1 send seed 42, warm pass 2 seed 43");
    assert_eq!(m.max_in_flight(), 4, "the c4 passes ran 4 streams at once");
    let text = std::fs::read_to_string(&md).unwrap();
    assert!(text.contains("## Decode — protocol of the baseline study (vLLM fork at commit f3884eb)") && text.contains("c4_t0"), "{text}");
    assert!(stdout(&o).contains("c1_t0"));
}

#[test]
fn the_full_protocol_judges_g_d1() {
    let m = MockServer::start(quick(), 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("decode.json");
    let o = run(&["decode", "--url", &m.url(), "--concurrency", "1", "--out", path(&out), "--gate"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let e = read_json(&out);
    assert_eq!(e["config"]["warm_passes"], 5);
    assert_eq!(e["config"]["max_tokens"], 256);
    let g = &e["gates"][0];
    assert_eq!((g["id"].as_str(), g["verdict"].as_str()), (Some("G-D1"), Some("pass")), "{g}");
    assert!(stderr(&o).contains("G-D1 pass"), "{}", stderr(&o));
    let seeds: Vec<u64> = m.bodies().iter().map(|b| b["seed"].as_u64().unwrap()).collect();
    assert_eq!(seeds, [42, 42, 43, 44, 45, 46]);
}

#[test]
fn a_decode_gate_is_not_judged_on_another_model_k_mode_or_sampling() {
    let g_d1 = |cfg: MockConfig, more: &[&str]| {
        let m = MockServer::start(cfg, 0).unwrap();
        let o = run(&[&["decode", "--url", &m.url(), "--concurrency", "1", "--gate"], more].concat());
        (code(&o), stderr(&o))
    };
    std::thread::scope(|s| {
        let runs = [
            (MockConfig { arch: "mock".into(), ..quick() }, vec![], "the server runs mock / w25-int4-mxfp8"),
            (MockConfig { mtp_k: K::Fixed(0), ..quick() }, vec![], "the server ran K = 0"),
            (MockConfig { lossy: true, ..quick() }, vec![], "in mode lossy, not speculative"),
            (quick(), vec!["--no-metrics"], "/metrics was not read"),
            (quick(), vec!["--extra-body", r#"{"stop": ["x"]}"#], "--extra-body changes the requests"),
            (quick(), vec!["--seeds", "1,2,3,4,5"], "seeds [1,2,3,4,5]"),
        ];
        for (cfg, more, reason) in runs {
            s.spawn(move || {
                let (code, err) = g_d1(cfg, &more);
                assert_eq!(code, 4, "{more:?}: {err}");
                assert!(err.contains("G-D1 not judged") && err.contains(reason), "{more:?}: {err}");
            });
        }
    });
}

#[test]
fn a_server_that_stops_early_is_flagged_and_not_judged() {
    let m = MockServer::start(MockConfig { honor_ignore_eos: false, natural_tokens: 20, ..quick() }, 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("decode.json");
    let o = run(&["decode", "--url", &m.url(), "--concurrency", "1", "--out", path(&out), "--gate"]);
    assert_eq!(code(&o), 4, "a gate that cannot be judged exits 4: {}", stderr(&o));
    let e = read_json(&out);
    let c = &e["results"]["settings"][0]["summary"]["conformance"];
    assert_eq!((c["ok"].as_bool(), c["exact_tokens"].as_bool()), (Some(false), Some(false)), "{c}");
    assert!(c["notes"][0].as_str().unwrap().contains("ignored ignore_eos"), "{c}");
    let g = &e["gates"][0];
    assert_eq!((g["id"].as_str(), g["verdict"].as_str()), (Some("G-D1"), Some("not judged")), "{g}");
    assert!(g["reason"].as_str().unwrap().contains("did not follow the protocol"), "{g}");
}

#[test]
fn vllm_dialect_suite_prompts_and_extra_fields() {
    let m = MockServer::start(MockConfig { flavor: Flavor::Vllm, tokens_per_chunk: 2, ..quick() }, 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("decode.json");
    let o = run(&[
        "decode",
        "--url",
        &m.url(),
        "--concurrency",
        "2",
        "--warm-passes",
        "1",
        "--seeds",
        "7",
        "--max-tokens",
        "16",
        "--prompts",
        "suite",
        "--no-ignore-eos",
        "--extra-body",
        r#"{"min_tokens": 16, "top_k": 1}"#,
        "--out",
        path(&out),
        "--gate",
    ]);
    assert_eq!(code(&o), 4, "without a c1 setting no gate applies, and --gate says so: {}", stderr(&o));
    assert!(stderr(&o).contains("no gate applies"), "{}", stderr(&o));
    let e = read_json(&out);
    assert_eq!(e["gates"], json!([]));
    assert_eq!(e["target"]["server"], "vllm");
    assert!(e["target"]["mtp_k"].is_null());
    let sum = &e["results"]["settings"][0]["summary"];
    assert_eq!(sum["conformance"]["ok"], true, "{sum}");
    assert!(sum["conformance"]["min_cached_ratio"].is_null(), "vLLM reports no cached tokens here: {sum}");
    assert_eq!((&sum["conformance"]["prompt_tokens_ok"], &sum["conformance"]["prompt_tokens"]), (&json!(true), &json!([4973, 5295])));
    // 16 tokens: 1, then 7 chunks of 2 and one of 1; vLLM's counters sum both draft positions.
    assert!((sum["acceptance"].as_f64().unwrap() - 7.0 / 16.0).abs() < 1e-9, "{sum}");
    assert_eq!((sum["drafts_per_step"].as_f64(), &sum["modes"]), (Some(2.0), &json!([])), "vLLM says which K it runs in its counters only");
    let bodies = m.bodies();
    for b in &bodies {
        assert!(b.get("ignore_eos").is_none(), "{b}");
        assert_eq!((b["min_tokens"].as_u64(), b["top_k"].as_u64(), b["seed"].as_u64()), (Some(16), Some(1), Some(7)));
    }
    let sent: Vec<&str> = bodies.iter().map(|b| b["messages"][0]["content"].as_str().unwrap()).collect();
    let (p0, p1) = (prompts::suite_prompt(0), prompts::suite_prompt(1));
    assert_eq!(sent[..4], [&p0, &p0, &p1, &p1], "each prompt alone, twice");
    assert_eq!(sent.len(), 4 + 2 * 2);
    for pass in sent[4..].chunks(2) {
        assert!(pass.contains(&p0.as_str()) && pass.contains(&p1.as_str()), "stream i sends suite prompt i");
    }
}

#[test]
fn a_batch_gives_each_stream_its_own_prompt_and_expects_its_own_text() {
    let batch = |cfg: MockConfig, more: &[&str]| {
        let m = MockServer::start(MockConfig { tokens_per_chunk: 3, ..cfg }, 0).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("batch.json");
        let o = run(&[&["decode", "--url", &m.url(), "--prompts", "suite", "--out", path(&out), "--gate"], more].concat());
        let verdicts: Vec<(String, String)> = read_json(&out)["gates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|g| (g["id"].as_str().unwrap().to_string(), g["verdict"].as_str().unwrap().to_string()))
            .collect();
        (code(&o), verdicts, read_json(&out), stderr(&o), m.max_in_flight())
    };
    let sixteen = || MockConfig { max_concurrency: 16, ..quick() };
    let is = |verdicts: &[(String, String)], want: &[(&str, &str)]| {
        assert_eq!(verdicts.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect::<Vec<_>>(), want);
    };
    std::thread::scope(|s| {
        s.spawn(|| {
            let (code, verdicts, e, err, at_once) = batch(sixteen(), &[]);
            assert_eq!((code, at_once), (0, 16), "{err}");
            is(&verdicts, &[("G-B4", "pass"), ("G-B8", "pass"), ("G-B16", "pass"), ("G-I1", "pass")]);
            let keys: Vec<&str> = e["results"]["settings"].as_array().unwrap().iter().map(|s| s["key"].as_str().unwrap()).collect();
            assert_eq!(keys, ["c4_t0_suite", "c8_t0_suite", "c16_t0_suite"], "the batches the gates are defined on, by default");
            assert_eq!(e["results"]["solo"].as_array().unwrap().len(), 16);
            assert_eq!(e["results"]["settings"][2]["prompts_blake3_16"], json!(prompts::SUITE_BLAKE3_16));
            assert_eq!(e["results"]["settings"][2]["summary"]["as_solo"], json!({"streams": 6 * 16, "differing": 0, "first": null}));
        });
        s.spawn(|| {
            let (code, verdicts, e, err, _) = batch(MockConfig { mixes_streams: true, ..sixteen() }, &[]);
            assert_eq!(code, 8, "a batch that is fast and wrong: {err}");
            is(&verdicts, &[("G-B4", "pass"), ("G-B8", "pass"), ("G-B16", "pass"), ("G-I1", "fail")]);
            assert!(e["gates"][3]["reason"].as_str().unwrap().starts_with("c4 pass 0 stream "), "{}", e["gates"][3]);
        });
        s.spawn(|| {
            let (code, verdicts, _, err, _) = batch(quick(), &["--concurrency", "8,16"]);
            assert_eq!(code, 4, "{err}");
            is(&verdicts, &[("G-B8", "pass"), ("G-B16", "not judged"), ("G-I1", "not judged")]);
            assert!(err.contains("the server runs at most 8 sequences at once, not 16"), "{err}");
        });
    });
}

/// The arguments of a decode run too short for any gate, before `more`.
fn short<'a>(url: &'a str, more: &[&'a str]) -> Vec<&'a str> {
    [&["decode", "--url", url, "--concurrency", "1", "--warm-passes", "1", "--seeds", "42", "--max-tokens", "9"], more].concat()
}

fn keys(e: &Value) -> Vec<&str> {
    e["results"]["settings"].as_array().unwrap().iter().map(|s| s["key"].as_str().unwrap()).collect()
}

#[test]
fn every_setting_runs_at_each_k_asked_for() {
    let m = MockServer::start(MockConfig { tokens_per_chunk: 3, ..quick() }, 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("k.json");
    let o = run(&short(&m.url(), &["--k", "0,1,2", "--out", path(&out)]));
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let e = read_json(&out);
    assert_eq!((keys(&e), &e["config"]["k"]), (vec!["c1_t0_k0", "c1_t0_k1", "c1_t0_k2"], &json!([0, 1, 2])));
    let ran: Vec<_> =
        e["results"]["settings"].as_array().unwrap().iter().map(|s| (s["summary"]["drafts_per_step"].as_f64(), &s["summary"]["modes"][0])).collect();
    assert_eq!(ran, [(Some(0.0), &json!("lossless_k0")), (Some(1.0), &json!("speculative")), (Some(2.0), &json!("speculative"))]);
    let asked: Vec<_> = m.bodies().iter().map(|b| b["x_mtp_k"].as_u64()).collect();
    assert_eq!(asked, [0, 1, 2, 0, 1, 2].map(Some), "interleaved: every K in the warm-up pass, then every K again");
    assert!(stdout(&o).contains(" · K 0, 1, 2 · "), "{}", stdout(&o));

    // A server that takes the field and does something else is found out by its counters.
    let deaf = MockServer::start(MockConfig { ignores_k: true, ..quick() }, 0).unwrap();
    let args = ["decode", "--url", &deaf.url(), "--concurrency", "1", "--k", "2", "--gate"];
    assert_eq!(code(&run(&args)), 0);
    let deaf = MockServer::start(MockConfig { ignores_k: true, mtp_k: K::Fixed(1), ..quick() }, 0).unwrap();
    let o = run(&["decode", "--url", &deaf.url(), "--concurrency", "1", "--k", "2", "--gate"]);
    assert!(code(&o) == 4 && stderr(&o).contains("the server drafted 1.00 tokens a step, not 2"), "{}", stderr(&o));
}

/// A request at K = 0 writes no KV rows of the drafter. What a sweep asks for at K = 0 before anything else leaves
/// nothing behind, and a server that has drafts go on from such a request's prefix is not measured.
#[test]
fn no_draft_is_measured_on_a_prefix_that_only_k_0_has_computed() {
    let cached = |k: &str| {
        let m = MockServer::start(quick(), 0).unwrap();
        let o = run(&short(&m.url(), &["--prompts", "suite", "--concurrency", "2", "--k", k]));
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        m.bodies().iter().map(|b| b["x_cache"].as_str().map(str::to_string)).collect::<Vec<_>>()
    };
    let bypass = |n: usize, of: usize| (0..of).map(|i| (i < n).then(|| "bypass".to_string())).collect::<Vec<_>>();
    // Two prompts alone, twice each; then two passes at c1 and c2, at each K.
    assert_eq!((cached("0,2"), cached("2,0"), cached("2")), (bypass(4, 16), bypass(0, 16), bypass(0, 10)));

    let m = MockServer::start(MockConfig { resumes_undrafted: true, ..quick() }, 0).unwrap();
    let o = run(&short(&m.url(), &["--k", "0,1,2"]));
    assert!(code(&o) == 1 && stderr(&o).contains("c1_t0_k1 pass 0: 5632 of 5633 prompt tokens came from what a request at K = 0 left"), "{}", stderr(&o));
    assert_eq!(m.requests(), 2, "it ends there");
    // Where the drafts come first, their rows are there.
    let m = MockServer::start(MockConfig { resumes_undrafted: true, ..quick() }, 0).unwrap();
    assert_eq!(code(&run(&short(&m.url(), &["--k", "1,2,0"]))), 0);
}

#[test]
fn the_engines_choice_is_measured_where_there_is_one() {
    let auto = MockServer::start(MockConfig { mtp_k: K::Auto, tokens_per_chunk: 3, ..quick() }, 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("auto.json");
    let o = run(&["decode", "--url", &auto.url(), "--concurrency", "1", "--k", "auto", "--out", path(&out), "--gate"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let e = read_json(&out);
    assert_eq!((keys(&e), &e["target"]["mtp_k"], &e["gates"][0]["verdict"]), (vec!["c1_t0_kauto"], &json!("auto"), &json!("pass")));
    assert!(e["gates"][0]["value"].as_str().unwrap().ends_with("tok/s at K = auto, 2.00 drafts a step"), "{}", e["gates"][0]);
    assert!(auto.bodies().iter().all(|b| b.get("x_mtp_k").is_none()), "a request gets the engine's choice by naming no K");
    // Without --k as well: it is what the server's users get.
    let o = run(&["decode", "--url", &auto.url(), "--concurrency", "1", "--gate"]);
    assert!(code(&o) == 0 && stderr(&o).contains("(mtp_k auto)"), "{}", stderr(&o));

    let (fixed, vllm) = (MockServer::start(quick(), 0).unwrap(), MockServer::start(MockConfig { flavor: Flavor::Vllm, ..quick() }, 0).unwrap());
    for (m, more, why) in [
        (&fixed, vec!["--k", "2,auto"], "this server runs K = 2 when a request names none"),
        (&vllm, vec!["--k", "2"], "only a sparkplug server takes a K from a request"),
        (&auto, vec!["--k", "0", "--extra-body", r#"{"x_mtp_k": 1}"#], "--extra-body names an `x_mtp_k`"),
        (&fixed, vec!["--k", "1,2,1"], "each K once"),
        (&fixed, vec!["--k", "3"], "one of 0 to 2, or auto"),
    ] {
        let before = m.requests();
        let o = run(&short(&m.url(), &more));
        assert!(code(&o) == 2 && stderr(&o).contains(why), "{more:?}: {}", stderr(&o));
        assert_eq!(m.requests(), before, "{more:?} is refused before the first request");
    }
}

#[test]
fn five_kinds_of_text_are_measured_at_c1_and_shown() {
    let m = MockServer::start(quick(), 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("kinds.json");
    let args = ["--warm-passes", "2", "--seeds", "42,43", "--max-tokens", "24", "--k", "0,2", "--out", path(&out)];
    let o = run(&[&["decode", "--url", &m.url(), "--prompts", "kinds"], &args[..]].concat());
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let e = read_json(&out);
    let names = prompts::KINDS.each_ref().map(|k| k.name);
    assert_eq!(keys(&e), [0, 2].iter().flat_map(|k| names.map(|n| format!("c1_t0_{n}_k{k}"))).collect::<Vec<_>>());
    let bodies = m.bodies();
    assert_eq!(bodies.len(), 3 * 10);
    for (b, kind) in bodies.iter().zip(prompts::KINDS.iter().cycle()) {
        assert_eq!((b["messages"][0]["content"].as_str(), b["messages"][1]["content"].as_str()), (Some(kind.prompt()), Some(kind.start)));
        assert_eq!((&b["continue_final_message"], &b["ignore_eos"], &b["max_tokens"]), (&json!(true), &json!(true), &json!(24)));
    }
    for s in e["results"]["settings"].as_array().unwrap() {
        assert_eq!(s["summary"]["conformance"]["ok"], true, "{s}");
        assert!(s["text"].as_str().is_some_and(|t| !t.is_empty()) && s["copied"].is_number() && s["repeated"].is_number(), "{s}");
    }
    let md = stdout(&o);
    assert!(md.contains("## Decode — five kinds of text, one stream") && md.contains("What was written, in the last pass:"), "{md}");
    assert!(md.contains("Aimed for on a whole-file edit, and not a gate: 200 tok/s incl. TTFT."), "{md}");
    for (more, why) in [(["--concurrency", "1,4"], "at c1 only"), (["--prompt-file", "Cargo.toml"], "--prompt-file goes with --prompts same")] {
        let o = run(&["decode", "--url", "http://127.0.0.1:9", "--prompts", "kinds", more[0], more[1]]);
        assert!(code(&o) == 2 && stderr(&o).contains(why), "{more:?}: {}", stderr(&o));
    }
}

#[test]
fn matrix_coverage_empty_reference_reports_both_default_plans_without_a_target() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("matrix.json");
    let bundled = include_str!("../matrix.json");
    std::fs::write(&file, bundled).unwrap();
    let direct = run(&["matrix-coverage"]);
    assert_eq!(code(&direct), 0, "{}", stderr(&direct));
    let loaded = run(&["matrix-coverage", "--reference", path(&file)]);
    assert_eq!(code(&loaded), 0, "{}", stderr(&loaded));
    assert_eq!(stdout(&direct), stdout(&loaded));

    let empty = json!({"tool": "prod-bench", "kind": "decode", "config": {"prompts": "suite"}, "results": {"settings": []}});
    std::fs::write(&file, empty.to_string()).unwrap();
    let o = run(&["matrix-coverage", "--reference", path(&file)]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let e: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(e["target_capabilities"], "unknown");
    for (i, assumption, columns, requests) in [(0, "fixed", "0,1,2", 590), (1, "fixed_and_auto", "0,1,2,auto", 776)] {
        let p = &e["plans"][i];
        let expected = columns
            .split(',')
            .flat_map(|k| [1, 2, 4, 8, 16].map(move |c| json!({"key": format!("c{c}_t0_suite_k{k}"), "status": "missing"})))
            .collect::<Vec<_>>();
        assert_eq!(p["assumption"], assumption);
        assert_eq!(p["settings"], json!(expected));
        assert_eq!(p["first_sweep_requests"], requests);
        assert_eq!(p["first_sweep_solo_requests"], 32);
    }
    let auto = run(&["matrix-coverage", "--reference", path(&file), "--k", "auto"]);
    assert_eq!(code(&auto), 0, "{}", stderr(&auto));
    let e: Value = serde_json::from_slice(&auto.stdout).unwrap();
    assert_eq!(e["target_capabilities"], "unknown");
    let plans = e["plans"].as_array().unwrap();
    assert_eq!(plans.len(), 1);
    assert_eq!(plans[0]["settings"].as_array().unwrap().len(), 5);
    assert_eq!(plans[0]["settings"][4]["key"], "c16_t0_suite_kauto");
    assert_eq!(plans[0]["first_sweep_requests"], 218);
    assert_eq!(read_json(&file), empty);
}

#[test]
fn matrix_coverage_distinguishes_partial_duplicate_and_incompatible_references() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("matrix.json");
    let cell = |c: usize| {
        json!({
            "key": format!("c{c}_t0_suite_k2"), "concurrency": c, "temperature": 0.0, "k": 2,
            "prompts_blake3_16": &prompts::SUITE_BLAKE3_16[..c], "summary": {
                "warm_passes": 2, "as_solo": {"streams": 3*c, "differing": 0},
                "conformance": {"ok": true},
                "decode_tok_s": {"values": [100.0, 101.0]},
                "tok_s_incl_ttft": {"values": [98.0, 99.0]},
            },
        })
    };
    let reference = |settings: Vec<Value>| {
        json!({
            "tool": "prod-bench", "kind": "decode",
            "target": {"server": "sparkplug", "x_sparkplug": {"arch": "nemochonk_nano", "recipe": "mxfp4"}},
            "config": {"prompts": "suite", "max_tokens": 256, "ignore_eos": true, "warmup_passes": 1},
            "results": {"settings": settings},
        })
    };
    let inspect = |r: &Value, rows: &str, extra: &[&str]| {
        std::fs::write(&file, r.to_string()).unwrap();
        let flags = ["matrix-coverage", "--reference", path(&file), "--concurrency", rows, "--k", "2"];
        let o = run(&[&flags[..], extra].concat());
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        assert_eq!(&read_json(&file), r);
        let e: Value = serde_json::from_slice(&o.stdout).unwrap();
        assert_eq!(e["target_capabilities"], "unknown");
        e["plans"][0].clone()
    };
    let (one, two) = (cell(1), cell(2));
    let both = reference(vec![one.clone(), two.clone()]);
    let p = inspect(&both, "1,2", &[]);
    let rows = |p: &Value| p["settings"].as_array().unwrap().iter().map(|s| s["status"].clone()).collect::<Vec<_>>();
    assert_eq!(rows(&p), [json!("covered"), json!("covered")]);
    assert_eq!(p["first_sweep_requests"], 22);
    assert_eq!(p["first_sweep_solo_requests"], 4);
    let partial = inspect(&reference(vec![one.clone()]), "1,2", &[]);
    assert_eq!(partial["settings"][1], json!({"key": "c2_t0_suite_k2", "status": "missing"}));
    assert_eq!(partial["first_sweep_requests"], 22, "a gap never shrinks the sweep");
    let duplicate = reference(vec![one.clone(), two.clone(), two.clone()]);
    assert_eq!(inspect(&duplicate, "1,2", &[])["settings"][1]["why"], "duplicate reference key");
    let mut unrelated = duplicate.clone();
    unrelated["results"]["again"] = json!([two]);
    let subset = inspect(&unrelated, "1", &[]);
    assert_eq!(rows(&subset), [json!("covered")]);
    assert_eq!(subset["reference_only_keys"], json!([]));
    assert_eq!(subset["first_sweep_requests"], 6);
    assert_eq!(subset["first_sweep_solo_requests"], 0);

    let mut wrong_prompt = both.clone();
    wrong_prompt["results"]["settings"][1]["prompts_blake3_16"][1] = json!("0123456789abcdef");
    let p = inspect(&wrong_prompt, "1,2", &[]);
    assert_eq!(rows(&p), [json!("covered"), json!("unknown")]);
    assert_eq!(p["settings"][1]["why"], "prompt fingerprints differ or are incomplete");
    let p = inspect(&both, "1,2", &["--max-tokens", "16"]);
    assert_eq!(rows(&p), [json!("unknown"), json!("unknown")]);
    assert_eq!(p["settings"][1]["why"], "decode request settings differ or are incomplete");
    let p = inspect(&both, "1", &["--warm-passes", "1"]);
    assert_eq!(p["settings"][0]["why"], "rate comparison needs at least two passes on each side");
    let mut legacy = both.clone();
    legacy["config"]["prompt_blake3_16"] = json!(prompts::SUITE_BLAKE3_16[0]);
    for cell in legacy["results"]["settings"].as_array_mut().unwrap() {
        cell["prompts_blake3_16"] = Value::Null;
    }
    assert_eq!(rows(&inspect(&legacy, "1,2", &[])), [json!("covered"), json!("unknown")]);
    let mut unkeyed = both.clone();
    unkeyed["results"]["settings"] = Value::Null;
    assert_eq!(rows(&inspect(&unkeyed, "1,2", &[])), [json!("unknown"), json!("unknown")]);
}

#[test]
fn matrix_coverage_does_not_call_incomplete_reference_evidence_covered() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("matrix.json");
    let good = json!({
        "tool": "prod-bench", "kind": "decode",
        "target": {"server": "sparkplug", "x_sparkplug": {"arch": "nemochonk_nano", "recipe": "mxfp4"}},
        "config": {"prompts": "suite", "max_tokens": 256, "ignore_eos": true, "warmup_passes": 1},
        "results": {"settings": [{
            "key": "c2_t0_suite_k2", "concurrency": 2, "temperature": 0.0, "k": 2,
            "prompts_blake3_16": &prompts::SUITE_BLAKE3_16[..2],
            "summary": {
                "warm_passes": 2, "conformance": {"ok": true},
                "decode_tok_s": {"values": [100.0, 101.0]}, "tok_s_incl_ttft": {"values": [98.0, 99.0]},
                "as_solo": {"streams": 6, "differing": 0},
            }
        }]},
    });
    let inspect = |r: &Value| {
        std::fs::write(&file, r.to_string()).unwrap();
        let o = run(&["matrix-coverage", "--reference", path(&file), "--concurrency", "2", "--k", "2"]);
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        assert_eq!(&read_json(&file), r);
        let e: Value = serde_json::from_slice(&o.stdout).unwrap();
        e["plans"][0]["settings"][0]["status"].clone()
    };
    assert_eq!(inspect(&good), "covered");
    type Change = fn(&mut Value);
    let cases: [(&str, Change); 4] = [
        ("missing reference identity", |r| r["target"] = Value::Null),
        ("invalid rate", |r| r["results"]["settings"][0]["summary"]["decode_tok_s"]["values"] = json!([100.0, 0.0, -1.0])),
        ("malformed extra body", |r| r["config"]["extra_body"] = json!([])),
        ("missing solo evidence", |r| r["results"]["settings"][0]["summary"]["as_solo"] = Value::Null),
    ];
    for (name, change) in cases {
        let mut r = good.clone();
        change(&mut r);
        assert_eq!(inspect(&r), "unknown", "{name}");
    }
}

#[test]
fn matrix_coverage_has_no_recording_or_connection_flags() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("kept.json");
    std::fs::write(&file, "existing reference").unwrap();
    for flags in [["--write-reference", path(&file)], ["--out", path(&file)], ["--out-md", path(&file)], ["--url", "not-a-server"]] {
        let o = run(&["matrix-coverage", flags[0], flags[1]]);
        assert_eq!(code(&o), 2, "{}", stderr(&o));
    }
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "existing reference");
}

#[test]
fn matrix_output_rejects_all_five_incompatible_roles_before_connect() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("kept.json");
    let old = r#"{"tool":"prod-bench","kind":"decode","config":{"prompts":"suite"},"results":{"settings":[]}}"#;
    std::fs::write(&file, old).unwrap();
    for (first, second) in
        [("--out", "--out-md"), ("--out", "--reference"), ("--out", "--write-reference"), ("--out-md", "--reference"), ("--out-md", "--write-reference")]
    {
        // Even connect's URL parser would emit a different error. Neither outcome uses a socket.
        let o = run(&["matrix", "--url", "https://offline.invalid", first, path(&file), second, path(&file)]);
        let err = stderr(&o);
        assert_eq!(code(&o), 2, "{err}");
        let (report, other) = if second == "--out-md" { (second, first) } else { (first, second) };
        assert!(err.contains(&format!("{report} {}: same file as {other}", file.display())), "{err}");
        assert!(o.stdout.is_empty());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), old);
    }
}

#[test]
fn matrix_output_normalizes_future_names_and_allows_reference_refresh() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir(root.join("sub")).unwrap();
    let fresh = root.join("new/deep/run.json");
    let o = command()
        .current_dir(root)
        .args(["matrix", "--url", "https://offline.invalid", "--out", path(&fresh), "--out-md", "./sub/../new/deep/run.json"])
        .output()
        .unwrap();
    assert_eq!(code(&o), 2, "{}", stderr(&o));
    assert!(stderr(&o).contains("same file as --out"), "{}", stderr(&o));
    assert!(!root.join("new").exists());
    let file = root.join("kept.json");
    let old = r#"{"tool":"prod-bench","kind":"decode","config":{"prompts":"suite"},"results":{"settings":[]}}"#;
    std::fs::write(&file, old).unwrap();
    let o = run(&["matrix", "--url", "https://offline.invalid", "--reference", path(&file), "--write-reference", path(&file), "--out", path(&fresh)]);
    assert_eq!(code(&o), 2, "{}", stderr(&o));
    assert!(stderr(&o).contains("only http:// is spoken here"), "{}", stderr(&o));
    assert_eq!(std::fs::read_to_string(file).unwrap(), old);
    assert!(!root.join("new").exists());
}

#[cfg(unix)]
#[test]
fn matrix_output_rejects_hardlinks_symlinks_and_aliased_missing_names() {
    use std::os::unix::fs::symlink;

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir_all(root.join("target/sub")).unwrap();
    let file = root.join("target/kept.json");
    let hard = root.join("hard.json");
    let link = root.join("link.json");
    let parent = root.join("parent");
    let dangling = root.join("dangling.json");
    let fresh = root.join("target/new/deep/run.json");
    let old = b"previous reference";
    std::fs::write(&file, old).unwrap();
    std::fs::hard_link(&file, &hard).unwrap();
    symlink("target/kept.json", &link).unwrap();
    symlink("target/sub", &parent).unwrap();
    symlink("target/new/deep/run.json", &dangling).unwrap();
    for (report, reference) in
        [(&hard, &file), (&link, &file), (&parent.join("../kept.json"), &file), (&parent.join("../new/deep/run.json"), &fresh), (&dangling, &fresh)]
    {
        let o = run(&["matrix", "--url", "https://offline.invalid", "--out", path(report), "--write-reference", path(reference)]);
        assert_eq!(code(&o), 2, "{}", stderr(&o));
        assert!(stderr(&o).contains("same file as --write-reference"), "{}", stderr(&o));
        assert!(o.stdout.is_empty());
        assert_eq!(std::fs::read(&file).unwrap().as_slice(), old);
        assert!(!root.join("target/new").exists());
    }
}

#[test]
fn the_matrix_is_held_against_a_reference_and_its_exit_code_says_what_got_worse() {
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str| dir.path().join(name);
    let mock = |cfg: MockConfig| MockServer::start(MockConfig { max_concurrency: 16, tokens_per_chunk: 3, ..cfg }, 0).unwrap();
    let matrix = |m: &MockServer, more: &[&str]| {
        let before = m.requests();
        let o = run(&[&["matrix", "--url", &m.url()], more].concat());
        (code(&o), stdout(&o), stderr(&o), m.requests() - before)
    };
    // Far enough apart that no noise of this machine turns one into the other. A server for each user:
    // the counters of one that runs two sweeps at once belong to neither.
    let fast = || mock(MockConfig { chunk_ms: 0, ..quick() });
    let slow = || mock(MockConfig { chunk_ms: 2, first_token_ms: 30, ..quick() });
    let (quick_ref, slow_ref, empty, all) = (file("quick.json"), file("slow.json"), file("empty.json"), file("all.json"));
    std::fs::write(&empty, r#"{"tool": "prod-bench", "kind": "decode", "config": {"prompts": "suite"}, "results": {"settings": []}}"#).unwrap();
    let some = ["--concurrency", "1,2", "--k", "2"];
    std::thread::scope(|s| {
        s.spawn(|| {
            // The first run of all: nothing to hold it against, until it is kept.
            let (code, md, err, _) = matrix(&fast(), &["--reference", path(&empty), "--out", path(&all)]);
            assert_eq!(code, 4, "{err}");
            let e = read_json(&all);
            let ks = |c: u64| (0..3).map(move |k| format!("c{c}_t0_suite_k{k}"));
            assert_eq!(keys(&e).into_iter().map(String::from).collect::<std::collections::BTreeSet<_>>(), [1, 2, 4, 8, 16].into_iter().flat_map(ks).collect());
            assert!(md.contains("| streams | K = 0 | K = 1 | K = 2 |") && md.contains("**No reference** for c1_t0_suite_k0, "), "{md}");
            assert!(md.contains("Drafts a step the engine made at K = 2: 1.") && md.contains(" at c16.\n"), "a batch gets one draft a stream: {md}");
            assert!(err.contains("G-I1") || md.contains("| G-I1 |"), "the gates of a batch are shown with it: {md}");
        });
        s.spawn(|| {
            let kept = matrix(&fast(), &[&some[..], &["--reference", path(&empty), "--write-reference", path(&quick_ref)]].concat());
            assert_eq!(kept.0, 0, "{}", kept.2);
            // Slower: measured once more, and slower again.
            let out = file("slower.json");
            let refresh = file("refresh.json");
            let report = file("slower.md");
            let save = ["--reference", path(&quick_ref), "--out", path(&out), "--out-md", path(&report), "--write-reference", path(&refresh)];
            let (code, md, err, requests) = matrix(&slow(), &[&some[..], &save[..]].concat());
            assert_eq!(code, 8, "{err}");
            let (faster, _, reason, _) = matrix(&fast(), &[&some[..], &["--reference", path(&refresh)]].concat());
            assert_eq!(faster, 0, "{reason}");
            assert_eq!(requests, 2 * 2 + 2 * 6 * 3, "two prompts alone, then two measurements of 3 streams a pass");
            assert!(err.contains("slower than the reference, so measured once more: c1_t0_suite_k2, c2_t0_suite_k2"), "{err}");
            assert!(md.contains("### Worse") && md.contains("measured once more: "), "{md}");
            let e = read_json(&out);
            assert_eq!(e["results"]["again"].as_array().unwrap().len(), 2, "both measurements are kept");
            assert_eq!(md.trim_end(), std::fs::read_to_string(file("slower.md")).unwrap().trim_end());
            // `diff` finds the same in the files.
            assert_eq!(self::code(&run(&["diff", "--gate", "--before", path(&quick_ref), "--after", path(&out)])), 8);
        });
        s.spawn(|| {
            let fast = fast();
            let kept = matrix(&slow(), &["--concurrency", "1", "--k", "2", "--reference", path(&empty), "--write-reference", path(&slow_ref)]);
            assert_eq!(kept.0, 0, "{}", kept.2);
            let (code, md, err, requests) = matrix(&fast, &["--concurrency", "1", "--k", "2", "--reference", path(&slow_ref)]);
            assert_eq!((code, requests), (0, 6), "faster is not worse, and is not measured again: {err}");
            assert!(md.contains("### Better") && !md.contains("### Worse"), "{md}");
            // Off the protocol nothing is compared, and nothing is kept.
            let (code, _, err, _) = matrix(&fast, &["--concurrency", "1", "--k", "2", "--max-tokens", "16", "--reference", path(&slow_ref)]);
            assert_eq!(code, 4, "{err}");
            // What cannot become a reference is refused before the first request, not after a quarter of an hour.
            let keep = ["--concurrency", "2", "--k", "2", "--reference", path(&empty), "--write-reference", path(&file("no.json"))].map(String::from);
            let keep: Vec<&str> = keep.iter().map(String::as_str).collect();
            let (code, _, err, requests) = matrix(&fast, &[&keep[..], &["--max-tokens", "16"]].concat());
            assert_eq!((code, requests), (2, 0), "{err}");
            assert!(err.contains("this run cannot become a reference: this run: 1 warm-up and 5 warm passes, max_tokens 16"), "{err}");
            // A wrong text shows only when it is there.
            let (code, _, err, _) = matrix(&mock(MockConfig { chunk_ms: 0, mixes_streams: true, ..quick() }), &keep);
            assert!(code == 4 && err.contains("no.json not written, this run is no reference: ") && !file("no.json").exists(), "{err}");
            std::fs::write(file("no.json"), "previous").unwrap();
            let (code, _, err, _) = matrix(&mock(MockConfig { chunk_ms: 1, mixes_streams: true, ..quick() }), &keep);
            assert_eq!(code, 4, "{err}");
            assert_eq!(std::fs::read_to_string(file("no.json")).unwrap(), "previous");
            // A server that cannot run it, or runs something else, is told so before the first request.
            let eight = MockServer::start(quick(), 0).unwrap();
            let other = mock(MockConfig { arch: "mock".into(), ..quick() });
            for (m, more, why) in [
                (&eight, vec!["--reference", path(&empty)], "c16: the server runs at most 8 sequences at once"),
                (
                    &other,
                    vec!["--concurrency", "1", "--reference", path(&slow_ref)],
                    "the server runs mock / w25-int4-mxfp8, and the reference was measured on nemochonk_nano",
                ),
                (&other, vec!["--reference", "Cargo.toml"], "Cargo.toml: not JSON"),
            ] {
                let (code, _, err, requests) = matrix(m, &more);
                assert!((code, requests) == (2, 0) && err.contains(why), "{why}: {err}");
            }
        });
        s.spawn(|| {
            // Where the engine chooses K, its choice is a column of its own.
            let auto = mock(MockConfig { chunk_ms: 0, mtp_k: K::Auto, ..quick() });
            let (code, md, err, _) = matrix(&auto, &["--concurrency", "1,8", "--reference", path(&empty), "--max-tokens", "16"]);
            assert_eq!(code, 4, "{err}");
            assert!(md.contains("| streams | K = 0 | K = 1 | K = 2 | K = auto | auto against the best fixed K |"), "{md}");
        });
    });
}

#[test]
fn a_prompt_file_replaces_the_bench_prompt() {
    let m = MockServer::start(quick(), 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let (file, out) = (dir.path().join("prompt.txt"), dir.path().join("decode.json"));
    std::fs::write(&file, "Count to one hundred.").unwrap();
    let args = |expect: &str| {
        let o = run(&[
            "decode",
            "--url",
            &m.url(),
            "--concurrency",
            "1",
            "--warm-passes",
            "1",
            "--seeds",
            "42",
            "--max-tokens",
            "8",
            "--prompt-file",
            path(&file),
            "--expect-prompt-tokens",
            expect,
            "--out",
            path(&out),
        ]);
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        read_json(&out)
    };
    let e = args("0");
    assert!(e["config"]["prompt_source"].as_str().unwrap().starts_with("file:"), "{}", e["config"]);
    assert_eq!(e["results"]["settings"][0]["summary"]["conformance"]["ok"], true);
    assert_eq!(m.bodies()[0]["messages"][0]["content"], "Count to one hundred.");
    let e = args("5633");
    let c = &e["results"]["settings"][0]["summary"]["conformance"];
    assert_eq!((c["ok"].as_bool(), c["prompt_tokens_ok"].as_bool()), (Some(false), Some(false)), "{c}");
}

#[test]
fn gsm8k_control_ambiguity_is_order_independent_in_compare() {
    let dir = tempfile::tempdir().unwrap();
    let [a, b, other, candidate, out] = ["a.json", "b.json", "other.json", "candidate.json", "comparison.json"].map(|name| dir.path().join(name));
    let write = |p: &Path, e: &Value| std::fs::write(p, e.to_string()).unwrap();
    let make = |server: &str, concurrency: u64, wrong: u64, failed: bool| {
        let mut rows: Vec<_> = (0..300).map(|idx| json!({"idx": idx, "gold": "1", "correct": idx >= wrong, "finish_reason": "stop"})).collect();
        if failed {
            rows[7]["error"] = json!("synthetic request failure");
        }
        report::envelope(
            "gsm8k",
            server,
            json!({"server": server, "x_sparkplug": {"arch": GATE_ARCH, "recipe": GATE_RECIPE}}),
            json!({"concurrency": concurrency, "max_tokens": 1024, "temperature": 0.0, "instruction": INSTRUCTION, "extra_body": {}}),
            json!({"summary": gsm8k::summary(&rows, None), "rows": rows}),
            0,
            0.0,
        )
    };
    let matched = make("vllm", 1, 6, false);
    write(&a, &matched);
    write(&b, &make("vllm", 1, 0, false));
    write(&other, &json!({"tool": report::TOOL, "kind": "comparison", "label": "unrelated"}));
    let compare = |controls: &[&Path], expected_code| {
        let mut args = vec!["compare", "--baseline"];
        args.extend(controls.iter().map(|p| path(p)));
        args.extend(["--candidate", path(&candidate), "--out-json", path(&out), "--gate"]);
        let o = run(&args);
        assert_eq!(code(&o), expected_code, "{}", stderr(&o));
        (read_json(&out), stdout(&o))
    };

    let reason = "ambiguous GSM8K control: found 2 GSM8K results; select one result file";
    for (concurrency, id) in [(1, "G-Q1"), (8, "G-Q1@c8")] {
        let mut saved = make("sparkplug", concurrency, 6, false);
        report::attach_pairing(&mut saved, &Control::of(&matched)).unwrap();
        saved["gates"] = json!([report::gates(&saved)[0].json()]);
        assert_eq!(saved["gates"][0]["verdict"], "pass");
        write(&candidate, &saved);

        let (one, _) = compare(&[&other, &a], 0);
        assert_eq!(one["gates"][0]["id"], id);
        assert_eq!(one["gates"][0]["verdict"], "pass");
        assert_eq!(one["gsm8k"]["paired"]["exact_two_sided_p"], 1.0);
        let (one, _) = compare(&[&b], 8);
        assert_eq!(one["gates"][0]["verdict"], "fail");
        let p = one["gsm8k"]["paired"]["exact_two_sided_p"].as_f64().unwrap();
        assert!((p - 0.03125).abs() < 1e-12, "{p}");
        assert_eq!(one["gsm8k"]["paired"]["lost"], json!([0, 1, 2, 3, 4, 5]));
        assert_eq!(one["gsm8k"]["paired"]["gained"], json!([]));
        assert_eq!(compare(&[&other], 0).0["gates"][0]["verdict"], "pass");

        for order in [[a.as_path(), b.as_path()], [b.as_path(), a.as_path()]] {
            let (ambiguous, md) = compare(&order, 4);
            let gate = &ambiguous["gates"][0];
            assert_eq!(gate["id"], id);
            assert_eq!(gate["verdict"], "not judged");
            assert_eq!(gate["reason"], reason);
            assert_eq!(gate["value"], "294 / 300 correct");
            assert!(ambiguous["gsm8k"].is_null());
            assert_eq!(ambiguous["warnings"], json!([format!("gsm8k: cannot pair: {reason}")]));
            assert!(md.contains(&format!("not judged ({reason})")) && !md.contains("p ="), "{md}");
        }
        assert_eq!(read_json(&candidate), saved);

        for (wrong, failed, reason) in [(16, false, "284 < 285"), (0, true, "1 request(s) failed")] {
            write(&candidate, &make("sparkplug", concurrency, wrong, failed));
            let (intrinsic, _) = compare(&[&a, &b], 8);
            assert_eq!(intrinsic["gates"][0]["reason"], reason);
        }

        write(&candidate, &make("sparkplug", concurrency, 5, false));
        let (five_losses, _) = compare(&[&b], 0);
        let p = five_losses["gsm8k"]["paired"]["exact_two_sided_p"].as_f64().unwrap();
        assert!((p - 0.0625).abs() < 1e-12, "{p}");
    }
}

#[test]
fn gsm8k_control_ambiguity_is_a_usage_error_before_connecting() {
    let dir = tempfile::tempdir().unwrap();
    let ds = dataset(dir.path(), &[true]);
    let controls = dir.path().join("controls");
    std::fs::create_dir(&controls).unwrap();
    let one = baseline(&controls, &ds, &[true]);
    std::fs::write(controls.join("other.json"), r#"{"tool":"prod-bench","kind":"needle"}"#).unwrap();
    let out = dir.path().join("results");
    let commands = [["gsm8k", "--dataset", path(&ds), "--out", path(&out)], ["suite", "--gsm8k-dataset", path(&ds), "--out-dir", path(&out)]];
    // The URL is rejected during connect's own validation, before any possible network request.
    let with = |args: &[&str], control: &Path| {
        let mut args = args.to_vec();
        args.extend(["--url", "https://invalid", "--gsm8k-limit", "1", "--gsm8k-baseline", path(control)]);
        run(&args)
    };
    for args in &commands {
        for unique in [&one, &controls] {
            let o = with(args, unique);
            assert_eq!(code(&o), 2);
            assert!(stderr(&o).contains("only http:// is spoken here"), "{}", stderr(&o));
        }
    }

    std::fs::copy(&one, controls.join("second.jsonl")).unwrap();
    for args in &commands {
        let o = with(args, &controls);
        assert_eq!(code(&o), 2);
        let err = stderr(&o);
        assert!(err.contains("--gsm8k-baseline") && err.contains("ambiguous GSM8K control: found 2 GSM8K results"), "{err}");
        assert!(!err.contains("only http:// is spoken here") && !out.exists(), "{err}");
    }
}

#[test]
fn gsm8k_writes_the_harness_rows_and_pairs_them_with_a_baseline() {
    let m = MockServer::start(quick(), 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let candidate = [true, true, false, true, true, false];
    let control = [true, true, true, false, false, false];
    let ds = dataset(dir.path(), &candidate);
    let base = baseline(dir.path(), &ds, &control);
    let (out, rows) = (dir.path().join("gsm8k.json"), dir.path().join("gsm8k.jsonl"));
    let o = run(&[
        "gsm8k",
        "--url",
        &m.url(),
        "--dataset",
        path(&ds),
        "--gsm8k-limit",
        "6",
        "--gsm8k-concurrency",
        "3",
        "--gsm8k-baseline",
        path(&base),
        "--out",
        path(&out),
        "--out-jsonl",
        path(&rows),
        "--gate",
    ]);
    assert_eq!(code(&o), 4, "G-Q1 is not judged on 6 items: {}", stderr(&o));
    let e = read_json(&out);
    let s = &e["results"]["summary"];
    assert_eq!((s["n"].as_u64(), s["correct"].as_u64(), s["errors"].as_u64()), (Some(6), Some(4), Some(0)), "{s}");
    let p = &e["results"]["paired"];
    assert_eq!((p["lost"].clone(), p["gained"].clone()), (json!([2]), json!([3, 4])), "{p}");
    assert_eq!(p["exact_two_sided_p"].as_f64(), Some(mcnemar_exact(1, 2)));
    assert_eq!(p["control_label"], "baseline-gsm");
    let lines: Vec<String> = std::fs::read_to_string(&rows).unwrap().lines().map(String::from).collect();
    assert_eq!(lines.len(), 6);
    let mut seen: Vec<u64> = vec![];
    for l in &lines {
        assert!(l.starts_with("{\"idx\": ") && l.contains("\"method\": \"hash\""), "{l}");
        let r: Value = serde_json::from_str(l).unwrap();
        assert_eq!(r["correct"].as_bool(), Some(candidate[r["idx"].as_u64().unwrap() as usize]), "{l}");
        seen.push(r["idx"].as_u64().unwrap());
    }
    seen.sort();
    assert_eq!(seen, [0, 1, 2, 3, 4, 5]);
    let bodies = m.bodies();
    assert_eq!(bodies.len(), 6);
    for b in &bodies {
        assert_eq!((b["temperature"].as_f64(), b["max_tokens"].as_u64()), (Some(0.0), Some(1024)));
        assert!(b.get("stream").is_none() && b.get("seed").is_none(), "the harness sent neither: {b}");
        assert!(b["messages"][0]["content"].as_str().unwrap().starts_with(INSTRUCTION));
    }
    assert!((1..=3).contains(&m.max_in_flight()));
}

#[test]
fn g_q1_is_judged_on_300_items() {
    let m = MockServer::start(quick(), 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    // The candidate misses 10 items, the control 11 others: p = 1, 290 ≥ 285.
    let candidate: Vec<bool> = (0..300).map(|i| i % 30 != 7).collect();
    let control: Vec<bool> = (0..300).map(|i| i >= 11).collect();
    let ds = dataset(dir.path(), &candidate);
    let base = baseline(dir.path(), &ds, &control);
    let out = dir.path().join("gsm8k.json");
    let gsm_at = |concurrency: &str, ds: &Path, base: &Path| {
        run(&[
            "gsm8k",
            "--url",
            &m.url(),
            "--dataset",
            path(ds),
            "--gsm8k-concurrency",
            concurrency,
            "--gsm8k-baseline",
            path(base),
            "--out",
            path(&out),
            "--gate",
        ])
    };
    let gsm = |ds: &Path, base: &Path| gsm_at("1", ds, base);
    let o = gsm_at("16", &ds, &base);
    assert_eq!(code(&o), 4, "a gated run asks 1 or 8 at a time: {}", stderr(&o));
    assert!(stderr(&o).contains("concurrency 16, not 1 or 8"), "{}", stderr(&o));
    let o = gsm_at("8", &ds, &base);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let g = &read_json(&out)["gates"][0];
    assert_eq!((g["id"].as_str(), g["verdict"].as_str()), (Some("G-Q1@c8"), Some("pass")), "{g}");
    let o = gsm(&ds, &base);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let e = read_json(&out);
    let g = &e["gates"][0];
    assert_eq!((g["id"].as_str(), g["verdict"].as_str()), (Some("G-Q1"), Some("pass")), "{g}");
    let p = &e["results"]["paired"];
    assert_eq!((p["lost"].as_array().unwrap().len(), p["gained"].as_array().unwrap().len()), (9, 10), "{p}");
    let requests = m.requests();
    assert_eq!(requests, 900);
    // A baseline with a failed request pairs with 299 items and judges nothing.
    let text = std::fs::read_to_string(&base).unwrap().replacen("\"finish_reason\":\"stop\"", "\"finish_reason\":\"error\"", 1);
    let incomplete = dir.path().join("incomplete.jsonl");
    std::fs::write(&incomplete, text).unwrap();
    let o = gsm(&ds, &incomplete);
    assert_eq!(code(&o), 4, "{}", stderr(&o));
    assert!(stderr(&o).contains("1 baseline request(s) failed (idx [0]): G-Q1 cannot be judged against it"), "{}", stderr(&o));
    assert_eq!(read_json(&out)["results"]["paired"]["items"], 299);
    let requests = requests + 300;
    // 20 misses: 280 < 285 fails.
    let worse: Vec<bool> = (0..300).map(|i| i % 15 != 7).collect();
    let worse_ds = dataset(dir.path(), &worse);
    // A baseline of another test set is refused before the first request.
    let o = gsm(&worse_ds, &base);
    assert_eq!(code(&o), 2, "{}", stderr(&o));
    assert!(stderr(&o).contains("not the same test set"), "{}", stderr(&o));
    assert_eq!(m.requests(), requests);
    let o = gsm(&worse_ds, &baseline(dir.path(), &worse_ds, &control));
    assert_eq!(code(&o), 8, "a failed gate exits 8: {}", stderr(&o));
    let g = &read_json(&out)["gates"][0];
    assert_eq!(g["verdict"], "fail", "{g}");
}

#[test]
fn a_request_the_server_gives_up_is_not_a_wrong_answer() {
    let dir = tempfile::tempdir().unwrap();
    // The baseline's server gives twelve requests up, with HTTP 200, and is right on the 288 others.
    let vllm = MockServer::start(MockConfig { flavor: Flavor::Vllm, gives_up: 0..12, ..quick() }, 0).unwrap();
    let (base, rows, out) = (dir.path().join("vllm.json"), dir.path().join("vllm.jsonl"), dir.path().join("ours.json"));
    let all = dataset(dir.path(), &[true; 300]);
    let o = run(&["gsm8k", "--url", &vllm.url(), "--dataset", path(&all), "--gsm8k-concurrency", "1", "--out", path(&base), "--out-jsonl", path(&rows)]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(stderr(&o).contains("idx 0 failed: the server gave the request up (finish_reason `abort`)"), "{}", stderr(&o));
    let e = read_json(&base);
    let s = &e["results"]["summary"];
    assert_eq!((&s["n"], &s["correct"], &s["errors"]), (&json!(300), &json!(288), &json!(12)), "{s}");

    // The candidate is wrong on twelve that the baseline had right. Taken for wrong answers of the baseline, the requests it
    // gave up are twelve gains that hide the loss: p = 1, and G-Q1 passes.
    let right: Vec<bool> = (0..300).map(|i| !(100..112).contains(&i)).collect();
    let answers = std::fs::read_to_string(&all).unwrap();
    let asked: Vec<String> = answers.lines().zip(&right).map(|(l, ok)| if *ok { l.into() } else { l.replace("The count is ", "The count is 9") }).collect();
    let worse = dir.path().join("worse.jsonl");
    std::fs::write(&worse, asked.join("\n")).unwrap();
    let ours = MockServer::start(quick(), 0).unwrap();
    // The same rows as the harness of the study would have them: it took what the server sent for an answer.
    let text = std::fs::read_to_string(&rows).unwrap();
    let own = dir.path().join("gsm.jsonl");
    let as_taken = |l: &str| {
        let mut r: Value = serde_json::from_str(l).unwrap();
        if r["error"].is_string() {
            r["finish_reason"] = json!("abort");
            r.as_object_mut().unwrap().remove("error");
        }
        r.to_string()
    };
    std::fs::write(&own, text.lines().map(as_taken).collect::<Vec<_>>().join("\n")).unwrap();
    for baseline in [&base, &own] {
        let gsm = ["gsm8k", "--url", &ours.url(), "--dataset", path(&worse), "--gsm8k-baseline", path(baseline), "--out", path(&out), "--gate"];
        let o = run(&gsm);
        assert_eq!(code(&o), 4, "{}", stderr(&o));
        assert!(stderr(&o).contains("12 baseline request(s) failed"), "{}", stderr(&o));
        let e = read_json(&out);
        let p = &e["results"]["paired"];
        assert_eq!((&p["items"], list(&p["lost"]), list(&p["gained"]), list(&p["control_failed"])), (&json!(288), 12, 0, 12), "{p}");
        assert!(p["exact_two_sided_p"].as_f64().unwrap() < 0.001, "{p}");
    }

    // On the candidate's side it is an answer that did not come: the gate fails, and says why.
    let ours = MockServer::start(MockConfig { gives_up: 299..300, ..quick() }, 0).unwrap();
    let o = run(&["gsm8k", "--url", &ours.url(), "--dataset", path(&all), "--gsm8k-concurrency", "1", "--gate"]);
    assert!(code(&o) == 8 && stderr(&o).contains("1 request(s) failed"), "{}", stderr(&o));
    let ours = MockServer::start(MockConfig { gives_up: 1..2, ..quick() }, 0).unwrap();
    let o = run(&["needle", "--url", &ours.url(), "--out", path(&out), "--gate"]);
    assert!(code(&o) == 8 && stderr(&o).contains("G-A2 fail: 2 / 3") && stderr(&o).contains("(1 request(s) failed)"), "{}", stderr(&o));
    let e = read_json(&out);
    assert_eq!(e["results"]["cases"][1]["error"], "the server gave the request up (finish_reason `abort`)");
}

#[test]
fn needle_passes_on_the_bare_identifier_only() {
    let m = MockServer::start(quick(), 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("needle.json");
    let o = run(&["needle", "--url", &m.url(), "--out", path(&out), "--gate"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let e = read_json(&out);
    let cases = e["results"]["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 3);
    for (i, c) in cases.iter().enumerate() {
        assert_eq!((c["passed"].as_bool(), c["code"].as_str()), (Some(true), Some(prompts::NEEDLE_CODES[i])), "{c}");
        assert!(c["prompt_tokens"].as_u64().unwrap() > 30_000, "a 32K prompt: {c}");
    }
    assert_eq!(cases.iter().map(|c| c["position"].as_u64().unwrap()).collect::<Vec<_>>(), [58, 291, 524]);
    assert_eq!(e["gates"][0]["verdict"], "pass");
    for b in m.bodies() {
        assert_eq!((b["temperature"].as_f64(), b["seed"].as_u64(), b["max_tokens"].as_u64()), (Some(0.0), Some(42), Some(256)));
    }
    // The mock's answer has four words. With room for just these, nobody knows whether it was complete.
    for (room, passed) in [("5", true), ("4", false)] {
        let o = run(&["needle", "--url", &m.url(), "--out", path(&out), "--max-tokens", room]);
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        for (c, code) in read_json(&out)["results"]["cases"].as_array().unwrap().iter().zip(prompts::NEEDLE_CODES) {
            let finish = if passed { "stop" } else { "length" };
            assert_eq!((c["answer"].as_str().map(str::trim), c["finish_reason"].as_str()), (Some(code), Some(finish)), "{c}");
            assert_eq!(c["passed"], passed, "{c}");
        }
    }
    let chatty = MockServer::start(MockConfig { chatty_needle: true, ..quick() }, 0).unwrap();
    let o = run(&["needle", "--url", &chatty.url(), "--gate"]);
    assert_eq!(code(&o), 8, "{}", stderr(&o));
    assert!(stderr(&o).contains("G-A2 fail: 0 / 3"), "{}", stderr(&o));
}

#[test]
fn a_long_context_is_prefilled_once_and_asked_three_times() {
    let long = |cfg: MockConfig, more: &[&str]| {
        let m = MockServer::start(MockConfig { max_model_len: cfg.max_model_len.max(524_288), tokens_per_chunk: 3, ..cfg }, 0).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("long.json");
        let o = run(&[&["long", "--url", &m.url(), "--out", path(&out), "--gate"], more].concat());
        (code(&o), read_json(&out), stderr(&o), stdout(&o), m.bodies())
    };
    std::thread::scope(|s| {
        s.spawn(|| {
            let (code, e, err, out, bodies) = long(quick(), &[]);
            assert_eq!(code, 0, "{err}");
            assert_eq!((&e["gates"][0]["id"], &e["gates"][0]["verdict"]), (&json!("G-L512"), &json!("pass")));
            let cases = e["results"]["cases"].as_array().unwrap();
            assert_eq!(cases.iter().map(|c| c["answer"].as_str().unwrap().trim()).collect::<Vec<_>>(), prompts::NEEDLE_CODES);
            assert_eq!((&cases[0]["prompt_tokens"], &cases[0]["cached_tokens"]), (&json!(523_208), &json!(0)), "the first question is the cold one");
            assert!(cases[1]["cached_tokens"].as_u64().unwrap() > 523_000, "the archives are prefilled once: {}", cases[1]);
            let decode = &e["results"]["decode"]["summary"];
            assert_eq!(
                (&decode["warm_passes"], &decode["conformance"]["ok"], &decode["conformance"]["prompt_tokens"]),
                (&json!(3), &json!(true), &json!([523_221]))
            );
            assert!(out.contains("## Long context — 524288 tokens") && out.contains("Decode on the same archives: "), "{out}");
            let archives = prompts::long_context(9610);
            assert!(bodies.iter().all(|b| b["messages"][0]["content"].as_str().unwrap().starts_with(&archives)));
            let sent: Vec<_> =
                bodies.iter().map(|b| (b["max_tokens"].as_u64().unwrap(), b["ignore_eos"].is_null(), b["temperature"].as_f64().unwrap())).collect();
            assert_eq!(sent, [vec![(1024, true, 0.0); 3], vec![(256, false, 0.0); 3]].concat());
        });
        s.spawn(|| {
            let cfg = MockConfig { max_model_len: 1_048_576, ..quick() };
            let (code, e, err, _, bodies) = long(cfg, &["--context", "1048576", "--request-timeout", "1800", "--decode-passes", "1"]);
            assert_eq!(code, 0, "{err}");
            assert_eq!((&e["gates"][0]["id"], &e["gates"][0]["verdict"]), (&json!("G-L1024"), &json!("pass")));
            let cases = &e["results"]["cases"];
            assert_eq!([0, 1, 2].map(|i| cases[i]["prompt_tokens"].as_u64().unwrap()), [1_047_512, 1_047_512, 1_047_511]);
            assert_eq!(e["results"]["decode"]["summary"]["conformance"]["prompt_tokens"], json!([1_047_525]));
            assert_eq!(bodies.len(), 4);
            assert_eq!(bodies[3]["max_tokens"], 256);
            let mut short = e;
            short["results"]["decode"]["summary"]["conformance"]["ok"] = json!(false);
            assert_eq!(prod_bench::long::gates(&short)[0].verdict, prod_bench::report::Verdict::Fail);
            short["results"]["decode"] = Value::Null;
            assert_eq!(prod_bench::long::gates(&short)[0].verdict, prod_bench::report::Verdict::Fail);
        });
        s.spawn(|| {
            let cfg = MockConfig { max_model_len: 1_048_576, chatty_needle: true, ..quick() };
            let (code, e, err, _, bodies) = long(cfg, &["--context", "1048576"]);
            assert_eq!(code, 8, "{err}");
            assert_eq!(e["gates"][0]["verdict"], "fail");
            assert_eq!(bodies.len(), 1, "stop at the first wrong identifier");
        });
        s.spawn(|| {
            let (code, e, err, ..) = long(MockConfig { chatty_needle: true, ..quick() }, &["--context", "131072", "--decode-passes", "0"]);
            assert_eq!(code, 8, "{err}");
            assert_eq!((&e["gates"][0]["id"], &e["gates"][0]["value"]), (&json!("G-L128"), &json!("0 / 3")));
            assert!(e["results"]["decode"].is_null());
        });
        s.spawn(|| {
            let m = MockServer::start(quick(), 0).unwrap();
            let o = run(&["long", "--url", &m.url()]);
            assert_eq!((code(&o), m.requests()), (2, 0), "a window the server does not take is refused before minutes of prefill");
            assert!(stderr(&o).contains("the server takes 131072 tokens (sparkplug serve --max-context 524288)"), "{}", stderr(&o));
            assert_eq!(code(&run(&["long", "--url", &m.url(), "--context", "65536"])), 2);
        });
    });
}

/// A mock that runs one request at a time, 50 ms each at the least.
fn one_at_a_time(queue: Option<usize>) -> MockServer {
    MockServer::start(MockConfig { slots: Some(1), queue, first_token_ms: 22, chunk_ms: 4, ..quick() }, 0).unwrap()
}

/// `load` with answers of eight tokens to short prompts.
fn load(m: &MockServer, out: &Path, more: &[&str]) -> (i32, Value, Output) {
    let o = run(&[&["load", "--url", &m.url(), "--prompt-tokens", "150", "--shared", "0", "--max-tokens", "8", "--out", path(out)], more].concat());
    (code(&o), if out.exists() { read_json(out) } else { Value::Null }, o)
}

#[test]
fn load_sends_by_its_own_clock_whatever_the_server_does() {
    let dir = tempfile::tempdir().unwrap();
    let (out, md) = (dir.path().join("load.json"), dir.path().join("load.md"));
    // Twelve requests in an eighth of a second, to a server that takes at least 0.6 s for them.
    let m = one_at_a_time(None);
    let (c, e, o) = load(&m, &out, &["--rate", "96", "--requests", "12", "--edge-requests", "0", "--out-md", path(&md)]);
    assert_eq!(c, 0, "{}", stderr(&o));
    assert_eq!((e["kind"].as_str(), &e["gates"], m.requests()), (Some("load"), &json!([]), 12));
    let r = &e["results"]["rates"][0];
    assert_eq!((&r["sent"], &r["refused"], &r["failed"], &r["broken"]), (&json!(12), &json!(0), &json!(0), &Value::Null));
    let of = |field: &str| r["requests"].as_array().unwrap().iter().map(|r| r[field].as_f64().unwrap()).collect::<Vec<_>>();
    assert!(of("due_s").iter().all(|due| *due < 0.125), "{:?}", of("due_s"));
    assert!(of("end_s").into_iter().fold(0.0, f64::max) >= 0.6, "{:?}", of("end_s"));
    // A client that waits for an answer before it sends the next would send the last one half a second late.
    assert!(of("late_ms").iter().all(|late| *late < 300.0), "{:?}", of("late_ms"));
    assert!(r["in_flight"]["max"].as_u64().unwrap() >= 6 && m.max_in_flight() == 1, "{}", r["in_flight"]);
    // The wait for the slot is in the TTFT, and the report says that it grew.
    let halves = &r["ttft_p50_ms_by_half"];
    assert!(halves[1].as_f64().unwrap() > 2.0 * halves[0].as_f64().unwrap(), "{halves}");
    let text = std::fs::read_to_string(&md).unwrap();
    assert!(text.contains("## Load — requests that arrive at random") && text.contains("- At 96 the server fell behind: "), "{text}");
    assert!(!cfg!(target_os = "linux") || (e["host_load"]["before"][0].is_number() && text.contains("Load average of this machine")), "{text}");

    // Saved results are read back; two of them are put side by side, and no change is read into them.
    assert_eq!(stdout(&run(&["report", path(&out)])).trim(), text.trim());
    let side_by_side = stdout(&run(&["compare", "--baseline", path(&out), "--candidate", path(&out)]));
    assert!(side_by_side.contains("## Load") && side_by_side.contains("| 96 | "), "{side_by_side}");
    let d = run(&["diff", "--before", path(&out), "--after", path(&out), "--gate"]);
    assert!(code(&d) == 4 && stdout(&d).contains("a rate is measured once"), "{}", stdout(&d));
}

#[test]
fn a_refused_request_is_counted_and_breaks_the_limits() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("load.json");
    let m = one_at_a_time(Some(2));
    let limits = ["--limit-ttft-ms", "60000", "--limit-itl-ms", "60000", "--limit-at", "50"];
    let (c, e, o) = load(&m, &out, &[&["--rate", "200", "--requests", "16", "--edge-requests", "2", "--no-search"], &limits[..]].concat());
    let r = &e["results"]["rates"][0];
    let refused = r["refused"].as_u64().unwrap();
    assert!(refused >= 8 && refused == m.refused() && refused + m.requests() == 20, "{refused} of 20, the server says {}", m.refused());
    assert_eq!((&r["failed"], &r["first_error"], &r["broken"]), (&json!(0), &Value::Null, &json!([format!("{refused} refused")])));
    assert_eq!((c, &e["results"]["highest"]), (8, &json!({"kept": null, "broken": 200.0})), "{}", stderr(&o));
    assert!(stdout(&o).contains("**No rate that was tried is within the limits**"), "{}", stdout(&o));

    // A server that refuses the key answers nothing at all: there is no result.
    let closed = MockServer::start(MockConfig { api_key: Some("k".into()), ..quick() }, 0).unwrap();
    let o = run(&["load", "--url", &closed.url(), "--requests", "4", "--edge-requests", "0", "--rate", "100"]);
    assert!(code(&o) == 1 && stderr(&o).contains("401"), "{}", stderr(&o));
}

#[test]
fn a_stream_the_server_gives_up_is_a_failed_request() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("load.json");
    // Every stream but the first four ends after half its tokens, with `[DONE]` and in good time.
    let m = MockServer::start(MockConfig { flavor: Flavor::Vllm, gives_up: 4..24, ..quick() }, 0).unwrap();
    let limits = ["--limit-ttft-ms", "60000", "--limit-itl-ms", "60000", "--limit-at", "50"];
    let (c, e, o) = load(&m, &out, &[&["--rate", "100", "--requests", "20", "--edge-requests", "2", "--no-search"], &limits[..]].concat());
    let r = &e["results"]["rates"][0];
    assert_eq!((&r["sent"], &r["failed"], &r["refused"]), (&json!(24), &json!(20), &json!(0)), "{}", stderr(&o));
    assert_eq!((c, &r["broken"], &e["results"]["highest"]["kept"]), (8, &json!(["20 failed"]), &Value::Null), "{}", stderr(&o));
    assert!(stdout(&o).contains("- At 100 a request failed: the server gave the request up (finish_reason `abort`)"), "{}", stdout(&o));
    for q in r["requests"].as_array().unwrap() {
        let gone = q["finish_reason"] == "abort";
        assert!(gone == q["error"].is_string() && gone == q["ttft_ms"].is_null(), "an answer in good time that is none has no time: {q}");
    }

    // A decode pass with such a stream in it measured nothing.
    let m = MockServer::start(MockConfig { gives_up: 3..4, ..quick() }, 0).unwrap();
    let o = run(&["decode", "--url", &m.url(), "--concurrency", "2", "--warm-passes", "2", "--seeds", "42,43", "--max-tokens", "16"]);
    assert_eq!(code(&o), 1, "{}", stderr(&o));
    assert!(stderr(&o).contains("failed: the server gave the request up (finish_reason `abort`)"), "{}", stderr(&o));
}

#[test]
fn a_server_that_dies_under_load_leaves_what_was_measured_before() {
    let dir = tempfile::tempdir().unwrap();
    let (out, md) = (dir.path().join("load.json"), dir.path().join("load.md"));
    let load = |dies_at: u64, more: &[&str]| {
        let m = MockServer::start(MockConfig { dies_at: Some(dies_at), ..quick() }, 0).unwrap();
        let _ = std::fs::remove_file(&out);
        load(&m, &out, &[&["--requests", "20", "--edge-requests", "0", "--out-md", path(&md)], more].concat())
    };
    // It answers the forty requests of two rates and five of the third. The fourth finds nobody.
    let (c, e, o) = load(45, &["--rate", "100,200,300,400,500"]);
    assert_eq!(c, 1, "{}", stderr(&o));
    let why = "at 400 a second every request failed: ";
    assert!(stderr(&o).contains(&format!("error: load: {why}")), "{}", stderr(&o));
    let rates = e["results"]["rates"].as_array().expect("a result, though the run failed");
    let seen: Vec<_> = rates.iter().map(|r| (r["rate"].as_f64().unwrap(), r["failed"].as_u64().unwrap())).collect();
    assert_eq!(seen, [(100.0, 0), (200.0, 0), (300.0, 15)]);
    let cut = &e["results"]["cut_short"];
    assert!(cut["rate"] == 400.0 && cut["error"].is_string(), "{cut}");
    assert_eq!(e["target"]["build_info"]["git_sha"], "mock", "what it was is asked while it lives");
    let text = std::fs::read_to_string(&md).unwrap();
    assert!(text.contains("| 300 | ") && text.contains(&format!("**The run was cut short**: {why}")), "{text}");
    assert_eq!(stdout(&run(&["report", path(&out)])).trim(), text.trim());

    // A search has its answer so far. That no rate kept the limits is not for a run to say that did not get to the end.
    let limits = ["--limit-ttft-ms", "60000", "--limit-itl-ms", "60000"];
    let (c, e, o) = load(45, &[&["--rate", "100"], &limits[..]].concat());
    assert_eq!((c, &e["results"]["highest"]), (1, &json!({"kept": 200.0, "broken": 400.0})), "{}", stderr(&o));
    assert!(e["results"]["cut_short"]["rate"].as_f64().is_some_and(|r| r > 200.0 && r < 400.0), "between the two: {}", e["results"]["cut_short"]);
    let (c, e, o) = load(5, &[&["--rate", "100"], &limits[..]].concat());
    assert_eq!((c, &e["results"]["highest"]), (1, &json!({"kept": null, "broken": 100.0})), "{}", stderr(&o));

    // With nothing measured there is no result.
    let (c, e, o) = load(0, &["--rate", "100,200"]);
    assert!(c == 1 && e.is_null() && stderr(&o).contains("at 100 a second every request failed: "), "{}", stderr(&o));
}

#[test]
fn load_finds_the_highest_rate_within_the_limits() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("load.json");
    // Two at a time and 40 ms each: 50 a second at the most.
    let m = MockServer::start(MockConfig { slots: Some(2), first_token_ms: 12, chunk_ms: 4, ..quick() }, 0).unwrap();
    let limits = ["--limit-ttft-ms", "120", "--limit-itl-ms", "60", "--requests", "30", "--edge-requests", "4"];
    let (c, e, o) = load(&m, &out, &[&["--rate", "20"], &limits[..]].concat());
    assert_eq!(c, 0, "{}", stderr(&o));
    let (kept, broken) = (e["results"]["highest"]["kept"].as_f64().unwrap(), e["results"]["highest"]["broken"].as_f64().unwrap());
    assert!(kept < 100.0 && kept < broken && broken / kept <= 1.1, "{kept} to {broken}: {}", stderr(&o));
    let rates = e["results"]["rates"].as_array().unwrap();
    assert!(rates[0]["rate"] == 20.0 && rates.len() > 3, "{}", stderr(&o));
    for r in rates {
        let rate = r["rate"].as_f64().unwrap();
        assert!((rate <= kept && r["broken"] == json!([])) || rate >= broken, "{rate}: {}", r["broken"]);
    }
    assert!(stdout(&o).contains(&format!("**Highest rate within the limits: {kept} requests a second** (TTFT p95 ≤ 120 ms")), "{}", stdout(&o));
}

#[test]
fn the_same_seed_sends_the_same_requests() {
    let dir = tempfile::tempdir().unwrap();
    let sent = |more: &[&str]| {
        let (m, out) = (MockServer::start(quick(), 0).unwrap(), dir.path().join("load.json"));
        let mix = ["--prompt-tokens", "100:3,300:1", "--shared", "50", "--prefixes", "2", "--prefix-tokens", "200", "--max-tokens", "4:1,8:1"];
        let rate = ["--rate", "400", "--requests", "16", "--edge-requests", "2"];
        let o = run(&[&["load", "--url", &m.url(), "--out", path(&out)], &mix[..], &rate[..], more].concat());
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        let mut bodies: Vec<String> = m.bodies().iter().map(Value::to_string).collect();
        bodies.sort();
        (bodies, read_json(&out))
    };
    let ((a, e), (b, _), (other, _)) = (sent(&[]), sent(&[]), sent(&["--seed", "7"]));
    assert_eq!((a.len(), &a), (20, &b));
    assert!(a.iter().all(|body| !other.contains(body)));
    let fields: Value = serde_json::from_str(&a[0]).unwrap();
    assert_eq!((&fields["stream"], &fields["ignore_eos"], &fields["temperature"]), (&json!(true), &json!(true), &json!(0.0)));
    // The mock reports what it found in its cache: the shared text, from its second request on.
    let kinds = e["results"]["rates"][0]["by_prompt"].as_array().unwrap();
    let cached = |shared: bool| kinds.iter().filter(|k| k["shared"] == shared).map(|k| k["cached_tokens"].as_f64().unwrap()).fold(0.0, f64::max);
    assert!(kinds.len() == 4 && cached(true) > 100.0 && cached(false) < 16.0, "{kinds:?}");
}

#[test]
fn load_refuses_what_it_cannot_measure() {
    for (bad, why) in [
        (&["--rate", "0"][..], "--rate"),
        (&["--prompt-tokens", "256:x"], "not a mix"),
        (&["--shared", "120"], "--shared"),
        (&["--limit-ttft-ms", "100"], "--limit-itl-ms"),
        (&["--limit-ttft-ms", "100", "--limit-itl-ms", "50", "--requests", "10"], "it takes 20"),
        (&["--extra-body", r#"{"max_tokens": 8}"#], "--extra-body"),
    ] {
        let o = run(&[&["load", "--url", "http://127.0.0.1:9"], bad].concat());
        assert!(code(&o) == 2 && stderr(&o).contains(why), "{bad:?} is checked before connecting: {}", stderr(&o));
    }
    let m = MockServer::start(MockConfig { max_model_len: 8192, ..quick() }, 0).unwrap();
    let o = run(&["load", "--url", &m.url()]);
    assert_eq!((code(&o), m.requests()), (2, 0));
    assert!(stderr(&o).contains("the longest request has 10368 tokens with its answer, and the server takes 8192"), "{}", stderr(&o));
}

/// A stand-in for the external harness: a directory with its package, and a `python` that writes down
/// its arguments and its key and hands back a run file that passes the first `passes` of 30 tasks.
fn harness(dir: &Path, passes: usize) -> std::path::PathBuf {
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(dir.join("spark_real_bench")).unwrap();
    let row = |i: usize| json!({"task_id": format!("t-{i:02}"), "domain": "ai", "passed": i < passes, "finish_reason": "stop", "error": null, "raw_response": "a long text"});
    let params = json!({"concurrency": 1, "temperature": 0.0, "max_tokens": 4096, "timeout": 900.0, "extra_body": {}});
    let run = json!({
        "schema": "spark-real-bench/run/v1",
        "meta": {"suite_fingerprint": "5u1te", "label": "x", "model": "m", "base_url": "http://h:1/v1", "started_at": "@STARTED@", "run_wall_s": 1.0, "params": params},
        "results": (0..30).map(row).collect::<Vec<_>>(),
    });
    std::fs::write(dir.join("run.json"), run.to_string()).unwrap();
    let python = dir.join("python");
    let script = r#"#!/bin/sh
echo "$@ key=$SRB_API_KEY" >> calls
echo "a line of progress"
while [ "$1" != --out ]; do shift; done
sed "s/@STARTED@/$(wc -l < calls)/" run.json > "$2"
"#;
    std::fs::write(&python, script).unwrap();
    std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o755)).unwrap();
    python
}

#[test]
fn real_bench_runs_the_harness_and_pairs_with_three_baseline_runs() {
    let vllm = MockServer::start(MockConfig { flavor: Flavor::Vllm, ..quick() }, 0).unwrap();
    let ours = MockServer::start(quick(), 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let (base, cand) = (dir.path().join("vllm"), dir.path().join("sparkplug"));
    let real = |m: &MockServer, passes: usize, out: &Path, more: &[&str]| {
        let h = dir.path().join(format!("harness-{passes}"));
        let python = harness(&h, passes);
        let args = ["real-bench", "--url", &m.url(), "--harness", path(&h), "--python", path(&python), "--out-dir", path(out), "--api-key", "s3cret"];
        let o = run(&[&args[..], more].concat());
        let calls = std::fs::read_to_string(h.join("calls")).unwrap_or_default();
        (o, calls)
    };
    let (o, calls) = real(&vllm, 22, &base, &["--runs", "2", "--label", "vllm"]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let call = calls.lines().next().unwrap();
    for part in [
        "-m spark_real_bench run --concurrency 1 --temperature 0 ",
        &format!("--base-url {}/v1 --model mock-model --label vllm ", vllm.url()),
        "--max-tokens 4096",
        "key=s3cret",
    ] {
        assert!(call.contains(part), "{part}: {call}");
    }
    assert!(!call.split(" key=").next().unwrap().contains("s3cret"), "the key is not an argument: {call}");
    assert!(stderr(&o).contains("a line of progress") && !stdout(&o).contains("a line of progress"), "only the report is on stdout");
    assert!(!stdout(&o).contains("s3cret") && !std::fs::read_to_string(base.join("real-bench-1.json")).unwrap().contains("s3cret"));

    let judged = |o: &Output, n: usize| {
        let e = read_json(&cand.join(format!("real-bench-{n}.json")));
        (code(o), e["gates"][0]["verdict"].as_str().unwrap().to_string(), e["gates"][0]["reason"].as_str().unwrap_or_default().to_string())
    };
    let against = ["--baseline", path(&base), "--gate"];
    let (o, _) = real(&ours, 21, &cand, &against);
    assert_eq!(judged(&o, 1), (4, "not judged".into(), "2 baseline run(s), not 3".into()));
    // A third run goes next to the first two.
    assert_eq!(code(&real(&vllm, 22, &base, &["--label", "vllm"]).0), 0);
    assert!(base.join("real-bench-3.json").is_file() && base.join("real-bench-3.run.json").is_file());
    let (o, _) = real(&ours, 21, &cand, &against);
    assert_eq!(judged(&o, 2), (0, "pass".into(), String::new()), "{}", stderr(&o));
    assert!(stdout(&o).contains("lost 1 (t-21), gained 0 ()"), "{}", stdout(&o));
    let (o, _) = real(&ours, 19, &cand, &against);
    assert_eq!(judged(&o, 3), (8, "fail".into(), "19 < 22 − 2".into()));

    // Saved results are judged the same way, and the harness's own files can be the baseline.
    let one = |f: &str| cand.join(f);
    let compare = |baseline: &[&str], candidate: &Path| code(&run(&[&["compare", "--gate", "--candidate", path(candidate), "--baseline"], baseline].concat()));
    let raw: Vec<_> = (1..=3).map(|n| base.join(format!("real-bench-{n}.run.json"))).collect();
    let raw: Vec<&str> = raw.iter().map(|p| path(p)).collect();
    assert_eq!((compare(&[path(&base)], &one("real-bench-2.json")), compare(&raw, &one("real-bench-2.json"))), (0, 0));
    assert_eq!((compare(&[path(&base)], &one("real-bench-3.json")), compare(&raw[..2], &one("real-bench-2.json"))), (8, 4));

    let o = run(&["real-bench", "--url", &ours.url(), "--harness", path(dir.path()), "--out-dir", path(&cand)]);
    assert!(code(&o) == 2 && stderr(&o).contains("no spark_real_bench package in it"), "{}", stderr(&o));
}

#[test]
fn a_diff_names_what_got_worse_and_its_exit_code_says_so() {
    let m = MockServer::start(quick(), 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str| dir.path().join(name);
    let write = |name: &str, v: &Value| std::fs::write(file(name), v.to_string()).unwrap();
    let one = |name: &str| ["--url", &m.url(), "--out", path(&file(name))].map(str::to_string);
    let (decode, needle) = (one("decode.json"), one("needle.json"));
    let args = |kind: &'static str, a: &[String], more: &[&str]| code(&run(&[&[kind], &a.iter().map(String::as_str).collect::<Vec<_>>()[..], more].concat()));
    assert_eq!(args("decode", &decode, &["--concurrency", "1,2", "--warm-passes", "2", "--seeds", "42,43", "--max-tokens", "16"]), 0);
    assert_eq!(args("needle", &needle, &[]), 0);
    let (before, needles) = (read_json(&file("decode.json")), read_json(&file("needle.json")));

    let diff = |before: &[&str], after: &[&str]| {
        let (md, js) = (file("diff.md"), file("diff.out"));
        let mut a = vec!["diff", "--gate", "--out-md", path(&md), "--out-json", path(&js), "--before"];
        let (b, c): (Vec<_>, Vec<_>) = (before.iter().map(|f| file(f)).collect(), after.iter().map(|f| file(f)).collect());
        a.extend(b.iter().map(|p| path(p)));
        a.push("--after");
        a.extend(c.iter().map(|p| path(p)));
        let o = run(&a);
        assert_eq!(stdout(&o).trim_end(), std::fs::read_to_string(&md).unwrap().trim_end());
        (code(&o), stdout(&o), read_json(&js))
    };
    let both = ["decode.json", "needle.json"];
    let (exit, md, json) = diff(&both, &both);
    assert_eq!((exit, json["kind"].as_str()), (0, Some("diff")), "{md}");
    assert!(md.contains("**0 worse, 0 not compared, 0 better, ") && !md.contains("## Worse"), "{md}");

    // One rate 10 % down and one wrong answer.
    let (mut slower, mut wrong) = (before.clone(), needles.clone());
    let rate = &mut slower["results"]["settings"][1]["summary"]["tok_s_incl_ttft"]["values"];
    let steady = values(rate)[0];
    *rate = json!([0.9 * steady, 0.9 * steady]);
    let mut steadier = before.clone();
    steadier["results"]["settings"][1]["summary"]["tok_s_incl_ttft"]["values"] = json!([steady, steady]);
    wrong["results"]["cases"][2]["passed"] = json!(false);
    wrong["results"]["cases"][2]["answer"] = json!("no idea");
    write("steadier.json", &steadier);
    write("slower.json", &slower);
    write("wrong.json", &wrong);
    let (exit, md, json) = diff(&["steadier.json", "needle.json"], &["slower.json", "wrong.json"]);
    assert_eq!(exit, 8, "{md}");
    let worse: Vec<String> = json["rows"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["verdict"] == "worse")
        .map(|r| format!("{} {}", r["of"].as_str().unwrap(), r["metric"].as_str().unwrap()))
        .collect();
    assert!(["decode c2_t0 tok/s incl. TTFT", "needle depth 0.9"].iter().all(|w| worse.iter().any(|x| x == w)), "{worse:?}");
    assert!(md.contains("| **FAIL**: `no idea` |"), "{md}");

    // Something that was measured before and is not now, and nothing in common at all.
    assert_eq!(diff(&both, &["decode.json"]).0, 4);
    assert_eq!(diff(&["decode.json"], &["needle.json"]).0, 4);
    let o = run(&["diff", "--before", path(&file("decode.json")), "--after", path(&file("none.json"))]);
    assert_eq!(code(&o), 2, "{}", stderr(&o));
}

/// docs/PERF_LEDGER.md is filled by a script that reads these results: it finds its way in every kind.
/// Of each it wants the load of the machine, which comes from /proc.
#[test]
#[cfg(target_os = "linux")]
fn every_kind_of_result_gives_the_ledger_a_row() {
    let m = MockServer::start(quick(), 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    dataset(dir.path(), &[true, false, true]);
    let python = harness(&dir.path().join("harness"), 22);
    let real = format!("real-bench --harness harness --python {} --out-dir .", path(&python));
    for (result, call, row) in [
        (
            "decode.json",
            "decode --concurrency 1,2 --warm-passes 1 --max-tokens 8 --out decode.json",
            "| prod-bench decode, prod-bench's bench prompt, 8 tokens, T = 0, K up to 2, 1 warm passes | c1: ",
        ),
        (
            "load.json",
            "load --rate 100 --requests 20 --edge-requests 0 --shared 0 --limit-ttft-ms 60000 --limit-itl-ms 60000 --no-search --out load.json",
            "| highest rate within TTFT p95 60000 ms and p95 between tokens 60000 ms: 100 requests/s; at 100/s: ",
        ),
        ("needle.json", "needle --out needle.json", "| prod-bench needle, prompts of up to 31,730 tokens | 3 of 3 found |"),
        (
            "long.json",
            "long --context 131072 --decode-passes 1 --out long.json",
            "| prod-bench long, window 131,072 tokens, K up to 2 | 3 of 3 found, first prompt read in ",
        ),
        ("gsm8k.json", "gsm8k --dataset gsm8k-test.jsonl --gsm8k-limit 3 --out gsm8k.json", ", max_tokens 1024 | 2 of 3 correct, "),
        ("real-bench-1.json", &real, "| prod-bench real-bench, c1, T = 0 | 22 of 30 passed, 0 errors |"),
    ] {
        let o = command().current_dir(dir.path()).args(call.split(' ')).args(["--url", &m.url()]).output().unwrap();
        assert_eq!(code(&o), 0, "{call}: {}", stderr(&o));
        // It also wants a commit of this repository. The mock names none, so it gets prod-bench's own.
        let result = dir.path().join(result);
        let mut e = read_json(&result);
        e["target"]["build_info"]["git_sha"] = json!(prod_bench::report::GIT_SHA);
        std::fs::write(&result, e.to_string()).unwrap();
        let script = concat!(env!("CARGO_MANIFEST_DIR"), "/ledger.py");
        let o = Command::new("python3").args(["-IB", script, "show", path(&result)]).output().expect("python3 runs");
        assert!(code(&o) == 0 && stdout(&o).contains(row), "{call}: {}{}", stdout(&o), stderr(&o));
    }
}

#[test]
fn the_api_key_is_sent_and_never_written() {
    let key = "s3cret-key-for-the-mock";
    let m = MockServer::start(MockConfig { api_key: Some(key.into()), ..quick() }, 0).unwrap();
    let o = run(&["needle", "--url", &m.url()]);
    assert_eq!(code(&o), 1, "a refused target is a failed run: {}", stderr(&o));
    assert!(stderr(&o).contains("401"), "{}", stderr(&o));
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("needle.json");
    let o = command().args(["needle", "--url", &m.url(), "--out", path(&out)]).env("PROD_BENCH_API_KEY", key).output().unwrap();
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    for text in [std::fs::read_to_string(&out).unwrap(), stdout(&o), stderr(&o)] {
        assert!(!text.contains(key), "the key leaked: {text}");
    }
}

#[test]
fn suite_report_and_compare_end_to_end() {
    let control = MockServer::start(MockConfig { flavor: Flavor::Vllm, chunk_ms: 4, ..quick() }, 0).unwrap();
    let candidate = MockServer::start(quick(), 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let ds = dataset(dir.path(), &[true, false, true, true, true, true]);
    for (m, name) in [(&control, "vllm"), (&candidate, "sparkplug")] {
        let out_dir = dir.path().join(name);
        let o = run(&[
            "suite",
            "--url",
            &m.url(),
            "--label",
            name,
            "--concurrency",
            "1,2",
            "--warm-passes",
            "2",
            "--seeds",
            "42,43",
            "--max-tokens",
            "24",
            "--gsm8k-dataset",
            path(&ds),
            "--gsm8k-limit",
            "6",
            "--batch-concurrency",
            "3",
            "--out-dir",
            path(&out_dir),
        ]);
        assert_eq!(code(&o), 0, "{name}: {}", stderr(&o));
        for f in ["decode.json", "batch.json", "needle.json", "gsm8k.json", "gsm8k.jsonl", "report.md"] {
            assert!(out_dir.join(f).is_file(), "{name}: no {f}");
        }
        assert_eq!(read_json(&out_dir.join("decode.json"))["label"], name);
    }
    let (md, js) = (dir.path().join("compare.md"), dir.path().join("compare.json"));
    let (a, b) = (dir.path().join("vllm"), dir.path().join("sparkplug"));
    let o = run(&["compare", "--baseline", path(&a), "--candidate", path(&b), "--out-md", path(&md), "--out-json", path(&js), "--gate"]);
    assert_eq!(code(&o), 4, "the candidate's gates are not judged on this short protocol: {}", stderr(&o));
    let c = read_json(&js);
    assert_eq!((c["kind"].as_str(), c["control"]["label"].as_str(), c["candidate"]["label"].as_str()), (Some("comparison"), Some("vllm"), Some("sparkplug")));
    let rows = c["decode"].as_array().unwrap();
    assert_eq!(rows.iter().map(|r| r["key"].as_str().unwrap()).collect::<Vec<_>>(), ["c1_t0", "c2_t0", "c3_t0_suite"]);
    for r in rows {
        let d = &r["decode_tok_s"];
        assert!(d["candidate_mean"].as_f64().unwrap() > d["control_mean"].as_f64().unwrap(), "1 ms a chunk against 4: {d}");
        assert!(["win", "parity", "regression"].contains(&d["verdict"].as_str().unwrap()), "{d}");
    }
    let p = &c["gsm8k"]["paired"];
    assert_eq!((p["items"].as_u64(), p["lost"].clone(), p["gained"].clone()), (Some(6), json!([]), json!([])), "the same answers on both sides: {p}");
    assert_eq!((c["needle"]["control_passed"].as_u64(), c["needle"]["candidate_passed"].as_u64()), (Some(3), Some(3)));
    assert_eq!(c["warnings"], json!([]), "one protocol on both sides");
    let text = std::fs::read_to_string(&md).unwrap();
    assert!(text.contains("| c1_t0 |") && text.contains("## Gates of the candidate\n"), "{text}");
    let o = run(&["report", path(&b)]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(stdout(&o).contains("## Gates\n") && stdout(&o).contains("- c3_t0_suite: 0 of 9\n"), "{}", stdout(&o));
    // The baseline harness's own per-item file pairs as well.
    let o = run(&["compare", "--baseline", path(&a.join("gsm8k.jsonl")), "--candidate", path(&b)]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(stdout(&o).contains("## GSM8K (paired by idx)"), "{}", stdout(&o));
}

/// A child process killed through its handle when the test ends, however it ends.
struct Reaped(Child);

impl Drop for Reaped {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn mock_serve_prints_its_url_and_serves_the_harness() {
    let child = command().args(["mock-serve", "--port", "0", "--chunk-ms", "1"]).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
    let mut child = Reaped(child);
    let mut line = String::new();
    BufReader::new(child.0.stdout.take().unwrap()).read_line(&mut line).unwrap();
    let url = line.trim();
    assert!(url.starts_with("http://127.0.0.1:"), "{line}");
    let o = run(&["needle", "--url", url, "--gate"]);
    assert!(stdout(&o).contains("3 / 3"), "{}", stdout(&o));
    assert_eq!(code(&o), 4, "a dry run is never judged: {}", stderr(&o));
    assert!(stderr(&o).contains("G-A2 not judged") && stderr(&o).contains("the server runs mock / mock"), "{}", stderr(&o));
}

#[test]
fn prompts_and_usage_errors() {
    let o = run(&["prompt"]);
    assert_eq!(code(&o), 0);
    assert_eq!(stdout(&o), prompts::bench_prompt(), "the bench prompt, byte for byte");
    let o = run(&["prompt", "--info"]);
    assert!(stdout(&o).starts_with("bytes 14133 · chars 13892 · "), "{}", stdout(&o));
    let o = run(&["prompt", "--needle", "2", "--info"]);
    assert!(stdout(&o).contains(&prompts::fingerprint(&prompts::needle_case(2).text)), "{}", stdout(&o));
    assert_eq!((code(&run(&["prompt", "--suite", "15", "--info"])), code(&run(&["prompt", "--suite", "16"]))), (0, 2));
    for kind in &prompts::KINDS {
        assert_eq!(stdout(&run(&["prompt", "--kind", kind.name])), kind.prompt());
        let info = stdout(&run(&["prompt", "--kind", kind.name, "--info"]));
        assert!(info.contains(kind.blake3_16) && info.contains(&format!("with the answer begun: {:?}", kind.start)), "{info}");
    }
    let o = run(&["prompt", "--kind", "poem"]);
    assert!(code(&o) == 2 && stderr(&o).contains("one of edit, json, quote, prose, code"), "{}", stderr(&o));
    assert_eq!(code(&run(&["decode"])), 2, "--url is required");
    for extra in ["[1]", r#"{"max_tokens": 8}"#, r#"{"temperature": 1}"#, r#"{"max_completion_tokens": 8}"#] {
        for command in ["decode", "needle"] {
            let o = run(&[command, "--url", "http://127.0.0.1:9", "--extra-body", extra]);
            assert_eq!(code(&o), 2, "{command} {extra} is checked before connecting: {}", stderr(&o));
        }
    }
    for bad in [["--concurrency", "0"], ["--warm-passes", "0"], ["--max-tokens", "1"], ["--temperatures", "-1"]] {
        assert_eq!(code(&run(&["decode", "--url", "http://127.0.0.1:9", bad[0], bad[1]])), 2, "{bad:?} is checked before connecting");
    }
    let dir = tempfile::tempdir().unwrap();
    // A suite that would leave a gate out unsaid is refused before the first request.
    let o = run(&["suite", "--url", "http://127.0.0.1:9", "--out-dir", path(dir.path()), "--gate"]);
    assert!(code(&o) == 2 && stderr(&o).contains("--gate judges G-Q1 too"), "{}", stderr(&o));
    let o = run(&["suite", "--url", "http://127.0.0.1:9", "--out-dir", path(dir.path()), "--gate", "--skip-gsm8k"]);
    assert!(code(&o) == 1 && stderr(&o).contains("cannot connect"), "{}", stderr(&o));
    assert_eq!(code(&run(&["report", path(&dir.path().join("missing.json"))])), 2);
    // A port nothing listens on.
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let o = run(&["needle", "--url", &format!("http://127.0.0.1:{port}")]);
    assert_eq!(code(&o), 1, "{}", stderr(&o));
}

#[test]
fn what_would_measure_nothing_is_refused_before_connecting() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir(dir.path().join("spark_real_bench")).unwrap();
    let (here, ds) = (path(dir.path()), dataset(dir.path(), &[true]));
    let gsm = ["gsm8k", "--dataset", path(&ds)];
    let real = ["real-bench", "--harness", here, "--out-dir", here];
    for (command, bad) in [
        (&["needle"][..], &["--request-timeout", "0"][..]),
        (&["needle"], &["--max-tokens", "0"]),
        (&["decode"], &["--concurrency", "4,1,4"]),
        (&["decode"], &["--temperatures", "0,0.6,0.0"]),
        (&["suite", "--out-dir", here], &["--batch-concurrency", "4,4"]),
        (&gsm, &["--gsm8k-limit", "0"]),
        (&gsm, &["--gsm8k-limit", "1", "--gsm8k-concurrency", "0"]),
        (&gsm, &["--gsm8k-limit", "1", "--gsm8k-max-tokens", "0"]),
        (&real, &["--runs", "0"]),
        (&real, &["--max-tokens", "0"]),
        (&["load"], &["--rate", "1e-20"]),
    ] {
        let o = run(&[command, &["--url", "http://127.0.0.1:9"], bad].concat());
        assert!(code(&o) == 2 && stderr(&o).contains(bad[bad.len() - 2]), "{command:?} {bad:?}: {} {}", code(&o), stderr(&o));
    }
    // Nor is a suite that has everything skipped a suite that passed.
    let o = run(&["suite", "--out-dir", here, "--url", "http://127.0.0.1:9", "--skip-decode", "--skip-batch", "--skip-needle"]);
    assert!(code(&o) == 2 && stderr(&o).contains("nothing left to run"), "{} {}", code(&o), stderr(&o));
    // A mock without a slot would let every request wait for ever, and one that reads no token a second would never answer.
    for bad in [["--slots", "0"], ["--prefill-tok-s", "0"]] {
        let child = command().arg("mock-serve").args(bad).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
        let mut child = Reaped(child);
        let mut line = String::new();
        BufReader::new(child.0.stdout.take().unwrap()).read_line(&mut line).unwrap();
        assert!(line.is_empty() && child.0.wait().unwrap().code() == Some(2), "{bad:?}: it serves on {line}");
    }
}

#[test]
fn a_url_or_a_key_that_cannot_be_used_is_a_usage_error() {
    for (url, why) in [
        ("https://h:1", "only http:// is spoken here"),
        ("http://h:0", "not a port"),
        ("http://::1", "in brackets"),
        ("http://h:1/v1?x=1", "has no place in the URL"),
        ("http://me:sekrit@h:1", "--api-key"),
    ] {
        let o = run(&["needle", "--url", url]);
        assert!(code(&o) == 2 && stderr(&o).contains(why) && !stderr(&o).contains("sekrit"), "{url}: {} {}", code(&o), stderr(&o));
    }
    let o = run(&["needle", "--url", "http://127.0.0.1:9", "--api-key", "sekrit\n"]);
    assert!(code(&o) == 2 && stderr(&o).contains("the API key") && !stderr(&o).contains("sekrit"), "{} {}", code(&o), stderr(&o));
}

#[test]
fn a_temperature_of_minus_zero_is_zero() {
    let m = MockServer::start(quick(), 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("decode.json");
    let o = run(&short(&m.url(), &["--temperatures=-0", "--out", path(&out)]));
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert_eq!((keys(&read_json(&out)), m.bodies()[0]["temperature"].to_string()), (vec!["c1_t0"], "0.0".to_string()));
}

/// An output whose reader has gone, as behind `| head`.
#[cfg(unix)]
fn closed() -> Stdio {
    let (ours, _) = std::os::unix::net::UnixStream::pair().unwrap();
    Stdio::from(std::os::fd::OwnedFd::from(ours))
}

#[cfg(unix)]
#[test]
fn a_reader_that_has_left_costs_neither_the_files_nor_the_exit_code() {
    let o = command().arg("prompt").stdout(closed()).output().unwrap();
    assert_eq!((code(&o), stderr(&o).as_str()), (0, ""));

    let m = MockServer::start(MockConfig { chatty_needle: true, ..quick() }, 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str| dir.path().join(name);
    let needle = |out: &Path| {
        let mut c = command();
        c.args(["needle", "--url", &m.url(), "--gate", "--out", path(out)]).stdout(closed());
        c
    };
    let o = needle(&file("a.json")).output().unwrap();
    assert!(code(&o) == 8 && stderr(&o).contains("G-A2 fail: 0 / 3") && file("a.json").exists(), "{} {}", code(&o), stderr(&o));
    let o = needle(&file("b.json")).stderr(closed()).output().unwrap();
    assert!(code(&o) == 8 && file("b.json").exists(), "nor does one that has left the progress: {}", code(&o));

    let (empty, kept) = (file("empty.json"), file("kept.json"));
    std::fs::write(&empty, r#"{"tool": "prod-bench", "kind": "decode", "config": {"prompts": "suite"}, "results": {"settings": []}}"#).unwrap();
    let m = MockServer::start(MockConfig { chunk_ms: 0, ..quick() }, 0).unwrap();
    let matrix = ["matrix", "--url", &m.url(), "--concurrency", "1", "--k", "2", "--reference", path(&empty), "--write-reference", path(&kept)];
    let o = command().args(matrix).stdout(closed()).output().unwrap();
    assert!(code(&o) == 0 && kept.exists(), "{} {}", code(&o), stderr(&o));
}

#[cfg(target_os = "linux")]
#[test]
fn a_full_disk_costs_the_file_it_is_about_and_is_said() {
    let m = MockServer::start(quick(), 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let (ds, out, md) = (dataset(dir.path(), &[true, true]), dir.path().join("gsm8k.json"), dir.path().join("needle.md"));
    let o = run(&["gsm8k", "--url", &m.url(), "--dataset", path(&ds), "--gsm8k-limit", "2", "--out-jsonl", "/dev/full", "--out", path(&out)]);
    assert!(code(&o) == 1 && stderr(&o).contains("error: /dev/full: "), "rows that are not there are no success: {} {}", code(&o), stderr(&o));
    assert!(stdout(&o).contains("2 / 2") && read_json(&out)["results"]["summary"]["n"] == 2, "the rest is: {}", stdout(&o));

    let o = run(&["needle", "--url", &m.url(), "--out", "/dev/full", "--out-md", path(&md), "--gate"]);
    assert!(code(&o) == 1 && stderr(&o).contains("error: /dev/full: ") && stderr(&o).contains("G-A2 pass"), "{} {}", code(&o), stderr(&o));
    assert!(stdout(&o).contains("3 / 3") && md.exists(), "{}", stdout(&o));
    let o = command().args(["prompt"]).stdout(std::fs::File::options().write(true).open("/dev/full").unwrap()).output().unwrap();
    assert!(code(&o) == 1 && stderr(&o).starts_with("prod-bench: error: stdout: "), "{} {}", code(&o), stderr(&o));

    // One file of a suite.
    let all = dir.path().join("suite");
    std::fs::create_dir(&all).unwrap();
    std::os::unix::fs::symlink("/dev/full", all.join("needle.json")).unwrap();
    let suite = ["suite", "--skip-decode", "--skip-batch", "--gsm8k-dataset", path(&ds), "--gsm8k-limit", "2", "--out-dir", path(&all)];
    let o = run(&[&suite[..], &["--url", &m.url()]].concat());
    assert!(code(&o) == 1 && stderr(&o).contains("needle.json: "), "{} {}", code(&o), stderr(&o));
    assert!(stdout(&o).contains("3 / 3") && stdout(&o).contains("2 / 2"), "{}", stdout(&o));
    assert!(["gsm8k.jsonl", "gsm8k.json", "report.md"].iter().all(|f| all.join(f).exists()));
}

#[cfg(unix)]
#[test]
fn a_real_bench_run_whose_file_cannot_be_written_is_reported_all_the_same() {
    let m = MockServer::start(quick(), 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out");
    let python = harness(dir.path(), 22);
    // While the first run goes on, something takes the place its result was to have.
    let script = std::fs::read_to_string(&python).unwrap() + "if [ $(wc -l < calls) -eq 1 ]; then mkdir \"${2%.run.json}.json\"; fi\n";
    std::fs::write(&python, script).unwrap();
    let real = ["real-bench", "--harness", path(dir.path()), "--python", path(&python), "--out-dir", path(&out), "--runs", "2"];
    let o = run(&[&real[..], &["--url", &m.url()]].concat());
    assert!(code(&o) == 1 && stderr(&o).contains("real-bench-1.json: "), "{} {}", code(&o), stderr(&o));
    assert!(stdout(&o).matches("## spark-real-bench").count() == 2 && out.join("real-bench-2.json").is_file(), "{}", stdout(&o));
}

#[test]
fn where_a_result_cannot_go_is_said_before_the_first_request() {
    let m = MockServer::start(quick(), 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let ds = dataset(dir.path(), &[true]);
    // A file where a directory would have to be, and a directory where the file would.
    let (below, itself) = (ds.join("x.json"), dir.path().to_path_buf());
    let below = path(&below);
    // Nothing is there, and nothing can be: no file has so long a name.
    let never = itself.join("x".repeat(300));
    let (taken, harness) = (itself.join("suite"), itself.join("harness"));
    std::fs::create_dir_all(taken.join("gsm8k.jsonl")).unwrap();
    std::fs::create_dir_all(harness.join("spark_real_bench")).unwrap();
    let load = ["load", "--requests", "2", "--edge-requests", "0", "--rate", "100", "--prompt-tokens", "150", "--shared", "0", "--max-tokens", "8"];
    for args in [
        &["needle", "--out", below][..],
        &["needle", "--out-md", path(&itself)],
        &["decode", "--concurrency", "1", "--max-tokens", "8", "--out", below],
        &["gsm8k", "--dataset", path(&ds), "--gsm8k-limit", "1", "--out", below],
        &["matrix", "--concurrency", "1", "--k", "2", "--max-tokens", "8", "--out", below],
        &["suite", "--skip-decode", "--skip-batch", "--out-dir", below],
        &["suite", "--skip-decode", "--skip-batch", "--gsm8k-dataset", path(&ds), "--gsm8k-limit", "1", "--out-dir", path(&taken)],
        &["real-bench", "--harness", path(&harness), "--out-dir", below],
        &["needle", "--out", path(&never)],
        &[&load[..], &["--out", below]].concat(),
    ] {
        let o = run(&[args, &["--url", &m.url()]].concat());
        assert!(code(&o) == 1 && stderr(&o).contains(path(&itself)), "{args:?}: {} {}", code(&o), stderr(&o));
        assert_eq!(m.requests(), 0, "{args:?}");
    }
    // To ask changes nothing: no empty file is left, and one that was there holds what it held.
    let (new, old) = (itself.join("new.json"), itself.join("old.json"));
    std::fs::write(&old, "a result").unwrap();
    for out in [&new, &old] {
        let o = run(&["needle", "--url", &m.url(), "--out", path(out), "--out-md", path(&itself)]);
        assert!(code(&o) == 1 && m.requests() == 0, "{} {}", code(&o), stderr(&o));
    }
    assert!(!new.exists() && std::fs::read_to_string(&old).unwrap() == "a result");
}

#[test]
fn a_batch_larger_than_the_prompts_is_measured_and_never_kept() {
    let m = MockServer::start(MockConfig { max_concurrency: 32, chunk_ms: 0, ..quick() }, 0).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let kept = dir.path().join("kept.json");
    let args = ["matrix", "--url", &m.url(), "--concurrency", "17", "--k", "2", "--max-tokens", "256"];
    let o = run(&[&args[..], &["--write-reference", path(&kept)]].concat());
    assert!(code(&o) == 2 && stderr(&o).contains("17 streams on 16 suite prompts") && m.requests() == 0, "{} {}", code(&o), stderr(&o));
    let o = run(&[&args[..], &["--warm-passes", "1"]].concat());
    assert!(code(&o) == 4 && stdout(&o).contains("c17_t0_suite_k2"), "{} {}", code(&o), stderr(&o));
    // Whoever watches the run is told as well: the setting's name still says "suite".
    assert!(stderr(&o).contains("c17_t0_suite_k2: 17 streams on 16 suite prompts: some of them share one"), "{}", stderr(&o));
}

#[test]
fn a_matrix_reference_can_be_kept_for_mxfp4() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("matrix.json");
    let raw = dir.path().join("result.json");
    let server = |recipe: &str, delay| {
        MockServer::start(MockConfig { recipe: recipe.into(), first_token_ms: 10 * delay, chunk_ms: delay, tokens_per_chunk: 3, ..quick() }, 0).unwrap()
    };
    let other = server(GATE_RECIPE, 0);
    for streams in ["1", "1,2"] {
        let save = server("mxfp4", 2);
        let args = ["--concurrency", streams, "--k", "2"];
        let matrix = |m: &MockServer, extra: &[&str]| run(&[&["matrix", "--url", &m.url()], &args[..], extra].concat());
        let o = matrix(&save, &["--write-reference", path(&file), "--out", path(&raw)]);
        assert_eq!(code(&o), 0, "{} requests: {}", save.requests(), stderr(&o));
        let with = ["--reference", path(&file)];
        let o = matrix(&server("mxfp4", 0), &with);
        assert_eq!(code(&o), 0, "{}\n{}", stderr(&o), stdout(&o));
        let o = matrix(&other, &with);
        assert_eq!((code(&o), other.requests()), (2, 0), "{}", stderr(&o));
    }

    let mut result = read_json(&raw);
    result["results"]["again"] = json!([result["results"]["settings"][1]]);
    result["results"]["again"][0]["summary"]["conformance"]["ok"] = json!(false);
    let diff = |e: &Value| {
        std::fs::write(&raw, e.to_string()).unwrap();
        code(&run(&["diff", "--gate", "--before", path(&file), "--after", path(&raw)]))
    };
    assert_eq!(diff(&result), 4);
    result["results"]["again"][0]["summary"]["as_solo"]["differing"] = json!(1);
    assert_eq!(diff(&result), 8, "wrong text still counts when the timings do not");
}
