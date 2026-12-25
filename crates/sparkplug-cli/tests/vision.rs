//! `--vision` through the binary, on the reference backend: the encoder written with a conversion and added to an
//! artifact, a server that answers about a picture and tells two apart, and what is refused.
mod common;

use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Duration;

use common::{bin, code, http_post, metric, run, s, stderr, stdout, Server};
use serde_json::{json, Value};
use sparkplug_cuda::vision::VisionMemory;
use sparkplug_format::fixture::vision::write_checkpoint;
use sparkplug_format::fixture::D;

/// Two PNG files of 16 by 16 pixels, which the tiny encoder makes 2 by 2 tokens of.
const PICTURES: [&str; 2] = [
    "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAHUlEQVR42mNkYGgQZGAgHrEwCDKQBEY1jGoYOhoAYV0CvPeBzIwAAAAASUVORK5CYII=",
    "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAHklEQVR42mP8r8HwnoEExMLAwMlAChjVMKph6GgAADztD+22WTIlAAAAAElFTkSuQmCC",
];

struct Made {
    _dir: tempfile::TempDir,
    /// The model without its encoder, with it, and the first with the encoder added.
    plain: PathBuf,
    whole: PathBuf,
    added: PathBuf,
}

fn made() -> &'static Made {
    static M: OnceLock<Made> = OnceLock::new();
    M.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let (paths, encoder) = write_checkpoint(dir.path(), 7).unwrap();
        let at = |name: &str| dir.path().join(name);
        let made = Made { plain: at("plain.splug"), whole: at("whole.splug"), added: at("added.splug"), _dir: dir };
        let convert = |args: &[&str]| {
            let o = run(&[&["convert"], args, &["--reproducible", "--threads", "2"]].concat());
            assert_eq!(code(&o), 0, "{}", stderr(&o));
            stdout(&o)
        };
        let from = ["--from-safetensors", s(&paths.checkpoint), "--shortlist", s(&paths.shortlist), "--recipe", "mxfp4"];
        convert(&[&from[..], &["-o", s(&made.plain)]].concat());
        convert(&[&from[..], &["-o", s(&made.whole), "--vision"]].concat());
        let said = convert(&["--base", s(&made.plain), "--vision-from", s(&encoder), "-o", s(&made.added)]);
        assert!(said.contains("of them the image encoder's") && said.contains("verified: "), "{said}");
        made
    })
}

fn ask(picture: usize) -> String {
    let url = format!("data:image/png;base64,{}", PICTURES[picture]);
    let content = json!([{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "What is this?"}]);
    json!({"model": "nemochonk-nano", "messages": [{"role": "user", "content": content}], "max_tokens": 16, "temperature": 0,
           "logprobs": true, "top_logprobs": 2})
    .to_string()
}

fn choice(srv: &Server, picture: usize) -> Value {
    let (status, answer) = http_post(&srv.addr, "/v1/chat/completions", &ask(picture));
    assert_eq!(status, 200, "{answer}");
    let answer: Value = serde_json::from_str(&answer).unwrap();
    // Two rows of `[IMG] [IMG]` and what ends a row.
    assert_eq!(answer["usage"]["prompt_tokens_details"]["image_tokens"], 6, "{answer}");
    answer["choices"][0].clone()
}

#[test]
fn an_encoder_that_was_added_is_the_one_that_is_written_with_the_model() {
    let m = made();
    for artifact in [&m.plain, &m.whole, &m.added] {
        let o = run(&["convert", "--verify", s(artifact)]);
        assert_eq!(code(&o), 0, "{}", stderr(&o));
    }
    let [plain, whole, added] = [&m.plain, &m.whole, &m.added].map(|p| std::fs::metadata(p).unwrap().len());
    assert!(whole > plain && added > plain);
    // The provenance of the two files differs; what they say about the pictures does not.
    // With one slot, so that every picture comes to the place of the one before.
    let serve = |artifact: &PathBuf, budget: &str| {
        let flags = ["--vision", "--vision-cache-budget", budget, "--slots", "1", "--max-concurrency", "1"];
        Server::try_start_on(artifact, &flags).unwrap_or_else(|(code, log)| panic!("{code:?}: {log}"))
    };
    // The second has every picture encoded, however often it comes.
    let (one, other) = (serve(&m.whole, "1MiB"), serve(&m.added, "0"));
    let answers = [0, 1].map(|picture| choice(&one, picture));
    assert_eq!(answers, [0, 1].map(|picture| choice(&other, picture)));
    assert_ne!(answers[0], answers[1], "two pictures of one size");
    // The first again, right behind the second in the same place.
    assert_eq!([choice(&one, 0), choice(&other, 0)], [answers[0].clone(), answers[0].clone()]);
    let pages = [&one, &other].map(|srv| srv.get("/metrics").1);
    let of = |name: &str| pages.each_ref().map(|page| metric(page, &format!("sparkplug_{name}")).unwrap_or_else(|| panic!("no {name}: {page}")));
    assert_eq!(of("pictures_encoded_total"), [2.0, 3.0]);
    assert_eq!((of("picture_cache_hits_total"), of("picture_cache_misses_total")), ([1.0, 0.0], [2.0, 0.0]));
    // Four rows of BF16 for each of the two.
    assert_eq!(of("picture_cache_bytes"), [(2 * 4 * 2 * D) as f64, 0.0]);
    let plan = of("memory_plan_bytes{part=\"vision\"}");
    assert!(plan[1] > 0.0 && plan[0] - plan[1] == (1 << 20) as f64, "the budget is in the plan: {plan:?}");
}

/// The plan has the encoder's memory and both budgets, the live page has the same three and what is held of them, and the
/// settings are the flags'. The refusals name the flag that was given.
#[test]
fn the_plan_the_page_and_the_refusals_go_by_the_flags() {
    let m = made();
    let start = |flags: &[&str]| {
        let all = [&["--vision", "--dashboard", "--slots", "1", "--max-concurrency", "1"], flags].concat();
        Server::try_start_on(&m.whole, &all).unwrap_or_else(|(code, log)| panic!("{code:?}: {log}"))
    };
    let of = |page: &str, name: &str| metric(page, &format!("sparkplug_{name}")).unwrap_or_else(|| panic!("no {name}: {page}"));
    let json = |srv: &Server, path: &str| -> Value { serde_json::from_str(&srv.get(path).1).unwrap() };

    let srv = start(&["--vision-cache-budget", "3MiB", "--vision-request-budget", "5MiB", "--vision-max-new-pictures", "1"]);
    choice(&srv, 0);
    let page = srv.get("/metrics").1;
    let cfg = sparkplug_format::fixture::vision::config();
    let side = cfg.max_image_size as u64;
    let (tokens, pixels) = ((side / 8).pow(2), side.pow(2));
    let encoder = VisionMemory::of(&cfg, side as usize / 4 * (side as usize / 4)).total() + tokens * (2 * D as u64 + 4);
    let (kept, requests) = (3 << 20, (5 << 20) + 12 * pixels);
    assert_eq!(of(&page, "memory_plan_bytes{part=\"vision\"}"), (encoder + kept + requests) as f64);
    let gauges = ["picture_cache_budget_bytes", "picture_request_budget_bytes", "picture_max_new", "picture_max_pixels", "picture_request_bytes"];
    assert_eq!(gauges.map(|name| of(&page, name)), [kept, 5 << 20, 1, pixels, 0].map(|v| v as f64));

    let memory = json(&srv, "/debug/memory");
    let rows = memory["memory"]["rows"].as_array().unwrap();
    let row = |id: &str| rows.iter().find(|r| r["id"] == id).map(|r| [&r["reserved_bytes"], &r["used_bytes"]].map(|b| b.as_u64().unwrap()));
    assert_eq!(row("image_encoder"), Some([encoder; 2]));
    assert_eq!(row("picture_rows").map(|r| r[0]), Some(kept));
    assert_eq!(row("picture_requests").map(|r| r[0]), Some(requests));
    let about = rows.iter().filter(|r| ["image", "picture"].iter().any(|word| r["id"].as_str().unwrap().contains(word)));
    assert_eq!(about.map(|r| r["reserved_bytes"].as_u64().unwrap()).collect::<Vec<_>>(), [encoder, kept, requests], "once each: {memory}");
    let config = json(&srv, "/debug/config");
    let want = json!({"max_pixels": 1_073_296, "cache_budget": kept, "max_new_pictures": 1, "request_budget": 5 << 20});
    assert_eq!(config["vision"], want);

    // Two pictures that are new to the server, and it reads one.
    let url = |i: usize| json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", PICTURES[i])}});
    let both = json!({"model": "nemochonk-nano", "messages": [{"role": "user", "content": [url(0), url(1)]}], "max_tokens": 1}).to_string();
    let other = start(&["--vision-max-new-pictures", "1"]);
    let (status, answer) = http_post(&other.addr, "/v1/chat/completions", &both);
    assert!(status == 400 && answer.contains("read 2 pictures") && answer.contains("`--vision-max-new-pictures`"), "{answer}");
    let small = start(&["--vision-request-budget", "100"]);
    let (status, answer) = http_post(&small.addr, "/v1/chat/completions", &both);
    assert!(status == 400 && answer.contains("50 are the most for one") && answer.contains("`--vision-request-budget`"), "{answer}");

    // Without the flag nothing of it is there.
    let blind = Server::try_start_on(&m.whole, &["--dashboard"]).unwrap_or_else(|(code, log)| panic!("{code:?}: {log}"));
    assert_eq!(json(&blind, "/debug/config")["vision"], Value::Null);
    let page = blind.get("/debug/memory").1;
    assert!(!page.contains("image_encoder") && !page.contains("picture"), "{page}");
}

/// `--kv-pool` (ADR-017) with `--vision`: a conversation about a picture that has lost its slot comes back out of its
/// pages, and the encoder has nothing to do for it. The plan has room for the pool and the encoder, as `doctor` says.
#[test]
fn a_picture_comes_back_from_the_pool_that_the_slots_share() {
    let m = made();
    let flags = ["--vision", "--vision-cache-budget", "0", "--slots", "1", "--max-concurrency", "1"];
    let pooled = [&flags[..], &["--kv-pool", "2048"]].concat();
    let serve = |flags: &[&str]| Server::try_start_on(&m.added, flags).unwrap_or_else(|(code, log)| panic!("{code:?}: {log}"));
    let (own, shared) = (serve(&flags), serve(&pooled));
    let turns = [0, 1, 0, 1, 1];
    let answers = [&own, &shared].map(|srv| turns.map(|picture| choice(srv, picture)));
    assert_eq!(answers[0], answers[1]);
    let pages = [&own, &shared].map(|srv| srv.get("/metrics").1);
    let of = |name: &str| pages.each_ref().map(|page| metric(page, &format!("sparkplug_{name}")).unwrap_or_else(|| panic!("no {name}: {page}")));
    assert_eq!(of("pictures_encoded_total"), [4.0, 2.0], "one slot holds the last of them, and the pool both");
    assert_eq!((of("kv_pool_pages"), of("kv_pool_published"), of("kv_pool_evictions_total")), ([0.0, 8.0], [0.0, 1.0], [0.0, 0.0]));

    let o = run(&[&["doctor", "--json", s(&m.added), "--port", "0", "--max-context", "1024", "--checkpoint-budget", "64MiB"], &pooled[..]].concat());
    let report: Value = serde_json::from_slice(&o.stdout).unwrap_or_else(|e| panic!("{e}: {}", stderr(&o)));
    let plan = &report["checks"].as_array().unwrap().iter().find(|c| c["check"] == "memory").unwrap()["data"];
    let parts = ["weights", "slots", "checkpoints", "ram_tier", "ssd_cache", "scratch", "vision"];
    let planned = parts.map(|part| (plan[format!("{part}_bytes")].as_f64().unwrap(), of(&format!("memory_plan_bytes{{part=\"{part}\"}}"))));
    assert!(planned.iter().all(|(doctor, server)| *doctor == server[1]), "{planned:?}");
    assert_eq!(plan["needed_bytes"].as_f64(), Some(planned.iter().map(|p| p.0).sum()));
    let [slots, vision] = [planned[1].1, planned[6].1];
    assert!(
        vision[0] > 0.0 && vision[0] == vision[1] && slots[0] < slots[1],
        "the pool has room for two slots: {slots:?}, and the encoder is the same: {vision:?}"
    );
}

#[test]
fn a_server_without_the_flag_does_not_know_that_there_is_an_encoder() {
    let m = made();
    for artifact in [&m.plain, &m.added] {
        let srv = Server::try_start_on(artifact, &[]).unwrap_or_else(|(code, log)| panic!("{code:?}: {log}"));
        let (status, answer) = http_post(&srv.addr, "/v1/chat/completions", &ask(0));
        assert_eq!(status, 400);
        assert!(answer.contains("unsupported_content") && answer.contains("image_url content parts are not served: text only"), "{answer}");
        let page = srv.get("/metrics").1;
        assert!(!page.contains("vision") && !page.contains("picture"), "{page}");
    }
}

#[test]
fn vision_without_an_encoder_is_a_wrong_artifact_and_says_what_to_do() {
    let m = made();
    let (status, log) = Server::try_start_on(&m.plain, &["--vision"]).err().expect("no server");
    assert_eq!(status, Some(3), "{log}");
    assert!(log.contains("--vision-from"), "{log}");
    let o = run(&["run", s(&m.plain), "--vision", "-p", "hi", "--max-tokens", "1"]);
    assert_eq!(code(&o), 3, "{}", stderr(&o));
    // The variable of the environment file is the same switch, and `0` is off.
    let with = |value: &str| bin().args(["run", s(&m.plain), "-p", "hi", "--max-tokens", "1"]).env("SPARKPLUG_VISION", value).output().unwrap();
    assert_eq!((code(&with("1")), code(&with("0"))), (3, 0));
}

/// A PNG file whose palette has four bytes, where a colour is three: the decoder panics. That raised a counter which
/// alerts go by, and anybody can send such a file.
#[test]
fn a_file_that_stops_its_decoder_is_no_panic_of_the_server() {
    const DAMAGED: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAMAAAAoyzS7AAAABFBMVEUBAgMEI9uKqwAAAApJREFUeJxjYAAAAAIAAUivpHEAAAAASUVORK5CYII=";
    let mut srv = Server::try_start_on(&made().whole, &["--vision"]).unwrap_or_else(|(code, log)| panic!("{code:?}: {log}"));
    let request = ask(0).replace(PICTURES[0], DAMAGED);
    for _ in 0..3 {
        let (status, answer) = http_post(&srv.addr, "/v1/chat/completions", &request);
        assert!(status == 400 && answer.contains("its file is damaged"), "{status}: {answer}");
    }
    let page = srv.get("/metrics").1;
    let counted = ["engine", "http", "background"].map(|place| metric(&page, &format!("sparkplug_panics_total{{where=\"{place}\"}}")));
    assert_eq!(counted, [Some(0.0); 3]);
    choice(&srv, 0);
    srv.signal(libc::SIGTERM);
    assert_eq!(srv.wait(Duration::from_secs(60)), Some(0), "{:?}", srv.log);
    assert!(!srv.log.iter().any(|line| line.contains("panicked")), "{:?}", srv.log);
}

#[test]
fn run_answers_about_a_file_as_the_server_does() {
    let m = made();
    let dir = tempfile::tempdir().unwrap();
    let files = [0, 1].map(|i| {
        let file = dir.path().join(format!("{i}.png"));
        std::fs::write(&file, decoded(PICTURES[i])).unwrap();
        file
    });
    let with = |more: &[&str]| run(&[&["run", s(&m.added), "-p", "What is this?", "--max-tokens", "16", "--temperature", "0", "--json"], more].concat());
    let said = |more: &[&str]| -> Value {
        let o = with(more);
        assert_eq!(code(&o), 0, "{}", stderr(&o));
        serde_json::from_slice(&o.stdout).unwrap()
    };
    let srv = Server::try_start_on(&m.added, &["--vision"]).unwrap_or_else(|(code, log)| panic!("{code:?}: {log}"));
    for (i, file) in files.iter().enumerate() {
        let v = said(&["--vision", "--image", s(file)]);
        let (_, answer) = http_post(&srv.addr, "/v1/chat/completions", &ask(i));
        let served: Value = serde_json::from_str(&answer).unwrap();
        for count in ["prompt_tokens", "completion_tokens"] {
            assert_eq!(v["usage"][count], served["usage"][count], "{count} of file {i}");
        }
    }
    assert_ne!(said(&["--vision", "--image", s(&files[0])])["token_ids"], said(&["--vision", "--image", s(&files[1])])["token_ids"]);
    // Two of them are 6 tokens more.
    let two = said(&["--vision", "--image", s(&files[0]), "--image", s(&files[1])]);
    assert_eq!(two["usage"]["prompt_tokens"], json!(said(&["--vision", "--image", s(&files[0])])["usage"]["prompt_tokens"].as_u64().unwrap() + 6));

    std::fs::write(&files[1], b"GIF89a").unwrap();
    let nowhere = dir.path().join("none.png");
    for (args, want, says) in [
        (vec!["--image", s(&files[0])], 2, "--image needs --vision"),
        (vec!["--vision", "--image", s(&files[1])], 2, "neither a PNG nor a JPEG"),
        (vec!["--vision", "--image", s(&nowhere)], 6, "none.png"),
        (vec!["--vision", "--image", s(&files[0]), "--raw"], 2, "--raw"),
    ] {
        let o = with(&args);
        assert_eq!(code(&o), want, "{args:?}: {}", stderr(&o));
        assert!(stderr(&o).contains(says), "{args:?}: {}", stderr(&o));
    }
}

/// The bytes of a text in base64.
fn decoded(text: &str) -> Vec<u8> {
    const DIGITS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let (mut out, mut bits, mut n) = (vec![], 0u32, 0);
    for digit in text.bytes().filter_map(|b| DIGITS.iter().position(|&d| d == b)) {
        (bits, n) = (bits << 6 | digit as u32, n + 6);
        if n >= 8 {
            n -= 8;
            out.push((bits >> n) as u8);
        }
    }
    out
}

#[test]
fn the_size_of_a_picture_and_the_memory_go_by_the_flag() {
    let m = made();
    // 64 pixels are a token of 8 by 8, and the least there is.
    let mut srv = Server::try_start_on(&m.whole, &["--vision", "--vision-max-pixels", "64"]).unwrap_or_else(|(code, log)| panic!("{code:?}: {log}"));
    assert!(srv.line_with("image encoder", Duration::from_secs(1)).is_some(), "{:?}", srv.log);
    let (status, answer) = http_post(&srv.addr, "/v1/chat/completions", &ask(0));
    assert_eq!(status, 200, "{answer}");
    let answer: Value = serde_json::from_str(&answer).unwrap();
    assert_eq!(answer["usage"]["prompt_tokens_details"]["image_tokens"], 2, "{answer}");
}

#[test]
fn doctor_checks_the_encoder_when_vision_is_requested() {
    let m = made();
    let dir = tempfile::tempdir().unwrap();
    let (paths, _) = write_checkpoint(dir.path(), 7).unwrap();
    let params = paths.checkpoint.join("params.json");
    let mut model: Value = serde_json::from_slice(&std::fs::read(&params).unwrap()).unwrap();
    model["vision_encoder"]["image_token_id"] = json!(11);
    std::fs::write(params, model.to_string()).unwrap();
    let wrong = dir.path().join("wrong.splug");
    let o = run(&["convert", "--from-safetensors", s(&paths.checkpoint), "--vision", "--threads", "2", "-o", s(&wrong)]);
    assert_eq!(code(&o), 0, "{}", stderr(&o));

    for (file, want, hint) in [(&m.plain, 3, "--vision-from"), (&wrong, 3, "[IMG]"), (&m.whole, 0, ""), (&m.added, 0, "")] {
        let args = ["doctor", s(file), "--backend", "reference", "--checkpoint-budget", "1MiB", "--port", "0", "--json"];
        for via_env in [false, true] {
            let mut cmd = bin();
            cmd.args(args);
            if via_env {
                cmd.env("SPARKPLUG_VISION", "1");
            } else {
                cmd.arg("--vision");
            }
            let o = cmd.output().unwrap();
            let v: Value = serde_json::from_slice(&o.stdout).unwrap();
            assert_eq!(code(&o), want, "{v}");
            if want != 0 {
                let first = v["checks"].as_array().unwrap().iter().find(|c| c["status"] == "fail").unwrap();
                assert_eq!(first["check"], "artifact");
                assert!(first["detail"].as_str().unwrap().contains(hint) && !first["advice"].as_str().unwrap().contains("damaged"), "{v}");
            }
        }
        let off = bin().args(args).env("SPARKPLUG_VISION", "0").output().unwrap();
        assert_eq!(code(&off), 0, "{}", stdout(&off));
    }
    let (status, log) = Server::try_start_on(&wrong, &["--vision"]).err().expect("no server");
    assert_eq!(status, Some(3), "{log}");
    assert!(log.contains("[IMG]"), "{log}");
}
