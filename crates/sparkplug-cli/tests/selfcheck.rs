//! `sparkplug serve --self-check` as a process: known answers from a file, asked for before the server
//! listens, on request, at intervals, after a numeric fault and before a drain.
//!
//! What goes wrong here are the weights. The reference backend reads them where the artifact is mapped, so
//! a test that writes to the file changes what the running server computes. Nothing fails, and no checksum
//! sees it, as none would see the memory of a device go bad.
mod common;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use common::{
    bin, byte_token, chat, chat_with, code, exchange, fixture, http_post, long_answer, metric, request, run, s, spoil, status, stderr, stdout, turn, Server,
};
use serde_json::{json, Value};

const SIGTERM: i32 = 15;
/// Far more than anything here takes; what is not over by then is stuck.
const STUCK: Duration = Duration::from_secs(60);

/// An artifact of its own for each test, and beside it the file that `serve` looks for.
struct Tiny {
    dir: tempfile::TempDir,
    artifact: PathBuf,
    answers: PathBuf,
}

/// The tiny artifact, whose answers nobody has recorded yet.
fn unrecorded() -> Tiny {
    let dir = tempfile::tempdir().unwrap();
    let (artifact, answers) = (dir.path().join("tiny.splug"), dir.path().join("tiny.selfcheck.json"));
    std::fs::copy(&fixture().artifact, &artifact).unwrap();
    Tiny { dir, artifact, answers }
}

/// `serve ARTIFACT --self-check-record FLAGS`: what it says and what it writes.
fn record(t: &Tiny, flags: &[&str]) -> (String, String, Value) {
    let o = bin()
        .args(["serve", s(&t.artifact), "--max-context", "4096", "--checkpoint-budget", "64MiB", "--self-check-record"])
        .args(flags)
        .env("SPARKPLUG_LOG_LEVEL", "info")
        .output()
        .unwrap();
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    (stdout(&o), stderr(&o), read(&t.answers))
}

fn read(file: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap()
}

/// The tiny artifact with its answers, which are recorded once.
fn recorded() -> Tiny {
    static ANSWERS: OnceLock<Vec<u8>> = OnceLock::new();
    let t = unrecorded();
    let answers = ANSWERS.get_or_init(|| {
        let first = unrecorded();
        record(&first, &[]);
        std::fs::read(&first.answers).unwrap()
    });
    std::fs::write(&t.answers, answers).unwrap();
    t
}

fn try_serve(t: &Tiny, flags: &[&str]) -> Result<Server, (Option<i32>, String)> {
    let mut c = bin();
    c.args(["serve", s(&t.artifact), "--port", "0", "--checkpoint-budget", "64MiB"]).args(flags).env("SPARKPLUG_LOG_LEVEL", "info");
    if !flags.contains(&"--max-context") {
        c.args(["--max-context", "4096"]);
    }
    Server::try_start(c)
}

fn serve(t: &Tiny, flags: &[&str]) -> Server {
    try_serve(t, flags).unwrap_or_else(|(code, log)| panic!("serve exited with {code:?} before listening:\n{log}"))
}

fn check_now(srv: &Server) -> (u16, Value) {
    let (status, body) = http_post(&srv.addr, "/selfcheck", "");
    (status, serde_json::from_str(&body).unwrap_or_else(|e| panic!("{e}: {body}")))
}

fn page(srv: &Server, series: &str) -> f64 {
    let page = srv.get("/metrics").1;
    metric(&page, series).unwrap_or_else(|| panic!("no {series} in\n{page}"))
}

fn until(what: &str, mut done: impl FnMut() -> bool) {
    let since = Instant::now();
    while !done() {
        assert!(since.elapsed() < STUCK, "waited {STUCK:?} until {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// It ended with 9, and says at which prompt the check failed.
fn assert_found_out(srv: &mut Server, how: &str) {
    let exit = srv.wait(STUCK);
    let log = srv.log.join("\n");
    assert_eq!(exit, Some(9), "{how}:\n{log}");
    assert!(log.contains("sparkplug: the self-check failed: the answer to the prompt \"counting\" is wrong: token 1 of "), "{how}:\n{log}");
    assert!(!log.contains("\nstopped") && !log.contains("panicked"), "{how}:\n{log}");
}

#[test]
fn what_is_recorded_is_checked_before_the_server_listens() {
    let t = unrecorded();
    let quiet = serve(&t, &[]);
    assert!(quiet.log.iter().any(|l| l.contains("self-check: there are no known answers")), "{}", quiet.log.join("\n"));
    assert!(!quiet.log.iter().any(|l| l.contains("startup self-check")), "{}", quiet.log.join("\n"));
    let (status, v) = check_now(&quiet);
    assert_eq!((status, &v["error"]["code"]), (404, &json!("no_self_check")), "{v}");
    drop(quiet);

    let (said, _, file) = record(&t, &[]);
    let prompts = file["prompts"].as_array().unwrap();
    let names: Vec<_> = prompts.iter().map(|p| p["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["counting", "alphabet", "table", "quotation", "code", "copy"]);
    let tokens: usize = prompts.iter().map(|p| p["tokens"].as_array().unwrap().len()).sum();
    assert_eq!(said, format!("{}: 6 prompts, {tokens} tokens\n", s(&t.answers)));

    let srv = serve(&t, &["--max-concurrency", "4"]);
    let log = srv.log.join("\n");
    assert!(log.contains(&format!("self-check: 6 prompts with known answers in {}", s(&t.answers))), "{log}");
    assert!(log.contains(&format!("self-check passed: 6 prompts, {tokens} tokens in ")), "{log}");
    assert!(log.contains("startup self-check") && log.contains("outside the budget"), "{log}");
    assert_eq!((page(&srv, "sparkplug_self_check_prompts"), page(&srv, "sparkplug_self_checks_total{result=\"passed\"}")), (6.0, 1.0));
    let (status, v) = check_now(&srv);
    assert_eq!((status, &v["status"], &v["prompts"], &v["tokens"]), (200, &json!("passed"), &json!(6), &json!(tokens)), "{v}");
    assert_eq!(page(&srv, "sparkplug_self_checks_total{result=\"passed\"}"), 2.0);
    // It leaves nothing behind that somebody else would find in the prefix cache.
    assert_eq!(chat(&srv, "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,").2, 0);
    drop(srv);

    // A slot that is too short for the long text: the others are checked.
    let short = serve(&t, &["--max-context", "512"]);
    assert!(short.log.iter().any(|l| l.contains("the prompt \"copy\" is left out")), "{}", short.log.join("\n"));
    assert_eq!(page(&short, "sparkplug_self_check_prompts"), 5.0);
    drop(short);
    let off = serve(&t, &["--self-check", "off"]);
    assert_eq!(page(&off, "sparkplug_self_check_prompts"), 0.0);
}

/// Somebody else's prompts, in a file of any name, or behind a link: recording again answers them anew.
#[test]
fn a_file_with_prompts_of_its_own_is_recorded_again() {
    let t = recorded();
    let (mine, target) = (t.dir.path().join("mine.json"), t.dir.path().join("target.json"));
    let mut file = read(&t.answers);
    let mut own = file["prompts"][0].clone();
    (own["name"], own["text"], own["tokens"]) = (json!("own"), json!("my own words"), json!([3]));
    file["prompts"] = json!([own]);
    std::fs::write(&target, file.to_string()).unwrap();
    std::os::unix::fs::symlink(&target, &mine).unwrap();
    let (exit, log) = try_serve(&t, &["--self-check", s(&mine)]).err().expect("the answer in the file is wrong");
    assert_eq!(exit, Some(9), "{log}");
    let o = run(&["serve", s(&t.artifact), "--max-context", "4096", "--checkpoint-budget", "64MiB", "--self-check", s(&mine), "--self-check-record"]);
    assert_eq!((code(&o), stdout(&o)), (0, format!("{}: 1 prompts, 48 tokens\n", s(&mine))), "{}", stderr(&o));
    assert_eq!((&read(&mine)["prompts"][0]["name"], &read(&mine)["prompts"][0]["text"]), (&json!("own"), &json!("my own words")));
    assert!(mine.is_symlink() && read(&target) == read(&mine), "the link stays, and leads to the new answers");
    assert_eq!(page(&serve(&t, &["--self-check", s(&mine)]), "sparkplug_self_check_prompts"), 1.0);
}

/// All checksums of the artifact and all answers come before the file. That there is no place for it is said before them:
/// here there is no artifact, which is what would be said next.
#[test]
fn answers_that_could_not_be_written_are_not_asked_for() {
    let t = unrecorded();
    let record = |artifact: &str, file: &Path| {
        let o = run(&["serve", artifact, "--self-check", s(file), "--self-check-record"]);
        (code(&o), stderr(&o))
    };
    let nowhere = t.dir.path().join("missing/answers.json");
    let says = format!("sparkplug: --self-check-record {}: No such file or directory (os error 2)\n", s(&nowhere));
    assert_eq!(record("/nonexistent.splug", &nowhere), (6, says));
    let (exit, said) = record("/nonexistent.splug", &t.answers);
    assert!(exit == 6 && said.contains("sparkplug: /nonexistent.splug: "), "exit {exit}: {said}");
    let says = format!("sparkplug: --self-check-record {0}: this is also the artifact, and would overwrite it\n", s(&t.artifact));
    assert_eq!(record(s(&t.artifact), &t.artifact), (2, says));
    assert!(std::fs::read(&t.artifact).unwrap() == std::fs::read(&fixture().artifact).unwrap(), "the artifact was changed");
    let names: Vec<_> = std::fs::read_dir(t.dir.path()).unwrap().map(|e| e.unwrap().file_name()).collect();
    assert_eq!(names, ["tiny.splug"], "nothing is left behind");
}

/// The first line of defence is the checksum, and this is the second: the server never listens.
#[test]
fn a_wrong_answer_at_the_start_is_exit_code_9_and_names_the_prompt() {
    let t = recorded();
    let mut file = read(&t.answers);
    let (first, second) = (file["prompts"][2]["tokens"][4].clone(), file["prompts"][2]["tokens"].as_array().unwrap().len());
    let other = json!(first.as_u64().unwrap() ^ 1);
    file["prompts"][2]["tokens"][4] = other.clone();
    std::fs::write(&t.answers, file.to_string()).unwrap();
    for flags in [&[][..], &["--max-concurrency", "8"], &["--mtp-k", "0", "--warmup"]] {
        let (exit, log) = try_serve(&t, flags).err().expect("it listens");
        assert_eq!(exit, Some(9), "{flags:?}: {log}");
        let why = format!("sparkplug: self-check: the answer to the prompt \"table\" is wrong: token 5 of {second} is {first} instead of {other}");
        assert!(log.contains(&why), "{flags:?}: {log}");
    }
}

/// On request, at intervals and before a drain: whoever is served at that time gets an error, and a supervisor
/// the exit code that makes it start another server.
#[test]
fn a_server_that_goes_wrong_ends_with_exit_code_9() {
    let t = recorded();
    let mut srv = serve(&t, &["--self-check-interval", "0"]);
    assert_eq!(check_now(&srv).0, 200);
    let (addr, stream) = (srv.addr.clone(), request("POST", "/v1/chat/completions", &long_answer(3_900, true)));
    let open = std::thread::spawn(move || exchange(&addr, &stream).unwrap());
    until("somebody is served", || page(&srv, "sparkplug_active_requests") == 1.0);
    turn(&t.artifact);
    let (status_, v) = check_now(&srv);
    assert_eq!((status_, &v["error"]["code"], &v["error"]["type"]), (500, &json!("self_check_failed"), &json!("server_error")), "{v}");
    assert!(v["error"]["message"].as_str().unwrap().contains("the prompt \"counting\""), "{v}");
    let open = open.join().unwrap();
    assert!(status(&open) == 200 && open.contains("\"code\":\"device_fault\"") && !open.contains("[DONE]"), "{open}");
    assert_found_out(&mut srv, "on request");
    turn(&t.artifact);

    let mut srv = serve(&t, &["--self-check-interval", "1"]);
    until("it has checked itself again", || page(&srv, "sparkplug_self_checks_total{result=\"passed\"}") >= 2.0);
    turn(&t.artifact);
    assert_found_out(&mut srv, "at intervals");
}

/// A byte that is in none of the known prompts and answers: the weights that read it can go bad, and a check passes.
fn rare(t: &Tiny) -> u8 {
    let file = read(&t.answers);
    let known = file["prompts"].as_array().unwrap();
    let has = |p: &Value, b: u8| p["text"].as_str().unwrap().as_bytes().contains(&b) || p["tokens"].as_array().unwrap().contains(&json!(byte_token(b)));
    (b'!'..=b'~').find(|&b| !b.is_ascii_alphanumeric() && !known.iter().any(|p| has(p, b))).expect("they have everything in them")
}

/// Asks for an answer to so many words and `b`.
fn ask_about(addr: &str, words: usize, b: u8) -> (u16, String) {
    let text = format!("{}{}", "hello ".repeat(words), char::from(b));
    let body = json!({"model": "nemochonk-nano", "max_tokens": 9, "temperature": 0, "messages": [{"role": "user", "content": text}]});
    http_post(addr, "/v1/chat/completions", &body.to_string())
}

fn assert_numeric_fault((status, body): (u16, String)) {
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!((status, &v["error"]["code"], &v["error"]["message"]), (500, &json!("numeric_fault"), &json!("non-finite logits")), "{v}");
}

/// The logits of a request are not numbers: it ends, whoever is served beside it notices nothing, and a moment later the
/// server knows that its answers are still right. Only if that goes on does somebody have to start another one.
#[test]
fn a_request_without_numbers_ends_alone_and_the_server_checks_itself() {
    let t = recorded();
    let mut srv = serve(&t, &["--self-check-interval", "0"]);
    let b = rare(&t);
    spoil(&t.artifact, b);
    for n in 1..=3 {
        let (addr, asked) = (srv.addr.clone(), long_answer(2_500, false));
        let beside = std::thread::spawn(move || http_post(&addr, "/v1/chat/completions", &asked));
        until("somebody is served", || page(&srv, "sparkplug_active_requests") == 1.0);
        assert_numeric_fault(ask_about(&srv.addr, 3, b));
        until("it has checked itself", || page(&srv, "sparkplug_self_checks_total{result=\"passed\"}") == f64::from(1 + n));
        assert!(!beside.is_finished(), "it was not beside all of that");
        assert_eq!((page(&srv, "sparkplug_numeric_faults_total"), srv.get("/healthz").0), (f64::from(n), 200));
        let (status, body) = beside.join().unwrap();
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!((status, &v["choices"][0]["message"]["content"]), (200, &json!("a".repeat(2_500))));
    }

    assert_numeric_fault(ask_about(&srv.addr, 3, b));
    let exit = srv.wait(STUCK);
    let log = srv.log.join("\n");
    assert_eq!(exit, Some(9), "{log}");
    // Of the fourth it may not get to say so: the engine ends with it.
    assert!((3..=4).contains(&log.matches("the logits of a request were not numbers").count()), "{log}");
    assert!(log.contains("sparkplug: the engine failed: non-finite logits, again and again") && !log.contains("\nstopped"), "{log}");
}

/// The same is the first that is seen of an engine that computes wrong: nobody has asked for a check, and no interval is
/// over.
#[test]
fn a_request_without_numbers_gives_a_wrong_engine_away() {
    let t = recorded();
    let mut srv = serve(&t, &["--self-check-interval", "0"]);
    let b = rare(&t);
    turn(&t.artifact);
    chat(&srv, "Nobody has noticed yet.");
    spoil(&t.artifact, b);
    assert_numeric_fault(ask_about(&srv.addr, 3, b));
    assert_found_out(&mut srv, "after a numeric fault");
}

/// The server is told to stop while that request runs. It ends with 0 only if it still gives the right answers: they are
/// asked for before the engine stops, which takes no request after that, also where nothing is saved.
#[test]
fn a_numeric_fault_in_a_drain_is_looked_into_before_the_end() {
    for (wrong, saves) in [(false, false), (false, true), (true, false), (true, true)] {
        let how = format!("wrong {wrong}, --ssd-cache {saves}");
        let t = recorded();
        let cache = t.dir.path().join("prefixes");
        let flags = if saves { vec!["--self-check-interval", "0", "--ssd-cache", s(&cache)] } else { vec!["--self-check-interval", "0"] };
        let mut srv = serve(&t, &flags);
        let b = rare(&t);
        if wrong {
            turn(&t.artifact);
        }
        // An answer of nothing but `b`, which has numbers until the drain has begun.
        let (addr, asked) = (srv.addr.clone(), long_answer(3_500, false).replace(&byte_token(b'a').to_string(), &byte_token(b).to_string()));
        let last = std::thread::spawn(move || http_post(&addr, "/v1/chat/completions", &asked));
        until("it is in the engine", || page(&srv, "sparkplug_active_requests") == 1.0);
        srv.signal(SIGTERM);
        until("the server drains", || srv.get("/healthz").0 == 503);
        spoil(&t.artifact, b);
        if wrong {
            assert_found_out(&mut srv, &how);
        } else {
            let exit = srv.wait(STUCK);
            let log = srv.log.join("\n");
            assert_eq!(exit, Some(0), "{how}:\n{log}");
            assert!(log.matches("self-check passed").count() >= 2 && log.contains("\nstopped"), "{how}:\n{log}");
        }
        assert_numeric_fault(last.join().unwrap());
    }
}

/// A server that is shut down because its answers look odd must not leave them to the next one.
#[test]
fn what_a_wrong_engine_has_saved_is_not_there_for_the_next_one() {
    let t = recorded();
    let cache = t.dir.path().join("prefixes");
    let flags = ["--ssd-cache", s(&cache), "--self-check-interval", "0"];
    let saved = |srv: &Server| page(srv, "sparkplug_ssd_prefix_cache_txns_committed_total");
    let ask = |srv: &Server, text: &str| {
        let before = saved(srv);
        let answer = chat(srv, &text.repeat(8));
        until("it is on the drive", || saved(srv) > before && page(srv, "sparkplug_ssd_prefix_cache_unsaved_slots") == 0.0);
        answer
    };
    const TEXTS: [&str; 3] = ["A tiny model reads the text and writes it back. ", "Said by an engine that is wrong. ", "And another one, after that. "];

    for way in ["on request", "before the drain"] {
        let mut srv = serve(&t, &flags);
        let right = ask(&srv, TEXTS[0]);
        assert_eq!(check_now(&srv).0, 200, "{way}");
        turn(&t.artifact);
        let wrong = [ask(&srv, TEXTS[1]), ask(&srv, TEXTS[2])];
        if way == "on request" {
            assert_eq!(check_now(&srv).0, 500, "{way}");
        } else {
            srv.signal(SIGTERM);
        }
        assert_found_out(&mut srv, way);
        assert!(srv.log.iter().any(|l| l.contains("--ssd-cache: ") && l.contains(" records deleted")), "{way}:\n{}", srv.log.join("\n"));
        turn(&t.artifact);

        let mut srv = serve(&t, &flags);
        let (answer, prompt, cached) = chat(&srv, &TEXTS[0].repeat(8));
        assert_eq!((answer, cached), (right.0, prompt - 1), "{way}: what was saved while the engine was right");
        for (text, wrong) in TEXTS[1..].iter().zip(wrong) {
            let bypass = chat_with(&srv, json!({"max_tokens": 24, "messages": [{"role": "user", "content": text.repeat(8)}], "x_cache": "bypass"}));
            let (answer, prompt, cached) = chat(&srv, &text.repeat(8));
            assert!(cached < 64 && prompt > 64, "{way}: {cached} of {prompt} tokens come from an engine that was wrong");
            assert_eq!(answer, bypass.0, "{way}");
            assert_ne!(answer, wrong.0, "{way}: the test proves nothing");
        }
        srv.signal(SIGTERM);
        assert_eq!(srv.wait(STUCK), Some(0), "{way}:\n{}", srv.log.join("\n"));
        std::fs::remove_dir_all(&cache).unwrap();
    }
}

/// Every slot holds a conversation when the server is told to stop. The engine had no time to save any of them,
/// two are still being answered and get no time either, and the check before the end needs the slots.
#[test]
fn a_restart_costs_no_conversation() {
    let t = recorded();
    let cache = t.dir.path().join("prefixes");
    let flags = ["--ssd-cache", s(&cache), "--max-concurrency", "4", "--shutdown-grace", "0", "--self-check-interval", "0"];
    let text = |who: &str| format!("This is {who}, who has something to say. ").repeat(6);
    let mut srv = serve(&t, &flags);
    let streams = ["Ada", "Ben"].map(|who| {
        let mut body: Value = serde_json::from_str(&long_answer(3_500, true)).unwrap();
        body["messages"][0]["content"] = json!(text(who));
        let (addr, asked) = (srv.addr.clone(), request("POST", "/v1/chat/completions", &body.to_string()));
        std::thread::spawn(move || exchange(&addr, &asked).unwrap())
    });
    until("both are being answered", || page(&srv, "sparkplug_active_requests") == 2.0);
    let answers = ["Cyd", "Dee"].map(|who| chat(&srv, &text(who)).0);
    // An answer that the server ends is there before the engine has given up its slot.
    until("two wait to be saved", || page(&srv, "sparkplug_ssd_prefix_cache_unsaved_slots") == 2.0);
    assert_eq!(page(&srv, "sparkplug_ssd_prefix_cache_txns_committed_total"), 0.0, "the test proves nothing");
    srv.signal(SIGTERM);
    for stream in streams {
        let raw = stream.join().unwrap();
        assert!(raw.contains(r#""code":"shutting_down""#) && !raw.contains("[DONE]"), "{raw}");
    }
    assert_eq!(srv.wait(STUCK), Some(0), "{}", srv.log.join("\n"));
    let log = srv.log.join("\n");
    let last = log.split_once("draining").unwrap().1;
    assert!(last.contains("self-check passed") && !last.contains("is not saved"), "{log}");

    let mut srv = serve(&t, &flags);
    for who in ["Ada", "Ben", "Cyd", "Dee"] {
        let (answer, prompt, cached) = chat(&srv, &text(who));
        assert_eq!(cached, prompt - 1, "{who}");
        assert!(["Ada", "Ben"].contains(&who) || answers.contains(&answer), "{who}: {answer}");
    }
    srv.signal(SIGTERM);
    assert_eq!(srv.wait(STUCK), Some(0), "{}", srv.log.join("\n"));
}

/// The answers of another artifact, or of other settings, say nothing about this server. Found beside the
/// artifact they are passed over; asked for by name they are a mistake.
#[test]
fn answers_that_are_not_meant_for_this_server_are_not_asked_for() {
    let t = recorded();
    let refused = |flags: &[&str], exit: i32, why: &str| {
        let (code, log) = try_serve(&t, flags).err().unwrap_or_else(|| panic!("{flags:?}: it started"));
        assert_eq!(code, Some(exit), "{flags:?}: {log}");
        assert!(log.contains(why), "{flags:?}: {log}");
    };
    let passed_over = |flags: &[&str], why: &str| {
        let srv = serve(&t, flags);
        assert!(srv.log.iter().any(|l| l.contains("self-check: not done with ") && l.contains(why)), "{flags:?}: {}", srv.log.join("\n"));
        assert_eq!(page(&srv, "sparkplug_self_check_prompts"), 0.0);
    };
    let router = "were recorded with other settings";
    passed_over(&["--no-router-pruning"], router);
    refused(&["--no-router-pruning", "--self-check", s(&t.answers)], 2, router);
    let mut file = read(&t.answers);
    file["artifact_uuid"] = json!("00");
    std::fs::write(&t.answers, file.to_string()).unwrap();
    passed_over(&[], "the answers are those of artifact 00");
    refused(&["--self-check", s(&t.answers)], 2, "the answers are those of artifact 00");
    // A file that cannot be read is never passed over: somebody believes that this server checks itself.
    std::fs::write(&t.answers, "{").unwrap();
    refused(&[], 2, "tiny.selfcheck.json: not JSON");
    refused(&["--self-check", "/no/such/file"], 6, "--self-check /no/such/file: ");
}

#[test]
fn the_dashboard_reports_a_failed_check_while_the_engine_still_runs() {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpStream;

    let t = recorded();
    let mut srv = serve(&t, &["--dashboard", "--self-check-interval", "0"]);
    let mut viewers = vec![];
    for _ in 0..6 {
        let mut socket = TcpStream::connect(&srv.addr).unwrap();
        socket.set_read_timeout(Some(STUCK)).unwrap();
        write!(socket, "GET /v1/telemetry/stream HTTP/1.1\r\nHost: {}\r\n\r\n", srv.addr).unwrap();
        let mut reader = BufReader::new(socket);
        let mut line = String::new();
        loop {
            line.clear();
            assert!(reader.read_line(&mut line).unwrap() > 0);
            if line == "event: hello\n" {
                break;
            }
        }
        viewers.push(std::thread::spawn(move || {
            // A connection that is cut off is one without a `bye`, which is what is asked for below.
            let mut rest = vec![];
            let _ = reader.read_to_end(&mut rest);
            String::from_utf8_lossy(&rest).into_owned()
        }));
    }
    turn(&t.artifact);
    assert_eq!(check_now(&srv).0, 500);
    assert_found_out(&mut srv, "with viewers");
    let streams: Vec<_> = viewers.into_iter().map(|viewer| viewer.join().unwrap()).collect();
    let complete =
        |s: &&String| s.matches("event: bye\n").count() == 1 && s.contains("event: bye\ndata: {\"reason\":\"failed\"}\n\n") && s.ends_with("0\r\n\r\n");
    let ends: Vec<_> = streams.iter().map(|s| s.get(s.len().saturating_sub(120)..)).collect();
    assert_eq!(streams.iter().filter(complete).count(), streams.len(), "{ends:?}");
}
