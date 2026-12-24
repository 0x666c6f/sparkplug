//! What a request costs as its body gets longer: every family below writes a long body out of a short one, on every
//! endpoint that has a place for it. The work of the server's threads may grow with the length, and not faster.
//!
//! `REQUEST_FUZZ=n` lets the bodies get n times as long.
mod common;
#[path = "common/fuzz.rs"]
mod fuzz;

use std::time::Duration;

use axum::http::StatusCode;
use common::*;
use fuzz::*;

/// The time that the threads of this process have run.
fn work() -> Duration {
    let threads = std::fs::read_dir("/proc/self/task").into_iter().flatten().flatten();
    let ns = threads.filter_map(|t| std::fs::read_to_string(t.path().join("schedstat")).ok()?.split(' ').next()?.parse::<u64>().ok());
    Duration::from_nanos(ns.sum())
}

fn list(bytes: usize, item: impl Fn(usize) -> String) -> String {
    let mut out = String::new();
    let mut i = 0;
    while out.len() < bytes {
        out.push_str(if i > 0 { "," } else { "" });
        out.push_str(&item(i));
        i += 1;
    }
    out
}

fn asks(text: &str) -> String {
    format!(r#""max_tokens":300,"messages":[{{"role":"user","content":"{text}"}}]"#)
}

type Family = (&'static str, &'static [&'static str], fn(usize) -> String);

const ALL: &[&str] = &[CHAT, COMPLETIONS, MESSAGES, COUNT];
const CHATS: &[&str] = &[CHAT, MESSAGES, COUNT];
const OPENAI: &[&str] = &[CHAT, COMPLETIONS];

/// The members of a body of about so many bytes.
const FAMILIES: [Family; 32] = [
    ("words", CHATS, |n| asks(&"some words ".repeat(n / 11))),
    ("one word", CHATS, |n| asks(&"x".repeat(n))),
    ("one word of two letters", CHATS, |n| asks(&"xy".repeat(n / 2))),
    ("spaces", CHATS, |n| asks(&" ".repeat(n))),
    ("line ends", CHATS, |n| asks(&"\\n".repeat(n / 2))),
    ("digits", CHATS, |n| asks(&"7".repeat(n))),
    ("combining marks", CHATS, |n| asks(&"\u{301}".repeat(n / 2))),
    ("emoji in parts", CHATS, |n| asks(&"\\ud83d".repeat(n / 6))),
    ("names of control tokens", CHATS, |n| asks(&"[INST]</s>".repeat(n / 10))),
    ("a prompt of one word", &[COMPLETIONS], |n| format!(r#""prompt":"{}""#, "x".repeat(n))),
    ("a prompt of tokens", &[COMPLETIONS], |n| format!(r#""prompt":[{}]"#, list(n, |i| (i % 100 + 20).to_string()))),
    ("prompts", &[COMPLETIONS], |n| format!(r#""prompt":[{}]"#, list(n, |i| format!(r#""prompt {i}""#)))),
    ("messages", CHATS, |n| {
        let turn = |i: usize| format!(r#"{{"role":"{}","content":"a"}}"#, if i % 2 == 0 { "user" } else { "assistant" });
        format!(r#""max_tokens":300,"messages":[{}]"#, list(n, turn))
    }),
    ("messages of one role", CHATS, |n| format!(r#""max_tokens":300,"messages":[{}]"#, list(n, |_| r#"{"role":"user","content":"a"}"#.into()))),
    ("parts of a message", CHATS, |n| {
        format!(r#""max_tokens":300,"messages":[{{"role":"user","content":[{}]}}]"#, list(n, |_| r#"{"type":"text","text":"a"}"#.into()))
    }),
    ("tools", &[CHAT], |n| {
        format!(
            r#"{},"tools":[{}]"#,
            asks("hi"),
            list(n, |i| format!(r#"{{"type":"function","function":{{"name":"f{i}","parameters":{{"type":"object"}}}}}}"#))
        )
    }),
    ("tools", &[MESSAGES, COUNT], |n| {
        format!(r#"{},"tools":[{}]"#, asks("hi"), list(n, |i| format!(r#"{{"name":"f{i}","input_schema":{{"type":"object"}}}}"#)))
    }),
    ("strict tools", &[CHAT], |n| {
        let tool = |i: usize| {
            format!(
                r#"{{"type":"function","function":{{"name":"f{i}","strict":true,"parameters":{{"type":"object","properties":{{}},"additionalProperties":false}}}}}}"#
            )
        };
        format!(r#"{},"tools":[{}]"#, asks("hi"), list(n, tool))
    }),
    ("calls of tools", &[CHAT], |n| {
        let calls = list(n, |i| format!(r#"{{"id":"abcdef{:03}","type":"function","function":{{"name":"f","arguments":"{{}}"}}}}"#, i % 1000));
        format!(r#""messages":[{{"role":"user","content":"a"}},{{"role":"assistant","tool_calls":[{calls}]}}]"#)
    }),
    ("calls of tools and their results", &[MESSAGES, COUNT], |n| {
        let calls = list(n / 2, |i| format!(r#"{{"type":"tool_use","id":"t{i}","name":"f","input":{{}}}}"#));
        let results = list(n / 2, |i| format!(r#"{{"type":"tool_result","tool_use_id":"t{i}","content":"r"}}"#));
        format!(
            r#""max_tokens":300,"messages":[{{"role":"user","content":"a"}},{{"role":"assistant","content":[{calls}]}},{{"role":"user","content":[{results}]}}]"#
        )
    }),
    ("stop strings", &[MESSAGES], |n| format!(r#"{},"stop_sequences":[{}]"#, asks("hi"), list(n, |i| format!(r#""a stop {i}""#)))),
    ("stop strings of one letter", &[MESSAGES], |n| format!(r#"{},"stop_sequences":[{}]"#, asks("hi"), list(n, |_| r#""q""#.into()))),
    ("as many stop strings as there may be", &[MESSAGES], |n| {
        let stops = (0..1024).map(|i| format!(r#""{} {i}""#, "a".repeat(n / 1024))).collect::<Vec<_>>().join(",");
        format!(r#"{},"stop_sequences":[{stops}]"#, asks("hi"))
    }),
    ("a long stop string", OPENAI, |n| format!(r##"{},"prompt":"hi","stop":"{}""##, asks("hi"), "aaaaaaab".repeat(n / 8))),
    ("a long stop string", &[MESSAGES], |n| format!(r#"{},"stop_sequences":["{}"]"#, asks("hi"), "aaaaaaab".repeat(n / 8))),
    ("logit_bias", OPENAI, |n| format!(r#"{},"prompt":"hi","logit_bias":{{{}}}"#, asks("hi"), list(n, |i| format!(r#""{}":1"#, i % 250)))),
    ("keys that are there twice", ALL, |n| format!(r#"{},"prompt":"hi",{}"#, asks("hi"), list(n, |_| r#""user":"u""#.into()))),
    ("fields that nobody knows", ALL, |n| format!(r#"{},"prompt":"hi",{}"#, asks("hi"), list(n, |i| format!(r#""x{i}":0"#)))),
    ("brackets", ALL, |n| format!(r#"{},"prompt":"hi","metadata":{}{}"#, asks("hi"), "[".repeat(n / 2), "]".repeat(n / 2))),
    ("a long number", ALL, |n| format!(r#"{},"prompt":"hi","top_p":0.{}"#, asks("hi"), "9".repeat(n))),
    ("a prediction", &[CHAT], |n| format!(r#"{},"prediction":{{"type":"content","content":"{}"}}"#, asks("hi"), "a b ".repeat(n / 4))),
    ("a schema", OPENAI, |n| {
        let own = list(n, |i| format!(r#""p{i}":{{"type":"string"}}"#));
        let schema = format!(r#"{{"type":"object","properties":{{{own}}},"additionalProperties":false}}"#);
        format!(r#"{},"prompt":"hi","response_format":{{"type":"json_schema","json_schema":{{"name":"s","schema":{schema}}}}}"#, asks("hi"))
    }),
];

#[tokio::test]
async fn a_longer_body_costs_no_more_than_its_length_accounts_for() {
    let rig = scripted(server_config());
    // 260 tokens, each a piece of its own.
    let said: Vec<&[&str]> = vec![&["a", " ", "a", "a", "a"]; 52];
    let mut steps = rig.steps(&said);
    steps.extend(rig.steps(&[&["</s>"]]));
    let bytes = (128 << 10) * setting("REQUEST_FUZZ", 1) as usize;
    let (mut served, mut refused) = (0, 0);
    for (name, paths, family) in FAMILIES {
        for path in paths {
            let mut costs = [Duration::MAX; 2];
            let mut status = StatusCode::OK;
            for (cost, bytes) in costs.iter_mut().zip([bytes, 4 * bytes]) {
                let body = format!(r#"{{"model":"spark",{}}}"#, family(bytes));
                // The least of three, as a machine with other work on it takes longer for the same.
                for _ in 0..3 {
                    rig.source.usually(steps.clone());
                    let before = work();
                    let (answered, _, text) = call(&rig.app, sent(path, body.as_bytes())).await;
                    *cost = (*cost).min(work().saturating_sub(before));
                    status = answered;
                    assert!(status == StatusCode::OK || status.is_client_error(), "{name}, {path}: {status} {}", text.chars().take(300).collect::<String>());
                }
            }
            let [short, long] = costs;
            println!("{name:34} {path:26} {:10.1} ms, then {:10.1} ms {}", short.as_secs_f64() * 1e3, long.as_secs_f64() * 1e3, status.as_u16());
            *(if status.is_success() { &mut served } else { &mut refused }) += 1;
            // Four times the length: four times the work, where a square is sixteen times.
            assert!(long <= 8 * short + Duration::from_millis(40), "{name}, {path}: {short:?}, then {long:?}");
            assert!(long <= Duration::from_micros(10) * 4 * bytes as u32, "{name}, {path}: {long:?} for {} bytes", 4 * bytes);
        }
    }
    println!("{served} families served, {refused} refused");
    assert!(served >= 30, "{served} were served, {refused} refused");
}
