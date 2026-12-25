//! `POST /v1/completions`: a text that goes on. What the model says comes from scripts, except where the
//! engine is the point.
mod common;

use axum::http::StatusCode;
use common::*;
use serde_json::{json, Value};
use sparkplug_core::engine::{Event, FinishReason, GenerateRequest, Timings, TokenLogprobs, Usage};
use sparkplug_core::{CachePolicy, Rejected, Tokenizer};
use sparkplug_server::{Grammar, ServerConfig, StreamGranularity};

const PATH: &str = "/v1/completions";

/// A server that has one answer generated after the other: the first script is for the first choice.
fn one_by_one(cfg: ServerConfig) -> Rig {
    scripted_over(cfg, EngineOptions { max_concurrency: 1, ..Default::default() })
}

fn texts(answer: &Value) -> Vec<&str> {
    let choices = answer["choices"].as_array().unwrap();
    assert!(choices.iter().enumerate().all(|(i, c)| c["index"] == i), "{answer}");
    choices.iter().map(|c| c["text"].as_str().unwrap()).collect()
}

/// The chunks of a stream, `[DONE]` checked and left out.
async fn chunks(rig: &Rig, fields: Value) -> Vec<Value> {
    chunks_of(&sse_events(&rig.stream_of(PATH, &body(fields)).await))
}

/// Per choice: its text, put together, and why it ended.
fn assembled(chunks: &[Value], n: usize) -> Vec<(String, String)> {
    let mut choices = vec![(String::new(), None); n];
    for c in chunks.iter().filter(|c| c.get("usage").is_none()) {
        let choice = &c["choices"][0];
        let (text, finish) = &mut choices[choice["index"].as_u64().unwrap() as usize];
        assert!(finish.is_none(), "nothing follows the end of a choice: {c}");
        text.push_str(choice["text"].as_str().unwrap());
        *finish = choice["finish_reason"].as_str().map(str::to_owned);
    }
    choices.into_iter().map(|(text, finish)| (text, finish.expect("the choice ended"))).collect()
}

#[tokio::test]
async fn the_answer_has_the_shape_of_the_older_endpoint() {
    let rig = scripted(server_config());
    rig.source.script_cached(rig.steps(&[&[" jumps"], &[" over", "</s>"]]), 2);
    let v = rig.answer(PATH, &body(json!({"prompt": "The quick brown fox"}))).await;
    let id = v["id"].as_str().unwrap();
    assert!(id.starts_with("cmpl-") && id.len() == 27, "{id}");
    assert!(v["created"].as_u64().unwrap() > 1_700_000_000);
    let prompt = rig.prompt(&["<s>", "The quick brown fox"]);
    let completion = rig.tok_text(" jumps").len() + rig.tok_text(" over").len() + 1;
    assert_eq!(
        v,
        json!({
            "id": id, "object": "text_completion", "created": v["created"], "model": "spark", "system_fingerprint": "spk-3f9a1c2e",
            "choices": [{"index": 0, "text": " jumps over", "logprobs": null, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": prompt.len(), "completion_tokens": completion, "total_tokens": prompt.len() + completion,
                      "prompt_tokens_details": {"cached_tokens": 2}, "completion_tokens_details": details(0)},
        })
    );
    // The text behind the token every text begins with: no roles, no settings, no template.
    let asked = rig.source.last();
    assert_eq!(asked.prompt, prompt);
    // OpenAI's budget for a request without one. Everything else has the server's defaults.
    assert_eq!((asked.max_new_tokens, asked.logprobs, asked.cache), (16, None, CachePolicy::UseAndStore));
    assert_eq!((asked.sampling.temperature, asked.sampling.min_p), (1.0, 0.005));
    assert_eq!(asked.stop_token_ids.to_vec(), [rig.tok_id("</s>")]);
}

#[tokio::test]
async fn the_shared_fields_reach_the_engine() {
    let rig = scripted(server_config());
    let fields = json!({"prompt": "a", "max_tokens": 7, "temperature": 0.5, "top_p": 0.9, "top_k": 40, "min_p": 0.1, "seed": 42,
        "presence_penalty": 0.5, "frequency_penalty": -0.5, "repetition_penalty": 1.1, "logit_bias": {"17": -100}, "x_mtp_k": 1, "x_cache": "use_only",
        "user": "u", "suffix": "", "best_of": 1, "echo": false, "ignore_eos": true});
    rig.answer(PATH, &body(fields)).await;
    let r = rig.source.last();
    let p = &r.sampling;
    assert_eq!((r.max_new_tokens, r.k, r.cache), (7, Some(1), CachePolicy::UseOnly));
    assert!(r.ignore_eos && r.stop_token_ids.is_empty(), "no token ends the answer");
    assert_eq!((p.temperature, p.top_p, p.top_k, p.min_p, p.seed), (0.5, 0.9, 40, 0.1, 42));
    assert_eq!((p.presence_penalty, p.frequency_penalty, p.repetition_penalty, p.logit_bias.clone()), (0.5, -0.5, 1.1, vec![(17, -100.0)]));
    // A budget beyond the context is cut to what is left of it.
    rig.answer(PATH, &body(json!({"prompt": "a", "max_tokens": 5_000}))).await;
    assert_eq!(rig.source.last().max_new_tokens as usize, 1024 - rig.source.last().prompt.len());
}

#[tokio::test]
async fn a_prompt_is_a_text_or_token_ids_or_a_list_of_either() {
    let rig = scripted(server_config());
    let bos = rig.tok_id("<s>");
    let (hello, inst) = (rig.tok_text("Hello"), rig.tok_id("[INST]"));
    let sent = |rig: &Rig| rig.source.requests.lock().unwrap().drain(..).map(|r| r.prompt).collect::<Vec<_>>();
    for (prompt, want) in [
        (json!("Hello"), vec![[&[bos][..], &hello].concat()]),
        // The beginning of a text is something to go on from.
        (json!(""), vec![vec![bos]]),
        // Ids are the prompt as it is, control tokens and all; the names of these in a text are text.
        (json!([inst, 300, 301]), vec![vec![inst, 300, 301]]),
        (json!("[INST]"), vec![[&[bos][..], &rig.tok_text("[INST]")].concat()]),
        (json!(["Hello"]), vec![[&[bos][..], &hello].concat()]),
        (json!(["Hello", ""]), vec![[&[bos][..], &hello].concat(), vec![bos]]),
        (json!([[300, 301], [302]]), vec![vec![300, 301], vec![302]]),
        (json!([[300], "Hello"]), vec![vec![300], [&[bos][..], &hello].concat()]),
    ] {
        let v = rig.answer(PATH, &body(json!({"prompt": prompt}))).await;
        assert_eq!(v["choices"].as_array().unwrap().len(), want.len(), "{prompt}");
        assert_eq!(v["usage"]["prompt_tokens"], want.iter().map(Vec::len).sum::<usize>(), "{prompt}");
        assert_eq!(sent(&rig), want, "{prompt}");
    }
    rig.answer(PATH, &body(json!({"prompt": ["Hello", [300]], "add_special_tokens": false}))).await;
    assert_eq!(sent(&rig), [hello, vec![300]]);
}

/// Prompt by prompt, the answers of each next to each other, in whatever order they were generated.
#[tokio::test]
async fn several_prompts_have_n_answers_each() {
    let rig = scripted(server_config());
    let answers = [" one", " two", " three", " four", " five", " six"];
    answers.iter().for_each(|text| rig.say(&[&[text, "</s>"]]));
    let v = rig.answer(PATH, &body(json!({"prompt": ["Alpha", "Beta", "Gamma"], "n": 2, "seed": 7}))).await;
    let prompts = ["Alpha", "Beta", "Gamma"].map(|t| rig.prompt(&["<s>", t]));
    let requests = rig.source.requests.lock().unwrap().clone();
    assert_ne!(requests[0].prompt, requests[1].prompt, "while the first prompt is read, the second can be");
    let mut own: Vec<Vec<(&str, u64)>> = vec![vec![]; 3];
    for (request, answer) in requests.iter().zip(answers) {
        own[prompts.iter().position(|p| *p == request.prompt).unwrap()].push((answer, request.sampling.seed));
    }
    assert_eq!(texts(&v), own.concat().iter().map(|(text, _)| *text).collect::<Vec<_>>());
    // The first answer to each prompt is the one it would get alone; the second is another one.
    let seeds: Vec<Vec<u64>> = own.iter().map(|p| p.iter().map(|(_, seed)| *seed).collect()).collect();
    assert!(seeds[0].len() == 2 && seeds[0][0] == 7 && seeds[0][1] != 7 && seeds.iter().all(|s| *s == seeds[0]), "{seeds:?}");
    // A prompt is read once, whatever the number of its answers.
    assert_eq!(v["usage"]["prompt_tokens"], prompts.iter().map(Vec::len).sum::<usize>());
    assert_eq!(v["usage"]["completion_tokens"], answers.iter().map(|t| rig.tok_text(t).len() + 1).sum::<usize>());
    // It is one request, whatever is in it.
    let m = rig.metrics().await;
    assert!(m.contains("sparkplug_requests_total{outcome=\"stop\"} 1\n"), "{m}");
    // And the series that counts it here does not say that it counts chat requests.
    let help = m.lines().find(|line| line.starts_with("# HELP sparkplug_requests_total ")).unwrap();
    assert!(help.contains("completions, responses") && !help.contains("Chat requests"), "{help}");
}

#[tokio::test]
async fn the_likeliest_of_best_of_answers_are_returned() {
    let rig = one_by_one(server_config());
    // The script's log-probability falls with every token: the shorter an answer, the likelier.
    let answers = ["a", "abab", "ab", "aba"].map(|t| (0..t.len()).map(|i| rig.byte(t.as_bytes()[i])).collect::<Vec<_>>());
    let script = || answers.iter().for_each(|ids| rig.source.script(vec![[&ids[..], &[rig.tok_id("</s>")]].concat()]));
    script();
    let v = rig.answer(PATH, &body(json!({"prompt": "x", "best_of": 4}))).await;
    assert_eq!(texts(&v), ["a"]);
    assert_eq!(v["choices"][0]["logprobs"], Value::Null, "nobody asked for them");
    assert_eq!(rig.source.last().logprobs, Some(0), "the engine has to say how likely each is");
    // All of them were generated.
    assert_eq!((v["usage"]["completion_tokens"].as_u64(), v["usage"]["prompt_tokens"].as_u64()), (Some(2 + 5 + 3 + 4), Some(2)));
    script();
    let v = rig.answer(PATH, &body(json!({"prompt": "x", "best_of": 4, "n": 3, "logprobs": 1}))).await;
    assert_eq!(texts(&v), ["a", "ab", "aba"], "the likeliest first");
    assert_eq!(v["choices"][1]["logprobs"]["tokens"], json!(["a", "b", "</s>"]), "each with its own");
    // As many as are asked for: nothing to choose, so they stay in their order, and the engine need not say.
    script();
    let v = rig.answer(PATH, &body(json!({"prompt": "x", "best_of": 4, "n": 4}))).await;
    assert_eq!(texts(&v), ["a", "abab", "ab", "aba"]);
    assert_eq!(rig.source.last().logprobs, None);
    // Per prompt.
    script();
    let v = rig.answer(PATH, &body(json!({"prompt": ["x", "y"], "best_of": 2}))).await;
    assert_eq!(texts(&v), ["a", "ab"]);
    // Token for token: a long answer is not worse for being long.
    rig.source.manual();
    let request = tokio::spawn(call_text(rig.app.clone(), body(json!({"prompt": "x", "best_of": 2}))));
    for (i, (text, logprob)) in [("a", -1.0), ("bcd", -0.5)].into_iter().enumerate() {
        let feed = rig.source.feed(i).await;
        let logprobs = text.bytes().map(|b| TokenLogprobs { token: rig.byte(b), logprob, top: vec![] }).collect();
        for event in answer_of(text.bytes().map(|b| rig.byte(b)).collect(), Some(logprobs)) {
            feed.send(event).await.unwrap();
        }
    }
    assert_eq!(texts(&serde_json::from_str(&request.await.unwrap()).unwrap()), ["bcd"]);
}

/// The events of a generation that says these tokens and ends.
fn answer_of(ids: Vec<u32>, logprobs: Option<Vec<TokenLogprobs>>) -> [Event; 3] {
    [
        Event::Started { prompt_tokens: 2, cached_tokens: 0, queue_wait: MS },
        Event::Tokens { ids: ids.into_iter().collect(), logprobs },
        Event::Finished { reason: FinishReason::Length, usage: Usage::default(), timings: Timings::default() },
    ]
}

#[tokio::test]
async fn log_probabilities_come_in_columns() {
    let rig = scripted(server_config());
    let byte = |b: u8| rig.byte(b);
    // "é" in two tokens, a control token, and one of the text behind it.
    let ids = [byte(b'a'), byte(0xC3), byte(0xA9), rig.tok_id("[TOOL_CALLS]"), byte(b'b'), rig.tok_id("</s>")];
    rig.source.script(vec![ids[..2].to_vec(), ids[2..].to_vec()]);
    let v = rig.answer(PATH, &body(json!({"prompt": "x", "logprobs": 2}))).await;
    assert_eq!(v["choices"][0]["text"], "a\u{e9}b");
    let l = &v["choices"][0]["logprobs"];
    assert_eq!(l.as_object().unwrap().len(), 4, "{l}");
    assert_eq!(l["tokens"], json!(["a", "bytes:\\xc3", "bytes:\\xa9", "[TOOL_CALLS]", "b", "</s>"]));
    assert_eq!(l["token_logprobs"], json!([-0.25, -0.5, -0.75, -1.0, -1.25, -1.5]));
    // Where the first character begins that has bytes of the token.
    assert_eq!(l["text_offset"], json!([0, 1, 1, 2, 2, 3]));
    // As many alternatives as were asked for, the token itself among them.
    let top = l["top_logprobs"].as_array().unwrap();
    assert_eq!(top.len(), 6);
    assert_eq!(top[0], json!({"a": -0.25, "b": -1.25}));
    // None: still the token itself.
    rig.source.script(vec![ids.to_vec()]);
    let v = rig.answer(PATH, &body(json!({"prompt": "x", "logprobs": 0}))).await;
    assert_eq!(v["choices"][0]["logprobs"]["top_logprobs"][0], json!({"a": -0.25}));
    assert_eq!(rig.source.last().logprobs, Some(0));
}

/// With `echo` the tokens of the prompt are listed before those of the answer. Nothing says how likely the
/// first is. The others are what the engine is made to say behind it.
#[tokio::test]
async fn the_tokens_of_the_prompt_are_listed_too() {
    let rig = scripted(server_config());
    let byte = |b: u8| rig.byte(b);
    let prompt = [rig.tok_id("[INST]"), byte(b'a'), byte(0xC3), byte(0xA9), rig.tok_id("[/INST]"), byte(b'b')];
    // A step can bring the last tokens of the prompt and the first ones of the answer.
    let steps = || vec![prompt[1..3].to_vec(), [&prompt[3..], &[byte(b'x')]].concat(), vec![byte(b'y'), rig.tok_id("</s>")]];
    let names = json!(["[INST]", "a", "bytes:\\xc3", "bytes:\\xa9", "[/INST]", "b", "x", "y", "</s>"]);
    let ask = |more: Value| {
        let mut fields = json!({"prompt": prompt, "echo": true, "logprobs": 1, "max_tokens": 9});
        fields.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        fields
    };
    rig.source.script(steps());
    let v = rig.answer(PATH, &body(ask(json!({})))).await;
    assert_eq!(texts(&v), ["[INST]a\u{e9}[/INST]bxy"]);
    let l = &v["choices"][0]["logprobs"];
    assert_eq!(l["tokens"], names);
    assert_eq!(l["token_logprobs"], json!([null, -0.25, -0.5, -0.75, -1.0, -1.25, -1.5, -1.75, -2.0]));
    assert_eq!(l["text_offset"], json!([0, 6, 7, 7, 8, 15, 16, 17, 18]));
    assert_eq!((&l["top_logprobs"][0], &l["top_logprobs"][1], l["top_logprobs"].as_array().unwrap().len()), (&Value::Null, &json!({"a": -0.25}), 9));
    assert_eq!((v["usage"]["prompt_tokens"].as_u64(), v["usage"]["completion_tokens"].as_u64()), (Some(6), Some(3)));
    let asked = rig.source.last();
    let mut said = [0; 8];
    assert_eq!((asked.prompt, asked.max_new_tokens), (prompt[..1].to_vec(), 5 + 9));
    assert_eq!((asked.constraint.unwrap().draft(&mut said, 0), &said[..5]), (5, &prompt[1..]));
    // The engine's time for such a prompt is not that of reading one.
    let m = rig.metrics().await;
    assert!(m.contains("sparkplug_prefill_tokens_per_second 0\n") && m.contains("sparkplug_decode_tokens_per_second 0\n"), "{m}");

    // No budget: the prompt, and no answer.
    rig.source.script(steps());
    let v = rig.answer(PATH, &body(ask(json!({"max_tokens": 0})))).await;
    assert_eq!((texts(&v), &v["choices"][0]["finish_reason"]), (vec!["[INST]a\u{e9}[/INST]b"], &json!("length")));
    assert_eq!(v["choices"][0]["logprobs"]["tokens"], json!(names.as_array().unwrap()[..6]));
    assert_eq!((v["usage"]["completion_tokens"].as_u64(), rig.source.last().max_new_tokens), (Some(0), 5));

    // The token in front of a text is listed, and is not in the text.
    let text = [rig.tok_id("<s>"), byte(b'a'), byte(0xC3), byte(0xA9)];
    assert_eq!(rig.prompt(&["<s>", "a\u{e9}"]), text);
    rig.source.script(vec![[&text[1..], &[byte(b'x')]].concat()]);
    let v = rig.answer(PATH, &body(ask(json!({"prompt": "a\u{e9}", "max_tokens": 1})))).await;
    assert_eq!((texts(&v), &v["choices"][0]["logprobs"]["tokens"][0]), (vec!["a\u{e9}x"], &json!("<s>")));
    assert_eq!(v["choices"][0]["logprobs"]["text_offset"], json!([0, 0, 1, 1, 2]));

    // In a stream the prompt is still a chunk of its own; its tokens come behind it, some with a text of the answer.
    for granularity in [StreamGranularity::Step, StreamGranularity::Token] {
        let rig = scripted(ServerConfig { stream_granularity: granularity, ..server_config() });
        rig.source.script(steps());
        let c = chunks(&rig, ask(json!({"stream": true}))).await;
        assert_eq!(assembled(&c, 1), [("[INST]a\u{e9}[/INST]bxy".to_string(), "stop".to_string())]);
        assert_eq!((&c[0]["choices"][0]["text"], &c[0]["choices"][0]["logprobs"]), (&json!("[INST]a\u{e9}[/INST]b"), &Value::Null));
        for column in ["text_offset", "token_logprobs", "tokens", "top_logprobs"] {
            let own = c.iter().map(|c| &c["choices"][0]["logprobs"][column]).filter(|l| !l.is_null());
            let joined: Vec<Value> = own.flat_map(|l| l.as_array().unwrap().clone()).collect();
            assert_eq!(json!(joined), l[column], "{granularity:?} {column}");
        }
    }
}

/// The engine finds a text as likely in a prompt as it did when the text was its answer, and goes on behind
/// it as it does behind a prompt that it has read.
#[tokio::test]
async fn a_text_is_as_likely_in_a_prompt_as_it_was_in_an_answer() {
    let rig = real(server_config(), EngineOptions::default());
    let ids = rig.prompt(&["<s>", "The quick brown fox"]);
    let mut generation = rig.engine.submit(GenerateRequest { logprobs: Some(3), ignore_eos: true, ..GenerateRequest::greedy(ids.clone(), 40) }).unwrap();
    let mut answer = vec![];
    loop {
        match generation.events.recv().await.expect("a request ends with an event") {
            Event::Tokens { logprobs, .. } => answer.extend(logprobs.unwrap()),
            Event::Finished { .. } => break,
            _ => {}
        }
    }
    answer.truncate(answer.iter().position(|l| rig.tok.is_special(l.token)).unwrap_or(answer.len()));
    assert!(answer.len() > 8, "{answer:?}");
    let all: Vec<u32> = ids.iter().copied().chain(answer.iter().map(|l| l.token)).collect();
    let fields = |more: Value| {
        let mut fields = json!({"prompt": all, "temperature": 0, "max_tokens": 12, "logprobs": 3});
        fields.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        body(fields)
    };
    let plain = rig.answer(PATH, &fields(json!({}))).await;
    for n in [1, 3] {
        let v = rig.answer(PATH, &fields(json!({"echo": true, "n": n}))).await;
        for choice in v["choices"].as_array().unwrap() {
            let (l, own) = (&choice["logprobs"], &plain["choices"][0]["logprobs"]);
            let row = |i: usize| l["token_logprobs"][i].as_f64().unwrap();
            for (i, a) in answer.iter().enumerate() {
                assert!((row(ids.len() + i) - a.logprob as f64).abs() < 1e-4, "token {i}: {} is not {}", row(ids.len() + i), a.logprob);
            }
            assert_eq!(choice["text"], format!("{}{}", rig.show(&all), plain["choices"][0]["text"].as_str().unwrap()));
            assert_eq!(choice["finish_reason"], plain["choices"][0]["finish_reason"]);
            assert_eq!(l["tokens"].as_array().unwrap()[all.len()..], own["tokens"].as_array().unwrap()[..]);
            assert!((row(all.len()) - own["token_logprobs"][0].as_f64().unwrap()).abs() < 1e-4);
        }
        assert_eq!(v["usage"]["prompt_tokens"].as_u64(), Some(all.len() as u64));
        assert_eq!(v["usage"]["completion_tokens"].as_u64().unwrap(), n * plain["usage"]["completion_tokens"].as_u64().unwrap());
    }
}

/// The alternatives are an object, which has every name once; and a token that is not among the most
/// likely ones is there all the same.
#[tokio::test]
async fn every_alternative_has_its_own_name() {
    let rig = scripted(server_config());
    rig.source.manual();
    let request = tokio::spawn(call_text(rig.app.clone(), body(json!({"prompt": "x", "logprobs": 3}))));
    let feed = rig.source.feed(0).await;
    let (a, b, broken, other) = (rig.byte(b'a'), rig.byte(b'b'), rig.byte(0xC3), rig.byte(0xC4));
    let top = vec![(a, -0.5), (broken, -1.5), (other, f32::NEG_INFINITY)];
    let logprobs = vec![TokenLogprobs { token: b, logprob: -7.0, top: top.clone() }, TokenLogprobs { token: a, logprob: -0.5, top }];
    for event in answer_of(vec![b, a], Some(logprobs)) {
        feed.send(event).await.unwrap();
    }
    let text = request.await.unwrap();
    // A reader of JSON would not notice a name that is there twice.
    let ruled_out = r#""a":-0.5,"bytes:\\xc3":-1.5,"bytes:\\xc4":-9999.0"#;
    assert!(text.contains(&format!(r#""top_logprobs":[{{{ruled_out},"b":-7.0}},{{{ruled_out}}}]"#)), "{text}");
    serde_json::from_str::<Value>(&text).unwrap();
}

async fn call_text(app: axum::Router, body: String) -> String {
    call(&app, to(PATH, &body)).await.2
}

#[tokio::test]
async fn a_stream_brings_the_text_step_by_step() {
    let rig = scripted(server_config());
    rig.say(&[&[" jumps"], &[" over", "</s>"]]);
    let c = chunks(&rig, json!({"prompt": "The fox", "stream": true})).await;
    let chunk = |choice: Value| {
        json!({"id": c[0]["id"], "object": "text_completion", "created": c[0]["created"], "model": "spark", "system_fingerprint": "spk-3f9a1c2e",
               "choices": [choice]})
    };
    assert_eq!(
        c,
        [
            chunk(json!({"index": 0, "text": " jumps", "logprobs": null, "finish_reason": null})),
            chunk(json!({"index": 0, "text": " over", "logprobs": null, "finish_reason": null})),
            chunk(json!({"index": 0, "text": "", "logprobs": null, "finish_reason": "stop"})),
        ]
    );
    assert!(c[0]["id"].as_str().unwrap().starts_with("cmpl-"));
    // The usage is a chunk of its own, without choices, for who asks.
    rig.say(&[&[" jumps", "</s>"]]);
    let c = chunks(&rig, json!({"prompt": "The fox", "stream": true, "stream_options": {"include_usage": true}})).await;
    let last = c.last().unwrap();
    assert_eq!((&last["choices"], &last["object"], c.iter().filter(|c| c.get("usage").is_some()).count()), (&json!([]), &json!("text_completion"), 1));
    let completion = rig.tok_text(" jumps").len() + 1;
    assert_eq!(
        (last["usage"]["prompt_tokens"].as_u64(), last["usage"]["completion_tokens"].as_u64()),
        (Some(rig.source.last().prompt.len() as u64), Some(completion as u64))
    );
}

#[tokio::test]
async fn a_stream_and_an_answer_in_one_piece_say_the_same() {
    for granularity in [StreamGranularity::Step, StreamGranularity::Token] {
        let rig = one_by_one(ServerConfig { stream_granularity: granularity, ..server_config() });
        let play = || {
            for answer in [&[" caf\u{e9} ST", "OP"][..], &["[THINK]", " 😀 STO", "P!"], &["[INST]"], &[" and so on, and so on"]] {
                rig.say(&answer.iter().map(std::slice::from_ref).collect::<Vec<_>>());
            }
        };
        let fields = |stream: bool| json!({"prompt": ["one", "two"], "n": 2, "stop": "STOP", "logprobs": 2, "max_tokens": 12, "stream": stream});
        play();
        let whole = rig.answer(PATH, &body(fields(false))).await;
        play();
        let c = chunks(&rig, fields(true)).await;
        let want: Vec<_> =
            whole["choices"].as_array().unwrap().iter().map(|c| (c["text"].as_str().unwrap().into(), c["finish_reason"].as_str().unwrap().into())).collect();
        assert_eq!(assembled(&c, 4), want, "{granularity:?}");
        assert_eq!(want[0], (" caf\u{e9} ".to_string(), "stop".to_string()), "a stop string ends the text before it");
        assert_eq!(want[2], (String::new(), "length".to_string()), "a control token is no text");
        // The columns of the chunks, one after the other, are those of the whole.
        for i in 0..4 {
            let own = || c.iter().filter(|c| c["choices"][0]["index"] == i).map(|c| &c["choices"][0]["logprobs"]).filter(|l| !l.is_null());
            for column in ["text_offset", "token_logprobs", "tokens", "top_logprobs"] {
                let joined: Vec<Value> = own().flat_map(|l| l[column].as_array().unwrap().clone()).collect();
                assert_eq!(json!(joined), whole["choices"][i]["logprobs"][column], "{granularity:?} {i} {column}");
            }
        }
    }
}

#[tokio::test]
async fn echo_puts_the_prompt_in_front() {
    let rig = one_by_one(server_config());
    let ids = [vec![rig.tok_id("[INST]")], rig.tok_text("caf\u{e9}"), vec![rig.tok_id("[/INST]")]].concat();
    for (prompt, want) in [
        (json!("Once  upon "), vec!["Once  upon "]),
        (json!(ids), vec!["[INST]caf\u{e9}[/INST]"]),
        (json!(["Once", ids]), vec!["Once", "[INST]caf\u{e9}[/INST]"]),
    ] {
        let answers = |n: usize| (0..want.len() * n).map(|i| format!("{} a{i}", want[i / n])).collect::<Vec<_>>();
        for n in [1, 2] {
            let play = || (0..want.len() * n).for_each(|i| rig.say(&[&[&format!(" a{i}")], &["</s>"]]));
            play();
            let v = rig.answer(PATH, &body(json!({"prompt": prompt, "echo": true, "n": n}))).await;
            assert_eq!(texts(&v), answers(n), "{prompt}");
            play();
            let c = chunks(&rig, json!({"prompt": prompt, "echo": true, "n": n, "stream": true})).await;
            assert_eq!(assembled(&c, want.len() * n).into_iter().map(|(text, _)| text).collect::<Vec<_>>(), answers(n), "{prompt}");
            assert_eq!(c[0]["choices"][0]["text"], want[0], "the prompt comes first, on its own");
        }
    }
}

/// Together the answers repeat no more of the prompts than a request can bring: a few long prompts with many
/// answers would be gigabytes. One answer to each always fits.
#[tokio::test]
async fn what_echo_repeats_has_a_limit() {
    let rig = scripted(ServerConfig { max_body_bytes: 10_000, ..server_config() });
    let ask = |more: Value| {
        let mut fields = json!({"prompt": ["a".repeat(1_000), "b".repeat(1_000)], "echo": true});
        fields.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        body(fields)
    };
    // `best_of` generates more answers than are returned.
    for fits in [json!({}), json!({"n": 5}), json!({"n": 5, "best_of": 20}), json!({"n": 6, "echo": false})] {
        let v = rig.answer(PATH, &ask(fits)).await;
        assert!(texts(&v).iter().all(|text| [0, 1_000].contains(&text.len())));
    }
    for too_many in [json!({"n": 6}), json!({"n": 6, "stream": true}), json!({"n": 128})] {
        assert_eq!(rig.refusal(PATH, &ask(too_many)).await, (400, "invalid_value".into(), Some("echo".into())));
    }
    // Token ids are shorter than their texts, or longer: it is the texts that are repeated.
    let ids = rig.tok_text(&"a".repeat(1_000));
    let of_ids = |n: usize| body(json!({"prompt": ids, "echo": true, "n": n}));
    assert_eq!(texts(&rig.answer(PATH, &of_ids(10)).await), vec!["a".repeat(1_000); 10]);
    assert_eq!(rig.refusal(PATH, &of_ids(11)).await, (400, "invalid_value".into(), Some("echo".into())));
}

#[tokio::test]
async fn a_request_that_is_wrong_says_what_is() {
    let rig = scripted(ServerConfig { strict_requests: true, ..server_config() });
    let vocab = rig.engine.info().vocab_size;
    let long = "x y ".repeat(1_000);
    let invalid = |param: &str| (400, "invalid_value".to_string(), Some(param.to_string()));
    for prompt in [
        json!(null),
        json!([]),
        json!([[]]),
        json!(["a", []]),
        json!(7),
        json!({"text": "a"}),
        json!(["a", 7]),
        json!([7, "a"]),
        json!([[7], 7]),
        json!([7, [7]]),
        json!([vocab]),
        json!([[1], [-1]]),
        json!([1.5]),
        json!(vec!["a"; 2_049]),
    ] {
        assert_eq!(rig.refusal(PATH, &body(json!({"prompt": prompt}))).await, invalid("prompt"), "{}", &prompt.to_string()[..prompt.to_string().len().min(80)]);
    }
    for (fields, param) in [
        (json!({"max_tokens": 0}), "max_tokens"),
        (json!({"max_tokens": "many"}), "max_tokens"),
        (json!({"n": 0}), "n"),
        (json!({"n": 129}), "n"),
        (json!({"n": 2, "best_of": 1}), "best_of"),
        (json!({"best_of": 129}), "best_of"),
        (json!({"best_of": 2, "stream": true}), "best_of"),
        (json!({"logprobs": 21}), "logprobs"),
        (json!({"logprobs": true}), "logprobs"),
        (json!({"echo": "yes"}), "echo"),
        (json!({"suffix": 1}), "suffix"),
        (json!({"add_special_tokens": 1}), "add_special_tokens"),
        (json!({"temperature": 3}), "temperature"),
        // No budget is for the log-probabilities of a prompt, which that of one token has none of.
        (json!({"max_tokens": 0}), "max_tokens"),
        (json!({"max_tokens": 0, "echo": true}), "max_tokens"),
        (json!({"max_tokens": 0, "logprobs": 1}), "max_tokens"),
        (json!({"max_tokens": -1, "echo": true, "logprobs": 1}), "max_tokens"),
        (json!({"max_tokens": 0, "echo": true, "logprobs": 1, "prompt": [[300, 301], [300]]}), "max_tokens"),
        // The engine stops at an end token.
        (json!({"echo": true, "logprobs": 1, "prompt": [300, 2, 301]}), "prompt"),
        (json!({"stop": ["a", "b", "c", "d", "e"]}), "stop"),
        (json!({"stream_options": {"include_usage": 1}}), "stream_options.include_usage"),
        // 17 prompts with 128 answers each are more than 2,048.
        (json!({"prompt": vec!["a"; 17], "n": 128}), "prompt"),
    ] {
        let mut all = json!({"prompt": "a"});
        all.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
        assert_eq!(rig.refusal(PATH, &body(all)).await, invalid(param), "{fields}");
    }
    let unsupported = |param: &str| (400, "unsupported_parameter".to_string(), Some(param.to_string()));
    assert_eq!(rig.refusal(PATH, &body(json!({"prompt": "a", "suffix": "b"}))).await, unsupported("suffix"));
    assert_eq!(rig.refusal(PATH, &body(json!({"prompt": "a", "messages": []}))).await, unsupported("messages"), "a field of another endpoint");
    let too_long = (400, "context_length_exceeded".to_string(), Some("prompt".to_string()));
    for prompt in [json!(long), json!(["a", long]), json!(vec![300; 1_024]), json!([[300], vec![300; 5_000]])] {
        assert_eq!(rig.refusal(PATH, &body(json!({"prompt": prompt}))).await, too_long);
    }
    let (_, v) = rig.post_to(PATH, &body(json!({"prompt": ["a", long]}))).await;
    assert!(v["error"]["message"].as_str().unwrap().starts_with("`prompt[1]`: prompt is "), "{v}");
    assert_eq!(rig.refusal(PATH, r#"{"model": "gpt-4", "prompt": "a"}"#).await, (404, "model_not_found".into(), Some("model".into())));
    assert_eq!(rig.refusal(PATH, r#"{"prompt": "a"}"#).await, invalid("model"));
    assert_eq!(rig.refusal(PATH, "[").await, (400, "invalid_json".into(), None));
    assert!(rig.source.requests.lock().unwrap().is_empty(), "none of them went to the engine");
    // The most answers there can be.
    let v = rig.answer(PATH, &body(json!({"prompt": vec!["a"; 16], "n": 128}))).await;
    assert_eq!(texts(&v).len(), 2_048);
    // Without --strict-requests, what the endpoint does not know is nothing to it.
    let rig = scripted(server_config());
    rig.answer(PATH, &body(json!({"prompt": "a", "messages": [], "best_effort": true}))).await;
}

/// The tokens of a prompt can be listed for an answer that no token ends: it is the answer there is without them,
/// and it goes on past every end as well.
#[tokio::test]
async fn a_listed_prompt_goes_with_an_answer_that_no_token_ends() {
    let rig = real(server_config(), EngineOptions::default());
    let end = rig.tok_id("</s>");
    let ask = |more: Value| {
        let mut all = json!({"prompt": [300, 301, 302], "max_tokens": 40, "seed": 1, "logprobs": 1, "ignore_eos": true, "logit_bias": {(end.to_string()): 12}});
        all.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        body(all)
    };
    let names = |v: &Value| v["choices"][0]["logprobs"]["tokens"].as_array().unwrap().clone();
    let plain = rig.answer(PATH, &ask(json!({}))).await;
    assert_eq!((names(&plain).len(), &plain["choices"][0]["finish_reason"]), (40, &json!("length")));
    assert!(names(&plain)[..39].contains(&json!("</s>")), "an end that it goes past: {plain}");
    let v = rig.answer(PATH, &ask(json!({"echo": true}))).await;
    assert_eq!((&names(&v)[3..], &v["choices"][0]["finish_reason"]), (&names(&plain)[..], &json!("length")), "{v}");
    assert_eq!(v["choices"][0]["text"], format!("{}{}", rig.show(&[300, 301, 302]), plain["choices"][0]["text"].as_str().unwrap()));
    assert_eq!((v["usage"]["prompt_tokens"].as_u64(), v["usage"]["completion_tokens"].as_u64()), (Some(3), Some(40)));
    // The same in a stream.
    let c = chunks(&rig, serde_json::from_str(&ask(json!({"echo": true, "stream": true}))).unwrap()).await;
    assert_eq!(assembled(&c, 1), [(v["choices"][0]["text"].as_str().unwrap().to_owned(), "length".to_owned())]);
    // Nothing but the prompt.
    let v = rig.answer(PATH, &ask(json!({"echo": true, "max_tokens": 0}))).await;
    assert_eq!((names(&v).len(), v["usage"]["completion_tokens"].as_u64()), (3, Some(0)), "{v}");
    // Where the end is one, it still is.
    let v = rig.answer(PATH, &ask(json!({"echo": true, "ignore_eos": false}))).await;
    assert!(v["choices"][0]["finish_reason"] == "stop" && names(&v).len() < 43, "{v}");
}

/// What the engine says about a request is told as everywhere.
#[tokio::test]
async fn the_engine_can_refuse_and_fail() {
    let rig = scripted(server_config());
    rig.source.reject_next(Rejected::QueueFull);
    assert_eq!(rig.refusal(PATH, &body(json!({"prompt": "a"}))).await, (429, "queue_full".into(), None));
    rig.source.reject_next(Rejected::TooLong { prompt: 9_000, max_context: 1_024 });
    assert_eq!(rig.refusal(PATH, &body(json!({"prompt": "a"}))).await, (400, "context_length_exceeded".into(), Some("prompt".into())));
    rig.source.manual();
    let stream = tokio::spawn(call_text(rig.app.clone(), body(json!({"prompt": "a", "stream": true}))));
    let feed = rig.source.feed(0).await;
    feed.send(Event::Started { prompt_tokens: 2, cached_tokens: 0, queue_wait: MS }).await.unwrap();
    feed.send(Event::Tokens { ids: [rig.byte(b'x')].into_iter().collect(), logprobs: None }).await.unwrap();
    feed.send(Event::Failed(sparkplug_core::EngineError::Device("lost".into()))).await.unwrap();
    let events = sse_events(&stream.await.unwrap());
    let [SseEvent::Data(text), SseEvent::Data(error)] = &events[..] else { panic!("{events:?}") };
    assert_eq!((text["choices"][0]["text"].as_str(), error_code(error).as_str()), (Some("x"), "device_fault"), "the error is the last thing in the stream");
}

/// A model whose tokenizer takes the names of control tokens for the tokens: a client can lay a prompt out
/// itself and send it as a text.
#[tokio::test]
async fn a_prompt_laid_out_by_the_client_has_the_control_tokens_of_the_model() {
    for (grammar, prompt, first) in [
        (Grammar::Qwen4, "<|im_start|>user\nIs a < b > c?<|im_end|>\n<|im_start|>assistant\n<think>", None),
        (Grammar::MuseGlimmer, "<|start|>user<|message|><<|eot|>><|nobody|><|start|>assistant", Some("<|begin_of_text|>")),
    ] {
        let rig = native(grammar, server_config());
        rig.say(&[&["Yes."], &["</think>", "!"]]);
        let v = rig.answer(PATH, &body(json!({"prompt": prompt}))).await;
        let sent = rig.source.last();
        assert_eq!(rig.show(&sent.prompt), [first.unwrap_or_default(), prompt].concat(), "{grammar:?}");
        let names = prompt.matches('|').count() / 2 - prompt.matches("nobody").count() + prompt.matches("<think>").count() + first.iter().len();
        assert_eq!(sent.prompt.iter().filter(|&&id| (id as usize) < rig.tok.specials.len()).count(), names, "each name is one token");
        // The same tokens as `/tokenize` says, and the text of the answer whatever format chats have.
        let (_, t) = rig.post_to("/tokenize", &json!({"prompt": prompt}).to_string()).await;
        assert_eq!(t["tokens"], json!(sent.prompt));
        let text = v["choices"][0]["text"].as_str().unwrap();
        assert!(text.starts_with("Yes.") && text.ends_with('!'), "{text}");
    }
}

#[tokio::test]
async fn a_client_that_leaves_takes_its_answers_along() {
    use http_body_util::BodyExt;
    use tower::ServiceExt;
    let rig = scripted(server_config());
    rig.source.manual();
    let r = rig.app.clone().oneshot(to(PATH, &body(json!({"prompt": ["a", "b"], "stream": true})))).await.unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    let feed = rig.source.feed(0).await;
    feed.send(Event::Started { prompt_tokens: 2, cached_tokens: 0, queue_wait: MS }).await.unwrap();
    feed.send(Event::Tokens { ids: [rig.byte(b'x')].into_iter().collect(), logprobs: None }).await.unwrap();
    let mut body = r.into_body();
    body.frame().await.unwrap().unwrap();
    rig.source.feed(1).await;
    drop(body);
    assert!(rig.source.cancelled(0).await && rig.source.cancelled(1).await);
    until("it is counted", || rig.state.metrics().outcome(sparkplug_server::Outcome::Cancelled) == 1).await;
}

/// The whole way, with a model.
#[tokio::test]
async fn the_engine_goes_on_with_the_text() {
    let rig = real(server_config(), EngineOptions::default());
    let ask = |more: Value| {
        let mut all = json!({"prompt": "The quick brown fox jumps over the lazy dog. ".repeat(12), "max_tokens": 12, "temperature": 0});
        all.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        body(all)
    };
    let one = rig.answer(PATH, &ask(json!({"logprobs": 1}))).await;
    let l = &one["choices"][0]["logprobs"];
    assert_eq!(l["tokens"].as_array().unwrap().len() as u64, one["usage"]["completion_tokens"].as_u64().unwrap());
    // Greedy answers to one prompt are all the same, and the prompt is still in the cache.
    let several = rig.answer(PATH, &ask(json!({"n": 3}))).await;
    assert!(texts(&several).iter().all(|t| *t == texts(&one)[0]), "{several}");
    assert_eq!(several["usage"]["prompt_tokens"], one["usage"]["prompt_tokens"]);
    assert!(several["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() >= 64, "{several}");
    // The prompt of a chat, sent as token ids, gets what the chat gets.
    let messages = json!([{"role": "user", "content": "Hi"}]);
    let chat = rig.complete(&json!({"model": "spark", "messages": messages, "max_tokens": 12, "temperature": 0, "logprobs": true}).to_string()).await;
    let (_, laid_out) = rig.post_to("/tokenize", &json!({"messages": messages}).to_string()).await;
    let same = rig.answer(PATH, &body(json!({"prompt": laid_out["tokens"], "max_tokens": 12, "temperature": 0, "logprobs": 0}))).await;
    let numbers = |list: &Value, of: fn(&Value) -> &Value| list.as_array().unwrap().iter().map(|v| of(v).as_f64().unwrap() as f32).collect::<Vec<_>>();
    assert_eq!(
        numbers(&same["choices"][0]["logprobs"]["token_logprobs"], |v| v),
        numbers(&chat["choices"][0]["logprobs"]["content"], |v| &v["logprob"]),
        "token for token as likely"
    );
    assert_eq!(same["usage"]["prompt_tokens"], chat["usage"]["prompt_tokens"]);
    // From nothing but the beginning.
    let v = rig.answer(PATH, &body(json!({"prompt": "", "max_tokens": 3}))).await;
    assert_eq!(v["usage"]["prompt_tokens"], 1);
}

/// For measurements a text goes on past every end.
#[tokio::test]
async fn a_text_goes_on_past_its_end_if_that_is_to_be_ignored() {
    let rig = real(server_config(), EngineOptions::default());
    let end = rig.tok_id("</s>").to_string();
    for (ignore, reason) in [(true, "length"), (false, "stop")] {
        let v = rig.answer(PATH, &body(json!({"prompt": "a", "max_tokens": 40, "seed": 1, "logit_bias": {(end.clone()): 12}, "ignore_eos": ignore}))).await;
        assert_eq!((v["choices"][0]["finish_reason"].as_str(), v["usage"]["completion_tokens"] == 40), (Some(reason), ignore), "{v}");
    }
}

#[tokio::test]
async fn penalties_can_count_only_the_continuation_of_a_listed_prompt() {
    let rig = real(server_config(), EngineOptions::default());
    let ask = |echo, separate| {
        body(json!({"prompt": [1, 300, 300, 300], "temperature": 0, "max_tokens": 4, "logprobs": 0, "echo": echo,
            "presence_penalty": 2, "frequency_penalty": 2, "logit_bias": {"300": 100, "301": 96}, "x_output_penalties_only": separate}))
    };
    let plain = rig.answer(PATH, &ask(false, false)).await;
    let echoed = rig.answer(PATH, &ask(true, true)).await;
    let counted = rig.answer(PATH, &ask(true, false)).await;
    let rows = |v: &Value, key: &str| v["choices"][0]["logprobs"][key].as_array().unwrap().clone();
    assert_eq!(rows(&echoed, "tokens")[4..], rows(&plain, "tokens"));
    assert_ne!(rows(&counted, "tokens")[4], rows(&plain, "tokens")[0]);
    assert_eq!(rows(&counted, "token_logprobs")[..4], rows(&echoed, "token_logprobs")[..4]);
}

#[tokio::test]
async fn a_partial_prompt_score_cannot_be_an_answer_or_win_best_of() {
    let rig = one_by_one(server_config());
    let mut results = vec![];
    for (budget, candidates) in [(0, 1), (1, 2)] {
        let ask =
            body(json!({"prompt": [300, 301, 302], "max_tokens": budget, "best_of": candidates, "echo": true, "logprobs": 1, "x_require_prompt_scores": true}));
        if candidates == 2 {
            rig.source.script(vec![vec![301, 302, 303]]);
        }
        rig.source.script(vec![vec![301]]);
        let (status, v) = rig.post_to(PATH, &ask).await;
        results.push((status, v));
    }
    for (status, v) in &results {
        assert_eq!(*status, StatusCode::INTERNAL_SERVER_ERROR, "{results:?}");
        assert_eq!(error_code(v), "internal_error");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prompt_scoring_needs_pages_for_the_whole_prompt() {
    for stream in [false, true] {
        let options = EngineOptions { kv_pool: 1024, quantum: 1, pause_on: Some(decode_start()), ..Default::default() };
        let rig = real(server_config(), options);
        let ask = |prompt: Value, stream| {
            body(
                json!({"prompt": prompt, "stream": stream, "max_tokens": 0, "echo": true, "logprobs": 1, "x_require_prompt_scores": true, "x_cache": "bypass"}),
            )
        };
        let prompts = [vec![300; 800], vec![301; 800]];
        let (app, request) = (rig.app.clone(), to(PATH, &ask(json!(prompts), stream)));
        let reply = tokio::spawn(async move { call(&app, request).await });
        let gate = rig.gate.clone();
        tokio::task::spawn_blocking(move || gate.wait_paused()).await.unwrap();
        until("both submitted", || rig.engine.stats().submitted == 2).await;
        rig.gate.open();
        let (status, headers, text) = reply.await.unwrap();
        assert!(rig.engine.stats().ended_for_pages > 0);
        if status == StatusCode::OK && !stream {
            let v: Value = serde_json::from_str(&text).unwrap();
            let rows: Vec<_> = v["choices"].as_array().unwrap().iter().map(|c| c["logprobs"]["tokens"].as_array().unwrap().len()).collect();
            panic!("successful partial prompt scoring with {rows:?} rows");
        }
        if stream {
            let events = sse_events(&text);
            assert!(!events.contains(&SseEvent::Done));
            let errors: Vec<_> = events.iter().filter(|e| matches!(e, SseEvent::Data(v) if v.get("error").is_some())).collect();
            assert_eq!(errors.len(), 1);
            assert!(matches!(events.last(), Some(SseEvent::Data(v)) if error_code(v) == "memory_full"));
        } else {
            assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
            assert!(headers.iter().any(|(k, v)| k == "retry-after" && v == "5"));
            assert_eq!(error_code(&serde_json::from_str(&text).unwrap()), "memory_full");
        }
        until("all pages returned", || {
            let st = rig.engine.stats();
            st.active == 0 && st.queued == 0 && st.kv_pages.reserved == 0
        })
        .await;
        for prompt in prompts {
            let v = rig.answer(PATH, &ask(json!(prompt), false)).await;
            assert_eq!(v["choices"][0]["logprobs"]["tokens"].as_array().unwrap().len(), prompt.len());
            assert_eq!(v["usage"]["completion_tokens"], 0);
        }
    }
}

#[tokio::test]
async fn a_single_prompt_token_needs_no_dictation() {
    let rig = real(server_config(), EngineOptions { slots: 1, max_concurrency: 1, ..Default::default() });
    let mut refused = vec![];
    for prompt in [json!([300]), json!([[300, 301], [302]]), json!([[302], [300, 301]])] {
        let n = if prompt[0].is_array() { 2 } else { 1 };
        let mut fields = json!({"prompt": prompt, "max_tokens": 40, "seed": 1, "logprobs": 1, "ignore_eos": true});
        let plain = rig.answer(PATH, &body(fields.clone())).await;
        fields["echo"] = json!(true);
        let (status, whole) = rig.post_to(PATH, &body(fields.clone())).await;
        if status != StatusCode::OK {
            refused.push((prompt, status, error_code(&whole)));
            continue;
        }
        assert_eq!(whole["usage"]["prompt_tokens"], if n == 1 { 1 } else { 3 });
        assert_eq!(whole["usage"]["completion_tokens"], 40 * n);
        fields["stream"] = json!(true);
        let stream = chunks(&rig, fields).await;
        for i in 0..n {
            let size = prompt[i].as_array().map_or(1, Vec::len);
            let rows = &whole["choices"][i]["logprobs"];
            assert!(rows["token_logprobs"][0].is_null());
            assert_eq!(rows["tokens"].as_array().unwrap()[size..], *plain["choices"][i]["logprobs"]["tokens"].as_array().unwrap());
            for key in ["text_offset", "token_logprobs", "tokens", "top_logprobs"] {
                let mine = stream.iter().map(|c| &c["choices"][0]).filter(|c| c["index"] == i);
                let joined: Vec<_> = mine.filter_map(|c| c["logprobs"][key].as_array()).flatten().collect();
                assert_eq!(joined.len(), size + 40);
                assert_eq!(json!(joined), rows[key]);
            }
        }
    }
    assert!(refused.is_empty(), "{refused:?}");
}
