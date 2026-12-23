//! The chat formats of Muse-Glimmer and Qwen4 against the models' own renderers.
//!
//! `tests/data/chat/generate.py` ran Muse-Glimmer's jinja template (through transformers) and Qwen4's
//! `encoding_qwen4.py` on some fifty requests. `golden.json` has the segments they made, and a hash of the
//! ids: with the two small tokenizers of `tests/data/tokenizer_json`, and with the released ones, which
//! are compared when the Hugging Face cache has them.
use std::path::{Path, PathBuf};

use sparkplug_core::tokenizer::Tokenizer;
use sparkplug_core::weights::{MetaKind, WeightStore};
use sparkplug_core::TokenId;
use sparkplug_format::chat::json::Json;
use sparkplug_format::chat::{ChatFormat, Prompt, Request, Segment};
use sparkplug_format::fixture::{dense, muse};
use sparkplug_format::{tokenizer_json, MemStore, Tekken, TokTab};

const FORMATS: [(ChatFormat, &str); 2] = [(ChatFormat::MuseGlimmer, "muse"), (ChatFormat::Qwen4, "qwen4")];

fn data(name: &str) -> String {
    std::fs::read_to_string(Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data")).join(name)).unwrap()
}

fn tokenizer(file: &str) -> Tekken {
    Tekken::from_toktab(tokenizer_json::read(file.as_bytes()).unwrap()).unwrap()
}

fn mini(kind: &str) -> Tekken {
    tokenizer(&data(&format!("tokenizer_json/{kind}_mini.json")))
}

fn request(text: &str) -> Request {
    Request::from_json(text).unwrap()
}

/// FNV-1a over the ids, as the script has it.
fn fold(ids: &[TokenId]) -> String {
    let h = ids.iter().flat_map(|i| i.to_le_bytes()).fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
    format!("{h:016x}")
}

fn cases() -> Vec<Json> {
    let Json::Object(doc) = Json::parse(&data("chat/golden.json")).unwrap() else { panic!() };
    let Some((_, Json::List(cases))) = doc.into_iter().find(|(k, _)| k == "cases") else { panic!() };
    cases
}

/// The ids of a case under `which` tokenizer: their number and their hash.
fn same_ids(name: &str, want: &Json, which: &str, prompt: &Prompt, t: &Tekken) {
    let ids = prompt.tokens(t).unwrap();
    let Some(Json::List(w)) = want.get(which) else { panic!("{name}") };
    assert_eq!((ids.len().to_string(), fold(&ids)), (w[0].text(), w[1].text()), "{name}: the ids of the {which} tokenizer");
}

#[test]
fn the_prompts_are_those_of_the_models_own_renderers() {
    for (format, kind) in FORMATS {
        let t = mini(kind);
        let (mut rendered, mut refused) = (0, 0);
        for c in cases() {
            let Some(want) = c.get(kind) else { continue };
            let name = format!("{kind}, {}", c.get("name").unwrap().text());
            // The request as a client sends it: keys in order, numbers with their digits.
            let got = Request::from_json(&c.get("request").unwrap().dump()).and_then(|r| format.render(&r));
            if let Some(error) = want.get("error") {
                assert!(got.is_err(), "{name}: rendered, and the reference refuses it: {}", error.text());
                refused += 1;
                continue;
            }
            let prompt = got.unwrap_or_else(|e| panic!("{name}: {e}"));
            let segments: Vec<Json> = prompt
                .segments
                .iter()
                .map(|s| match s {
                    Segment::Control(name) => Json::List(vec![Json::Str(name.to_string())]),
                    Segment::Text(text) => Json::Str(text.clone()),
                })
                .collect();
            let Some(Json::List(want_segments)) = want.get("segments") else { panic!("{name}") };
            for (i, (got, want)) in segments.iter().zip(want_segments).enumerate() {
                assert_eq!(got.dump(), want.dump(), "{name}: segment {i}");
            }
            assert_eq!(segments.len(), want_segments.len(), "{name}: {}", prompt);
            same_ids(&name, want, "mini", &prompt, &t);
            rendered += 1;
        }
        eprintln!("{kind}: {rendered} prompts and {refused} refusals as the reference's");
        assert!(rendered >= 35 && refused >= 5, "{kind}: {rendered}, {refused}");
    }
}

/// The same with the released tokenizers, from the Hugging Face cache (CPU only, read-only).
#[test]
fn the_released_models_ids_are_their_own_renderers_if_present() {
    for (format, kind, repo, file) in [
        (ChatFormat::MuseGlimmer, "muse", "meta-models--Muse-Glimmer-1.5-30B", "tokenizer.json"),
        (ChatFormat::Qwen4, "qwen4", "Qwen--Qwen4-35B-A3B", "tokenizer-compat/tokenizer.json"),
    ] {
        let snapshot = || -> Option<PathBuf> {
            let hub =
                std::env::var_os("HF_HUB_CACHE").map(PathBuf::from).or_else(|| Some(Path::new(&std::env::var_os("HOME")?).join(".cache/huggingface/hub")))?;
            std::fs::read_dir(hub.join(format!("models--{repo}/snapshots"))).ok()?.filter_map(|e| Some(e.ok()?.path().join(file))).find(|p| p.exists())
        };
        let Some(path) = snapshot() else {
            eprintln!("skipped: no {repo} in the Hugging Face cache");
            continue;
        };
        let t = tokenizer(&std::fs::read_to_string(&path).unwrap());
        for c in cases() {
            let Some(want) = c.get(kind).filter(|w| w.get("error").is_none()) else { continue };
            let prompt = format.render(&request(&c.get("request").unwrap().dump())).unwrap();
            same_ids(&c.get("name").unwrap().text(), want, "released", &prompt, &t);
        }
        eprintln!("compared: {}", path.display());
    }
}

/// Every place a client can write in, filled with `text`.
fn conversation(text: &str) -> Request {
    let s = |t: &str| Json::Str(t.into()).dump();
    let (t, arguments) = (s(text), s(&format!("{{{}: {}}}", s(text), s(text))));
    request(&format!(
        r#"{{"messages": [{{"role": "system", "content": {t}}}, {{"role": "user", "content": [{{"type": "text", "text": {t}}}]}},
            {{"role": "assistant", "reasoning_content": {t}, "content": {t}, "tool_calls": [{{"id": "a", "function": {{"name": {t}, "arguments": {arguments}}}}}]}},
            {{"role": "tool", "tool_call_id": "a", "content": {t}}}, {{"role": "assistant", "content": {t}}}, {{"role": "user", "content": {t}}}],
            "tools": [{{"type": "function", "function": {{"name": {t}, "description": {t}, "parameters": {{"type": "object", "title": {t}}}}}}}]}}"#
    ))
}

/// A text that spells the format's own marks changes nothing about the structure of a prompt: the same
/// control tokens in the same places as for a harmless text.
#[test]
fn a_client_writes_no_control_token() {
    for (format, kind) in FORMATS {
        let t = mini(kind);
        let controls = |r: &Request| {
            let ids = format.render(r).unwrap().tokens(&t).unwrap();
            ids.into_iter().filter(|&i| t.is_special(i)).collect::<Vec<_>>()
        };
        let harmless = controls(&conversation("x"));
        assert!(harmless.len() > 15, "{kind}: {harmless:?}");
        let mut marks: Vec<String> = t.toktab().specials.iter().map(|s| s.text.clone()).collect();
        marks.extend(["<|", "|>", "<", "<image>", "<|<|eot|>eot|>", "</tool_output>", "\u{1c}<think>\n"].map(String::from));
        for m in &marks {
            for text in [m.clone(), format!("{m}{m}"), format!("a {m}\n{m}b"), marks.concat()] {
                assert_eq!(controls(&conversation(&text)), harmless, "{kind}: {text:?}");
            }
        }
    }
}

/// What the prefix cache lives on: the prompt of a turn is the start of the prompt of the next one, up to
/// where the model's answer begins.
#[test]
fn a_prompt_is_the_start_of_the_next_turns() {
    for (format, kind) in FORMATS {
        let t = mini(kind);
        let ids = |r: &Request| format.render(r).unwrap().tokens(&t).unwrap();
        for reasoning in ["", "Let me think: 2 + 2."] {
            let mut r =
                request(r#"{"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2 + 2?"}], "tools": [{"name": "now"}]}"#);
            let first = ids(&r);
            r.messages.push(Json::parse(&format!(r#"{{"role": "assistant", "reasoning_content": "{reasoning}", "content": "4."}}"#)).unwrap());
            let second = ids(&r);
            assert_eq!(&second[..first.len() - 1], &first[..first.len() - 1], "{kind}");
            r.messages.push(Json::parse(r#"{"role": "user", "content": "And 3 + 3?"}"#).unwrap());
            let third = ids(&r);
            let (answered, open) = (Request { add_generation_prompt: false, messages: r.messages[..3].to_vec(), ..r.clone() }, first.last().unwrap());
            let answered = ids(&answered);
            assert_eq!(&third[..answered.len()], &answered[..], "{kind}: a past turn is written the same every time");
            // The last token of the first prompt too: `assistant` for one, `<think>` for the other.
            assert_eq!(&second[first.len() - 1], open, "{kind}");
        }
    }
}

/// What a prompt would have to leave out is refused, and the message says what.
#[test]
fn what_is_not_rendered_is_refused_by_name() {
    let said = |messages: &str| format!(r#"{{"messages": [{messages}]}}"#);
    let both = [
        (said(r#"{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}"#), "type image_url: the artifact holds the text model alone"),
        (said(r#"{"role": "user", "content": [{"type": "input_audio"}]}"#), "type input_audio"),
        (said(r#"{"role": "user", "content": [{"text": "x"}]}"#), "a content part without a type"),
        (said(r#"{"role": "user", "content": [{"type": "text"}]}"#), "a text part without a text"),
        (said(r#"{"role": "user", "content": {"text": "x"}}"#), "neither a text nor a list of parts"),
        (said(r#"{"role": "function", "content": "x"}"#), "a message of role \"function\""),
        (said(r#"{"content": "x"}"#), "a message without a role"),
        (said(r#"{"role": "assistant", "tool_calls": [{"function": {"arguments": "{}"}}]}"#), "a tool call without a name"),
        (said(r#"{"role": "assistant", "tool_calls": {}}"#), "`tool_calls` is not a list"),
        (said(""), "a request without messages"),
        (r#"{"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "max"}"#.into(), "reasoning effort \"max\""),
    ];
    let muse = [
        (r#"{"messages": [{"role": "user"}], "tools": [{"type": "namespace", "name": "web", "tools": []}]}"#.into(), "a tool namespace is not rendered"),
        (r#"{"messages": [{"role": "user"}], "tools": [{"function": {"name": "f", "defer_loading": true}}]}"#.into(), "deferred loading"),
        (r#"{"messages": [{"role": "user"}], "tools": [{"function": {}}]}"#.into(), "a tool without a name"),
        (r#"{"messages": [{"role": "user"}], "chat_template_kwargs": {"enable_thinking": false}}"#.into(), "no `enable_thinking`"),
        (said(r#"{"role": "user", "content": "x", "render_timestamp": true, "timestamp": "12:30"}"#), "`render_timestamp`"),
        (said(r#"{"role": "assistant", "reasoning_content": ["x"]}"#), "a reasoning that is not a text"),
    ];
    let qwen4 = [(r#"{"messages": [{"role": "user"}], "tools": ["f"]}"#.to_string(), "a tool that is not an object")];
    for (format, own) in [(ChatFormat::MuseGlimmer, &muse[..]), (ChatFormat::Qwen4, &qwen4[..])] {
        for (text, why) in both.iter().chain(own) {
            let e = format.render(&request(text)).unwrap_err().to_string();
            assert!(e.contains(why), "{format:?}, {text}: {e}");
        }
    }
    for (text, why) in [
        ("[", "not JSON"),
        (r#"{"messages": "x"}"#, "`messages` is not a list"),
        (r#"{"messages": [], "tools": {}}"#, "`tools` is not a list"),
        (
            r#"{"messages": [], "chat_template_kwargs": {"deferred_render_mode": "tool_name_only"}}"#,
            "`deferred_render_mode` \"tool_name_only\" is not known here",
        ),
        (r#"{"messages": [], "chat_template_kwargs": {"enable_thinking": "no"}}"#, "`enable_thinking` \"no\""),
        (r#"{"messages": [], "chat_template_kwargs": []}"#, "not an object"),
        (r#"{"messages": [], "reasoning_effort": 3}"#, "`reasoning_effort` 3"),
    ] {
        let e = Request::from_json(text).unwrap_err().to_string();
        assert!(e.contains(why), "{text}: {e}");
    }
    // Fields that say nothing about the prompt are the server's.
    let r =
        request(r#"{"model": "m", "temperature": 0, "stream": true, "messages": [], "tools": null, "reasoning_effort": null, "chat_template_kwargs": null}"#);
    assert_eq!(r, Request { add_generation_prompt: true, ..Request::default() });
}

/// An artifact says by its parameters which format its model speaks, and its tokenizer has the tokens.
#[test]
fn the_format_comes_from_the_artifact() {
    let dir = tempfile::tempdir().unwrap();
    let store = |r: sparkplug_format::ConvertReport| MemStore::open(&r.output).unwrap();
    let artifact = store(muse::build_artifact(dir.path(), 7, muse::Variant::default()).unwrap().1);
    let format = ChatFormat::of(&artifact).unwrap();
    assert_eq!(format, ChatFormat::MuseGlimmer);
    let t = Tekken::from_store(&artifact).unwrap();
    let ids = format.render(&request(r#"{"messages": [{"role": "user", "content": "Hi"}]}"#)).unwrap().tokens(&t).unwrap();
    // The parameters' first token starts the prompt, and `<|eot|>`, which ends the user's turn there, is one
    // of the ids that end the model's.
    let p: serde_json::Value = serde_json::from_slice(artifact.metadata(MetaKind::Params).unwrap()).unwrap();
    assert_eq!(p["bos_token_id"], ids[0]);
    let last_control = ids.iter().rev().filter(|&&i| t.is_special(i)).nth(1).unwrap();
    assert!(p["eos_token_ids"].as_array().unwrap().contains(&(*last_control).into()), "{last_control}");

    let plain = store(dense::build_artifact(dir.path(), 7, dense::Variant::HF).unwrap().1);
    assert_eq!(ChatFormat::of(&plain), None, "Mistral's, sparkplug_core::ChatDialect");
    let tekken = Tekken::from_toktab(TokTab::from_tekken_json(sparkplug_format::fixture::tekken_json().as_bytes()).unwrap()).unwrap();
    for (format, _) in FORMATS {
        let e = format.render(&request(r#"{"messages": [{"role": "user", "content": "Hi"}]}"#)).unwrap().tokens(&tekken).unwrap_err();
        assert!(e.to_string().contains("the tokenizer has no <|"), "{e}");
    }
}

/// A generator of small numbers, the same ones every time.
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

/// Which call a result belongs to, for calls and results with ids that come twice, that belong to no call or to one of
/// the turn before, and that are missing: Muse-Glimmer names the function of the last call with the id, and Qwen4 sorts
/// the results of a turn by the first of its calls.
#[test]
fn results_find_their_calls_by_id() {
    let mut dice = Dice(0x5EED);
    let (mut sorted, mut kept) = (0, 0);
    for round in 0..300 {
        let ids = 1 + dice.below(12);
        let mut some = || -> Vec<Option<String>> {
            let id = |dice: &mut Dice| {
                dice.below(ids + 1).checked_sub(usize::from(round % 3 == 0)).map(|i| if i % 5 == 4 { format!("{i}") } else { format!("\"c{i}\"") })
            };
            (0..1 + dice.below(10)).map(|_| id(&mut dice)).collect()
        };
        let turns = [[some(), some()], [some(), some()]];
        let member = |key: &str, id: &Option<String>| id.as_ref().map_or(String::new(), |id| format!(", \"{key}\": {id}"));
        // Calls and results are numbered through both turns.
        let (mut calls, mut order, mut messages) = (vec![], vec![], vec!["{\"role\": \"user\", \"content\": \"go\"}".to_string()]);
        for [these, results] in &turns {
            let call = |(i, id): (usize, &Option<String>)| {
                format!("{{\"function\": {{\"name\": \"f{}\", \"arguments\": {{}}}}{}}}", calls.len() + i, member("id", id))
            };
            messages.push(format!("{{\"role\": \"assistant\", \"tool_calls\": [{}]}}", these.iter().enumerate().map(call).collect::<Vec<_>>().join(", ")));
            let from = order.len();
            let result =
                |(i, id): (usize, &Option<String>)| format!("{{\"role\": \"tool\", \"content\": \"result {};\"{}}}", from + i, member("tool_call_id", id));
            messages.extend(results.iter().enumerate().map(result));
            calls.extend(these.iter());
            order.extend(from..from + results.len());
            let first = |id: &Option<String>| id.as_ref().and_then(|id| these.iter().position(|c| c.as_ref() == Some(id)));
            if results.iter().all(|id| first(id).is_some()) {
                order[from..].sort_by_key(|&i| first(&results[i - from]));
                sorted += 1;
            } else {
                kept += 1;
            }
        }
        let text = format!("{{\"messages\": [{}]}}", messages.join(", "));
        let request = request(&text);
        let prompt = ChatFormat::Qwen4.render(&request).unwrap().to_string();
        let got: Vec<usize> = prompt.split("result ").skip(1).map(|r| r.split(';').next().unwrap().parse().unwrap()).collect();
        assert_eq!(got, order, "{text}");

        let results: Vec<&Option<String>> = turns.iter().flat_map(|[_, results]| results).collect();
        let last = |id: &Option<String>| id.as_ref().and_then(|id| calls.iter().rposition(|c| c.as_ref() == Some(id)));
        match ChatFormat::MuseGlimmer.render(&request) {
            Ok(p) => {
                let p = p.to_string();
                let got: Vec<&str> = p.split("<tool_output name=\"").skip(1).map(|r| r.split('"').next().unwrap()).collect();
                let want: Vec<String> =
                    results.iter().map(|id| last(id).map_or_else(|| id.as_ref().unwrap().trim_matches('"').to_string(), |i| format!("f{i}"))).collect();
                assert_eq!(got, want, "{text}");
            }
            Err(e) => assert!(results.contains(&&None) && e.0.contains("no `tool_call_id`"), "{text}: {e}"),
        }
    }
    assert!(sorted > 100 && kept > 100, "{sorted} runs of results are sorted, {kept} are not");
}

/// The server takes requests of 32 MB. These come close, and each held a thread for minutes or hours: it looked through
/// all keys of an object for each key, through all calls for each result, and moved all parts of a text for each blank.
#[test]
fn the_largest_requests_are_rendered_in_seconds() {
    let joined = |n: usize, one: &dyn Fn(usize) -> String| (0..n).map(one).collect::<Vec<_>>().join(",");
    let user = r#"{"role":"user","content":"go"}"#;
    let arguments = format!(
        r#"{{"messages":[{user},{{"role":"assistant","tool_calls":[{{"id":"c","function":{{"name":"f","arguments":{{{}}}}}}}]}}]}}"#,
        joined(1_000_000, &|i| format!("\"key {i}\":{i}"))
    );
    const CALLS: usize = 200_000;
    let results = format!(
        r#"{{"messages":[{user},{{"role":"assistant","tool_calls":[{}]}},{}]}}"#,
        joined(CALLS, &|i| format!(r#"{{"id":"c{i}","function":{{"name":"f","arguments":{{}}}}}}"#)),
        joined(CALLS, &|i| format!(r#"{{"role":"tool","tool_call_id":"c{}","content":"r"}}"#, CALLS - 1 - i))
    );
    let blanks = format!(r#"{{"messages":[{user},{{"role":"assistant","content":[{}]}}]}}"#, joined(900_000, &|_| r#"{"type":"text","text":" "}"#.into()));
    for (what, text) in [("arguments", arguments), ("results", results), ("blanks", blanks)] {
        assert!((16 << 20..32 << 20).contains(&text.len()), "{what}: {} bytes", text.len());
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let r = request(&text);
            let lengths = [ChatFormat::MuseGlimmer, ChatFormat::Qwen4].map(|f| f.render(&r).unwrap().segments.len());
            let _ = done.send(lengths);
        });
        let lengths = finished.recv_timeout(std::time::Duration::from_secs(60)).unwrap_or_else(|e| panic!("{what}: no prompt after a minute ({e})"));
        assert!(lengths.iter().all(|n| *n > 10), "{what}: {lengths:?}");
    }
}
