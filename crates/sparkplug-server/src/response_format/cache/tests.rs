use std::sync::Barrier;
use std::time::Duration;

use serde_json::{json, Value};
use sparkplug_core::engine::GenerateRequest;
use sparkplug_core::{CacheKey, CachePolicy, CachePriority, RetentionLimits};

use super::*;
use crate::response_format::{ANY, OWN};
use crate::test_rig::{call, scripted, scripted_over, server_config, to, EngineOptions, Rig, CHAT};
use crate::ServerConfig;

const RESPONSES: &str = "/v1/responses";
const MESSAGES: &str = "/v1/messages";
const COUNT: &str = "/v1/messages/count_tokens";

impl Grammars {
    fn observed(&self) -> (Activity, usize) {
        let entries = self.0.lock().unwrap();
        (entries.activity, entries.lru.len())
    }
}

#[test]
fn only_a_validated_schema_with_the_same_rules_and_group_hits() {
    let cache = Grammars::default();
    let compile = |key, options, strict| {
        let group = CacheRetention { key, ..Default::default() };
        let compiler = Compiler { cache: Some(&cache), group, options };
        compiler.grammar(Kind::Schema { strict }, r#"{"type":"string","format":"email"}"#.into(), "the schema")
    };
    let first = compile(None, OWN, false).unwrap();
    assert!(Arc::ptr_eq(&first, &compile(None, OWN, false).unwrap()));
    assert!(!Arc::ptr_eq(&first, &compile(Some(CacheKey::of(b"other")), OWN, false).unwrap()));
    assert!(!Arc::ptr_eq(&first, &compile(None, ANY, false).unwrap()));
    for _ in 0..2 {
        assert_eq!(compile(None, OWN, true).unwrap_err().code, "unsupported_parameter");
    }
    let invalid = Compiler { cache: Some(&cache), group: CacheRetention::default(), options: OWN };
    for _ in 0..2 {
        assert!(invalid.grammar(Kind::Schema { strict: true }, r#"{"type":"impossible"}"#.into(), "the schema").is_err());
    }
    assert_eq!(cache.observed(), (Activity { lookups: 8, hits: 1, inserts: 3 }, 3));
}

#[test]
fn large_tables_and_keys_leave_the_hot_set_alone() {
    let cache = Grammars::default();
    let compiler = Compiler { cache: Some(&cache), group: CacheRetention::default(), options: OWN };
    let compile = |schema| compiler.grammar(Kind::Schema { strict: true }, schema, "the schema").unwrap();
    for i in 0..ENTRIES {
        compile(format!(r#"{{"const":{i}}}"#));
    }
    // A small schema with large tables and a large key with small tables.
    let expanded = format!(r#"{{"const":"{}"}}"#, "x".repeat(4096));
    let large_key = format!(r#"{{"const":1,"description":"{}"}}"#, "x".repeat(ENTRY_BYTES));
    assert!(expanded.len() < ENTRY_BYTES);
    for (schema, large_tables) in [(expanded, true), (large_key, false)] {
        let (before, n) = cache.observed();
        let first = compile(schema.clone());
        assert_eq!(first.storage_bytes() > ENTRY_BYTES, large_tables);
        assert!(!Arc::ptr_eq(&first, &compile(schema)));
        let lookups = before.lookups + 2 * usize::from(large_tables);
        assert_eq!(cache.observed(), (Activity { lookups, ..before }, n));
    }
    assert_eq!(cache.observed().1, ENTRIES);
    for i in 0..ENTRIES {
        compile(format!(r#"{{"const":{i}}}"#));
    }
    let (observed, n) = cache.observed();
    assert_eq!((observed.hits, observed.inserts, n), (ENTRIES, ENTRIES, ENTRIES));
}

#[test]
fn simultaneous_misses_only_insert_one_resident() {
    let cache = Grammars::default();
    let key = || Key { group: CacheRetention::default(), options: OWN, kind: Kind::Object, schema: String::new() };
    let ready = Barrier::new(4);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                let miss = cache.get(&key()).is_none();
                let grammar = Arc::new(Grammar::json_object(&OWN));
                ready.wait();
                assert!(miss);
                cache.insert(key(), &grammar);
            });
        }
    });
    let compiler = Compiler { cache: Some(&cache), group: CacheRetention::default(), options: OWN };
    for _ in 0..4 {
        compiler.grammar(Kind::Object, String::new(), "the JSON object").unwrap();
    }
    assert_eq!(cache.observed(), (Activity { lookups: 8, hits: 4, inserts: 1 }, 1));
}

fn structured(path: &str) -> Value {
    let schema = json!({"type": "object", "properties": {"a": {"const": 1}}, "required": ["a"], "additionalProperties": false});
    let messages = json!([{"role": "user", "content": "q"}]);
    match path {
        CHAT => json!({"model": "spark", "messages": messages,
            "response_format": {"type": "json_schema", "json_schema": {"name": "output", "strict": true, "schema": schema}}}),
        RESPONSES => json!({"model": "spark", "input": "q",
            "text": {"format": {"type": "json_schema", "name": "output", "strict": true, "schema": schema}}}),
        MESSAGES => json!({"model": "spark", "max_tokens": 64, "messages": messages,
            "output_config": {"format": {"type": "json_schema", "schema": schema}}}),
        _ => unreachable!(),
    }
}

async fn send(rig: &Rig, path: &str, body: &Value, sub_agent: bool) -> Value {
    let mut request = to(path, &body.to_string());
    request.headers_mut().insert("anthropic-version", "2023-06-01".parse().unwrap());
    if sub_agent {
        request.headers_mut().insert("x-claude-code-agent-id", "child".parse().unwrap());
    }
    let (status, _, reply) = call(&rig.app, request).await;
    assert_eq!(status.as_u16(), 200, "{path}: {reply}");
    serde_json::from_str(&reply).unwrap()
}

fn with(mut body: Value, fields: Value) -> Value {
    body.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
    body
}

#[tokio::test]
async fn each_generation_endpoint_obeys_the_grammar_cache_policy() {
    let off = scripted(server_config());
    assert!(off.state.0.grammars.is_none());
    let cfg = ServerConfig { cache_grammars: true, ..server_config() };
    let options = EngineOptions { retention: RetentionLimits { max_ttl: Duration::ZERO, ..Default::default() }, ..Default::default() };
    let rig = scripted_over(cfg, options);
    let cache = rig.state.0.grammars.as_ref().unwrap();
    for path in [CHAT, RESPONSES, MESSAGES] {
        let body = structured(path);
        let keyed = with(body.clone(), json!({"prompt_cache_key": path, "x_cache_ttl_s": 300}));
        let (before, residents) = cache.observed();
        for warm in [false, true] {
            for (fields, policy, ttl) in [
                (json!({"x_cache": "use_only"}), CachePolicy::UseOnly, 300),
                (json!({"x_cache": "bypass"}), CachePolicy::Bypass, 300),
                (json!({"x_cache_ttl_s": 0}), CachePolicy::UseAndStore, 0),
                (json!({"prompt_cache_retention": "0s", "x_cache_ttl_s": null}), CachePolicy::UseAndStore, 0),
            ] {
                let snapshot = cache.observed();
                let request = with(keyed.clone(), fields);
                send(&rig, path, &request, false).await;
                let generate = rig.source.last();
                assert!(generate.constraint.is_some());
                assert_eq!((generate.cache, generate.retention.ttl), (policy, Some(Duration::from_secs(ttl))));
                assert_eq!(cache.observed(), snapshot, "{path}: {request}");
            }
            let eligible = if warm { with(keyed.clone(), json!({"x_cache": "use_and_store"})) } else { keyed.clone() };
            send(&rig, path, &eligible, false).await;
            let expected = Activity { lookups: before.lookups + 1 + usize::from(warm), hits: before.hits + usize::from(warm), inserts: before.inserts + 1 };
            assert_eq!(cache.observed(), (expected, residents + 1), "{path}");
        }
        send(&off, path, &keyed, false).await;
        assert!(off.state.0.grammars.is_none());
        let (fresh, cached) = (off.source.last(), rig.source.last());
        assert_eq!((fresh.cache, fresh.retention), (cached.cache, cached.retention));
        assert_same_answer(&rig, fresh, cached, &[r#"{"a": 1}"#, "</s>"]);
    }

    // Identical eligible unkeyed schemas share a group across the endpoints.
    let (before, residents) = cache.observed();
    for path in [CHAT, RESPONSES, MESSAGES] {
        send(&rig, path, &structured(path), false).await;
    }
    assert_eq!(cache.observed(), (Activity { lookups: before.lookups + 3, hits: before.hits + 2, inserts: before.inserts + 1 }, residents + 1));
}

#[tokio::test]
async fn messages_groups_by_the_retention_hints_forwarded_to_the_engine() {
    let rig = scripted(ServerConfig { cache_grammars: true, fork_sub_agents: true, ..server_config() });
    let cache = rig.state.0.grammars.as_ref().unwrap();
    let base = with(structured(MESSAGES), json!({"metadata": {"user_id": "session"}, "cache_control": {"type": "ephemeral"}}));
    let normal = CacheRetention { key: Some(CacheKey::of(b"session")), ttl: Some(Duration::from_secs(300)), ..Default::default() };
    let mut activity = Activity::default();
    for (fields, sub, expected, hit) in [
        (json!({}), false, normal, false),
        (json!({"metadata": {"user_id": "other"}, "prompt_cache_key": "session", "x_cache_ttl_s": 300}), false, normal, true),
        (json!({"prompt_cache_key": "other"}), false, CacheRetention { key: Some(CacheKey::of(b"other")), ..normal }, false),
        (json!({"x_cache_priority": "high"}), false, CacheRetention { priority: CachePriority::High, ..normal }, false),
        (json!({"cache_control": {"type": "ephemeral", "ttl": "1h"}}), false, CacheRetention { ttl: Some(Duration::from_secs(3600)), ..normal }, false),
        (json!({}), true, CacheRetention { ttl: None, ..normal }, false),
        (json!({"cache_control": {"type": "ephemeral", "ttl": "1h"}, "x_cache_ttl_s": 300}), true, normal, true),
    ] {
        let request = with(base.clone(), fields);
        send(&rig, MESSAGES, &request, sub).await;
        let submitted = rig.source.last();
        assert_eq!((submitted.retention, submitted.fork_parent), (expected, sub));
        activity.lookups += 1;
        activity.hits += usize::from(hit);
        activity.inserts += usize::from(!hit);
        assert_eq!(cache.observed(), (activity, activity.inserts));
    }
    let before = rig.source.requests.lock().unwrap().len();
    let counted = send(&rig, COUNT, &base, true).await;
    assert!(counted["input_tokens"].as_u64().unwrap() > 0);
    assert_eq!(rig.source.requests.lock().unwrap().len(), before);
    assert_eq!(cache.observed(), (activity, activity.inserts));
}

fn assert_same_answer(rig: &Rig, fresh: GenerateRequest, cached: GenerateRequest, pieces: &[&str]) {
    assert_eq!(fresh.prompt, cached.prompt);
    let (mut reference, mut answer) = (fresh.constraint.unwrap(), cached.constraint.unwrap());
    let ids = rig.ids(pieces);
    let words = (rig.engine.info().vocab_size as usize).div_ceil(64);
    for (i, &id) in ids.iter().enumerate() {
        let drafts = &ids[i..ids.len().min(i + 2)];
        let mut a = vec![0; words * (1 + drafts.len())];
        let mut b = a.clone();
        answer.masks(drafts, &mut a);
        reference.masks(drafts, &mut b);
        assert_eq!(a, b, "{pieces:?} at token {i}");
        assert!(sparkplug_grammar::mask_has(&a, id), "{pieces:?} at token {i}");
        answer.commit(&[id]);
        reference.commit(&[id]);
    }
}

fn named_tool(name: &str, group: &str, parallel: bool) -> Value {
    json!({
        "model": "spark", "messages": [{"role": "user", "content": "q"}], "max_tokens": 64,
        "tools": [{"type": "function", "function": {"name": name, "strict": true, "parameters": {
            "type": "object", "properties": {"a": {"const": 1}}, "required": ["a"], "additionalProperties": false
        }}}],
        "tool_choice": {"type": "function", "function": {"name": name}},
        "prompt_cache_key": group, "parallel_tool_calls": parallel, "x_named_tool_only": true
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_named_tools_keep_their_own_answer_state_through_eviction() {
    let fresh = scripted(server_config());
    let rig = Arc::new(scripted(ServerConfig { cache_grammars: true, ..server_config() }));
    let cache = rig.state.0.grammars.as_ref().unwrap();
    let cases = [("one", "a", false), ("two", "b", true), ("three", "a", true), ("four", "b", false)];
    let bodies = cases.map(|(name, group, parallel)| named_tool(name, group, parallel));
    for body in &bodies[..2] {
        send(&rig, CHAT, body, false).await;
    }
    assert_eq!(cache.observed(), (Activity { lookups: 2, hits: 0, inserts: 2 }, 2));
    rig.source.requests.lock().unwrap().clear();

    let ready = Arc::new(tokio::sync::Barrier::new(cases.len()));
    let concurrent = bodies.clone().map(|body| {
        let (ready, rig) = (ready.clone(), rig.clone());
        tokio::spawn(async move {
            ready.wait().await;
            send(&rig, CHAT, &body, false).await;
        })
    });
    for answer in concurrent {
        answer.await.unwrap();
    }
    assert_eq!(cache.observed(), (Activity { lookups: 6, hits: 4, inserts: 2 }, 2));
    let held = std::mem::take(&mut *rig.source.requests.lock().unwrap());
    assert_eq!(held.len(), cases.len());

    // Make B the least recently used entry, and then promote A after filling the cache.
    send(&rig, CHAT, &bodies[1], false).await;
    send(&rig, CHAT, &bodies[0], false).await;
    let compiler = Compiler { cache: Some(cache), group: CacheRetention::default(), options: OWN };
    let fill = |i| compiler.grammar(Kind::Schema { strict: true }, format!(r#"{{"const":{i}}}"#), "the schema").unwrap();
    for i in 0..(ENTRIES - 2) {
        fill(i);
    }
    send(&rig, CHAT, &bodies[0], false).await;
    let (before, n) = cache.observed();
    assert_eq!(n, ENTRIES);
    fill(ENTRIES - 2);
    assert_eq!(cache.observed(), (Activity { lookups: before.lookups + 1, inserts: before.inserts + 1, ..before }, ENTRIES));

    // The held B requests still accept the same continuations as their fresh counterparts.
    let arguments = r#"{"a": 1}"#;
    for ((name, _, parallel), body) in cases.into_iter().zip(&bodies) {
        send(&fresh, CHAT, body, false).await;
        let reference = fresh.source.last();
        let cached = held.iter().find(|request| request.prompt == reference.prompt).expect("a request with this tool name");
        let pieces = if parallel { vec![arguments, "[TOOL_CALLS]", name, "[ARGS]", arguments, "</s>"] } else { vec![arguments, "</s>"] };
        assert_same_answer(&rig, reference, cached.clone(), &pieces);
    }
    let (before, _) = cache.observed();
    send(&rig, CHAT, &bodies[0], false).await;
    assert_eq!(cache.observed(), (Activity { lookups: before.lookups + 1, hits: before.hits + 1, ..before }, ENTRIES));
    send(&rig, CHAT, &bodies[1], false).await;
    assert_eq!(cache.observed(), (Activity { lookups: before.lookups + 2, hits: before.hits + 1, inserts: before.inserts + 1 }, ENTRIES));
}
