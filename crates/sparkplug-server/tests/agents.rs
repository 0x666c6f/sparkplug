//! Request shapes from Claude Code 2.1.354 (`/v1/messages`), Codex CLI 0.178.0 and Pi 1.11.0 (`/v1/responses`).
//! The texts are not theirs.
mod common;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::*;
use serde_json::{json, Value};
use sparkplug_core::engine::{Event, FinishReason};
use sparkplug_core::{EngineError, Rejected};

const MESSAGES: &str = "/v1/messages?beta=true";
const COUNT: &str = "/v1/messages/count_tokens?beta=true";
const RESPONSES: &str = "/v1/responses";

/// Room for the definitions of some tools, with a tokenizer that needs many tokens for them.
fn rig() -> Rig {
    scripted_over(server_config(), EngineOptions { max_context: 4096, ..Default::default() })
}

async fn send(rig: &Rig, path: &str, body: &Value) -> (StatusCode, String) {
    let (status, _, text) = send_for_headers(rig, path, body).await;
    (status, text)
}

async fn send_for_headers(rig: &Rig, path: &str, body: &Value) -> (StatusCode, Vec<(String, String)>, String) {
    let mut request = Request::post(path).header("content-type", "application/json").header("authorization", "Bearer local-test-key");
    let headers: &[(&str, &str)] = if path == RESPONSES {
        &[
            ("accept", "text/event-stream"),
            ("originator", "codex_exec"),
            ("session-id", "s"),
            ("thread-id", "s"),
            ("x-codex-beta-features", "remote_compaction_v2"),
            ("x-codex-exclude", "tools"),
            ("x-codex-exclude-stream-fields", "delta.sequence_number,reasoning.added.encrypted_content"),
            ("x-codex-turn-metadata", "{\"session_id\":\"s\"}"),
        ]
    } else {
        &[
            (
                "anthropic-beta",
                "claude-code-20250219,interleaved-thinking-2025-05-14,context-management-2025-06-27,advanced-tool-use-2025-11-20,effort-2025-11-24",
            ),
            ("anthropic-dangerous-direct-browser-access", "true"),
            ("anthropic-version", "2023-06-01"),
            ("x-app", "cli"),
            ("x-claude-code-session-id", "s"),
            ("x-stainless-retry-count", "0"),
        ]
    };
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    call(&rig.app, request.body(Body::from(body.to_string())).unwrap()).await
}

/// The prompt of a request that has to be answered.
async fn prompt_of(rig: &Rig, path: &str, body: &Value) -> String {
    let (status, text) = send(rig, path, body).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    rig.show(&rig.source.last().prompt)
}

/// The message of a request that is refused.
async fn refused(rig: &Rig, path: &str, body: &Value) -> String {
    let (status, text) = send(rig, path, body).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{text}");
    serde_json::from_str::<Value>(&text).unwrap()["error"]["message"].as_str().unwrap().to_owned()
}

// ---------------------------------------------------------------------------------------------
// Claude Code.
// ---------------------------------------------------------------------------------------------

fn claude_tool(name: &str, more: Value) -> Value {
    let mut tool = json!({"name": name, "description": format!("Is {name}."), "input_schema": {"$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"], "additionalProperties": false}});
    tool.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    tool
}

fn claude_code(messages: Value, tools: Value) -> Value {
    json!({
        "model": "spark", "messages": messages,
        "system": [
            {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.354.abc; cc_entrypoint=sdk-cli;"},
            {"type": "text", "text": "You are an agent.", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "\nBe exact.", "cache_control": {"type": "ephemeral"}},
        ],
        "tools": tools, "metadata": {"user_id": "{\"device_id\":\"d\",\"account_uuid\":\"\",\"session_id\":\"s\"}"}, "max_tokens": 32000,
        "thinking": {"type": "adaptive", "display": "updates"}, "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
        "output_config": {"effort": "high"}, "stream": true,
    })
}

/// The conversation up to the result of a search for tools, which is `found`.
fn searched(found: Value) -> Value {
    json!([
        {"role": "user", "content": [{"type": "text", "text": "<system-reminder>\nx\n</system-reminder>\n"}, {"type": "text", "text": "Use the notebook."}]},
        {"role": "system", "content": "# Environment"},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "It is not here.", "signature": "sparkplug-unsigned"},
            {"type": "tool_use", "id": "a1B2c3D4e", "name": "ToolSearch", "input": {"query": "select:NotebookEdit"}},
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a1B2c3D4e", "content": found, "cache_control": {"type": "ephemeral"}}]},
    ])
}

/// Claude Code sends the definition of a tool once its `ToolSearch` has found it, and marks it `defer_loading`. The model
/// reads it where it was found, so all of the prompt before that is the one that the cache has.
#[tokio::test]
async fn claude_code_finds_a_tool_and_the_prompt_goes_on_from_where_it_was() {
    let rig = rig();
    let (deferred, search) = (json!({"defer_loading": true}), claude_tool("ToolSearch", json!({})));
    let placeholder = claude_tool("DeferredToolPlaceholder", deferred.clone());
    let first = json!([
        {"role": "user", "content": [{"type": "text", "text": "<system-reminder>\nx\n</system-reminder>\n"}, {"type": "text", "text": "Use the notebook."}]},
        {"role": "system", "content": [{"type": "text", "text": "# Environment", "cache_control": {"type": "ephemeral"}}]},
    ]);
    rig.say(&[&["[THINK]", "It is not here.", "[/THINK]", "[TOOL_CALLS]", "ToolSearch", "[ARGS]", "{\"query\": \"select:NotebookEdit\"}", "</s>"]]);
    let before = prompt_of(&rig, MESSAGES, &claude_code(first, json!([search, placeholder]))).await;
    assert!(before.contains("\"ToolSearch\"") && !before.contains("DeferredToolPlaceholder"), "{before}");

    let tools = json!([claude_tool("NotebookEdit", deferred), search, placeholder]);
    let found = searched(json!([{"type": "tool_reference", "tool_name": "NotebookEdit"}]));
    let ask = claude_code(found, tools.clone());
    rig.say(&[&["[TOOL_CALLS]", "NotebookEdit", "[ARGS]", "{\"query\": \"x\"}", "</s>"]]);
    let (status, stream) = send(&rig, MESSAGES, &ask).await;
    assert_eq!(status, StatusCode::OK, "{stream}");
    assert!(stream.contains("\"name\":\"NotebookEdit\"") && stream.contains("\"stop_reason\":\"tool_use\""), "{stream}");
    let sent = rig.source.last().prompt;
    let definition = "{\"type\": \"function\", \"function\": {\"name\": \"NotebookEdit\", \"description\": \"Is NotebookEdit.\", \"parameters\": \
        {\"$schema\": \"https://json-schema.org/draft/2020-12/schema\", \"additionalProperties\": false, \"properties\": {\"query\": {\"type\": \"string\"}}, \
        \"required\": [\"query\"], \"type\": \"object\"}}}";
    let called = "[THINK]It is not here.[/THINK][TOOL_CALLS]ToolSearch[ARGS]{\"query\": \"select:NotebookEdit\"}</s>";
    assert_eq!(rig.show(&sent), format!("{before}{called}[TOOL_RESULTS]{definition}[/TOOL_RESULTS]"));

    let (status, count) = send(&rig, COUNT, &ask).await;
    assert_eq!((status, serde_json::from_str::<Value>(&count).unwrap()), (StatusCode::OK, json!({"input_tokens": sent.len()})));

    // Several, with a text among them.
    let many = json!([{"type": "text", "text": "Found:\n"}, {"type": "tool_reference", "tool_name": "NotebookEdit"}, {"type": "tool_reference", "tool_name": "DeferredToolPlaceholder"}]);
    let prompt = prompt_of(&rig, MESSAGES, &claude_code(searched(many), tools.clone())).await;
    assert!(
        prompt.contains(&format!("[TOOL_RESULTS]Found:\n{definition}\n{{\"type\": \"function\", \"function\": {{\"name\": \"DeferredToolPlaceholder\"")),
        "{prompt}"
    );

    // As Anthropic refuses them.
    let nothing = searched(json!([{"type": "tool_reference", "tool_name": "Nothing"}]));
    let says = "`messages[3].content[0].content[0]`: Tool reference 'Nothing' not found in available tools";
    assert_eq!(refused(&rig, MESSAGES, &claude_code(nothing.clone(), tools.clone())).await, says);
    assert_eq!(refused(&rig, COUNT, &claude_code(nothing, tools)).await, says);
    let all = claude_code(json!([{"role": "user", "content": "q"}]), json!([placeholder]));
    assert_eq!(refused(&rig, MESSAGES, &all).await, "at least one tool must have defer_loading=false: all tools cannot be deferred");
}

/// As Anthropic refuses them. The definition of a tool is found by its name, so a deferred one that a
/// `tool_reference` names would take a plain one that is called the same out of the prompt.
#[tokio::test]
async fn two_tools_of_one_name_are_refused_with_the_place_of_both() {
    let rig = rig();
    let ask = |tools: Value| claude_code(json!([{"role": "user", "content": "q"}]), tools);
    let (f, g, later) = (claude_tool("f", json!({})), claude_tool("g", json!({})), claude_tool("f", json!({"defer_loading": true})));
    for path in [MESSAGES, COUNT] {
        for tools in [json!([f, g, f]), json!([f, g, later]), json!([later, g, f])] {
            let says = "`tools[0]` and `tools[2]` are both called \"f\": tool names must be unique, or a call would not say which it is of";
            assert_eq!(refused(&rig, path, &ask(tools)).await, says);
        }
    }
    // A name is what it is, letter by letter.
    let prompt = prompt_of(&rig, MESSAGES, &ask(json!([f, g, claude_tool("F", json!({}))]))).await;
    assert!(prompt.contains("\"name\": \"f\"") && prompt.contains("\"name\": \"F\""), "{prompt}");
}

/// Claude Code looks for these words, sums its conversation up and goes on with that. With others it gives up.
#[tokio::test]
async fn claude_code_is_told_that_its_prompt_is_too_long_in_the_words_it_knows() {
    let rig = scripted(server_config());
    let ask = |words: usize| claude_code(json!([{"role": "user", "content": "x ".repeat(words)}]), json!([]));
    let long = ask(2_000);
    let (_, count) = send(&rig, COUNT, &long).await;
    let tokens = serde_json::from_str::<Value>(&count).unwrap()["input_tokens"].as_u64().unwrap();
    assert_eq!(refused(&rig, MESSAGES, &long).await, format!("prompt is too long: {tokens} tokens > 1024 maximum"));
    // So long that nobody counts to the end.
    let says = refused(&rig, MESSAGES, &ask(100_000)).await;
    assert!(says.starts_with("prompt is too long: at least ") && says.ends_with(" tokens > 1024 maximum"), "{says}");
}

/// The name of an MCP server comes before that of its tool.
#[tokio::test]
async fn a_tool_of_an_mcp_server_can_have_a_long_name() {
    let rig = rig();
    let (longest, longer) = (format!("mcp__play__{}", "n".repeat(117)), format!("mcp__play__{}", "n".repeat(118)));
    assert_eq!(longest.len(), 128);
    let rule = "Function name must be a-z, A-Z, 0-9, or contain underscores and dashes, with a maximum length of 128.";

    let question = json!([{"role": "user", "content": "q"}]);
    rig.say(&[&["[TOOL_CALLS]", &longest, "[ARGS]", "{\"query\": \"x\"}", "</s>"]]);
    let (status, stream) = send(&rig, MESSAGES, &claude_code(question.clone(), json!([claude_tool(&longest, json!({}))]))).await;
    assert!(status == StatusCode::OK && stream.contains(&format!("\"name\":\"{longest}\"")), "{stream}");
    let says = refused(&rig, MESSAGES, &claude_code(question.clone(), json!([claude_tool(&longer, json!({}))]))).await;
    assert!(says.contains(rule), "{says}");

    let space =
        |name: &str| json!([{"type": "namespace", "name": "mcp__play", "description": "Tools in the mcp__play namespace.", "tools": [codex_tool(name)]}]);
    rig.say(&[&["[TOOL_CALLS]", &longest, "[ARGS]", "{\"query\": \"x\"}", "</s>"]]);
    let (status, stream) = send(&rig, RESPONSES, &codex(question.clone(), space(&longest[11..]))).await;
    assert_eq!(status, StatusCode::OK, "{stream}");
    let item = &assembled_items(&response_events(&stream))[0];
    assert_eq!((&item["namespace"], &item["name"]), (&json!("mcp__play"), &json!(longest[11..])));
    let says = refused(&rig, RESPONSES, &codex(question, space(&longer[11..]))).await;
    assert!(says.contains(rule), "{says}");
}

/// The turns of a conversation that broke off, in the form in which Claude Code sends them on with the next question. It
/// gives every call that it keeps a result.
#[tokio::test]
async fn claude_code_goes_on_after_a_turn_that_broke_off() {
    let rig = rig();
    let text = |text: &str| json!({"type": "text", "text": text});
    let call = |id: &str, input: Value| json!({"type": "tool_use", "id": id, "name": "Bash", "input": input});
    let result = |id: &str, says: &str, failed: bool| json!({"type": "tool_result", "tool_use_id": id, "content": says, "is_error": failed});
    let rejected = "The user doesn't want to proceed with this tool use.";
    let unread = "<tool_use_error>InputValidationError: Bash was called with input that could not be parsed as JSON.</tool_use_error>";
    for (what, turns, end) in [
        // Interrupted (SIGINT) while the model spoke, or wrote a call: what it had said stays, the call does not.
        ("a text", vec![json!([text("Half of ")]), json!([text("[Request interrupted by user]")])], "Half of </s>[INST][Request interrupted by user][/INST]"),
        // One call was complete, and ran.
        (
            "the second call",
            vec![json!([call("a1B2c3D4e", json!({"command": "echo hi"}))]), json!([result("a1B2c3D4e", "hi", false), text("[Request interrupted by user]")])],
            "[TOOL_CALLS]Bash[ARGS]{\"command\": \"echo hi\"}</s>[TOOL_RESULTS]hi[/TOOL_RESULTS][INST][Request interrupted by user][/INST]",
        ),
        // Interrupted while the tool ran.
        (
            "a tool",
            vec![
                json!([text("Now."), call("a1B2c3D4e", json!({"command": "sleep 30"}))]),
                json!([result("a1B2c3D4e", rejected, true), text("[Request interrupted by user for tool use]")]),
            ],
            "[/TOOL_RESULTS][INST][Request interrupted by user for tool use][/INST]",
        ),
        // The budget cut the arguments: it says so to the model by itself, and asks again.
        (
            "the arguments",
            vec![
                json!([text("Now."), call("a1B2c3D4e", json!({"__unparsedToolInput": {"raw": "{\"command\": \"echo hi", "len": 20}}))]),
                json!([result("a1B2c3D4e", unread, true)]),
            ],
            "could not be parsed as JSON.</tool_use_error>[/TOOL_RESULTS]",
        ),
    ] {
        let mut messages = vec![json!({"role": "user", "content": [text("q")]}), json!({"role": "system", "content": "# Environment"})];
        messages.extend(turns.into_iter().zip(["assistant", "user"]).map(|(content, role)| json!({"role": role, "content": content})));
        let tools = json!([claude_tool("Bash", json!({}))]);
        let prompt = prompt_of(&rig, MESSAGES, &claude_code(json!(messages), tools.clone())).await;
        assert!(prompt.ends_with(end), "{what}: {prompt}");
        messages.push(json!({"role": "assistant", "content": [text("No response requested.")]}));
        messages.push(json!({"role": "user", "content": [text("Go on.")]}));
        let prompt = prompt_of(&rig, MESSAGES, &claude_code(json!(messages), tools)).await;
        assert!(prompt.ends_with("No response requested.</s>[INST]Go on.[/INST]"), "{what}: {prompt}");
    }
}

/// A conversation that lacks the result of a call is refused at once and not one turn later, with the words that Claude
/// Code has a remedy for.
#[tokio::test]
async fn a_tool_use_without_its_result_is_refused_before_the_conversation_goes_on() {
    let rig = rig();
    let call = |id: &str| json!({"type": "tool_use", "id": id, "name": "Bash", "input": {}});
    let result = |id: &str| json!({"type": "tool_result", "tool_use_id": id, "content": "r"});
    let text = json!({"type": "text", "text": "Never mind."});
    let next = [json!({"role": "assistant", "content": "Fine."}), json!({"role": "user", "content": "Go on."})];
    let words = "`tool_use` ids were found without `tool_result` blocks immediately after";
    for (calls, answers, missing) in [
        (vec![call("a1B2c3D4e")], json!([text]), Some("a1B2c3D4e")),
        (vec![call("a1B2c3D4e")], json!("Never mind."), Some("a1B2c3D4e")),
        (vec![call("a1B2c3D4e"), call("f5G6h7I8j")], json!([result("f5G6h7I8j")]), Some("a1B2c3D4e")),
        (vec![call("a1B2c3D4e"), call("f5G6h7I8j")], json!([text]), Some("a1B2c3D4e, f5G6h7I8j")),
        (vec![call("a1B2c3D4e"), call("f5G6h7I8j")], json!([result("f5G6h7I8j"), result("a1B2c3D4e"), text]), None),
    ] {
        let mut messages =
            vec![json!({"role": "user", "content": "q"}), json!({"role": "assistant", "content": calls}), json!({"role": "user", "content": answers})];
        // As it comes first, and with the next turn behind it: the verdict stays.
        for _ in 0..2 {
            let ask = claude_code(json!(messages), json!([claude_tool("Bash", json!({}))]));
            for path in [MESSAGES, COUNT] {
                match missing {
                    None => assert_eq!(send(&rig, path, &ask).await.0, StatusCode::OK),
                    Some(ids) => {
                        let rule = "Each `tool_use` block must have a corresponding `tool_result` block in the next message.";
                        assert_eq!(refused(&rig, path, &ask).await, format!("`messages[1]`: {words}: {ids}. {rule}"));
                    }
                }
            }
            messages.extend(next.clone());
        }
    }
    // The other two that it knows.
    let ask = |calls: Value, answers: Value| {
        claude_code(json!([{"role": "user", "content": "q"}, {"role": "assistant", "content": calls}, {"role": "user", "content": answers}]), json!([]))
    };
    let says = refused(&rig, MESSAGES, &ask(json!("Fine."), json!([result("a1B2c3D4e")]))).await;
    assert!(says.starts_with("unexpected `tool_use_id` found in `tool_result` blocks"), "{says}");
    let says = refused(&rig, MESSAGES, &ask(json!([call("a1B2c3D4e"), call("a1B2c3D4e")]), json!([result("a1B2c3D4e")]))).await;
    assert!(says.starts_with("`tool_use` ids must be unique"), "{says}");
}

/// An answer ends where the context does, whatever `max_tokens` says: the request is not refused for that, and what
/// ended the answer is not its budget.
#[tokio::test]
async fn claude_code_is_told_when_the_context_ended_its_answer() {
    let rig = scripted(server_config());
    let question = json!([{"role": "user", "content": "x ".repeat(100)}]);
    let mut ask = claude_code(question, json!([claude_tool("Bash", json!({}))]));
    let (_, count) = send(&rig, COUNT, &ask).await;
    let room = 1024 - serde_json::from_str::<Value>(&count).unwrap()["input_tokens"].as_u64().unwrap();
    // Its own `max_tokens`, one token more than there is room for, and exactly as many.
    for (budget, reason) in [(32_000, "model_context_window_exceeded"), (room + 1, "model_context_window_exceeded"), (room, "max_tokens"), (12, "max_tokens")] {
        ask["max_tokens"] = json!(budget);
        for (says, call) in [(&["It", " is"][..], false), (&["[TOOL_CALLS]", "Bash", "[ARGS]", "{\"command\": \"ec"], true)] {
            rig.say(&[says]);
            ask["stream"] = json!(true);
            let (status, stream) = send(&rig, MESSAGES, &ask).await;
            assert_eq!(status, StatusCode::OK, "{stream}");
            assert_eq!(u64::from(rig.source.last().max_new_tokens), room.min(budget));
            assert!(stream.contains(&format!("\"stop_reason\":\"{reason}\"")) && stream.contains("\"tool_use\"") == call, "{budget}: {stream}");
            rig.say(&[says]);
            ask["stream"] = json!(false);
            let whole: Value = serde_json::from_str(&send(&rig, MESSAGES, &ask).await.1).unwrap();
            assert_eq!(whole["stop_reason"], reason, "{budget}");
        }
    }
}

/// Claude Code asks for a summary with the same tools, the same system prompt and the same messages: only the last one is
/// longer. So all of the conversation comes from the cache.
#[tokio::test]
async fn the_request_of_claude_code_for_a_summary_begins_with_the_prompt_before_it() {
    let rig = rig();
    let tools = json!([claude_tool("Bash", json!({}))]);
    let text = |text: &str| json!({"type": "text", "text": text});
    let mut messages = vec![
        json!({"role": "user", "content": [text("<system-reminder>\nx\n</system-reminder>\n"), text("q")]}),
        json!({"role": "system", "content": "# Environment"}),
        json!({"role": "assistant", "content": [text("Fine.")]}),
        json!({"role": "user", "content": [{"type": "text", "text": "Go on.", "cache_control": {"type": "ephemeral"}}]}),
    ];
    let before = prompt_of(&rig, MESSAGES, &claude_code(json!(messages), tools.clone())).await;
    messages[3] = json!({"role": "user", "content": [text("Go on.\n"), text("CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.")]});
    let summary = prompt_of(&rig, MESSAGES, &claude_code(json!(messages), tools)).await;
    let common = before.strip_suffix("[/INST]").unwrap();
    assert!(summary.starts_with(common), "{before}\n{summary}");
}

// ---------------------------------------------------------------------------------------------
// Pi.
// ---------------------------------------------------------------------------------------------

/// Pi sends the selected effort on every call. It restores a saved medium as high with this model's map.
#[tokio::test]
async fn pi_keeps_its_effort_and_tool_history() {
    let guide = include_str!("../../../docs/CODING_AGENTS.md");
    let section = guide.split_once("## Pi with Responses").unwrap().1;
    let example = section.split_once("```json\n").unwrap().1.split_once("\n```").unwrap().0;
    let config: Value = serde_json::from_str(example).unwrap();
    let provider = &config["providers"]["sparkplug"];
    assert_eq!(provider["api"], "openai-responses");
    let model = &provider["models"][0];
    assert_eq!(model["reasoning"], true);
    let levels = &model["thinkingLevelMap"];
    assert_eq!(levels, &json!({"off":"none","minimal":null,"low":"low","medium":null,"high":"high","xhigh":null,"max":"max"}));

    let rig = rig();
    let mut input = vec![
        json!({"role":"developer","content":"Read files on request."}),
        json!({"role":"user","content":[{"type":"input_text","text":"Inspect the project."}]}),
    ];
    let request = |effort: &str, history: &[Value]| {
        let mut ask = json!({
            "model":model["id"], "input":history, "stream":true, "prompt_cache_key":"s", "store":false, "max_output_tokens":model["maxTokens"],
            "tools":[{"type":"function","name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}],
            "reasoning":{"effort":effort,"summary":"auto"}, "include":["reasoning.encrypted_content"]
        });
        if effort == "none" {
            ask["reasoning"] = json!({"effort":"none"});
            ask.as_object_mut().unwrap().remove("include");
        }
        ask.to_string()
    };
    assert_eq!(rig.refusal(RESPONSES, &request("medium", &input)).await, (400, "invalid_value".into(), Some("reasoning.effort".into())));
    for level in ["off", "low", "high", "max"] {
        let effort = levels[level].as_str().unwrap();
        rig.say(&[&["Done.", "</s>"]]);
        let events = response_events(&rig.stream_of(RESPONSES, &request(effort, &input)).await);
        assert_eq!(events.last().unwrap()["type"], "response.completed");
        assert_eq!(events.last().unwrap()["response"]["reasoning"]["effort"], effort);
    }

    let read = ["[THINK]", "Read once.", "[/THINK]", "[TOOL_CALLS]", "read", "[ARGS]", r#"{"path": "issue.txt"}"#, "</s>"];
    rig.say(&[&read]);
    let first = response_events(&rig.stream_of(RESPONSES, &request("high", &input)).await);
    let items = assembled_items(&first);
    let [thought, call] = &items[..] else { panic!("{items:?}") };
    assert_eq!(thought["content"][0]["text"], "Read once.");
    assert_eq!(call["name"], "read");
    let mut expected = rig.source.last().prompt;
    expected.extend(rig.ids(&read));
    expected.extend(rig.ids(&["[TOOL_RESULTS]", "Issue text\n", "[/TOOL_RESULTS]"]));
    input.extend([thought.clone(), call.clone(), json!({"type":"function_call_output","call_id":call["call_id"],"output":"Issue text\n"})]);
    rig.say(&[&["Done.", "</s>"]]);
    let last = response_events(&rig.stream_of(RESPONSES, &request(levels["high"].as_str().unwrap(), &input)).await);
    assert_eq!(rig.source.last().prompt, expected);
    assert_eq!(last.last().unwrap()["type"], "response.completed");
    let answer = assembled_items(&last);
    assert_eq!(answer.len(), 1);
    assert_eq!(answer[0]["content"][0]["text"], "Done.");
}

// ---------------------------------------------------------------------------------------------
// Codex CLI.
// ---------------------------------------------------------------------------------------------

fn codex_tool(name: &str) -> Value {
    json!({"type": "function", "name": name, "description": format!("Is {name}."), "strict": false,
           "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"], "additionalProperties": false}})
}

fn codex_tools() -> Value {
    json!([
        codex_tool("exec_command"),
        {"type": "namespace", "name": "message_user", "description": "Ask the user.", "tools": [codex_tool("request_user_input")]},
        codex_tool("view_image"),
        {"type": "namespace", "name": "goals", "description": "Tools in the goals namespace.", "tools": [codex_tool("create_goal"), codex_tool("get_goal")]},
    ])
}

fn codex(input: Value, tools: Value) -> Value {
    json!({
        "model": "spark", "stream": true, "input": input, "tools": tools, "tool_choice": "auto", "parallel_tool_calls": true,
        "reasoning": {"summary": "auto"}, "store": false, "include": ["reasoning.encrypted_content"], "prompt_cache_key": "s",
        "client_metadata": {"session_id": "s", "thread_id": "s", "turn_id": "t"},
    })
}

/// The items that Codex begins with.
fn beginning() -> Vec<Value> {
    let item = |role: &str, texts: &[&str]| {
        let content: Vec<Value> = texts.iter().map(|text| json!({"type": "input_text", "text": text})).collect();
        json!({"type": "message", "id": "msg_1", "role": role, "content": content})
    };
    vec![
        item("developer", &["You are an agent."]),
        item("developer", &["<skills_instructions>\n</skills_instructions>", "<permissions instructions>\n</permissions instructions>"]),
        item("user", &["<environment_context>\n</environment_context>"]),
        item("user", &["Make a goal."]),
    ]
}

/// Codex has the functions of its features and of MCP servers in namespaces. The model knows them by both names, and
/// Codex gets the two back apart. What it was answered it sends back, and that is the same prompt again.
#[tokio::test]
async fn codex_calls_a_function_in_a_namespace_and_sends_the_call_back() {
    let rig = rig();
    let call = "[THINK]Hm.[/THINK][TOOL_CALLS]goals__create_goal[ARGS]{\"query\": \"Say hello.\"}</s>";
    rig.say(&[&["[THINK]", "Hm.", "[/THINK]", "[TOOL_CALLS]", "goals__create"], &["_goal", "[ARGS]", "{\"query\":"], &[" \"Say hello.\"}", "</s>"]]);
    let (status, stream) = send(&rig, RESPONSES, &codex(json!(beginning()), codex_tools())).await;
    assert_eq!(status, StatusCode::OK, "{stream}");
    let before = rig.show(&rig.source.last().prompt);
    for (name, description) in [
        ("exec_command", "Is exec_command."),
        ("message_user__request_user_input", "Ask the user.\\n\\nIs request_user_input."),
        ("view_image", "Is view_image."),
        ("goals__create_goal", "Tools in the goals namespace.\\n\\nIs create_goal."),
        ("goals__get_goal", "Is get_goal."),
    ] {
        assert!(before.contains(&format!("{{\"name\": \"{name}\", \"description\": \"{description}\", \"parameters\"")), "{name}: {before}");
    }

    let events = response_events(&stream);
    let items = assembled_items(&events);
    let response = &events.last().unwrap()["response"];
    assert_eq!((&response["output"], &response["tools"]), (&json!(items), &codex_tools()));
    let [thought, called] = &items[..] else { panic!("{items:?}") };
    assert_eq!((&called["type"], &called["name"], &called["namespace"]), (&json!("function_call"), &json!("create_goal"), &json!("goals")));
    let done = events.iter().find(|e| e["type"] == "response.function_call_arguments.done").unwrap();
    assert_eq!(done["name"], "create_goal");

    // In the form in which Codex keeps them. It adds what one of its functions says that nobody called.
    let mut input = beginning();
    input.push(json!({"type": "reasoning", "id": thought["id"], "summary": [], "content": thought["content"], "encrypted_content": null}));
    input.push(json!({"type": "function_call", "status": "completed", "id": called["id"], "name": "create_goal", "namespace": "goals",
                      "arguments": called["arguments"], "call_id": called["call_id"]}));
    input.push(json!({"type": "function_call_output", "id": "fco_1", "call_id": called["call_id"], "output": "{\"goal\":{}}"}));
    let result = format!("{before}{call}[TOOL_RESULTS]{{\"goal\":{{}}}}[/TOOL_RESULTS]");
    assert_eq!(prompt_of(&rig, RESPONSES, &codex(json!(input), codex_tools())).await, result);
    input.push(json!({"type": "function_call_output", "id": "fco_2", "name": "goal_objective", "namespace": "agent", "output": "Say hello."}));
    let uncalled = "[TOOL_CALLS]agent__goal_objective[ARGS]{}</s>[TOOL_RESULTS]Say hello.[/TOOL_RESULTS]";
    assert_eq!(prompt_of(&rig, RESPONSES, &codex(json!(input), codex_tools())).await, format!("{result}{uncalled}"));

    // Not in a stream it is the same.
    rig.say(&[&["[TOOL_CALLS]", "goals__get_goal", "[ARGS]", "{}", "[TOOL_CALLS]", "exec_command", "[ARGS]", "{}", "</s>"]]);
    let mut whole = codex(json!(beginning()), codex_tools());
    whole["stream"] = json!(false);
    let answer = rig.answer(RESPONSES, &whole.to_string()).await;
    let names = answer["output"].as_array().unwrap().iter().map(|item| (item["name"].clone(), item.get("namespace").cloned())).collect::<Vec<_>>();
    assert_eq!(names, [(json!("get_goal"), Some(json!("goals"))), (json!("exec_command"), None)]);
}

#[tokio::test]
async fn an_output_without_a_call_says_which_function_it_is_of() {
    let rig = rig();
    let call = json!({"type": "function_call", "call_id": "c", "name": "exec_command", "arguments": "{}"});
    let output = json!({"type": "function_call_output", "call_id": "c", "output": "r"});
    let uncalled = json!({"type": "function_call_output", "call_id": null, "name": "clock", "output": "noon"});
    let user = json!({"role": "user", "content": "q"});
    for (input, end) in [
        (json!([user, uncalled]), "[INST]q[/INST][TOOL_CALLS]clock[ARGS]{}</s>[TOOL_RESULTS]noon[/TOOL_RESULTS]"),
        // While another one runs.
        (
            json!([user, call, uncalled, output]),
            "[TOOL_CALLS]exec_command[ARGS]{}[TOOL_CALLS]clock[ARGS]{}</s>[TOOL_RESULTS]r[/TOOL_RESULTS][TOOL_RESULTS]noon[/TOOL_RESULTS]",
        ),
        // Again and again.
        (
            json!([user, uncalled, uncalled]),
            "[TOOL_CALLS]clock[ARGS]{}</s>[TOOL_RESULTS]noon[/TOOL_RESULTS][TOOL_CALLS]clock[ARGS]{}</s>[TOOL_RESULTS]noon[/TOOL_RESULTS]",
        ),
    ] {
        let prompt = prompt_of(&rig, RESPONSES, &codex(input, codex_tools())).await;
        assert!(prompt.ends_with(end), "{prompt}");
    }
    let nobody = json!({"type": "function_call_output", "output": "r"});
    let says = refused(&rig, RESPONSES, &codex(json!([user, nobody]), codex_tools())).await;
    assert_eq!(says, "`input[1]`: `call_id` is required, or the `name` of a function that ran without a call");
}

#[tokio::test]
async fn a_namespace_that_is_wrong_says_where() {
    let rig = rig();
    let space = |more: Value| {
        let mut space = json!({"type": "namespace", "name": "goals", "description": "x", "tools": [codex_tool("f")]});
        space.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
        json!([codex_tool("f"), space])
    };
    for (tools, says) in [
        (space(json!({"name": ""})), "`tools[1].name` must be a string that is not empty"),
        (space(json!({"description": 7})), "`tools[1].description` must be a string"),
        (space(json!({"tools": null})), "`tools[1].tools` must be an array of functions"),
        (space(json!({"tools": [codex_tool("f"), {"type": "function"}]})), "`tools[1].tools[1].name` must be a string that is not empty"),
        (
            space(json!({"tools": [{"type": "custom", "name": "f"}]})),
            "`tools[1].tools[0]` is of type \"custom\": the server runs no tools itself, and the client's are of type \"function\"",
        ),
        // Codex has this one unless its configuration says `web_search = "disabled"`.
        (
            json!([codex_tool("f"), {"type": "web_search", "external_web_access": false}]),
            "`tools[1]` is of type \"web_search\": the server runs no tools itself, and the client's are of type \"function\"",
        ),
    ] {
        assert_eq!(refused(&rig, RESPONSES, &codex(json!([{"role": "user", "content": "q"}]), tools)).await, says);
    }
    // One without functions, and one that says nothing of them.
    let prompt = prompt_of(&rig, RESPONSES, &codex(json!("q"), space(json!({"tools": []})))).await;
    assert!(!prompt.contains("goals"), "{prompt}");
    let prompt = prompt_of(&rig, RESPONSES, &codex(json!("q"), space(json!({"description": null})))).await;
    assert!(prompt.contains("{\"name\": \"goals__f\", \"description\": \"Is f.\""), "{prompt}");
    let tools = space(json!({"tools": [{"type": "function", "name": "f", "description": null}]}));
    let prompt = prompt_of(&rig, RESPONSES, &codex(json!("q"), tools)).await;
    assert!(prompt.contains("{\"name\": \"goals__f\", \"description\": \"x\""), "{prompt}");
    // The response repeats of one what the server knows, as it does of a function.
    let function = json!({"type": "function", "name": "f", "unknown": 1});
    let mut request = codex(json!("q"), space(json!({"unknown": 1, "tools": [function]})));
    request["stream"] = json!(false);
    rig.say(&[&["Hi.", "</s>"]]);
    let function = json!({"type": "function", "name": "f", "description": null, "parameters": null, "strict": null});
    let repeated = json!({"type": "namespace", "name": "goals", "description": "x", "tools": [function]});
    assert_eq!(rig.answer(RESPONSES, &request.to_string()).await["tools"], json!([codex_tool("f"), repeated]));
}

/// The model knows a function and its namespace as one name, and what it calls by that name is given back as the function of
/// one tool. It must not be another one.
#[tokio::test]
async fn two_functions_that_the_model_would_know_by_one_name_are_refused() {
    let rig = rig();
    let space = |name: &str, functions: &[&str]| {
        let functions: Vec<Value> = functions.iter().map(|name| codex_tool(name)).collect();
        json!({"type": "namespace", "name": name, "description": "x", "tools": functions})
    };
    let end = |name: &str| format!(": the model knows both as {name:?}, so a call would not say which it is of; rename one of them");
    for (tools, says, name) in [
        (
            json!([codex_tool("ns__f"), space("ns", &["g", "f"])]),
            "`tools[0]` is the function \"ns__f\", and `tools[1].tools[1]` is the function \"f\" of the namespace \"ns\"",
            "ns__f",
        ),
        (
            json!([space("ns", &["f"]), codex_tool("g"), codex_tool("ns__f")]),
            "`tools[0].tools[0]` is the function \"f\" of the namespace \"ns\", and `tools[2]` is the function \"ns__f\"",
            "ns__f",
        ),
        // Without a plain function among them.
        (
            json!([space("a", &["b__c"]), space("a__b", &["c"])]),
            "`tools[0].tools[0]` is the function \"b__c\" of the namespace \"a\", and `tools[1].tools[0]` is the function \"c\" of the namespace \"a__b\"",
            "a__b__c",
        ),
    ] {
        assert_eq!(refused(&rig, RESPONSES, &codex(json!("q"), tools)).await, format!("{says}{}", end(name)));
    }
    // Each of these has a name of its own, and what is called is what was meant. One that is there twice is the same function.
    let tools = json!([codex_tool("f"), codex_tool("ns_f"), space("ns", &["f"]), space("other", &["f"]), space("ns", &["f"])]);
    for (called, name, namespace) in [("f", "f", None), ("ns_f", "ns_f", None), ("ns__f", "f", Some("ns")), ("other__f", "f", Some("other"))] {
        rig.say(&[&["[TOOL_CALLS]", called, "[ARGS]", "{}", "</s>"]]);
        let mut request = codex(json!("q"), tools.clone());
        request["stream"] = json!(false);
        let call = rig.answer(RESPONSES, &request.to_string()).await["output"][0].clone();
        assert_eq!((call["name"].as_str(), call["namespace"].as_str()), (Some(name), namespace), "{call}");
    }
}

/// Codex keeps the items of an answer that it has whole. When the stream breaks off behind them, because the server is
/// restarted or the engine failed, it asks again by itself, and they are the end of its request: the answer goes on from
/// there. Refused, that is the end of the turn.
#[tokio::test]
async fn codex_asks_for_the_rest_of_an_answer_that_broke_off() {
    let rig = rig();
    rig.source.manual();
    let tools = codex_tools();
    let mut asked = 0;
    for (says, kept, more, end) in [
        // It had thought, and began to speak: the text is lost, and the thought is not.
        (&["[THINK]", "Hm.", "[/THINK]", "Half"][..], vec!["reasoning"], &["All of it."][..], "[THINK]Hm.[/THINK]"),
        // It had spoken, and began a call.
        (&["Now I look.", "[TOOL_CALLS]", "exec_command", "[ARGS]", "{\"que"], vec!["message"], &[" Done."], "Now I look."),
        (&["[THINK]", "Hm.", "[/THINK]", "So.", "[TOOL_CALLS]", "exec_command", "[ARGS]"], vec!["reasoning", "message"], &["Fine."], "[THINK]Hm.[/THINK]So."),
        // Nothing was whole: the same request again.
        (&["[THINK]", "Hm"], vec![], &["Fine."], "[/INST]"),
    ] {
        let mut input = beginning();
        let mut prompts = vec![];
        for (says, over) in [(says, false), (more, true)] {
            let (app, ask) = (rig.app.clone(), codex(json!(input), tools.clone()));
            let request = tokio::spawn(async move { call(&app, to(RESPONSES, &ask.to_string())).await });
            let feed = rig.source.feed(asked).await;
            asked += 1;
            let begun = Event::Started { prompt_tokens: 9, cached_tokens: 0, queue_wait: std::time::Duration::ZERO };
            let mut ids = rig.ids(says);
            ids.extend(over.then(|| rig.tok_id("</s>")));
            for event in [begun, Event::Tokens { ids: ids.into_iter().collect(), logprobs: None }] {
                feed.send(event).await.unwrap();
            }
            prompts.push(rig.show(&rig.source.last().prompt));
            if over {
                let (reason, usage, timings) = (FinishReason::Stop, Default::default(), Default::default());
                feed.send(Event::Finished { reason, usage, timings }).await.unwrap();
            } else {
                feed.send(Event::Failed(EngineError::Stopped)).await.unwrap();
            }
            let (status, _, stream) = request.await.unwrap();
            assert_eq!(status, StatusCode::OK, "{stream}");
            let events = response_events(&stream);
            let last = events.last().unwrap();
            assert_eq!(last["type"], if over { "response.completed" } else { "response.failed" });
            // What Codex has of an answer is in the events that say an item is done, and it sends that back without what
            // it does not know.
            let done = events.iter().filter(|event| event["type"] == "response.output_item.done").map(|event| event["item"].clone());
            let done: Vec<Value> = done.collect();
            if !over {
                assert_eq!(last["response"]["error"]["code"], "server_error", "a code that it asks again after");
                assert_eq!(done.iter().map(|item| item["type"].as_str().unwrap()).collect::<Vec<_>>(), kept);
            }
            input.extend(done.into_iter().map(|mut item| {
                if item["type"] == "reasoning" {
                    item = json!({"type": "reasoning", "id": item["id"], "summary": [], "content": item["content"], "encrypted_content": null});
                }
                item
            }));
        }
        assert!(prompts[1].starts_with(&prompts[0]) && prompts[1].ends_with(end), "{says:?}: {}", prompts[1]);
        // And the turn after that one.
        input.push(json!({"type": "message", "id": "msg_2", "role": "user", "content": [{"type": "input_text", "text": "Go on."}]}));
        let (app, ask) = (rig.app.clone(), codex(json!(input), tools.clone()));
        let request = tokio::spawn(async move { call(&app, to(RESPONSES, &ask.to_string())).await });
        rig.source.feed(asked).await.send(Event::Failed(EngineError::Stopped)).await.unwrap();
        asked += 1;
        assert_eq!(request.await.unwrap().0, StatusCode::OK);
        assert!(rig.show(&rig.source.last().prompt).ends_with("</s>[INST]Go on.[/INST]"));
    }
}

/// The turns of a conversation that broke off, in the form in which Codex sends them on. It gives every call that it keeps
/// an output.
#[tokio::test]
async fn codex_goes_on_after_a_turn_that_broke_off() {
    let rig = rig();
    let text = |role: &str, kind: &str, text: &str| json!({"type": "message", "id": "msg_2", "role": role, "content": [{"type": kind, "text": text}]});
    let call = |status: &str, arguments: &str| json!({"type": "function_call", "status": status, "id": "fc_1", "name": "exec_command", "arguments": arguments, "call_id": "c"});
    let output = |says: &str| json!({"type": "function_call_output", "id": "fco_1", "call_id": "c", "output": says});
    let aborted = text("user", "input_text", "<turn_aborted>\nThe user interrupted the previous turn on purpose.\n</turn_aborted>");
    for (what, items, end) in [
        ("interrupted while the model spoke", vec![aborted.clone()], "</turn_aborted>\n\nGo on.[/INST]"),
        ("while it wrote a call", vec![text("assistant", "output_text", "Now."), aborted.clone()], "Now.</s>[INST]<turn_aborted>"),
        ("while the call ran", vec![call("completed", "{\"cmd\": \"sleep 30\"}"), output("aborted by user"), aborted], "aborted by user[/TOOL_RESULTS][INST]"),
        (
            "the budget cut the arguments",
            vec![call("incomplete", "{\"cmd\": \"echo"), output("failed to parse function arguments: EOF while parsing a string at line 1 column 13")],
            "[ARGS]\"{\\\"cmd\\\": \\\"echo\"</s>[TOOL_RESULTS]failed to parse",
        ),
        ("the budget cut the text", vec![text("assistant", "output_text", "Half of")], "Half of</s>[INST]Go on.[/INST]"),
    ] {
        let mut input = beginning();
        input.extend(items);
        input.push(text("user", "input_text", "Go on."));
        let prompt = prompt_of(&rig, RESPONSES, &codex(json!(input), codex_tools())).await;
        assert!(prompt.contains(end) && prompt.ends_with("Go on.[/INST]"), "{what}: {prompt}");
    }
}

/// The same rule as for a `tool_use`, in the words of OpenAI's two APIs.
#[tokio::test]
async fn a_function_call_without_its_output_is_refused_before_the_conversation_goes_on() {
    let rig = rig();
    let user = json!({"role": "user", "content": "q"});
    let call = |id: &str| json!({"type": "function_call", "call_id": id, "name": "exec_command", "arguments": "{}"});
    let output = |id: &str| json!({"type": "function_call_output", "call_id": id, "output": "r"});
    let next = [json!({"role": "assistant", "content": "Fine."}), user.clone()];
    for (mut input, missing) in [
        (vec![user.clone(), call("c1"), user.clone()], Some("c1")),
        (vec![user.clone(), call("c1"), call("c2"), output("c1")], Some("c2")),
        (vec![user.clone(), call("c1")], Some("c1")),
        (vec![user.clone(), call("c1"), call("c2"), output("c2"), output("c1")], None),
    ] {
        for _ in 0..2 {
            let ask = codex(json!(input), codex_tools());
            match missing {
                None => assert_eq!(send(&rig, RESPONSES, &ask).await.0, StatusCode::OK),
                Some(id) => assert_eq!(refused(&rig, RESPONSES, &ask).await, format!("No tool output found for function call {id}."), "{input:?}"),
            }
            input.extend(next.clone());
        }
    }

    let call = |id: &str| json!({"id": id, "type": "function", "function": {"name": "f", "arguments": "{}"}});
    let result = |id: &str| json!({"role": "tool", "tool_call_id": id, "content": "r"});
    for (calls, after, missing) in [
        (json!([call("c1")]), vec![user.clone()], Some("c1")),
        (json!([call("c1"), call("c2")]), vec![result("c2")], Some("c1")),
        (json!([call("c1"), call("c2")]), vec![user.clone()], Some("c1, c2")),
        (json!([call("c1"), call("c2")]), vec![result("c2"), result("c1")], None),
    ] {
        let mut messages = vec![user.clone(), json!({"role": "assistant", "content": null, "tool_calls": calls})];
        messages.extend(after);
        for _ in 0..2 {
            let (status, answer) = rig.post(&json!({"model": "spark", "messages": messages}).to_string()).await;
            match missing {
                None => assert_eq!(status, StatusCode::OK, "{answer}"),
                Some(ids) => {
                    let rule = "An assistant message with 'tool_calls' must be followed by tool messages responding to each 'tool_call_id'.";
                    let says = format!("{rule} The following tool_call_ids did not have response messages: {ids}");
                    assert_eq!((status, &answer["error"]["message"], &answer["error"]["param"]), (StatusCode::BAD_REQUEST, &json!(says), &json!("messages")));
                }
            }
            messages.extend(next.clone());
        }
    }
}

/// Both clients wait as long as a refusal says. Codex gives up at once after a 429 that does not say it.
#[tokio::test]
async fn a_server_that_cannot_answer_now_says_when_to_come_again() {
    let rig = rig();
    let question = json!([{"role": "user", "content": "q"}]);
    let (of_claude, of_codex) = (claude_code(question.clone(), json!([])), codex(question, codex_tools()));
    let after = |answer: (StatusCode, Vec<(String, String)>, String)| {
        (answer.0.as_u16(), answer.1.into_iter().find(|(name, _)| name == "retry-after").map(|(_, seconds)| seconds))
    };
    for (path, ask) in [(MESSAGES, &of_claude), (RESPONSES, &of_codex)] {
        rig.source.reject_next(Rejected::QueueFull);
        assert_eq!(after(send_for_headers(&rig, path, ask).await), (429, Some("1".into())), "{path}");
    }
    rig.state.guard().close();
    for (path, ask, status) in [(MESSAGES, &of_claude, 529), (RESPONSES, &of_codex, 503)] {
        assert_eq!(after(send_for_headers(&rig, path, ask).await), (status, Some("5".into())), "{path}");
    }
}

/// Changing mode adds a developer message immediately after the answer. Keep it there, including on later turns.
#[tokio::test]
async fn codex_changed_instructions() {
    let strict = rig();
    let mut cfg = server_config();
    cfg.instruction_updates = true;
    let rig = scripted(cfg);
    let user = json!({"role":"user","content":"Read the issue."});
    let update = json!({"role":"developer","content":[{"type":"input_text","text":"Plan only."}]});
    let next = json!({"role":"user","content":"Outline the fix."});
    let text = json!({"role":"assistant","content":"Done."});
    for tool in [false, true] {
        let (mut input, mut messages, old) = if tool {
            let call = json!({"type":"function_call","call_id":"c","name":"read","arguments":"{}"});
            let result = json!({"type":"function_call_output","call_id":"c","output":"Issue text"});
            let assistant = json!({"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"read","arguments":"{}"}}]});
            let output = json!({"role":"tool","tool_call_id":"c","content":"Issue text"});
            (vec![user.clone(), call, result], vec![user.clone(), assistant, output], "tool")
        } else {
            let answer = json!({"type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Done.","annotations":[]}]});
            (vec![user.clone(), answer], vec![user.clone(), text.clone()], "assistant")
        };
        let tokenize = |history: &[Value]| body(json!({"messages": history, "reasoning_effort":"high"}));
        let mut prefix = messages.clone();
        prefix.push(next.clone());
        let before = strict.answer("/tokenize", &tokenize(&prefix)).await;
        let mut want: Vec<u32> = serde_json::from_value(before["tokens"].clone()).unwrap();
        let after = rig.ids(&["[INST]", "Outline the fix.", "[/INST]"]);
        assert!(want.ends_with(&after));
        want.truncate(want.len() - after.len());
        want.extend(rig.ids(&["[SYSTEM_PROMPT]", "Plan only.", "[/SYSTEM_PROMPT]", "[SYSTEM_PROMPT]", "No edits.", "[/SYSTEM_PROMPT]"]));
        want.extend(after);
        let another = json!({"role":"developer","content":"No edits."});
        input.extend([update.clone(), another.clone(), next.clone()]);
        messages.extend([json!({"role":"developer","content":"Plan only."}), another, next.clone()]);
        assert_eq!(rig.answer("/tokenize", &tokenize(&messages)).await["tokens"], json!(want));
        for (path, mut fields) in
            [(RESPONSES, json!({"input":input,"reasoning":{"effort":"high"},"store":false})), (CHAT, json!({"messages":messages,"reasoning_effort":"high"}))]
        {
            let (status, err) = strict.post_to(path, &body(fields.clone())).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert_eq!(err["error"]["message"], format!("Unexpected role 'system' after role '{old}'"));
            for stream in [false, true] {
                fields["stream"] = json!(stream);
                let request = body(fields.clone());
                if stream {
                    rig.stream_of(path, &request).await;
                } else {
                    rig.answer(path, &request).await;
                }
                assert_eq!(rig.source.last().prompt, want);
            }
        }
        input.extend([text.clone(), next.clone()]);
        rig.answer(RESPONSES, &body(json!({"input":input}))).await;
        assert!(rig.source.last().prompt.starts_with(&want));
    }
}

#[tokio::test]
async fn instructions_wait_for_all_parallel_results() {
    let mut cfg = server_config();
    cfg.instruction_updates = true;
    let rig = scripted(cfg);
    let user = json!({"role":"user","content":"Read."});
    let update = json!({"role":"developer","content":"Read approved."});
    let call = |id: &str| json!({"type":"function_call","call_id":id,"name":"read","arguments":"{}"});
    let result = |id: &str| json!({"type":"function_call_output","call_id":id,"output":id});
    let done = json!([user, call("a"), call("b"), result("b"), result("a"), update]);
    rig.answer(RESPONSES, &body(json!({"input":done}))).await;
    assert!(rig
        .show(&rig.source.last().prompt)
        .ends_with("[TOOL_RESULTS]a[/TOOL_RESULTS][TOOL_RESULTS]b[/TOOL_RESULTS][SYSTEM_PROMPT]Read approved.[/SYSTEM_PROMPT]"));
    let prefix = rig.source.last().prompt;
    let mut again = done.as_array().unwrap().clone();
    again.extend([json!({"role":"assistant","content":"Done."}), user.clone()]);
    rig.answer(RESPONSES, &body(json!({"input":again}))).await;
    assert!(rig.source.last().prompt.starts_with(&prefix));

    for input in [
        json!([user, {"role":"assistant","content":"Half","status":"incomplete"}, update, user]),
        json!([user, {"role":"assistant","content":"Done."}, update]),
        json!([user, call("a"), update, user]),
        json!([user, call("a"), call("b"), result("b"), update, result("a"), user]),
        json!([user, call("a"), result("a"), result("a"), update, user]),
        json!([user, call("a"), result("a"), result("b"), update, user]),
        json!([user, call("a"), call("a"), result("a"), update, user]),
    ] {
        assert_eq!(rig.refusal(RESPONSES, &body(json!({"input":input}))).await, (400, "invalid_value".into(), Some("input".into())));
    }
    let pending = json!({"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"read","arguments":"{}"}}]});
    for previous in [pending, json!({"role":"assistant","prefix":true,"content":"Start"})] {
        let request = body(json!({"messages":[user,previous,update,user]}));
        assert_eq!(rig.refusal("/tokenize", &request).await.0, 400);
    }
}
