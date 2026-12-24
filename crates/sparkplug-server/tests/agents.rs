//! What coding agents send. Each request has the shape of one that Claude Code 2.1.354 (`/v1/messages`) or Codex CLI
//! 0.178.0 (`/v1/responses`) made to this server: its headers, its fields, and the kinds of its blocks and items. The
//! texts are not theirs.
mod common;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::*;
use serde_json::{json, Value};

const MESSAGES: &str = "/v1/messages?beta=true";
const COUNT: &str = "/v1/messages/count_tokens?beta=true";
const RESPONSES: &str = "/v1/responses";

/// Room for the definitions of some tools, with a tokenizer that needs many tokens for them.
fn rig() -> Rig {
    scripted_over(server_config(), EngineOptions { max_context: 4096, ..Default::default() })
}

async fn send(rig: &Rig, path: &str, body: &Value) -> (StatusCode, String) {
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
    let (status, _, text) = call(&rig.app, request.body(Body::from(body.to_string())).unwrap()).await;
    (status, text)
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
