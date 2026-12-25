//! What `mistral_common` does to a conversation before it renders it, and what it then refuses.
//!
//! [`aggregate`] is `InstructRequestNormalizerV15._aggregate_messages`
//! (`protocol/instruct/normalize.py`): neighbouring messages of one role are merged, tool-call
//! arguments are re-serialised, tool results are put in the order of the calls they answer.
//! [`validate`] and [`validate_tools`] are `MistralRequestValidatorV15` in its default `test` mode
//! (`protocol/instruct/validator.py`), check by check and in the same order.
use std::collections::{HashMap, HashSet};

use super::pyjson::{self, ParseError, Value};
use super::request::{Chunk, Content, Message, Tool};
use super::schema;
use super::{fail, ErrorKind, Result};

/// Text between two messages that are merged.
const MESSAGE_JOIN: &str = "\n\n";
/// Text between two parts of one message: nothing since v15 (earlier versions used a blank line).
const CHUNK_JOIN: &str = "";

/// A tool call whose arguments are ready to be tokenised.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Call {
    pub id: String,
    pub name: String,
    /// `json.dumps` of the parsed arguments, or of the raw string when it is not JSON.
    pub arguments: String,
}

/// A message after merging.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Agg {
    System { content: Content },
    User { content: Content },
    Assistant { content: Content, tool_calls: Vec<Call>, prefix: bool },
    Tool { content: Content, tool_call_id: Option<String>, name: Option<String> },
}

impl Agg {
    fn role(&self) -> &'static str {
        match self {
            Agg::System { .. } => "system",
            Agg::User { .. } => "user",
            Agg::Assistant { .. } => "assistant",
            Agg::Tool { .. } => "tool",
        }
    }
}

/// `_aggregate_content_chunks_impl`: text is concatenated, inside a message with [`CHUNK_JOIN`] and
/// across messages with [`MESSAGE_JOIN`]; a non-text part ends the running text. The result is a
/// string unless a non-text part was met.
fn aggregate_content<'a>(contents: impl Iterator<Item = Option<&'a Content>>) -> Content {
    let mut all: Vec<Chunk> = Vec::new();
    let mut text = String::new();
    let mut has_text = false; // Python: `bool(cur_text_parts)`
    for content in contents {
        let mut new_message = has_text;
        match content {
            None => {}
            Some(Content::Text(s)) => {
                if s.is_empty() {
                    continue;
                }
                if new_message {
                    text.push_str(MESSAGE_JOIN);
                }
                text.push_str(s);
                has_text = true;
            }
            Some(Content::Chunks(chunks)) => {
                for chunk in chunks {
                    match chunk {
                        Chunk::Text(s) => {
                            if s.is_empty() {
                                continue;
                            }
                            if has_text {
                                text.push_str(if new_message { MESSAGE_JOIN } else { CHUNK_JOIN });
                            }
                            text.push_str(s);
                            has_text = true;
                            new_message = false;
                        }
                        other => {
                            if has_text {
                                all.push(Chunk::Text(std::mem::take(&mut text)));
                                has_text = false;
                            }
                            all.push(other.clone());
                        }
                    }
                }
            }
        }
    }
    if all.is_empty() {
        return Content::Text(text);
    }
    if has_text {
        all.push(Chunk::Text(text));
    }
    Content::Chunks(all)
}

/// `_normalize_json_content` followed by the tokenizer's `json.dumps(_parse_json_content(…))`.
/// `own_answers`: see [`super::MistralV15::own_answers`].
fn arguments(raw: &str, own_answers: bool) -> Result<String> {
    if raw.is_empty() {
        return Ok("{}".to_owned());
    }
    match pyjson::parse(raw) {
        Ok(v) => Ok(pyjson::dumps(&v)),
        // Not JSON: the reference keeps the text and serialises it as one JSON string.
        Err(ParseError::Syntax { .. }) => Ok(pyjson::dumps(&Value::Str(raw.to_owned()))),
        Err(ParseError::TooDeep) if own_answers => Ok(pyjson::dumps(&Value::Str(raw.to_owned()))),
        Err(ParseError::TooDeep) => fail(ErrorKind::Unsupported, format!("tool-call arguments are nested deeper than {} levels", pyjson::MAX_DEPTH)),
    }
}

pub(super) fn aggregate(messages: &[Message], own_answers: bool) -> Result<Vec<Agg>> {
    let mut out = Vec::new();
    // Ids of the calls made since the last group of tool results: the order tool results are put in.
    let mut latest_call_ids: Vec<String> = Vec::new();
    let mut i = 0;
    while i < messages.len() {
        let role = messages[i].role();
        let len = messages[i..].iter().take_while(|m| m.role() == role).count();
        let group = &messages[i..i + len];
        i += len;
        match &group[0] {
            Message::User { .. } => {
                let content = aggregate_content(group.iter().map(|m| match m {
                    Message::User { content } => Some(content),
                    _ => None,
                }));
                out.push(Agg::User { content });
            }
            // System messages are never merged with one another.
            Message::System { .. } => {
                for m in group {
                    if let Message::System { content } = m {
                        out.push(Agg::System { content: aggregate_content(std::iter::once(Some(content))) });
                    }
                }
            }
            Message::Assistant { .. } => {
                let content = aggregate_content(group.iter().map(|m| match m {
                    Message::Assistant { content, .. } => content.as_ref(),
                    _ => None,
                }));
                let (mut tool_calls, mut any_prefix) = (Vec::new(), false);
                for m in group {
                    if let Message::Assistant { tool_calls: calls, prefix, .. } = m {
                        for call in calls.iter().flatten() {
                            tool_calls.push(Call { id: call.id.clone(), name: call.name.clone(), arguments: arguments(&call.arguments, own_answers)? });
                        }
                        any_prefix |= prefix;
                    }
                }
                latest_call_ids.extend(tool_calls.iter().map(|c| c.id.clone()));
                out.push(Agg::Assistant { content, tool_calls, prefix: any_prefix });
            }
            Message::Tool { .. } => {
                let mut results: Vec<Agg> = Vec::new();
                for m in group {
                    if let Message::Tool { content, tool_call_id, name } = m {
                        results.push(Agg::Tool {
                            content: aggregate_content(std::iter::once(Some(content))),
                            tool_call_id: tool_call_id.clone(),
                            name: name.clone(),
                        });
                    }
                }
                sort_tool_results(&mut results, &latest_call_ids);
                out.extend(results);
                latest_call_ids.clear();
            }
        }
    }
    Ok(out)
}

/// `_inplace_sort_tool_messages`: by the position of the call a result answers (unknown ids last),
/// then by the position of the result. Both positions are "last one wins" for a repeated id, as in
/// the dictionaries of the reference.
fn sort_tool_results(results: &mut [Agg], latest_call_ids: &[String]) {
    if results.len() < 2 {
        return;
    }
    let id_of = |m: &Agg| match m {
        Agg::Tool { tool_call_id, .. } => tool_call_id.clone(),
        _ => None,
    };
    let call_index: HashMap<&str, usize> = latest_call_ids.iter().enumerate().map(|(at, id)| (id.as_str(), at)).collect();
    let result_index: HashMap<Option<String>, usize> = results.iter().enumerate().map(|(at, m)| (id_of(m), at)).collect();
    let key = |m: &Agg| {
        let id = id_of(m);
        let call = call_index.get(id.as_deref().filter(|s| !s.is_empty()).unwrap_or("null")).copied().unwrap_or(usize::MAX);
        (call, result_index[&id])
    };
    results.sort_by_cached_key(key);
}

/// Python's `re.match(r"^[a-zA-Z0-9_-]{1,64}$", name)`. `$` also matches before one final line
/// feed, so `"f\n"` is a valid name for the reference, and therefore here.
pub(super) fn valid_name(name: &str) -> bool {
    name_of_up_to(64, name)
}

fn name_of_up_to(longest: usize, name: &str) -> bool {
    let core = name.strip_suffix('\n').unwrap_or(name);
    (1..=longest).contains(&core.len()) && core.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

const NAME_RULE: &str = "Function name must be a-z, A-Z, 0-9, or contain underscores and dashes, with a maximum length of 64.";
/// The same with the longest name that a tool of a server's client can have. Anthropic's Messages and OpenAI's Responses
/// allow 128 characters, and the name of an MCP server in front of that of its tool is soon longer than 64.
const LONG_NAME_RULE: &str = "Function name must be a-z, A-Z, 0-9, or contain underscores and dashes, with a maximum length of 128.";
const ID_RULE: &str = "Tool call id must be a non-empty string other than 'null' for tokenizer version 13 or newer.";

/// `validate_messages`: the structure of the conversation first, then each message.
pub(super) fn validate(messages: &[Agg], own_answers: bool, updates: bool) -> Result<()> {
    // The function of a call that was made: any the model can have named.
    let called = |name: &str| valid_name(name) || own_answers && !name.trim().is_empty();
    structure(messages, updates)?;
    for (at, m) in messages.iter().enumerate() {
        match m {
            Agg::User { .. } => {}
            Agg::System { content } => {
                if content.has_think() {
                    return fail(ErrorKind::InvalidSystemPrompt, "Unexpected content chunk types in system message: ['ThinkChunk']");
                }
            }
            Agg::Assistant { content, tool_calls, prefix } => {
                if content.is_empty() && tool_calls.is_empty() && !own_answers {
                    return fail(ErrorKind::InvalidAssistantMessage, "Assistant message must have either content or tool_calls, but not none.");
                }
                for call in tool_calls {
                    if call.id.is_empty() || call.id == "null" {
                        return fail(ErrorKind::InvalidFunctionCall, ID_RULE);
                    }
                    if !called(&call.name) {
                        return fail(ErrorKind::InvalidFunctionCall, NAME_RULE);
                    }
                }
                if *prefix && at + 1 != messages.len() {
                    return fail(ErrorKind::InvalidAssistantMessage, "Assistant message with prefix True must be last message");
                }
            }
            Agg::Tool { tool_call_id, name, .. } => {
                if name.as_deref().is_some_and(|n| !called(n)) {
                    return fail(ErrorKind::InvalidToolMessage, NAME_RULE);
                }
                if tool_call_id.as_deref().is_none_or(|id| id.is_empty() || id == "null") {
                    return fail(ErrorKind::InvalidToolMessage, ID_RULE);
                }
            }
        }
    }
    Ok(())
}

/// `_validate_message_list_structure`.
fn structure(messages: &[Agg], updates: bool) -> Result<()> {
    let Some(first) = messages.first() else { return fail(ErrorKind::InvalidMessageStructure, "Conversation must have at least one message") };
    let last = &messages[messages.len() - 1];
    let starts_wrong = if messages.len() == 1 { !matches!(first, Agg::User { .. } | Agg::System { .. }) } else { matches!(first, Agg::Tool { .. }) };
    if starts_wrong {
        return fail(ErrorKind::InvalidMessageStructure, "Conversation must start with a user message or system message");
    }
    // Generation cannot continue a finished assistant turn: the last one must be a prefix.
    if messages.len() > 1 && matches!(last, Agg::Assistant { prefix: false, .. }) {
        return fail(ErrorKind::InvalidMessageStructure, "Expected last role User or Tool (or Assistant with prefix) for serving but got assistant");
    }
    for (at, pair) in messages.windows(2).enumerate() {
        let (previous, current) = (pair[0].role(), pair[1].role());
        let allowed: &[&str] = match previous {
            "system" => &["user", "assistant", "system"],
            "user" => &["assistant", "system", "user"],
            _ => &["assistant", "user", "tool"], // after an assistant or a tool message
        };
        if !allowed.contains(&current) {
            // Codex changes mode before the next question. A saved approval follows the last tool
            // result directly, even when the assistant is to go on without another question.
            if updates && current == "system" {
                let mut rest = messages[at + 2..].iter();
                if previous == "tool" || matches!(rest.find(|m| !matches!(m, Agg::System { .. })), Some(Agg::User { .. })) {
                    continue;
                }
            }
            return fail(ErrorKind::InvalidMessageStructure, format!("Unexpected role '{current}' after role '{previous}'"));
        }
    }
    // Tool results answer the calls of the assistant message before them, by id. In `test` mode calls
    // may stay unanswered at the end of the conversation, but not before another assistant message.
    let mut expected: HashSet<&str> = HashSet::new();
    let mut observed: HashSet<Option<&str>> = HashSet::new();
    for (at, m) in messages.iter().enumerate() {
        match m {
            // No instruction may separate a call from its result, even in a parallel group.
            Agg::System { .. }
                if updates && expected.len() != observed.len() && at > 0 && matches!(messages[at - 1], Agg::Assistant { .. } | Agg::Tool { .. }) =>
            {
                return fail(ErrorKind::InvalidMessageStructure, "All tool calls must have results before an instruction update");
            }
            Agg::Tool { tool_call_id, .. } => {
                let id = tool_call_id.as_deref();
                if observed.contains(&id) {
                    return fail(ErrorKind::InvalidMessageStructure, "Duplicate tool call id in tool results");
                }
                if !id.is_some_and(|id| expected.contains(id)) {
                    return fail(ErrorKind::InvalidMessageStructure, "Unexpected tool call id in tool results");
                }
                observed.insert(id);
            }
            Agg::Assistant { tool_calls, .. } => {
                if expected.len() != observed.len() {
                    return fail(ErrorKind::InvalidMessageStructure, "Not the same number of function calls and responses");
                }
                expected.clear();
                observed.clear();
                for call in tool_calls {
                    if !expected.insert(call.id.as_str()) {
                        return fail(ErrorKind::InvalidMessageStructure, "Duplicate tool call id in assistant message");
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// `_validate_tools`: for each tool, the schema of its parameters, then its name.
/// `own_answers`: see [`super::MistralV15::own_answers`].
pub(super) fn validate_tools(tools: &[Tool], own_answers: bool) -> Result<()> {
    let (longest, rule) = if own_answers { (128, LONG_NAME_RULE) } else { (64, NAME_RULE) };
    for tool in tools {
        if let Err(fault) = schema::check(&tool.parameters) {
            return fail(ErrorKind::InvalidToolSchema, format!("Invalid tool schema: must be a valid Draft 7 JSON Schema. {fault}"));
        }
        if !name_of_up_to(longest, &tool.name) {
            return fail(ErrorKind::InvalidTool, rule);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(s: &str) -> Content {
        Content::Text(s.to_owned())
    }

    fn chunks(parts: &[Chunk]) -> Content {
        Content::Chunks(parts.to_vec())
    }

    fn think(s: &str) -> Chunk {
        Chunk::Think { thinking: s.to_owned(), closed: true }
    }

    #[test]
    fn text_is_joined_inside_and_across_messages() {
        let (a, b, e) = (text("a"), text("b"), text(""));
        assert_eq!(aggregate_content([Some(&a), Some(&e), None, Some(&b)].into_iter()), text("a\n\nb"));
        let parts = chunks(&[Chunk::Text("c".into()), Chunk::Text("".into()), Chunk::Text("d".into())]);
        assert_eq!(aggregate_content([Some(&a), Some(&parts)].into_iter()), text("a\n\ncd"));
        assert_eq!(aggregate_content(std::iter::empty()), text(""));
    }

    #[test]
    fn a_non_text_part_ends_the_running_text_without_a_separator() {
        let first = chunks(&[Chunk::Text("a".into()), think("r")]);
        assert_eq!(aggregate_content([Some(&first), Some(&text("b"))].into_iter()), chunks(&[Chunk::Text("a".into()), think("r"), Chunk::Text("b".into())]));
        let lead = chunks(&[think("r"), Chunk::Text("a".into())]);
        assert_eq!(aggregate_content([Some(&lead), Some(&text("b"))].into_iter()), chunks(&[think("r"), Chunk::Text("a\n\nb".into())]));
    }

    #[test]
    fn arguments_are_python_json_or_a_json_string() {
        for own_answers in [false, true] {
            let arguments = |raw: &str| arguments(raw, own_answers).unwrap();
            assert_eq!(arguments(""), "{}");
            assert_eq!(arguments(r#"{"b":2,"a":1.50}"#), r#"{"b": 2, "a": 1.5}"#);
            assert_eq!(arguments("not json"), "\"not json\"");
            assert_eq!(arguments("{\"a\": 1,}"), "\"{\\\"a\\\": 1,}\"");
        }
        let deep = "[".repeat(pyjson::MAX_DEPTH + 1) + &"]".repeat(pyjson::MAX_DEPTH + 1);
        assert_eq!(arguments(&deep, false).unwrap_err().kind, ErrorKind::Unsupported);
        // A model can write them, so the server takes them back: as the text they are.
        assert_eq!(arguments(&deep, true).unwrap(), format!("\"{deep}\""));
    }

    #[test]
    fn what_the_reference_refuses_in_an_assistant_message_and_the_server_can_have_answered() {
        let user = || Agg::User { content: text("q") };
        let call = |name: &str| Call { id: "abcdefghi".into(), name: name.into(), arguments: "{}".into() };
        let answer = |content: &str, tool_calls: Vec<Call>| Agg::Assistant { content: text(content), tool_calls, prefix: false };
        let result = |name: Option<&str>| Agg::Tool { content: text("r"), tool_call_id: Some("abcdefghi".into()), name: name.map(str::to_owned) };
        let verdicts = |messages: &[Agg]| [false, true].map(|own_answers| validate(messages, own_answers, false).map_err(|e| e.kind));
        // Nothing, or nothing left of it: the client dropped the reasoning.
        assert_eq!(verdicts(&[user(), answer("", vec![]), user()]), [Err(ErrorKind::InvalidAssistantMessage), Ok(())]);
        for name in ["get weather", "ns.tool", "m\u{e9}t\u{e9}o", &"n".repeat(65)] {
            assert_eq!(verdicts(&[user(), answer("", vec![call(name)]), result(None)]), [Err(ErrorKind::InvalidFunctionCall), Ok(())], "{name:?}");
            assert_eq!(verdicts(&[user(), answer("", vec![call("f")]), result(Some(name))]), [Err(ErrorKind::InvalidToolMessage), Ok(())], "{name:?}");
        }
        // The server never answers with these, so nobody has to be able to send them.
        for name in ["", " ", "\n"] {
            assert_eq!(verdicts(&[user(), answer("", vec![call(name)]), result(None)]), [Err(ErrorKind::InvalidFunctionCall); 2], "{name:?}");
        }
    }

    #[test]
    fn names_follow_pythons_regex_including_its_final_line_feed() {
        assert!(valid_name("get_weather-01"));
        assert!(valid_name(&"n".repeat(64)));
        assert!(valid_name("f\n"), "`$` matches before one final line feed");
        for bad in ["", "\n", "bad name", "ns.tool", "f\n\n", "caf\u{e9}"] {
            assert!(!valid_name(bad), "{bad:?}");
        }
        assert!(!valid_name(&"n".repeat(65)));
    }

    #[test]
    fn a_tool_of_the_server_may_have_a_name_twice_as_long_as_the_references() {
        let tool =
            |length: usize| Tool { name: "n".repeat(length), description: String::new(), parameters: Value::Object(vec![]), strict: false, deferred: false };
        let verdicts = |length: usize| [false, true].map(|own_answers| validate_tools(&[tool(length)], own_answers).map_err(|e| e.kind));
        assert_eq!(verdicts(64), [Ok(()), Ok(())]);
        assert_eq!(verdicts(65), [Err(ErrorKind::InvalidTool), Ok(())]);
        assert_eq!(verdicts(128), [Err(ErrorKind::InvalidTool), Ok(())]);
        assert_eq!(verdicts(129), [Err(ErrorKind::InvalidTool); 2]);
    }

    #[test]
    fn tool_results_follow_the_order_of_the_calls() {
        let result = |id: &str, body: &str| Agg::Tool { content: text(body), tool_call_id: Some(id.to_owned()), name: None };
        let mut results = vec![result("c2", "second"), result("zz", "unknown"), result("c1", "first")];
        sort_tool_results(&mut results, &["c1".to_owned(), "c2".to_owned()]);
        assert_eq!(results, vec![result("c1", "first"), result("c2", "second"), result("zz", "unknown")]);

        // Before validation, the last occurrence sets the position. Results tied there stay in order.
        let mut results = vec![result("x", "a"), result("y", "b"), result("x", "c"), result("p", "d"), result("q", "e")];
        sort_tool_results(&mut results, &["p".into(), "q".into(), "p".into()]);
        assert_eq!(results, vec![result("q", "e"), result("p", "d"), result("y", "b"), result("x", "a"), result("x", "c")]);
    }
}
