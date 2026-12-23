//! Qwen4's chat format: `encoding_qwen4.py` of `Qwen/Qwen4-35B-A3B` (`c93e56b8`), the model's own
//! encoder. (The jinja template next to it is for transformers and tokenises some texts otherwise.)
//!
//! ```text
//! <|im_start|>system
//! Reasoning effort is set to high.<|im_end|>
//! <|im_start|>user
//! …<|im_end|>
//! <|im_start|>assistant
//! <think>reasoning</think>answer<|im_end|>
//! <|im_start|>assistant
//! <think>
//! ```
//!
//! The effort is a system message of its own, before the client's; tools go into it. What a client
//! writes is tokenised apart from the format's own words, so a `<think>` in it is seven letters and
//! signs, and the words around it are tokens of their own.
use std::collections::HashMap;

use super::json::Json;
use super::{call, fail, list, role, texts, ChatError, Prompt, Request};

const START: &str = "<|im_start|>";
const END: &str = "<|im_end|>";

/// `normalize_thinking_controls`: what the two switches come to.
fn effort(enable_thinking: Option<bool>, effort: Option<&str>) -> Result<&str, ChatError> {
    match (enable_thinking, effort) {
        (_, Some(e)) if !["xhigh", "high", "low", "off"].contains(&e) => fail(format!("reasoning effort {e:?} (Qwen4 knows xhigh, high, low and off)")),
        (None | Some(true), None) => Ok("high"),
        (Some(false), None | Some("off")) => Ok("off"),
        (Some(false), Some(e)) => fail(format!("`enable_thinking` is false and the reasoning effort is {e}")),
        (Some(true), Some("off")) => fail("`enable_thinking` is true and the reasoning effort is off"),
        (_, Some(e)) => Ok(e),
    }
}

/// What Python's `str.strip` takes away: blanks, and four separators that Unicode does not call so.
fn blank(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn content(m: &Json) -> Result<Vec<&str>, ChatError> {
    texts(m, &["text"])
}

pub fn render(r: &Request) -> Result<Prompt, ChatError> {
    let effort = effort(r.enable_thinking, r.reasoning_effort.as_deref())?;
    let mut p = Prompt::default();
    let open = |p: &mut Prompt, who: &str| {
        p.control(START);
        p.text(format!("{who}\n"));
    };
    let close = |p: &mut Prompt| {
        p.control(END);
        p.text("\n");
    };
    open(&mut p, "system");
    p.text(format!("Reasoning effort is set to {effort}."));
    if !r.tools.is_empty() {
        p.text("\n\n");
        tools(&mut p, &r.tools)?;
    }
    close(&mut p);

    let last_user = r.messages.iter().rposition(|m| m.get("role").and_then(Json::as_str) == Some("user")).unwrap_or(0);
    for (i, m) in in_call_order(&r.messages)?.into_iter().enumerate() {
        match role(m)? {
            who @ ("system" | "developer" | "user") => {
                open(&mut p, if who == "user" { "user" } else { "system" });
                content(m)?.into_iter().for_each(|t| p.text(t));
                close(&mut p);
            }
            "assistant" => {
                open(&mut p, "assistant");
                // Every past turn says what it thought, or that it did not.
                let kept = r.preserve_thinking != Some(false) || i >= last_user;
                p.control("<think>");
                p.text(if kept { reasoning(m)? } else { String::new() }.trim_matches(blank));
                p.control("</think>");
                trimmed(content(m)?).into_iter().for_each(|t| p.text(t));
                for c in list(m, "tool_calls")? {
                    tool_call(&mut p, c)?;
                }
                close(&mut p);
            }
            "tool" => {
                open(&mut p, "tool");
                content(m)?.into_iter().for_each(|t| p.text(t));
                p.text("\n");
                close(&mut p);
            }
            who => return fail(format!("a message of role {who:?}")),
        }
    }
    if r.add_generation_prompt {
        open(&mut p, "assistant");
        p.control("<think>");
        if effort == "off" {
            p.control("</think>");
        }
    }
    Ok(p)
}

/// The parts of a content without the blanks around the whole.
fn trimmed(mut parts: Vec<&str>) -> Vec<&str> {
    let says = |t: &&str| !t.trim_matches(blank).is_empty();
    let (Some(first), Some(last)) = (parts.iter().position(says), parts.iter().rposition(says)) else { return Vec::new() };
    parts[first] = parts[first].trim_start_matches(blank);
    parts[last] = parts[last].trim_end_matches(blank);
    parts.truncate(last + 1);
    parts.drain(..first);
    parts.retain(|t| !t.is_empty());
    parts
}

/// `_reasoning_to_text`: a text, or the texts of its parts.
fn reasoning(m: &Json) -> Result<String, ChatError> {
    let part = |p: &Json| match (p, p.get("type")) {
        (Json::Object(_), None | Some(Json::Null)) => p.get("text").map_or_else(String::new, Json::text),
        (_, Some(Json::Str(t))) if t == "text" => p.get("text").map_or_else(String::new, Json::text),
        _ => p.text(),
    };
    Ok(match m.get("reasoning_content").or(m.get("reasoning")) {
        None | Some(Json::Null) => String::new(),
        Some(Json::List(parts)) => parts.iter().map(part).collect(),
        Some(v) => v.text(),
    })
}

fn tool_call(p: &mut Prompt, c: &Json) -> Result<(), ChatError> {
    let (name, arguments) = call(c)?;
    let mut body = format!("<function={name}>\n");
    for (k, v) in arguments_of(name, arguments)? {
        body.push_str(&format!("<parameter={k}>\n{}\n</parameter>\n", v.text()));
    }
    p.control("<tool_call>");
    p.text("\n");
    p.text(body + "</function>\n");
    p.control("</tool_call>");
    Ok(())
}

/// `_normalize_arguments`: an object, its text, or a list of objects.
fn arguments_of(name: &str, arguments: Option<&Json>) -> Result<Vec<(String, Json)>, ChatError> {
    let parsed = match arguments {
        None => Json::Null,
        Some(Json::Str(s)) if s.trim_matches(blank).is_empty() => Json::Null,
        Some(Json::Str(s)) => match Json::parse(s.trim_matches(blank)).map_err(|e| ChatError(format!("the arguments of {name:?} are not JSON: {e}")))? {
            v @ (Json::Object(_) | Json::List(_)) => v,
            v => return fail(format!("the arguments of {name:?} are not an object: {}", v.dump())),
        },
        Some(v) => v.clone(),
    };
    match parsed {
        Json::Null => Ok(Vec::new()),
        Json::Object(members) => Ok(members),
        Json::List(items) => items.into_iter().try_fold(Vec::new(), |mut all, item| match item {
            Json::Object(members) => {
                all.extend(members);
                Ok(all)
            }
            v => fail(format!("the arguments of {name:?} are a list with something other than objects: {}", v.dump())),
        }),
        v => fail(format!("the arguments of {name:?} are not an object: {}", v.dump())),
    }
}

/// `_render_tools_block`.
fn tools(p: &mut Prompt, tools: &[Json]) -> Result<(), ChatError> {
    p.text(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools {
        let Json::Object(_) = t else { return fail(format!("a tool that is not an object: {}", t.dump())) };
        let is_function = t.get("type").and_then(Json::as_str) == Some("function");
        match t.get("function") {
            Some(_) if is_function => p.text(t.dump()),
            f => p.text(Json::Object(vec![("type".into(), Json::Str("function".into())), ("function".into(), f.unwrap_or(t).clone())]).dump()),
        }
        p.text("\n");
    }
    p.text("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    p.control("<tool_call>");
    p.text("\n");
    p.text("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
    p.control("</tool_call>");
    Ok(())
}

/// `_reorder_tool_results`: the results that follow an assistant's calls, in the order of the calls, if
/// every one of them names its call; as they come otherwise.
fn in_call_order(messages: &[Json]) -> Result<Vec<&Json>, ChatError> {
    let mut out: Vec<&Json> = Vec::with_capacity(messages.len());
    // The ids of the last assistant message's calls, each with the place of the first that has it.
    let mut ids: HashMap<String, usize> = HashMap::new();
    let named = |id: Option<&Json>| id.filter(|id| !matches!(id, Json::Null)).map(Json::text);
    let mut rest = messages;
    while let Some((m, after)) = rest.split_first() {
        if role(m)? != "tool" {
            if role(m)? == "assistant" {
                ids.clear();
                for (i, c) in list(m, "tool_calls")?.iter().enumerate() {
                    if let Some(id) = named(c.get("id")) {
                        ids.entry(id).or_insert(i);
                    }
                }
            }
            out.push(m);
            rest = after;
            continue;
        }
        let run = rest.iter().take_while(|m| m.get("role").and_then(Json::as_str) == Some("tool")).count();
        let (results, after) = rest.split_at(run);
        let place = |m: &Json| ids.get(&named(m.get("tool_call_id").or(m.get("id")))?).copied();
        match results.iter().map(place).collect::<Option<Vec<usize>>>() {
            Some(places) => {
                let mut order: Vec<usize> = (0..run).collect();
                order.sort_by_key(|&i| places[i]);
                out.extend(order.into_iter().map(|i| &results[i]));
            }
            None => out.extend(results),
        }
        rest = after;
    }
    Ok(out)
}
