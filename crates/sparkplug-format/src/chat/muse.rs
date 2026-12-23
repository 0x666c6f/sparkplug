//! Muse-Glimmer's chat format: the `chat_template.jinja` of `meta-models/Muse-Glimmer-1.5-30B`
//! (`4bc2b405`), as transformers renders and tokenises it.
//!
//! ```text
//! <|begin_of_text|><|start|>system<|message|>…, the reasoning strength, the valid recipients<|eot|>
//! <|start|>user<|message|>…<|eot|>
//! <|start|>assistant to=self<|message|>reasoning<|eom|><|start|>assistant to=user<|message|>answer<|eot|>
//! <|start|>assistant
//! ```
//!
//! A turn is one message or several, each to a recipient; `<|eom|>` ends a message and `<|eot|>` the
//! turn. The system message is always there and always says how hard to think.
//!
//! The template writes one text, and the tokenizer finds the control tokens in it. So the template
//! breaks what looks like one in a client's text (`<|` becomes `< |`), and the text between two control
//! tokens is tokenised in one go. Here no text can make a control token, but the escapes stay: they are
//! part of the prompt the model knows.
use std::collections::HashMap;

use super::json::Json;
use super::{call, fail, list, role, texts, ChatError, Prompt, Request};

/// `esc` of the template.
fn esc(s: &str) -> String {
    s.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
}

/// `esc_header`: a name in the head of a message.
fn esc_header(s: &str) -> String {
    esc(s).replace(['\r', '\n'], " ")
}

/// `esc_attr`: a name between quotes.
fn esc_attr(s: &str) -> String {
    esc_header(s).replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;")
}

/// `render_content`: the parts of a content, one after the other.
fn content(m: &Json) -> Result<String, ChatError> {
    Ok(texts(m, &["text", "input_text", "output_text"])?.into_iter().map(esc).collect())
}

/// `render_atem`: a call, in the form the model writes it.
fn invocation(name: &str, arguments: Option<&Json>) -> Result<String, ChatError> {
    // The template wants an object. A client of OpenAI's API sends its text.
    let parsed = match arguments {
        Some(Json::Str(s)) => Json::parse(s).map_err(|e| ChatError(format!("the arguments of {name:?} are not JSON: {e}")))?,
        Some(v) => v.clone(),
        None => Json::Null,
    };
    let Json::Object(members) = parsed else { return fail(format!("the arguments of {name:?} are not an object: {}", parsed.dump())) };
    let mut out = format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", esc_attr(name));
    for (k, v) in &members {
        out.push_str(&format!("<atem:parameter name=\"{}\">{}</atem:parameter>\n", esc_attr(k), esc(&v.text())));
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    Ok(out)
}

/// `fn_line`: a function's name, description and schema. A schema that does not say otherwise gets
/// `"additionalProperties": false`.
fn signature(f: &Json) -> Result<String, ChatError> {
    let Some(name) = f.get("name").filter(|n| n.as_str().is_some()) else { return fail(format!("a tool without a name: {}", f.dump())) };
    let description = f.get("description").filter(|d| d.truthy()).map_or_else(|| "\"\"".into(), Json::dump);
    let parameters = match f.get("parameters").filter(|p| p.truthy()) {
        None => r#"{"type": "object", "properties": {}, "additionalProperties": false}"#.into(),
        Some(p @ Json::Object(_)) if p.get("additionalProperties").is_none() => {
            let schema = p.dump();
            format!("{}, \"additionalProperties\": false}}", &schema[..schema.len() - 1])
        }
        Some(p) => p.dump(),
    };
    Ok(format!("\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}", esc(&name.dump()), esc(&description), esc(&parameters)))
}

/// What a client's instructions call effort is the model's strength.
const STRENGTH: [(&str, &str); 4] = [
    ("Reasoning effort", "Reasoning strength"),
    ("Reasoning Effort", "Reasoning Strength"),
    ("reasoning effort", "reasoning strength"),
    ("REASONING EFFORT", "REASONING STRENGTH"),
];

const TOOLS_INTRO: &str = r#"In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "", "description": ""}
// Function schemas"#;

const TOOLS_EXAMPLES: &str = r#"

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."#;

/// `render_valid_recipients`, with the name of the first tool as the example.
fn recipients(first: Option<&str>) -> String {
    let mut out = String::from(
        "Use the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
    );
    let mut names = String::from("\"self\", \"commentary\", ");
    if let Some(name) = first {
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
        names.push_str(&format!("\"[func_name] (e.g., {})\", ", esc_header(name)));
    }
    out.push_str(
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; \
         do not use for pre-tool updates or partial responses.\n",
    );
    out + "\n# Valid recipients: " + &names + "\"user\"."
}

/// The functions of the request's tools. The template also knows namespaces of tools and tools whose
/// schema the model has to look for.
fn functions(tools: &[Json]) -> Result<Vec<&Json>, ChatError> {
    let function = |t| {
        let f = Json::get(t, "function").unwrap_or(t);
        if t.get("type").and_then(Json::as_str) == Some("namespace") {
            return fail(format!("a tool namespace is not rendered: {}", t.dump()));
        }
        if f.get("defer_loading").is_some_and(Json::truthy) {
            return fail(format!("a tool with deferred loading is not rendered: {}", t.dump()));
        }
        Ok(f)
    };
    tools.iter().map(function).collect()
}

/// Everything of the system message but its head and its end.
fn system(r: &Request, instructions: &str, strength: u32) -> Result<String, ChatError> {
    let mut parts =
        vec!["You are an open source large language model trained by Meta Superintelligence Labs".to_string(), "Knowledge cutoff: 2026-02-28.".into()];
    parts.extend(r.current_date.as_ref().filter(|d| !d.is_empty()).map(|d| format!("Current date: {d}.")));
    if !instructions.is_empty() {
        parts.push(instructions.into());
    }
    let functions = functions(&r.tools)?;
    if !functions.is_empty() {
        let schemas = functions.iter().map(|f| signature(f)).collect::<Result<String, _>>()?;
        parts.push(format!("{TOOLS_INTRO}{schemas}{TOOLS_EXAMPLES}"));
    }
    let schema = r.response_format.as_ref().filter(|f| f.get("type").and_then(Json::as_str) == Some("json_schema"));
    if let Some(s @ Json::Object(_)) = schema.and_then(|f| f.get("json_schema")?.get("schema")) {
        parts.push(format!("In your final response to the user's latest message the output must adhere to the following json schema: {}", esc(&s.dump())));
    }
    if !instructions.to_lowercase().contains("reasoning strength:") {
        parts.push(format!("Reasoning strength: {strength}."));
    }
    parts.push(recipients(functions.first().and_then(|f| f.get("name")).and_then(Json::as_str)));
    Ok(parts.join("\n\n"))
}

pub fn render(r: &Request) -> Result<Prompt, ChatError> {
    let strength = match r.reasoning_effort.as_deref() {
        Some("low") => 8,
        Some("medium") => 32,
        Some("high") => 256,
        None | Some("" | "xhigh") => 512,
        Some(e) => return fail(format!("reasoning effort {e:?} (Muse-Glimmer knows low, medium, high and xhigh)")),
    };
    if r.enable_thinking.is_some() || r.preserve_thinking.is_some() {
        return fail("Muse-Glimmer has no `enable_thinking` or `preserve_thinking`: its reasoning goes by `reasoning_effort` alone");
    }
    // The first message's instructions join the model's own.
    let (instructions, rest) = match r.messages.split_first() {
        Some((m, rest)) if matches!(role(m)?, "system" | "developer") => (content(m)?, rest),
        _ => (String::new(), &r.messages[..]),
    };
    let instructions = STRENGTH.iter().fold(instructions, |s, (effort, strength)| s.replace(effort, strength));

    let mut p = Prompt::default();
    let message = |p: &mut Prompt, head: &str, body: &str, end: &'static str| {
        p.control("<|start|>");
        p.more(head);
        p.control("<|message|>");
        p.more(body);
        p.control(end);
    };
    p.control("<|begin_of_text|>");
    message(&mut p, "system", &system(r, &instructions, strength)?, "<|eot|>");
    let mut called = None;
    for (i, m) in rest.iter().enumerate() {
        let who = role(m)?;
        match who {
            "system" | "developer" => message(&mut p, who, &content(m)?, "<|eot|>"),
            "user" => {
                if m.get("render_timestamp").is_some_and(Json::truthy) {
                    return fail("a message with `render_timestamp` is not rendered");
                }
                message(&mut p, "user", &content(m)?, "<|eot|>");
            }
            "tool" => {
                let name = tool_name(m, || called.get_or_insert_with(|| Called::of(&r.messages)))?;
                let body = format!("<tool_output name=\"{}\">\n{}\n</tool_output>", esc_attr(&name), content(m)?);
                message(&mut p, &format!("tool {}", esc_header(&name)), &body, "<|eot|>");
            }
            "assistant" => {
                let goes_on = rest.get(i + 1).map(role).transpose()? == Some("assistant");
                assistant(m, goes_on, |head, body, end| message(&mut p, &format!("assistant to={head}"), body, end))?;
            }
            _ => return fail(format!("a message of role {who:?}")),
        }
    }
    if r.add_generation_prompt {
        p.control("<|start|>");
        p.more("assistant");
    }
    Ok(p)
}

/// The messages of an assistant's turn: its reasoning to itself, what it says before its calls as
/// commentary, each call to its tool, or its answer to the user. `goes_on` says that the next message is
/// the assistant's too.
fn assistant(m: &Json, goes_on: bool, mut message: impl FnMut(&str, &str, &'static str)) -> Result<(), ChatError> {
    let reasoning = match m.get("reasoning_content").filter(|v| v.truthy()).or(m.get("reasoning")).filter(|v| v.truthy()) {
        None => "",
        Some(Json::Str(s)) => s,
        Some(v) => return fail(format!("a reasoning that is not a text: {}", v.dump())),
    };
    if !reasoning.is_empty() {
        message("self", &esc(reasoning), "<|eom|>");
    }
    let body = content(m)?;
    let calls = list(m, "tool_calls")?;
    if !calls.is_empty() {
        if !body.is_empty() {
            message("commentary", &body, "<|eom|>");
        }
        for (i, c) in calls.iter().enumerate() {
            let (name, arguments) = call(c)?;
            let end = if i + 1 == calls.len() && !goes_on { "<|eot|>" } else { "<|eom|>" };
            message(&esc_header(name), &invocation(name, arguments)?, end);
        }
    } else if !body.is_empty() || reasoning.is_empty() {
        let recipient = m.get("recipient").filter(|v| v.truthy()).map_or("user".into(), Json::text);
        let ends = match recipient.as_str() {
            "user" => true,
            "self" | "commentary" => false,
            _ => m.get("end_turn").is_some_and(Json::truthy),
        };
        message(&esc_header(&recipient), &body, if ends { "<|eot|>" } else { "<|eom|>" });
    }
    Ok(())
}

/// The function that each id of a call stands for: that of the last call with it, or what is wrong with that call. A
/// conversation may have as many results as calls, so they are gone through once.
struct Called(HashMap<String, Result<String, ChatError>>);

impl Called {
    fn of(messages: &[Json]) -> Called {
        let calls = messages.iter().filter_map(|m| list(m, "tool_calls").ok()).flatten();
        Called(calls.filter_map(|c| Some((c.get("id")?.dump(), call(c).map(|(name, _)| name.to_string())))).collect())
    }
}

/// Whose result a tool message is: its own `name`, else the function of the last call with its id, else
/// the id itself.
fn tool_name<'a>(m: &Json, called: impl FnOnce() -> &'a mut Called) -> Result<String, ChatError> {
    if let Some(name) = m.get("name").filter(|n| n.truthy()) {
        return Ok(name.text());
    }
    let id = m.get("tool_call_id").filter(|id| !matches!(id, Json::Null));
    let name = match id.and_then(|id| called().0.get(&id.dump())) {
        Some(name) => Some(name.clone()?),
        None => id.filter(|id| id.truthy()).map(Json::text),
    };
    name.filter(|n| !n.is_empty()).ok_or_else(|| ChatError("a tool message with no name and no `tool_call_id` of a call".into()))
}
