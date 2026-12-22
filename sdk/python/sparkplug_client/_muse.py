"""Muse-Glimmer's prompts and answers, as the `chat_template.jinja` of the model (`4bc2b405`) lays them out.

    <|begin_of_text|><|start|>system<|message|>..., the reasoning strength, whom a message can be to<|eot|>
    <|start|>user<|message|>...<|eot|>
    <|start|>assistant to=self<|message|>reasoning<|eom|><|start|>assistant to=user<|message|>answer<|eot|>

A turn is one message or several, and each is to somebody: `<|eom|>` ends a message, and `<|eot|>` the turn.
There is always a system message, and it always says how hard to think.
"""
from __future__ import annotations

from typing import Any, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from ._calls import Tags, read_calls
from ._formats import ChatFormat, Control, Message, Pieces, Prompt, Said, as_text, calls_of, conversation, described, dumps, list_of, parsed, texts
from ._tools import Tool

_TAGS = Tags(
    call="<atem:invoke",
    parameter="<atem:parameter",
    name=('name="', '"'),
    end_of_call="</atem:invoke>",
    end_of_value=("</atem:parameter>",),
    escaped=True,
)

_STRENGTHS = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
#: What a client's instructions call effort is strength to the model.
_STRENGTH = {
    "Reasoning effort": "Reasoning strength",
    "Reasoning Effort": "Reasoning Strength",
    "reasoning effort": "reasoning strength",
    "REASONING EFFORT": "REASONING STRENGTH",
}

_INTRODUCTION = """\
You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28."""

_TOOLS = """\
In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. \
Note that spaces for string values are not stripped. \
The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "", "description": ""}
// Function schemas
"""

_EXAMPLES = """

Here are examples of how to call functions in the tool set. \
To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` \
rather than `example_tool_name_1.example_function_name_1`)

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
You can only invoke one tool call in a single message. \
To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."""

_RECIPIENTS = """\
Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, \
including messages sent to the user before or between tool calls.
"""

_ANSWER = """\
- "user": messages that end the assistant turn, such as a completed response or clarification question \
that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", """


class MuseGlimmer(ChatFormat):
    name = "Muse-Glimmer"
    control_tokens = {
        "<|begin_of_text|>": 200000,
        "<|end_of_text|>": 200001,
        "<|eom|>": 200007,
        "<|eot|>": 200008,
        "<|start|>": 200022,
        "<|message|>": 200023,
    }
    end_tokens = ("<|eot|>", "<|end_of_text|>")
    _marks = control_tokens

    def render(
        self,
        messages: Union[str, Sequence[Message]],
        *,
        tools: Optional[Iterable[Tool]] = None,
        reasoning_effort: Optional[str] = None,
        response_format: Optional[Mapping[str, Any]] = None,
        current_date: Optional[str] = None,
    ) -> Prompt:
        """The prompt of a conversation. The options are those of `chat`, and the date to tell the model.

        `reasoning_effort` is `low`, `medium`, `high` or `xhigh`, the default. With a `response_format` that
        has a schema the model is told that, and nothing holds it to it.
        """
        messages, functions = conversation(messages), described(tools)
        strength = _STRENGTHS.get(reasoning_effort or "xhigh")
        if strength is None:
            raise ValueError(f"Muse-Glimmer knows the reasoning efforts low, medium, high and xhigh, but not {reasoning_effort!r}")
        # What the first message says to the model joins what it is told anyway.
        instructions, rest = "", messages
        if messages[0].get("role") in ("system", "developer"):
            instructions, rest = _content(messages[0]), messages[1:]
        for effort, name in _STRENGTH.items():
            instructions = instructions.replace(effort, name)

        out = Pieces()

        def say(head: str, body: str, end: str = "<|eot|>") -> None:
            out.control("<|start|>")
            out.text(head)
            out.control("<|message|>")
            out.text(body)
            out.control(end)

        out.control("<|begin_of_text|>")
        say("system", _system(instructions, functions, strength, response_format, current_date))
        for i, message in enumerate(rest):
            role = message.get("role")
            if role in ("system", "developer", "user"):
                if role == "user" and message.get("render_timestamp"):
                    raise ValueError("`render_timestamp` is an extension of the template that is not here")
                say(role, _content(message))
            elif role == "tool":
                name = _whose(message, messages)
                say(f"tool {_in_head(name)}", f'<tool_output name="{_quoted(name)}">\n{_content(message)}\n</tool_output>')
            elif role == "assistant":
                goes_on = i + 1 < len(rest) and rest[i + 1].get("role") == "assistant"
                for to, body, ends in _turn(message, goes_on):
                    say(f"assistant to={to}", body, "<|eot|>" if ends else "<|eom|>")
            else:
                raise ValueError(f"a message of the role {role!r}: there are system, developer, user, assistant and tool")
        turn = len(out)
        out.control("<|start|>")
        out.text("assistant")
        return Prompt(self, out, turn, functions)

    def _read(self, pieces: Sequence[str], tools: Sequence[Mapping[str, Any]], said: Said) -> bool:
        # The head of a message, whom that says it is to, and its body, of which there is one once the head is complete.
        head: Optional[str] = None
        to: List[str] = []
        body: Optional[str] = None

        def end(complete: bool) -> None:
            if not body:
                return
            if to == ["self"]:
                said.reasoning += ("\n\n" if said.reasoning else "") + body
            elif to in ([], ["user"], ["commentary"]):
                said.text += ("\n\n" if said.text else "") + body
            else:
                said.calls += read_calls(body, _TAGS, tools, complete)

        for piece in pieces:
            if not isinstance(piece, Control):
                if body is not None:
                    body += piece
                elif head is not None:
                    head += piece
            elif piece in self.end_tokens or piece in ("<|start|>", "<|eom|>"):
                end(complete=True)
                if piece in self.end_tokens:
                    return True
                head, body = "" if piece == "<|start|>" else None, None
            elif piece == "<|message|>" and head is not None and body is None:
                to, body = head.partition("to=")[2].split()[:1], ""
                if not tools and to not in ([], ["self"], ["user"], ["commentary"]):
                    return True
        end(complete=False)
        return False


def _escaped(text: str) -> str:
    """No text shall look like a control token. The model knows it so."""
    return text.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")


def _in_head(name: str) -> str:
    return _escaped(name).replace("\r", " ").replace("\n", " ")


def _quoted(name: str) -> str:
    name = _in_head(name).replace("&", "&amp;").replace('"', "&quot;").replace("'", "&#39;")
    return name.replace("<", "&lt;").replace(">", "&gt;")


def _content(message: Message) -> str:
    return "".join(map(_escaped, texts(message, ("text", "input_text", "output_text"))))


def _system(
    instructions: str, tools: Sequence[Mapping[str, Any]], strength: int, response_format: Optional[Mapping[str, Any]], current_date: Optional[str]
) -> str:
    parts = [_INTRODUCTION]
    if current_date:
        parts.append(f"Current date: {current_date}.")
    if instructions:
        parts.append(instructions)
    functions = [_function(tool) for tool in tools]
    if functions:
        parts.append(_TOOLS + "\n".join(map(_signature, functions)) + _EXAMPLES)
    response_format = response_format or {}
    if response_format.get("type") == "json_schema":
        schema = (response_format.get("json_schema") or {}).get("schema")
        if isinstance(schema, Mapping):
            told = "In your final response to the user's latest message the output must adhere to the following json schema: "
            parts.append(told + _escaped(dumps(schema)))
    if "reasoning strength:" not in instructions.lower():
        parts.append(f"Reasoning strength: {strength}.")
    recipients, names = _RECIPIENTS, '"user".'
    if functions:
        recipients += '- "tool" or "[tool name]": the name of the tool to call.\n'
        names = f'"[func_name] (e.g., {_in_head(functions[0]["name"])})", {names}'
    parts.append(recipients + _ANSWER + names)
    return "\n\n".join(parts)


def _function(tool: Mapping[str, Any]) -> Mapping[str, Any]:
    function = tool.get("function", tool)
    if tool.get("type") == "namespace" or function.get("defer_loading"):
        raise ValueError(f"namespaces of tools and tools to be looked for are not laid out here: {tool!r:.200}")
    if not isinstance(function.get("name"), str):
        raise ValueError(f"this tool has no name: {tool!r:.200}")
    return function


def _signature(function: Mapping[str, Any]) -> str:
    """A function as the model is shown it. No other arguments are allowed unless its schema says so."""
    parameters = function.get("parameters") or {"type": "object", "properties": {}}
    if isinstance(parameters, Mapping):
        parameters = {**parameters, "additionalProperties": parameters.get("additionalProperties", False)}
    signature = {"name": function["name"], "description": function.get("description") or "", "parameters": parameters}
    return _escaped(dumps(signature))


def _turn(message: Message, goes_on: bool) -> List[Tuple[str, str, bool]]:
    """The messages of a turn of the model: whom each is to, what it says, and whether it ends the turn.
    `goes_on`: the next one is the model's too."""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    if not isinstance(reasoning, str):
        raise ValueError(f"the reasoning of a message is a text, not {reasoning!r:.200}")
    out = [("self", _escaped(reasoning), False)] if reasoning else []
    body, calls = _content(message), calls_of(message)
    if calls:
        if body:
            out.append(("commentary", body, False))
        for i, (name, arguments) in enumerate(calls):
            out.append((_in_head(name), _invocation(name, arguments), i + 1 == len(calls) and not goes_on))
    elif body or not reasoning:
        to = as_text(message.get("recipient") or "user")
        ends = to == "user" or to not in ("self", "commentary") and bool(message.get("end_turn"))
        out.append((_in_head(to), body, ends))
    return out


def _invocation(name: str, arguments: Any) -> str:
    """A call, as the model writes one."""
    if isinstance(arguments, str):
        arguments = parsed(arguments, name)
    if not isinstance(arguments, Mapping):
        raise ValueError(f"the arguments of the call of {name} are not an object: {arguments!r:.200}")
    values = [f'<atem:parameter name="{_quoted(key)}">{_escaped(as_text(value))}</atem:parameter>\n' for key, value in arguments.items()]
    return f'<atem:function_calls>\n<atem:invoke name="{_quoted(name)}">\n{"".join(values)}</atem:invoke>\n</atem:function_calls>'


def _whose(message: Message, messages: Sequence[Message]) -> str:
    """The function a result is of: its `name`, else that of the last call with its id, else the id."""
    if message.get("name"):
        return as_text(message["name"])
    id = message.get("tool_call_id")
    name = as_text(id) if id else ""
    for one in messages:
        for call, (function, _) in zip(list_of(one.get("tool_calls"), "tool calls"), calls_of(one)):
            if id is not None and call.get("id") == id:
                name = function
    if not name:
        raise ValueError("a result needs the `name` of its function, or the `tool_call_id` of a call")
    return name


MUSE_GLIMMER = MuseGlimmer()
