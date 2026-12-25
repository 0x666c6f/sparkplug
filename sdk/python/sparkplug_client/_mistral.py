"""NemoChonk's prompts and answers: Tekken v15, as `mistral_common` lays it out.

    <s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]
    [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]...[/INST]
    [THINK]reasoning[/THINK]answer[TOOL_CALLS]name[ARGS]{...}</s>[TOOL_RESULTS]...[/TOOL_RESULTS]

Tools and settings are said once, in front of the first message of the user.
"""
from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

from ._formats import ChatFormat, Control, Message, Pieces, Prompt, Said, conversation, described, dumps, list_of, schema_of, text_of
from ._tools import Tool

#: What may follow a message of a role, once neighbours of one role are merged.
_AFTER = {
    "system": ("user", "assistant", "system"),
    "user": ("assistant", "system"),
    "assistant": ("user", "tool"),
    "tool": ("assistant", "user", "tool"),
}


@dataclass
class _Thought:
    text: str
    closed: bool = True


@dataclass
class _Call:
    id: str
    name: str
    arguments: str


@dataclass
class _Turn:
    """A message, or several of one role."""

    role: str
    content: List[Union[str, _Thought]] = field(default_factory=list)
    calls: List[_Call] = field(default_factory=list)
    #: Of a tool's result: the call it answers.
    id: Optional[str] = None

    def say(self, part: Union[str, _Thought], between: str) -> None:
        """Adds a part to the content. Its texts are one, up to a thought."""
        if isinstance(part, str) and self.content and isinstance(self.content[-1], str):
            self.content[-1] += between + part
        elif part:
            self.content.append(part)


class Mistral(ChatFormat):
    name = "NemoChonk"
    control_tokens = {
        "<unk>": 0,
        "<s>": 1,
        "</s>": 2,
        "[INST]": 3,
        "[/INST]": 4,
        "[AVAILABLE_TOOLS]": 5,
        "[/AVAILABLE_TOOLS]": 6,
        "[TOOL_RESULTS]": 7,
        "[/TOOL_RESULTS]": 8,
        "[TOOL_CALLS]": 9,
        "<pad>": 11,
        "[SYSTEM_PROMPT]": 17,
        "[/SYSTEM_PROMPT]": 18,
        "[ARGS]": 32,
        "[CALL_ID]": 33,
        "[THINK]": 34,
        "[/THINK]": 35,
        "[MODEL_SETTINGS]": 36,
        "[/MODEL_SETTINGS]": 37,
    }
    end_tokens = ("</s>",)
    _marks = control_tokens

    def render(
        self,
        messages: Union[str, Sequence[Message]],
        *,
        tools: Optional[Iterable[Tool]] = None,
        reasoning_effort: Optional[str] = None,
        response_format: Optional[Mapping[str, Any]] = None,
        instruction_updates: bool = False,
    ) -> Prompt:
        """The prompt of a conversation. The options are those of `chat`.

        `reasoning_effort` is `low`, `high` (the default), `max`, or `none` to leave it out. With a
        `response_format` the model is told what to write, and nothing holds it to that.
        Set `instruction_updates` for the extra system message positions of `serve --instruction-updates`.
        """
        functions = described(tools)
        turns = _merged([_turn(message) for message in conversation(messages)])
        _check(turns, instruction_updates)
        settings = _settings(reasoning_effort, response_format)
        # What stands in front of the first message of the user.
        introduction = []
        if functions:
            introduction.append(("AVAILABLE_TOOLS", dumps([_function(tool) for tool in functions])))
        if settings:
            introduction.append(("MODEL_SETTINGS", dumps(settings)))

        out = Pieces()

        def wrapped(name: str, content: Iterable[Union[str, _Thought]]) -> None:
            out.control(f"[{name}]")
            _say(out, content)
            out.control(f"[/{name}]")

        out.control("<s>")
        for turn in turns:
            if turn.role == "system":
                wrapped("SYSTEM_PROMPT", turn.content)
            elif turn.role == "tool":
                wrapped("TOOL_RESULTS", turn.content)
            elif turn.role == "user":
                while introduction:
                    name, text = introduction.pop(0)
                    wrapped(name, [text])
                wrapped("INST", turn.content)
            else:
                _say(out, turn.content)
                for call in turn.calls:
                    out.control("[TOOL_CALLS]")
                    out.text(call.name)
                    out.control("[ARGS]")
                    out.text(call.arguments)
                out.control("</s>")
        return Prompt(self, out, len(out), functions)

    def _read(self, pieces: Sequence[str], tools: Sequence[Mapping[str, Any]], said: Said) -> bool:
        at, name = "text", ""

        def called(arguments: str) -> bool:
            # Whitespace around a name is no part of it. A call without one is none.
            if name.strip():
                said.calls.append([name.strip(), arguments])
            return bool(name.strip())

        for piece in pieces:
            if not isinstance(piece, Control):
                if at == "text":
                    said.text += piece
                elif at == "reasoning":
                    said.reasoning += piece
                elif at == "name":
                    name += piece
                elif at == "arguments":
                    said.calls[-1][1] += piece
            elif piece in self.end_tokens or piece == "[TOOL_CALLS]":
                if at in ("name", "id"):
                    called("{}")
                if piece != "[TOOL_CALLS]" or not tools:
                    return True
                at, name = "name", ""
            elif piece == "[THINK]" and at == "text":
                at = "reasoning"
            elif piece == "[/THINK]" and at == "reasoning":
                at = "text"
            elif piece == "[ARGS]" and at in ("name", "id"):
                # What is said of a call without a name is dropped, like an id that the model gives one.
                at, name = "arguments" if called("") else "id", ""
            elif piece == "[CALL_ID]" and at == "name":
                at = "id"
        return False


def _say(out: Pieces, content: Iterable[Union[str, _Thought]]) -> None:
    for part in content:
        if isinstance(part, str):
            out.text(part)
            continue
        out.control("[THINK]")
        out.text(part.text)
        if part.closed:
            out.control("[/THINK]")


def _turn(message: Message) -> _Turn:
    role = "system" if message.get("role") == "developer" else message.get("role")
    if role not in _AFTER:
        raise ValueError(f"a message of the role {role!r}: there are system, developer, user, assistant and tool")
    content = message.get("content")
    if content is None and role == "assistant":
        content = ""
    if not isinstance(content, (str, list, tuple)):
        raise ValueError(f"the content of a {role} message is a text or a list of parts, not {content!r:.200}")
    parts: List[Union[str, _Thought]] = [content] if isinstance(content, str) else [_part(part, role) for part in content]
    turn = _Turn(role)
    if role == "assistant":
        if thought := _reasoning(message):
            if any(isinstance(part, _Thought) for part in parts):
                raise ValueError("a message has its reasoning in its content or in a field of its own, not in both")
            parts.insert(0, _Thought(thought))
        turn.calls = [_call(call) for call in list_of(message.get("tool_calls"), "tool calls")]
    elif role == "tool":
        turn.id, name = _id(message.get("tool_call_id")), message.get("name", "?")
        if name is not None and not (isinstance(name, str) and name.strip()):
            raise ValueError(f"{name!r} is the name of no function")
    for part in parts:
        turn.say(part, "")
    return turn


def _part(part: Any, role: str) -> Union[str, _Thought]:
    if role == "assistant" and isinstance(part, Mapping) and part.get("type") == "thinking" and isinstance(part.get("thinking"), str):
        return _Thought(part["thinking"], part.get("closed", True))
    return text_of(part, ("text",))


def _reasoning(message: Message) -> str:
    first, second = message.get("reasoning_content"), message.get("reasoning")
    if first is not None and second is not None and first != second:
        raise ValueError("`reasoning_content` and `reasoning` are the same field, and here they differ")
    thought = first if second is None else second
    if not isinstance(thought or "", str):
        raise ValueError(f"the reasoning of a message is a text, not {thought!r:.200}")
    return thought or ""


def _call(call: Mapping[str, Any]) -> _Call:
    function = call.get("function")
    if call.get("type", "function") != "function" or not isinstance(function, Mapping) or "arguments" not in function:
        raise ValueError(f"a call is a `function` with a `name` and `arguments`, not {call!r:.200}")
    name, arguments = function.get("name"), function["arguments"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"this call has no name: {call!r:.200}")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except (ValueError, RecursionError):
            pass  # The model wrote something else than JSON. It is a string then.
    elif arguments is None:
        arguments = {}
    elif not isinstance(arguments, Mapping):
        raise ValueError(f"the arguments of a call are an object, or its text, not {arguments!r:.200}")
    return _Call(_id(call.get("id")), name, dumps(arguments))


def _id(id: Any) -> str:
    if not isinstance(id, str) or id in ("", "null"):
        raise ValueError(f"a call has an id, and its result the same one; here it is {id!r}")
    return id


def _merged(turns: Iterable[_Turn]) -> List[_Turn]:
    """The model knows no two messages of the user in a row, nor two of its own: they are one, with two
    paragraphs. The results of its calls are in the order of the calls."""
    out: List[_Turn] = []
    asked: List[str] = []
    for role, group in itertools.groupby(turns, key=lambda turn: turn.role):
        if role in ("user", "assistant"):
            whole = _Turn(role)
            for turn in group:
                for i, part in enumerate(turn.content):
                    whole.say(part, "" if i else "\n\n")
                whole.calls += turn.calls
            asked = [call.id for call in whole.calls]
            out.append(whole)
        elif role == "tool":
            # A result of no call is refused later.
            out += sorted(group, key=lambda turn: asked.index(turn.id) if turn.id in asked else len(asked))
        else:
            out += group
    return out


def _check(turns: Sequence[_Turn], instruction_updates: bool) -> None:
    """Refuses a conversation that the model was never shown. The server does as well."""
    roles = [turn.role for turn in turns]
    if roles[0] == "tool" or roles == ["assistant"]:
        raise ValueError("a conversation begins with a message of the system or the user")
    if roles[-1] == "assistant":
        raise ValueError("a conversation ends with what is to be answered, and here with an answer")
    for i, (before, after) in enumerate(zip(roles, roles[1:])):
        if instruction_updates and after == "system" and before in ("assistant", "tool"):
            following = next((roles[j] for j in range(i + 2, len(roles)) if roles[j] != "system"), None)
            if before == "tool" or following == "user":
                continue
        if after not in _AFTER[before]:
            raise ValueError(f"a {after} message cannot follow {'an' if before == 'assistant' else 'a'} {before} message")
    asked: List[str] = []
    answered: List[Optional[str]] = []
    for i, turn in enumerate(turns):
        if instruction_updates and turn.role == "system" and i and roles[i - 1] in ("assistant", "tool") and len(asked) != len(answered):
            raise ValueError("an instruction cannot split the calls from their results")
        if turn.role == "tool":
            if turn.id not in asked or turn.id in answered:
                raise ValueError(f"the result for {turn.id!r} answers no call, or one that has a result")
            answered.append(turn.id)
        elif turn.role == "assistant":
            if len(asked) != len(answered):
                raise ValueError("the model goes on before all its calls have a result")
            asked, answered = [call.id for call in turn.calls], []
            if len(set(asked)) < len(asked):
                raise ValueError(f"two calls have the same id: {asked}")


def _function(tool: Mapping[str, Any]) -> Dict[str, Any]:
    """A tool, as the model knows them."""
    function = tool["function"]
    if not re.match(r"[a-zA-Z0-9_-]{1,64}$", function["name"]):
        raise ValueError(f"the name of a function is made of 1 to 64 letters, digits, _ and -, unlike {function['name']!r}")
    parameters = {} if function.get("parameters") is None else function["parameters"]
    if not isinstance(parameters, Mapping):
        raise ValueError(f"the parameters of a function are a JSON Schema, not {parameters!r:.200}")
    return {"type": "function", "function": {"name": function["name"], "description": function.get("description") or "", "parameters": parameters}}


def _settings(effort: Optional[str], format: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    settings: Dict[str, Any] = {}
    kind, schema = schema_of(format)
    if kind == "json_object":
        settings["json_schema"] = {"anyOf": [{"type": "object"}, {"type": "array"}]}
    elif schema is not None:
        settings["json_schema"] = schema
    if effort not in (None, "none", "low", "high", "max"):
        raise ValueError(f"NemoChonk knows the reasoning efforts low, high and max, and none for no word of it, but not {effort!r}")
    if effort != "none":
        settings["reasoning_effort"] = effort or "high"
    return settings


MISTRAL = Mistral()
