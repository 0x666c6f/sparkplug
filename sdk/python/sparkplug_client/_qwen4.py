"""Qwen4's prompts and answers, as the model's own `encoding_qwen4.py` (`c93e56b8`) lays them out.

    <|im_start|>system
    Reasoning effort is set to high.<|im_end|>
    <|im_start|>user
    ...<|im_end|>
    <|im_start|>assistant
    <think>reasoning</think>answer<tool_call>...</tool_call><|im_end|>

The effort is a system message of its own, before any other, and the tools are in it.
"""
from __future__ import annotations

from typing import Any, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from ._calls import Tags, read_calls
from ._formats import ChatFormat, Control, Message, Pieces, Prompt, Said, as_text, calls_of, conversation, described, dumps, list_of, parsed, texts
from ._tools import Tool

_TAGS = Tags(
    call="<function=",
    parameter="<parameter=",
    name=("", ">"),
    end_of_call="</function>",
    end_of_value=("\n</parameter>", "\r\n</parameter>"),
    own_lines=True,
)

# In the order of their ids.
_CONTROL_TOKENS = """
    <|endoftext|> <|im_start|> <|im_end|> <|object_ref_start|> <|object_ref_end|> <|box_start|> <|box_end|> <|quad_start|>
    <|quad_end|> <|vision_start|> <|vision_end|> <|vision_pad|> <|image_pad|> <|video_pad|> <tool_call> </tool_call>
    <|fim_prefix|> <|fim_middle|> <|fim_suffix|> <|fim_pad|> <|repo_name|> <|file_sep|> <tool_response> </tool_response>
    <think> </think> <|audio_start|> <|audio_end|> <tts_pad> <tts_text_bos> <tts_text_eod> <tts_text_bos_single> <|audio_pad|>
"""


class Qwen4(ChatFormat):
    name = "Qwen4"
    control_tokens = {name: 248044 + i for i, name in enumerate(_CONTROL_TOKENS.split())}
    end_tokens = ("<|im_end|>", "<|endoftext|>")
    _marks = (*end_tokens, "<|im_start|>", "<think>", "</think>", "<tool_call>", "</tool_call>")

    def render(
        self,
        messages: Union[str, Sequence[Message]],
        *,
        tools: Optional[Iterable[Tool]] = None,
        reasoning_effort: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
        preserve_thinking: Optional[bool] = None,
    ) -> Prompt:
        """The prompt of a conversation. The options are those of `chat`, and the two that Qwen4 has besides.

        `reasoning_effort` is `low`, `high` (the default), `xhigh`, or `off` for an answer without reasoning,
        which is also what `enable_thinking=False` asks for and what the API calls `none`. With
        `preserve_thinking=False` the reasoning before the last message of the user is left out.
        """
        messages, functions = conversation(messages), described(tools)
        effort = _effort(enable_thinking, reasoning_effort)
        out = Pieces()

        def begin(role: str) -> None:
            out.control("<|im_start|>")
            out.text(f"{role}\n")

        def end() -> None:
            out.control("<|im_end|>")
            out.text("\n")

        begin("system")
        out.text(f"Reasoning effort is set to {effort}.")
        if functions:
            out.text("\n\n")
            _describe(out, functions)
        end()
        users = [i for i, message in enumerate(messages) if message.get("role") == "user"]
        for i, message in enumerate(_in_call_order(messages)):
            role = message.get("role")
            if role in ("system", "developer", "user"):
                begin("user" if role == "user" else "system")
                for text in texts(message):
                    out.text(text)
            elif role == "assistant":
                begin("assistant")
                # Every turn says what the model thought, or that it did not.
                out.control("<think>")
                if preserve_thinking is not False or not users or i >= users[-1]:
                    out.text(_reasoning(message).strip())
                out.control("</think>")
                for text in _trimmed(texts(message)):
                    out.text(text)
                for name, arguments in calls_of(message):
                    out.control("<tool_call>")
                    out.text("\n")
                    out.text(_invocation(name, arguments))
                    out.control("</tool_call>")
            elif role == "tool":
                begin("tool")
                for text in texts(message):
                    out.text(text)
                out.text("\n")
            else:
                raise ValueError(f"a message of the role {role!r}: there are system, developer, user, assistant and tool")
            end()
        begin("assistant")
        turn = len(out)
        out.control("<think>")
        if effort == "off":
            out.control("</think>")
        return Prompt(self, out, turn, functions)

    def _read(self, pieces: Sequence[str], tools: Sequence[Mapping[str, Any]], said: Said) -> bool:
        at, call = "text", ""
        for piece in pieces:
            if not isinstance(piece, Control):
                if at == "text":
                    said.text += piece
                elif at == "reasoning":
                    said.reasoning += piece
                elif at == "call":
                    call += piece
                # What is written after a call is dropped, but for another one.
            elif piece in self.end_tokens or piece == "<tool_call>" or piece == "</tool_call>" and at == "call":
                if at == "call":
                    said.calls += read_calls(call, _TAGS, tools, complete=True)
                if piece in self.end_tokens or piece == "<tool_call>" and not tools:
                    return True
                at, call = "call" if piece == "<tool_call>" else "called", ""
            elif piece == "<think>" and at == "text":
                at = "reasoning"
            elif piece == "</think>" and at == "reasoning":
                at = "text"
        if at == "call":
            said.calls += read_calls(call, _TAGS, tools, complete=False)
        return False


def _effort(enable_thinking: Optional[bool], effort: Optional[str]) -> str:
    effort = "off" if effort == "none" else effort
    if effort not in (None, "off", "low", "high", "xhigh"):
        raise ValueError(f"Qwen4 knows the reasoning efforts low, high and xhigh, and off for none, but not {effort!r}")
    if enable_thinking is not None and effort is not None and enable_thinking == (effort == "off"):
        raise ValueError(f"`enable_thinking` is {enable_thinking}, and the reasoning effort is {effort}")
    return effort or ("off" if enable_thinking is False else "high")


def _describe(out: Pieces, tools: Sequence[Mapping[str, Any]]) -> None:
    out.text(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
    )
    for tool in tools:
        whole = tool.get("type") == "function" and "function" in tool
        out.text(dumps(tool if whole else {"type": "function", "function": tool.get("function", tool)}))
        out.text("\n")
    out.text("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
    out.control("<tool_call>")
    out.text("\n")
    out.text("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")
    out.control("</tool_call>")


def _in_call_order(messages: Sequence[Message]) -> List[Message]:
    """The results of calls in the order of the calls, if each says which one it is of."""
    out: List[Message] = []
    results: List[Message] = []
    ids: List[Optional[str]] = []

    def place(message: Message) -> int:
        id = message.get("tool_call_id", message.get("id"))
        return -1 if id is None or as_text(id) not in ids else ids.index(as_text(id))

    for message in [*messages, {}]:
        if message.get("role") == "tool":
            results.append(message)
            continue
        out += sorted(results, key=place) if all(place(result) >= 0 for result in results) else results
        results = []
        if message.get("role") == "assistant":
            calls = list_of(message.get("tool_calls"), "tool calls")
            ids = [None if call.get("id") is None else as_text(call["id"]) for call in calls]
        out.append(message)
    return out[:-1]


def _reasoning(message: Message) -> str:
    reasoning = message.get("reasoning_content", message.get("reasoning"))
    if reasoning is None:
        return ""
    if not isinstance(reasoning, (list, tuple)):
        return as_text(reasoning)
    is_text = [isinstance(part, Mapping) and part.get("type") in (None, "text") for part in reasoning]
    return "".join(as_text(part.get("text", "") if text else part) for part, text in zip(reasoning, is_text))


def _trimmed(parts: Iterable[str]) -> List[str]:
    """The parts of a content without the blanks around the whole."""
    out = [part for part in parts if part]
    while out and not out[0].strip():
        del out[0]
    while out and not out[-1].strip():
        del out[-1]
    if out:
        out[0] = out[0].lstrip()
        out[-1] = out[-1].rstrip()
    return out


def _invocation(name: str, arguments: Any) -> str:
    """A call, as the model writes one."""
    values = [f"<parameter={key}>\n{as_text(value)}\n</parameter>\n" for key, value in _members(name, arguments)]
    return f"<function={name}>\n{''.join(values)}</function>\n"


def _members(name: str, arguments: Any) -> List[Tuple[str, Any]]:
    """The arguments of a call: an object, a list of objects, or the text of either."""
    if isinstance(arguments, str):
        arguments = parsed(arguments.strip(), name) if arguments.strip() else {}
    elif arguments is None:
        arguments = {}
    objects = arguments if isinstance(arguments, (list, tuple)) else [arguments]
    if not all(isinstance(one, Mapping) for one in objects):
        raise ValueError(f"the arguments of the call of {name} are not an object: {arguments!r:.200}")
    return [member for one in objects for member in one.items()]


QWEN4 = Qwen4()
