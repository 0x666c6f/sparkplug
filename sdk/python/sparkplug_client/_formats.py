"""Prompts as a model reads them, and its answers as it writes them.

The server does both for a chat. This is for prompts that go to `/v1/completions`, and to see what a model is
really given. `_mistral`, `_muse` and `_qwen4` have a format each; here is what they have in common.
"""
from __future__ import annotations

import functools
import json
import math
import random
import re
import string
from typing import Any, Collection, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from ._answers import ChatChoice, CompletionChoice
from ._tools import Tool, tool_for_chat

Message = Mapping[str, Any]

#: JSON as the templates of the models print it: as Python does, with every character as it is.
dumps = functools.partial(json.dumps, ensure_ascii=False)


class Control(str):
    """A control token, by its name. A text that spells the same is a text."""

    __slots__ = ()


class Pieces(List[str]):
    """A prompt while it is made."""

    def control(self, name: str) -> None:
        self.append(Control(name))

    def text(self, text: str) -> None:
        """A text of its own: no token goes across its ends. An empty one is nothing."""
        if text:
            self.append(text)


class Said:
    """What has been read of an answer."""

    def __init__(self) -> None:
        self.reasoning = ""
        self.text = ""
        #: The name of each call, and its arguments as JSON.
        self.calls: List[List[str]] = []


class ChatFormat:
    """How a model writes a conversation. `render` makes a prompt of one, and `Prompt.read` reads the answer.

    `control_tokens` are the tokens that no text can make, by name. Their ids are those of the released models;
    for a tokenizer that has them elsewhere, make a format with its own: `type(QWEN4)({"<think>": 7, ...})`.
    """

    name: str
    control_tokens: Dict[str, int]
    #: The control tokens that end an answer. The server knows them: they need not be in `stop`.
    end_tokens: Tuple[str, ...]
    # Those an answer is written in. The server has names for them.
    _marks: Collection[str]

    def __init__(self, control_tokens: Optional[Mapping[str, int]] = None) -> None:
        if control_tokens is not None:
            self.control_tokens = dict(control_tokens)

    def __repr__(self) -> str:
        return f"<the chat format of {self.name}>"

    def render(
        self, messages: Union[str, Sequence[Message]], *, tools: Optional[Iterable[Tool]] = None, reasoning_effort: Optional[str] = None
    ) -> Prompt:
        """The prompt of a conversation. Every format has these options of `chat`, and each has more."""
        raise NotImplementedError

    def _read(self, pieces: Sequence[str], tools: Sequence[Mapping[str, Any]], said: Said) -> bool:
        """Reads a turn of the model, and says whether it is complete. Without tools it ends where a call begins."""
        raise NotImplementedError

    def apart(self, text: str) -> List[str]:
        """A text in parts, none of which spells a control token.

        A server that knows the format takes such a name in a text for the token. The tokens of the parts are
        those of the whole: the cut is where the letters of the name end, and no token goes across that.
        """
        return [part for part in self._cuts.split(text) if part]

    @functools.cached_property
    def _cuts(self) -> re.Pattern[str]:
        halves = [re.split(r"(?<=\w)(?=\W+$)", name) for name in self.control_tokens]
        cuts = [f"(?<={re.escape(name)})(?={re.escape(rest)})" for name, rest in halves]
        # The tokenizers have more like `<|image|>` than any format uses.
        return re.compile("|".join([r"(?<=[^\W_])(?=\|>)", *cuts]))


class Prompt:
    """What a model reads before it answers: texts, and control tokens between them.

    `complete`, `complete_stream` and `tokenize` take it in place of a text. `str` gives it with the control
    tokens by name. That is to be read, not to be sent: a text that spells a control token looks like one there.
    """

    def __init__(self, format: ChatFormat, pieces: Iterable[str], turn: int, tools: Sequence[Mapping[str, Any]]) -> None:
        self.format = format
        #: The texts, and the control tokens as `Control`, which is a string too.
        self.pieces = tuple(pieces)
        # Where the turn of the model begins, and the functions it can call there.
        self._turn = turn
        self._tools = tools

    def __str__(self) -> str:
        return "".join(self.pieces)

    def __repr__(self) -> str:
        return f"<a prompt for {self.format.name}: {str(self)[:60]!r}...>"

    def read(self, answer: Union[str, CompletionChoice]) -> ChatChoice:
        """What an answer to this prompt says: reasoning, text and calls, as `chat` gives them.

        `answer` is what `complete` gave for `logprobs=0`: that has the control tokens, which the text of a
        completion leaves out. It may also be a text with the control tokens by name, such as `str` gives.
        A call that the model makes without having been given a tool ends the answer, as it ends that of `chat`.
        """
        said = Said()
        pieces = self._cut(answer)
        stopped = isinstance(answer, CompletionChoice) and self._trim_stop(answer, pieces)
        complete = self.format._read([*self.pieces[self._turn:], *pieces], self._tools, said)
        if stopped and said.calls:
            raise ValueError("a stop string cut the completion while reading tool calls")
        message: Dict[str, Any] = {"role": "assistant", "content": said.text or (None if said.calls else "")}
        if said.reasoning:
            message["reasoning"] = said.reasoning
        if said.calls:
            message["tool_calls"] = [
                {"id": _call_id(), "type": "function", "function": {"name": name, "arguments": arguments}} for name, arguments in said.calls
            ]
        finish = answer.finish_reason if isinstance(answer, CompletionChoice) else None
        guard = isinstance(answer, CompletionChoice) and answer._require_complete_batch
        end = "stop" if complete else finish
        if said.calls:
            # A complete first call can hide a cut inside the next name. Only a stopped completion confirms the batch.
            if guard and finish != "stop":
                end = "length" if finish == "length" else None
            else:
                end = "tool_calls"
        raw = {"message": message, "finish_reason": end, "logprobs": None}
        return ChatChoice(**ChatChoice._fields(raw), _require_complete_batch=guard)

    def _cut(self, answer: Union[str, CompletionChoice]) -> List[str]:
        """An answer as texts and control tokens."""
        marks = self.format._marks
        if isinstance(answer, str):
            found = re.split(f"({'|'.join(map(re.escape, marks))})", answer)
            return [Control(piece) if i % 2 else piece for i, piece in enumerate(found)]
        if answer.logprobs is None:
            raise ValueError("a completion has its control tokens in `logprobs`: ask for it with `logprobs=0`")
        tokens = answer.logprobs["tokens"]
        scores = answer.logprobs.get("token_logprobs")
        # Only an echoed prompt starts with an unscored token. A model can repeat the prompt on its own.
        if scores and scores[0] is None:
            tokens = self._after_echo(tokens)
        pieces, text = [], b""
        for token in tokens:
            if token in marks:
                pieces += [text.decode("utf-8", "replace"), Control(token)]
                text = b""
            elif not re.fullmatch(r"<special_\d+>", token):  # So the server calls one without a meaning in an answer.
                text += _bytes_of(token)
        return [*pieces, text.decode("utf-8", "replace")]

    def _trim_stop(self, answer: CompletionChoice, pieces: List[str]) -> bool:
        """The scores can run ahead of the visible text while matching a stop string."""
        listing = answer.logprobs
        if answer.finish_reason not in (None, "stop") or not listing or not listing.get("text_offset"):
            return False
        if listing["tokens"] and listing["tokens"][-1] in self.format.end_tokens:
            return False
        visible = answer.text
        scores = listing.get("token_logprobs")
        if scores and scores[0] is None:
            visible = visible.removeprefix(_utf8(str(self)).decode())
        # The completion spells the text of all channels, without their control tokens.
        offset = 0
        for i, piece in enumerate(pieces):
            if isinstance(piece, Control):
                continue
            end = offset + len(piece)
            if not piece.startswith(visible[offset:end]):
                raise ValueError("the completion text does not match its listed tokens")
            if end > len(visible):
                pieces[i:] = [visible[offset:]]
                # A pending match may yet be released in the next chunk.
                return answer.finish_reason == "stop"
            offset = end
        return False

    def _after_echo(self, tokens: Sequence[str]) -> Iterable[str]:
        """Match the prompt as sent, before decoding any of it as an answer."""
        remaining = iter(tokens)
        for piece in self.pieces:
            if isinstance(piece, Control):
                token = next(remaining, None)
                if token is None:
                    return ()
                if token != piece:
                    raise ValueError("the echoed control token does not match the prompt")
                continue
            # The client tokenizes each text separately. A character can span tokens, but no token spans pieces.
            expected, offset = _utf8(piece), 0
            for token in remaining:
                part = _bytes_of(token)
                if token in self.format._marks or not expected.startswith(part, offset):
                    raise ValueError("the echoed text does not match the prompt")
                offset += len(part)
                if offset == len(expected):
                    break
            else:
                return ()  # Still scoring the prompt when the stream or the pool ran out.
        return remaining


def _utf8(text: str) -> bytes:
    """Half of a surrogate pair is no character, and no JSON may have one. A model can write it into the arguments of a call
    all the same, and what a tool makes of them goes into the next request. The server reads one as U+FFFD, and so it is sent."""
    try:
        return text.encode()
    except UnicodeEncodeError:
        return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace").encode()


def _bytes_of(token: str) -> bytes:
    """What a token of `logprobs` stands for. One that is only a part of a character is `bytes:\\xc3` there."""
    if re.fullmatch(r"bytes:(\\x[0-9a-f]{2})+", token):
        return bytes.fromhex(token.removeprefix("bytes:").replace("\\x", ""))
    return token.encode("utf-8")


def _call_id() -> str:
    return "".join(random.choices(string.ascii_letters + string.digits, k=9))


# -- Conversations ------------------------------------------------------------------------------------


def conversation(messages: Union[str, Sequence[Message]]) -> Sequence[Message]:
    """The messages of a conversation; a string is all that the user says."""
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    if not messages:
        raise ValueError("a conversation needs a message")
    return messages


def described(tools: Optional[Iterable[Tool]]) -> List[Mapping[str, Any]]:
    """The tools of a request, as the server shows them to a model."""
    return [_shown(tool_for_chat(tool)) for tool in tools or ()]


def _shown(tool: Mapping[str, Any]) -> Mapping[str, Any]:
    function = tool.get("function")
    name = function.get("name") if isinstance(function, Mapping) else None
    if tool.get("type", "function") != "function" or not isinstance(name, str) or not name.strip():
        raise ValueError(f"a tool is a `function` with a `name`, not {tool!r:.200}")
    # Whether it is strict is between the client and the server, and the model is not told.
    return {**tool, "function": {key: value for key, value in function.items() if key != "strict"}}


def schema_of(response_format: Optional[Mapping[str, Any]]) -> Tuple[str, Optional[Mapping[str, Any]]]:
    """The type of a `response_format`, and the schema of the one that has any."""
    format = response_format or {}
    if not isinstance(format, Mapping) or (kind := format.get("type", "text")) not in ("text", "json_object", "json_schema"):
        raise ValueError(f"a `response_format` has the type text, json_object or json_schema, unlike {format!r:.200}")
    if kind != "json_schema":
        return kind, None
    named = format.get("json_schema")
    schema = named.get("schema") if isinstance(named, Mapping) else None
    if not isinstance(schema, Mapping):
        raise ValueError("a `response_format` of the type `json_schema` has its schema in `json_schema.schema`")
    return kind, schema


def list_of(value: Any, what: str) -> Sequence[Any]:
    """A list that need not be there."""
    if value is not None and not isinstance(value, (list, tuple)):
        raise ValueError(f"{what} are a list, not {value!r:.200}")
    return value or ()


def texts(message: Message, kinds: Sequence[str] = ("text",)) -> List[str]:
    """The texts in the content of a message: one, or one for each of its parts."""
    content = message.get("content")
    if content is None:
        return []
    if isinstance(content, str):
        return [content]
    if not isinstance(content, (list, tuple)):
        raise ValueError(f"the content of a message is a text or a list of parts, not {content!r}")
    return [part if isinstance(part, str) else text_of(part, kinds) for part in content]


def text_of(part: Any, kinds: Sequence[str]) -> str:
    """The text of a part of a content."""
    if not isinstance(part, Mapping) or part.get("type") not in kinds or not isinstance(part.get("text"), str):
        raise ValueError(f"this part of a message is not a text: {part!r:.200}")
    return part["text"]


def calls_of(message: Message) -> List[Tuple[str, Any]]:
    """The names and the arguments of the calls in a message. The arguments are JSON, or what that says."""
    found = []
    for call in list_of(message.get("tool_calls"), "tool calls"):
        function = call.get("function") or call
        if not isinstance(function.get("name"), str):
            raise ValueError(f"this call has no name: {call!r:.200}")
        found.append((function["name"], function.get("arguments")))
    return found


def parsed(arguments: str, name: str) -> Any:
    """The arguments of a call that are given as JSON. The server refuses what only Python reads there: a number that is not
    finite, and half of a surrogate pair."""
    try:
        value = json.loads(arguments, parse_float=_number, parse_constant=_number)
        dumps(value).encode()
        return value
    except (ValueError, RecursionError) as e:
        raise ValueError(f"the arguments of the call of {name} are not JSON: {e}") from None


def _number(text: str) -> float:
    if not math.isfinite(number := float(text)):
        raise ValueError(f"{text} is not a finite number")
    return number


def as_text(value: Any) -> str:
    """A string as it is, and anything else as JSON."""
    return value if isinstance(value, str) else dumps(value)
