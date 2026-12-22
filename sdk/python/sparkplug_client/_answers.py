"""What the server answers, and how the pieces of a stream add up to the same.

Every answer has the reply of the server in `raw`, as it is described in `sdk/openapi.json`. The other
attributes are what is needed most of it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

from ._errors import error_of_event
from ._tools import ToolCall, WithTools

Raw = Dict[str, Any]


@dataclass(frozen=True)
class Usage:
    """What a request took, in tokens."""

    prompt_tokens: int
    #: Those of the prompt that the server had read before and took from its cache.
    cached_tokens: int
    #: All that was generated, the reasoning included.
    completion_tokens: int
    reasoning_tokens: int
    total_tokens: int

    @classmethod
    def of(cls, raw: Optional[Mapping[str, Any]]) -> Optional[Usage]:
        if raw is None:
            return None
        # `/v1/responses` has names of its own.
        read, written = ("input_tokens", "output_tokens") if "input_tokens" in raw else ("prompt_tokens", "completion_tokens")
        return cls(
            prompt_tokens=raw[read],
            cached_tokens=raw[f"{read}_details"]["cached_tokens"],
            completion_tokens=raw[written],
            reasoning_tokens=raw[f"{written}_details"]["reasoning_tokens"],
            total_tokens=raw["total_tokens"],
        )


# -- Chats --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ChatChoice(WithTools):
    """One answer to a conversation."""

    text: str
    #: What the model thought before it answered.
    reasoning: str
    tool_calls: List[ToolCall]
    #: `stop`, `tool_calls`, or `length` if the budget or the context was used up. None: it goes on.
    finish_reason: Optional[str]
    #: The answer as a message: append it to the conversation to go on with that.
    message: Raw = field(repr=False)
    logprobs: Optional[Raw] = field(repr=False)

    @staticmethod
    def _fields(raw: Raw) -> Dict[str, Any]:
        message = raw["message"]
        calls = message.get("tool_calls", [])
        return {
            "text": message["content"] or "",
            "reasoning": _reasoning(message),
            "tool_calls": [ToolCall(call["id"], call["function"]["name"], call["function"]["arguments"]) for call in calls],
            "finish_reason": raw["finish_reason"],
            "message": message,
            "logprobs": raw["logprobs"],
        }


@dataclass(frozen=True)
class ChatAnswer(ChatChoice):
    """The answer to a conversation. If there are several (`n`), this is the first, and `choices` has all."""

    usage: Optional[Usage]
    choices: List[ChatChoice] = field(repr=False)
    raw: Raw = field(repr=False)

    @classmethod
    def of(cls, raw: Raw) -> ChatAnswer:
        choices = [ChatChoice(**ChatChoice._fields(choice)) for choice in raw["choices"]]
        return cls(**ChatChoice._fields(raw["choices"][0]), usage=Usage.of(raw.get("usage")), choices=choices, raw=raw)


def _reasoning(message: Mapping[str, Any]) -> str:
    # Which of the two names it has is up to the server's `--reasoning-field`.
    return message.get("reasoning") or message.get("reasoning_content") or ""


# -- Completions --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CompletionChoice:
    """One way a text goes on."""

    text: str
    #: `stop`, or `length` if the budget or the context was used up. None: it goes on.
    finish_reason: Optional[str]
    logprobs: Optional[Raw] = field(repr=False)

    @staticmethod
    def _fields(raw: Raw) -> Dict[str, Any]:
        return {name: raw[name] for name in ("text", "finish_reason", "logprobs")}


@dataclass(frozen=True)
class Completion(CompletionChoice):
    """How a text goes on. If there are several prompts or answers, this is the first, and `choices` has all."""

    usage: Optional[Usage]
    choices: List[CompletionChoice] = field(repr=False)
    raw: Raw = field(repr=False)

    @classmethod
    def of(cls, raw: Raw) -> Completion:
        choices = [CompletionChoice(**CompletionChoice._fields(choice)) for choice in raw["choices"]]
        return cls(**CompletionChoice._fields(raw["choices"][0]), usage=Usage.of(raw.get("usage")), choices=choices, raw=raw)


# -- Responses ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Response(WithTools):
    """The answer of `/v1/responses`."""

    text: str
    reasoning: str
    tool_calls: List[ToolCall]
    #: `completed`, or `incomplete` if the budget or the context was used up.
    status: str
    usage: Optional[Usage]
    #: The items of the answer: append them to `input` to go on with the conversation.
    output: List[Raw] = field(repr=False)
    raw: Raw = field(repr=False)

    @classmethod
    def of(cls, raw: Raw) -> Response:
        output = raw["output"]

        def texts(kind: str) -> str:
            return "".join(part["text"] for item in output if item["type"] == kind for part in item["content"])

        return cls(
            text=texts("message"),
            reasoning=texts("reasoning"),
            tool_calls=[ToolCall(i["call_id"], i["name"], i["arguments"], is_item=True) for i in output if i["type"] == "function_call"],
            status=raw["status"],
            usage=Usage.of(raw["usage"]),
            output=output,
            raw=raw,
        )


# -- Streams ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Chunk:
    """A piece of an answer: some text, some reasoning, part of a tool call, or none of these."""

    text: str
    reasoning: str
    #: Which of several answers it belongs to.
    index: int
    finish_reason: Optional[str]
    raw: Raw = field(repr=False)


@dataclass(frozen=True)
class ResponseEvent:
    """An event of `/v1/responses`. Of most, only `type` matters; what they say is in `raw`."""

    type: str
    text: str
    reasoning: str
    raw: Raw = field(repr=False)


class _Parts(List[str]):
    """A text in pieces, which grows without being copied each time."""


def _settled(value: Any) -> Any:
    """A copy of what a reader has gathered, with its texts in one piece."""
    if isinstance(value, _Parts):
        return "".join(value)
    if isinstance(value, dict):
        return {name: _settled(member) for name, member in value.items()}
    if isinstance(value, list):
        return [_settled(member) for member in value]
    return value


class ChatReader:
    """Adds the chunks of a chat up to the reply that the request would have had without a stream."""

    def __init__(self) -> None:
        self.over = False
        self._reply: Raw = {}
        self._choices: Dict[int, Raw] = {}

    def take(self, data: Raw) -> Chunk:
        if "error" in data:
            raise error_of_event(data["error"])
        self._reply = {**data, "object": "chat.completion"}
        if not data["choices"]:
            return Chunk("", "", 0, None, data)
        choice = data["choices"][0]
        index, delta, finish_reason = choice["index"], choice["delta"], choice["finish_reason"]
        if index not in self._choices:
            message = {"role": "assistant", "content": _Parts()}
            self._choices[index] = {"index": index, "message": message, "logprobs": None, "finish_reason": None}
        so_far = self._choices[index]
        message = so_far["message"]
        for name in ("content", "reasoning", "reasoning_content"):
            if delta.get(name):
                message.setdefault(name, _Parts()).append(delta[name])
        for call in delta.get("tool_calls", []):
            calls = message.setdefault("tool_calls", [])
            if call["index"] == len(calls):
                function = {"name": call["function"]["name"], "arguments": _Parts()}
                calls.append({"id": call["id"], "type": call["type"], "function": function})
            calls[call["index"]]["function"]["arguments"].append(call["function"]["arguments"])
        if choice.get("logprobs"):
            so_far["logprobs"] = so_far["logprobs"] or {"content": []}
            so_far["logprobs"]["content"] += choice["logprobs"]["content"]
        so_far["finish_reason"] = finish_reason
        return Chunk(delta.get("content") or "", _reasoning(delta), index, finish_reason, data)

    @property
    def answer(self) -> Optional[ChatAnswer]:
        if not self._choices:
            return None
        choices = [_settled(self._choices[index]) for index in sorted(self._choices)]
        for message in [choice["message"] for choice in choices]:
            if "tool_calls" in message:
                message["content"] = message["content"] or None
        return ChatAnswer.of({**self._reply, "choices": choices})


class CompletionReader:
    """`ChatReader` for the chunks of a completion."""

    def __init__(self) -> None:
        self.over = False
        self._reply: Raw = {}
        self._choices: Dict[int, Raw] = {}

    def take(self, data: Raw) -> Chunk:
        if "error" in data:
            raise error_of_event(data["error"])
        self._reply = data
        if not data["choices"]:
            return Chunk("", "", 0, None, data)
        choice = data["choices"][0]
        index, text, finish_reason = choice["index"], choice["text"], choice["finish_reason"]
        so_far = self._choices.setdefault(index, {"index": index, "text": _Parts(), "logprobs": None, "finish_reason": None})
        so_far["text"].append(text)
        if choice["logprobs"]:
            so_far["logprobs"] = so_far["logprobs"] or {name: [] for name in choice["logprobs"]}
            for name, column in choice["logprobs"].items():
                so_far["logprobs"][name] += column
        so_far["finish_reason"] = finish_reason
        return Chunk(text, "", index, finish_reason, data)

    @property
    def answer(self) -> Optional[Completion]:
        if not self._choices:
            return None
        return Completion.of({**self._reply, "choices": [_settled(self._choices[index]) for index in sorted(self._choices)]})


class ResponseReader:
    """Follows the events of a response: the last one says all of it, the others what is new."""

    def __init__(self) -> None:
        self.over = False
        self._response: Raw = {}
        self._output: List[Raw] = []

    def take(self, data: Raw) -> ResponseEvent:
        kind, text, reasoning = data["type"], "", ""
        if "response" in data:
            self._response = data["response"]
            if kind == "response.failed":
                raise error_of_event(self._response["error"])
            self.over = kind in ("response.completed", "response.incomplete")
        elif kind == "response.output_item.added":
            item = dict(data["item"])
            # What it is made of comes in pieces.
            item.update({"arguments": _Parts()} if "arguments" in item else {"content": []})
            self._output.append(item)
        elif kind == "response.output_item.done":
            self._output[data["output_index"]] = data["item"]
        elif kind == "response.content_part.added":
            self._output[data["output_index"]]["content"].append({**data["part"], "text": _Parts()})
        elif kind == "response.function_call_arguments.delta":
            self._output[data["output_index"]]["arguments"].append(data["delta"])
        elif kind in ("response.output_text.delta", "response.reasoning_text.delta"):
            self._output[data["output_index"]]["content"][data["content_index"]]["text"].append(data["delta"])
            text, reasoning = (data["delta"], "") if kind == "response.output_text.delta" else ("", data["delta"])
        return ResponseEvent(kind, text, reasoning, data)

    @property
    def answer(self) -> Optional[Response]:
        if not self._response:
            return None
        return Response.of(self._response if self.over else {**self._response, "output": _settled(self._output)})
