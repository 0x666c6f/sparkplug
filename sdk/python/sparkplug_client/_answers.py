"""What the server answers, and how the pieces of a stream add up to the same.

Every answer has the reply of the server in `raw`, as it is described in `sdk/openapi.json`. The other
attributes are what is needed most of it.
"""
from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

from ._errors import error_of_event
from ._tools import ToolCall, WithTools

Raw = Dict[str, Any]


def _text(value: Any) -> str:
    """A text that need not be there."""
    if value is not None and not isinstance(value, str):
        raise TypeError(f"this is not a text: {value!r:.80}")
    return value or ""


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
        if not raw:
            return None
        # `/v1/responses` has names of its own.
        read, written = ("input_tokens", "output_tokens") if "input_tokens" in raw else ("prompt_tokens", "completion_tokens")
        return cls(
            prompt_tokens=raw[read],
            # A server that does not count these does not have the details.
            cached_tokens=(raw.get(f"{read}_details") or {}).get("cached_tokens") or 0,
            completion_tokens=raw[written],
            reasoning_tokens=(raw.get(f"{written}_details") or {}).get("reasoning_tokens") or 0,
            total_tokens=raw["total_tokens"],
        )


@dataclass(frozen=True)
class Tokens:
    """What a text or a conversation is to the model."""

    count: int
    tokens: List[int]
    #: The text of each token, if `return_token_strs` asked for it.
    token_strs: Optional[List[str]]
    #: The most tokens a prompt and its answer can have together.
    max_model_len: int

    @classmethod
    def of(cls, raw: Raw) -> Tokens:
        return cls(raw["count"], list(raw["tokens"]), raw.get("token_strs"), raw["max_model_len"])


@dataclass(frozen=True)
class Model:
    """A name the server knows its model by."""

    id: str
    max_model_len: int
    raw: Raw = field(repr=False)

    @classmethod
    def of(cls, raw: Raw) -> Model:
        return cls(raw["id"], raw["max_model_len"], raw)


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

    _require_complete_batch: bool = field(default=False, repr=False, compare=False, kw_only=True)

    def _check_batch(self) -> None:
        if self._require_complete_batch and self.tool_calls and self.finish_reason != "tool_calls":
            raise ValueError(f"incomplete tool batch (finish_reason={self.finish_reason!r})")

    @staticmethod
    def _fields(raw: Raw) -> Dict[str, Any]:
        message = raw["message"]
        calls = [(call["id"], call["function"]) for call in message.get("tool_calls") or []]
        return {
            "text": _text(message.get("content")),
            "reasoning": _reasoning(message),
            "tool_calls": [ToolCall(id, function["name"], _text(function.get("arguments"))) for id, function in calls],
            "finish_reason": raw.get("finish_reason"),
            "message": message,
            "logprobs": raw.get("logprobs"),
        }


@dataclass(frozen=True)
class ChatAnswer(ChatChoice):
    """The answer to a conversation. If there are several (`n`), this is the first, and `choices` has all."""

    usage: Optional[Usage]
    choices: List[ChatChoice] = field(repr=False)
    raw: Raw = field(repr=False)

    @classmethod
    def of(cls, raw: Raw, *, require_complete_batch: bool = False) -> ChatAnswer:
        choices = [ChatChoice(**ChatChoice._fields(choice), _require_complete_batch=require_complete_batch) for choice in raw["choices"]]
        return cls(
            **ChatChoice._fields(raw["choices"][0]), usage=Usage.of(raw.get("usage")),
            choices=choices, raw=raw, _require_complete_batch=require_complete_batch,
        )


def _reasoning(message: Mapping[str, Any]) -> str:
    # Which of the two names it has is up to the server's `--reasoning-field`.
    return _text(message.get("reasoning") or message.get("reasoning_content"))


# -- Completions --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CompletionChoice:
    """One way a text goes on."""

    text: str
    #: `stop`, or `length` if the budget or the context was used up. None: it goes on.
    finish_reason: Optional[str]
    logprobs: Optional[Raw] = field(repr=False)

    _require_complete_batch: bool = field(default=False, repr=False, compare=False, kw_only=True)

    @staticmethod
    def _fields(raw: Raw) -> Dict[str, Any]:
        return {"text": _text(raw["text"]), "finish_reason": raw.get("finish_reason"), "logprobs": raw.get("logprobs")}


@dataclass(frozen=True)
class Completion(CompletionChoice):
    """How a text goes on. If there are several prompts or answers, this is the first, and `choices` has all."""

    usage: Optional[Usage]
    choices: List[CompletionChoice] = field(repr=False)
    raw: Raw = field(repr=False)

    @classmethod
    def of(cls, raw: Raw, *, require_complete_batch: bool = False) -> Completion:
        choices = [CompletionChoice(**CompletionChoice._fields(choice), _require_complete_batch=require_complete_batch) for choice in raw["choices"]]
        return cls(
            **CompletionChoice._fields(raw["choices"][0]), usage=Usage.of(raw.get("usage")),
            choices=choices, raw=raw, _require_complete_batch=require_complete_batch,
        )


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

    _require_complete_batch: bool = field(default=False, repr=False, compare=False, kw_only=True)

    def _check_batch(self) -> None:
        if self._require_complete_batch and self.tool_calls:
            if self.status != "completed" or any(item.get("status") != "completed" for item in self.output if item["type"] == "function_call"):
                raise ValueError(f"incomplete tool batch (response status={self.status!r})")

    @classmethod
    def of(cls, raw: Raw, *, require_complete_batch: bool = False) -> Response:
        output = raw["output"]

        def texts(kind: str) -> str:
            # OpenAI has parts without a text, which are refusals, and reasoning without any part.
            return "".join(_text(part.get("text")) for item in output if item["type"] == kind for part in item.get("content") or [])

        calls = [item for item in output if item["type"] == "function_call"]
        return cls(
            text=texts("message"),
            reasoning=texts("reasoning"),
            tool_calls=[ToolCall(call["call_id"], call["name"], _text(call.get("arguments")), is_item=True) for call in calls],
            status=raw["status"],
            usage=Usage.of(raw.get("usage")),
            output=output,
            _require_complete_batch=require_complete_batch,
            raw=raw,
        )


# -- Streams ------------------------------------------------------------------------------------------
#
# A reader takes the events of a stream one by one. What it cannot read is an error there and then, so that
# `answer` always has one to give. Another thread may ask for it while the next event is being read.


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
        return {name: _settled(member) for name, member in list(value.items())}
    if isinstance(value, list):
        return [_settled(member) for member in value]
    return value


class ChatReader:
    """Adds the chunks of a chat up to the reply that the request would have had without a stream."""

    def __init__(self, require_complete_batch: bool = False) -> None:
        self._require_complete_batch = require_complete_batch
        self.over = False
        self._reply: Raw = {}
        self._choices: Dict[int, Raw] = {}

    def take(self, data: Raw) -> Chunk:
        if data.get("error") is not None:
            raise error_of_event(data["error"])
        choices = data["choices"]
        Usage.of(data.get("usage"))  # Were it another thing, there could be no answer with it.
        self._reply = {**data, "object": "chat.completion"}
        if not choices:
            return Chunk("", "", 0, None, data)
        choice = choices[0]
        index, delta, finish_reason = operator.index(choice["index"]), choice.get("delta") or {}, choice.get("finish_reason")
        if index not in self._choices:
            message = {"role": "assistant", "content": _Parts()}
            self._choices[index] = {"index": index, "message": message, "logprobs": None, "finish_reason": None}
        so_far = self._choices[index]
        message = so_far["message"]
        content = _text(delta.get("content"))
        if content:
            message["content"].append(content)
        reasoning = ""
        for name in ("reasoning", "reasoning_content"):
            if text := _text(delta.get(name)):
                if name not in message:
                    message[name] = _Parts()
                message[name].append(text)
                reasoning = reasoning or text
        for call in delta.get("tool_calls") or []:
            calls, function = message.get("tool_calls", []), call.get("function") or {}
            if call["index"] == len(calls):
                begun = {"id": call["id"], "type": call.get("type") or "function", "function": {"name": function["name"], "arguments": _Parts()}}
                message["tool_calls"] = calls = [*calls, begun]
            elif call["index"] not in range(len(calls)):
                raise IndexError(f"a call goes on that has not begun: {call!r:.80}")
            calls[call["index"]]["function"]["arguments"].append(_text(function.get("arguments")))
        if logprobs := choice.get("logprobs"):
            so_far["logprobs"] = so_far["logprobs"] or {"content": []}
            so_far["logprobs"]["content"] += logprobs.get("content") or []
        so_far["finish_reason"] = finish_reason or so_far["finish_reason"]
        return Chunk(content, reasoning, index, finish_reason, data)

    @property
    def answer(self) -> Optional[ChatAnswer]:
        if not self._choices:
            return None
        choices = [_settled(self._choices[index]) for index in sorted(self._choices)]
        for message in [choice["message"] for choice in choices]:
            if "tool_calls" in message:
                message["content"] = message["content"] or None
        return ChatAnswer.of({**self._reply, "choices": choices}, require_complete_batch=self._require_complete_batch)


class CompletionReader:
    """`ChatReader` for the chunks of a completion."""

    def __init__(self, require_complete_batch: bool = False) -> None:
        self._require_complete_batch = require_complete_batch
        self.over = False
        self._reply: Raw = {}
        self._choices: Dict[int, Raw] = {}

    def take(self, data: Raw) -> Chunk:
        if data.get("error") is not None:
            raise error_of_event(data["error"])
        choices = data["choices"]
        Usage.of(data.get("usage"))  # Were it another thing, there could be no answer with it.
        self._reply = data
        if not choices:
            return Chunk("", "", 0, None, data)
        choice = choices[0]
        index, text, finish_reason = operator.index(choice["index"]), _text(choice["text"]), choice.get("finish_reason")
        so_far = self._choices.setdefault(index, {"index": index, "text": _Parts(), "logprobs": None, "finish_reason": None})
        so_far["text"].append(text)
        if logprobs := choice.get("logprobs"):
            columns = so_far["logprobs"] = so_far["logprobs"] or {}
            for name, column in logprobs.items():
                if columns.get(name):
                    columns[name] += column or []
                else:  # A column may be null, and stays so until it has something.
                    columns[name] = column and [*column]
        so_far["finish_reason"] = finish_reason or so_far["finish_reason"]
        return Chunk(text, "", index, finish_reason, data)

    @property
    def answer(self) -> Optional[Completion]:
        if not self._choices:
            return None
        choices = [_settled(self._choices[index]) for index in sorted(self._choices)]
        return Completion.of({**self._reply, "choices": choices}, require_complete_batch=self._require_complete_batch)


class ResponseReader:
    """Follows the events of a response: the last one says all of it, the others what is new."""

    def __init__(self, require_complete_batch: bool = False) -> None:
        self._require_complete_batch = require_complete_batch
        self.over = False
        self._response: Raw = {}
        # Whether to use the output reported by the terminal event instead of the collected deltas.
        self._use_reported_output = False
        self._output: List[Raw] = []

    def take(self, data: Raw) -> ResponseEvent:
        if data.get("error") is not None or data.get("type") == "error":
            raise error_of_event(data.get("error") or data)  # OpenAI's has its fields in the event itself.
        kind, text, reasoning = data["type"], "", ""
        if "response" in data:
            response, complete = data["response"], kind in ("response.completed", "response.incomplete")
            Response.of(response if complete else {**response, "output": []})
            self._response = response
            self._use_reported_output = self.over = complete
            if kind == "response.failed":
                if response.get("output"):
                    try:
                        Response.of(response)
                    except (ValueError, LookupError, TypeError, AttributeError, RecursionError):
                        pass  # Keep the error and the collected deltas if its output cannot be read.
                    else:
                        self._use_reported_output = True
                raise error_of_event(response.get("error"))
        elif kind == "response.output_item.added":
            item = {**data["item"]}
            # What it is made of comes in pieces.
            item.update({"arguments": _Parts()} if "arguments" in item else {"content": []})
            self._output.append(_readable(item))
        elif kind == "response.output_item.done":
            self._output[data["output_index"]] = _readable(data["item"])
        elif kind == "response.content_part.added":
            self._output[data["output_index"]]["content"].append({**_settled(data["part"]), "text": _Parts()})
        elif kind == "response.function_call_arguments.delta":
            self._output[data["output_index"]]["arguments"].append(_text(data["delta"]))
        elif kind in ("response.output_text.delta", "response.reasoning_text.delta"):
            part, delta = self._output[data["output_index"]]["content"][data["content_index"]], _text(data["delta"])
            part["text"].append(delta)
            if data.get("logprobs"):
                part.setdefault("logprobs", []).extend(data["logprobs"])
            text, reasoning = (delta, "") if kind == "response.output_text.delta" else ("", delta)
        return ResponseEvent(kind, text, reasoning, data)

    @property
    def answer(self) -> Optional[Response]:
        if not self._response:
            return None
        raw = self._response if self._use_reported_output else {**self._response, "output": _settled(self._output)}
        return Response.of(raw, require_complete_batch=self._require_complete_batch)


def _readable(item: Raw) -> Raw:
    """An item of a response, if there is an answer that can have it."""
    Response.of({"status": "", "output": [_settled(item)]})
    return item
