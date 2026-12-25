"""The options of the calls, by the names the API gives them, and the request bodies made of them.

The server ignores a field it does not know, so a misspelt option would be lost without a word. The names
are therefore checked here; `extra` is the way around that, for a field newer than this client.
"""
from __future__ import annotations

import difflib
from typing import Any, Callable, Dict, Iterable, Literal, Mapping, Sequence, TypedDict, Union

from ._formats import Prompt
from ._tools import Tool, tool_for_chat, tool_for_response

Messages = Union[str, Sequence[Mapping[str, Any]]]
Text = Union[str, Sequence[str], Sequence[int], Sequence[Sequence[int]], Prompt]
ToolChoice = Union[Literal["auto", "none", "required", "any"], Callable[..., Any], Mapping[str, Any]]


class SamplingOptions(TypedDict, total=False):
    """What every call that generates text takes."""

    model: str
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    seed: int
    stop: Union[str, Sequence[str]]
    ignore_eos: bool
    logit_bias: Mapping[int, float]
    presence_penalty: float
    frequency_penalty: float
    repetition_penalty: float
    user: str
    metadata: Mapping[str, Any]
    store: bool
    x_mtp_k: Literal[0, 1, 2]
    x_cache: Literal["use_and_store", "use_only", "bypass"]
    prompt_cache_key: str
    prompt_cache_retention: str
    x_cache_priority: Literal["low", "normal", "high"]
    x_cache_ttl_s: int
    extra: Mapping[str, Any]


class ChatOptions(SamplingOptions, total=False):
    x_exact_schema_numbers: bool
    max_tokens: int
    max_completion_tokens: int
    tools: Iterable[Tool]
    tool_choice: ToolChoice
    parallel_tool_calls: bool
    x_named_tool_only: bool
    reasoning_effort: Literal["none", "off", "minimal", "low", "medium", "high", "xhigh", "max"]
    logprobs: bool
    top_logprobs: int
    n: int
    response_format: Mapping[str, Any]
    #: What the answer will be for the most part: a text, or the object the API has for it.
    prediction: Union[str, Mapping[str, Any]]
    continue_final_message: bool
    chat_template_kwargs: Mapping[str, Any]


class CompletionOptions(SamplingOptions, total=False):
    x_output_penalties_only: bool
    max_tokens: int
    n: int
    best_of: int
    logprobs: int
    echo: bool
    suffix: str
    add_special_tokens: bool
    x_require_prompt_scores: bool


class ResponseOptions(SamplingOptions, total=False):
    x_exact_schema_numbers: bool
    x_resume_items: bool
    instructions: str
    max_output_tokens: int
    max_tool_calls: int
    tools: Iterable[Tool]
    tool_choice: ToolChoice
    parallel_tool_calls: bool
    x_named_tool_only: bool
    reasoning: Mapping[str, Any]
    text: Mapping[str, Any]
    include: Sequence[str]
    top_logprobs: int
    truncation: str
    service_tier: str
    safety_identifier: str
    chat_template_kwargs: Mapping[str, Any]
    # The server keeps nothing between two requests. It refuses these, and says what to do instead.
    previous_response_id: str
    conversation: Any
    prompt: Any
    background: bool


class PromptOptions(TypedDict, total=False):
    """What `tokenize` takes for a prompt that is laid out: its control tokens are in it."""

    model: str
    return_token_strs: bool
    extra: Mapping[str, Any]


class TextOptions(PromptOptions, total=False):
    """What `tokenize` takes for a text."""

    add_special_tokens: bool


class TokenizeOptions(ChatOptions, TextOptions, total=False):
    """What `tokenize` takes for a conversation: all that `chat` does, and its own."""

    add_generation_prompt: bool


def chat_body(messages: Messages, options: Mapping[str, Any]) -> Dict[str, Any]:
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    body = _body("chat", ChatOptions, {"messages": list(messages)}, options)
    if isinstance(body.get("prediction"), str):
        body["prediction"] = {"type": "content", "content": body["prediction"]}
    return _with_tools(body, tool_for_chat, lambda name: {"type": "function", "function": {"name": name}})


def completion_body(prompt: Text, options: Mapping[str, Any]) -> Dict[str, Any]:
    return _body("complete", CompletionOptions, {"prompt": prompt}, options)


def response_body(input: Messages, options: Mapping[str, Any]) -> Dict[str, Any]:
    body = _body("respond", ResponseOptions, {"input": input if isinstance(input, str) else list(input)}, options)
    return _with_tools(body, tool_for_response, lambda name: {"type": "function", "name": name})


def tokenize_body(text: Union[Messages, Prompt], options: Mapping[str, Any]) -> Dict[str, Any]:
    if isinstance(text, (str, Prompt)):
        return _body("tokenize", TextOptions if isinstance(text, str) else PromptOptions, {"prompt": text}, options)
    # A chat request, and what the endpoint has besides.
    chat = {name: options[name] for name in options if name in ChatOptions.__optional_keys__}
    own = {name: options[name] for name in options if name not in chat}
    return {**chat_body(text, chat), **_body("tokenize", TokenizeOptions, {}, own)}


def _body(call: str, known: Any, first: Dict[str, Any], options: Mapping[str, Any]) -> Dict[str, Any]:
    names = known.__optional_keys__
    for name in options:
        if name in names:
            continue
        hint = ""
        if name in ("stream", "stream_options") and call != "tokenize":
            hint = f": `{call}_stream` gives the answer as it is written"
        elif known is PromptOptions and name in TokenizeOptions.__optional_keys__:
            hint = " for a prompt that is laid out: give it to `render`"
        elif known is TextOptions and name in TokenizeOptions.__optional_keys__:
            hint = " for a text: give it the messages of the conversation in a list"
        elif close := difflib.get_close_matches(name, names, 1):
            hint = f": did you mean `{close[0]}`?"
        raise TypeError(f"`{call}` has no option `{name}`{hint}")
    body = {**first, **{name: value for name, value in options.items() if name != "extra" and value is not None}}
    body.update(options.get("extra") or {})
    return body


def _with_tools(body: Dict[str, Any], tool: Callable[[Tool], Mapping[str, Any]], choice: Callable[[str], Any]) -> Dict[str, Any]:
    if "tools" in body:
        body["tools"] = [tool(t) for t in body["tools"]]
    if callable(body.get("tool_choice")):
        body["tool_choice"] = choice(body["tool_choice"].__name__)
    return body
