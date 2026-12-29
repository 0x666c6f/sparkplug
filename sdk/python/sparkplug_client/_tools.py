"""Functions of yours as tools of the model: how they are described to it, and how its calls are run."""
from __future__ import annotations

import asyncio
import collections.abc
import inspect
import json
import logging
import types
from dataclasses import dataclass, field
from typing import Annotated, Any, Callable, Dict, Iterable, List, Literal, Mapping, Union, get_args, get_origin, get_type_hints

log = logging.getLogger("sparkplug_client")

Tool = Union[Callable[..., Any], Mapping[str, Any]]

_SIMPLE = {str: "string", int: "integer", float: "number", bool: "boolean", type(None): "null", list: "array", dict: "object"}


def function_tool(function: Callable[..., Any]) -> Dict[str, Any]:
    """The tool a function is to a model: its name, its docstring, and its parameters as a JSON Schema.

    The types come from the annotations: `str`, `int`, `float`, `bool`, `None`, `list[...]`,
    `dict[str, ...]`, `Literal[...]`, unions of these, and `Annotated[type, "what it means"]`, whose text
    becomes the description of the parameter. A parameter with a default need not be given.
    """
    hints = get_type_hints(function, include_extras=True)
    properties, required = {}, []
    for name, parameter in inspect.signature(function).parameters.items():
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD, parameter.POSITIONAL_ONLY):
            raise TypeError(f"{function.__name__}: a model gives its arguments by name, which `{parameter}` does not take")
        try:
            properties[name] = _schema(hints.get(name, Any))
        except TypeError as e:
            raise TypeError(f"{function.__name__}: the parameter `{name}` {e}; describe the tool with a dict instead") from None
        if parameter.default is parameter.empty:
            required.append(name)
    parameters: Dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = required
    described = {"name": function.__name__, "description": inspect.getdoc(function) or "", "parameters": parameters}
    return {"type": "function", "function": described}


def _schema(hint: Any) -> Dict[str, Any]:
    origin, args = get_origin(hint), get_args(hint)
    if hint is Any:
        return {}
    if origin is Annotated:
        texts = [a for a in args[1:] if isinstance(a, str)]
        return {**_schema(args[0]), **({"description": " ".join(texts)} if texts else {})}
    if origin is Literal:
        return {"enum": list(args)}
    if origin in (Union, types.UnionType):
        return {"anyOf": [_schema(a) for a in args]}
    if origin in (list, collections.abc.Sequence, collections.abc.Iterable) and args:
        return {"type": "array", "items": _schema(args[0])}
    if origin in (dict, collections.abc.Mapping) and args and args[0] is str:
        return {"type": "object", "additionalProperties": _schema(args[1])}
    simple = origin or hint
    if simple in _SIMPLE and not args:
        return {"type": _SIMPLE[simple]}
    raise TypeError(f"is of the type {hint!r}, which has no JSON Schema here")


def tool_for_chat(tool: Tool) -> Mapping[str, Any]:
    """A tool as `/v1/chat/completions` has it: what describes the function is under `function`."""
    if callable(tool):
        return function_tool(tool)
    if "function" in tool or "name" not in tool:
        return tool
    return {"type": tool.get("type", "function"), "function": {name: value for name, value in tool.items() if name != "type"}}


def tool_for_response(tool: Tool) -> Mapping[str, Any]:
    """A tool as `/v1/responses` has it: flat."""
    if callable(tool):
        tool = function_tool(tool)
    if not isinstance(tool.get("function"), Mapping):
        return tool
    return {"type": tool.get("type", "function"), **tool["function"]}


@dataclass(frozen=True)
class ToolCall:
    """A function the model wants called."""

    id: str
    name: str
    #: The arguments as the model wrote them: JSON, if it made no mistake.
    arguments: str
    #: Whether the call is an item of `/v1/responses`, and its result is to be one too.
    is_item: bool = field(default=False, repr=False)

    def kwargs(self) -> Dict[str, Any]:
        """The arguments, parsed. A `ValueError` says what is wrong with them."""
        try:
            arguments = json.loads(self.arguments)
        except RecursionError:
            raise ValueError("the arguments are nested too deeply") from None
        if not isinstance(arguments, dict):
            raise ValueError(f"the arguments are not a JSON object: {self.arguments[:200]}")
        return arguments

    def result(self, value: Any) -> Dict[str, Any]:
        """What goes into the conversation for the model to read: `value` if it is a string, else as JSON."""
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        if self.is_item:
            return {"type": "function_call_output", "call_id": self.id, "output": text}
        return {"role": "tool", "tool_call_id": self.id, "name": self.name, "content": text}


class WithTools:
    """An answer that may call tools."""

    tool_calls: List[ToolCall]

    def _check_batch(self) -> None:
        """Check the whole choice before calling even its first tool."""
        raise NotImplementedError

    def run_tools(self, functions: Iterable[Tool]) -> List[Dict[str, Any]]:
        """Calls the functions the model asks for, one after the other, and returns their results in the
        form in which they go into the conversation.

        What goes wrong is a result as well, for the model to read and do better: a function that is not
        there, arguments that do not fit, an exception, a value that JSON does not have. That is also
        logged, as a warning. With require_complete_batch, a cut batch raises ValueError before any call.
        """
        self._check_batch()
        by_name = _by_name(functions)
        for name, function in by_name.items():
            if inspect.iscoroutinefunction(function):
                raise _for_asyncio(name)
        results = []
        for call in self.tool_calls:
            value = None
            try:
                value = by_name[call.name](**call.kwargs())
                result = call.result(value)
            except Exception as e:
                result = call.result(_failure(call, e, by_name))
            if inspect.isawaitable(value):  # So it is one after all, with a decorator around it that hides that.
                if inspect.iscoroutine(value):
                    value.close()
                raise _for_asyncio(call.name)
            results.append(result)
        return results

    async def arun_tools(self, functions: Iterable[Tool]) -> List[Dict[str, Any]]:
        """`run_tools` under asyncio: the functions may be coroutine functions, which run side by side."""
        self._check_batch()
        by_name = _by_name(functions)

        async def run(call: ToolCall) -> Dict[str, Any]:
            try:
                value = by_name[call.name](**call.kwargs())
                return call.result(await value if inspect.isawaitable(value) else value)
            except Exception as e:
                return call.result(_failure(call, e, by_name))

        return list(await asyncio.gather(*map(run, self.tool_calls)))


def _for_asyncio(name: str) -> TypeError:
    return TypeError(f"{name} is a coroutine function: run it with `await answer.arun_tools(...)`")


def _by_name(functions: Iterable[Tool]) -> Dict[str, Callable[..., Any]]:
    return {function.__name__: function for function in functions if callable(function)}


def _failure(call: ToolCall, error: Exception, functions: Mapping[str, Any]) -> str:
    log.warning("the call %s(%s) failed: %s: %s", call.name, call.arguments, type(error).__name__, error)
    if call.name not in functions:
        return f"Error: there is no function {call.name!r}; there are: {', '.join(functions)}"
    return f"Error: {type(error).__name__}: {error}"
