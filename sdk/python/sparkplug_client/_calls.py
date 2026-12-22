"""Tool calls that a model writes in tags, as Muse-Glimmer and Qwen4 do.

    <function=get_weather>         <atem:invoke name="get_weather">
    <parameter=city>               <atem:parameter name="city">Paris</atem:parameter>
    Paris                          </atem:invoke>
    </parameter>
    </function>

The model writes every value bare. What it is, the schema of the tool says: it is of the first declared type
that the text is a value of, null wherever the schema allows that, and a string if it is of none. Without a
declared type, JSON is taken for what it says. These are the rules of the server.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ._formats import dumps

#: What JSON allows around a value.
_BLANK = " \t\n\r"
_NULL = ("null", "None")
_DIGITS = re.compile(r"[+-]?[0-9]+")
_NUMBER = re.compile(r"[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?")
_NAMES = {str: "string", bool: "boolean", int: "integer", float: "number", type(None): "null", dict: "object", list: "array", tuple: "array"}
#: How far a type is looked for in a schema that refers to others.
_DEEPEST = 8


@dataclass(frozen=True)
class Tags:
    """How a format writes its calls."""

    #: What the tag that opens a call begins with, and the one that opens a parameter.
    call: str
    parameter: str
    #: What stands before the name in either, and what after it.
    name: Tuple[str, str]
    end_of_call: str
    #: What ends a value.
    end_of_value: Tuple[str, ...]
    #: The line that the opening tag of a parameter is on ends before the value.
    own_lines: bool = False
    #: Names are escaped as in XML.
    escaped: bool = False

    def opened(self, tag: str, text: str, at: int) -> Optional[Tuple[str, int]]:
        """The name in the opening tag at `at`, and where that ends. None: it is not complete."""
        before, after = self.name
        start = text.find(before, at + len(tag))
        end = text.find(after, start + len(before)) if start >= 0 else -1
        close = text.find(">", end) if end >= 0 else -1
        if close < 0:
            return None
        name = text[start + len(before) : end]
        if self.escaped:
            for escape, sign in (("&lt;", "<"), ("&gt;", ">"), ("&quot;", '"'), ("&#39;", "'"), ("&amp;", "&")):
                name = name.replace(escape, sign)
        return name, close + 1

    def value(self, text: str, at: int) -> Tuple[str, Optional[int]]:
        """The value that begins at `at`, and where its closing tag ends. None: it is broken off."""
        if self.own_lines:
            if any(tag.startswith(text[at : at + len(tag)]) and len(text) < at + len(tag) for tag in self.end_of_value):
                return "", None
            # `<parameter=p>\n</parameter>`: the end of the first line is that of the last.
            if not text.startswith(self.end_of_value, at):
                at += next((len(end) for end in ("\r\n", "\n") if text.startswith(end, at)), 0)
        ends = [(end, len(tag)) for tag in self.end_of_value if (end := text.find(tag, at)) >= 0]
        if ends:
            end, length = min(ends)
            return text[at:end], end + length
        # What could be the beginning of the closing tag is no part of the value.
        begun = [n for tag in self.end_of_value for n in range(1, len(tag)) if text.endswith(tag[:n], at)]
        return text[at : len(text) - max(begun, default=0)], None


def read_calls(text: str, tags: Tags, tools: Sequence[Mapping[str, Any]], complete: bool) -> List[List[str]]:
    """The calls in a text: the name of each, and its arguments as JSON.

    `complete`: the model has gone on to something else. A call whose values are complete is then complete,
    whether the model said so or not. One whose last value is broken off never is, and its arguments are no
    JSON: nobody shall take half a value for the whole.
    """
    calls = []
    at = text.find(tags.call)
    while at >= 0 and (opened := tags.opened(tags.call, text, at)):
        name, at = opened[0].strip(), opened[1]
        types = _Types(tools, name)
        arguments, ended = "", False
        while not ended:
            parameter, end = text.find(tags.parameter, at), text.find(tags.end_of_call, at)
            if parameter < 0 or 0 <= end < parameter:
                ended = end >= 0 or complete
                at = end + len(tags.end_of_call) if end >= 0 else len(text)
                arguments += ("}" if arguments else "{}") if ended else ""
                break
            opened = tags.opened(tags.parameter, text, parameter)
            if opened is None:
                arguments += ("}" if arguments else "{}") if complete else ""
                at = len(text)
                break
            key, at = opened
            value, after = tags.value(text, at)
            arguments += f"{', ' if arguments else '{'}{dumps(key)}: "
            if after is None:
                arguments += _begun(value, types.of(key))
                at = len(text)
                break
            arguments += _json(value, types.of(key))
            at = after
        if name:
            calls.append([name, arguments])
        at = text.find(tags.call, at)
    return calls


# -- Values -------------------------------------------------------------------------------------------


def _json(text: str, types: Sequence[str]) -> str:
    """The value a text stands for."""
    if not types:
        return text.strip(_BLANK) if _is_json(text) else dumps(text)
    if "null" in types and text.strip(_BLANK) in _NULL:
        return "null"
    return next((value for value in (_read(text, t) for t in types) if value is not None), dumps(text))


def _begun(text: str, types: Sequence[str]) -> str:
    """The beginning of a value that is broken off. There is one if it can only be a string."""
    if next((t for t in types if t != "null"), None) != "string":
        return ""
    if "null" in types and any(null.startswith(text.strip(_BLANK)) for null in _NULL):
        return ""
    return dumps(text)[:-1]


def _read(text: str, type: str) -> Optional[str]:
    """`text` as a value of a type. None: it is not one."""
    bare = text.strip(_BLANK)
    if type == "string":
        return dumps(text)
    if type == "boolean":
        return {"true": "true", "1": "true", "false": "false", "0": "false"}.get(bare.lower())
    if type == "null":
        return "null" if bare in _NULL else None
    if type in ("object", "array"):
        return bare if bare.startswith("{" if type == "object" else "[") and _is_json(bare) else None
    # As written, whatever its length; else what is a number all the same: `+5`, `007`, and `3.0` for an integer.
    if re.match("[-0-9]", bare) and _is_json(bare) and (type == "number" or not re.search("[.eE]", bare)):
        return bare
    if type == "integer" and _DIGITS.fullmatch(bare) and len(bare) < 40 and -(2**127) <= int(bare) < 2**127:
        return str(int(bare))
    number = float(bare) if _NUMBER.fullmatch(bare) else math.inf
    if not math.isfinite(number):
        return None
    if type == "number":
        return dumps(number)
    return str(int(number)) if number.is_integer() and abs(number) < 1e18 else None


def _is_json(text: str) -> bool:
    try:
        # The numbers are not looked at: Python has a limit to how long they may be.
        json.loads(text, parse_int=str, parse_float=str, parse_constant=_no_constant)
    except (ValueError, RecursionError):
        return False
    return True


def _no_constant(name: str) -> None:
    raise ValueError(f"{name} is Python's, and not JSON")


# -- Types --------------------------------------------------------------------------------------------


class _Types:
    """The types a tool declares for its parameters."""

    def __init__(self, tools: Sequence[Mapping[str, Any]], name: str) -> None:
        functions = [tool.get("function", tool) for tool in tools]
        self._schema = next((f["parameters"] for f in reversed(functions) if f.get("name") == name and "parameters" in f), None)
        # Schemas may refer to each other and to themselves as often as they like: each is read a few times at most.
        self._read: Dict[Tuple[int, int, bool], List[str]] = {}

    def of(self, parameter: str) -> List[str]:
        return self._types(_member(_member(self._schema, "properties"), parameter), _DEEPEST, False)

    def _types(self, schema: Any, deepest: int, known: bool) -> List[str]:
        """The types a schema allows, in its order. `known`: a type is known already."""
        found: List[str] = []
        if not isinstance(schema, Mapping):
            return found

        def add(types: Sequence[Any]) -> None:
            found.extend(t for i, t in enumerate(types) if t in _NAMES.values() and t not in found and t not in types[:i])

        declared = schema.get("type")
        add(declared if isinstance(declared, (list, tuple)) else [declared])
        if not known and not found:
            # A schema can say it by other means.
            values = [*(schema.get("enum") or ()), *([schema["const"]] if "const" in schema else ())]
            add([_NAMES.get(type(value)) for value in values])
            add([kind for key, kind in (("properties", "object"), ("items", "array")) if key in schema])
        if deepest > 0:
            for one in [one for key in ("anyOf", "oneOf", "allOf") for one in schema.get(key) or ()]:
                add(self._types(one, deepest - 1, known or bool(found)))
            if (one := self._referred(schema.get("$ref"))) is not None:
                key = (id(one), deepest - 1, known or bool(found))
                if key not in self._read:
                    self._read[key] = self._types(one, *key[1:])
                add(self._read[key])
        if schema.get("nullable") is True:
            add(["null"])
        return found

    def _referred(self, path: Any) -> Any:
        """The schema at `#/$defs/Name`, as the generators of schemas write it."""
        if not isinstance(path, str) or not path.startswith("#/"):
            return None
        at = self._schema
        for name in path[2:].split("/"):
            at = _member(at, name)
        return at


def _member(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, Mapping) else None
