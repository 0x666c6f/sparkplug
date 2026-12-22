"""Checks values against the schemas in `sdk/openapi.json`.

This is JSON Schema (draft 2020-12) as far as that file uses it. A keyword that is not known here is an
error instead of being passed over, so the file cannot demand something that nobody checks.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterator, List, Set, Tuple

Path = Tuple[Any, ...]

TYPES = ("string", "integer", "number", "boolean", "array", "object", "null")
CHECKED = {
    "$ref", "type", "const", "enum", "minLength", "maxLength", "pattern", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
    "minItems", "maxItems", "items", "required", "properties", "additionalProperties", "propertyNames", "allOf", "anyOf", "oneOf",
}
# These say nothing about whether a value fits.
ANNOTATIONS = {"description", "discriminator"}


class Result:
    """What came of checking a value."""

    def __init__(self) -> None:
        self.errors: List[str] = []
        #: The members of objects that a schema describes, by their path in the value.
        self.described: Set[Path] = set()
        #: The parts of the schemas that the value made use of, as `Schemas.cases` names them.
        self.met: Set[str] = set()

    def add(self, other: Result) -> None:
        self.errors += other.errors
        self.described |= other.described
        self.met |= other.met


def is_a(value: Any, kind: str) -> bool:
    """Whether a value is of a type. A whole number is an integer however it is written, and a boolean is no number."""
    if kind in ("integer", "number"):
        whole = isinstance(value, int) or isinstance(value, float) and value.is_integer()
        return not isinstance(value, bool) and (whole if kind == "integer" else isinstance(value, (int, float)))
    return isinstance(value, {"string": str, "boolean": bool, "array": list, "object": dict, "null": type(None)}[kind])


def same(a: Any, b: Any) -> bool:
    """Equality as JSON has it: 1 is 1.0, but not true."""
    return a == b and isinstance(a, bool) == isinstance(b, bool)


def matches(pattern: str, text: str) -> bool:
    # At the end of a text Python's `$` also matches before a line end.
    return re.search(re.sub(r"\$$", r"\\Z", pattern), text) is not None


def place(path: Path) -> str:
    return "".join(f"[{step}]" if isinstance(step, int) else f".{step}" for step in path).lstrip(".") or "the value"


def members(value: Any, path: Path = ()) -> Iterator[Path]:
    """The paths of all members of all objects in a value."""
    for step, inner in value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ():
        if isinstance(value, dict):
            yield (*path, step)
        yield from members(inner, (*path, step))


class Schemas:
    """The schemas of a document, each named by a pointer such as `#/components/schemas/Usage`."""

    def __init__(self, document: Dict[str, Any]) -> None:
        self.document = document

    def at(self, pointer: str) -> Any:
        here = self.document
        for name in pointer.split("/")[1:]:
            here = here[int(name)] if isinstance(here, list) else here[name.replace("~1", "/").replace("~0", "~")]
        return here

    def check(self, value: Any, pointer: str, closed: bool = False) -> Result:
        """Checks a value. If `closed`, nothing may be in it that the schema does not describe."""
        result = self._check(value, self.at(pointer), pointer, ())
        if closed and not result.errors:
            result.errors += [f"{place(path)} is not described" for path in members(value) if path not in result.described]
        return result

    def _check(self, value: Any, schema: Dict[str, Any], pointer: str, path: Path) -> Result:
        result = Result()

        def expect(fits: bool, otherwise: str) -> None:
            if not fits:
                shown = json.dumps(value, ensure_ascii=False)
                result.errors.append(f"{place(path)} {otherwise}: {shown[:100]}{'…' * (len(shown) > 100)}")

        def inner(value: Any, keyword: str, path: Path = path, schema: Dict[str, Any] = schema) -> Result:
            """Checks against the schema that is at a place in this one."""
            for name in keyword.split("/"):
                schema = schema[int(name)] if isinstance(schema, list) else schema[name.replace("~1", "/").replace("~0", "~")]
            return self._check(value, schema, f"{pointer}/{keyword}", path)

        if unknown := {k for k in schema if not k.startswith("x-")} - CHECKED - ANNOTATIONS:
            raise ValueError(f"{pointer} has keywords that are not checked: {', '.join(sorted(unknown))}")

        if "$ref" in schema:
            result.add(self._check(value, self.at(schema["$ref"]), schema["$ref"], path))
        if "type" in schema:
            kinds = [schema["type"]] if isinstance(schema["type"], str) else schema["type"]
            fitting = [kind for kind in kinds if is_a(value, kind)]
            if not fitting:
                expect(False, f"is not of the type {' or '.join(kinds)}")
                return result  # What else is wrong follows from this.
            if len(kinds) > 1:
                result.met.add(f"{pointer} is {fitting[0]}")
        if "const" in schema:
            expect(same(value, schema["const"]), f"is not {json.dumps(schema['const'])}")
        if "enum" in schema:
            fits = any(same(value, allowed) for allowed in schema["enum"])
            expect(fits, f"is none of {json.dumps(schema['enum'])}")
            if fits:
                result.met.add(f"{pointer} = {json.dumps(value)}")

        if isinstance(value, str):
            expect(len(value) >= schema.get("minLength", 0), "is too short")
            expect(len(value) <= schema.get("maxLength", len(value)), "is too long")
            expect("pattern" not in schema or matches(schema["pattern"], value), f"does not look like {schema.get('pattern')}")
        if is_a(value, "number"):
            expect(value >= schema.get("minimum", value), f"is less than {schema.get('minimum')}")
            expect(value <= schema.get("maximum", value), f"is more than {schema.get('maximum')}")
            expect("exclusiveMinimum" not in schema or value > schema["exclusiveMinimum"], f"is not more than {schema.get('exclusiveMinimum')}")
            expect("exclusiveMaximum" not in schema or value < schema["exclusiveMaximum"], f"is not less than {schema.get('exclusiveMaximum')}")
        if isinstance(value, list):
            expect(len(value) >= schema.get("minItems", 0), "has too few items")
            expect(len(value) <= schema.get("maxItems", len(value)), "has too many items")
            if "items" in schema:
                for i, item in enumerate(value):
                    result.add(inner(item, "items", (*path, i)))
        if isinstance(value, dict):
            for name in schema.get("required", []):
                expect(name in value, f"has no `{name}`")
            for name, member in value.items():
                at = (*path, name)
                if name in schema.get("properties", {}):
                    result.add(inner(member, f"properties/{name}", at))
                    result.met.add(f"{pointer}/properties/{name}")
                elif schema.get("additionalProperties") is True:
                    result.described.update(members(member, at))
                elif schema.get("additionalProperties") is False:
                    expect(False, f"has no `{name}` by its schema")
                    continue
                elif "additionalProperties" in schema:
                    result.add(inner(member, "additionalProperties", at))
                else:
                    continue
                result.described.add(at)
                if "propertyNames" in schema:
                    result.add(inner(name, "propertyNames", at))

        for i in range(len(schema.get("allOf", []))):
            result.add(inner(value, f"allOf/{i}"))
        for keyword in ("anyOf", "oneOf"):
            if keyword not in schema:
                continue
            results = [inner(value, f"{keyword}/{i}") for i in range(len(schema[keyword]))]
            fitting = [i for i, r in enumerate(results) if not r.errors]
            if not fitting:
                closest = min(results, key=lambda r: len(r.errors))
                expect(False, f"fits none of {len(results)} schemas ({'; '.join(closest.errors)})")
            if keyword == "oneOf":
                expect(len(fitting) < 2, f"fits {len(fitting)} schemas and not one")
            for i in fitting:
                result.add(results[i])
                result.met.add(f"{pointer}/{keyword}/{i}")
        return result

    def cases(self, *pointers: str) -> Set[str]:
        """All that `Result.met` can have for some schemas: each property, each type of several, each value of
        an `enum`, and each alternative, in them and in what they refer to."""
        found: Set[str] = set()
        seen: Set[str] = set()
        todo = list(pointers)
        while todo:
            pointer = todo.pop()
            if pointer in seen:
                continue
            seen.add(pointer)
            schema = self.at(pointer)
            if "$ref" in schema:
                todo.append(schema["$ref"])
            if isinstance(schema.get("type"), list):
                found |= {f"{pointer} is {kind}" for kind in schema["type"]}
            found |= {f"{pointer} = {json.dumps(value)}" for value in schema.get("enum", [])}
            found |= {f"{pointer}/properties/{name}" for name in schema.get("properties", {})}
            found |= {f"{pointer}/{keyword}/{i}" for keyword in ("anyOf", "oneOf") for i in range(len(schema.get(keyword, [])))}
            todo += self.within(pointer)
        return found

    def within(self, pointer: str) -> List[str]:
        """The pointers of the schemas directly in a schema."""
        schema = self.at(pointer)
        inner = [f"{pointer}/properties/{name}" for name in schema.get("properties", {})]
        inner += [f"{pointer}/{keyword}" for keyword in ("items", "additionalProperties", "propertyNames") if isinstance(schema.get(keyword), dict)]
        inner += [f"{pointer}/{keyword}/{i}" for keyword in ("allOf", "anyOf", "oneOf") for i in range(len(schema.get(keyword, [])))]
        return inner
