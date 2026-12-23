"""The part of PromQL and of YAML that the files in deploy/observability use. What these two readers do not know is an
error, so that a typing mistake is one as well. A function or an operator that a new query needs is a line here."""
import json
import re
from typing import Dict, List, NamedTuple, Optional, Tuple

# What each function takes: a range of samples, a vector of them, or a number.
FUNCTIONS = {
    "histogram_quantile": ("scalar", "vector"),
    "increase": ("range",),
    "min_over_time": ("range",),
    "rate": ("range",),
    "resets": ("range",),
    "time": (),
    "vector": ("scalar",),
}
SCALARS = {"time"}
AGGREGATIONS = {"avg", "count", "max", "min", "sum"}
# From the loosest to the tightest.
OPERATORS = [{"or"}, {"and", "unless"}, {"==", "!=", ">", "<", ">=", "<="}, {"+", "-"}, {"*", "/", "%"}]
COMPARISONS = OPERATORS[2]

TOKEN = re.compile(
    r"""\s*(?:(?P<range>\[(?:\d+[smhdwy]|\$__rate_interval|\$__range)\])
    |(?P<duration>\d+[smhdwy]\b)
    |(?P<number>\d+(?:\.\d+)?(?:e[+-]?\d+)?\b)
    |(?P<string>"(?:[^"\\]|\\.)*")
    |(?P<name>[A-Za-z_]\w*)
    |(?P<sign>=~|!~|!=|==|>=|<=|[-+*/%><={}(),]))""",
    re.X,
)


class Selector(NamedTuple):
    name: str
    matchers: List[Tuple[str, str, str]]
    function: Optional[str]  # the one it stands in, directly


class Query:
    """An expression that has been read: which series it selects, and by which labels it adds them up."""

    def __init__(self, text):
        self.text, self.at = text, 0
        self.selectors: List[Selector] = []
        # The labels that an aggregation keeps, each with what is inside of it.
        self.kept: List[Tuple[List[str], "slice"]] = []
        self.quantiles: List[slice] = []
        self.advance()
        self.kind = self.binary(0)
        if self.token[0] is not None:
            self.wrong("the end")
        if self.kind == "range":
            self.wrong("a function around the range")

    # ---- tokens

    def advance(self):
        found = TOKEN.match(self.text, self.at)
        if found:
            self.token, self.start, self.at = (found.lastgroup, found[found.lastgroup]), self.at, found.end()
        elif self.text[self.at :].strip():
            raise ValueError(f"{self.text[self.at:][:30]!r} is nothing known, in {self.text}")
        else:
            self.token = (None, None)

    def wrong(self, wanted):
        raise ValueError(f"{wanted} expected before {self.token[1]!r} in {self.text}")

    def take(self, *values, kind=None):
        """The next token, if it is one of `values` or of that kind; None and no step forward otherwise."""
        if self.token[1] in values if values else self.token[0] == kind:
            value = self.token[1]
            self.advance()
            return value
        return None

    def need(self, *values, kind=None):
        return self.take(*values, kind=kind) or self.wrong(" or ".join(values) or f"a {kind}")

    # ---- the grammar

    def binary(self, level):
        if level == len(OPERATORS):
            return self.unary()
        left = self.binary(level + 1)
        while operator := self.take(*OPERATORS[level]):
            if self.take("on", "ignoring"):
                self.labels()
                if self.take("group_left", "group_right") and self.token[1] == "(":
                    self.labels()
            right = self.binary(level + 1)
            sides = {left, right}
            if "range" in sides or level < 2 and sides != {"vector"}:
                raise ValueError(f"{operator} between {left} and {right} in {self.text}")
            if operator in COMPARISONS and sides == {"scalar"}:
                raise ValueError(f"{operator} between two numbers needs `bool` in {self.text}")
            left = "vector" if "vector" in sides else "scalar"
        return left

    def unary(self):
        self.take("-")
        if self.take("("):
            kind = self.binary(0)
            self.need(")")
            return kind
        if self.take(kind="number"):
            return "scalar"
        name = self.need(kind="name")
        if name in AGGREGATIONS:
            return self.aggregation()
        if self.token[1] == "(":
            return self.call(name)
        return self.selector(name, None)

    def labels(self):
        """`(a, b)`, or `()`."""
        self.need("(")
        found = []
        while not self.take(")"):
            found.append(self.need(kind="name"))
            if self.token[1] != ")":
                self.need(",")
        return found

    def aggregation(self):
        """`sum by (a, b) (…)`; without `by` no label is left."""
        kept = self.labels() if self.take("by") else []
        first = len(self.selectors)
        self.need("(")
        if self.binary(0) != "vector":
            self.wrong("a vector")
        self.need(")")
        self.kept.append((kept, slice(first, len(self.selectors))))
        return "vector"

    def call(self, name):
        if name not in FUNCTIONS:
            raise ValueError(f"{name} is no function that promql.py knows, in {self.text}")
        self.need("(")
        first = len(self.selectors)
        for i, wanted in enumerate(FUNCTIONS[name]):
            if i:
                self.need(",")
            given = self.selector(self.need(kind="name"), name) if wanted == "range" else self.binary(0)
            if given != wanted:
                raise ValueError(f"{name} takes a {wanted}, not a {given}, in {self.text}")
        self.need(")")
        if name == "histogram_quantile":
            self.quantiles.append(slice(first, len(self.selectors)))
        return "scalar" if name in SCALARS else "vector"

    def selector(self, name, function):
        matchers = []
        if self.take("{"):
            while not self.take("}"):
                matchers.append((self.need(kind="name"), self.need("=", "!=", "=~", "!~"), json.loads(self.need(kind="string"))))
                if self.token[1] != "}":
                    self.need(",")
        ranged = self.take(kind="range")
        if self.take("offset"):
            self.need(kind="duration")
        self.selectors.append(Selector(name, matchers, function))
        return "range" if ranged else "vector"


# ---- YAML ----------------------------------------------------------------------------------------


def yaml(text):
    """Mappings and lists by indentation; values that are plain, in double quotes, or a block after `|`."""
    lines, at = text.splitlines(), 0

    def ahead():
        """The indentation and the text of the next line that says something; -1 at the end."""
        nonlocal at
        while at < len(lines) and (not lines[at].strip() or lines[at].lstrip().startswith("#")):
            at += 1
        return (len(lines[at]) - len(lines[at].lstrip()), lines[at].strip()) if at < len(lines) else (-1, "")

    def wrong(what):
        raise ValueError(f"line {at + 1}: {what}: {lines[at] if at < len(lines) else 'the end'}")

    def scalar(value):
        if value.startswith('"'):
            return json.loads(value)
        if value[0] in "[]{}&*!|>'%@`#," or ": " in value or " #" in value or value.endswith(":"):
            wrong("no plain value")
        return value

    def block(indent):
        """The lines after `|`, as they are."""
        nonlocal at
        first, taken = at, []
        while at < len(lines) and (not lines[at].strip() or len(lines[at]) - len(lines[at].lstrip()) > indent):
            taken.append(lines[at])
            at += 1
        while taken and not taken[-1].strip():
            taken.pop()
        if not taken:
            wrong("an empty block")
        margin = len(taken[0]) - len(taken[0].lstrip())
        if any(line.strip() and line[:margin].strip() for line in taken):
            at = first
            wrong("a block whose lines do not line up")
        return "\n".join(line[margin:] for line in taken) + "\n"

    def value(indent):
        nonlocal at
        if ahead()[1].startswith("- "):
            items = []
            while ahead()[0] == indent and ahead()[1].startswith("- "):
                # What follows the dash is the first line of the item, two columns further in.
                lines[at] = lines[at].replace("- ", "  ", 1)
                items.append(value(indent + 2))
            return items
        found: Dict[str, object] = {}
        while ahead()[0] == indent:
            named = re.fullmatch(r"(\w+):(?:\s+(.*))?", ahead()[1])
            if not named or named[1] in found:
                wrong("no key, or one that is there already")
            key, rest = named.groups()
            if rest and rest != "|":
                found[key] = scalar(rest)
                at += 1
                continue
            at += 1
            if not rest and ahead()[0] <= indent:
                wrong("a key without a value")
            found[key] = block(indent) if rest else value(ahead()[0])
        if ahead()[0] > indent:
            wrong("too far to the right")
        return found

    whole = value(0)
    if ahead()[0] != -1:
        wrong("too far to the left")
    return whole
