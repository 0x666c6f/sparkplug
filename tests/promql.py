"""The part of PromQL and of YAML that the files in deploy/observability use. What these two readers do not know is an
error, so that a typing mistake is one as well. A function or an operator that a new query needs is a line here."""
import json
import re
from typing import Dict, FrozenSet, List, NamedTuple, Optional, Tuple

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
SETS, COMPARISONS = OPERATORS[0] | OPERATORS[1], OPERATORS[2]
# What every series has, for Prometheus adds it.
SCRAPED = frozenset({"instance", "job"})

# What says nothing: blanks, and a comment up to the end of its line.
BETWEEN = re.compile(r"(?:\s|#.*)*")
TOKEN = re.compile(
    r"""(?P<range>\[(?:0*[1-9]\d*[smhdwy]|\$__rate_interval|\$__range)\])
    |(?P<duration>\d+[smhdwy]\b)
    |(?P<number>\d+(?:\.\d+)?(?:e[+-]?\d+)?\b)
    |(?P<string>"(?:[^"\\]|\\.)*")
    |(?P<name>[A-Za-z_]\w*)
    |(?P<sign>=~|!~|!=|==|>=|<=|[-+*/%><={}(),])""",
    re.A | re.X,
)


class Selector(NamedTuple):
    name: str
    matchers: List[Tuple[str, str, str]]
    function: Optional[str]  # the one it stands in, directly


class Value(NamedTuple):
    """What an expression gives."""

    kind: str  # scalar, vector or range
    labels: Optional[FrozenSet[str]] = None  # what each series of it has for sure; None for all that the server gives it
    condition: bool = False  # whether it can be empty although the server has what it asks for


class Matching(NamedTuple):
    """`on (a) group_left (b)`: how the series of two vectors find each other."""

    on: bool  # or `ignoring`
    labels: FrozenSet[str]
    many: Optional[str]
    more: FrozenSet[str]


class Query:
    """An expression that has been read: which series it selects, by which labels it adds them up, and what it gives."""

    def __init__(self, text):
        self.text, self.at = text, 0
        self.selectors: List[Selector] = []
        # The labels that an aggregation keeps, each with what is inside of it.
        self.kept: List[Tuple[List[str], "slice"]] = []
        self.quantiles: List[slice] = []
        self.advance()
        self.value = self.binary(0)
        if self.token[0] is not None:
            self.wrong("the end")
        if self.value.kind == "range":
            self.wrong("a function around the range")

    # ---- tokens

    def advance(self):
        self.at = BETWEEN.match(self.text, self.at).end()
        found = TOKEN.match(self.text, self.at)
        if found:
            self.token, self.at = (found.lastgroup, found[0]), found.end()
        elif self.at < len(self.text):
            self.refuse(f"{self.text[self.at:][:30]!r} is nothing known")
        else:
            self.token = (None, None)

    def refuse(self, why):
        raise ValueError(f"{why}, in {self.text}")

    def wrong(self, wanted):
        self.refuse(f"{wanted} expected before {self.token[1]!r}")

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
            matching = self.matching()
            left = self.joined(left, operator, matching, self.binary(level + 1))
        return left

    def matching(self):
        word = self.take("on", "ignoring")
        if not word:
            return None
        labels = frozenset(self.labels())
        many = self.take("group_left", "group_right")
        more = frozenset(self.labels()) if many and self.token[1] == "(" else frozenset()
        if word == "on" and labels & more:
            self.refuse(f"{many} gives what the two sides have in common")
        return Matching(word == "on", labels, many, more)

    def joined(self, left, operator, matching, right):
        """What comes of two values."""
        kinds = {left.kind, right.kind}
        if "range" in kinds or kinds != {"vector"} and (matching or operator in SETS):
            self.refuse(f"{operator}{' with a matching' if matching else ''} between {left.kind} and {right.kind}")
        if matching and matching.many and operator in SETS:
            self.refuse(f"{matching.many} with {operator}")
        if kinds == {"scalar"}:
            if operator in COMPARISONS:
                self.refuse(f"{operator} between two numbers needs `bool`")
            return left
        if operator == "or":
            # A series of it is one of the left or one of the right.
            both = left.labels if right.labels is None else right.labels if left.labels is None else left.labels & right.labels
            return Value("vector", both, left.condition and right.condition)
        condition = operator in COMPARISONS or operator == "unless" or left.condition or right.condition
        if kinds != {"vector"}:
            return Value("vector", left.labels if left.kind == "vector" else right.labels, condition)
        labels = self.matched(left.labels, operator, matching, right.labels)
        return Value("vector", left.labels if operator in SETS else labels, condition)

    def matched(self, left, operator, matching, right):
        """The labels of what two vectors give. Prometheus takes a query whose sides never find each other, and gives
        nothing for it: here that is an error."""
        on, by, many, more = matching or Matching(False, frozenset(), None, frozenset())
        known = [side for side in (left, right) if side is not None]
        if on:
            apart = any(by - side for side in known)
        elif len(known) == 1:
            apart = SCRAPED - by - known[0]
        else:
            apart = len({side - by for side in known}) > 1
        if apart:
            self.refuse(f"the two sides of {operator} never have the same labels")
        if many:
            side = left if many == "group_left" else right
            return None if side is None else side | more
        return by if on else known[0] - by if known else None

    def unary(self):
        self.take("-")
        if self.take("("):
            value = self.binary(0)
            self.need(")")
            return value
        if self.take(kind="number"):
            return Value("scalar")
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
        inside = self.binary(0)
        if inside.kind != "vector":
            self.wrong("a vector")
        self.need(")")
        self.kept.append((kept, slice(first, len(self.selectors))))
        lost = set() if inside.labels is None else set(kept) - inside.labels
        if lost:
            self.refuse(f"what is inside has no {' and no '.join(sorted(lost))} any more")
        return Value("vector", frozenset(kept), inside.condition)

    def call(self, name):
        if name not in FUNCTIONS:
            self.refuse(f"{name} is no function that promql.py knows")
        self.need("(")
        first, given = len(self.selectors), []
        for i, wanted in enumerate(FUNCTIONS[name]):
            if i:
                self.need(",")
            given.append(self.selector(self.need(kind="name"), name) if wanted == "range" else self.binary(0))
            if given[-1].kind != wanted:
                self.refuse(f"{name} takes a {wanted}, not a {given[-1].kind}")
        self.need(")")
        if name in SCALARS:
            return Value("scalar")
        if name == "vector":
            return Value("vector", frozenset())
        labels = given[-1].labels
        if name == "histogram_quantile":
            self.quantiles.append(slice(first, len(self.selectors)))
            labels = labels and labels - {"le"}
        return Value("vector", labels, any(value.condition for value in given))

    def selector(self, name, function):
        matchers = []
        if self.take("{"):
            while not self.take("}"):
                matchers.append((self.need(kind="name"), self.need("=", "!=", "=~", "!~"), self.string()))
                if "~" in matchers[-1][1]:
                    self.regular(matchers[-1][2])
                if self.token[1] != "}":
                    self.need(",")
        ranged = self.take(kind="range")
        if self.take("offset"):
            self.need(kind="duration")
        self.selectors.append(Selector(name, matchers, function))
        return Value("range" if ranged else "vector")

    def string(self):
        """What a string says. It is one of Go, which has the escapes of JSON but for one."""
        quoted = self.need(kind="string")
        try:
            if "\\/" in re.findall(r"\\.", quoted):
                raise ValueError
            return json.loads(quoted)
        except ValueError:
            return self.refuse(f"{quoted} has an escape that is none")

    def regular(self, value):
        """Prometheus reads a regular expression with RE2, which looks neither ahead nor back."""
        try:
            re.compile(value)
        except re.error as e:
            self.refuse(f"{value!r} is no regular expression: {e}")
        if any(re.fullmatch(r"\\[1-9]|\(.*", part) for part in re.findall(r"\\.|\(\?<?[=!]", value)):
            self.refuse(f"{value!r} is no regular expression for RE2")


# ---- YAML ----------------------------------------------------------------------------------------


# Without quotes these are numbers, times, a yes or a no, or nothing.
NO_TEXT = re.compile(r"(?i)[-+.\d][-+.:_\d]*(e[-+]?\d+)?|0x[\da-f_]+|0o?[0-7_]+|[-+]?\.(inf|nan)|y|n|yes|no|on|off|true|false|null|~")


def indented(line):
    """How far. A tab is no indentation for YAML."""
    return len(line) - len(line.lstrip(" "))


def yaml(text):
    """Mappings and lists by indentation; values that are plain, in double quotes, or a block after `|`."""
    lines, at = text.splitlines(), 0

    def ahead():
        """The indentation and the text of the next line that says something; -1 at the end."""
        nonlocal at
        while at < len(lines) and (not lines[at].strip() or lines[at].lstrip().startswith("#")):
            at += 1
        if at == len(lines):
            return -1, ""
        if lines[at].lstrip(" ").startswith("\t"):
            wrong("a tab")
        return indented(lines[at]), lines[at].strip()

    def wrong(what):
        raise ValueError(f"line {at + 1}: {what}: {lines[at] if at < len(lines) else 'the end'}")

    def scalar(value):
        if value.startswith('"'):
            return json.loads(value)
        if value[0] in "[]{}&*!|>'%@`#," or re.match(r"[-?:](\s|$)", value) or ": " in value or " #" in value or value.endswith(":"):
            wrong("no plain value")
        if NO_TEXT.fullmatch(value):
            wrong("a value that others do not read as text")
        return value

    def block(indent):
        """The lines after `|`, as they are."""
        nonlocal at
        first, taken = at, []
        while at < len(lines) and (not lines[at].strip() or indented(lines[at]) > indent):
            taken.append(lines[at])
            at += 1
        while taken and not taken[-1].strip():
            taken.pop()
        if not taken:
            wrong("an empty block")
        margin = indented(next(line for line in taken if line.strip()))
        if any(line.strip() and indented(line) < margin for line in taken):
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
