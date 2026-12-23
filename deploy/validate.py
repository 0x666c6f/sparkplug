"""Checks the files of deploy/: each by itself, one against the other and, in a checkout, against the source of sparkplug.

    python3 -B deploy/validate.py

It needs Python 3.9 and nothing else. It builds nothing, starts no server and writes nothing in here. What only another
program can judge (bash, systemd-analyze, promtool) is skipped where that is missing, and so is TOML before Python 3.11.
The promtool is the one on the path, or the one that PROMTOOL names.
The exit code is 0 if nothing is wrong and 1 if something is.

Without ../crates, in a copy of this directory alone, nobody can tell whether a flag, a series or an endpoint exists. The
tests of the repository look closer at the same files: python3 -B -m unittest discover -s tests.
"""
import ast
import functools
import ipaddress
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
import warnings
from pathlib import Path
from typing import NamedTuple, Optional

HERE = Path(__file__).resolve().parent
CRATES = HERE.parent / "crates"

BOARD = "observability/grafana/sparkplug.json"
RULES = "observability/prometheus/sparkplug.rules.yml"
README = "observability/README.md"
UNIT = "systemd/sparkplug.service"
ENV = "systemd/sparkplug.env.example"
TOML = "systemd/sparkplug.toml.example"
PROBE = "systemd/sparkplug-wait-ready"
SOAK = "soak/soak.py"

# Flags of other programs that these files name. Any other flag is one of sparkplug, or of the script that declares it.
OTHERS = """--example --features --index-mib --release --sections --test  --no-ignore-eos
--globoff --max-filesize --max-time --noproxy --silent --write-out  --no-pager --property --quiet --signal --unit --user""".split()

# A server that is told to stop takes this much longer than its grace, at most (the comment at TimeoutStopSec).
AFTER_THE_GRACE = 40


class Skip(Exception):
    """This cannot be checked here."""


def read(name):
    return (HERE / name).read_text(encoding="utf-8")


def files():
    """All files, by their path from here."""
    return {path.relative_to(HERE).as_posix(): path for path in sorted(HERE.rglob("*")) if path.is_file()}


def texts():
    """Those that say something about sparkplug: all but this one."""
    return {name: path.read_text(encoding="utf-8", errors="replace") for name, path in files().items() if path != Path(__file__).resolve()}


def scripts(*programs):
    """The files that say in their first line that one of these programs runs them."""
    first = re.compile(rf"#!.*\b(?:{'|'.join(programs)})\b")
    return [name for name, text in texts().items() if first.match(text)]


# ---- what the source says ------------------------------------------------------------------------

TESTS = re.compile(r"^( *)#\[cfg\(test\)\]\n(?: *#\[.*\]\n)*\1(?:pub(?:\(\w+\))? )?mod \w+ \{\n(?:.*\n)*?\1\}$", re.M)


@functools.lru_cache(maxsize=None)
def source():
    """The Rust source without its tests: path from crates/ to text. Nothing without a checkout."""
    if not CRATES.is_dir():
        return {}
    paths = [path.relative_to(CRATES) for path in sorted(CRATES.glob("*/src/**/*.rs"))]
    kept = [path for path in paths if "tests" not in (path.stem, *path.parts)]
    return there({path.as_posix(): TESTS.sub("", (CRATES / path).read_text(encoding="utf-8")) for path in kept}, "source")


def there(found, what):
    """What was found in the source. If that is nothing, it is written in a way that this script does not know."""
    if not found:
        raise ValueError(f"crates/ has no {what} that this script can find: look for how they are written now")
    return found


def kebab(name):
    return re.sub(r"(?<!^)(?=[A-Z])", "-", name).lower()


class Argument(NamedTuple):
    """An argument of a command, as `#[arg(…)]` declares it."""

    flag: Optional[str]  # none if it goes by its position
    key: str  # in the configuration file
    variable: Optional[str]
    kind: str
    default: Optional[str]
    size: bool  # `4GiB`
    least: int
    most: float


@functools.lru_cache(maxsize=None)
def arguments(struct):
    """Those that a struct of the command line has, with those that it takes in from others."""
    at = re.compile(rf"^pub struct {struct} \{{\n(.*?)^\}}", re.M | re.S)
    # The command line itself comes first: another crate may have a struct of the same name.
    ordered = sorted(source(), key=lambda path: not path.startswith("sparkplug-cli/"))
    body = there(next((found[1] for path in ordered if (found := at.search(source()[path]))), None), f"struct {struct}")
    declared = []
    for attribute, field, kind in re.findall(r"#\[arg\((.*?)\)\]\s*pub (\w+): ([^\n]+),\n", body, re.S):
        long = re.search(r'\blong\b(?: = "([\w-]+)")?', attribute)
        name = long and (long[1] or field.replace("_", "-"))
        variable = re.search(r'\benv = "(\w+)"', attribute)
        default = re.search(r'\bdefault_value(?:_t)? = ("[^"]*"|[\w.:-]+)', attribute)
        # One whose ends are constants is not read: then only the server knows them.
        between = re.search(r"\brange\((\d*)\.\.(?:=(\d+))?\)", attribute)
        declared.append(
            Argument(
                name and f"--{name}",
                (name or field).replace("-", "_"),
                variable and variable[1],
                kind,
                default and default[1].strip('"').replace("_", ""),
                "parse_size" in attribute,
                int(between and between[1] or 0),
                int(between[2]) if between and between[2] else float("inf"),
            )
        )
    others = re.findall(r"#\[command\(flatten\)\]\s*pub \w+: (?:\w+::)*(\w+),", body)
    return declared + [argument for other in others for argument in arguments(other)]


@functools.lru_cache(maxsize=None)
def commands():
    """The commands of sparkplug, each with its own arguments and those of all."""
    listed = re.search(r"^pub enum Command \{\n(.*?)^\}", source().get("sparkplug-cli/src/cli/mod.rs", ""), re.M | re.S)
    found = re.findall(r"^    (\w+)\((\w+)\),$", there(listed, "list of commands")[1], re.M)
    return {kebab(name): arguments(struct) + arguments("Cli") for name, struct in there(found, "command")}


@functools.lru_cache(maxsize=None)
def choices(kind):
    """What a flag takes that has a fixed list of values; None for any other type."""
    at = re.compile(rf"^#\[derive\([^\]]*\bValueEnum\b[^\]]*\)\]\n(?:#\[.*\]\n)*pub enum {re.escape(kind)} \{{\n(.*?)^\}}", re.M | re.S)
    listed = next((found[1] for text in source().values() if (found := at.search(text))), None)
    if listed is None:
        return None
    return [kebab(name) for name in re.findall(r"^    ([A-Z]\w*),", listed, re.M)] + re.findall(r'\b(?:name|alias) = "([^"]+)"', listed)


def misfit(argument, value):
    """What is wrong with this value; None if nothing is, or if only the server could tell."""
    if argument.kind.startswith("Vec<") and "," in value:
        return next(filter(None, (misfit(argument, one) for one in value.split(","))), None)
    kind = re.sub(r"^(?:Option|Vec)<(.*)>$", r"\1", argument.kind)
    if kind == "bool":
        return None if value.lower() in "1 0 true false t f yes no y n on off".split() else "is neither on nor off"
    if argument.size:
        return None if re.fullmatch(r"\d+ ?([KMG]iB)?", value) else "is no size: a number of bytes, or of KiB, MiB or GiB"
    if re.fullmatch(r"u\d+|usize", kind):
        if not re.fullmatch(r"\d+", value):
            return "is no whole number"
        return None if argument.least <= int(value) <= argument.most else f"is not between {argument.least} and {argument.most}"
    if kind == "f32":
        return None if re.fullmatch(r"\d+(\.\d+)?", value) else "is no number"
    allowed = choices(kind)
    return f"is none of {', '.join(allowed)}" if allowed and value not in allowed else None


@functools.lru_cache(maxsize=None)
def series():
    """The series on /metrics, without `sparkplug_`: name to counter, gauge or histogram."""
    call = r'\b(series|counter|gauge|histogram|histogram_header|set_gauge|drafts)\(\s*(?:out,\s*)?"([a-z]\w*)",(?:\s*"(\w+)",)?'
    kinds = {"drafts": "counter", "set_gauge": "gauge", "histogram_header": "histogram"}
    found = {}
    for path, text in source().items():
        if path.startswith("sparkplug-live/"):
            continue  # no command starts it
        for function, name, kind in re.findall(call, text):
            found[name] = kind if function == "series" else kinds.get(function, function)
        for name in re.findall(r'let name = "(\w+)";\s*histogram_header\(out, name,', text):
            found[name] = "histogram"
        # Tables of (name, help, value) whose names get a prefix when they are written.
        for prefix in re.findall(r"# TYPE sparkplug_(\w+_)\{name\}|let name = format!\(\"sparkplug_(\w+_)\{name\}\"\)", text):
            for kind, table in re.findall(r"let (gauge|counter)s = \[(.*?)\n        \];", text, re.S):
                found.update({"".join(prefix) + name: kind for name in re.findall(r'^\s*\(?\s*"([a-z]\w*)",', table, re.M)})
    return there(found, "series")


def kind_of(name):
    """`counter` for what only grows, the parts of a histogram among it; `gauge`; `histogram` for one that is only there as
    its parts; None for a series that no server has. `name` stands without its `sparkplug_`."""
    base, _, part = name.rpartition("_")
    if part in ("bucket", "count", "sum") and series().get(base) == "histogram":
        return "counter"
    return series().get(name)


@functools.lru_cache(maxsize=None)
def endpoints():
    """The routes of the server."""
    found = [re.findall(r'\.route\("(/[^"]*)"', text) for path, text in source().items() if path.startswith("sparkplug-server/")]
    return there({route for routes in found for route in routes}, "route")


@functools.lru_cache(maxsize=None)
def labels():
    """The labels that a series can have: those the source writes, and those that Prometheus adds."""
    return {"instance", "job", "le", *there(re.findall(r'(\w+)=\\"', "\n".join(source().values())), "label")}


@functools.lru_cache(maxsize=None)
def written(value):
    """Whether the source has this text, which is a value of a label."""
    quoted = re.compile(rf'"{re.escape(value)}\\?"')
    return any(quoted.search(text) for text in source().values())


# ---- PromQL and YAML -------------------------------------------------------------------------------

TOKEN = re.compile(
    r"""\s*(?:(?P<string>"(?:[^"\\]|\\.)*") | (?P<range>\[(?:\d+[smhdwy]|\$__\w+)(?::\w*)?\]) | (?P<number>\d[\w.]*(?:(?<=e)[+-]\d+)?)
    | (?P<name>[A-Za-z_][\w:]*) | (?P<sign>=~|!~|!=|==|>=|<=|[-+*/%^<>=(){},]))""",
    re.X,
)
OF_COUNTERS = {"increase", "irate", "rate", "resets"}
OF_RANGES = OF_COUNTERS | set(
    """absent_over_time avg_over_time changes count_over_time delta deriv idelta last_over_time max_over_time min_over_time
    predict_linear present_over_time quantile_over_time stddev_over_time sum_over_time""".split()
)
FUNCTIONS = OF_RANGES | set(
    """abs absent ceil clamp clamp_max clamp_min exp floor histogram_quantile label_join label_replace ln log10 log2 round
    scalar sgn sort sort_desc sqrt time timestamp vector""".split()
)
AGGREGATIONS = set("avg bottomk count count_values group max min quantile stddev stdvar sum topk".split())
BEFORE_LABELS = {"by", "without", "on", "ignoring", "group_left", "group_right"}
WORDS = BEFORE_LABELS | {"and", "or", "unless", "offset", "bool"}


def tokens(text):
    found, at = [], 0
    while text[at:].strip():
        token = TOKEN.match(text, at)
        if not token:
            raise ValueError(f"{text[at:].strip()[:30]!r} is no PromQL")
        found.append((token.lastgroup, token[token.lastgroup]))
        at = token.end()
    return [*found, (None, "the end")]


def promql(text):
    """What is wrong with an expression: signs that do not match, functions of the wrong thing and, with the source, names,
    labels and values that no server has. It is no parser of all PromQL: promtool is."""
    try:
        said = tokens(text)
    except ValueError as e:
        return [str(e)]
    wrong, open_, i = [], [], 0  # open_: each bracket with the word in front of it
    while i < len(said) - 1:
        (kind, value), after = said[i], said[i + 1][1]
        i += 1
        if value in ("(", "{"):
            open_.append((value, said[i - 2][1] if i > 1 else ""))
        elif value in (")", "}"):
            if not open_ or open_.pop()[0] != {")": "(", "}": "{"}[value]:
                return [*wrong, f"a {value} that nothing has opened"]
        elif kind != "name":
            continue
        elif value in BEFORE_LABELS:
            if after == "(":
                end = next((n for n in range(i, len(said)) if said[n][1] == ")"), len(said) - 1)
                named = [name for of, name in said[i + 1 : end] if of == "name"]
                wrong += [f"no series has a label {name}" for name in named if source() and name not in labels()]
                if ("(", "histogram_quantile") in open_ and value in ("by", "without") and (value == "by") != ("le" in named):
                    wrong.append(f"histogram_quantile() needs the label le, and {value} ({', '.join(named)}) takes it away")
                i = end + 1
        elif value in WORDS:
            continue
        elif after == "(" or value in AGGREGATIONS:
            if value not in FUNCTIONS | AGGREGATIONS:
                wrong.append(f"{value}() is no function of PromQL")
        else:
            i = selector(value, [word for bracket, word in open_ if bracket == "("], said, i, wrong)
    if open_:
        wrong.append(f"a {open_[-1][0]} that nothing closes")
    return wrong


def selector(name, within, said, i, wrong):
    """Looks at `name{label="value"}[5m]`, which stands within these functions, the last of them around it; returns where it
    ends."""
    around = within[-1] if within else ""
    if said[i][1] == "{":
        i += 1
        while said[i][1] != "}":
            (kind, label), (_, operator), (quoted, value) = (said + [(None, "")] * 3)[i : i + 3]
            if kind != "name" or operator not in ("=", "!=", "=~", "!~") or quoted != "string" or said[i + 3][1] not in (",", "}"):
                wrong.append(f"{name}{{…}}: label=\"value\" expected at {label}")
                return i
            i += 4 if said[i + 3][1] == "," else 3
            if source() and label not in labels():
                wrong.append(f"{name}: no series has a label {label}")
            for one in value[1:-1].split("|") if "~" in operator else [value[1:-1]]:
                if source() and label not in ("instance", "job") and not re.fullmatch(r"\$.*|\d+", one) and not written(one):
                    wrong.append(f"{name}: {label} is never {one}")
        i += 1
    ranged = said[i][0] == "range"
    if ranged != (around in OF_RANGES):
        wrong.append(f"{around}({name}) needs a range such as [5m]" if not ranged else f"{name}: a range is for rate() and the like")
    if "histogram_quantile" in within and not name.endswith("_bucket"):
        wrong.append(f"histogram_quantile() is taken of buckets, not of {name}")
    if name != "up" and not name.startswith("sparkplug_"):
        wrong.append(f"{name} is no series of sparkplug")
    elif name != "up" and source():
        there_is = kind_of(name[len("sparkplug_") :])
        if there_is is None:
            wrong.append(f"no server has {name}")
        elif there_is == "histogram":
            wrong.append(f"{name} is there as _bucket, _sum and _count")
        elif around in OF_COUNTERS and there_is != "counter":
            wrong.append(f"{around}() of {name}, which is a {there_is}")
    return i + ranged


class Yaml:
    """The part of YAML that a file of rules needs: mappings and lists by indentation, and values that are plain, quoted or a
    block after `|`. Anything else is an error, so that a typing mistake is one as well."""

    def __init__(self, text):
        self.lines, self.at = text.splitlines(), 0
        self.all = self.node()
        if self.ahead()[0] >= 0:
            self.wrong("this is not where it belongs")

    def wrong(self, what):
        raise ValueError(f"line {self.at + 1}: {what}")

    def ahead(self):
        """The indentation of the next line that says something, and what it says; -1 at the end."""
        while self.at < len(self.lines) and re.match(r"\s*(#|$)", self.lines[self.at]):
            self.at += 1
        if self.at == len(self.lines):
            return -1, ""
        line = self.lines[self.at]
        return len(line) - len(line.lstrip(" ")), line.strip()

    def node(self):
        indent, text = self.ahead()
        return self.list(indent) if text.startswith("- ") else self.mapping(indent)

    def list(self, indent):
        found = []
        while (ahead := self.ahead())[0] == indent and ahead[1].startswith("- "):
            # An item begins behind its dash, as if it had none.
            self.lines[self.at] = self.lines[self.at].replace("- ", "  ", 1)
            found.append(self.mapping(self.ahead()[0]))
        return found

    def mapping(self, indent):
        found = {}
        while (ahead := self.ahead())[0] == indent and not ahead[1].startswith("- "):
            entry = re.fullmatch(r"([A-Za-z_][\w.-]*):(?: +(.*))?", ahead[1])
            if not entry or entry[1] in found:
                self.wrong(f"{entry[1]} stands there twice" if entry else "KEY: VALUE expected")
            value = entry[2]
            if value == "|":
                self.at += 1
                value = self.block(indent)
            elif value:
                value = self.scalar(value)
                self.at += 1
            else:
                self.at += 1
                value = self.node() if self.ahead()[0] > indent else self.wrong(f"{entry[1]} has no value")
            found[entry[1]] = value
        return found

    def block(self, indent):
        first = self.at
        while self.at < len(self.lines) and re.match(rf" {{{indent + 1}}}|\s*$", self.lines[self.at]):
            self.at += 1
        return "\n".join(line.strip() for line in self.lines[first : self.at]).strip() or self.wrong("nothing after the |")

    def scalar(self, value):
        if value[0] == '"':
            return json.loads(value)
        if value[0] in "'[]{}&*!|>%@`#," or ": " in value or " #" in value or value[-1] == ":":
            self.wrong("a value like this one needs double quotes")
        return value


# ---- the checks --------------------------------------------------------------------------------------

CHECKS = []


def check(name):
    """The function takes something to call with whatever is wrong, and returns what was looked at."""

    def add(function):
        CHECKS.append((name, function))
        return function

    return add


@check("files")
def the_files(wrong):
    for name, path in files().items():
        if "__pycache__" in name or re.search(r"\.(pyc|orig|rej|swp)$|~$", name):
            wrong(f"{name} does not belong here")
            continue
        try:
            text = path.read_bytes().decode("utf-8")  # with its line ends as they are
        except UnicodeDecodeError as e:
            wrong(f"{name} is no text in UTF-8: {e}")
            continue
        if "\r" in text or not text.endswith("\n") or re.search(r"[ \t]$", text, re.M):
            wrong(f"{name} has a carriage return, blanks at the end of a line, or no end of line at its end")
        if text.startswith("#!") != os.access(path, os.X_OK):
            wrong(f"{name}: a file is executable if and only if its first line says what runs it")
    return f"{len(files())} in UTF-8; the scripts are executable, and nothing else is"


PERSONAL = {
    "a home directory": re.compile(r"/(?:home|Users)/[\w.-]+|\b[A-Z]:\\+Users\\+\w+"),
    "a name of a private network": re.compile(r"\b[\w-]+\.(?:ts\.net|lan|home\.arpa)\b"),
    "a mail address": re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}\b"),
}
ADDRESS = re.compile(r"(?<![\w.])\d{1,3}(?:\.\d{1,3}){3}(?!\w|\.\d)|(?<![\w.:])[0-9a-fA-F:]*:[0-9a-fA-F:]*:[0-9a-fA-F:.]*(?![\w:])")
# For examples (RFC 5737, RFC 3849). Beside them there is this machine, and all of its addresses.
EXAMPLES = [ipaddress.ip_network(net) for net in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24", "2001:db8::/32")]


@check("nothing personal")
def nothing_personal(wrong):
    """It says where, and not what it found: the log of a CI run is public too."""
    addresses = set()
    for name, path in files().items():
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            for what, pattern in PERSONAL.items():
                if pattern.search(line):
                    wrong(f"{name}:{number} has {what}")
            for found in ADDRESS.findall(line):
                try:
                    address = ipaddress.ip_address(found)
                except ValueError:  # a version, or a time of day
                    continue
                addresses.add(found)
                if not (address.is_loopback or address.is_unspecified or any(address in net for net in EXAMPLES)):
                    wrong(f"{name}:{number} has the address of some machine")
    return f"no home directory, no mail address, no private network; the addresses are {', '.join(sorted(addresses))}"


@check("python")
def python(wrong):
    names = [name for name in files() if name.endswith(".py") or name in scripts("python3?")]
    for name in names:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")  # an escape that is none, for example
                # As py_compile does it, but nothing is written; then by the grammar of the oldest Python they are for, but
                # for what 3.12 has allowed within an f-string.
                compile(read(name), name, "exec", dont_inherit=True)
                ast.parse(read(name), name, feature_version=(3, 9))
        except (SyntaxError, ValueError, Warning) as e:
            wrong(f"{name}: {e}")
    return f"{', '.join(names)} compile"


@check("bash")
def bash(wrong):
    names = [name for name in files() if name.endswith(".sh") or name in scripts("bash", "sh")]
    for name in names:
        first = next((line for line in read(name).splitlines() if line.strip() and not line.lstrip().startswith("#")), "")
        if first != "set -euo pipefail":
            wrong(f"{name} begins with {first!r}, not with set -euo pipefail")
        if shutil.which("bash"):
            done = subprocess.run(["bash", "-n", str(HERE / name)], stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, encoding="utf-8", errors="replace")
            if done.returncode != 0 or done.stderr:
                wrong(f"bash -n {name}: {done.stderr.strip()}")
    return f"{', '.join(names)} begin with set -euo pipefail, " + ("and bash can read them" if shutil.which("bash") else "but there is no bash to read them")


def once(pairs):
    """A JSON object in which no key stands twice."""
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError(f"a key stands twice in an object with {', '.join(key for key, _ in pairs)}")
    return found


def no_number(name):
    raise ValueError(f"{name} is no JSON")


def load(name):
    return json.loads(read(name), object_pairs_hook=once, parse_constant=no_number)


@check("json")
def all_json(wrong):
    names = [name for name in files() if name.endswith(".json")]
    for name in names:
        try:
            load(name)
        except ValueError as e:
            wrong(f"{name}: {e}")
    return f"{', '.join(names)}"


@check("dashboard")
def dashboard(wrong):
    board = load(BOARD)
    panels = [*board["panels"], *(inner for panel in board["panels"] for inner in panel.get("panels", []))]
    ids = [panel["id"] for panel in panels]
    for twice in sorted({i for i in ids if ids.count(i) > 1}):
        wrong(f"two panels have the id {twice}")
    declared = {variable["name"] for variable in board["templating"]["list"]}
    for name in set(re.findall(r"\$\{?([A-Za-z]\w*)", json.dumps(board))) - declared:
        wrong(f"it uses the variable {name} and does not declare it")
    asked = [(f"marks {mark['name']!r}", mark) for mark in board["annotations"]["list"] if "expr" in mark]
    for panel in panels:
        place = f"panel {panel['id']} {panel.get('title')!r}"
        if not panel.get("title") or panel["type"] != "row" and not panel.get("targets"):
            wrong(f"{place} has no title or no query")
        asked += [(f"{place}, query {target['refId']}", target) for target in panel.get("targets", [])]
    for place, query in asked:
        if query["datasource"].get("uid") != "${datasource}":
            wrong(f"{place} does not ask the data source that was chosen")
        for what in promql(query["expr"]):
            wrong(f"{place}: {what}: {query['expr']}")
    return f"{len(panels)} panels and rows, {len(asked)} queries"


SEVERITIES = ("critical", "warning", "info")


@check("alert rules")
def alert_rules(wrong):
    groups = Yaml(read(RULES)).all["groups"]
    rules = [rule for group in groups for rule in group["rules"]]
    if len({group["name"] for group in groups}) != len(groups):
        wrong("two groups have the same name")
    seen = set()
    for rule in rules:
        name = rule.get("alert") or rule.get("record")
        if not name or name in seen:
            wrong(f"{rule.get('expr')!r}: a rule without a name" if not name else f"{name}: a second rule of that name")
            continue
        seen.add(name)
        if unknown := set(rule) - {"alert", "record", "expr", "for", "keep_firing_for", "labels", "annotations"}:
            wrong(f"{name}: Prometheus knows no {', '.join(sorted(unknown))}")
        if not rule.get("expr"):
            wrong(f"{name} has no expr")
        for what in promql(rule.get("expr", "")):
            wrong(f"{name}: {what}")
        if "record" in rule:
            continue
        if not re.fullmatch(r"(\d+[smhdwy])+", rule.get("for", "0s")):
            wrong(f"{name}: for: {rule['for']} is no duration")
        severity = rule.get("labels", {}).get("severity")
        if severity not in SEVERITIES:
            wrong(f"{name}: the severity is {severity}, and has to be one of {', '.join(SEVERITIES)}")
        for key in ("summary", "description"):
            said = rule.get("annotations", {}).get(key) or ""
            if not said.strip():
                wrong(f"{name} has no {key}")
            for inside in re.findall(r"\{\{(.*?)\}\}", said) + re.findall(r"\{\{(?!.*\}\})(.*)", said):
                label = re.fullmatch(r" \$(?:labels\.(\w+)|value(?: \| humanize\w*)?) ", inside)
                if not label or label[1] and source() and label[1] not in labels():
                    wrong(f"{name}: {key}: {{{{{inside}}}}} is nothing that an alert has")
    listed = re.findall(r"^\| `(\w+)` \| (\w+) \| \S", read(README), re.M)
    alerts = [(rule["alert"], rule.get("labels", {}).get("severity")) for rule in rules if "alert" in rule]
    for name, severity in sorted(set(listed) ^ set(alerts), key=str):
        wrong(f"{name}, {severity}: " + (f"{README} has no row for it" if (name, severity) in alerts else f"{README} has a row for what is not there"))
    return f"{len(rules)} rules, each with its severity, its texts and its row in {README}"


@check("promtool")
def promtool(wrong):
    named = os.environ.get("PROMTOOL")
    tool = shutil.which(named or "promtool")
    if not tool:
        if named:  # whoever names one wants it asked
            raise ValueError(f"PROMTOOL={named} is no program")
        raise Skip("there is none on the path, and PROMTOOL names none. It knows all of PromQL; `promtool check rules` is what a server does with the rules")
    done = subprocess.run([tool, "check", "rules", str(HERE / RULES)], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8")
    if done.returncode != 0:
        wrong(done.stdout.strip())
    return "it takes the rules"


@check("links")
def links(wrong):
    found = re.findall(r"\]\((?!\w+:)([^)#\s]*)(?:#([^)\s]+))?\)", read(README))
    beside = HERE / README
    for target, anchor in found:
        path = (beside.parent / target) if target else beside
        if HERE not in path.resolve().parents and not source():
            continue  # not in a copy of this directory alone
        if not path.exists():
            wrong(f"{README}: there is no {target}")
        elif anchor:
            headings = re.findall(r"^#+ (.*)$", path.read_text(encoding="utf-8"), re.M)
            if anchor not in [re.sub(r"[^\w -]", "", heading).strip().lower().replace(" ", "-") for heading in headings]:
                wrong(f"{README}: {target or 'it'} has no heading #{anchor}")
    return f"{len(found)} in {README}"


def of_serve():
    return {argument.variable: argument for argument in commands()["serve"] if argument.variable}


@check("config file")
def config_file(wrong):
    try:
        import tomllib
    except ImportError:
        raise Skip("Python can read TOML from 3.11 on") from None
    tomllib.loads(read(TOML))
    # The lines that only wait for their # to go have to be right as well.
    tables = tomllib.loads(re.sub(r"^#(\w+ = )", r"\1", read(TOML), flags=re.M))
    if not source():
        return f"{TOML} can be read"
    # `doctor` reads the table of `serve`. What all commands have may also stand above the tables.
    takes = {name: found for name, found in commands().items() if name != "doctor"}
    above = {key: value for key, value in tables.items() if not isinstance(value, dict)}
    asked = [("the top", above, arguments("Cli"))]
    for table in tables.keys() - above.keys():
        if table in takes:
            asked.append((f"[{table}]", tables[table], takes[table]))
        else:
            wrong(f"[{table}]: no command has this name, or it has no table")
    for place, given, known in asked:
        by_key = {argument.key: argument for argument in known if argument.key != "config"}
        for key, value in given.items():
            if key not in by_key:
                wrong(f"{key} in {place}: there is no such flag")
            elif isinstance(value, list) and not by_key[key].kind.startswith("Vec<"):
                wrong(f"{key} in {place} takes one value, not a list")
            else:
                for one in value if isinstance(value, list) else [value]:
                    if what := misfit(by_key[key], str(one)):
                        wrong(f"{key} = {one} in {place} {what}")
    return f"{sum(len(given) for _, given, _ in asked)} keys of {TOML}, those behind a # among them, are flags of their command"


def settings(name):
    """The variables that a file of `KEY=VALUE` lines sets, and those that wait for their # to go."""
    return re.findall(r"^#?(?:Environment=)?(SPARKPLUG_\w+)=(.*)$", read(name), re.M)


@check("variables")
def variables(wrong):
    for name in (ENV, UNIT):
        found = settings(name)
        for variable in sorted({key for key, _ in found if [key for key, _ in found].count(key) > 1}):
            wrong(f"{name} sets {variable} twice")
        for variable, value in found:
            if value != value.strip() or " #" in value or " " in value and not re.fullmatch(r'"[^"]*"', value):
                wrong(f"{name}: {variable}: systemd takes the line as it is, a comment and blanks among it")
            if not source() or variable == "SPARKPLUG_EXTRA_ARGS":  # that one is for the unit's ExecStart=
                continue
            if variable not in of_serve():
                wrong(f"{name}: {variable}: no flag of serve has this variable")
            elif value and (what := misfit(of_serve()[variable], value.strip('"'))):
                wrong(f"{name}: {variable}={value} {what}")
    env, unit = dict(settings(ENV)), dict(settings(UNIT))
    # What the unit has for the case that the file says nothing is what the example says, and what the other files expect.
    for variable in sorted(set(env) & set(unit) - {"SPARKPLUG_EXTRA_ARGS"}):
        if env[variable] != unit[variable]:
            wrong(f"{variable} is {unit[variable]} in the unit and {env[variable]} in the example")
    port = env.get("SPARKPLUG_PORT")
    if f"${{SPARKPLUG_PORT:-{port}}}" not in read(PROBE) or f'"127.0.0.1:{port}"' not in read(README):
        wrong(f"{PROBE} and {README} do not both look for the server at port {port}, where {ENV} has it")
    if source() and of_serve()["SPARKPLUG_PORT"].default != port:
        wrong(f"serve listens at {of_serve()['SPARKPLUG_PORT'].default} if nobody says anything, and not at {port}")
    return f"{len(env)} in {ENV}, {len(unit)} in {UNIT}" + (", each of a flag of serve that takes the value" if source() else "")


@check("unit")
def the_unit(wrong):
    text = read(UNIT)
    says = {}
    for line in text.splitlines():
        if line and line[0] not in "#;[":
            key, equals, value = line.partition("=")
            if not equals:
                wrong(f"no KEY=VALUE: {line}")
            says.setdefault(key, []).append(value)
    start, stop = (int(says[key][0]) for key in ("TimeoutStartSec", "TimeoutStopSec"))
    grace = int(dict(settings(ENV))["SPARKPLUG_SHUTDOWN_GRACE"])
    if stop < grace + AFTER_THE_GRACE:
        wrong(f"TimeoutStopSec={stop} kills a server that drains: the grace of {grace} s and {AFTER_THE_GRACE} s are {grace + AFTER_THE_GRACE}")
    probe = re.fullmatch(r"\S+/sparkplug-wait-ready (\d+)", says["ExecStartPost"][0])
    if not probe or int(probe[1]) >= start:
        wrong(f"ExecStartPost={says['ExecStartPost'][0]} has to end before TimeoutStartSec={start}, or nobody hears why")
    if source() and says["ExecStart"][0].split()[1] not in commands():
        wrong(f"ExecStart={says['ExecStart'][0]}: sparkplug has no such command")
    return f"a stop may take {stop} s for a grace of {grace} s; the probe gives up before the {start} s of a start are over"


@check("systemd-analyze")
def systemd_analyze(wrong):
    if not shutil.which("systemd-analyze"):
        raise Skip("there is none on the path")

    def verify(name, text):
        """What it says about this unit. It reads those of the machine as well, which are not our concern."""
        file = Path(directory, name)
        file.write_text(re.sub(r"(?<=[=+])/\S+/(?=sparkplug)", f"{directory}/", text), encoding="utf-8")
        done = subprocess.run(["systemd-analyze", "verify", str(file)], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
        return [line for line in done.stdout.splitlines() if name in line]

    with tempfile.TemporaryDirectory(prefix="sparkplug-validate-") as directory:
        for program in ("sparkplug", "sparkplug-wait-ready"):
            Path(directory, program).symlink_to(shutil.which("true"))
        if not verify("mistake.service", read(UNIT).replace("\nRestart=", "\nRestrat=")):
            raise Skip("it says nothing here, not even about a mistake")
        for line in verify("as-it-is.service", read(UNIT)):
            wrong(line.replace(f"{directory}/", ""))
    return "it knows every word of the unit"


@check("names")
def names(wrong):
    """What the files name in passing: comments, texts for people, what the scripts ask a server."""
    if not source():
        raise Skip("there is no ../crates to look for flags, series and endpoints in")
    known = {argument.flag for found in commands().values() for argument in found} | {"--help", "--version", *OTHERS}
    asks = re.compile(r"/(?:v\d+/[a-z_]+(?:/[a-z_]+)*|healthz?|livez?|readyz?|metrics|selfcheck|(?:de)?tokenize|openapi\.json)\b")
    seen = {"flag": set(), "series": set(), "endpoint": set()}
    for name, text in texts().items():
        own = set(re.findall(r'add_argument\("(--[\w-]+)"', text))
        flags = set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", text)) - own
        named = set(re.findall(r"\bsparkplug_([a-z]\w*)", text))
        if name == SOAK:  # which leaves the beginning of the names to one function
            named |= {found for found in re.findall(r"""\bvalue\([^"'\n]*["'](\w+)""", text) if not found.endswith("_")}
            named |= set(re.findall(r"""["'](\w+)\{+\w+=\"""", text))
            named |= {f"ssd_prefix_cache_{found}" for found in re.findall(r'\bcache\("(\w+)"\)', text)}
        for what, found, exists in (("flag", flags, known.__contains__), ("series", named, kind_of), ("endpoint", asks.findall(text), endpoints().__contains__)):
            seen[what].update(found)
            for one in sorted({one for one in found if not exists(one)}):
                wrong(f"{name} names {one}: there is no such {what}")
    return ", ".join(f"{len(found)} {what if what == 'series' else what + 's'}" for what, found in seen.items()) + ", and all of them exist"


def main():
    if len(sys.argv) > 1:
        print(__doc__, file=sys.stderr if sys.argv[1] not in ("-h", "--help") else sys.stdout)
        return 0 if sys.argv[1] in ("-h", "--help") else 2
    failed = 0
    for name, function in CHECKS:
        problems = []
        try:
            said = function(problems.append)
        except Skip as why:
            print(f"skip  {name}: {why}")
            continue
        except Exception as e:  # noqa: BLE001 (a file that is not as it should be shows in many ways)
            problems.append(str(e) if isinstance(e, ValueError) else f"line {traceback.extract_tb(e.__traceback__)[-1].lineno} of this script: {e!r}")
        for problem in problems:
            print(f"FAIL  {name}: {problem}")
        if not problems:
            print(f"ok    {name}: {said}")
        failed += bool(problems)
    print(f"{failed} of {len(CHECKS)} checks failed" if failed else "nothing is wrong")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
