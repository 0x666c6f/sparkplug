"""Offline CUDA inventory gate. No build, device requests or execution of the scanned code."""
import bisect
import collections
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CUDA = "crates/sparkplug-cuda/"
BASELINE = Path(__file__).with_name("cuda_inventory.json")
RULES = ("tools/test_cuda_inventory.py", "tools/cuda_inventory.json")
# Keep offsets for diagnostics. A literal is opaque to attribute and comment discovery.
TOKEN = re.compile(r"""//[^\n]*|/\*|(?:\b(?:br|cr|r)(?P<hash>#{0,255})")|"(?:\\.|[^"\\])*"|'(?:\\(?:x..|u\{[^}]*\}|.)|[^'\\\n])'""", re.S)
DIRECT = re.compile(r"#\s*\[\s*test\s*\]")
ATTR = re.compile(r"#\s*!?\s*\[")
MACRO = re.compile(r"\b(\w+)\s*!\s*(?:\w+\s*)?(?=[({\[])")
FN = re.compile(r"(?:pub(?:\s*\([^)]*\))?\s+)?(?:async\s+)?fn\s+(\w+)\s*\(")
IDENTIFIER = r"(?:r#)?[^\W\d]\w*"
SUFFIX = re.compile(IDENTIFIER)
SIGNAL_TOKEN = re.compile(
    rf"[bc]?\0|{IDENTIFIER}|'(?:{IDENTIFIER})|"
    r"[0-9][0-9_]*(?:\.[0-9][0-9_]*)?(?:[eE][+-]?[0-9_]+)?\w*|"
    r"[!#$%&*+,\-./:;<=>?@^|~]+|\S"
)


def rust_code(text):
    chunks, literals, pos = [], {}, 0
    while hit := TOKEN.search(text, pos):
        chunks.append(text[pos:hit.start()])
        pos = hit.end()
        if hit[0] == "/*":
            depth = 1
            for delim in re.compile(r"/\*|\*/").finditer(text, pos):
                depth += 1 if delim[0] == "/*" else -1
                if not depth:
                    pos = delim.end()
                    break
            if depth:
                raise ValueError("unterminated block comment")
        elif hit["hash"] is not None:
            terminator = '"' + hit["hash"]
            end = text.find(terminator, pos)
            if end < 0:
                raise ValueError("unterminated raw string")
            pos = end + len(terminator)
        raw = text[hit.start():pos]
        masked = re.sub(r"[^\n]", " ", raw)
        if not raw.startswith("/"):
            literals[hit.start()] = raw
            masked = "\0" + masked[1:]
        chunks.append(masked)
    return "".join(chunks) + text[pos:], literals


def balanced(code, start):
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack = []
    for mark in re.compile(r"[][{}()]").finditer(code, start):
        ch = mark[0]
        if ch in pairs:
            stack.append(pairs[ch])
        elif not stack or stack.pop() != ch:
            raise ValueError("unbalanced attribute or macro")
        elif not stack:
            return mark.end()
    raise ValueError("unterminated attribute or macro")


def rust_signal_tokens(code, literals, start, end):
    """Keep token boundaries, joined punctuation and exact literal spellings."""
    tokens = []
    while match := SIGNAL_TOKEN.search(code, start, end):
        token = match[0]
        start = match.end()
        if token.endswith("\0"):
            literal = literals[start - 1]
            start += len(literal) - 1
            token = token[:-1] + literal
            if suffix := SUFFIX.match(code, start, end):
                token += suffix[0]
                start = suffix.end()
        tokens.append(token)
    return tokens


def rust_roster(code, literals, path):
    rows, signals, attrs = [], [], []
    cursor = 0
    while m := ATTR.search(code, cursor):
        start = m.start()
        if code[cursor:start].strip():
            attrs.clear()
        cursor = balanced(code, m.end()-1)
        attr = code[m.end():cursor-1].strip()
        attrs.append((attr, start))
        if re.match(r"(?:cfg(?:_attr)?|ignore|(?:\w+::)*test)\b", attr):
            header = re.match(r"\s*(?:(?:pub|async|unsafe)\s+)*(?:mod|fn)\s+(\w+)", code[cursor:])
            signals.append([rust_signal_tokens(code, literals, start, cursor), header[1] if header else None])
        following = re.compile(r"\s*").match(code, cursor).end()
        if ATTR.match(code, following):
            continue
        direct = [offset for name, offset in attrs if name == "test"]
        if direct:
            fn = FN.match(code, following)
            if len(direct) != 1 or not fn:
                raise ValueError("unparsed attribute " + path)
            ignored = any(re.match(r"ignore\b", name) for name, _ in attrs)
            rows.append([path, fn[1], ignored, code.count("\n", 0, direct[0])+1])
        attrs.clear()
    if len(rows) != sum(1 for _ in DIRECT.finditer(code)):
        raise ValueError("unmatched direct test " + path)
    macros = list(MACRO.finditer(code))
    if signals or any(m[1] in ("macro_rules", "include") for m in macros):
        for m in macros:
            if m[1] not in ("assert", "assert_eq", "assert_ne", "debug_assert", "println", "format", "vec"):
                signals.append(rust_signal_tokens(code, literals, m.start(), balanced(code, m.end())))
    return rows, signals


TAGS = re.compile(r"\b(?:SPK_(?:M2_)?FMT_\w+|(?:__nv_)?bfloat16\w*|__half2?|half2?|u?int(?:8|16|32|64)_t|float[234]?|double[24]?)\b")
OPS = re.compile(r"\b((?:cu[A-Z]|cuda[A-Z]|atomic|__|spk_pdl|exp|fabs|fma|fmin|fmax|sqrt|erf|tanh|sin|cos|isnan|isfinite|log|ldexp|floor|round|trunc|ceil|pow|rsqrt)\w*)\s*\(")
GLOBAL = re.compile(r"__global__\s+void\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?(\w+)\s*\(")
LAUNCH = re.compile(r"\bspk_launch(?:_as|_alone)?\s*\(rt,|\bk_\w+(?:<[^<>;]+>)?\s*<<<")
BRANCH = re.compile(r"\b(?:if(?:\s+constexpr)?|for|switch|while|SPK_REQUIRE|static_assert)\s*\(|\?|#\s*(?:if|elif)\w*")
DISPATCH = re.compile(r"\b(?:spk_\w+\s*\(|(?:KernelCall|M2Call|OwnedCall|Launch|TensorFormat)::\w+)")
SEMANTIC = re.compile(r"\b(?:__syncthreads\w*|__syncwarp|__shfl\w*|__ballot\w*|atomic\w+|__threadfence\w*|asm|cp\.async[\w.]*|mma\.[\w.]+|__activemask|__match\w*)\b")
CORE = "crates/sparkplug-core/src/"
WATCH = tuple(CORE + n for n in ("backend", "numerics", "layouts", "geometry", "arch.", "weights",
                                 "reference/", "sampler", "state/", "testing.")) + ("crates/sparkplug-cli/src/bench/", "tools/kernel_lab/", "tools/p4_p5_proto/", "tools/step_sim/", ".github/workflows/", CUDA)
EDGE = re.compile(rb"(?i)\bcuda\w*|__global__|<<<|\b(?:spk_|KernelCall|M2Call|TensorFormat|gpu_|GB10|nvcc|verify_cuda|SPARKPLUG_CUDA)")
EXT = (".rs", ".h", ".cu", ".cuh", ".cpp", ".c", ".hpp", ".ptx", ".cc", ".py", ".sh", ".toml", ".yml", ".yaml", ".lock", ".hip", ".cxx", ".inl", ".inc", ".rs.in", ".cuh.in", ".cu.in", ".S")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def strict(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate key")
    return out


BUDGET = "tools/kernel_lab/budget.json"
PATCHES = "tools/p4_p5_proto/patches/"
BASELINE_SHA256 = "6657abd47ad394d71e5fb3c78871e26f3b67afdd9ff2dffa97629afdd0f319ca"


def selected(rel):
    return rel not in RULES and (rel.endswith(EXT) or rel == BUDGET or rel.startswith(PATCHES))


def tracked(root=ROOT):
    entries = subprocess.check_output(["git", "ls-files", "-z", "--stage"], cwd=root)
    seen = set()
    for entry in entries.split(b"\0")[:-1]:
        fields, raw = entry.split(b"\t", 1)
        mode, _, stage = fields.split()
        rel = raw.decode()
        if not selected(rel):
            continue
        path = root / rel
        if mode not in (b"100644", b"100755") or stage != b"0" or rel in seen:
            raise ValueError("invalid index entry " + rel)
        if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError("not a regular independent input " + rel)
        seen.add(rel)
        yield rel, path.read_bytes()
    if BUDGET not in seen:
        raise ValueError("missing tracked budget")


def extract(files):
    """Retain the complete CUDA test attribute roster including mock and host suites."""
    sources, rows, devices, dispatch, budget, signals = {}, [], {}, {}, [], {}
    for path, data in files:
        if not selected(path):
            continue
        if path == "tools/kernel_lab/budget.json":
            budget = sorted(unit + "::" + name for unit, names in json.loads(data, object_pairs_hook=strict)["kernels"].items() for name in names)
        rust = path.endswith(".rs")
        if rust:
            text, literals = rust_code(data.decode())
        related = EDGE.search(text.encode() if rust else data)
        watched = path.startswith(WATCH) or path in ("tools/ci/ci.sh", "tools/ci/verify_cuda.py", "harness/runner.py", "Cargo.lock", "Cargo.toml")
        if watched or related:
            if path in sources:
                raise ValueError("duplicate input " + path)
            sources[path] = sha(data if watched or not rust else json.dumps(
                [re.sub(r"\s+", " ", text).strip(), list(literals.values())]).encode())
        if rust:
            records, selection = rust_roster(text, literals, path)
            rows.extend(records)
            if path not in sources and selection:
                sources[path] = sha(json.dumps(selection).encode())
            if path.startswith(CUDA) or related or records or selection:
                signals[path] = [len(records), len(re.findall(r"\b(?:include|macro_rules)\s*!|#\s*\[\s*cfg_attr", text))]
            edges = [[n, s.strip()] for n,s in enumerate(text.splitlines(),1) if DISPATCH.search(s)]
            if edges:
                dispatch[path] = edges if watched else [s for _,s in edges]
            continue
        if not path.startswith((CUDA+"kernels/", CUDA+"include/", CUDA+"shim/")):
            continue
        text = data.decode()
        text = re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', lambda m: m[0] if m[0].startswith('"') else re.sub('[^\n]', ' ', m[0]), text, flags=re.S)
        starts = [m.end() for m in re.finditer(r"\n", text)]

        def hits(pattern, field=0):
            return [[bisect.bisect_right(starts, m.start())+1, m[field]] for m in pattern.finditer(text)]
        devices[path] = dict(definitions=hits(GLOBAL,1), launches=[] if path.endswith("/common.cuh") else hits(LAUNCH),
                             operations=hits(OPS,1), dtypes=hits(TAGS), semantic=hits(SEMANTIC),
                             shape_predicates=[[n,s.strip()] for n,s in enumerate(text.splitlines(),1) if BRANCH.search(s)], geometry=[[n,s.strip()] for n,s in enumerate(text.splitlines(),1)
                             if re.search(r"\b(?:blockDim|gridDim|threadIdx|blockIdx|constexpr|grid|block|threads|smem|dim3|stride|rows)\b",s)])
    return dict(sources=sources, attributes=sorted(rows), generated_review=signals, devices=devices, dispatch=dispatch, budget=budget)


def validate(doc):
    maps = ("sources", "devices", "dispatch", "generated_review")
    if type(doc) is not dict or set(doc) != {*maps, "attributes", "budget"}:
        raise ValueError("inventory schema")
    for group in maps:
        if type(doc[group]) is not dict:
            raise ValueError(group)
        for key, value in doc[group].items():
            if type(key) is not str or not key:
                raise ValueError("invalid path")
            if group == "generated_review":
                if (type(value) is not list or len(value) not in (2, 3)
                        or any(type(n) is not int or n < 0 for n in value[:2])):
                    raise ValueError(group)
                if len(value) == 2:
                    continue
                value = value[2]
            if type(value) is not str or not re.fullmatch(r"[a-f0-9]{64}", value):
                raise ValueError(group)
    if type(doc["attributes"]) is not list or type(doc["budget"]) is not list:
        raise ValueError("inventory lists")
    for row in doc["attributes"]:
        if (type(row) is not list or len(row) != 4 or type(row[0]) is not str or type(row[1]) is not str
                or type(row[2]) is not bool or type(row[3]) is not int or row[3] < 1):
            raise ValueError("attribute row")
    if any(type(k) is not str or "::" not in k for k in doc["budget"]) or len(set(doc["budget"])) != len(doc["budget"]):
        raise ValueError("invalid budget list")


def diff(snapshot, base):
    validate(snapshot)
    validate(base)
    errors = {}
    for group in ("sources","devices","dispatch","generated_review"):
        new, old = snapshot[group], base[group]
        delta = sorted(k for k in set(new) | set(old) if k not in new or k not in old or new[k] != old[k])
        if delta:
            errors[group] = delta
    for group in ("attributes","budget"):
        before, after = [collections.Counter(map(tuple, obj[group])) if group=="attributes" else collections.Counter(obj[group])
                         for obj in (base,snapshot)]
        if before != after:
            errors[group] = {"added":sorted((after-before).elements()),"removed":sorted((before-after).elements())}
    return errors


def stable(snapshot):
    def seal(value):
        return sha(json.dumps(value, separators=(",", ":"), sort_keys=True).encode())
    outside = collections.defaultdict(list)
    for path, name, ignored, _ in snapshot["attributes"]:
        if not path.startswith(CUDA):
            outside[path].append([name, ignored])
    signals = dict(snapshot["generated_review"])
    for path, items in outside.items():
        signals[path] = signals[path] + [seal(items)]
    snapshot = dict(snapshot, generated_review=signals, attributes=[x for x in snapshot["attributes"] if x[0].startswith(CUDA)])
    return {k:({path:seal(rows) for path,rows in val.items()} if k in ("devices","dispatch") else val)
            for k,val in snapshot.items()}


class Inventory(unittest.TestCase):
    def test_inline_ignored(self):
        path = CUDA+"tests/probe.rs"
        for data in (b"#[ignore] #[test] fn probe() {}", b"#[test] #[ignore] fn probe() {}",
                     b'#[ignore = "exclusive"] /* note */ # [ test ] fn probe() {}'):
            result = extract([(path, data)])
            self.assertEqual(result["attributes"], [[path, "probe", True, 1]])
            self.assertEqual(result["generated_review"][path][0], 1)
        pair = b"#[ignore] #[test] fn probe() {} #[test] fn other() {}"
        self.assertEqual(extract([(path, pair)])["attributes"],
                         [[path, "other", False, 1], [path, "probe", True, 1]])
        for malformed in (b"#[ignore] #[test] probe!()", b"#[test] #[test] fn dup() {}",
                          b"#[test] fn one() {} #[test]"):
            with self.assertRaises(ValueError):
                extract([(path, malformed)])

    def test_mixed_file_scope(self):
        name = CORE + "engine/fifo.rs"
        raw = (ROOT/name).read_bytes()
        def scan(data):
            return stable(extract([(name, data)]))
        baseline = scan(raw)
        self.assertIn(b"live queue can", raw)
        self.assertIn(b"#[cfg(test)]", raw)
        for data in (raw.replace(b"live queue can", b"live queue may"),
                     raw.replace(b"#[cfg(test)]", b"#[cfg(/* test module */test)]", 1),
                     b"//! CUDA macro_rules! #[test] fn ignored() {}\n"+raw,
                     b"/* CUDA /* #[test] */ include!() */\n"+raw,
                     raw+b"\nconst VALUE: usize = 7; // macro_rules!\n",
                     raw+b'\nconst DOC: &str = r#"// #[test] fn fake() {}"#;\n'):
            self.assertFalse(diff(scan(data), baseline))
        self.assertIn("sources", diff(scan(raw.replace(b"#[cfg(test)]", b"#[cfg(any())]")), baseline))

    def test_signal_tokens_preserve_macro_syntax(self):
        path = CORE + "engine/test_signals.rs"

        def scan(code):
            return stable(extract([(path, code)]))

        original = b'#[cfg(feature = "sim a")] mod probe { cases!(alpha, lhs >= rhs, 1.2, b"p"); }'
        baseline = scan(original)
        comment = original.replace(b"(alpha", b"( /* ignored */ alpha")
        self.assertEqual(diff(scan(comment), baseline), {})
        for before, after in ((b'"sim a"', b'"sim  a"'), (b"alpha", b"al pha"),
                              (b">=", b"> ="), (b"1.2", b"1 . 2"), (b'b"p"', b'"p"')):
            with self.subTest(before=before, after=after):
                self.assertEqual(diff(scan(original.replace(before, after)), baseline), {"sources": [path]})

    def test_rust_literals_and_nested_comments(self):
        path = CUDA + "tests/probe.rs"
        source = (b'const S: &str = "/*"; // #[test]\n'
                  b'const U: &str = r##"// #[test] fn fake() {}"##;\n'
                  b'/* #[test] /* #[ignore] */ */ #[test] fn real() {}\n')
        self.assertEqual(extract([(path, source)])["attributes"], [[path, "real", False, 3]])
        for malformed in (b"/* missing", b'r###"missing'):
            with self.assertRaises(ValueError):
                extract([(path, malformed)])

    def test_ignored_before_test(self):
        path = CUDA+"tests/ignored.rs"
        data = b'#[ignore = "exclusive"]\n#[test]\nfn exclusive() {}\n'
        self.assertEqual(extract([(path, data)])["attributes"], [[path, "exclusive", True, 2]])

    def test_consumed_patch(self):
        paths = {name: raw for name, raw in tracked() if name.startswith(PATCHES)}
        self.assertEqual(len(paths), 4)
        patch = PATCHES + "p4-compact.patch"
        original = paths[patch]
        needle = b"int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync"
        changed = original.replace(needle, needle.replace(b"16", b"8"), 1)
        before = stable(extract(paths.items()))
        self.assertEqual(set(before["sources"]), set(paths))
        paths[patch] = changed
        self.assertEqual(diff(stable(extract(paths.items())), before), {"sources": [patch]})

    def test_budget_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            def git(*args):
                subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
            git("init", "-q")
            path = root / BUDGET
            path.parent.mkdir(parents=True)
            path.write_bytes((ROOT / BUDGET).read_bytes())
            with self.assertRaises(ValueError):
                list(tracked(root))
            git("add", BUDGET)
            self.assertEqual(len(extract(tracked(root))["budget"]), 163)
            other = path.with_suffix(".copy")
            path.rename(other)
            path.symlink_to(other.name)
            with self.assertRaises(ValueError):
                list(tracked(root))
            git("add", BUDGET)
            with self.assertRaises(ValueError):
                list(tracked(root))
            path.unlink()
            path.write_bytes(other.read_bytes())
            with self.assertRaises(ValueError):
                list(tracked(root))

    def test_unrelated_doc_and_changed_test(self):
        name = "crates/sparkplug-core/src/engine/fifo.rs"
        raw = (ROOT / name).read_bytes()
        def snapshot(data):
            return stable(extract([(name, data)]))
        before = snapshot(raw)
        self.assertFalse(diff(before, snapshot(b"//! Another line.\n" + raw)))
        self.assertIn("generated_review", diff(before, snapshot(raw + b"\n#[test]\nfn new_test() {}\n")))

    def test_advisory_outside_scope(self):
        path = CORE+"engine/constraint.rs"
        raw = (ROOT/path).read_bytes()
        original = stable(extract([(path, raw)]))
        self.assertNotIn(path, original["sources"])
        for nxt in (raw.replace(b"How many", b"The count"), raw+b"\nconst UNRELATED: u8 = 2;\n"):
            self.assertNotEqual(raw, nxt)
            self.assertFalse(diff(original, stable(extract([(path, nxt)]))))
        with_test = stable(extract([(path, raw+b"\n#[tokio::test]\nasync fn added() {}\n")]))
        self.assertIn(path, diff(original, with_test)["sources"])

    def test_malformed_baseline(self):
        current = stable(extract([(CUDA+"tests/new.rs", b"#[test]\nfn one() {}\n")]))
        row = current["attributes"][0]
        for bad in (dict(current, extra=[]), dict(current, sources={"stale": None}),
                    dict(current, attributes=[[row[0], row[1], 0, row[3]]]), dict(current, budget=["u::k", "u::k"])):
            with self.assertRaises(ValueError):
                diff(current, bad)

    def test_layout_and_compiler_value(self):
        for path, before, after in [
            (CORE + "layouts/packed_int4.rs", b"const SHIFT: usize = 4;", b"const SHIFT: usize = 8;"),
            (BUDGET, b'{"kernels":{"u":{"f":1}}}', b'{"kernels":{"u":{"f":2}}}')
        ]:
            delta = diff(stable(extract([(path, before)])), stable(extract([(path, after)])))
            self.assertIn(path, delta["sources"])

    def test_protocol_and_conditional_modules(self):
        bench = "crates/sparkplug-cli/src/bench/exactness"
        for path, before, after in (
            (bench+".rs", b"GATE_MAX_TOKENS: u32 = 256", b"GATE_MAX_TOKENS: u32 = 128"),
            (bench+".rs", b"ignore_eos: true", b"ignore_eos: false"),
            (bench+"/drift.rs", b"id.to_le_bytes()", b"id.to_be_bytes()"),
            (CORE+"engine/fifo.rs", b"#[cfg(test)]", b"#[cfg(any())]"),
            ("crates/sparkplug-server/tests/stress.rs", b", every_request_is_accounted_for);", b");"),
        ):
            raw = (ROOT/path).read_bytes()
            self.assertIn(before, raw)
            baseline = stable(extract([(path, raw)]))
            edit = stable(extract([(path, raw.replace(before, after, 1))]))
            self.assertIn(path, diff(baseline, edit)["sources"])

    def test_inventory(self):
        raw = BASELINE.read_bytes()
        self.assertEqual(sha(raw), BASELINE_SHA256, "Review inventory before changing the pinned digest")
        previous = json.loads(raw, object_pairs_hook=strict)
        current = stable(extract(tracked()))
        changes = diff(current, previous)
        self.assertFalse(changes, "CUDA inventory changed. Classify additions and preserve retired IDs for review. " + json.dumps(changes)[:3000])

    def test_new_ignored_and_changed_paths_are_visible(self):
        path = CUDA+"tests/probe.rs"
        baseline = [(path, b'#[test]\nfn a() {}\n'), (CUDA+"kernels/example.cu", b'__global__ void k_a() { if (n > 1) __syncwarp(); }')]
        old = stable(extract(baseline))
        new = stable(extract([(path,baseline[0][1]+b'#[test]\n#[ignore]\nfn b() {}\n'),
                              (baseline[1][0],baseline[1][1].replace(b'> 1',b'> 2'))]))
        changes = diff(new, old)
        self.assertEqual(changes["attributes"]["added"], [(path, "b", True, 3)])
        self.assertIn(baseline[1][0],changes["devices"])
        self.assertIn("removed",diff(old,new)["attributes"])


if __name__ == "__main__":
    if sys.argv[1:] == ["--inventory"]:
        print(json.dumps(stable(extract(tracked())), sort_keys=True, indent=2))
    else:
        unittest.main()
