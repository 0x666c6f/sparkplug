#!/usr/bin/env python3
"""Rewrites CUDA kernel sources so that g++ compiles them against cuda_emu.h.

    transpile.py OUT_DIR FILE …      OUT_DIR/<name> for every FILE

Three things in a kernel file mean nothing to g++: inline PTX, `extern __shared__` arrays, and the most threads that a
block of a kernel may have (`__launch_bounds__`), which becomes a check at the kernel's first line. Each inline PTX
statement is replaced by the line RULES gives for its text, with the statement's own operands; a text without
a rule is an error, so a kernel that starts to use another instruction does not pass unseen. All other
text stays as it is, line for line. Nothing is written unless every FILE can be rewritten, and never over a FILE.
"""
import argparse
import itertools
import re
import sys
from pathlib import Path

# The PTX text → C++. {0}, {1} … are the operands, outputs first, as %0, %1 … in the text. What takes more than one
# statement is a block: the PTX may be all there is behind an `if`.
RULES = {
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":
        "{{ float* c_[4] = {{&({0}), &({1}), &({2}), &({3})}}; const uint32_t a_[4] = {{{4}, {5}, {6}, {7}}}, b_[2] = {{{8}, {9}}}; "
        "const float in_[4] = {{{0}, {1}, {2}, {3}}}; emu::mma(c_, a_, b_, in_); }}",
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};":
        "{{ float* c_[4] = {{&({0}), &({1}), &({2}), &({3})}}; const uint32_t a_[4] = {{{4}, {5}, {6}, {7}}}, b_[2] = {{{8}, {9}}}; "
        "const float in_[4] = {{{10}, {10}, {10}, {10}}}; emu::mma(c_, a_, b_, in_); }}",
    "cp.async.cg.shared.global [%0], [%1], 16;": "emu::cp_async({0}, {1}, 16, 16);",
    "cp.async.ca.shared.global [%0], [%1], 4;": "emu::cp_async({0}, {1}, 4, 4);",
    "cp.async.ca.shared.global [%0], [%1], 8;": "emu::cp_async({0}, {1}, 8, 8);",
    "cp.async.cg.shared.global [%0], [%1], 16, %2;": "emu::cp_async({0}, {1}, 16, {2});",
    "cp.async.ca.shared.global [%0], [%1], 4, %2;": "emu::cp_async({0}, {1}, 4, {2});",
    # %2 is a cache policy here, not a number of bytes.
    "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;": "{{ emu::cp_async({0}, {1}, 16, 16); (void)({2}); }}",
    "{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.rn.f16x2.e2m1x2 %0, t; }": "{0} = emu::e2m1x2({1});",
    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];": "emu::ldmatrix_x2({0}, {1}, {2});",
    "cp.async.commit_group;": "emu::cp_commit();",
    "cp.async.wait_group %0;": "emu::cp_wait({0});",
    "griddepcontrol.wait;": ";",
    "griddepcontrol.launch_dependents;": ";",
    "prefetch.global.L2 [%0];": "(void)({0});",
    "ex2.approx.ftz.f32 %0, %1;": "{0} = emu::ex2({1});",
    "rcp.approx.ftz.f32 %0, %1;": "{0} = emu::rcp({1});",
    "rsqrt.approx.ftz.f32 %0, %1;": "{0} = emu::rsqrt({1});",
    "cvt.rn.f16x2.f32 %0, %1, %2;": "{0} = emu::f16x2({1}, {2});",
    "cvt.rn.bf16x2.f32 %0, %1, %2;": "{0} = emu::bf16x2({1}, {2});",
    "createpolicy.fractional.L2::evict_first.b64 %0, 1.0;": "{0} = 0;",
    "createpolicy.fractional.L2::evict_last.b64 %0, 1.0;": "{0} = 0;",
    "ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];":
        "{{ const emu::Words8 v_ = emu::load((const emu::Words8*)({8})); {0} = v_.w[0]; {1} = v_.w[1]; {2} = v_.w[2]; {3} = v_.w[3]; "
        "{4} = v_.w[4]; {5} = v_.w[5]; {6} = v_.w[6]; {7} = v_.w[7]; }}",
}
# The other loads of spk_l2hint.cuh, from a `const void*`. The path, the hint and the policy mean nothing here.
for path, hint in itertools.product((".nc", ""), ("L2::256B", "L2::cache_hint.L2::256B", "L2::cache_hint")):
    ld, policy = f"ld.global{path}.L1::no_allocate.{hint}", "cache_hint" in hint
    for width, word in (("b32", "uint32_t"), ("b64", "unsigned long long")):
        RULES[f"{ld}.{width} %0, [%1]{', %2' * policy};"] = (
            f"{{{{ {{0}} = emu::load((const {word}*)({{1}})); (void)({{2}}); }}}}"
            if policy
            else f"{{0}} = emu::load((const {word}*)({{1}}));"
        )
    RULES[f"{ld}.v4.u32 {{%0, %1, %2, %3}}, [%4]{', %5' * policy};"] = (
        "{{ const uint4 v_ = emu::load((const uint4*)({4})); {0} = v_.x; {1} = v_.y; {2} = v_.z; {3} = v_.w;"
        + (" (void)({5});" if policy else "")
        + " }}"
    )

# What only looks like code: comments, strings, characters, and the backslash that ends a line of a macro. A quote
# behind a digit is a separator (10'000).
OPAQUE = re.compile(r"""/\*.*?\*/|//(?:\\\n|[^\n])*|"(?:\\.|[^"\\\n])*"|(?<!\w)'(?:\\.|[^'\\\n])*'|\\\n""", re.S)
STRING = re.compile(r'"((?:\\.|[^"\\\n])*)"', re.S)
ASM = re.compile(r"\b(?:asm|__asm|__asm__)\b\s*((?:(?:volatile|__volatile__|inline|goto)\b\s*)*)\(")
OPERAND = re.compile(r'\s*(?:\[\s*\w+\s*\]\s*)?"[^"]*"\s*\((.*)\)\s*', re.S)
SHARED = re.compile(r"\bextern\s+__shared__\s+((?:\w+\s+)*?\w+)\s+(\w+)\s*\[\s*\]\s*;")
BOUNDS = re.compile(r"\b__launch_bounds__\s*\(")


def blank(text):
    return re.sub(r"[^\n]", " ", text)


def masks(text):
    """`text` without its comments, and also without what its strings say. Every character that is left is where it was."""
    literal = lambda m: m[0][0] in "\"'"
    code = OPAQUE.sub(lambda m: m[0] if literal(m) else blank(m[0]), text)
    return code, OPAQUE.sub(lambda m: m[0][0] + blank(m[0][1:-1]) + m[0][-1] if literal(m) else blank(m[0]), text)


def closing(bare, at):
    """Index just past the parenthesis that closes the one before `at`, or None if nothing does."""
    depth = 1
    for i in range(at, len(bare)):
        depth += (bare[i] == "(") - (bare[i] == ")")
        if not depth:
            return i + 1
    return None


def split(bare, start, end, sep):
    """Where the parts of bare[start:end] begin and end: between every two `sep` that are outside brackets."""
    spans, depth = [], 0
    for i in range(start, end):
        depth += (bare[i] in "([{") - (bare[i] in ")]}")
        if bare[i] == sep and depth == 0:
            spans.append((start, i))
            start = i + 1
    return spans + [(start, end)]


class Source:
    """A kernel file, and the edits that make C++ of it."""

    def __init__(self, text, name):
        self.text, self.name = text, name
        self.code, self.bare = masks(text)
        self.edits = []  # (from, to, what takes its place)

    def fail(self, at, what):
        raise SystemExit(f"{self.name}:{self.text.count(chr(10), 0, at) + 1}: {what}")

    def replace(self, start, end, new):
        """`new` on one line, and behind it the line ends of what it replaces, those of a macro with their backslash."""
        self.edits.append((start, end, " ".join(new.split()) + "".join(re.findall(r"\\?\n", self.text[start:end]))))

    def asm(self, m):
        at, end = m.start(), closing(self.bare, m.end())
        stop = re.compile(r"\s*;").match(self.bare, end) if end else None
        if not stop:
            self.fail(at, "an asm statement that does not end where it should")
        if "goto" in m[1]:
            self.fail(at, "asm goto: no rule can say where it goes")
        sections = split(self.bare, m.end(), end - 1, ":")
        words = self.code[slice(*sections[0])]
        if STRING.sub("", words).strip():
            self.fail(at, "an asm statement whose text is not only strings: a macro in it would be lost")
        ptx = " ".join(re.sub(r"\\[nt]", " ", "".join(STRING.findall(words))).split())
        if ptx not in RULES:
            self.fail(at, f"no rule for the inline PTX `{ptx}`")
        args = []
        for section in sections[1:3]:
            for a, b in split(self.bare, *section, ","):
                if not self.code[a:b].strip():
                    continue
                operand = OPERAND.fullmatch(self.code[a:b])
                if not operand:
                    self.fail(b - len(self.code[a:b].lstrip()), f"an operand that is not \"constraint\"(expression): `{' '.join(self.code[a:b].split())}`")
                args.append(operand[1])
        if {int(n) for n in re.findall(r"%(\d+)", ptx)} != set(range(len(args))):
            self.fail(at, f"{len(args)} operands for the inline PTX `{ptx}`")
        self.replace(at, stop.end(), RULES[ptx].format(*args))

    def bounds(self, m):
        """A check at the first line of the kernel's body; a declaration has none."""
        end = closing(self.bare, m.end())
        name = re.compile(r"\s*\w+\s*\(").match(self.bare, end) if end else None
        body = name and closing(self.bare, name.end())
        opens = body and re.compile(r"\s*([{;])").match(self.bare, body)
        if not opens:
            self.fail(m.start(), "launch bounds that no kernel follows")
        if opens[1] == "{":
            most = self.code[slice(*split(self.bare, m.end(), end - 1, ",")[0])]
            self.edits.append((opens.end(), opens.end(), f" emu::launch_bounds({' '.join(most.split())});"))
        return opens[1] == "{"

    def rewritten(self):
        out, at = [], 0
        for start, end, new in sorted(self.edits):
            out += [self.text[at:start], new]
            at = end
        return "".join(out) + self.text[at:]


def transpile(text, name):
    """The C++ of a kernel file; how many asm statements, shared arrays and kernels with launch bounds it had."""
    s = Source(text, name)
    asms = [s.asm(m) for m in ASM.finditer(s.bare)]
    arrays = list(SHARED.finditer(s.bare))
    for m in arrays:
        s.replace(*m.span(), f"{m[1]}* const {m[2]} = ({m[1]}*)emu::smem();")
    for m in re.finditer(r"\b__shared__\b", s.bare):
        if not any(a.start() < m.start() < a.end() for a in arrays):
            s.fail(m.start(), "a shared variable that is not `extern … [];`")
    bounds = [s.bounds(m) for m in BOUNDS.finditer(s.bare)]
    return s.rewritten(), len(asms), len(arrays), sum(bounds)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, metavar="OUT_DIR")
    ap.add_argument("files", type=Path, metavar="FILE", nargs="+")
    a = ap.parse_args(argv)
    names = [f.name for f in a.files]
    if twice := sorted({n for n in names if names.count(n) > 1}):
        ap.error(f"more than one file of the name {', '.join(twice)}: OUT_DIR has room for one")
    made = []
    for f in a.files:
        target = a.out / f.name
        try:
            if target.exists() and target.samefile(f):
                ap.error(f"{f} would be overwritten: OUT_DIR is where it lies")
            made.append((target, *transpile(f.read_text(encoding="utf-8"), f.name)))
        except (OSError, UnicodeDecodeError) as e:
            raise SystemExit(f"{f}: {e}") from None
    a.out.mkdir(parents=True, exist_ok=True)
    for target, text, asms, shared, bounds in made:
        target.write_text(text, encoding="utf-8")
        print(f"{target.name}: {asms} asm statements, {shared} shared arrays, {bounds} kernels with launch bounds")


if __name__ == "__main__":
    main(sys.argv[1:])
