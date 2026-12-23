#!/usr/bin/env python3
"""Rewrites CUDA kernel sources so that g++ compiles them against cuda_emu.h.

    transpile.py OUT_DIR FILE …      OUT_DIR/<name> for every FILE

Two things in a kernel file are not C++: inline PTX, and `extern __shared__` arrays. Each inline PTX
statement is replaced by the line RULES gives for its text, with the statement's own operands; a text without
a rule is an error, so a kernel that starts to use another instruction does not pass unseen. All other
text stays as it is, line for line.
"""
import itertools
import re
import sys
from pathlib import Path

# The PTX text → C++. {0}, {1} … are the operands, outputs first, as %0, %1 … in the text.
RULES = {
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":
        "{{ float* c_[4] = {{&({0}), &({1}), &({2}), &({3})}}; const uint32_t a_[4] = {{{4}, {5}, {6}, {7}}}, b_[2] = {{{8}, {9}}}; "
        "const float in_[4] = {{{0}, {1}, {2}, {3}}}; emu::mma(c_, a_, b_, in_); }}",
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};":
        "{{ float* c_[4] = {{&({0}), &({1}), &({2}), &({3})}}; const uint32_t a_[4] = {{{4}, {5}, {6}, {7}}}, b_[2] = {{{8}, {9}}}; "
        "const float in_[4] = {{{10}, {10}, {10}, {10}}}; emu::mma(c_, a_, b_, in_); }}",
    "cp.async.cg.shared.global [%0], [%1], 16;": "emu::cp_async({0}, {1}, 16, 16);",
    "cp.async.ca.shared.global [%0], [%1], 4;": "emu::cp_async({0}, {1}, 4, 4);",
    "cp.async.cg.shared.global [%0], [%1], 16, %2;": "emu::cp_async({0}, {1}, 16, {2});",
    "cp.async.ca.shared.global [%0], [%1], 4, %2;": "emu::cp_async({0}, {1}, 4, {2});",
    # %2 is a cache policy here, not a number of bytes.
    "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;": "{{ emu::cp_async({0}, {1}, 16, 16); (void)({2}); }}",
    "cp.async.commit_group;": "emu::cp_commit();",
    "cp.async.wait_group %0;": "emu::cp_wait({0});",
    "griddepcontrol.wait;": ";",
    "griddepcontrol.launch_dependents;": ";",
    "prefetch.global.L2 [%0];": "(void)({0});",
    "createpolicy.fractional.L2::evict_first.b64 %0, 1.0;": "{0} = 0;",
    "createpolicy.fractional.L2::evict_last.b64 %0, 1.0;": "{0} = 0;",
    "ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];":
        "{{ const uint32_t* p_ = (const uint32_t*)({8}); {0} = emu::load(p_); {1} = emu::load(p_ + 1); {2} = emu::load(p_ + 2); {3} = emu::load(p_ + 3); "
        "{4} = emu::load(p_ + 4); {5} = emu::load(p_ + 5); {6} = emu::load(p_ + 6); {7} = emu::load(p_ + 7); }}",
}
# The other loads of spk_l2hint.cuh, from a `const void*`. The path, the hint and the policy mean nothing here.
for path, hint in itertools.product((".nc", ""), ("L2::256B", "L2::cache_hint.L2::256B", "L2::cache_hint")):
    ld, policy = f"ld.global{path}.L1::no_allocate.{hint}", "cache_hint" in hint
    for width, word in (("b32", "uint32_t"), ("b64", "unsigned long long")):
        RULES[f"{ld}.{width} %0, [%1]{', %2' * policy};"] = f"{{0}} = emu::load((const {word}*)({{1}}));" + " (void)({2});" * policy
    RULES[f"{ld}.v4.u32 {{%0, %1, %2, %3}}, [%4]{', %5' * policy};"] = (
        "{{ const uint4 v_ = emu::load((const uint4*)({4})); {0} = v_.x; {1} = v_.y; {2} = v_.z; {3} = v_.w; }}" + " (void)({5});" * policy
    )

ASM = re.compile(r"\basm\b\s*(?:volatile\b\s*)?\(")
SHARED = re.compile(r"extern\s+__shared__\s+(\w+)\s+(\w+)\[\];")


def closing(text, at):
    """Index just past the parenthesis that closes the one before `at`; strings are skipped."""
    depth = 1
    while depth:
        c = text[at]
        if c == '"':
            at = text.index('"', at + 1)
        depth += (c == "(") - (c == ")")
        at += 1
    return at


def split(text, sep):
    """`text` at every `sep` that is outside strings and brackets."""
    parts, start, depth, quoted, i = [], 0, 0, False, 0
    while i < len(text):
        c = text[i]
        if c == '"':
            quoted = not quoted
        elif not quoted:
            depth += (c in "([{") - (c in ")]}")
            if c == sep and depth == 0:
                parts.append(text[start:i])
                start = i + 1
        i += 1
    return parts + [text[start:]]


def operands(section):
    """The C expressions of `"constraint"(expression), …`."""
    return [re.fullmatch(r'\s*"[^"]*"\s*\((.*)\)\s*', o, re.S).group(1) for o in split(section, ",") if o.strip()]


def replace_asm(text, name):
    out, at, n = [], 0, 0
    while m := ASM.search(text, at):
        end = closing(text, m.end())
        sections = split(text[m.end() : end - 1], ":")
        ptx = " ".join("".join(re.findall(r'"([^"]*)"', sections[0])).replace("\\n", " ").split())
        if ptx not in RULES:
            raise SystemExit(f"{name}: no rule for the inline PTX `{ptx}`")
        if text[end : end + 1] != ";":
            raise SystemExit(f"{name}: an asm statement that does not end where it should")
        args = [e for s in sections[1:3] for e in operands(s)]
        lines = text[m.start() : end + 1].count("\n")
        out += [text[at : m.start()], RULES[ptx].format(*args), "\n" * lines]
        at, n = end + 1, n + 1
    return "".join(out) + text[at:], n


def transpile(text, name):
    text, asms = replace_asm(text, name)
    text, shared = SHARED.subn(r"\1* const \2 = (\1*)emu::smem();", text)
    code = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
    if "__shared__" in code:
        raise SystemExit(f"{name}: a shared variable that is not `extern … [];`")
    return text, asms, shared


def main(out, files):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in map(Path, files):
        text, asms, shared = transpile(f.read_text(), f.name)
        (out / f.name).write_text(text)
        print(f"{f.name}: {asms} asm statements, {shared} shared arrays")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2:])
