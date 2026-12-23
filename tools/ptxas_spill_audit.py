#!/usr/bin/env python3
"""Register, shared-memory and spill audit of the CUDA kernels, from the compiler alone.

Compiles each .cu file with the flags of crates/sparkplug-cuda/build.rs plus `-Xptxas -v`, and
reads three sources per kernel:

  ptxas -v   registers, barriers, stack frame, spill stores and loads
  cuobjdump -res-usage
             static shared memory, constant bank 0, .local arrays, and the stack frame once more,
             which must be the one ptxas printed
  PTX        the launch bounds the source declares (.maxntid, .minnctapersm)
  SASS       instructions, and the loads and stores that really go to local memory (LDL, STL), and
             whether they are in a loop. ptxas reports "0 bytes spill" for a register array indexed
             at run time although the array lives on the stack, so the stack size and LDL/STL are
             part of the verdict. The uniform-LEA check of build.rs runs here too.

With --compare, a second ptxas compiles the same PTX. That is a comparison only: nothing it
writes is used, and the default toolkit is not touched.

Every file is compiled in a directory of its own, and read there: two files of one name, or two
audits at a time, cannot get each other's numbers. What the compiler made is then in <work>/<stem>.

Nothing here runs on a GPU: CUDA_VISIBLE_DEVICES is empty for every child process.

  tools/ptxas_spill_audit.py                                   # the production kernels, a table
  tools/ptxas_spill_audit.py --json out.json --md out.md
  tools/ptxas_spill_audit.py --from out.json --md out.md       # the tables again, nothing compiled
  tools/ptxas_spill_audit.py --fail-on-spill path/to/x.cu      # a gate for one file
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ckpt_inventory import read_json, write_whole  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CRATE = ROOT / "crates" / "sparkplug-cuda"
QUIET = Path("/tmp/sparkplug-quiet")
TIMEOUT_S = 3600  # for one run of a tool: the slowest kernel file takes seconds, and minutes on a machine that is busy

# sm_121a (GB10), from docs/M1_NOTES.md: 48 SMs of four sub-cores.
REGS_PER_SM = 65536
THREADS_PER_SM = 1536
SUBCORES = 4
REG_UNIT = 8  # registers per thread are handed out in units of eight


def wait_quiet():
    """The GPU lane times on this host while the flag is younger than 30 minutes."""
    told = False
    while True:
        try:
            fresh = time.time() - QUIET.stat().st_mtime < 30 * 60
        except FileNotFoundError:
            return
        if not fresh:
            return
        if not told:
            print("waiting for /tmp/sparkplug-quiet", file=sys.stderr)
            told = True
        time.sleep(3)


def child(cmd, **options):
    return subprocess.run([str(c) for c in cmd], env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True,
                          encoding="utf-8", errors="replace", timeout=TIMEOUT_S, **options)


def run(cmd, cwd=None):
    line = " ".join(map(str, cmd))
    try:
        p = child(["nice", "-n", "15", *cmd], cwd=cwd)
    except (OSError, subprocess.TimeoutExpired) as e:
        sys.exit(f"{line}\n{e}")
    if p.returncode != 0:
        sys.exit(f"{line}\nexit {p.returncode}\n{p.stdout}{p.stderr}")
    return p.stdout + p.stderr


def demangle(tool, names):
    """{name: what a reader calls it}, or the names as they are where the tool cannot say."""
    if not names:
        return {}
    try:
        p = child([tool], input="\n".join(names))
    except (OSError, subprocess.TimeoutExpired):
        return {n: n for n in names}
    out = p.stdout.splitlines()
    if p.returncode != 0 or len(out) != len(names):
        return {n: n for n in names}
    return dict(zip(names, out))


def short(name):
    """`void (anonymous namespace)::k_x<(int)1>(P)` -> `k_x<1>`."""
    s = name.replace("(anonymous namespace)::", "")
    s = re.sub(r"_NV_ANON_NAMESPACE::|<unnamed>::", "", s)
    s = re.sub(r"\((?:unsigned )?(?:int|long|short|char|bool)\)", "", s)
    depth, end = 0, len(s)
    for i, c in enumerate(s):
        if c == "<":
            depth += 1
        elif c == ">":
            depth -= 1
        elif c == "(" and depth == 0:
            end = i
            break
    s = s[:end].strip()
    return s.split(" ")[-1] if "<" not in s else s[s.rfind(" ", 0, s.index("<")) + 1:]


def parse_ptxas(text):
    """`ptxas -v` text -> {name: {...}} and its warnings and advisories. A device function that was
    not inlined is listed after every kernel that calls it, without registers (`entry` is False)."""
    out, cur, notes = {}, None, []
    for line in text.splitlines():
        m = re.search(r"(Compiling entry function|Function properties for) '?([\w$.]+)'?", line)
        if m:
            cur = out.setdefault(m.group(2), {"entry": False, "regs": None, "stack": None, "spill_st": None, "spill_ld": None, "barriers": 0})
            cur["entry"] |= m.group(1).startswith("Compiling")
            continue
        # "stack frame" from ptxas 13, "stack size" from older ones.
        m = re.search(r"(\d+) bytes stack (?:frame|size), (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m and cur is not None:
            cur["stack"], cur["spill_st"], cur["spill_ld"] = map(int, m.groups())
            continue
        m = re.search(r"Used (\d+) registers", line)
        if m and cur is not None:
            cur["regs"] = int(m.group(1))
            k = re.search(r"used (\d+) barriers", line)
            cur["barriers"] = int(k.group(1)) if k else 0
            continue
        if re.search(r"warning|advisory|error|Potential Performance", line, re.I):
            notes.append(line.strip())
    # A number that was not found must not pass for zero.
    missing = [f"{k}: {f}" for k, v in out.items() for f, x in v.items() if x is None and (v["entry"] or f != "regs")]
    if missing:
        sys.exit("ptxas -v printed no value for " + ", ".join(missing[:4]) + " - has its format changed?")
    return out, notes


def parse_usage(text):
    """`cuobjdump -res-usage` text -> {entry: {smem, cmem0, local, file_stack}}."""
    out, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"\s*Function ([\w$.]+):", line)
        if m:
            cur = m.group(1)
            continue
        if cur and "REG:" in line:
            v = {k: int(x) for k, x in re.findall(r"([A-Z]+(?:\[\d+\])?):(\d+)", line)}
            if missing := [k for k in ("SHARED", "CONSTANT[0]", "LOCAL", "STACK") if k not in v]:
                sys.exit(f"cuobjdump -res-usage printed no value for {cur}: {', '.join(missing)} - has its format changed?")
            out[cur] = {"smem": v["SHARED"], "cmem0": v["CONSTANT[0]"], "local": v["LOCAL"], "file_stack": v["STACK"]}
            cur = None
    return out


def parse_ptx(text):
    """Launch bounds of every .entry, and what the module targets."""
    bounds = {}
    for m in re.finditer(r"\.entry\s+([\w$.]+)\s*\((.*?)\)(.*?)\{", text, re.S):
        d = m.group(3)
        t = re.search(r"\.maxntid\s+(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?", d)
        n = re.search(r"\.minnctapersm\s+(\d+)", d)
        r = re.search(r"\.maxnreg\s+(\d+)", d)
        bounds[m.group(1)] = {
            "threads": math.prod(int(x) for x in t.groups() if x) if t else None,
            "min_blocks": int(n.group(1)) if n else None,
            "maxnreg": int(r.group(1)) if r else None,
        }
    ver = re.search(r"^\.version\s+(\S+)", text, re.M)
    tgt = re.search(r"^\.target\s+(.+)$", text, re.M)
    return bounds, ver.group(1) if ver else "?", tgt.group(1).strip() if tgt else "?"


def parse_sass(text):
    """Instructions, local loads and stores, and tensor-core instructions of every function; its loops,
    from the backward branches; and the uniform-LEA hazards build.rs looks for."""
    out, cur, code, narrow = {}, None, [], []

    def close():
        if cur is not None:
            cur["loops"] = loops(code)
            cur["local_outside"] = sum(op.startswith(("LDL", "STL")) and not any(l["head"] <= a <= l["end"] for l in cur["loops"]) for a, op, _ in code)

    for line in text.splitlines():
        if "Function :" in line:
            close()
            cur = out.setdefault(line.split("Function :")[1].strip(), {"instr": 0, "ldl": 0, "stl": 0, "mma": {}, "ulea": []})
            code, narrow = [], []
            continue
        m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(?:@!?U?P[T\d]+\s+)?([A-Z][\w.]*)\s*([^;]*);", line)
        if not m or cur is None:
            continue
        addr, op, args = int(m.group(1), 16), m.group(2), m.group(3).strip()
        if op == "NOP":
            continue
        narrow = uniform_lea(cur["ulea"], narrow, op, args)
        t = re.search(r"0x([0-9a-f]+)$", args) if op.startswith("BRA") else None
        code.append((addr, op, int(t.group(1), 16) if t else None))
        cur["instr"] += 1
        if op.startswith("LDL"):
            cur["ldl"] += 1
        elif op.startswith("STL"):
            cur["stl"] += 1
        elif "MMA" in op:
            cur["mma"][op] = cur["mma"].get(op, 0) + 1
    close()
    return out


def loops(code):
    """Every loop of a function, outermost first: its instructions, tensor-core instructions and local
    accesses, and how many loops it is in. A loop is what lies between a backward branch and its target."""
    ends = {}
    for a, _, t in code:
        if t is not None and t < a:
            ends[t] = max(ends.get(t, 0), a)
    out = []
    for head, end in sorted(ends.items(), key=lambda x: (x[0], -x[1])):
        inside = [op for a, op, _ in code if head <= a <= end]
        out.append({"head": head, "end": end, "instr": len(inside), "mma": sum("MMA" in o for o in inside), "ldl": sum(o.startswith("LDL") for o in inside),
                    "stl": sum(o.startswith("STL") for o in inside), "depth": sum(h <= head and end <= e for h, e in ends.items()) - 1})
    return out


def written(op, dest):
    """`sass_written_registers` of build.rs: `.64` and `.WIDE` write a pair of registers, `.128` writes four."""
    width = 4 if ".128" in op else 2 if ".64" in op or ".WIDE" in op else 1
    m = re.fullmatch(r"(U?R)(\d+)", dest)
    return [f"{m[1]}{int(m[2]) + i}" for i in range(width)] if m else [dest]


def uniform_lea(found, narrow, op, args):
    """`sass_uniform_lea_hazards` of build.rs: a 32-bit ULEA whose result is read as a 64-bit address."""
    ops = [o.strip() for o in args.split(",")]
    dest = ops[0]
    wide = ".64" in op and not op.startswith(("LDS", "STS", "LDL", "STL", "LDG", "STG", "LDC", "LDCU"))
    for reg in narrow:
        if f"{reg}.64" in args or (wide and any(re.split(r"[.+-]", o.strip("[]"))[0] == reg for o in ops[1:])):
            found.append(f"{op} {args}")
    narrow = [r for r in narrow if r not in written(op, dest)]
    if op == "ULEA" and dest.startswith("UR"):
        narrow.append(dest)
    if op.startswith("ULEA.HI") and re.fullmatch(r"UR\d+", dest):
        narrow = [r for r in narrow if r != f"UR{int(dest[2:]) - 1}"]
    return narrow


def up(v, a):
    return (v + a - 1) // a * a


def reg_cap(threads, blocks):
    """Registers a thread can have with `blocks` blocks of `threads` threads on an SM: warps sit in
    four sub-cores, each with a quarter of the file."""
    warps = up(threads, 32) // 32 * blocks
    per_core = up(warps, SUBCORES) // SUBCORES
    return min(255, REGS_PER_SM // SUBCORES // 32 // per_core // REG_UNIT * REG_UNIT)


def blocks_per_sm(threads, regs):
    """Blocks of `threads` threads that fit an SM: with these registers, and by thread slots alone.
    Shared memory may allow fewer: what a launch asks for is not in the object file."""
    warps = up(threads, 32) // 32
    per_core = REGS_PER_SM // SUBCORES // 32 // up(max(regs, 1), REG_UNIT)
    slots = THREADS_PER_SM // (warps * 32)
    return min(per_core * SUBCORES // warps, slots), slots


def left_out(bounds, used, usage, sass):
    """The kernels that one of the four reports leaves out. A report whose format is not understood has to end the
    audit: it reads as no kernel, or as no local access."""
    entries = [k for k, u in used.items() if u["entry"]]
    reports = {"the PTX": bounds, "ptxas -v": entries, "cuobjdump -res-usage": usage, "cuobjdump -sass": [k for k, s in sass.items() if s["instr"]]}
    return [f"{report} has nothing on {k}" for report, names in reports.items() for k in dict.fromkeys([*bounds, *entries]) if k not in names]


def labelled(files):
    """{what the report calls a file: the file}. That is its name, or the path as it was given where another one has
    the same name: the numbers of one, or its kernels under --fail-on-spill, must not pass for those of the other."""
    files = list(dict.fromkeys(files))
    names = Counter(f.name for f in files)
    return {f.name if names[f.name] == 1 else str(f): f for f in files}


def places(work, files):
    """Where what the compiler made of each file goes: `<work>/<stem>`, and `<work>/<stem>.2` for the second one of that stem."""
    seen, out = Counter(), []
    for f in files:
        seen[f.stem] += 1
        out.append(work / (f.stem if seen[f.stem] == 1 else f"{f.stem}.{seen[f.stem]}"))
    return out


def keep(made, place):
    """Moves what the compiler made of a file to where a reader looks for it. The audit does not read it there."""
    try:
        place.mkdir(exist_ok=True)
        for f in made.iterdir():
            os.replace(f, place / f.name)
    except OSError as e:
        print(f"note: the files of the compiler are not in {place}: {e}", file=sys.stderr)


def audit_file(label, src, place, cuda, compare, flags, use_quiet):
    """The rows of one file, the compiler's remarks, and the PTX version and target."""
    if use_quiet:
        wait_quiet()
    with tempfile.TemporaryDirectory(prefix=f"{place.name}.", dir=place.parent) as d:
        try:
            return audit_in(Path(d), label, src.resolve(), cuda, compare, flags)
        finally:
            keep(Path(d), place)


def audit_in(d, label, src, cuda, compare, flags):
    obj = d / f"{src.stem}.o"
    t0 = time.time()
    log = run([cuda / "bin/nvcc", "-arch=sm_121a", "-O3", "-std=c++17", "-Xcompiler", "-fPIC", "-Iinclude", "-Ishim", "-Ikernels", *flags,
               "-Xptxas", "-v", "--keep", "--keep-dir", d, "-c", src, "-o", obj], cwd=CRATE)
    secs = time.time() - t0
    (d / "ptxas.log").write_text(log, encoding="utf-8")
    # nvcc also makes PTX for plain compute_121; the machine code comes from this one.
    ptx = d / f"{src.stem}.compute_121a.ptx"
    used, notes = parse_ptxas(log)
    usage = parse_usage(run([cuda / "bin/cuobjdump", "-res-usage", d / f"{src.stem}.compute_121a.sm_121a.cubin"]))
    try:
        bounds, ver, tgt = parse_ptx(ptx.read_text(encoding="utf-8", errors="replace"))
    except OSError as e:
        sys.exit(f"{label}: nvcc kept no {ptx.name}: {e.strerror}")
    sass = parse_sass(run([cuda / "bin/cuobjdump", "-sass", obj]))
    if gaps := left_out(bounds, used, usage, sass):
        sys.exit(f"{label}: {'; '.join(gaps[:4])} - has the format changed?")
    other = {}
    if compare and used:
        olog = run([compare, "-arch=sm_121a", "-m64", "-O3", "-v", ptx, "-o", d / "compare.cubin"])
        (d / "compare.log").write_text(olog, encoding="utf-8")
        other, _ = parse_ptxas(olog)
        if gaps := [k for k, u in used.items() if u["entry"] and k not in other]:
            sys.exit(f"{label}: {compare} -v has nothing on {', '.join(gaps[:4])} - has the format changed?")
    names = demangle(cuda / "bin/cu++filt", list(used))
    rows = []
    for k, u in used.items():
        b = bounds.get(k, {})
        if not u["entry"]:
            usage.setdefault(k, {"smem": 0, "cmem0": 0, "local": 0, "file_stack": u["stack"]})
        r = {"file": label, "kernel": short(names[k]), "mangled": k, **u, **usage[k], **{f"b_{x}": y for x, y in b.items()}, **sass.get(k, {})}
        if r["file_stack"] != r["stack"]:
            sys.exit(f"{label}: {r['kernel']}: ptxas printed a stack frame of {r['stack']} bytes, the object file has {r['file_stack']}")
        if k in other:
            r["cmp"] = {x: other[k][x] for x in ("regs", "stack", "spill_st", "spill_ld")}
        t = r.get("b_threads")
        if t and u["regs"]:
            r["cap"] = reg_cap(t, r.get("b_min_blocks") or 1)
        rows.append(r)
    print(f"{label}: {sum(u['entry'] for u in used.values())} kernels, {secs:.0f} s", file=sys.stderr)
    return rows, [f"{label}: {n}" for n in notes], (ver, tgt)


def version(tool):
    text = run([tool, "--version"])
    found = re.search(r"V[\d.]+", text)
    if not found:
        sys.exit(f"{tool} --version names no version: {text.strip()[:200]}")
    return found.group(0)


def audit(files, cuda, compare, work, flags, use_quiet, jobs):
    """The rows and the remarks of `labelled` files."""
    # nvcc runs in the crate, for its -I: a relative path would be looked for there. Of --compare a bare name may be on the PATH.
    cuda, work, compare = cuda.absolute(), work.absolute(), compare and (compare.absolute() if compare.is_file() else compare)
    meta = {"notes": [], "versions": {"ptxas": version(cuda / "bin/ptxas")}}
    if compare:
        meta["versions"]["compare"] = version(compare)
    try:
        work.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        sys.exit(f"{work}: {e.strerror}")
    one = lambda label, src, place: audit_file(label, src, place, cuda, compare, flags, use_quiet)
    rows = []
    with ThreadPoolExecutor(jobs) as pool:
        for r, notes, (ver, tgt) in pool.map(one, files, files.values(), places(work, files.values())):
            rows += r
            meta["notes"] += notes
            meta["versions"].update(ptx=ver, target=tgt)
    return rows, meta


def spilled(r):
    return bool(r["spill_st"] or r["spill_ld"])


def on_stack(r):
    return bool(r["stack"] or r["local"] or r.get("ldl") or r.get("stl"))


def other_ptxas(r):
    """What the second ptxas makes of a kernel, where that is something else."""
    c = r.get("cmp")
    if not c:
        return "–"
    d = [f"{c['regs']} regs"] if c["regs"] != r["regs"] else []
    if (c["spill_st"], c["spill_ld"], c["stack"]) != (r["spill_st"], r["spill_ld"], r["stack"]):
        d.append(f"spill {c['spill_st']} / {c['spill_ld']}, stack {c['stack']}")
    return "; ".join(d) or "="


def table(rows, compare):
    head = ["file", "kernel", "regs", "cap", "threads", "min/SM", "fit/SM", "smem", "cmem[0]", "stack", "spill st/ld", "LDL/STL", "instr"]
    left = 2
    out = ["| " + " | ".join(head + [compare] * bool(compare)) + " |", "|" + "|".join(["---"] * left + ["---:"] * (len(head) - left) + ["---"] * bool(compare)) + "|"]
    for r in rows:
        mark = "**" if spilled(r) or on_stack(r) else ""
        t = r.get("b_threads")
        fit = blocks_per_sm(t, r["regs"]) if t and r["regs"] else None
        cells = [r["file"], f"{mark}`{r['kernel']}`{mark}" + ("" if r["entry"] else " (function)"), r["regs"] or "–", r.get("cap", "–"), t or "–", r.get("b_min_blocks") or "–",
                 "–" if not fit else f"**{fit[0]}** of {fit[1]}" if fit[0] < fit[1] else fit[0], r["smem"], r["cmem0"], r["stack"], f"{r['spill_st']} / {r['spill_ld']}",
                 f"{r.get('ldl', 0)} / {r.get('stl', 0)}", r.get("instr", "–")]
        out.append("| " + " | ".join(str(x) for x in cells + [other_ptxas(r)] * bool(compare)) + " |")
    return "\n".join(out)


def hot_loops(rows):
    """For every kernel with local accesses: how many are in no loop, and in the innermost loops that
    run the tensor core (or, without one, in the innermost loops of all)."""
    out = ["| kernel | LDL/STL | in no loop | in innermost loops | innermost loops with local accesses |", "|---|---:|---:|---:|---|"]
    for r in rows:
        if not (r.get("ldl") or r.get("stl")):
            continue
        ls = [l for l in r["loops"] if l["mma"]] or r["loops"]
        inner = [l for l in ls if not any(o is not l and l["head"] <= o["head"] and o["end"] <= l["end"] for o in ls)]
        what = "; ".join(f"{l['ldl']} / {l['stl']} in {l['instr']} instructions" + (f", {l['mma']} of them MMA" if l["mma"] else "") for l in inner if l["ldl"] or l["stl"])
        out.append(f"| `{r['kernel']}` | {r['ldl']} / {r['stl']} | {r['local_outside']} | {sum(l['ldl'] + l['stl'] for l in inner)} | {what or '–'} |")
    return "\n".join(out)


def saved_audit(path):
    """Rows and meta of a saved --json. Exits where it lacks a number: that would pass for zero, or end the tables half way."""
    saved = read_json(path)
    try:
        rows, meta = saved["rows"], saved["meta"]
        lacks = [f"meta: {k}" for k in ("notes", "versions") if k not in meta] + ["the version of ptxas"] * ("ptxas" not in meta.get("versions", {}))
        for r in rows:
            need = ["file", "kernel", "entry", "regs", "stack", "spill_st", "spill_ld", "smem", "cmem0", "local"]
            need += ["instr", "ldl", "stl", "loops", "local_outside", "ulea"] if r.get("entry") else []
            lacks += [f"{r.get('kernel', 'a kernel')}: {k}" for k in need if k not in r]
    except (AttributeError, KeyError, TypeError) as e:
        sys.exit(f"{path}: not a saved --json: {e!r}")
    if lacks:
        sys.exit(f"{path}: not a saved --json, it lacks {', '.join(lacks[:4])}")
    return rows, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path, help="default: crates/sparkplug-cuda/kernels/*.cu")
    ap.add_argument("--cuda", type=Path, default=Path("/usr/local/cuda-13.0"))
    ap.add_argument("--compare", type=Path, help="a second ptxas for the same PTX, read-only")
    ap.add_argument("--work", type=Path, default=Path("/tmp/sparkplug-ptxas-audit"))
    ap.add_argument("--flag", action="append", default=[], help="an extra nvcc flag")
    ap.add_argument("--from", dest="saved", type=Path, help="render a saved --json, compile nothing")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--md", type=Path)
    ap.add_argument("--jobs", type=int, default=1, help="files compiled at a time")
    ap.add_argument("--no-quiet", action="store_true", help="do not wait for /tmp/sparkplug-quiet")
    ap.add_argument("--fail-on-spill", action="store_true", help="exit 1 on any spill, stack frame or local access, and where there is no kernel to check")
    a = ap.parse_args()
    if a.jobs < 1:
        ap.error("--jobs has to be at least 1")
    if a.saved and (a.files or a.compare):
        ap.error("--from compiles nothing: it takes neither a file nor --compare")
    for out in filter(None, (a.json, a.md)):  # now, and not after minutes of compiling
        if out.is_dir() or not out.parent.is_dir():
            ap.error(f"no file can be written to {out}")
    asked = labelled(a.files)
    if a.saved:
        rows, meta = saved_audit(a.saved)
    else:
        files = asked or labelled(sorted((CRATE / "kernels").glob("*.cu")))
        if not files:
            sys.exit(f"{CRATE / 'kernels'}: no .cu file")
        rows, meta = audit(files, a.cuda, a.compare, a.work, a.flag, not a.no_quiet, a.jobs)
    text = table(rows, meta["versions"].get("compare")) + "\n\n" + hot_loops(rows)
    unwritten = False
    for out, content in ((a.json, json.dumps({"meta": meta, "rows": rows}, indent=1, allow_nan=False)), (a.md, text + "\n")):
        try:
            if out:
                write_whole(out, content)
        except OSError as e:  # the table is still to come: what was compiled for it is not lost
            print(f"{out}: {e.strerror}", file=sys.stderr)
            unwritten = True
    print(text)
    bad = [r for r in rows if spilled(r) or on_stack(r)]
    print(f"\n{sum(r['entry'] for r in rows)} kernels in {len({r['file'] for r in rows})} files, ptxas {meta['versions']['ptxas']}, PTX {meta['versions'].get('ptx')}, {len(bad)} with a spill, a stack frame or local accesses", file=sys.stderr)
    for n in meta["notes"]:
        print("note:", n, file=sys.stderr)
    lea = [f"{r['file']}: {r['kernel']}: {x}" for r in rows for x in r.get("ulea", [])]
    for x in lea:
        print("32-bit uniform LEA used as an address (build.rs refuses it):", x, file=sys.stderr)
    if a.fail_on_spill:
        checked = {r["file"] for r in rows if r["entry"]}
        empty = [label for label in asked if label not in checked]
        if empty or not checked:
            sys.exit(f"no kernel to check in {', '.join(empty) or 'any file'}")
        if bad or lea:
            sys.exit(1)
    if unwritten:
        sys.exit(1)


if __name__ == "__main__":
    main()
