#!/usr/bin/env python3
"""Registers, spills and shared memory of every CUDA kernel, and a budget for them. No GPU needed.

    python3 -IB tools/kernel_lab/report.py [k06 …]     the table (only the sources whose name starts so)
    python3 -IB tools/kernel_lab/report.py --check     exit 1 if a kernel is over budget.json
    python3 -IB tools/kernel_lab/report.py --write     record what the compiler says now as the budget

Every `crates/sparkplug-cuda/kernels/*.cu` goes through nvcc with the flags of that crate's build.rs,
to device code only (`-cubin`), and ptxas reports on each kernel. The objects go to a temporary
directory. The compiler knows only the shared memory a kernel declares (static); what its launcher adds
(dynamic) is the most limits.py finds at this model's shapes, and `.` marks a kernel they never launch.
Exit status: 0 good, 1 over budget, 2 could not measure: no nvcc, a source that does not compile, a number that
ptxas did not give, no kernel at all, or a budget file that is not one.

`NVCC`, `CUDA_HOME` / `CUDA_PATH`, `SPARKPLUG_CUDA_ARCH` and `SPARKPLUG_NVCC_FLAGS` mean what they mean to
build.rs.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import limits  # noqa: E402
from lab import CUDA_CRATE, LAB, kernel_name, table, wait_until_quiet_flag_clears  # noqa: E402

BUDGET = LAB / "budget.json"
MAX_JOBS = 2  # the machine is shared with the GPU lane
FROM_PTXAS = ("registers", "stack", "spill_stores", "spill_loads", "static_smem")
BUDGETED = (*FROM_PTXAS, "dynamic_smem")
TITLES = ("registers", "stack B", "spill store B", "spill load B", "static shared B", "dynamic shared B")


class CannotMeasure(Exception):
    pass


class Toolchain:
    """nvcc and its flags, found the way crates/sparkplug-cuda/build.rs finds them."""

    def __init__(self, env=os.environ):
        home = Path(env.get("CUDA_HOME") or env.get("CUDA_PATH") or "/usr/local/cuda")
        self.nvcc = Path(env.get("NVCC") or home / "bin" / "nvcc")
        self.arch = env.get("SPARKPLUG_CUDA_ARCH") or "sm_121a"
        self.extra = env.get("SPARKPLUG_NVCC_FLAGS", "").split()
        self.flags = [f"-arch={self.arch}", "-O3", "-std=c++17", *self.extra]
        self.env = {**env, "CUDA_VISIBLE_DEVICES": ""}

    def run(self, argv, **kw):
        try:
            # errors: a compiler quotes the source, which may hold any bytes.
            return subprocess.run([str(a) for a in argv], capture_output=True, text=True, errors="replace", env=self.env, **kw)
        except OSError as e:
            raise CannotMeasure(f"cannot run {argv[0]}: {e.strerror}") from None

    def version(self):
        out = self.run([self.nvcc, "--version"])
        m = re.search(r"\bV(\d+\.\d+\.\d+)", out.stdout)
        if out.returncode or not m:
            raise CannotMeasure(f"{self.nvcc} --version gave no version")
        return m.group(1)

    def compile(self, src, out, *mode):
        """The compiler's messages for one source; the includes are those of build.rs."""
        crate = src.parent.parent
        argv = [self.nvcc, *self.flags, "-Xcompiler", "-fPIC", "-Iinclude", "-Ishim", "-Ikernels", "-Xptxas", "-v", *mode, src, "-o", out]
        r = self.run(argv, cwd=crate)
        if r.returncode:
            raise CannotMeasure(f"{src.name} does not compile:\n{(r.stderr or r.stdout).strip()}")
        return r.stderr + r.stdout

    def demangle(self, names):
        if not names:
            return []
        r = self.run([self.nvcc.with_name("cu++filt")], input="\n".join(names) + "\n")
        out = r.stdout.splitlines()
        if r.returncode or len(out) != len(names):
            raise CannotMeasure("cu++filt did not demangle the kernel names")
        return out


ENTRY = re.compile(r"Compiling entry function '([^']+)'")
PROPERTIES = re.compile(r"Function properties for (\S+)")
FRAME = re.compile(r"(\d+) bytes stack (?:frame|size), (\d+) bytes spill stores, (\d+) bytes spill loads")  # "size": before ptxas 13
USED = re.compile(r"Used (\d+) registers")
SMEM = re.compile(r"(\d+) bytes smem")
CUMULATIVE = re.compile(r"(\d+) bytes cumulative stack size")


def parse_ptxas(log):
    """{mangled name: numbers} from `-Xptxas -v`.

    A kernel is what follows "Compiling entry function". Functions it calls are listed after it, with
    a frame line of their own: their spills count for the kernel, and its stack is the cumulative one.
    A number that was not found must not pass for zero. Only shared memory may be missing: ptxas names it if there is any.
    """
    kernels, current = {}, None
    functions, frames = Counter(), Counter()  # by kernel: itself and those it calls, and how many had a frame line
    for line in log.splitlines():
        if m := ENTRY.search(line):
            name = m.group(1)
            if name in kernels:
                raise CannotMeasure(f"ptxas lists {name} twice")
            current = kernels[name] = dict.fromkeys(FROM_PTXAS, 0)
            current["registers"] = None
        elif current is None:
            continue
        elif PROPERTIES.search(line):
            functions[name] += 1
        elif m := FRAME.search(line):
            frames[name] += 1
            stack, stores, loads = map(int, m.groups())
            current["stack"] += stack
            current["spill_stores"] += stores
            current["spill_loads"] += loads
        elif m := USED.search(line):
            current["registers"] = int(m.group(1))
            if s := SMEM.search(line):
                current["static_smem"] = int(s.group(1))
            if s := CUMULATIVE.search(line):
                current["stack"] = max(current["stack"], int(s.group(1)))
    for name, k in kernels.items():
        if k["registers"] is None:
            raise CannotMeasure(f"ptxas gave no register count for {name}")
        if frames[name] < max(functions[name], 1):
            raise CannotMeasure(f"ptxas gave no stack frame and spills for {name} or a function it calls: has its report changed?")
    return kernels


def sources(crate=CUDA_CRATE, prefixes=()):
    found = sorted((Path(crate) / "kernels").glob("*.cu"))
    if not found:
        raise CannotMeasure(f"no kernel sources in {crate}/kernels")
    if unknown := [p for p in prefixes if not any(s.name.startswith(p) for s in found)]:
        raise CannotMeasure(f"no kernel source starts with {', '.join(unknown)}")
    return [s for s in found if s.name.startswith(tuple(prefixes))] if prefixes else found


def measure(tools, srcs, jobs=MAX_JOBS):
    """{source name: {kernel name: numbers}}; two sources may define a kernel of the same name."""
    with tempfile.TemporaryDirectory(prefix="kernel-lab-") as tmp:
        def one(src):
            kernels = parse_ptxas(tools.compile(src, Path(tmp) / (src.stem + ".cubin"), "-cubin"))
            names = [kernel_name(d) for d in tools.demangle(list(kernels))]
            if len(set(names)) != len(names):
                raise CannotMeasure(f"{src.name}: two kernels share a short name")
            return src.name, dict(sorted(zip(names, kernels.values())))

        with ThreadPoolExecutor(max(1, min(jobs, MAX_JOBS))) as pool:
            return dict(pool.map(one, srcs))


def add_dynamic(measured):
    """Adds `dynamic_smem` to every kernel; None if no launcher of limits.py uses it."""
    limits.load(measured)
    try:
        most = limits.most_dynamic()
    except LookupError as e:  # a launcher's kernel that is neither measured here nor in budget.json
        raise CannotMeasure(e.args[0]) from None
    for kernels in measured.values():
        for name, k in kernels.items():
            k["dynamic_smem"] = most.get(name)


def write_budget(path, version, arch, flags, measured):
    """One line per kernel, so that a diff names the kernel that changed."""
    lines = ["{", f'  "nvcc": {json.dumps(version)},', f'  "arch": {json.dumps(arch)},', f'  "flags": {json.dumps(flags)},', '  "kernels": {']
    for i, (src, kernels) in enumerate(measured.items()):
        lines.append(f"    {json.dumps(src)}: {{")
        rows = [f"      {json.dumps(name)}: {json.dumps({key: k[key] for key in BUDGETED})}" for name, k in kernels.items()]
        lines += [r + "," for r in rows[:-1]] + rows[-1:]
        lines.append("    }" + ("," if i + 1 < len(measured) else ""))
    lines += ["  }", "}"]
    try:
        Path(path).write_text("\n".join(lines) + "\n")
    except OSError as e:
        raise CannotMeasure(f"cannot write {path}: {e.strerror}") from None


def _once(pairs):
    """A JSON object that names nothing twice; json.loads would keep the last."""
    if twice := [key for key, n in Counter(key for key, _ in pairs).items() if n > 1]:
        raise ValueError(f"{', '.join(twice)} is there twice")
    return dict(pairs)


def _check_budget(budget):
    """Raises ValueError unless this is what `write_budget` writes. What is not a limit must not pass for one: nothing is
    over NaN or infinity."""
    for key, kind in (("nvcc", str), ("arch", str), ("flags", list), ("kernels", dict)):
        if not isinstance(budget, dict) or not isinstance(budget.get(key), kind):
            raise ValueError(f"it does not say {key}")
    for src, kernels in budget["kernels"].items():
        if not isinstance(kernels, dict):
            raise ValueError(f"{src} has {kernels} for its kernels")
        for name, k in kernels.items():
            if not isinstance(k, dict) or set(k) != set(BUDGETED):
                raise ValueError(f"{src} {name} has {', '.join(k) if isinstance(k, dict) else k}; expected {', '.join(BUDGETED)}")
            for key, v in k.items():
                if not (type(v) is int and v >= 0 or v is None and key == "dynamic_smem"):  # None: no launcher uses it
                    raise ValueError(f"{src} {name}: {key} {v!r} is not a limit")


def read_budget(path):
    try:
        budget = json.loads(Path(path).read_text(), object_pairs_hook=_once)
        _check_budget(budget)
    except OSError as e:
        raise CannotMeasure(f"no budget file {path}: {e.strerror} (--write makes one)") from None
    except ValueError as e:
        raise CannotMeasure(f"{path} is not a budget file: {e} (--write records it again)") from None
    return budget


def compare(measured, budget, whole=True):
    """(what is over budget, what is below it), as lines. `whole`: the sources measured are all there are."""
    over, under = [], []
    kept = budget["kernels"]
    for src, kernels in measured.items():
        for name, k in kernels.items():
            limit = kept.get(src, {}).get(name)
            if limit is None:
                over.append(f"{src} {name}: not in the budget")
                continue
            for key in BUDGETED:
                now, then = k[key] or 0, limit[key] or 0
                if now != then:
                    (over if now > then else under).append(f"{src} {name}: {key} {then} -> {now}")
    for src, kernels in kept.items():
        if src not in measured and not whole:
            continue
        for name in kernels:
            if name not in measured.get(src, {}):
                over.append(f"{src} {name}: in the budget, but no longer a kernel")
    return over, under


def show(measured):
    def cell(v):
        return "." if v is None else "-" if v == 0 else f"{v:,}"

    rows = [[src.removesuffix(".cu"), name, *(cell(k[key]) for key in BUDGETED)] for src, kernels in measured.items() for name, k in kernels.items()]
    return table(["source", "kernel", *TITLES], rows, left=2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("only", nargs="*", help="source name prefixes, such as k06; default: every source")
    act = ap.add_mutually_exclusive_group()
    act.add_argument("--check", action="store_true", help="compare with the budget file; exit 1 if anything is over it")
    act.add_argument("--write", action="store_true", help="record the budget file (every source)")
    ap.add_argument("--budget", type=Path, default=BUDGET)
    ap.add_argument("--crate", type=Path, default=CUDA_CRATE, help="the crate that holds kernels/*.cu")
    ap.add_argument("--jobs", type=int, default=MAX_JOBS, help=f"compilers at a time, at most {MAX_JOBS}")
    ap.add_argument("--no-wait", action="store_true", help="do not wait for the GPU lane's quiet flag to clear")
    a = ap.parse_args(argv)
    if a.write and a.only:
        ap.error("--write records every source; leave the prefixes out")
    try:
        budget = read_budget(a.budget) if a.check else None
        tools = Toolchain()
        version = tools.version()
        srcs = sources(a.crate.resolve(), a.only)
        if not a.no_wait:
            wait_until_quiet_flag_clears()
        measured = measure(tools, srcs, a.jobs)
        count = sum(map(len, measured.values()))
        if not count and (a.check or a.write):
            raise CannotMeasure(f"ptxas names no kernel in {', '.join(measured)}, so there is nothing to {'check' if a.check else 'record'}")
        add_dynamic(measured)
        if a.write:
            write_budget(a.budget, version, tools.arch, tools.flags, measured)
    except CannotMeasure as e:
        print(f"report: {e}", file=sys.stderr)
        return 2
    if a.write:
        print(f"{a.budget}: {count} kernels of {len(measured)} sources, nvcc {version}, {tools.arch}")
        return 0
    if not a.check:
        print(show(measured))
        print(f"\n{count} kernels of {len(measured)} sources, nvcc {version}, {' '.join(tools.flags)}")
        return 0
    over, under = compare(measured, budget, whole=not a.only)
    if (version, tools.flags) != (budget["nvcc"], budget["flags"]):
        print(f"note: the budget was recorded with nvcc {budget['nvcc']} {' '.join(budget['flags'])}; this is nvcc {version} {' '.join(tools.flags)}")
    for line in under:
        print(f"below budget  {line}")
    for line in over:
        print(f"OVER BUDGET   {line}")
    print(f"{'FAIL' if over else 'ok'}: {count} kernels of {len(measured)} sources, {len(over)} over budget, {len(under)} below")
    return 1 if over else 0


if __name__ == "__main__":
    sys.exit(main())
