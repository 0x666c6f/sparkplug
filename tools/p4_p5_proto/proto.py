#!/usr/bin/env python3
"""Builds and checks the prototypes of docs/P4_P5_SPECS.md. No GPU: nothing here runs a CUDA binary.

    proto.py test [--quick] [NAME …]   the CPU tests: kernels transpiled, compiled with g++, run by the emulator
    proto.py mutants                   the same tests on kernels with a bug put in: every one must fail
    proto.py compile [--log FILE]      nvcc -c for sm_121a: registers, spills, stack, and the SASS lint of build.rs

A tree is the kernel sources of crates/sparkplug-cuda with some of patches/ applied; the tests link one build
of each tree they compare. Everything is made in build/ (P4P5_BUILD), nothing in the crate. Every step that
loads the machine first waits for the GPU lane (/tmp/sparkplug-quiet) and runs at nice 15.
"""
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CRATE = ROOT / "crates/sparkplug-cuda"
BUILD = Path(os.environ.get("P4P5_BUILD", HERE / "build"))
NVCC = Path(os.environ.get("NVCC", "/usr/local/cuda/bin/nvcc"))
JOBS = int(os.environ.get("P4P5_JOBS", "6"))  # compilers, and parts of a test, at once
os.environ["P4P5_JOBS"] = str(JOBS)
QUIET = Path("/tmp/sparkplug-quiet")

K06 = ["k06_experts.cu", "k06_batch.cu"]
S2 = {"k08_s2.cu": "kernels", "k08_s2.cuh": "kernels", "sparkplug_s2.h": "include"}
RING = {"k07_ring.cu": "kernels", "sparkplug_ring.h": "include"}
# tree → (files of kernels/ and where they go, patches, sources, defines)
TREES = {
    "main": ({}, [], K06, []),
    "s2": (S2, ["p5-hook.patch"], K06 + ["k08_s2.cu"], []),
    "compact": ({}, ["p4-compact.patch"], K06, ["-DSPK_K06_COMPACT=1"]),
    "ring": (RING, ["p4-ring-hook.patch"], K06 + ["k07_ring.cu"], []),
}
# test → the trees it links
TESTS = {
    "emulator": ["main"],
    "s2_kernels": ["main", "s2"],
    "p4_compact": ["main", "compact"],
}
# What a launcher file exports, renamed per tree: spk_k_mxfp4_moe is main_k_mxfp4_moe in the tree main.
EXPORTS = """spk_k_w25_decode spk_k_w25_prefill spk_k_mxfp4_moe spk_expert_batch_takes spk_expert_batch
spk_expert_reduce_launch spk_s2_experts spk_rt_s2_pack""".split()
GXX = ["g++", "-std=c++17", "-O3", "-mcpu=native", "-ffp-contract=off", "-fno-strict-aliasing", "-Wall", "-Wno-unknown-pragmas", "-Wno-unused-function", "-Wno-unused-variable"]
NVCC_FLAGS = ["-arch=sm_121a", "-O3", "-std=c++17", "-Xcompiler", "-fPIC", "-Xptxas", "-v"]  # build.rs, and ptxas's report


def wait_quiet():
    """The GPU lane touches the flag while it times something."""
    while QUIET.exists() and time.time() - QUIET.stat().st_mtime < 30 * 60:
        time.sleep(20)


def run(cmd, **kw):
    r = subprocess.run(["nice", "-n", "15", *map(str, cmd)], capture_output=True, text=True, **kw)
    if r.returncode:
        raise SystemExit(f"$ {' '.join(map(str, cmd))}\n{r.stdout}{r.stderr}exit {r.returncode}")
    return r.stdout + r.stderr


def tree(name, edits=()):
    """The kernel sources of a tree, in build/<name>/{kernels,shim,include}; `edits`: (file, old, new)."""
    files, patches, _, _ = TREES[name]
    out = BUILD / (name if not edits else f"{name}-mutant")
    shutil.rmtree(out, ignore_errors=True)
    for d in ("kernels", "shim", "include"):
        shutil.copytree(CRATE / d, out / d)
    for f, d in files.items():
        shutil.copy(HERE / "kernels" / f, out / d)
    for p in patches:
        run(["patch", "-p3", "--no-backup-if-mismatch", "-d", out, "-i", HERE / "patches" / p])
    for file, old, new in edits:
        text = (out / "kernels" / file).read_text()
        if text.count(old) != 1:
            raise SystemExit(f"{file} has `{old}` {text.count(old)} times")
        (out / "kernels" / file).write_text(text.replace(old, new))
    return out


def headers(files, where):
    """The kernel files `files` and the headers they include, by name."""
    files = list(files)
    for f in files:  # grows
        files += [h for h in re.findall(r'#include "(\w+\.cuh)"', (where / f).read_text()) if h not in files]
    return files


def emulated(name, src):
    """The compilations that make a tree run in the emulator: (object, command, what it depends on)."""
    _, _, sources, defines = TREES[name]
    out = src / "emu"
    shutil.copytree(src / "shim", out / "shim")
    run([sys.executable, HERE / "emu/transpile.py", out / "kernels", *(src / "kernels" / f for f in headers(sources, src / "kernels"))])
    rename = [f"-D{e}={name}_{e[4:]}" for e in EXPORTS]
    needs = [*(out / "kernels").iterdir(), *(out / "shim").iterdir(), *(src / "include").iterdir(), HERE / "emu/cuda_emu.h"]
    jobs = []
    for s in sources:
        obj = src / (s + ".o")
        cmd = [*GXX, *defines, *rename, f"-I{HERE}/emu/include", f"-I{src}/include", f"-I{src}/kernels", "-x", "c++", "-c", out / "kernels" / s, "-o", obj]
        jobs.append((obj, cmd, needs))
    return jobs


def common_objects():
    jobs = []
    for s in (HERE / "emu/emu.cpp", HERE / "tests/harness.cpp"):
        obj = BUILD / (s.name + ".o")
        cmd = [*GXX, f"-I{HERE}/emu/include", f"-I{HERE}/emu", f"-I{CRATE}/shim", f"-I{CRATE}/include", "-c", s, "-o", obj]
        jobs.append((obj, cmd, [s, HERE / "emu/cuda_emu.h", HERE / "tests/harness.h"]))
    return jobs


def compile_all(jobs):
    """Runs the compilations whose inputs changed since the last time; returns the objects."""
    def one(job):
        obj, cmd, needs = job
        key = hashlib.sha256(repr(list(map(str, cmd))).encode() + b"".join(hashlib.sha256(Path(f).read_bytes()).digest() for f in sorted(needs))).hexdigest()
        kept = BUILD / "objects" / (key + ".o")
        if not kept.exists():
            run(cmd)
            kept.parent.mkdir(exist_ok=True)
            shutil.copy(obj, kept)
        shutil.copy(kept, obj)
        return obj

    wait_quiet()
    with ThreadPoolExecutor(JOBS) as pool:
        return list(pool.map(one, jobs))


def link(test, objects, suffix=""):
    exe = BUILD / (test + suffix)
    wait_quiet()
    run([*GXX, f"-I{HERE}/emu/include", f"-I{HERE}/emu", f"-I{CRATE}/shim", f"-I{CRATE}/include", HERE / f"tests/{test}.cpp", *objects, "-o", exe])
    return exe


def execute(exe, *args):
    """Runs a test; its output, and whether it passed."""
    wait_quiet()
    t = time.time()
    r = subprocess.run(["nice", "-n", "15", str(exe), *args], capture_output=True, text=True)
    return r.stdout + r.stderr, r.returncode, time.time() - t


def plain(test):
    """A test that needs neither kernels nor the emulator."""
    exe = BUILD / test
    wait_quiet()
    run([*GXX, HERE / f"tests/{test}.cpp", "-o", exe])
    return exe


def exhaustive():
    """The packing on its own, then ADR-013's Rust code over the rows it wrote."""
    out, code, dt = execute(plain("s2_exhaustive"), BUILD / "rows.bin", BUILD / "packed.bin")
    print(f"== s2_exhaustive ({dt:.0f} s)\n{out}", end="", flush=True)
    if code:
        return False
    rustc = shutil.which("rustc") or Path.home() / ".cargo/bin/rustc"
    scales = subprocess.run(["git", "-C", ROOT, "show", "94b5fef:crates/sparkplug-mxfp4s2/src/scales.rs"], capture_output=True, text=True)
    if scales.returncode or not Path(rustc).exists():
        print("SKIPPED: the comparison with ADR-013's code needs commit 94b5fef and rustc")
        return True
    (BUILD / "scales.rs").write_text(scales.stdout)
    shutil.copy(HERE / "tests/s2_cross.rs", BUILD / "s2_cross.rs")
    run([rustc, "--edition", "2021", "-O", "-o", BUILD / "s2_cross", BUILD / "s2_cross.rs"])
    out, code, _ = execute(BUILD / "s2_cross", BUILD / "rows.bin", BUILD / "packed.bin")
    print(out, end="", flush=True)
    return code == 0


def test(args):
    quick = ["--quick"] if "--quick" in args else []
    names = [a for a in args if a != "--quick"] or ["s2_exhaustive", "p4_layouts", *TESTS]
    BUILD.mkdir(parents=True, exist_ok=True)
    failed = []
    if "s2_exhaustive" in names and not exhaustive():
        failed.append("s2_exhaustive")
    if "p4_layouts" in names:
        out, code, dt = execute(plain("p4_layouts"))
        print(f"== p4_layouts ({dt:.0f} s)\n{out}", end="", flush=True)
        if code:
            failed.append("p4_layouts")
    names = [n for n in names if n in TESTS]
    if names:
        jobs = {t: emulated(t, tree(t)) for t in sorted({t for n in names for t in TESTS[n]})}
        common = common_objects()
        compile_all([j for js in jobs.values() for j in js] + common)
        objects = {t: [obj for obj, _, _ in js] for t, js in jobs.items()}
        for n in names:
            exe = link(n, [o for t in TESTS[n] for o in objects[t]] + [obj for obj, _, _ in common])
            out, code, dt = execute(exe, *quick)
            print(f"== {n} ({dt:.0f} s)\n{out}", end="", flush=True)
            if code:
                failed.append(n)
    print("FAILED: " + ", ".join(failed) if failed else "all passed")
    return 1 if failed else 0


def lint():
    """The SASS lint of the crate's build.rs, its own code, as a filter: reads a disassembly, prints hazards."""
    exe = BUILD / "sass_lint"
    text = (CRATE / "build.rs").read_text()
    code = text[text.index("/// The instruction text of one `cuobjdump") : text.index("/// Disassembles a kernel object")]
    main = """fn main() {
    let sass = std::io::read_to_string(std::io::stdin()).unwrap();
    let hazards = sass_uniform_lea_hazards(&sass);
    for (f, i) in &hazards { println!("{f}: {i}"); }
    std::process::exit(!hazards.is_empty() as i32);
}
"""
    (BUILD / "sass_lint.rs").write_text(code + main)
    run([shutil.which("rustc") or Path.home() / ".cargo/bin/rustc", "--edition", "2021", "-O", "-o", exe, BUILD / "sass_lint.rs"])
    return exe


REPORT = re.compile(r"Compiling entry function '(.*?)' for '(\w+)'.*?(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads.*?Used (\d+) registers", re.S)


def nvcc(label, src, source, defines, lint_exe):
    """One kernel file through nvcc: its rows of the report, and its machine code without addresses of the file."""
    obj = BUILD / "nvcc" / f"{label}-{source}.o"
    t = time.time()
    log = run([NVCC, *NVCC_FLAGS, *defines, f"-I{src}/include", f"-I{src}/shim", f"-I{src}/kernels", "-c", src / "kernels" / source, "-o", obj])
    dt = time.time() - t
    sass = run([NVCC.with_name("cuobjdump"), "-sass", obj])
    r = subprocess.run([lint_exe], input=sass, capture_output=True, text=True)
    log = subprocess.run([NVCC.with_name("cu++filt")], input=log, capture_output=True, text=True).stdout
    rows = []
    for name, arch, stack, st, ld, regs in REPORT.findall(log):
        name = re.sub(r"\((?:int|unsigned int)\)|<unnamed>::|void ", "", name).split("(")[0]
        rows.append((label, source, name, int(regs), int(stack), int(st), int(ld)))
    if not rows:
        raise SystemExit(f"{source}: no kernel in ptxas's report\n{log}")
    return rows, r.stdout.strip(), dt, sass


def compile_report(args):
    """Compiles main's K06 files and every prototype for sm_121a and prints what ptxas says of each kernel."""
    (BUILD / "nvcc").mkdir(parents=True, exist_ok=True)
    wait_quiet()
    lint_exe = lint()
    version = re.search(r"release .*", run([NVCC, "--version"])).group(0)
    work = []
    for name, (_, _, sources, defines) in TREES.items():
        src = tree(name)
        work += [(name, src, s, defines) for s in sources if name in ("main", "compact") or s != "k06_batch.cu"]
        if name == "compact":
            work += [("compact=0", src, s, []) for s in sources]
    wait_quiet()
    with ThreadPoolExecutor(JOBS) as pool:
        done = list(pool.map(lambda w: nvcc(*w, lint_exe), work))
    lines = [f"nvcc -c {' '.join(NVCC_FLAGS)}  ({version}); compile only, nothing was run on a GPU", ""]
    lines.append(f"{'tree':10} {'file':15} {'kernel':34} {'registers':>9} {'stack B':>8} {'spill st B':>10} {'spill ld B':>10}")
    main_rows = {r[1:] for rows, *_ in done for r in rows if r[0] == "main"}
    for (label, _, source, _), (rows, *_) in zip(work, done):
        same_as_main = 0
        for r in sorted(rows, key=lambda r: r[2]):
            if label != "main" and r[1:] in main_rows and source in K06:
                same_as_main += 1
                continue
            lines.append(f"{r[0]:10} {r[1]:15} {r[2]:34} {r[3]:9} {r[4]:8} {r[5]:10} {r[6]:10}")
        if same_as_main:
            lines.append(f"{label:10} {source:15} {same_as_main} kernels with main's figures")
    lines.append("")
    hazards = [h for _, h, *_ in done if h]
    lines.append("SASS lint of build.rs (32-bit uniform LEA used as an address): " + ("; ".join(hazards) if hazards else f"{len(done)} objects, none"))
    plain_code = lambda sass: re.sub(r"_GLOBAL__N__[0-9a-f]+_\d+_\w+?_cu_[0-9a-f]+", "", sass)
    code = {(w[0], w[2]): plain_code(d[3]) for w, d in zip(work, done)}
    for s in K06:
        same = code["main", s] == code["compact=0", s]
        lines.append(f"{s}: with SPK_K06_COMPACT=0 the machine code is {'main’s, instruction for instruction' if same else 'NOT main’s'}")
    lines.append("compile time: " + ", ".join(f"{w[0]}/{w[2]} {d[2]:.1f} s" for w, d in zip(work, done)))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if "--log" in args:
        Path(args[args.index("--log") + 1]).write_text(text)
    return 1 if hazards else 0


if __name__ == "__main__":
    commands = {"test": test, "compile": compile_report}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        raise SystemExit(__doc__)
    sys.exit(commands[sys.argv[1]](sys.argv[2:]))
