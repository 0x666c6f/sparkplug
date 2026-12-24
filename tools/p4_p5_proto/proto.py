#!/usr/bin/env python3
"""Builds and checks the prototypes of docs/P4_P5_SPECS.md. No GPU: nothing here runs a CUDA binary.

    proto.py test [--quick] [NAME …]   the CPU tests: kernels transpiled, compiled with g++, run by the emulator
    proto.py mutants [NAME …]          the tests on kernels with a bug put in, one at a time: every one must fail
    proto.py compile [--log FILE]      nvcc -c for sm_121a: registers, spills, stack, and the SASS lint of build.rs

A tree is the kernel sources of crates/sparkplug-cuda as they were before the two leads, with some of patches/
applied; the tests link one build of each tree they compare. Everything is made in build/ (P4P5_BUILD), nothing in
the crate; two runs at once need two of these. Every step that loads the machine first waits for the GPU lane
(/tmp/sparkplug-quiet) and runs at nice 15, P4P5_JOBS (6) at a time.
"""
import argparse
import fcntl
import functools
import hashlib
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def setting(name, default):
    """An environment variable; an empty one is not set."""
    return os.environ.get(name) or default


def count(name, default):
    """A setting that says how many: a whole number, 1 at least."""
    said = setting(name, default)
    if not re.fullmatch(r"0*[1-9][0-9]{0,3}", said):
        raise SystemExit(f"{name}={said}: how many is a whole number, 1 or more")
    return int(said)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CRATE = ROOT / "crates/sparkplug-cuda"
BUILD = Path(setting("P4P5_BUILD", HERE / "build")).absolute()  # the trees, by name; objects/; programs in bin/
NVCC = Path(setting("NVCC", "/usr/local/cuda/bin/nvcc"))
JOBS = count("P4P5_JOBS", "6")  # compilers, or parts of the tests, at once
AT_ONCE = 3  # tests, which share JOBS
CPU_SECONDS = 600  # of a process of a test. Blocks that wait for each other never stop
QUIET = Path("/tmp/sparkplug-quiet")
LANE = threading.Lock()  # of the thread that looks at it

K06 = ["k06_experts.cu", "k06_batch.cu", "k08_prefill.cu"]
S2 = {"k08_s2.cu": "kernels", "k08_s2.cuh": "kernels", "sparkplug_s2.h": "include"}
RING = {"k07_ring.cu": "kernels"}
# The crate has these patches: they are taken out of the copy that a tree begins with.
IN_CRATE = ["p4-ring-hook.patch", "p5-hook.patch"]
# tree → (files of kernels/ and where they go, patches, sources, defines)
TREES = {
    "main": ({}, [], K06, []),
    "s2": (S2, ["p5-hook.patch"], K06 + ["k08_s2.cu"], []),
    "compact": ({}, ["p4-compact.patch"], K06, ["-DSPK_K06_COMPACT=1"]),
    "ring": (RING, ["p4-ring-hook.patch"], K06 + ["k07_ring.cu"], []),
    # The same with a ring of three places, and of one: its rules are at work in every chunk of a small test.
    "ring3": (RING, ["p4-ring-hook.patch"], K06 + ["k07_ring.cu"], ["-DSPK_K07_RING=3", "-DSPK_K07_LAG=1"]),
    "ring1": (RING, ["p4-ring-hook.patch"], K06 + ["k07_ring.cu"], ["-DSPK_K07_RING=1", "-DSPK_K07_LAG=0"]),
    # A patch that no crate has: more rows than a step's in a grid that the SMs hold at once.
    "s2_grid": (S2, ["p5-hook.patch", "s2-prefill-grid.patch"], K06 + ["k08_s2.cu"], []),
}
# Trees with the kernels of another: a test calls the launchers by the other's name, and nvcc has nothing new to say.
LIKE = {"ring3": "ring", "ring1": "ring", "s2_grid": "s2"}
# test → its source, the trees it links, its options
TESTS = {
    "emulator": ("emulator", ["main"], []),
    "s2_kernels": ("s2_kernels", ["main", "s2"], []),
    "s2_grid": ("s2_kernels", ["main", "s2_grid"], ["--prefill-grid"]),
    "p4_compact": ("p4_compact", ["main", "compact"], []),
    "p4_ring": ("p4_ring", ["main", "ring"], []),
    "p4_ring3": ("p4_ring", ["main", "ring3"], []),
    "p4_ring1": ("p4_ring", ["main", "ring1"], []),
}
# What p4_order has to know about k07_ring.cu: option → its values, and the text that says so. One of them must be there.
COUNT = "  __syncthreads();\n  if (threadIdx.x == 0) atomicAdd(count, 1u);"
LEFT = "    if (atomicAdd(&p.st->left, 1u) + 1u == gridDim.x) {\n      __threadfence();\n"
PROTOCOL = {
    "announce": {"all": "{\n  __threadfence();\n" + COUNT, "zero": "{\n  if (threadIdx.x == 0) __threadfence();\n" + COUNT, "none": "{\n" + COUNT},
    "await": {"1": "  } while (!there);\n  __threadfence();\n}", "0": "  } while (!there);\n}"},
    "exit": {"1": "  if (tid == 0) {\n    __threadfence();\n" + LEFT, "0": "  if (tid == 0) {\n" + LEFT},
    "w1": {"1": "await(&p.st->free[place], kItems2 * lap, seen);\n          item_write<1>"},
    "w2": {"1": "await(&p.st->full[place], kItems1 * (lap + 1u), seen);\n          item_sums<2>"},
    "marks": {"1": "if (lap == 0) await(&p.st->marked, kMarks, seen);\n          await"},
    "early": {"0": "ch = first ? j : j - kLag;", "1": "ch = first ? j : j + 1u - kLag;"},
}
# And what it takes for granted: each count goes up through `announce`, right behind the work it stands for.
COUNTED = [
    "= kAbsent;\n      announce(&p.st->marked);",
    "item_write<1>(tot, smem, p, c, r, h);\n          announce(&p.st->full[place]);",
    "item_write<2>(tot, smem, p, c, r - kItems1, h);\n          announce(&p.st->free[place]);",
]
# Kernels with a bug put in, each of which its test must see: (what is wrong, test, file, old, new)
MUTANTS = [
    ("line kernel, W1: a far row is read as a packed one", "s2_kernels", "k08_s2.cu", "if (hi & kFar) {\n            const uint8_t* const o", "if (false) {\n            const uint8_t* const o"),
    ("line kernel, W1: groups of a far row change places", "s2_kernels", "k08_s2.cu", "(uint32_t)__ldg(o + 8) << 8 | (uint32_t)__ldg(o + 16) << 16", "(uint32_t)__ldg(o + 8) << 16 | (uint32_t)__ldg(o + 16) << 8"),
    ("line kernel, W2: a far row is read as a packed one", "s2_kernels", "k08_s2.cu", "} else if (base[h] == kFarBase) {", "} else if (false) {"),
    ("line kernel, W2: a delta of the next code line", "s2_kernels", "k08_s2.cu", "e = base[h] + w2_delta(ex[h], l);", "e = base[h] + w2_delta(ex[h], l ^ 1u);"),
    ("wide kernel, W1: a far row is read as a packed one", "s2_kernels", "k08_s2.cu", "o.far = (hi & kFar) ? w1_far<kKept<FMT>>(plane, r, lo) : nullptr;", "o.far = nullptr;"),
    ("wide kernel, W2: the deltas of the next quarter", "s2_kernels", "k08_s2.cu", "o.deltas = w2_deltas(d, part);", "o.deltas = w2_deltas(d, part ^ 1u);"),
    ("packing: a span of four counts as near", "s2_kernels", "k08_s2.cuh", "return hi - lo <= kSpan;", "return hi - lo <= kSpan + 1u;"),
    ("packing: deltas of W2 in the wrong order", "s2_kernels", "k08_s2.cuh", "(e[i + 8u] - lo) << 2 | (e[i + 16u] - lo) << 4", "(e[i + 8u] - lo) << 4 | (e[i + 16u] - lo) << 2"),
    ("K08 with packed scales takes a call whose h has too little room", "s2_kernels", "k08_s2.cu", "a->chunk_rows == 0 || a->chunk_rows >= a->rows", "true"),
    ("a group with a count below zero has routes", "s2_kernels", "k08_s2.cu", "(uint32_t)max(p.g_count[gi], 0)", "(uint32_t)p.g_count[gi]"),
    ("format 22, W1: a far row is looked for behind the S2 table", "s2_kernels", "k08_s2.cu", "kKept = FMT == X_MXFP4_S2;", "kKept = false;"),
    ("format 22, W1: a far row has the exponents of row 0", "s2_kernels", "k08_s2.cuh", "plane - kBack + r * kG1", "plane - kBack + lo * kG1"),
    ("format 22: S2 regions side by side, not a record apart", "s2_kernels", "k08_s2.cu", "FMT == X_MXFP4_S2 || plane == s1.e.rec", "plane == s1.e.rec"),
    ("format 22: records off a line boundary go to the S2 kernels", "s2_kernels", "k08_s2.cu", "return has_shape(w) && (((uintptr_t)w.dev | w.stride_bytes | w.aux) & 127u) == 0;", "return has_shape(w);"),
    ("format 22: K08 reads the scales that are not packed", "s2_kernels", "k06_experts.cu", "if (spk_s2_takes(a)) return", "if (a->experts.format == SPK_FMT_MXFP4 && spk_s2_takes(a)) return"),
    ("format 22: an S2 region in another place is taken", "s2_kernels", "k06_experts.cuh", "SPK_REQUIRE(rt, w.aux == record,", "SPK_REQUIRE(rt, true,"),
    ("a slot without a route counts as the first entry", "p4_compact", "k06_experts.cuh", "p.entry_of[i] = -1;", "p.entry_of[i] = 0;"),
    ("a row's slots are added from the last to the first", "p4_compact", "k06_experts.cu", "const int32_t e = entry[s];", "const int32_t e = entry[p.top_k - 1u - s];"),
    ("the slots are marked empty while the entries are mapped", "p4_compact", "k06_experts.cu", "if (STAGE == 1 && blockIdx.x == 0) mark_absent(p, tid);\n  __syncthreads();", "__syncthreads();\n  if (STAGE == 1 && blockIdx.x == 0) mark_absent(p, tid);"),
    ("W1 does not wait until its place has been read", "p4_ring1", "k07_ring.cu", "await(&p.st->free[place], kItems2 * lap, seen);", ""),
    ("W1 waits for one of the two that read its place", "p4_ring1", "k07_ring.cu", "await(&p.st->free[place], kItems2 * lap, seen);", "await(&p.st->free[place], lap ? kItems2 * lap - 1u : 0u, seen);"),
    ("W2 does not wait until its chunk is written", "p4_ring1", "k07_ring.cu", "await(&p.st->full[place], kItems1 * (lap + 1u), seen);", ""),
    ("W2 waits for ten of the eleven that write its chunk", "p4_ring1", "k07_ring.cu", "await(&p.st->full[place], kItems1 * (lap + 1u), seen);", "await(&p.st->full[place], kItems1 * (lap + 1u) - 1u, seen);"),
    ("the first lap does not wait for the marks in y", "p4_ring1", "k07_ring.cu", "if (lap == 0) await(&p.st->marked, kMarks, seen);", ""),
    ("a block's last count may come after the zeros", "p4_order", "k07_ring.cu", "    __threadfence();\n    if (atomicAdd(&p.st->left", "    if (atomicAdd(&p.st->left"),
    ("only the thread that counts fences before a count", "p4_order", "k07_ring.cu", "  __threadfence();\n" + COUNT, "  if (threadIdx.x == 0) __threadfence();\n" + COUNT),
    ("no fence behind a wait", "p4_order", "k07_ring.cu", "  } while (!there);\n  __threadfence();", "  } while (!there);"),
    ("W2 of a chunk comes a step too early in the queue", "p4_order", "k07_ring.cu", "ch = first ? j : j - kLag;", "ch = first ? j : j + 1u - kLag;"),
    ("the ring: a group with a count below zero has routes", "p4_ring3", "k07_ring.cu", "(uint32_t)max(p.g_count[g], 0)", "(uint32_t)p.g_count[g]"),
    ("the ring's state is not set back", "p4_ring3", "k07_ring.cu", "atomicAdd(&p.st->left, 1u) + 1u == gridDim.x", "atomicAdd(&p.st->left, 1u) == gridDim.x"),
    ("the windows are added in another order", "p4_ring3", "k07_ring.cu", "for (uint32_t w = 0; w < K / kWindow; w++) {", "for (uint32_t w = K / kWindow; w-- > 0;) {"),
    ("K08 takes a call whose h has too little room", "p4_ring3", "k06_experts.cu", "if (a->chunk_rows != 0 && a->chunk_rows < a->rows) {", "if (FMT == X_W25 && a->chunk_rows != 0 && a->chunk_rows < a->rows) {"),
]
# What a launcher file exports, renamed per tree: spk_k_mxfp4_moe is main_k_mxfp4_moe in the tree main.
EXPORTS = """spk_k_w25_decode spk_k_w25_prefill spk_k_mxfp4_moe spk_expert_batch_takes spk_expert_batch
spk_expert_reduce_launch spk_s2_takes spk_s2_experts spk_rt_s2_pack spk_expert_ring_slots
spk_expert_ring_takes spk_expert_ring spk_mxfp4_prefill_takes spk_mxfp4_prefill""".split()
TUNE = "-mcpu=native" if platform.machine() == "aarch64" else "-march=native"
# Not -Wmaybe-uninitialized: g++ does not see that a launcher leaves when expert_stages (k06_experts.cuh) has set nothing.
WARNINGS = ["-Wall", "-Wno-unknown-pragmas", "-Wno-unused-function", "-Wno-unused-variable", "-Wno-maybe-uninitialized"]
GXX = ["g++", "-std=c++17", "-O3", TUNE, "-ffp-contract=off", "-fno-strict-aliasing", *WARNINGS]
NVCC_FLAGS = ["-arch=sm_121a", "-O3", "-std=c++17", "-Xcompiler", "-fPIC", "-Xptxas", "-v"]  # build.rs, and ptxas's report


def wait_quiet():
    """The GPU lane times on this host while the flag is younger than 30 minutes."""
    told = False
    with LANE:
        while True:
            try:
                fresh = time.time() - QUIET.stat().st_mtime < 30 * 60
            except FileNotFoundError:
                return
            if not fresh:
                return
            if not told:
                print(f"waiting for {QUIET}", file=sys.stderr, flush=True)
                told = True
            time.sleep(20)


def ended(status):
    """How a process ended, in words."""
    return f"exit {status}" if status >= 0 else f"signal {-status} ({signal.strsignal(-status)})"


def process(cmd, text="", **env):
    """Runs a command that reads `text`, politely and out of a GPU's reach."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", **env}
    return subprocess.run(["nice", "-n", "15", *map(str, cmd)], input=text, capture_output=True, encoding="utf-8", errors="replace", env=env)


def run(cmd, text="", good=(0,)):
    """A step that must succeed; what it said."""
    r = process(cmd, text)
    if r.returncode not in good:
        raise SystemExit(f"$ {shlex.join(map(str, cmd))}\n{r.stdout}{r.stderr}{ended(r.returncode)}")
    return r.stdout + r.stderr


def compiler(cmd):
    """Runs a compiler of a test. What it warns of is said once, for an object that is kept is not compiled again."""
    wait_quiet()
    print(run(cmd), end="", file=sys.stderr, flush=True)


def claim():
    """BUILD for this run alone. What is in it gets deleted: it has to be a folder that proto.py made, or a new one."""
    mark = BUILD / ".proto"
    try:
        BUILD.mkdir(parents=True, exist_ok=True)
        if not mark.exists() and any(BUILD.iterdir()) and not (BUILD / "objects").is_dir():
            raise SystemExit(f"P4P5_BUILD={BUILD}: there is something in it that proto.py did not make")
        lock = mark.open("w")
    except OSError as e:
        raise SystemExit(f"P4P5_BUILD={BUILD}: {e.strerror}") from None
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise SystemExit(f"P4P5_BUILD={BUILD}: another proto.py is at work in it, and two need two folders") from None
    (BUILD / "bin").mkdir(exist_ok=True)
    return lock


def tree(name, where=None, edits=()):
    """The kernel sources of a tree, in build/<where or name>/{kernels,shim,include}; `edits`: (file, old, new)."""
    files, patches, _, _ = TREES[name]
    out = BUILD / (where or name)
    shutil.rmtree(out, ignore_errors=True)
    for d in ("kernels", "shim", "include"):
        shutil.copytree(CRATE / d, out / d)
    for f, d in files.items():
        shutil.copy(HERE / "kernels" / f, out / d)
    for p, *back in [(p, "-R") for p in IN_CRATE] + [(p,) for p in patches]:
        # No fuzz: a hunk whose surroundings have changed may land where it does not belong.
        run(["patch", *back, "-p3", "-F0", "--force", "--no-backup-if-mismatch", "-d", out, "-i", HERE / "patches" / p])
    for file, old, new in edits:
        text = (out / "kernels" / file).read_text(encoding="utf-8")
        if text.count(old) != 1:
            raise SystemExit(f"{file} has `{old}` {text.count(old)} times")
        (out / "kernels" / file).write_text(text.replace(old, new), encoding="utf-8")
    return out


def headers(files, where):
    """The kernel files `files` and the headers they include, by name."""
    files = list(files)
    for f in files:  # grows
        files += [h for h in re.findall(r'#include "(\w+\.cuh)"', (where / f).read_text(encoding="utf-8")) if h not in files]
    return files


def emulated(name, src):
    """The compilations that make a tree run in the emulator: (object, command, what it depends on, its tree)."""
    _, _, sources, defines = TREES[name]
    out = src / "emu"
    shutil.copytree(src / "shim", out / "shim")
    run([sys.executable, HERE / "emu/transpile.py", out / "kernels", *(src / "kernels" / f for f in headers(sources, src / "kernels"))])
    rename = [f"-D{e}={LIKE.get(name, name)}_{e[4:]}" for e in EXPORTS]
    shared = [*(out / "shim").iterdir(), *(src / "include").iterdir(), HERE / "emu/cuda_emu.h", *(HERE / "emu/include").iterdir()]
    jobs = []
    for s in sources:
        obj = src / (s + ".o")
        cmd = [*GXX, *defines, *rename, f"-I{HERE}/emu/include", f"-I{src}/include", f"-I{src}/kernels", "-x", "c++", "-c", out / "kernels" / s, "-o", obj]
        jobs.append((obj, cmd, [out / "kernels" / f for f in headers([s], src / "kernels")] + shared, src))
    return jobs


def common_objects(tests):
    """The emulator, the harness, and the sources of `tests`."""
    jobs = []
    needs = [HERE / "emu/cuda_emu.h", *(CRATE / "shim").iterdir(), *(CRATE / "include").iterdir()]
    needs += [f for d in ("emu/include/*.h", "tests/*.h", "kernels/*.h", "kernels/*.cuh") for f in HERE.glob(d)]
    for s in (HERE / "emu/emu.cpp", HERE / "tests/harness.cpp", *(HERE / f"tests/{t}.cpp" for t in sorted({TESTS[n][0] for n in tests}))):
        obj = BUILD / (s.name + ".o")
        cmd = [*GXX, f"-I{HERE}/emu/include", f"-I{HERE}/emu", f"-I{CRATE}/shim", f"-I{CRATE}/include", "-c", s, "-o", obj]
        jobs.append((obj, cmd, [s, *needs], BUILD))
    return jobs


@functools.cache
def gxx_version():
    return run([GXX[0], "--version"])


def compile_all(jobs):
    """Runs the compilations whose inputs changed since the last time; object → what went wrong, for those that failed.
    An object is kept by what went into it, wherever its tree lies: a mutant compiles the one file it changes."""
    wrong = {}

    def one(job):
        obj, cmd, needs, base = job
        said = [str(c).replace(str(base), "TREE") for c in cmd]
        read = sorted((f.name, hashlib.sha256(f.read_bytes()).hexdigest()) for f in needs)
        kept = BUILD / "objects" / (hashlib.sha256(repr((gxx_version(), said, read)).encode()).hexdigest() + ".o")
        if not kept.exists():
            try:
                compiler(cmd)
            except SystemExit as e:
                wrong[obj] = str(e)
                return
            kept.parent.mkdir(exist_ok=True)
            part = kept.with_suffix(f".{id(job)}")
            shutil.copy(obj, part)
            part.replace(kept)
        shutil.copy(kept, obj)

    with ThreadPoolExecutor(JOBS) as pool:
        list(pool.map(one, jobs))
    return wrong


def link(test, trees, exe, wrong):
    """The test over the objects of the trees, given as emulated() lists them; `wrong`: compile_all's."""
    objects = [*(BUILD / f"{f}.cpp.o" for f in ("emu", "harness", TESTS[test][0])), *(obj for jobs in trees for obj, *_ in jobs)]
    if said := [wrong[o] for o in objects if o in wrong]:
        raise SystemExit("\n".join(said))
    run(["g++", *objects, "-o", exe])
    return exe


def execute(exe, *args, jobs=None):
    """Runs a test; its output, its exit status, and the seconds it took."""
    wait_quiet()
    t = time.monotonic()
    r = process(["sh", "-c", f'ulimit -St {CPU_SECONDS} && exec "$@"', "sh", exe, *args], P4P5_JOBS=str(jobs or JOBS))
    out = r.stdout + r.stderr
    if out and not out.endswith("\n"):
        out += "\n"
    if r.returncode and "FAILED" not in out:
        out += f"FAILED: {Path(exe).name}, {ended(r.returncode)}\n"
    return out, r.returncode, time.monotonic() - t


def plain(test):
    """A test that needs neither kernels nor the emulator."""
    exe = BUILD / "bin" / test
    compiler([*GXX, HERE / f"tests/{test}.cpp", "-o", exe])
    return exe


def rustc():
    """The Rust compiler, or None."""
    there = Path(shutil.which("rustc") or Path.home() / ".cargo/bin/rustc")
    return there if there.exists() else None


def exhaustive(quick):
    """The packing on its own, then ADR-013's Rust code over the rows it wrote."""
    out, code, dt = execute(plain("s2_exhaustive"), BUILD / "rows.bin", BUILD / "packed.bin")
    if code:
        return out, code, dt
    if not rustc():
        return out + "SKIPPED: the comparison with ADR-013's code needs rustc\n", 0, dt
    shutil.copy(ROOT / "crates/sparkplug-mxfp4s2/src/scales.rs", BUILD / "scales.rs")
    shutil.copy(HERE / "tests/s2_cross.rs", BUILD / "s2_cross.rs")
    compiler([rustc(), "--edition", "2021", "-O", "-o", BUILD / "bin/s2_cross", BUILD / "s2_cross.rs"])
    more, code, more_dt = execute(BUILD / "bin/s2_cross", BUILD / "rows.bin", BUILD / "packed.bin")
    return out + more, code, dt + more_dt


def order(text, quick):
    """p4_order with the fences and waits that `text`, k07_ring.cu's, has."""
    said = []
    for option, values in PROTOCOL.items():
        there = [v for v, t in values.items() if t in text]
        if len(there) > 1 or (not there and len(values) > 1):
            raise SystemExit(f"k07_ring.cu: `{option}` is in no form p4_order knows. Change PROTOCOL, and the model if it has to")
        said.append(f"{option}={there[0] if there else 0}")
    for t in COUNTED:
        if t not in text:
            raise SystemExit(f"k07_ring.cu: there is no `{' '.join(t.split())}`, which p4_order takes for granted. Change COUNTED, and the model if it has to")
    return execute(BUILD / "bin/p4_order", *quick, *said)


# Tests that need no kernels in the emulator: each builds its program and runs it.
PLAIN = {
    "s2_exhaustive": exhaustive,
    "p4_layouts": lambda quick: execute(plain("p4_layouts")),
    "p4_order": lambda quick: plain("p4_order") and order((HERE / "kernels/k07_ring.cu").read_text(encoding="utf-8"), quick),
}


def not_the_crates():
    """Kernel files here that the crate has in another form: what the tests say of them is not said of the crate's."""
    there = {f: CRATE / d / f for f, d in {**S2, **RING}.items()}
    return [f for f, c in there.items() if not c.exists() or c.read_bytes() != (HERE / "kernels" / f).read_bytes()]


def test(names, quick):
    """Builds what the tests need, runs them, and says how each ended. One that cannot be built has failed."""
    names = list(dict.fromkeys(names)) or [*PLAIN, *TESTS]
    emulator = [n for n in names if n in TESTS]
    trees, no_tree = {}, {}
    for t in sorted({t for n in emulator for t in TESTS[n][1]}):
        try:
            trees[t] = emulated(t, tree(t))
        except SystemExit as e:
            no_tree[t] = str(e)
    wrong = compile_all([j for jobs in trees.values() for j in jobs] + common_objects(emulator)) if emulator else {}
    # A test waits for its longest part: several at a time fill the gap.
    at_once = min(AT_ONCE, JOBS, len(names))

    def one(n):
        try:
            if n in PLAIN:
                return PLAIN[n](["--quick"] if quick else [])
            _, needs, options = TESTS[n]
            if said := [no_tree[t] for t in needs if t in no_tree]:
                raise SystemExit("\n".join(said))
            exe = link(n, [trees[t] for t in needs], BUILD / "bin" / n, wrong)
            return execute(exe, *options, *(["--quick"] if quick else []), jobs=JOBS // at_once)
        except SystemExit as e:
            return f"FAILED: cannot be built\n{e}\n", 1, 0

    failed, skipped = [], []
    with ThreadPoolExecutor(at_once) as pool:
        for n, (out, code, dt) in zip(names, pool.map(one, names)):
            print(f"== {n} ({dt:.0f} s)\n{out}", end="", flush=True)
            if code:
                failed.append(n)
            elif "SKIPPED" in out:
                skipped.append(n)
    for f in not_the_crates():
        print(f"NOTE: kernels/{f} is not the file the crate has")
    print("FAILED: " + ", ".join(failed) if failed else f"passed, but a part of {', '.join(skipped)} was SKIPPED" if skipped else "all passed")
    return 1 if failed else 0


# The signals a test brings on itself: a fault of its own, or the limit of execute() on blocks that never stop. Any
# other is somebody's: `kill` and `timeout` send SIGTERM, a terminal SIGHUP, SIGINT and SIGQUIT, the kernel SIGKILL.
CRASHES = frozenset({signal.SIGSEGV, signal.SIGBUS, signal.SIGFPE, signal.SIGILL, signal.SIGABRT, signal.SIGTRAP, signal.SIGSYS, signal.SIGXCPU})


def verdict(out, code):
    """Whether a test saw the bug, and its words for it. A test that could not run, or that somebody killed, saw nothing."""
    if code == 0:
        return "SURVIVED", out.strip()[-200:]
    said = [line for line in out.splitlines() if "FAILED" in line or line.startswith("emulator:")]
    saw = code in (1, 70) or -code in CRASHES  # a CHECK, the emulator, or a crash
    return ("caught" if saw and said else "NOT RUN"), said[0] if said else ended(code)


def mutants(names):
    """Every bug of MUTANTS (or those of the tests `names`), one at a time, in its test's --quick form: the test must
    fail, and pass without the bug."""
    chosen = [m for m in MUTANTS if not names or m[1] in names]
    if test(sorted({m[1] for m in chosen}), quick=True):
        raise SystemExit("a test that fails without a bug says nothing about one")
    main = emulated("main", tree("main")) if any(m[1] in TESTS for m in chosen) else []
    built = []
    for i, (_, t, file, old, new) in enumerate(chosen):
        name = TESTS[t][1][1] if t in TESTS else "ring"
        src = tree(name, f"mutants/{i}", [(file, old, new)])
        built.append(emulated(name, src) if t in TESTS else (src / "kernels" / file).read_text(encoding="utf-8"))
    wrong = compile_all([j for jobs in [main, *(b for b in built if not isinstance(b, str))] for j in jobs])
    at_once = min(AT_ONCE, JOBS)

    def one(i):
        t = chosen[i][1]
        try:
            if isinstance(built[i], str):
                out, code, dt = order(built[i], ["--quick"])
            else:
                exe = link(t, [main, built[i]], BUILD / f"bin/mutant{i}", wrong)
                out, code, dt = execute(exe, *TESTS[t][2], "--quick", jobs=JOBS // at_once)
        except SystemExit as e:
            return "NOT RUN", str(e), 0
        return *verdict(out, code), dt

    caught = 0
    with ThreadPoolExecutor(at_once) as pool:
        for (what, t, *_), (how, said, dt) in zip(chosen, pool.map(one, range(len(chosen)))):
            print(f"{how:8}  {t}: {what} ({dt:.0f} s)\n              {said[:200]}", flush=True)
            caught += how == "caught"
    print(f"{caught} of {len(chosen)} caught")
    return 1 if caught < len(chosen) else 0


def lint():
    """The SASS lint of the crate's build.rs, its own code, as a filter: reads a disassembly, prints hazards, and exits
    with 1 if there are any."""
    text = (CRATE / "build.rs").read_text(encoding="utf-8")
    start, end = text.find("/// The instruction text of one `cuobjdump"), text.find("/// Disassembles a kernel object")
    if not 0 <= start < end:
        raise SystemExit("build.rs: the SASS lint is not where proto.py looks for it")
    if not rustc():
        raise SystemExit("the SASS lint of build.rs needs rustc")
    main = """fn main() {
    let sass = std::io::read_to_string(std::io::stdin()).unwrap();
    let hazards = sass_uniform_lea_hazards(&sass);
    for (f, i) in &hazards { println!("{f}: {i}"); }
    std::process::exit(!hazards.is_empty() as i32);
}
"""
    (BUILD / "sass_lint.rs").write_text(text[start:end] + main, encoding="utf-8")
    compiler([rustc(), "--edition", "2021", "-O", "-o", BUILD / "bin/sass_lint", BUILD / "sass_lint.rs"])
    return BUILD / "bin/sass_lint"


FIGURES = [re.compile(p) for p in (r"Used (\d+) registers", r"(\d+) bytes stack frame", r"(\d+) bytes spill stores", r"(\d+) bytes spill loads")]


def figures(label, source, log):
    """The rows of ptxas's report, demangled: (tree, file, kernel, registers, bytes of stack, spill stores, spill loads)."""
    rows = []
    for part in log.split("Compiling entry function '")[1:]:
        name = re.sub(r"\((?:int|unsigned int)\)|<unnamed>::|void ", "", part.split("'")[0]).split("(")[0]
        found = [f.search(part) for f in FIGURES]
        if not all(found):
            raise SystemExit(f"{source}: ptxas does not give all figures of {name}\n{part}")
        rows.append((label, source, name, *(int(m[1]) for m in found)))
    if not rows:
        raise SystemExit(f"{source}: no kernel in ptxas's report\n{log}")
    return rows


def nvcc(label, src, source, defines, lint_exe):
    """One kernel file through nvcc: its rows of the report, the lint's words, seconds, and its machine code."""
    obj = BUILD / "nvcc" / f"{label}-{source}.o"
    wait_quiet()
    t = time.monotonic()
    log = run([NVCC, *NVCC_FLAGS, *defines, f"-I{src}/include", f"-I{src}/shim", f"-I{src}/kernels", "-c", src / "kernels" / source, "-o", obj])
    dt = time.monotonic() - t
    sass = run([NVCC.with_name("cuobjdump"), "-sass", obj])
    if "Function :" not in sass:
        raise SystemExit(f"{source}: cuobjdump finds no kernel in the object\n{sass}")
    hazards = run([lint_exe], text=sass, good=(0, 1)).strip()
    return figures(label, source, run([NVCC.with_name("cu++filt")], text=log)), hazards, dt, sass


def write(path, text):
    """A file as a whole, or as it was."""
    part = path.with_name(f".{path.name}.{os.getpid()}")
    try:
        part.write_text(text, encoding="utf-8")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def compile_report(log):
    """Compiles main's K06 files and every prototype for sm_121a and prints what ptxas says of each kernel."""
    (BUILD / "nvcc").mkdir(exist_ok=True)
    version = re.search(r"release .*", run([NVCC, "--version"]))
    if not version:
        raise SystemExit(f"{NVCC} does not say which release it is")
    lint_exe = lint()
    work = []
    for name, (_, _, sources, defines) in TREES.items():
        if name in LIKE:
            continue
        src = tree(name)
        work += [(name, src, s, defines) for s in sources if name in ("main", "compact") or s != "k06_batch.cu"]
        if name == "compact":
            work += [("compact=0", src, s, []) for s in sources]
    with ThreadPoolExecutor(JOBS) as pool:
        done = list(pool.map(lambda w: nvcc(*w, lint_exe), work))
    lines = [f"nvcc -c {' '.join(NVCC_FLAGS)}  ({version[0]}); compile only, nothing was run on a GPU", ""]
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
    changed = [s for s in K06 if code["main", s] != code["compact=0", s]]
    for s in K06:
        lines.append(f"{s}: with SPK_K06_COMPACT=0 the machine code is {'NOT main’s' if s in changed else 'main’s, instruction for instruction'}")
    lines.append("compile time: " + ", ".join(f"{w[0]}/{w[2]} {d[2]:.1f} s" for w, d in zip(work, done)))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if log:
        write(log, text)
    return 1 if hazards or changed else 0


def log_file(name):
    """An argument that names a file to write: known to be possible before the work, not after it."""
    path = Path(name).absolute()
    if path.is_dir() or not path.parent.is_dir() or not os.access(path.parent, os.W_OK):
        raise argparse.ArgumentTypeError(f"cannot write {name}")
    return path


def main(argv):
    # A parent may ignore SIGCHLD, and pass that on: then every process here would seem to have succeeded.
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    ap = argparse.ArgumentParser(prog="proto.py", usage="proto.py {test,mutants,compile} …", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["test", "mutants", "compile"], help="`proto.py COMMAND --help` lists its arguments")
    command = ap.parse_args(argv[:1]).command
    ap = argparse.ArgumentParser(prog=f"proto.py {command}")
    if command == "compile":
        ap.add_argument("--log", type=log_file, metavar="FILE", help="write the report here too")
        a = ap.parse_args(argv[1:])
        with claim():
            return compile_report(a.log)
    known = [*PLAIN, *TESTS] if command == "test" else sorted({m[1] for m in MUTANTS})
    ap.add_argument("names", nargs="*", metavar="NAME", help=f"all, or some of {', '.join(known)}")
    if command == "test":
        ap.add_argument("--quick", action="store_true", help="the same tests, smaller")
    a = ap.parse_intermixed_args(argv[1:])
    if unknown := [n for n in a.names if n not in known]:
        ap.error(f"no such test: {', '.join(unknown)}. There are {', '.join(known)}")
    with claim():
        return test(a.names, a.quick) if command == "test" else mutants(a.names)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
