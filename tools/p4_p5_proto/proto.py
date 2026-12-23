#!/usr/bin/env python3
"""Builds and checks the prototypes of docs/P4_P5_SPECS.md. No GPU: nothing here runs a CUDA binary.

    proto.py test [--quick] [NAME …]   the CPU tests: kernels transpiled, compiled with g++, run by the emulator
    proto.py mutants                   the tests on kernels with a bug put in, one at a time: every one must fail
    proto.py compile [--log FILE]      nvcc -c for sm_121a: registers, spills, stack, and the SASS lint of build.rs

A tree is the kernel sources of crates/sparkplug-cuda as they were before the two leads, with some of patches/
applied; the tests link one build of each tree they compare. Everything is made in build/ (P4P5_BUILD), nothing in
the crate; two runs at once need two of these. Every step that loads the machine first waits for the GPU lane
(/tmp/sparkplug-quiet) and runs at nice 15, P4P5_JOBS (6) at a time.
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
JOBS = int(os.environ.get("P4P5_JOBS", "6"))  # compilers, and parts of the tests, at once
AT_ONCE = 3  # tests, which share JOBS
QUIET = Path("/tmp/sparkplug-quiet")

K06 = ["k06_experts.cu", "k06_batch.cu"]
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
}
# test → its source, and the trees it links
TESTS = {
    "emulator": ("emulator", ["main"]),
    "s2_kernels": ("s2_kernels", ["main", "s2"]),
    "p4_compact": ("p4_compact", ["main", "compact"]),
    "p4_ring": ("p4_ring", ["main", "ring"]),
    "p4_ring3": ("p4_ring", ["main", "ring3"]),
    "p4_ring1": ("p4_ring", ["main", "ring1"]),
}
# What p4_order has to know about k07_ring.cu: option → its values, and the text that says so. One of them must be there.
COUNT = "  __syncthreads();\n  if (threadIdx.x == 0) atomicAdd(count, 1u);"
PROTOCOL = {
    "announce": {"all": "{\n  __threadfence();\n" + COUNT, "zero": "{\n  if (threadIdx.x == 0) __threadfence();\n" + COUNT, "none": "{\n" + COUNT},
    "await": {"1": "  } while (!there);\n  __threadfence();\n}", "0": "  } while (!there);\n}"},
    "exit": {"1": "  if (tid == 0) {\n    __threadfence();\n    if (atomicAdd(&p.st->left, 1u)", "0": "  if (tid == 0) {\n    if (atomicAdd(&p.st->left, 1u)"},
    "w1": {"1": "await(&p.st->free[place], kItems2 * lap, seen);\n          item_write<1>"},
    "w2": {"1": "await(&p.st->full[place], kItems1 * (lap + 1u), seen);\n          item_sums<2>"},
    "marks": {"1": "if (lap == 0) await(&p.st->marked, kMarks, seen);\n          await"},
    "early": {"0": "ch = first ? j : j - kLag;", "1": "ch = first ? j : j + 1u - kLag;"},
}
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
    ("the ring's state is not set back", "p4_ring3", "k07_ring.cu", "atomicAdd(&p.st->left, 1u) + 1u == gridDim.x", "atomicAdd(&p.st->left, 1u) == gridDim.x"),
    ("the windows are added in another order", "p4_ring3", "k07_ring.cu", "for (uint32_t w = 0; w < K / kWindow; w++) {", "for (uint32_t w = K / kWindow; w-- > 0;) {"),
    ("K08 takes a call whose h has too little room", "p4_ring3", "k06_experts.cu", "if (a->chunk_rows != 0 && a->chunk_rows < a->rows) {", "if (FMT == X_W25 && a->chunk_rows != 0 && a->chunk_rows < a->rows) {"),
]
# What a launcher file exports, renamed per tree: spk_k_mxfp4_moe is main_k_mxfp4_moe in the tree main.
EXPORTS = """spk_k_w25_decode spk_k_w25_prefill spk_k_mxfp4_moe spk_expert_batch_takes spk_expert_batch
spk_expert_reduce_launch spk_s2_takes spk_s2_experts spk_rt_s2_pack spk_expert_ring_slots
spk_expert_ring_takes spk_expert_ring""".split()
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
        run(["patch", *back, "-p3", "--no-backup-if-mismatch", "-d", out, "-i", HERE / "patches" / p])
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
    """The compilations that make a tree run in the emulator: (object, command, what it depends on, its tree)."""
    _, _, sources, defines = TREES[name]
    out = src / "emu"
    shutil.copytree(src / "shim", out / "shim")
    run([sys.executable, HERE / "emu/transpile.py", out / "kernels", *(src / "kernels" / f for f in headers(sources, src / "kernels"))])
    prefix = "ring" if name.startswith("ring") else name
    rename = [f"-D{e}={prefix}_{e[4:]}" for e in EXPORTS]
    shared = [*(out / "shim").iterdir(), *(src / "include").iterdir(), HERE / "emu/cuda_emu.h"]
    jobs = []
    for s in sources:
        obj = src / (s + ".o")
        cmd = [*GXX, *defines, *rename, f"-I{HERE}/emu/include", f"-I{src}/include", f"-I{src}/kernels", "-x", "c++", "-c", out / "kernels" / s, "-o", obj]
        jobs.append((obj, cmd, [out / "kernels" / f for f in headers([s], src / "kernels")] + shared, src))
    return jobs


def common_objects(tests):
    """The emulator, the harness, and the sources of `tests`."""
    jobs = []
    needs = [HERE / "emu/cuda_emu.h", CRATE / "shim/rt_internal.h", CRATE / "include/sparkplug_cuda.h"]
    needs += [f for d in ("tests/*.h", "kernels/*.h", "kernels/*.cuh") for f in HERE.glob(d)]
    for s in (HERE / "emu/emu.cpp", HERE / "tests/harness.cpp", *(HERE / f"tests/{t}.cpp" for t in sorted({TESTS[n][0] for n in tests}))):
        obj = BUILD / (s.name + ".o")
        cmd = [*GXX, f"-I{HERE}/emu/include", f"-I{HERE}/emu", f"-I{CRATE}/shim", f"-I{CRATE}/include", "-c", s, "-o", obj]
        jobs.append((obj, cmd, [s, *needs], BUILD))
    return jobs


def compile_all(jobs):
    """Runs the compilations whose inputs changed since the last time. An object is kept by what went into it,
    wherever its tree lies: a mutant compiles the one file it changes."""
    def one(job):
        obj, cmd, needs, base = job
        said = repr([str(c).replace(str(base), "TREE") for c in cmd])
        key = hashlib.sha256(said.encode() + b"".join(hashlib.sha256(f.read_bytes()).digest() for f in sorted(needs, key=lambda f: f.name))).hexdigest()
        kept = BUILD / "objects" / (key + ".o")
        if not kept.exists():
            wait_quiet()
            run(cmd)
            kept.parent.mkdir(exist_ok=True)
            shutil.copy(obj, kept.with_suffix(f".{os.getpid()}-{id(job)}"))
            kept.with_suffix(f".{os.getpid()}-{id(job)}").rename(kept)
        shutil.copy(kept, obj)

    with ThreadPoolExecutor(JOBS) as pool:
        list(pool.map(one, jobs))


def link(test, trees, exe):
    """The test over the objects of the trees, given as emulated() lists them."""
    source, _ = TESTS[test]
    run(["g++", *(BUILD / f"{f}.cpp.o" for f in ("emu", "harness", source)), *(obj for jobs in trees for obj, *_ in jobs), "-o", exe])
    return exe


def execute(exe, *args, jobs=JOBS):
    """Runs a test; its output, and whether it passed."""
    wait_quiet()
    t = time.time()
    r = subprocess.run(["nice", "-n", "15", str(exe), *args], capture_output=True, text=True, env={**os.environ, "P4P5_JOBS": str(jobs)})
    return r.stdout + r.stderr, r.returncode, time.time() - t


def plain(test):
    """A test that needs neither kernels nor the emulator."""
    exe = BUILD / test
    wait_quiet()
    run([*GXX, HERE / f"tests/{test}.cpp", "-o", exe])
    return exe


def exhaustive(quick):
    """The packing on its own, then ADR-013's Rust code over the rows it wrote."""
    out, code, dt = execute(plain("s2_exhaustive"), BUILD / "rows.bin", BUILD / "packed.bin")
    if code:
        return out, code, dt
    rustc = shutil.which("rustc") or Path.home() / ".cargo/bin/rustc"
    if not Path(rustc).exists():
        return out + "SKIPPED: the comparison with ADR-013's code needs rustc\n", 0, dt
    shutil.copy(ROOT / "crates/sparkplug-mxfp4s2/src/scales.rs", BUILD / "scales.rs")
    shutil.copy(HERE / "tests/s2_cross.rs", BUILD / "s2_cross.rs")
    run([rustc, "--edition", "2021", "-O", "-o", BUILD / "s2_cross", BUILD / "s2_cross.rs"])
    more, code, more_dt = execute(BUILD / "s2_cross", BUILD / "rows.bin", BUILD / "packed.bin")
    return out + more, code, dt + more_dt


def order(text, quick):
    """p4_order with the fences and waits that `text`, k07_ring.cu's, has."""
    said = []
    for option, values in PROTOCOL.items():
        there = [v for v, t in values.items() if t in text]
        if len(there) > 1 or (not there and len(values) > 1):
            raise SystemExit(f"k07_ring.cu: `{option}` is in no form p4_order knows. Change PROTOCOL, and the model if it has to")
        said.append(f"{option}={there[0] if there else 0}")
    return execute(BUILD / "p4_order", *quick, *said)


# Tests that need no kernels in the emulator: each builds its program and runs it.
PLAIN = {
    "s2_exhaustive": exhaustive,
    "p4_layouts": lambda quick: execute(plain("p4_layouts")),
    "p4_order": lambda quick: plain("p4_order") and order((HERE / "kernels/k07_ring.cu").read_text(), quick),
}


def test(args):
    quick = ["--quick"] if "--quick" in args else []
    names = [a for a in args if a != "--quick"] or [*PLAIN, *TESTS]
    unknown = [n for n in names if n not in PLAIN and n not in TESTS]
    if unknown:
        raise SystemExit(f"no such test: {', '.join(unknown)}. There are {', '.join([*PLAIN, *TESTS])}")
    BUILD.mkdir(parents=True, exist_ok=True)
    emulator = [n for n in names if n in TESTS]
    trees = {t: emulated(t, tree(t)) for t in sorted({t for n in emulator for t in TESTS[n][1]})}
    if emulator:
        compile_all([j for jobs in trees.values() for j in jobs] + common_objects(emulator))
    # A test waits for its longest part: several at a time fill the gap.
    at_once = min(AT_ONCE, len(names))

    def one(n):
        if n in PLAIN:
            return PLAIN[n](quick)
        return execute(link(n, [trees[t] for t in TESTS[n][1]], BUILD / n), *quick, jobs=max(JOBS // at_once, 1))

    failed = []
    with ThreadPoolExecutor(at_once) as pool:
        for n, (out, code, dt) in zip(names, pool.map(one, names)):
            print(f"== {n} ({dt:.0f} s)\n{out}", end="", flush=True)
            if code:
                failed.append(n)
    print("FAILED: " + ", ".join(failed) if failed else "all passed")
    return 1 if failed else 0


def mutants(args):
    """Every bug of MUTANTS, one at a time, in its test's --quick form: the test must fail."""
    BUILD.mkdir(parents=True, exist_ok=True)
    tests = sorted({m[1] for m in MUTANTS} & set(TESTS))
    main = emulated("main", tree("main"))
    plain("p4_order")
    built = []
    for i, (_, t, file, old, new) in enumerate(MUTANTS):
        name = TESTS[t][1][1] if t in TESTS else "ring"
        src = tree(name, f"mutants/{i}", [(file, old, new)])
        built.append(emulated(name, src) if t in TESTS else (src / "kernels" / file).read_text())
    compile_all([j for jobs in [main, *(b for b in built if not isinstance(b, str))] for j in jobs] + common_objects(tests))

    def one(i):
        if isinstance(built[i], str):
            out, code, dt = order(built[i], ["--quick"])
        else:
            out, code, dt = execute(link(MUTANTS[i][1], [main, built[i]], BUILD / f"mutants/{i}/test"), "--quick", jobs=max(JOBS // AT_ONCE, 1))
        said = [line for line in out.splitlines() if "FAILED" in line or line.startswith("emulator:")]
        return code != 0, said[0] if said else out.strip()[-200:], dt

    survived = 0
    with ThreadPoolExecutor(AT_ONCE) as pool:
        for (what, t, *_), (caught, said, dt) in zip(MUTANTS, pool.map(one, range(len(MUTANTS)))):
            print(f"{'caught  ' if caught else 'SURVIVED'}  {t}: {what} ({dt:.0f} s)\n              {said[:200]}", flush=True)
            survived += not caught
    print(f"{len(MUTANTS) - survived} of {len(MUTANTS)} caught")
    return 1 if survived else 0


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
        if name in ("ring3", "ring1"):
            continue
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
    commands = {"test": test, "mutants": mutants, "compile": compile_report}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        raise SystemExit(__doc__)
    sys.exit(commands[sys.argv[1]](sys.argv[2:]))
