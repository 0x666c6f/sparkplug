#!/usr/bin/env python3
"""Tests of limits.py. The main one runs the real launchers.

The launch code of crates/sparkplug-cuda is ordinary host code: which kernel, which grid and how much
shared memory are decided on the CPU, and only the call into the CUDA runtime needs a device. RECORDER
below stands in for that runtime: it writes down each launch and starts nothing. The test compiles the
kernel sources with nvcc, links them against it, and compares every launch of every launcher with
limits.py, on the model's geometry, the tiny fixture's and random ones. RECORDER is C++ because it has
to link with the launchers; it is a test aid, and without nvcc these tests are skipped.
"""
import contextlib
import io
import random
import re
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import limits  # noqa: E402
import plan  # noqa: E402
from lab import CUDA_CRATE, kernel_name, wait_until_quiet_flag_clears  # noqa: E402
from limits import NANO, DoesNotFit, Geometry, Matrix  # noqa: E402
from report import MAX_JOBS, CannotMeasure, Toolchain, parse_ptxas, sources  # noqa: E402

TINY = Geometry(64, 512, 256, 128, 2, 32, 2, 16, 16, 4, 16, 8, 3, 8, 2, 128, 64)  # crates/sparkplug-format/src/fixture.rs

RECORDER = r'''
#include "rt_internal.h"
#include "sparkplug_m2.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>

/* The launchers' host code against a CUDA runtime that only writes down what it is asked to launch. */
static struct Kernel { const void* host; const char* name; int opt_in; int registers; } kernels[256];
static int n_kernels;
static Kernel* find(const void* host) {
  for (int i = 0; i < n_kernels; i++)
    if (kernels[i].host == host) return &kernels[i];
  std::fprintf(stderr, "a launch of a kernel nobody registered\n");
  std::exit(3);
}
static void record(const void* host, dim3 g, dim3 b, size_t smem) {
  const Kernel* k = find(host);
  std::printf("%s %u %u %u %u %zu %d\n", k->name, g.x, g.y, g.z, b.x * b.y * b.z, smem, k->opt_in);
}
static dim3 pushed_grid, pushed_block;
static size_t pushed_smem;

extern "C" {
void** __cudaRegisterFatBinary(void*) { static void* h; return &h; }
void __cudaRegisterFatBinaryEnd(void**) {}
void __cudaUnregisterFatBinary(void**) {}
void __cudaRegisterFunction(void**, const char* host, char*, const char* name, int, void*, void*, void*, void*, int*) { kernels[n_kernels++] = {host, name, 0, 0}; }
unsigned __cudaPushCallConfiguration(dim3 g, dim3 b, size_t smem, cudaStream_t) { pushed_grid = g, pushed_block = b, pushed_smem = smem; return 0; }
cudaError_t __cudaPopCallConfiguration(dim3* g, dim3* b, size_t* smem, void*) { *g = pushed_grid, *b = pushed_block, *smem = pushed_smem; return cudaSuccess; }
cudaError_t __cudaGetKernel(const void** k, const void* host) { *k = host; return cudaSuccess; }
cudaError_t __cudaLaunchKernel(const void* k, dim3 g, dim3 b, void**, size_t smem, cudaStream_t) { record(k, g, b, smem); return cudaSuccess; }
cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t* c, const void* host, void**) { record(host, c->gridDim, c->blockDim, c->dynamicSmemBytes); return cudaSuccess; }
cudaError_t cudaFuncSetAttribute(const void* host, cudaFuncAttribute, int value) { find(host)->opt_in = value; return cudaSuccess; }
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* n, const void* host, int threads, size_t smem, unsigned) {
  /* M0_NOTES.md: 65,536 registers, 1,536 threads and 102,400 B of shared memory per SM. */
  const int regs = (find(host)->registers + 7) / 8 * 8, by_smem = (int)(102400 / ((smem + 1024 + 511) / 512 * 512));
  *n = 65536 / (regs * threads);
  if (1536 / threads < *n) *n = 1536 / threads;
  if (by_smem < *n) *n = by_smem;
  return cudaSuccess;
}
const char* cudaGetErrorString(cudaError_t) { return "?"; }
cudaError_t cudaGetLastError(void) { return cudaSuccess; }
cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind) { return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
}
SpkStatus spk_fail(SpkRt* rt, SpkStatus st, const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(rt->err, sizeof rt->err, fmt, ap);
  va_end(ap);
  return st;
}
SpkStatus spk_launched(SpkRt*, const char*) { return SPK_OK; }

static uint32_t u() {
  unsigned v;
  if (std::scanf("%u", &v) != 1) std::exit(4);
  return v;
}
/* Nothing here is read: an address of its own for every buffer, on a page boundary. */
static void* mem() {
  static uintptr_t at = 1ull << 32;
  return (void*)(at += 1ull << 32);
}
static uint64_t up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }
static SpkWeight weight(uint32_t fmt, uint32_t n, uint32_t k) {
  SpkWeight w = {};
  w.dev = mem(), w.format = fmt, w.n = n, w.k = k;
  if (fmt == SPK_FMT_INT4G32_T16) w.stride_bytes = up(k / 32 * 296ull, 128);
  else if (fmt == SPK_FMT_MXFP8_T16) w.stride_bytes = up(k / 32 * 528ull, 128);
  else w.stride_bytes = 2ull * k;
  w.bytes = fmt == SPK_FMT_RAW_BF16 ? 2ull * n * k : n / 16 * w.stride_bytes;
  return w;
}
static SpkHeadArgs head(uint32_t v, uint32_t d, uint32_t rows, uint32_t entry_rows, uint32_t cap) {
  SpkHeadArgs a = {};
  a.head = weight(SPK_FMT_INT4G32_T16, v, d);
  a.q2_codes = weight(SPK_FMT_Q2G64_CODES, v / 16, d / 64), a.q2_codes.bytes = (uint64_t)v * d / 4;
  a.q2_params = weight(SPK_FMT_Q2G64_PARAMS, v / 16, d / 64), a.q2_params.bytes = (uint64_t)v * d / 16;
  a.x = mem(), a.approx = mem(), a.logits = mem(), a.cand_ids = (uint32_t*)mem(), a.cand_logits = (float*)mem(), a.argmax_out = (uint32_t*)mem();
  a.ctl = (SpkStepCtl*)mem();
  a.margin = 1.0f, a.rows = rows, a.cap = cap, a.min_rank = 16, a.entry_rows = entry_rows, a.row_sel = SPK_ROWS_ALL;
  return a;
}

static SpkStatus call(SpkRt* rt, const char* op) {
  if (!std::strcmp(op, "embed")) {
    SpkEmbedGatherArgs a = {};
    a.rows = u(), a.d_model = u();
    a.table = weight(SPK_FMT_RAW_BF16, 1024, a.d_model), a.ids = (const uint32_t*)mem(), a.streams = mem();
    return spk_k_embed_gather(rt, &a);
  }
  if (!std::strcmp(op, "norm")) {
    SpkResidNormArgs a = {};
    a.rows = u(), a.d_model = u(), a.ops = SPK_RN_PLAIN;
    a.plain_in = mem(), a.weight_a = mem(), a.out_a = mem();
    return spk_k_resid_norm(rt, &a);
  }
  if (!std::strcmp(op, "linear")) {
    SpkLinearArgs a = {};
    const uint32_t fmt = u(), n = u(), k = u();
    a.w = weight(fmt, n, k), a.x = mem(), a.y = mem(), a.add = mem(), a.ctl = (const SpkStepCtl*)mem();
    a.epilogue = u(), a.rows = u();
    const uint32_t steps = u();
    a.row_sel = u() ? SPK_ROWS_COMMIT : SPK_ROWS_ALL, a.ksplit = u();
    return steps ? spk_k_linear_decode(rt, &a) : spk_k_linear_prefill(rt, &a);
  }
  if (!std::strcmp(op, "router")) {
    SpkRouterArgs a = {};
    const uint32_t e = u(), d = u();
    a.gate = weight(SPK_FMT_RAW_BF16, e, d), a.top_k = u(), a.rows = u(), a.entry_rows = u();
    a.bias = mem(), a.x = mem(), a.logits = mem(), a.ids = mem(), a.weights = mem(), a.groups = mem(), a.row_sel = SPK_ROWS_ALL;
    return spk_k_router_topk(rt, &a);
  }
  if (!std::strcmp(op, "experts") || !std::strcmp(op, "sparse")) {
    SpkExpertArgs a = {};
    const uint32_t family = op[0] == 's' ? 0 : u(), nm = u(), kl = u(), e = u();
    a.rows = u(), a.top_k = u();
    const bool w25 = family == 6 || family == 7;
    const uint64_t codes = (uint64_t)nm * kl / (w25 ? 4 : 2), s = w25 ? (uint64_t)nm * (kl / 64) * 2 + (uint64_t)kl * (nm / 64) * 2 : (uint64_t)nm * (kl / 32) + (uint64_t)kl * (nm / 32);
    a.experts = weight(w25 ? SPK_FMT_W25Q2 : SPK_FMT_MXFP4, nm, kl);
    a.experts.stride_bytes = 2 * codes + s;
    if (family == 0) a.experts.format = SPK_M2_FMT_MXFP4_W2T, a.experts.stride_bytes = codes + (uint64_t)(nm / 32) * kl;
    a.experts.bytes = a.experts.stride_bytes * e;
    a.a = mem(), a.groups = mem(), a.h = mem(), a.y = mem(), a.out = mem(), a.latent_norm_weight = mem(), a.chunk_rows = a.rows;
    return family == 6 ? spk_k_w25_decode(rt, &a) : family == 7 ? spk_k_w25_prefill(rt, &a) : family == 8 ? spk_k_mxfp4_moe(rt, &a) : spk_m2_mxfp4_w2_sparse(rt, &a);
  }
  if (!std::strcmp(op, "gdp")) {
    SpkGdpDecodeArgs a = {};
    a.rows = u(), a.entry_rows = u(), a.flags = u() ? SPK_GDP_FACTOR_COMMIT : 0;
    a.heads = u(), a.key_dim = u(), a.value_dim = u(), a.householder = u(), a.d_model = u();
    a.u = mem(), a.x = mem(), a.out = mem(), a.decay_beta = mem(), a.conv = mem(), a.decay_params = mem(), a.o_norm_weight = mem(), a.records = mem();
    a.ctl = (const SpkStepCtl*)mem(), a.slot = (const SpkSlotView*)mem();
    return spk_k_gdp_decode(rt, &a);
  }
  if (!std::strcmp(op, "gdp_prefill")) {
    SpkGdpPrefillArgs a = {};
    a.rows = u(), a.heads = u(), a.key_dim = u(), a.value_dim = u(), a.householder = u(), a.d_model = u();
    a.u = mem(), a.x = mem(), a.out = mem(), a.decay_beta = mem(), a.conv = mem(), a.decay_params = mem(), a.o_norm_weight = mem(), a.records = mem();
    a.slot = (const SpkSlotView*)mem();
    return spk_k_gdp_prefill(rt, &a);
  }
  if (!std::strcmp(op, "dsa")) {
    SpkDsaIndexArgs a = {};
    a.ops = u() ? SPK_DSA_TOPK : SPK_DSA_APPEND, a.rows = u(), a.entry_rows = u(), a.from_ctl = u(), a.start_position = u();
    a.q_heads = u(), a.head_dim = u(), a.idx_heads = u(), a.idx_dim = u(), a.topk = u();
    const uint32_t d = u();
    a.scores_rows = u(), a.scores_stride = u();
    a.wk_wp = weight(SPK_FMT_RAW_BF16, a.idx_heads + a.idx_dim, d);
    a.qkv = mem(), a.x = mem(), a.q_idx = mem(), a.q_norm = mem(), a.k_norm = mem(), a.head_w = mem(), a.x_ln = mem(), a.sel = mem(), a.scores = mem();
    a.ctl = (const SpkStepCtl*)mem(), a.slot = (const SpkSlotView*)mem(), a.row_sel = SPK_ROWS_ALL;
    return spk_k_dsa_index(rt, &a);
  }
  if (!std::strcmp(op, "smqa")) {
    SpkSmqaArgs a = {};
    a.rows = u(), a.entry_rows = u(), a.heads = u(), a.head_dim = u(), a.topk = u(), a.parts_floats = u();
    a.parts = a.parts_floats ? mem() : nullptr, a.row_sel = SPK_ROWS_ALL;
    a.qkv = mem(), a.sel = mem(), a.out = mem(), a.ctl = (const SpkStepCtl*)mem(), a.slot = (const SpkSlotView*)mem();
    return spk_k_smqa_attend(rt, &a);
  }
  if (!std::strcmp(op, "head") || !std::strcmp(op, "draft")) {
    const uint32_t v = u(), d = u(), rows = u(), entry_rows = u(), cap = u(), full = u();
    SpkHeadArgs a = head(v, d, rows, entry_rows, cap);
    const bool draft = op[0] == 'd';
    if (full) a.ops = SPK_HEAD_FULL | (draft ? SPK_HEAD_ARGMAX : 0);
    else a.ops = SPK_HEAD_SCREEN | SPK_HEAD_RESCORE | (draft ? SPK_HEAD_ARGMAX : 0), a.reserved = draft ? SPK_M2_HEAD_DRAFT : 0;
    if (draft) a.ctl = nullptr;
    return spk_k_head_screen(rt, &a);
  }
  if (!std::strcmp(op, "sample")) {
    SpkSampleArgs a = {};
    a.rows = u(), a.vocab = u();
    const uint32_t from_logits = u();
    a.ctl = (SpkStepCtl*)mem(), a.sampled = (uint32_t*)mem(), a.logits = mem(), a.ops = SPK_SV_SAMPLE | SPK_SV_VERIFY, a.cap = 512, a.ring_entries = 4;
    if (!from_logits) a.cand_ids = (const uint32_t*)mem(), a.cand_logits = (const float*)mem();
    return spk_k_sample_verify(rt, &a);
  }
  if (!std::strcmp(op, "glue")) {
    SpkSgArgs a = {};
    a.entries = u(), a.k = 2, a.ctls = (decltype(a.ctls))mem(), a.batch = (decltype(a.batch))mem(), a.entry_slots = (decltype(a.entry_slots))mem();
    SPK_TRY(spk_sg_begin(rt, &a));
    return spk_sg_end(rt, &a);
  }
  std::fprintf(stderr, "no such call: %s\n", op);
  std::exit(5);
}

int main() {
  static SpkRt rt;
  rt.sm_count = (int)u();
  rt.linear_parts[0] = mem(), rt.linear_parts[1] = mem(), rt.pick_parts = mem(), rt.screen_scratch = mem(), rt.expert_next = mem();
  static char name[4096];
  for (uint32_t n = u(); n > 0; n--) {
    if (std::scanf("%4095s", name) != 1) return 4;
    const int regs = (int)u();
    for (int i = 0; i < n_kernels; i++)
      if (!std::strcmp(kernels[i].name, name)) kernels[i].registers = regs;
  }
  while (std::scanf("%4095s", name) == 1) {
    rt.err[0] = 0;
    const int st = (int)call(&rt, name);
    std::printf("status %d %s\n", st, rt.err);
  }
  return 0;
}
'''


class Recorder:
    """The launchers, linked with RECORDER into a program that reads calls and prints launches."""

    def __init__(self, folder):
        self.program = Path(folder) / "launchers"
        tools = Toolchain()
        tools.version()
        source = Path(folder) / "recorder.cpp"
        source.write_text(RECORDER)

        def build(src):
            obj = Path(folder) / (src.stem + ".o")
            if src.suffix == ".cu":
                return obj, parse_ptxas(tools.compile(src, obj, "-c"))
            argv = [tools.nvcc, "-std=c++17", "-Iinclude", "-Ishim", "-Ikernels", "-c", src, "-o", obj]
            self._must(tools.run(argv, cwd=CUDA_CRATE))
            return obj, {}

        # The streaming probe launches one kernel with a grid its caller chooses, and needs the runtime.
        srcs = [source] + [s for s in sources() if s.name != "stream.cu"]
        with ThreadPoolExecutor(MAX_JOBS) as pool:
            built = list(pool.map(build, srcs))
        self._must(tools.run([tools.nvcc, "-cudart=none", *(obj for obj, _ in built), "-o", self.program]))
        numbers = {m: k for _, kernels in built for m, k in kernels.items()}
        self.names = dict(zip(numbers, map(kernel_name, tools.demangle(list(numbers)))))
        # The registers of this source, whatever budget.json says: that is report.py's to compare.
        limits.load({"": {self.names[m]: k for m, k in numbers.items()}})
        self.tools = tools

    @staticmethod
    def _must(done):
        if done.returncode:
            raise CannotMeasure(done.stderr or done.stdout)

    def run(self, calls, sm_count=48):
        """[(launches, status, message)] of the calls, each a line of words."""
        registers = [(m, limits.compiled(name)["registers"]) for m, name in self.names.items()]
        text = "\n".join([str(sm_count), str(len(registers)), *(f"{m} {r}" for m, r in registers), *calls]) + "\n"
        done = self.tools.run([self.program], input=text)
        self._must(done)
        out, launches = [], []
        for line in done.stdout.splitlines():
            words = line.split(" ")
            if words[0] == "status":
                out.append((launches, int(words[1]), " ".join(words[2:])))
                launches = []
            else:
                x, y, z, threads, dynamic, opt_in = map(int, words[1:])
                launches.append(limits.Launch(self.names[words[0]], (x, y, z), threads, dynamic, opt_in))
        return out


def setUpModule():
    global recorder, unavailable, folder
    recorder, unavailable, folder = None, None, tempfile.TemporaryDirectory(prefix="kernel-lab-")
    try:
        Toolchain().version()
    except CannotMeasure as e:
        unavailable = str(e)
        print(f"skipped: the comparison with the real launchers ({unavailable})", file=sys.stderr)
        return
    wait_until_quiet_flag_clears()
    recorder = Recorder(folder.name)


def tearDownModule():
    folder.cleanup()


EPILOGUES = {"none": 0, "wht64": 3, "f32": 4, "half": 5}
FORMATS = {"int4": 16, "mxfp8": 17, "bf16": 1}


def linear_call(m, rows, steps=True, commit=False, hint=1):
    line = f"linear {FORMATS[m.fmt]} {m.n} {m.k} {EPILOGUES['wht64' if m.wht64 else 'none']} {rows} {int(steps)} {int(commit)} {hint}"
    return line, lambda: limits.linear(m, rows, steps, commit, hint)


def step_calls(g):
    """Every launcher of a step at every number of rows it may get, as (line for the recorder, the model's plan)."""
    gdp = f"{g.gdp_heads} {g.key_dim} {g.value_dim} {g.householder} {g.d_model}"
    dsa = f"{g.attn_heads} {g.head_dim} {g.idx_heads} {g.idx_dim} {g.idx_topk} {g.d_model} {limits.SCORE_ROWS} {limits.MAX_CONTEXT}"
    moe = f"{g.expert_hidden} {g.expert_latent} {g.experts}"
    parts = limits.STEP_ROWS * limits.smqa_row_floats(g.attn_heads, g.head_dim, limits.ceil_div(g.idx_topk, 32))
    named = limits.matrices(g)
    for rows in range(1, limits.STEP_ROWS + 1):
        yield f"embed {rows} {g.d_model}", lambda r=rows: limits.k01(g, r)
        yield f"norm {rows} {g.d_model}", lambda r=rows: limits.k02(g, r)
        for m in named.values():
            if m.name not in ("head", "draft_head"):
                yield linear_call(m, rows)
        yield f"experts 6 {moe} {rows} {g.top_k}", lambda r=rows: limits.k06(g, r)
        yield f"experts 8 {moe} {rows} {g.top_k}", lambda r=rows: limits.k08(g, r)
        for window in (0, 1, 2, 3, 4, 8, 12, 16):
            if window and (rows % window or rows // window > limits.MAX_ENTRIES):
                continue
            yield f"router {g.experts} {g.d_model} {g.top_k} {rows} {window}", lambda r=rows, w=window: limits.k05(g, r, w)
            yield f"head {g.vocab} {g.d_model} {rows} {window} 512 0", lambda r=rows, w=window: limits.k13_screen(g, r, w)
            yield f"draft {g.shortlist} {g.d_model} {rows} {window} 256 0", lambda r=rows, w=window: limits.l1(g, r, w, cap=256)
            yield f"dsa 0 {rows} {window} 1 0 {dsa}", lambda r=rows, w=window: limits.k11_append(g, r, entry_rows=w)
            yield f"dsa 1 {rows} {window} 1 0 {dsa}", lambda r=rows, w=window: limits.k11_topk(g, r, entry_rows=w)
            for floats in (parts, parts // 5, 0):
                yield (
                    f"smqa {rows} {window} {g.attn_heads} {g.head_dim} {g.idx_topk} {floats}",
                    lambda r=rows, w=window, f=floats: limits.k12(g, r, parts_floats=f, entry_rows=w),
                )
            for factor in (0, 1):
                yield (
                    f"gdp {rows} {window} {factor} {gdp}",
                    lambda r=rows, w=window, f=factor: limits.k09(g, w or r, r // w if w else 1, bool(f)),
                )
    for rows in range(1, 9):
        yield f"sample {rows} {g.vocab} 0", lambda r=rows: limits.k14(g, r)
        yield f"sample {rows} {g.vocab} 1", lambda r=rows: limits.k14(g, r, logits=True)
        yield f"head {g.vocab} {g.d_model} {rows} 0 512 1", lambda r=rows: limits.k13_full(g, r)
        yield f"draft {g.shortlist} {g.d_model} {rows} 0 512 1", lambda r=rows: limits.l1_full(g, r)
        yield f"glue {rows}", lambda r=rows: limits.glue(r)
        if rows <= 4:
            yield f"sparse {moe} {rows} {g.top_k}", lambda r=rows: limits.l2(g, r)


def prefill_calls(g, passes=(1, 3, 4, 8, 9, 15, 16, 97, 255, 256, 2047, 2049, 4960, 8192)):
    gdp = f"{g.gdp_heads} {g.key_dim} {g.value_dim} {g.householder} {g.d_model}"
    dsa = f"{g.attn_heads} {g.head_dim} {g.idx_heads} {g.idx_dim} {g.idx_topk} {g.d_model} {limits.SCORE_ROWS} {limits.MAX_CONTEXT}"
    parts = limits.STEP_ROWS * limits.smqa_row_floats(g.attn_heads, g.head_dim, limits.ceil_div(g.idx_topk, 32))
    for rows in passes:
        for m in limits.matrices(g).values():
            yield linear_call(m, rows, steps=False)
        yield f"router {g.experts} {g.d_model} {g.top_k} {rows} 0", lambda r=rows: limits.k05(g, r)
        yield f"experts 7 {g.expert_hidden} {g.expert_latent} {g.experts} {rows} {g.top_k}", lambda r=rows: limits.k07(g, r)
        yield f"gdp_prefill {rows} {gdp}", lambda r=rows: limits.k10(g, r)
        yield f"dsa 0 {rows} 0 0 0 {dsa}", lambda r=rows: limits.k11_append(g, r, from_ctl=False)
        for start in (0, 1000, 8192):
            yield f"dsa 1 {rows} 0 0 {start} {dsa}", lambda r=rows, s=start: limits.k11_topk(g, r, start=s)
        yield f"smqa {rows} 0 {g.attn_heads} {g.head_dim} {g.idx_topk} {parts}", lambda r=rows: limits.k12(g, r)


def random_geometry(rng):
    """A geometry the launchers do not reject for its divisibility, though the mixers may not take it."""
    d = 64 * rng.randint(1, 64)
    return Geometry(
        d_model=d,
        vocab=16 * rng.randint(1, 20000),
        shortlist=16 * rng.randint(1, 4096),
        hidden=32 * rng.randint(1, 512),
        attn_heads=rng.randint(1, 16),
        head_dim=32 * rng.randint(1, 8),
        idx_heads=2 * rng.randint(1, 4),
        idx_dim=8 * rng.randint(1, 31),
        idx_topk=rng.randint(1, 4096),
        gdp_heads=2 * rng.randint(1, 16),
        key_dim=rng.choice([8, 16, 24, 32, 64, 128, 256]),
        value_dim=2 * rng.randint(1, 80),
        householder=rng.randint(1, 5),
        experts=16 * rng.randint(1, 32),
        top_k=rng.randint(1, 16),
        expert_hidden=64 * rng.randint(1, 64),
        expert_latent=64 * rng.randint(1, 32),
    )


@contextlib.contextmanager
def quietly():
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        yield out


class AgainstTheLaunchers(unittest.TestCase):
    def setUp(self):
        if recorder is None:
            self.skipTest(unavailable)

    def compare(self, calls):
        calls = list(calls)
        refused = 0
        for (line, plan), (launches, status, message) in zip(calls, recorder.run([line for line, _ in calls]), strict=True):
            try:
                want, need = plan(), None
            except DoesNotFit as e:
                want, need = None, e.need
            if want is None:
                refused += 1
                self.assertNotEqual(status, 0, f"{line}: limits.py says it is refused; the launcher takes it: {launches}")
                if line.startswith("gdp ") and need:
                    self.assertIn(f"({need} bytes)", message, line)
            else:
                self.assertEqual(status, 0, f"{line}: refused by the launcher ({message})")
                self.assertEqual(launches, want, line)
        return len(calls), refused

    def test_the_model_in_a_step(self):
        self.compare(step_calls(NANO))

    def test_the_model_in_prefill(self):
        self.compare(prefill_calls(NANO))

    def test_the_tiny_fixture(self):
        self.compare([*step_calls(TINY), *prefill_calls(TINY)])

    def test_k09_four_rows_fit_and_five_do_not(self):
        lines = [f"gdp {rows} 0 1 24 128 64 3 3072" for rows in (4, 5)]
        (four, taken, _), (five, status, message) = recorder.run(lines)
        self.assertEqual((taken, four[0].dynamic, four[0].opt_in), (0, 100_016, 101_376))
        self.assertEqual((status, five), (2, []))  # SPK_E_UNSUPPORTED
        self.assertIn("5 rows (114640 bytes) do not fit", message)

    def test_random_geometries(self):
        rng = random.Random(6)
        calls = []
        for _ in range(12):
            g = random_geometry(rng)
            calls += [c for c in step_calls(g) if rng.random() < 0.4] + [c for c in prefill_calls(g) if rng.random() < 0.4]
        made, refused = self.compare(calls)
        self.assertGreater(made, 5000)
        self.assertGreater(refused, 100)

    def test_random_matrices(self):
        rng = random.Random(60)
        calls = []
        for _ in range(4000):
            m = Matrix("any", 16 * rng.randint(1, 1500), 32 * rng.randint(1, 500), rng.choice(["int4", "mxfp8", "bf16"]))
            m = m._replace(wht64=m.n % 64 == 0 and m.fmt != "bf16" and rng.random() < 0.3)
            steps = rng.random() < 0.7
            rows = rng.randint(1, 30) if steps or rng.random() < 0.5 else rng.randint(1, 8192)
            calls.append(linear_call(m, rows, steps, rng.random() < 0.1, rng.choice([0, 1, 2, 4, 8])))
        self.compare(calls)


class Constants(unittest.TestCase):
    """The numbers limits.py and plan.py repeat are still those of the source."""

    SAID = [
        (limits.STEP_ROWS, "sparkplug-cuda/shim/rt_internal.h", r"#define SPK_STEP_ROWS (\d+)"),
        (limits.MAX_BATCH, "sparkplug-cuda/include/sparkplug_cuda.h", r"SPK_MAX_BATCH = (\d+)"),
        (limits.MAX_ENTRIES, "sparkplug-cuda/include/sparkplug_cuda.h", r"SPK_MAX_ENTRIES = (\d+)"),
        (plan.FULL_K_STREAMS, "sparkplug-cuda/include/sparkplug_cuda.h", r"SPK_FULL_K_ENTRIES = (\d+)"),
        (limits.LINEAR_SMEM, "sparkplug-cuda/kernels/k03_linear.cuh", r" kSmemLimit = (\d+)"),
        (limits.GDP_SMEM, "sparkplug-cuda/kernels/k09_decode.cu", r" kSmemLimit = (\d+)"),
        (limits.GDP_MAX_ROWS, "sparkplug-cuda/kernels/k09_decode.cu", r" kMaxRows = (\d+)"),
        (limits.GDP_MAX_CHAIN, "sparkplug-cuda/kernels/k09_decode.cu", r" kMaxChain = (\d+)"),
        (limits.SMQA_DECODE_ROWS, "sparkplug-cuda/kernels/k11_dsa.cu", r" kSmqaDecodeRows = (\d+)"),
        (limits.BLOCK_SHARED, "sparkplug-cuda/kernels/k13_screen.cu", r" kRowsSmem = (\d+)"),
        (limits.BLOCK_SHARED, "sparkplug-cuda/kernels/l1_draft_screen.cu", r" kDraftSmem = (\d+)"),
        (limits.SCORE_ROWS, "sparkplug-models/src/hybrid.rs", r"const SCORE_ROWS: u32 = (\d+)"),
        (limits.MAX_CONTEXT, "sparkplug-models/src/hybrid.rs", r"const MAX_CONTEXT_CAP: u32 = ([\d_]+)"),
        (plan.MAX_K + 2, "sparkplug-models/src/hybrid.rs", r"const RING_ENTRIES: u8 = (\d+)"),
        (plan.HEAD_PART_CALLS, "sparkplug-cuda/src/device.rs", r"const HEAD_PART_CALLS: u32 = (\d+)"),
        (plan.DEFAULT_K, "sparkplug-core/src/engine/mod.rs", r"\bdefault_k: (\d+),"),
    ]

    def test_against_the_source(self):
        for ours, file, pattern in self.SAID:
            with self.subTest(pattern):
                found = re.findall(pattern, (CUDA_CRATE.parent / file).read_text())
                self.assertEqual([int(x) for x in found], [ours], f"{file}: {pattern}")


class Model(unittest.TestCase):
    def test_k09_rows(self):
        fits = {}
        for rows in range(1, 9):
            try:
                fits[rows] = limits.k09(NANO, rows)[0].dynamic
            except DoesNotFit as e:
                fits[rows] = -e.need
        self.assertEqual(fits, {1: 56_144, 2: 70_768, 3: 85_392, 4: 100_016, 5: -114_640, 6: -129_264, 7: -143_888, 8: -158_512})

    def test_k09_without_factor_commit(self):
        self.assertEqual(sum(b for _, b in limits.k09_parts(NANO, 4, factor=False)), 93_056)
        self.assertEqual(sum(b for _, b in limits.k09_parts(NANO, 5, factor=False)), 107_680)

    def test_more_factor_records_leave_room_for_three_rows(self):
        """R2 of the backlog raises kMaxChain from 3 to 7."""
        self.assertEqual(limits.k09(NANO, 3, max_chain=7)[0].dynamic, 94_672)
        with self.assertRaises(DoesNotFit) as four:
            limits.k09(NANO, 4, max_chain=7)
        self.assertEqual(four.exception.need, 109_296)

    def test_k09_eight_rows_need_more_than_halves(self):
        """R2 of the ideation backlog: eight rows a window, seven factor records, the gates' operands in halves.
        Halves take six rows, quarters all eight."""
        most = {}
        for pieces in (1, 2, 4, 8):
            need = [sum(b for _, b in limits.k09_parts(NANO, rows, max_chain=7, pieces=pieces)) for rows in range(1, 9)]
            most[pieces] = sum(n <= limits.GDP_SMEM for n in need), need[-1]
        self.assertEqual(most, {1: (3, 167_792), 2: (6, 118_640), 4: (8, 92_016), 8: (8, 78_704)})
        self.assertEqual(limits.k09_parts(NANO, 4), limits.k09_parts(NANO, 4, pieces=1))

    def test_a_kernel_the_budget_does_not_have(self):
        with self.assertRaises(LookupError) as e:
            limits.compiled("k_brand_new<1>")
        self.assertIn("k_brand_new<1>: for a new kernel, run report.py --write", str(e.exception))

    def test_occupancy(self):
        """Blocks on the device for 128 threads, as nsys saw k_expert_line's grids at these registers and bytes."""
        for registers, dynamic, blocks in [(40, 2140, 576), (40, 8412, 480), (40, 9052, 480), (40, 9292, 432), (40, 10012, 432), (40, 10252, 384), (64, 6324, 384)]:
            self.assertEqual(48 * limits.blocks_per_sm(registers, 128, dynamic), blocks, (registers, dynamic))

    def test_every_launch_fits_what_cuda_allows(self):
        for name, (kind, plan) in limits.launchers().items():
            for rows in range(1, limits.MOST_ROWS[kind] + 1, 1 if kind != "pass" else 511):
                with contextlib.suppress(DoesNotFit):
                    for x in plan(NANO, rows):
                        self.assertLessEqual(x.shared, x.allowed, (name, rows, x))

    def test_command_line(self):
        with quietly() as out:
            self.assertEqual(limits.main(["k09", "--rows", "4-5"]), 0)
        text = out.getvalue()
        self.assertRegex(text, r"(?m)^4 .*100,016 +101,376 +yes$")
        self.assertRegex(text, r"(?m)^5 +refused +114,640 +101,376 +NO$")
        with quietly() as out:
            self.assertEqual(limits.main([]), 0)
        self.assertRegex(out.getvalue(), r"(?m)^k09 gdp +window .* 100,016 +no: 114,640 ")
        for bad in (["k99"], ["--set", "no_such=1"], ["--rows", "0"]):
            with quietly(), self.assertRaises(SystemExit) as e:
                limits.main(bad)
            self.assertEqual(e.exception.code, 2, bad)

    def test_another_geometry(self):
        g = replace(NANO, key_dim=64)
        self.assertEqual(limits.k09(g, 5)[0].kernel, "k_gdp_step<0,0>")
        with quietly() as out:
            limits.main(["k09", "--rows", "5", "--set", "key_dim=64"])
        self.assertIn(f"{limits.k09(g, 5)[0].dynamic:,}", out.getvalue())


if __name__ == "__main__":
    unittest.main()
