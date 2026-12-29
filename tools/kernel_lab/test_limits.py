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
import json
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
from lab import CUDA_CRATE, LAB, kernel_name, wait_until_quiet_flag_clears  # noqa: E402
from limits import NANO, DoesNotFit, Geometry, Matrix  # noqa: E402
from report import MAX_JOBS, CannotMeasure, Toolchain, parse_ptxas, sources  # noqa: E402

TINY = Geometry(64, 512, 256, 128, 2, 32, 2, 16, 16, 4, 16, 8, 3, 8, 2, 128, 64)  # crates/sparkplug-format/src/fixture.rs

RECORDER = r'''
#include "rt_internal.h"
#include "sparkplug_m2.h"
#include "sparkplug_columns.h"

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
cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }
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
static uint32_t room; /* of K07's chunk_rows; 0: as many as the pass has */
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

/* K08's experts: 0, MXFP4; 1, with S2 planes in place of their W1 scales; 2, MXFP4_S2, whose records have both; 3, W2 by
 * column. */
static int packed;

static SpkStatus call(SpkRt* rt, const char* op) {
  if (!std::strcmp(op, "embed")) {
    SpkEmbedGatherArgs a = {};
    a.rows = u(), a.d_model = u();
    const uint32_t steps = u();
    a.entry_rows = u();
    a.table = weight(SPK_FMT_RAW_BF16, 1024, a.d_model), a.streams = mem();
    if (steps) a.ctl = (const SpkStepCtl*)mem(); /* a window's ids are in its entry's control block */
    else a.ids = (const uint32_t*)mem();
    return spk_k_embed_gather(rt, &a);
  }
  if (!std::strcmp(op, "norm")) {
    SpkResidNormArgs a = {};
    a.rows = u(), a.d_model = u(), a.ops = SPK_RN_PLAIN;
    a.plain_in = mem(), a.weight_a = mem(), a.out_a = mem();
    return spk_k_resid_norm(rt, &a);
  }
  if (!std::strcmp(op, "first")) { /* the stream's first matrix behind a fork */
    rt->forked = rt->room = 1;
    const SpkStatus st = call(rt, "linear");
    rt->forked = rt->room = 0;
    return st;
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
  if (!std::strcmp(op, "fp8")) { /* a prefill call that asks for the FP8 path, with room for its operands */
    SpkLinearArgs a = {};
    const uint32_t fmt = u(), n = u(), k = u();
    a.w = weight(fmt, n, k), a.x = mem(), a.y = mem(), a.add = mem();
    a.epilogue = u(), a.rows = u(), a.row_sel = SPK_ROWS_ALL, a.reserved = SPK_LINEAR_FP8;
    rt->fp8_q = mem(), rt->fp8_bytes = ~0ull;
    const SpkStatus st = spk_k_linear_prefill(rt, &a);
    rt->fp8_q = nullptr, rt->fp8_bytes = 0;
    return st;
  }
  if (!std::strcmp(op, "router")) {
    SpkRouterArgs a = {};
    const uint32_t e = u(), d = u();
    a.gate = weight(SPK_FMT_RAW_BF16, e, d), a.top_k = u(), a.rows = u(), a.entry_rows = u();
    if (u()) a.ctl = (SpkStepCtl*)mem(); /* a step's rows */
    a.bias = mem(), a.x = mem(), a.logits = mem(), a.ids = mem(), a.weights = mem(), a.groups = mem(), a.row_sel = SPK_ROWS_ALL;
    return spk_k_router_topk(rt, &a);
  }
  if (!std::strcmp(op, "packed") || !std::strcmp(op, "format22") || !std::strcmp(op, "columns") || !std::strcmp(op, "crowded")) {
    packed = op[0] == 'p' ? 1 : op[0] == 'f' ? 2 : op[1] == 'o' ? 3 : 4;
    const SpkStatus st = call(rt, "experts");
    packed = 0;
    return st;
  }
  if (!std::strcmp(op, "experts") || !std::strcmp(op, "sparse")) {
    SpkExpertArgs a = {};
    const uint32_t family = op[0] == 's' ? 0 : u(), nm = u(), kl = u(), e = u();
    a.rows = u(), a.top_k = u();
    const bool w25 = family == 6 || family == 7;
    const uint64_t codes = (uint64_t)nm * kl / (w25 ? 4 : 2), s = w25 ? (uint64_t)nm * (kl / 64) * 2 + (uint64_t)kl * (nm / 64) * 2 : (uint64_t)nm * (kl / 32) + (uint64_t)kl * (nm / 32);
    a.experts = weight(w25 ? SPK_FMT_W25Q2 : SPK_FMT_MXFP4, nm, kl);
    a.experts.stride_bytes = 2 * codes + s;
    if (packed > 2) a.experts.aux = packed == 3 ? SPK_AUX_W2_COLUMNS : SPK_AUX_W2_CROWDED;
    if (packed == 1) a.experts.aux = (uint64_t)(uintptr_t)a.experts.dev + codes;
    if (packed == 2) a.experts.format = SPK_FMT_MXFP4_S2, a.experts.aux = 2 * codes + s, a.experts.stride_bytes = up(2 * codes + s + 8ull * nm + 33ull * kl, 4096);
    if (family == 0) a.experts.format = SPK_M2_FMT_MXFP4_W2T, a.experts.stride_bytes = codes + (uint64_t)(nm / 32) * kl;
    a.experts.bytes = a.experts.stride_bytes * e;
    a.a = mem(), a.groups = mem(), a.h = mem(), a.y = mem(), a.out = mem(), a.latent_norm_weight = mem(), a.chunk_rows = a.rows;
    if (room && room < a.rows) a.chunk_rows = room;
    return family == 6 ? spk_k_w25_decode(rt, &a) : family == 7 ? spk_k_w25_prefill(rt, &a) : family == 8 ? spk_k_mxfp4_moe(rt, &a) : spk_m2_mxfp4_w2_sparse(rt, &a);
  }
  if (!std::strcmp(op, "ring")) { /* W1's output has room for so many rows */
    room = u();
    const SpkStatus st = call(rt, "experts");
    room = 0;
    return st;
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
    const uint32_t v = u(), d = u(), rows = u(), entry_rows = u(), cap = u(), full = u(); /* 0: the screen; 2: both */
    SpkHeadArgs a = head(v, d, rows, entry_rows, cap);
    const bool draft = op[0] == 'd';
    a.ops = (full ? SPK_HEAD_FULL : 0) | (full != 1 ? SPK_HEAD_SCREEN | SPK_HEAD_RESCORE : 0) | (draft ? SPK_HEAD_ARGMAX : 0);
    if (!full) a.reserved = draft ? SPK_M2_HEAD_DRAFT : 0;
    if (draft) a.ctl = nullptr;
    return spk_k_head_screen(rt, &a);
  }
  if (!std::strcmp(op, "sample")) {
    SpkSampleArgs a = {};
    a.rows = u(), a.vocab = u();
    const uint32_t from_logits = u(), draws = u();
    a.ctl = (SpkStepCtl*)mem(), a.sampled = (uint32_t*)mem(), a.logits = mem(), a.ops = SPK_SV_VERIFY | (draws ? SPK_SV_SAMPLE : 0), a.cap = 512, a.ring_entries = 4;
    if (!from_logits) a.cand_ids = (const uint32_t*)mem(), a.cand_logits = (const float*)mem();
    return spk_k_sample_verify(rt, &a);
  }
  if (!std::strcmp(op, "glue")) {
    SpkSgArgs a = {};
    a.entries = u(), a.k = u(), a.ctls = (decltype(a.ctls))mem(), a.batch = (decltype(a.batch))mem(), a.entry_slots = (decltype(a.entry_slots))mem();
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
    global recorder, unavailable
    recorder = unavailable = None


def prepare_launchers():
    """Both the comparisons and Model use the registers of this build. Constants reads only source files."""
    global recorder, unavailable
    if recorder is not None or unavailable is not None:
        return
    try:
        Toolchain().version()
    except CannotMeasure as e:
        unavailable = str(e)
        print(f"skipped: the comparison with the real launchers ({unavailable})", file=sys.stderr)
        return
    wait_until_quiet_flag_clears()
    folder = tempfile.TemporaryDirectory(prefix="kernel-lab-")
    unittest.addModuleCleanup(folder.cleanup)
    recorder = Recorder(folder.name)


EPILOGUES = {"none": 0, "wht64": 3, "f32": 4, "half": 5}
FORMATS = {"int4": 16, "mxfp8": 17, "bf16": 1}


def linear_call(m, rows, steps=True, commit=False, hint=1, first=False, epilogue=None):
    epi = EPILOGUES["wht64" if m.wht64 else "none"] if epilogue is None else epilogue
    line = f"{'first' if first else 'linear'} {FORMATS[m.fmt]} {m.n} {m.k} {epi} {rows} {int(steps)} {int(commit)} {hint}"
    return line, lambda: limits.linear(m, rows, steps, commit, hint, first=first)


def fp8_calls(g, passes=(8, 9, 16, 143, 144, 145, 2047, 2049, 5960, 8192)):
    """Every matrix under every epilogue the path has and one it has not, asking for the path."""
    for rows in passes:
        for m in limits.matrices(g).values():
            for epilogue in (limits.EPI_NONE, limits.EPI_RELU2, limits.EPI_ADD, EPILOGUES["f32"]):
                if not m.wht64 and (m.fmt != "bf16" or epilogue == limits.EPI_NONE):
                    yield f"fp8 {FORMATS[m.fmt]} {m.n} {m.k} {epilogue} {rows}", lambda m=m, r=rows, e=epilogue: limits.linear_fp8(g, m, r, e)


MOST_STREAMS, MOST_ROWS = 17, 33  # one beyond each limit


def step_calls(g):
    """Every launcher of a step at every number of rows it may get, as (line for the recorder, the model's plan)."""
    gdp = f"{g.gdp_heads} {g.key_dim} {g.value_dim} {g.householder} {g.d_model}"
    dsa = f"{g.attn_heads} {g.head_dim} {g.idx_heads} {g.idx_dim} {g.idx_topk} {g.d_model} {limits.SCORE_ROWS} {limits.MAX_CONTEXT}"
    moe = f"{g.expert_hidden} {g.expert_latent} {g.experts}"
    parts = limits.STEP_ROWS * limits.smqa_row_floats(g.attn_heads, g.head_dim, limits.ceil_div(g.idx_topk, 32))
    named = limits.matrices(g)
    for rows in range(1, MOST_ROWS + 1):
        yield f"norm {rows} {g.d_model}", lambda r=rows: limits.k02(g, r)
        for m in named.values():
            if m.name not in ("head", "draft_head"):
                yield linear_call(m, rows)
                yield linear_call(m, rows, first=True)
        yield f"experts 6 {moe} {rows} {g.top_k}", lambda r=rows: limits.k06(g, r)
        yield f"experts 8 {moe} {rows} {g.top_k}", lambda r=rows: limits.k08(g, r)
        yield f"packed 8 {moe} {rows} {g.top_k}", lambda r=rows: limits.k08(g, r, packed=True)
        yield f"columns 8 {moe} {rows} {g.top_k}", lambda r=rows: limits.k08(g, r, columns=1)
        yield f"crowded 8 {moe} {rows} {g.top_k}", lambda r=rows: limits.k08(g, r, columns=2)
        yield f"format22 8 {moe} {rows} {g.top_k}", lambda r=rows: limits.k08(g, r, fmt=limits.MXFP4_S2)
        for window in (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16):
            if window and (rows % window or rows // window > MOST_STREAMS):
                continue
            yield f"embed {rows} {g.d_model} 1 {window}", lambda r=rows, w=window: limits.k01(g, r, w or r)
            yield f"router {g.experts} {g.d_model} {g.top_k} {rows} {window} 1", lambda r=rows, w=window: limits.k05(g, r, w)
            yield f"head {g.vocab} {g.d_model} {rows} {window} 512 0", lambda r=rows, w=window: limits.k13_screen(g, r, w)
            yield f"draft {g.shortlist} {g.d_model} {rows} {window} 256 0", lambda r=rows, w=window: limits.l1(g, r, w, cap=256)
            if window:  # the full head: alone, with the screen, and the drafter's with its argmax; without entries, below
                yield f"head {g.vocab} {g.d_model} {rows} {window} 512 1", lambda r=rows, w=window: limits.k13_full(g, r, w)
                yield f"head {g.vocab} {g.d_model} {rows} {window} 512 2", lambda r=rows, w=window: limits.k13_audit(g, r, w)
                yield f"draft {g.shortlist} {g.d_model} {rows} {window} 512 1", lambda r=rows, w=window: limits.l1_full(g, r, w)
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
    for rows in range(1, MOST_STREAMS + 2):
        yield f"sample {rows} {g.vocab} 0 1", lambda r=rows: limits.k14(g, r)
        yield f"sample {rows} {g.vocab} 1 1", lambda r=rows: limits.k14(g, r, logits=True)
        yield f"sample {rows} {g.vocab} 1 0", lambda r=rows: limits.k14(g, r)  # verifies, and leaves the logits alone
        yield f"head {g.vocab} {g.d_model} {rows} 0 512 1", lambda r=rows: limits.k13_full(g, r)
        yield f"head {g.vocab} {g.d_model} {rows} 0 512 2", lambda r=rows: limits.k13_audit(g, r)
        yield f"draft {g.shortlist} {g.d_model} {rows} 0 512 1", lambda r=rows: limits.l1_full(g, r)
        for drafts in (0, 7, 8):
            yield f"glue {rows} {drafts}", lambda r=rows, k=drafts: limits.glue(r, k)
        yield f"sparse {moe} {rows} {g.top_k}", lambda r=rows: limits.l2(g, r)


def prefill_calls(g, passes=(1, 3, 4, 8, 9, 15, 16, 97, 255, 256, 2047, 2049, 4960, 8192)):
    gdp = f"{g.gdp_heads} {g.key_dim} {g.value_dim} {g.householder} {g.d_model}"
    dsa = f"{g.attn_heads} {g.head_dim} {g.idx_heads} {g.idx_dim} {g.idx_topk} {g.d_model} {limits.SCORE_ROWS} {limits.MAX_CONTEXT}"
    for rows in passes:
        for m in limits.matrices(g).values():
            yield linear_call(m, rows, steps=False)
            if m.fmt == "bf16":
                yield linear_call(m, rows, steps=False, epilogue=EPILOGUES["f32"])
        yield f"embed {rows} {g.d_model} 0 0", lambda r=rows: limits.k01(g, r)
        yield f"router {g.experts} {g.d_model} {g.top_k} {rows} 0 0", lambda r=rows: limits.k05(g, r, steps=False)
        yield f"experts 7 {g.expert_hidden} {g.expert_latent} {g.experts} {rows} {g.top_k}", lambda r=rows: limits.k07(g, r)
        for kind, columns in (("experts", 0), ("columns", 1), ("crowded", 2)):
            yield f"{kind} 8 {g.expert_hidden} {g.expert_latent} {g.experts} {rows} {g.top_k}", lambda r=rows, c=columns: limits.k08(g, r, columns=c)
        yield f"ring {limits.ring_rows(g)} 7 {g.expert_hidden} {g.expert_latent} {g.experts} {rows} {g.top_k}", lambda r=rows: limits.expert_ring(g, r)
        yield f"gdp_prefill {rows} {gdp}", lambda r=rows: limits.k10(g, r)
        yield f"dsa 0 {rows} 0 0 0 {dsa}", lambda r=rows: limits.k11_append(g, r, from_ctl=False)
        for start in (0, 1000, 8192):
            yield f"dsa 1 {rows} 0 0 {start} {dsa}", lambda r=rows, s=start: limits.k11_topk(g, r, start=s)
        yield f"smqa {rows} 0 {g.attn_heads} {g.head_dim} {g.idx_topk} 0", lambda r=rows: limits.k12(g, r, parts_floats=0)


def calls_of(g, *ops):
    """Those calls of steps and prefill whose line starts with one of `ops`."""
    return [c for c in (*step_calls(g), *prefill_calls(g)) if c[0].startswith(ops)]


def random_geometry(rng):
    """A geometry the launchers do not reject for its divisibility, though the mixers may not take it. Its experts have
    the one shape of the batch kernel now and then, or one side of it."""
    d = 64 * rng.randint(1, 64)
    mid, lat = limits.BATCH_SHAPE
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
        expert_hidden=rng.choice([mid, 64 * rng.randint(1, 64)]),
        expert_latent=rng.choice([lat, 64 * rng.randint(1, 32)]),
    )


# Sizes up to what some launcher takes, one step beyond that, and some that its kernel cannot divide.
ANY_SIZE = dict(
    d_model=(2, 64, 100, 1024, 2048, 3064, 3068, 3104, 4096, 4160, 8192, 31072),
    vocab=(1000, 4096, 65536, 262145, 524640, 524800),
    shortlist=(100, 49152, 49168, 65536, 65552),
    hidden=(32, 100, 12300),
    attn_heads=(1, 16, 17),
    head_dim=(4, 30, 32, 128, 256, 260),
    idx_heads=(1, 8, 9),
    idx_dim=(4, 126, 156, 160, 248, 252, 256),
    idx_topk=(1, 32, 33, 4096),
    gdp_heads=(1, 8, 32),
    key_dim=(4, 8, 24, 64, 256, 512),
    value_dim=(1, 2, 63, 64, 66, 128, 256, 258, 300),
    householder=(1, 2, 4, 5),
    experts=(1, 9, 1024, 1025, 2686, 2687, 4096),
    top_k=(1, 9, 32, 33, 64, 65),
    expert_hidden=(32, 64, 100, 512, 2080, 4096, 4128, 16384),
    expert_latent=(32, 64, 100, 768, 1024, 8192, 8224, 8256),
    sm_count=(1, 20),
)


def any_geometry(rng):
    return replace(NANO, **{name: rng.choice(ANY_SIZE[name]) for name in rng.sample(list(ANY_SIZE), rng.randint(1, 4))})


@contextlib.contextmanager
def quietly():
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        yield out


class AgainstTheLaunchers(unittest.TestCase):
    setUpClass = staticmethod(prepare_launchers)

    def setUp(self):
        if recorder is None:
            self.skipTest(unavailable)

    def compare(self, calls, sm_count=NANO.sm_count):
        calls = list(calls)
        refused = 0
        for (line, plan), (launches, status, message) in zip(calls, recorder.run([line for line, _ in calls], sm_count), strict=True):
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

    def test_the_fp8_path_of_k04(self):
        """Its two launches where its rule holds, and K04's where it does not: few rows, a narrow matrix, another
        epilogue, the tiny fixture's shapes."""
        self.compare([*fp8_calls(NANO), *fp8_calls(TINY)])
        taken = [plan() for _, plan in fp8_calls(NANO)]
        self.assertGreater(sum(x[0].kernel == "k_fp8_quant" for x in taken), 100)
        self.assertGreater(sum(x[0].kernel != "k_fp8_quant" for x in taken), 100)
        self.assertEqual({x.kernel for plan in taken for x in plan if x.kernel.startswith("k_fp8_gemm")}, {f"k_fp8_gemm<{f},{e}>" for f in (0, 1) for e in (0, 1, 2)})
        self.assertEqual({x.kernel for x in limits.fp8_pass(NANO, 5960)}, {"k_fp8_quant", "k_fp8_gemm<0,0>", "k_fp8_gemm<0,2>", "k_fp8_gemm<1,0>", "k_fp8_gemm<1,1>", "k_fp8_gemm<1,2>"})

    def test_k09_takes_eight_rows_and_not_nine(self):
        lines = [f"gdp {rows} 0 1 24 128 64 3 3072" for rows in (8, 9)] + ["gdp 8 0 1 24 128 80 3 3072"]
        (eight, taken, _), (nine, status, said), (wide, refused, why) = recorder.run(lines)
        self.assertEqual((taken, eight[0].dynamic, eight[0].opt_in), (0, 96_000, 101_376))
        self.assertEqual((status, nine), (2, []))  # SPK_E_UNSUPPORTED
        self.assertIn("9 rows per entry; a window has at most 8", said)
        self.assertEqual((refused, wide), (2, []))  # values of 80 floats, which need 1,280 threads
        self.assertIn("value dimension 80", why)

    def test_wide_screens(self):
        for entries in (1, 8, 9, 16):
            for d, v, tile in [(3072, 44800, 8), (4096, 65536, 4), (3072, 65536, 8)]:
                ((launches, status, message),) = recorder.run([f"draft {v} {d} {entries} 1 256 0"])
                self.assertEqual(status, 0, message)
                self.assertEqual(launches, limits.l1(replace(NANO, d_model=d, shortlist=v), entries, 1, 256))
                self.assertEqual(len(launches) - 3, limits.ceil_div(entries, tile))
                for x in launches:
                    self.assertLessEqual(x.threads, 1024)
                    self.assertLessEqual(x.shared, x.allowed)
        ((launches, status, message),) = recorder.run(["head 262144 3072 32 2 512 0"])
        self.assertEqual(status, 0, message)
        self.assertEqual((launches[0].kernel, launches[0].shared), ("k_head_screen_rows<32,2,8>", 99_328))

    def refuse(self, *ops, **other):
        """Both refuse each of these calls, of the model with other dimensions."""
        with self.subTest(ops, **other):
            made, refused = self.compare(calls_of(replace(NANO, **other), *ops))
            self.assertGreater(made, 0)
            self.assertEqual(refused, made)

    def test_an_indexer_that_k11_has_no_kernel_for(self):
        """It fitted, said limits.py of any indexer; and of one that is wider than the scratch for scores, a traceback."""
        for other in (dict(head_dim=260), dict(head_dim=30), dict(idx_dim=126), dict(idx_heads=9), dict(idx_dim=252, idx_heads=5), dict(idx_dim=2**28)):
            self.refuse("dsa ", **other)
        self.refuse("dsa 0", d_model=3104)  # only the append reads the weights, in whole lines
        self.compare(calls_of(replace(NANO, d_model=3104), "dsa 1"))
        self.compare(calls_of(replace(NANO, idx_dim=252, head_dim=4), "dsa "))

    def test_a_router_that_k05_has_no_kernel_for(self):
        """limits.py launched it for any number of experts and routes, and read a gate of any width sixteen bytes at a time."""
        for other in (dict(experts=1025), dict(top_k=33), dict(experts=9)):
            self.refuse("router ", **other)
        for other in (dict(experts=1024, top_k=32), dict(experts=10), dict(d_model=3068), dict(d_model=3064)):
            self.compare(calls_of(replace(NANO, **other), "router "))

    def test_experts_that_have_no_kernel(self):
        """limits.py launched experts of any size, which the launchers read in groups of 32 or 64 columns and rows, and any
        number of routes a row."""
        w25, mxfp4, sparse, ring = "experts 6", ("experts 8", "format22 "), "sparse ", "ring "
        self.refuse(w25, "experts 7", ring, *mxfp4, "packed ", "columns ", "crowded ", sparse, expert_hidden=4112)
        self.refuse(w25, "experts 7", ring, *mxfp4, "packed ", "columns ", "crowded ", sparse, expert_latent=784)
        self.refuse(w25, "experts 7", ring, *mxfp4, "packed ", "columns ", "crowded ", sparse, expert_latent=8256)
        self.refuse(w25, "experts 7", ring, *mxfp4, "packed ", "columns ", "crowded ", top_k=33)
        self.refuse(w25, "experts 7", ring, expert_hidden=4128)  # W25's groups are 64 wide
        self.refuse(sparse, top_k=65)
        self.refuse(sparse, expert_hidden=4128)
        for other in (dict(expert_hidden=2080), dict(expert_latent=8192), dict(top_k=32), dict(experts=2700), dict(expert_hidden=64, expert_latent=64)):
            with self.subTest(**other):
                self.compare(calls_of(replace(NANO, **other), "experts ", "format22 ", "packed ", "columns ", "crowded ", sparse, ring))

    def test_values_of_an_odd_dimension(self):
        """K10 takes them and K09 does not. limits.py refused both."""
        self.refuse("gdp ", value_dim=63)
        _, refused = self.compare(calls_of(replace(NANO, value_dim=63), "gdp_prefill "))
        self.assertEqual(refused, 0)
        self.compare(calls_of(replace(NANO, value_dim=62), "gdp ", "gdp_prefill "))

    def test_random_geometries(self):
        rng = random.Random(6)
        calls = []
        for _ in range(12):
            g = random_geometry(rng)
            calls += [c for c in step_calls(g) if rng.random() < 0.4] + [c for c in prefill_calls(g) if rng.random() < 0.4]
        made, refused = self.compare(calls)
        self.assertGreater(made, 5000)
        self.assertGreater(refused, 100)

    def test_geometries_of_any_size(self):
        """`random_geometry` avoids what a launcher refuses for its sizes, and so hid that limits.py did not refuse it."""
        rng = random.Random(228)
        self.assertEqual(set(ANY_SIZE), set(vars(NANO)))
        for _ in range(60):
            g = any_geometry(rng)
            with self.subTest({name: v for name, v in vars(g).items() if v != getattr(NANO, name)}):
                calls = [c for c in (*step_calls(g), *prefill_calls(g)) if rng.random() < 0.2]
                self.compare(calls, g.sm_count)

    def test_random_matrices(self):
        rng = random.Random(60)
        calls = []
        for _ in range(4000):
            m = Matrix("any", 16 * rng.randint(1, 1500), 32 * rng.randint(1, 500), rng.choice(["int4", "mxfp8", "bf16"]))
            m = m._replace(wht64=m.n % 64 == 0 and m.fmt != "bf16" and rng.random() < 0.3)
            steps = rng.random() < 0.7
            rows = rng.randint(1, 30) if steps or rng.random() < 0.5 else rng.randint(1, 8192)
            calls.append(linear_call(m, rows, steps, rng.random() < 0.1, rng.choice([0, 1, 2, 4, 8]), first=steps and rng.random() < 0.3))
        self.compare(calls)


class Constants(unittest.TestCase):
    """The numbers limits.py and plan.py repeat are still those of the source."""

    SAID = [
        (limits.STEP_ROWS, "sparkplug-cuda/include/sparkplug_cuda.h", r"SPK_STEP_ROWS = (\d+)"),
        (limits.MAX_WINDOW, "sparkplug-core/src/arch.rs", r"pub const MAX_ROWS: u32 = (\d+)"),
        (limits.MAX_ENTRIES, "sparkplug-cuda/include/sparkplug_m2.h", r"SPK_SG_MAX_ENTRIES = (\d+)"),
        (limits.MAX_WINDOW - 1, "sparkplug-cuda/kernels/step_graph_ffi.cu", r" kMaxDrafts = (\d+)"),
        (limits.MAX_ENTRIES, "sparkplug-cuda/include/sparkplug_cuda.h", r"SPK_MAX_ENTRIES = (\d+)"),
        (plan.FULL_K_STREAMS, "sparkplug-cuda/include/sparkplug_cuda.h", r"SPK_FULL_K_ENTRIES = (\d+)"),
        (limits.LINEAR_SMEM, "sparkplug-cuda/kernels/k03_linear.cuh", r" kSmemLimit = (\d+)"),
        (limits.BATCH_LINEAR_BLOCKS, "sparkplug-cuda/kernels/k03_batch.cu", r" kBatchBlocks = (\d+)"),
        (limits.FIRST_BLOCKS, "sparkplug-cuda/kernels/k03_batch.cu", r" kFirstBlocks = (\d+)"),
        (limits.GEMM_ROWS // 8, "sparkplug-cuda/kernels/k03_linear.cu", r" kGemmNB = (\d+)"),
        (limits.GEMM_WARPS, "sparkplug-cuda/kernels/k03_linear.cu", r" kGemmW = (\d+)"),
        (limits.GEMM_SLAB_BYTES >> 20, "sparkplug-cuda/kernels/k03_linear.cu", r" kGemmSlabBytes = (\d+)u << 20"),
        (limits.GDP_SMEM, "sparkplug-cuda/kernels/k09_decode.cu", r" kSmemLimit = (\d+)"),
        (limits.GDP_MAX_ROWS, "sparkplug-cuda/kernels/k09_decode.cu", r" kMaxRows = (\d+)"),
        (limits.GDP_MAX_ROWS - limits.GDP_MAX_CHAIN, "sparkplug-cuda/kernels/k09_decode.cu", r" kMaxChain = kMaxRows - (\d+)"),
        (limits.ROUTER_EXPERTS, "sparkplug-cuda/kernels/k05_router.cu", r" kMaxExperts = (\d+)"),
        (limits.ROUTER_ROUTES, "sparkplug-cuda/kernels/k05_router.cu", r" kMaxTopK = (\d+)"),
        (limits.ROUTER_GATE_SHAPE[0], "sparkplug-cuda/kernels/k03_linear.cu", r" kGateExperts = (\d+)"),
        (limits.ROUTER_GATE_SHAPE[1], "sparkplug-cuda/kernels/k03_linear.cu", r" kGateDim = (\d+)"),
        (limits.ROUTER_GATE_THREADS, "sparkplug-cuda/kernels/k03_linear.cu", r" kGateThreads = (\d+)"),
        (limits.ROUTER_GATE_PAD, "sparkplug-cuda/kernels/k03_linear.cu", r" kGatePad = (\d+)"),
        (limits.RUN_KEY, "sparkplug-cuda/kernels/k10_prefill.cu", r" kRunKey = (\d+)"),
        (limits.RUN_HOUSEHOLDER, "sparkplug-cuda/kernels/k10_prefill.cu", r" kRunNh = (\d+)"),
        (limits.RUN_ROWS, "sparkplug-cuda/kernels/k10_prefill.cu", r" kRunRows = (\d+)"),
        (limits.RUN_CHUNK, "sparkplug-cuda/kernels/k10_prefill.cu", r" kRunChunk = (\d+)"),
        (limits.LINE_ROWS["k06"], "sparkplug-cuda/kernels/k06_experts.cu", r" kStepRows = (\d+)"),
        (limits.LINE_ROWS["k07"], "sparkplug-cuda/kernels/k06_experts.cu", r" kLineRows = (\d+)"),
        (limits.LINE_ROWS["k08"], "sparkplug-cuda/kernels/k06_experts.cu", r" kStepRows = (\d+)"),  # kDraftRows is kStepRows
        (limits.MOST_ROUTES, "sparkplug-cuda/kernels/k06_experts.cuh", r"a->top_k <= (\d+)u"),
        (limits.MOST_LATENT, "sparkplug-cuda/kernels/k06_experts.cuh", r"kl <= (\d+)u"),
        (limits.K08_GEMM_SHAPE[0], "sparkplug-cuda/kernels/k08_prefill.cu", r" kPfMid = (\d+)"),
        (limits.K08_GEMM_SHAPE[1], "sparkplug-cuda/kernels/k08_prefill.cu", r" kPfLat = (\d+)"),
        (limits.K08_GEMM_GROUPS, "sparkplug-cuda/kernels/k08_prefill.cu", r"maxg <= (\d+)u"),
        (limits.K08_GEMM_CTL, "sparkplug-cuda/kernels/k08_prefill.cu", r"pre = ctl \+ (\d+)u"),
        (limits.K08_GEMM_CTL, "sparkplug-cuda/kernels/k08_columns.cu", r"pre = ctl \+ (\d+)u"),
        (limits.K08_COLUMNS_ROWS, "sparkplug-cuda/kernels/k08_columns.cu", r" kPassRows = (\d+)"),
        (limits.SCAN_ROWS, "sparkplug-cuda/kernels/k11_dsa.cu", r" kScanRows = (\d+)"),
        (limits.SCAN_SHAPE[0], "sparkplug-cuda/kernels/k11_dsa.cu", r" kTileHeads = (\d+)"),
        (limits.SCAN_SHAPE[1], "sparkplug-cuda/kernels/k11_dsa.cu", r" kTileDim = (\d+)"),
        (limits.SEL_TOP, "sparkplug-cuda/kernels/k11_dsa.cu", r" kSelTop = (\d+)"),
        (limits.SEL_WARPS, "sparkplug-cuda/kernels/k11_dsa.cu", r" kSelWarps = (\d+)"),
        (limits.BATCH_ROWS, "sparkplug-cuda/kernels/k06_batch.cu", r" kBatchRows = (\d+)"),
        (limits.BATCH_ROUTES, "sparkplug-cuda/kernels/k06_batch.cu", r" kRoutes = (\d+)"),
        (limits.K08_BATCH_ROWS, "sparkplug-cuda/kernels/k08_batch.cu", r" kBatchRows = (\d+)"),
        (limits.K08_BATCH_BLOCKS, "sparkplug-cuda/kernels/k08_batch.cu", r" kBlocks = (\d+)"),
        (limits.BATCH_ROUTES, "sparkplug-cuda/kernels/k08_batch.cu", r" kRoutes = (\d+)"),
        (limits.W2_MAX_ROWS, "sparkplug-cuda/kernels/l2_sparse_w2.cu", r"\bkMaxRows = (\d+)"),
        (limits.W2_MOST_ROUTES, "sparkplug-cuda/kernels/l2_sparse_w2.cu", r"\bkMaxTopK = (\d+)"),
        (limits.MOST_LATENT, "sparkplug-cuda/kernels/l2_sparse_w2.cu", r"\bkReduceMaxLat = (\d+)"),
        (limits.W2_MOST_HIDDEN, "sparkplug-cuda/include/sparkplug_m2.h", r"SPK_M2_W2_MAX_MID = (\d+)"),
        (limits.RING_PLACES, "sparkplug-cuda/kernels/k07_ring.cu", r"define SPK_K07_RING (\d+)"),
        (limits.RING_ROUTES, "sparkplug-cuda/kernels/k07_ring.cu", r" kChunk = (\d+)"),
        (limits.SMQA_DECODE_ROWS, "sparkplug-cuda/kernels/k11_dsa.cu", r" kSmqaDecodeRows = (\d+)"),
        (limits.SMQA_HEADS, "sparkplug-cuda/kernels/k11_dsa.cu", r" kSmqaHeads = (\d+)"),
        (limits.MAX_HEAD_DIM, "sparkplug-cuda/kernels/k11_dsa.cu", r" kMaxHeadDim = (\d+)"),
        (limits.MAX_IDX, "sparkplug-cuda/kernels/k11_dsa.cu", r" kMaxIdx = (\d+)"),
        (limits.MAX_IDX_HEADS, "sparkplug-cuda/kernels/k11_dsa.cu", r" kMaxIdxHeads = (\d+)"),
        (limits.BLOCK_SHARED, "sparkplug-cuda/kernels/k13_screen.cu", r" kRowsSmem = (\d+)"),
        (limits.SCREEN_THREADS, "sparkplug-cuda/kernels/k13_screen.cu", r" kScreenThreads = (\d+)"),
        (limits.SCREEN_BLOCKS, "sparkplug-cuda/shim/rt_internal.h", r"define SPK_SCREEN_MAX_BLOCKS (\d+)"),
        (limits.BLOCK_SHARED, "sparkplug-cuda/kernels/l1_draft_screen.cu", r" kDraftSmem = (\d+)"),
        (limits.SCORE_ROWS, "sparkplug-models/src/hybrid.rs", r"const SCORE_ROWS: u32 = (\d+)"),
        (limits.MAX_CONTEXT, "sparkplug-core/src/engine/mod.rs", r"const MAX_PAGED_CONTEXT: u32 = ([\d_]+)"),
        (plan.HEAD_PART_CALLS, "sparkplug-cuda/src/device.rs", r"const HEAD_PART_CALLS: u32 = (\d+)"),
        (plan.DEFAULT_K, "sparkplug-core/src/engine/mod.rs", r"\bdefault_k: (\d+),"),
    ]

    def test_against_the_source(self):
        for ours, file, pattern in self.SAID:
            with self.subTest(pattern):
                found = re.findall(pattern, (CUDA_CRATE.parent / file).read_text())
                self.assertEqual([int(x) for x in found], [ours], f"{file}: {pattern}")


class Model(unittest.TestCase):
    setUpClass = staticmethod(prepare_launchers)

    def test_k09_rows(self):
        """The three layouts of docs/CUDA_KERNELS.md: 94,672 B at three rows, 96,880 at six, 96,000 at eight."""
        layouts = {rows: limits.k09_layout(NANO, rows) for rows in range(1, 9)}
        self.assertEqual(layouts, {1: (0, 65_424), 2: (0, 80_048), 3: (0, 94_672), 4: (1, 81_520), 5: (1, 89_200), 6: (1, 96_880), 7: (2, 88_320), 8: (2, 96_000)})
        self.assertEqual({r: limits.k09(NANO, r)[0].dynamic for r in layouts}, {r: need for r, (_, need) in layouts.items()})

    def test_k09_kernels(self):
        self.assertEqual([limits.k09(NANO, r)[0].kernel for r in range(1, 6)], ["k_gdp_step<16,1>", "k_gdp_step<16,2>", "k_gdp_step<16,3>", *["k_gdp_step<0,0>"] * 2])

    def test_the_router_gate(self):
        """Without a control block one Nano row takes k_linear_gate_bf16; direct K04 and earlier builds keep the GEMM."""
        gate = limits.k05(NANO, 1, steps=False)[0]
        self.assertEqual((gate.kernel, gate.grid, gate.threads, gate.dynamic), ("k_linear_gate_bf16", (32, 1, 1), 128, 16_896))
        self.assertEqual(limits.k05(NANO, 1, steps=False, gate_tile=False)[0].kernel, "k_linear_gemm<2>")
        self.assertEqual(limits.k05(NANO, 2, steps=False)[0].kernel, "k_linear_gemm<2>")
        self.assertEqual(limits.k05(NANO, 1, steps=True)[0].kernel, "k_router_gate<1,12>")
        self.assertEqual(limits.k05(replace(NANO, experts=256), 1, steps=False)[0].kernel, "k_linear_gemm<2>")
        self.assertEqual(limits.linear(limits.matrices(NANO)["router_gate"], 1, steps=False)[0].kernel, "k_linear_gemm<2>")

    def test_k09_without_factor_commit(self):
        """Without factor records nothing is staged over the inputs before eight rows."""
        self.assertEqual([limits.k09_layout(NANO, rows, factor=False) for rows in (4, 5, 8)], [(0, 93_056), (1, 72_960), (1, 96_000)])

    def test_k09_shares_memory_only_with_a_warp_for_every_segment(self):
        """Half the threads of a block cannot hold every segment in registers: there the parts stay apart."""
        g = replace(NANO, value_dim=32)
        self.assertEqual(limits.gdp_threads(g)[1], 512)
        self.assertEqual(limits.k09_layout(g, 6), (0, sum(limits.k09_parts(g, 6).values())))
        with self.assertRaises(DoesNotFit):
            limits.k09(g, 6)

    def test_a_kernel_the_budget_does_not_have(self):
        with self.assertRaises(LookupError) as e:
            limits.compiled("k_brand_new<1>")
        self.assertIn("k_brand_new<1>: for a new kernel, run report.py --write", str(e.exception))

    def test_occupancy(self):
        """Blocks on the device for 128 threads, as nsys saw k_expert_line's grids at these registers and bytes."""
        for registers, dynamic, blocks in [(40, 2140, 576), (40, 8412, 480), (40, 9052, 480), (40, 9292, 432), (40, 10012, 432), (40, 10252, 384), (64, 6324, 384)]:
            self.assertEqual(48 * limits.blocks_per_sm(registers, 128, dynamic), blocks, (registers, dynamic))

    def check_resources(self, x):
        regs = limits.compiled(x.kernel)["registers"]
        self.assertLessEqual(x.shared, x.allowed, x)
        self.assertLessEqual(x.threads, 1024, x)
        self.assertLessEqual(regs, 255, x)
        self.assertGreaterEqual(limits.blocks_per_sm(regs, x.threads, x.shared), 1, x)

    def test_every_launch_fits_what_cuda_allows(self):
        unknown = set()
        for name, (kind, plan) in limits.launchers().items():
            for rows in range(1, limits.MOST_ROWS[kind] + 1, 1 if kind != "pass" else 511):
                with contextlib.suppress(DoesNotFit):
                    for x in plan(NANO, rows):
                        try:
                            self.check_resources(x)
                        except LookupError:  # no nvcc here, and a kernel newer than budget.json
                            unknown.add(x.kernel)
        if unknown:
            self.skipTest(f"budget.json has no {', '.join(sorted(unknown))}: run report.py --write")

    def test_who_takes_the_experts_of_a_step(self):
        """The line kernel up to four rows, then the batch kernel; MXFP4 experts have one for W1 alone, from two rows on. For
        another shape always the line kernel, and so for every row before bbb05c4."""

        def kernels(launches):
            return [x.kernel.partition("<")[0] for x in launches[:2]]

        line, batch = ["k_expert_line"] * 2, ["k_expert_batch_w1", "k_expert_batch_w2"]
        self.assertEqual([kernels(limits.k06(NANO, r)) for r in (1, 4, 5, 24, 32)], [line, line, batch, batch, batch])
        self.assertEqual(kernels(limits.k06(NANO, 24, batch=False)), line)
        for columns, w2 in ((0, "k_expert_line"), (1, "k_w2_columns")):
            self.assertEqual(kernels(limits.k08(NANO, 1, columns=columns)), ["k_expert_line", w2])
            self.assertEqual([kernels(limits.k08(NANO, r, columns=columns)) for r in (2, 32)], [["k_expert_batch_mxfp4", w2]] * 2)
        self.assertEqual(kernels(limits.k08(NANO, 24, batch=False)), line)
        self.assertEqual(kernels(limits.k08(replace(NANO, expert_latent=1024), 8)), line)
        self.assertEqual(kernels(limits.k06(replace(NANO, expert_latent=1024), 8)), line)
        self.assertEqual(kernels(limits.k07(NANO, 24)), ["k_expert_gemm"] * 2)

    def test_the_batch_kernels_blocks(self):
        """docs/CUDA_KERNELS.md, K06: four blocks of W1 an SM and one of W2; an SM would hold five and two."""
        w1, w2, _ = limits.k06(NANO, 16)
        self.assertEqual([(x.blocks // 48, x.threads) for x in (w1, w2)], [(4, 128), (1, 256)])
        self.assertEqual([limits.blocks_per_sm(registers, x.threads, x.dynamic) for x, registers in ((w1, 72), (w2, 80))], [5, 2])

    def test_command_line(self):
        self.assertRegex(self.printed("k09", "--rows", "6-9"), r"(?m)^6 +k_gdp_step<0,0> +1 +24 +1024 .* 96,880 .*$")
        self.assertRegex(self.printed("k09", "--rows", "3,6,8"), r"(?m)^a block takes +94,672 +96,880 +96,000$")
        self.assertRegex(self.printed("k09", "--rows", "3,6,8"), r"(?m)^layout +1 +2 +3$")
        self.assertRegex(self.printed("k13", "--rows", "17"), r"(?m)^17 +refused ")  # seventeen cannot form equal windows
        self.assertNotRegex(self.printed("k13 screen"), r"(?m)^17 ")
        self.assertRegex(self.printed(), r"(?m)^k09 gdp +window .* 96,880\?? ")
        for bad in (
            *(["k99"], ["k09", "k99"], ["--set", "no_such=1"], ["--set", "d_model"], ["--set", "d_model=0"], ["--set", "sm_count=-1"]),
            *(["--rows", rows] for rows in ("0", "", "5-", "-5", "1,8-6", "0-3", "1,,2", "x")),
            *(["--steps", "16"], ["--steps", "0x3"], ["k09", "--steps", "8x3"]),
        ):
            with self.subTest(bad), quietly(), self.assertRaises(SystemExit) as e:
                limits.main(bad)
            self.assertEqual(e.exception.code, 2, bad)

    def test_rows(self):
        self.assertEqual([limits.parse_rows(text) for text in ("3", "1-4", "8,1-2,8", "5-5")], [[3], [1, 2, 3, 4], [8, 1, 2, 8], [5]])

    def test_rows_that_no_call_has(self):
        """They are refused in the table too. A line that is not there says nothing, and no window at all was a traceback."""
        for name, most in (("k09", 8), ("k13 full", 8), ("k14 sample", 8), ("k03 eagle", 32), ("k08 MXFP4 experts", 16), ("k07 W25", 8192)):
            with self.subTest(name):
                out = self.printed(name, "--rows", f"{most},{most + 8}")
                self.assertRegex(out, rf"(?m)^{most} +k_")
                self.assertRegex(out, rf"(?m)^{most + 8} +refused +NO$")
                self.assertEqual(len(self.printed(name, "--rows", str(most + 8)).splitlines()), 4)  # no table of K09's parts

    def test_a_geometry_without_a_block_of_k09(self):
        """What fills the block is shown for a geometry that K09 takes, at some number of rows."""
        for other in (["value_dim=300", "key_dim=8"], ["value_dim=63"], ["value_dim=2", "key_dim=8"], ["key_dim=12"]):
            with self.subTest(other):
                out = self.printed("k09", "--rows", "1", *(x for name in other for x in ("--set", name)))
                self.assertRegex(out, r"(?m)^1 +refused +NO$")
                self.assertNotIn("part of a block", out)
        self.assertIn("part of a block", self.printed("k09", "--rows", "8", "--set", "d_model=4096"))  # which eight rows do not fit

    def test_what_a_refused_call_was_allowed(self):
        """K03 has another limit than K09: a call that needed less than was allowed, as it seemed, did not fit."""
        self.assertRegex(self.printed("k03 mlp_w1", "--rows", "1", "--set", "d_model=31072"), r"(?m)^1 +refused +98,336 +98,304 +NO$")
        self.assertRegex(self.printed("k09", "--rows", "8", "--set", "d_model=4096"), r"(?m)^8 +refused +\d{3},\d{3} +101,376 +NO$")
        # Values wider than the block has threads for are refused for that, not for their memory: they had room to spare.
        self.assertRegex(self.printed("k09", "--rows", "1", "--set", "value_dim=300", "--set", "key_dim=8"), r"(?m)^1 +refused +NO$")
        rng = random.Random(9)
        others = [{name: rng.choice((8, 32, 100, 256, 300, getattr(NANO, name) * 8)) for name in rng.sample(list(vars(NANO)), 3)} for _ in range(300)]
        for name, (_, plan) in limits.launchers().items():
            for other in (dict(d_model=4096), dict(d_model=31072), *others):
                try:
                    plan(replace(NANO, **other), 8)
                except DoesNotFit as e:  # with both numbers or none, and never with room to spare
                    self.assertEqual(e.need is None, e.allowed is None, (name, other))
                    self.assertGreater(e.need or 1, e.allowed or 0, (name, other))

    def test_any_geometry(self):
        """The command line takes any numbers from 1 on: it shows a table or says why not."""
        rng = random.Random(8)
        names, launchers = list(vars(NANO)), [name.partition(" ")[0] for name in limits.launchers()] + [None]
        for _ in range(400):
            args = [x for name in rng.sample(names, 2) for x in ("--set", f"{name}={rng.choice((1, 3, 8, 32, 100, getattr(NANO, name) * 4, rng.randint(1, 5000)))}")]
            only = rng.choice(launchers)
            with self.subTest(only=only, args=args):
                self.assertTrue(self.printed(*[only] * bool(only), *args, "--rows", str(rng.choice((1, 3, 8, 9, 33)))))
                self.assertTrue(self.printed(*args, "--steps", rng.choice(("1x1", "1x9", "4x2", "16x2", "17x1", "33x8"))))
        for name in names:
            with self.subTest(name), self.assertRaisesRegex(ValueError, f"{name} 0: below 1"):
                replace(NANO, **{name: 0})

    def test_the_most_a_kernel_gets(self):
        """`most_dynamic` tries a few numbers of rows for a pass. No other gives a kernel's blocks more."""
        most = limits.most_dynamic()
        for name, (kind, plan) in limits.launchers().items():
            for rows in range(1, limits.MOST_ROWS[kind] + 1, 1 if kind != "pass" else 101):
                with contextlib.suppress(DoesNotFit):
                    for x in plan(NANO, rows):
                        self.assertLessEqual(x.dynamic, most[x.kernel], (name, rows))

    def printed(self, *args):
        with quietly() as out:
            self.assertEqual(limits.main(list(args)), 0)
        return out.getvalue()

    def refused(self, streams, window):
        out = set()
        for name, (_, plan) in limits.STEP.items():
            try:
                plan(NANO, streams, window)
            except DoesNotFit:
                out.add(name)
        return out

    def test_wide_programs_fit(self):
        # A given row count can have several entry layouts, each with its own launch plan.
        for n in range(1, 17):
            for window in range(1, min(8, 32 // n) + 1):
                for name, (_, plan) in limits.STEP.items():
                    with self.subTest(entries=n, window=window, launcher=name):
                        for x in plan(NANO, n, window):
                            self.check_resources(x)
        self.assertIn("k11 top-k", self.refused(17, 1))
        self.assertLessEqual({"k01 embed", "k09 gdp", "k13 screen", "k14 sample", "step graph glue"}, self.refused(1, 9))
        self.assertIn("k12 attention", self.refused(16, 3))

    def test_k11_selector_at_the_end_of_each_prefill_group(self):
        plain = limits.launch("k_dsa_select", 256, 512)
        for end in (4607, 4608, 4609):
            with self.subTest(visible=end):
                launches = limits.k11_topk(NANO, 513, start=end - 513)
                tail = limits.launch("k_dsa_select_prefill", 1, 512, 25_744) if end == 4609 else limits.launch("k_dsa_select", 1, 512)
                self.assertEqual(launches[1::2], [plain, plain, tail])
        for topk, start, rows, kernel in [(7900, 7936, 256, "k_dsa_select_prefill"), (3804, None, 3, "k_dsa_select_step")]:
            with self.subTest(topk=topk):
                fit = limits.k11_topk(replace(NANO, idx_topk=topk), rows, start=start)
                over = limits.k11_topk(replace(NANO, idx_topk=topk + 1), rows, start=start)
                self.assertEqual(fit[-1], limits.launch(kernel, rows, 512, 49_152))
                self.assertEqual(over[-1], limits.launch("k_dsa_select", rows, 512))

    def test_who_shares_the_full_head(self):
        """device.rs `shares_full_head`: 47 of the 69 steps there are, and only of the released head. An audit and the argmax
        of the drafter's full head have no kernel for several entries."""
        steps = [(n, w) for n in range(1, limits.MAX_ENTRIES + 1) for w in range(1, limits.MAX_WINDOW + 1) if n * w <= limits.STEP_ROWS]
        shared = [(n, w) for n, w in steps if limits.shares_full_head(NANO, n, w)]
        self.assertEqual((len(steps), len(shared)), (69, 47))
        self.assertEqual(shared, [(n, w) for n, w in steps if w not in (4, 8) and n >= (4 if w in (3, 7) else 2)])
        for n, w in shared:
            self.assertEqual([x.kernel for x in limits.k13_full(NANO, n * w, w)][-1:], ["k_head_check"])
            for refuses in limits.k13_audit, limits.l1_full:
                with self.assertRaises(DoesNotFit):
                    refuses(NANO, n * w, w)
        for n, w in (17, 1), (8, 5), (1, 8), (1, 1):
            self.assertFalse(limits.shares_full_head(NANO, n, w), (n, w))
        for other in dict(vocab=44800), dict(d_model=4096):
            self.assertFalse(limits.shares_full_head(replace(NANO, **other), 8, 2), other)
        for rows, window in (17, 1), (15, 2), (34, 2):
            with self.assertRaises(DoesNotFit):
                limits.k13_full(NANO, rows, window)
        for window in 0, 8:  # one entry
            self.assertEqual(limits.k13_full(NANO, 8, window)[-1].kernel, "k_head_post")

    def test_wide_programs_keep_the_batch_kernels(self):
        self.assertEqual({limits.k08(NANO, rows)[0].kernel for rows in (16, 17, 32)}, {"k_expert_batch_mxfp4"})
        self.assertEqual(limits.linear(limits.matrices(NANO)["wqkv_gate"], 32, True)[0].kernel, "k_linear_u4_batch<16,8>")
        self.assertEqual([x.shared for x in limits.l1(NANO, 16, 1)[:2]], [99_328, 99_328])
        self.assertEqual([x.shared for x in limits.glue(16)], [8192, 8192])
        self.assertEqual(limits.k11_topk(NANO, 32, entry_rows=2)[0].shared, 37_920)

    def test_bits_that_depend_on_the_company(self):
        """The table of a step looked for `k_expert<` and nothing else. It said nothing of the packed scales' kernel for more
        rows, which adds up as that one does, nor of K06's; and warned of a stream alone, where its shape has no line kernel."""

        def warned(g, streams, window):
            lines = limits.step_table(g, streams, window).splitlines()
            return {line.partition("  ")[0]: re.search(r"its (\w+) can depend on its company", line)[1] for line in lines if "company" in line}

        k08 = dict.fromkeys(("k08 MXFP4 experts", "k08 W2 by column", "k08 packed scales", "k08 MXFP4_S2 experts"), "drafts")
        for streams, window in [(1, 1), (1, 8), (4, 8), (8, 4), (16, 1), (16, 2)]:
            self.assertEqual(warned(NANO, streams, window), {}, (streams, window))
        self.assertEqual(warned(NANO, 17, 1), {})
        self.assertEqual(warned(NANO, 33, 1), k08 | {"k06 W25 experts": "text"})
        self.assertEqual(warned(NANO, 8, 5), {"k06 W25 experts": "text"})
        narrow = replace(NANO, expert_hidden=512, expert_latent=128)  # no line kernel; K08 has one order for every number of rows
        self.assertEqual([warned(narrow, *step) for step in [(1, 1), (1, 8), (8, 1), (16, 1)]], [{}, {}, {}, {"k06 W25 experts": "text"}])
        budget = json.loads((LAB / "budget.json").read_text())["kernels"]
        kernels = {name.partition("<")[0] for source in ("k06_experts.cu", "k06_batch.cu", "k08_batch.cu", "k08_prefill.cu", "k08_s2.cu") for name in budget[source]}
        kernels |= {name for name in budget["k08_columns.cu"] if name.startswith("k_w2_")}  # its order is its first parameter
        self.assertEqual(kernels - {"k_expert_reduce", "k_s2_pack", "k_s2_check"}, limits.SUMS.keys())  # of one unknown it would say nothing

    def test_a_kernel_newer_than_the_budget(self):
        """The command line says what it does not know; it does not guess."""
        known = limits.compiled("k_gdp_step<0,0>")
        x = limits.Launch("k_brand_new<1>", (1, 1, 1), 32, 1000)
        plans = {"new": ("step", lambda g, r: [x, limits.Launch("k_gdp_step<0,0>", (1, 1, 1), 32, 10)])}
        self.assertEqual(known["static_smem"], 0)
        self.assertRegex(limits.overview(NANO, [1], plans), r"(?m)^new +step +1,000\?$")
        self.assertRegex(limits.detail(NANO, [1], "new", *plans["new"]), r"(?m)^1 +k_brand_new<1> +1 +1 +32 +\? +1,000 +\? +\? +\?$")

    def test_another_geometry(self):
        g = replace(NANO, key_dim=64)
        self.assertEqual(limits.k09(g, 4)[0].kernel, "k_gdp_step<0,0>")
        self.assertIn(f"{limits.k09(g, 4)[0].dynamic:,}", self.printed("k09", "--rows", "4", "--set", "key_dim=64"))


if __name__ == "__main__":
    unittest.main()
