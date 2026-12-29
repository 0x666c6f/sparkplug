#!/usr/bin/env python3
"""Rows x geometry -> the grids and the shared memory of every kernel launcher. No GPU, no compiler.

    python3 -IB tools/kernel_lab/limits.py                    bytes per block, every launcher, by rows
    python3 -IB tools/kernel_lab/limits.py k09 [k13 …]        each launch of these launchers in detail
    python3 -IB tools/kernel_lab/limits.py --steps 16x1,16x2  who refuses steps of so many streams x rows, and why

Each function below is the launch plan of one launcher of crates/sparkplug-cuda, with the names it has
there, and gives what that launcher would hand to CUDA: kernel, grid, threads per block and dynamic
shared memory. A launcher that would refuse the rows raises DoesNotFit. test_limits.py runs the real
launchers against a recording stand-in for the CUDA runtime and compares launch by launch, so a
change of a launcher's plan that is not repeated here fails there.

"Rows" are the activation rows of one call: for K09, K14 and a full head by entry the window of one entry (1 + K),
for the drafter's launchers one row per entry, for the others all rows of a step (entries x window), and
in prefill the rows of a pass. An entry is one stream's window in a step.
"""
import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import LAB, table  # noqa: E402

# What an SM holds and a block may take (docs/M0_NOTES.md §2, read from the device).
SM_REGISTERS, SM_THREADS, SM_SHARED = 65536, 1536, 102400
BLOCK_SHARED = 101376  # with cudaFuncAttributeMaxDynamicSharedMemorySize; static and dynamic together
BLOCK_SHARED_DEFAULT = 49152
STEP_ROWS, MAX_ENTRIES = 32, 16  # sparkplug_cuda.h: rows and entries of one step program
MAX_WINDOW = 8  # arch.rs WindowLimits::MAX_ROWS: a sampled token and seven drafts


def ceil_div(a, b):
    return -(-a // b)


def up(x, a):
    return ceil_div(x, a) * a


class DoesNotFit(Exception):
    """The launcher returns SPK_E_UNSUPPORTED or SPK_E_INVALID. `need`: the bytes it would take, if that is why, and
    `allowed` those that it has."""

    def __init__(self, what, need=None, allowed=None):
        super().__init__(what)
        self.need, self.allowed = need, allowed


@dataclass(frozen=True)
class Geometry:
    """NemoChonk-Nano-95B-A7B on the GB10 (hybrid.rs `HybridDims`; the shortlist is the artifact's)."""

    d_model: int = 3072
    vocab: int = 262144
    shortlist: int = 44800
    hidden: int = 12288
    attn_heads: int = 16
    head_dim: int = 256
    idx_heads: int = 4
    idx_dim: int = 128
    idx_topk: int = 2048
    gdp_heads: int = 24
    key_dim: int = 128
    value_dim: int = 64
    householder: int = 3
    experts: int = 512
    top_k: int = 10
    expert_hidden: int = 4096
    expert_latent: int = 768
    sm_count: int = 48

    def __post_init__(self):
        if low := [f"{f.name} {v}" for f in fields(self) if (v := getattr(self, f.name)) < 1]:
            raise ValueError(f"{', '.join(low)}: below 1")

    @property
    def conv_channels(self):
        return self.gdp_heads * (self.key_dim + self.householder * (self.key_dim + self.value_dim))

    @property
    def record_floats(self):
        """K09/K10: e | beta[nh] | pad to 4 | k[nh][dk] | v[nh][dv] | q[dk] of one (head, row)."""
        return up(self.householder + 1, 4) + self.householder * (self.key_dim + self.value_dim) + self.key_dim


NANO = Geometry()


class Matrix(NamedTuple):
    name: str
    n: int
    k: int
    fmt: str  # int4, mxfp8 or bf16
    wht64: bool = False  # the epilogue SPK_EPI_WHT64_HALF, the only one that changes a launch


def matrices(g):
    d, o, h = g.d_model, g.gdp_heads * g.value_dim, g.expert_hidden
    return {
        m.name: m
        for m in [
            Matrix("wqkv_gate", g.conv_channels + o, d, "int4"),
            Matrix("gdp_o_proj", d, o, "int4"),
            Matrix("mlp_w1", g.hidden, d, "int4"),
            Matrix("mlp_w2", d, g.hidden, "int4"),
            Matrix("shared_w1", h, d, "int4"),
            Matrix("shared_w2", d, h, "int4"),
            Matrix("eagle", d, 2 * d, "int4"),
            Matrix("dsa_qkv", (g.attn_heads + 2) * g.head_dim, d, "mxfp8"),
            Matrix("dsa_o_proj", d, g.attn_heads * g.head_dim, "mxfp8"),
            Matrix("wq_b", g.idx_heads * g.idx_dim, d, "mxfp8"),
            Matrix("latent_down", g.expert_latent, d, "mxfp8", True),
            Matrix("mtp_latent_down", g.expert_latent, d, "mxfp8"),
            Matrix("latent_up", d, g.expert_latent, "mxfp8"),
            Matrix("router_gate", g.experts, d, "bf16"),
            Matrix("wk_wp", g.idx_dim + g.idx_heads, d, "bf16"),
            Matrix("head", g.vocab, d, "int4"),
            Matrix("draft_head", g.shortlist, d, "int4"),
        ]
    }


_compiled = {}


def compiled(kernel):
    """What the compiler says of a kernel, its registers and static shared memory: as report.py has just
    measured them (`load`), or else as budget.json has them."""
    if kernel not in _compiled:
        for kernels in json.loads((LAB / "budget.json").read_text())["kernels"].values():
            for name, numbers in kernels.items():
                _compiled.setdefault(name, numbers)
    if kernel not in _compiled:
        raise LookupError(f"budget.json has no {kernel}: for a new kernel, run report.py --write")
    return _compiled[kernel]


def load(by_source):
    """Takes {source: {kernel: numbers}} for `compiled`."""
    for kernels in by_source.values():
        _compiled.update(kernels)


@dataclass(frozen=True)
class Launch:
    kernel: str
    grid: tuple
    threads: int
    dynamic: int = 0
    opt_in: int = 0  # cudaFuncAttributeMaxDynamicSharedMemorySize, if the launcher sets it

    @property
    def blocks(self):
        return self.grid[0] * self.grid[1] * self.grid[2]

    @property
    def static(self):
        return compiled(self.kernel)["static_smem"]

    @property
    def shared(self):
        return self.static + self.dynamic

    @property
    def allowed(self):
        """The most static and dynamic shared memory together that CUDA grants this kernel's blocks."""
        return min(self.static + self.opt_in, BLOCK_SHARED) if self.opt_in else BLOCK_SHARED_DEFAULT


def launch(kernel, grid, threads, dynamic=0, opt_in=0):
    grid = tuple(grid) if isinstance(grid, (tuple, list)) else (grid,)
    return Launch(kernel, grid + (1,) * (3 - len(grid)), threads, dynamic, opt_in)


def blocks_per_sm(registers, threads, shared):
    """cudaOccupancyMaxActiveBlocksPerMultiprocessor: registers come in eights, shared memory with 1 KB of overhead in steps of 512 B."""
    by_shared = SM_SHARED // up(shared + 1024, 512)
    return min(SM_REGISTERS // (up(registers, 8) * threads), SM_THREADS // threads, by_shared)


# ---- K01, K02 -------------------------------------------------------------------------------------


def k01(g, rows, window=0):
    """`window`: a step's rows per entry, whose ids are in its control block; 0 where they come in a buffer."""
    if window > MAX_WINDOW:
        raise DoesNotFit(f"K01: {window} rows per entry; a window has at most {MAX_WINDOW}")
    return [launch("k_embed_gather", (ceil_div(g.d_model, 2048), rows), 256)]


def k02(g, rows):
    half = g.d_model // 2
    threads = min(up(ceil_div(half, 2), 32), 1024)
    if g.d_model % 2 or half > threads * 4:
        raise DoesNotFit(f"K02: d_model {g.d_model}")
    return [launch(f"k_resid_norm<{4 if half > 2 * threads else 2}>", rows, threads)]


# ---- K03 / K04: k03_linear.cuh, k03_linear.cu, k03_batch.cu ------------------------------------------

LINEAR_SMEM = 98304
U4_WARPS, U4_BLOCKS, U4_ROWS_BLOCKS, U4_MAX_ROWS = 24, 96, 48, 4
FMT = {"int4": 0, "mxfp8": 1, "bf16": 2}
GEMM_ROWS, GEMM_WARPS, GEMM_SLAB_BYTES, FP8_SLAB_BYTES = 144, 16, 10 << 20, 6 << 20
GEMM_SMEM = 4 * (512 + GEMM_WARPS * 64) + GEMM_ROWS * 256 * 2
LINEAR_PARTS_BYTES = 4 * STEP_ROWS * 16 * 2304


def decode_smem(fmt, ks, rows, k):
    return 4 * (256 + 4 * ks * 128 + 512 + (k // 32 * 8 if fmt == "int4" else 0)) + up(rows * k * 2, 4)


def decode_ksplit(m, hint=1):
    tiles, groups = m.n // 16, m.k // 32
    ks = hint if hint in (2, 4, 8) else 1 if tiles >= 768 else 2 if tiles >= 384 else 4 if tiles >= 192 else 8
    while ks > 1 and (ks > groups or decode_smem(m.fmt, ks, 1, m.k) > LINEAR_SMEM):
        ks //= 2
    return ks


def u4_smem(groups):
    return 4 * (groups * 70 + U4_WARPS * 80)


def u4_applies(m, rows, commit=False):
    groups = m.k // 32
    return m.fmt == "int4" and (commit or rows == 1) and groups % 16 == 0 and not m.wht64 and u4_smem(groups) <= LINEAR_SMEM


def u4_ksplit(tiles, groups):
    return next((c for c in (12, 8, 6, 4, 3, 2) if c * 4 <= groups and tiles * c <= U4_BLOCKS * U4_WARPS), 1)


def u4_rows_smem(groups, rows, warps):
    return 4 * ((rows + 1) // 2 * groups * 64 + rows * groups * 6 + warps * (64 + 16 * rows))


def launch_u4(m):
    tiles, groups = m.n // 16, m.k // 32
    per_block = U4_WARPS // u4_ksplit(tiles, groups)
    return launch("k_linear_u4", min(U4_BLOCKS, ceil_div(tiles, per_block)), U4_WARPS * 32, u4_smem(groups), LINEAR_SMEM)


def launch_u4_rows(m, rows):
    tiles, groups = m.n // 16, m.k // 32
    ks = u4_ksplit(tiles, groups)
    most = max(U4_WARPS // ks, 1)
    rounds = ceil_div(tiles, U4_ROWS_BLOCKS * most)
    per_round = ceil_div(tiles, U4_ROWS_BLOCKS * rounds)
    warps = per_round * ks
    return launch(f"k_linear_u4_rows<{rows}>", ceil_div(tiles, rounds * per_round), warps * 32, u4_rows_smem(groups, rows, warps), LINEAR_SMEM)


def u4_window_rows(m, rows):
    """Rows per launch of `launch_u4_window`."""
    per = min(rows, U4_MAX_ROWS)
    while per > 1 and u4_rows_smem(m.k // 32, per, U4_WARPS) > LINEAR_SMEM:
        per -= 1
    return per


def split_rows(rows, per):
    return [min(per, rows - r) for r in range(0, rows, per)]


def launch_tiles(m, rows, commit, steps, hint=1):
    tiles = m.n // 16
    if (commit or steps) and u4_applies(m, rows, commit):
        return [launch_u4(m)]
    if not commit and steps and u4_applies(m, 1):
        return [launch_u4(m) if r == 1 else launch_u4_rows(m, r) for r in split_rows(rows, u4_window_rows(m, rows))]
    if commit or steps:
        ks = decode_ksplit(m, hint)
        per = 1 if commit else min(rows, 8)
        while per > 1 and decode_smem(m.fmt, ks, per, m.k) > LINEAR_SMEM:
            per -= 1
        if (need := decode_smem(m.fmt, ks, per, m.k)) > LINEAR_SMEM:
            raise DoesNotFit(f"K03: K = {m.k} does not fit the activation staging", need, LINEAR_SMEM)
        kernel = f"k_linear_decode<{FMT[m.fmt]}>"
        return [launch(kernel, ceil_div(tiles, 4), 128 * ks, decode_smem(m.fmt, ks, r, m.k), LINEAR_SMEM) for r in split_rows(1 if commit else rows, per)]
    blocks = ceil_div(rows, GEMM_ROWS)
    slab = min(blocks, max(GEMM_SLAB_BYTES // (2 * m.k) // GEMM_ROWS, 1))
    return [launch(f"k_linear_gemm<{FMT[m.fmt]}>", (slab, ceil_div(tiles, GEMM_WARPS), ceil_div(blocks, slab)), GEMM_WARPS * 32, GEMM_SMEM, LINEAR_SMEM)]


def linear_batch_takes(m, rows, commit=False, hint=1, wide_window=True):
    """Whether the batch kernels take a step's rows, in one pass over the matrix (`spk_linear_batch_takes`).
    wide_window: also a window that `k_linear_u4_rows` cannot hold. Before 63a3761 that took two launches of it."""
    if commit or rows < 2 or rows > STEP_ROWS or m.n % 16 or m.k % 32 or m.fmt == "bf16":
        return False
    u4 = u4_applies(m, 1)
    ks = u4_ksplit(m.n // 16, m.k // 32) if u4 else decode_ksplit(m, hint)
    if m.n * rows * ks * 4 > LINEAR_PARTS_BYTES:
        return False
    if rows <= U4_MAX_ROWS:
        return wide_window and u4 and u4_rows_smem(m.k // 32, rows, U4_WARPS) > LINEAR_SMEM
    return u4 or rows > 8 or decode_smem(m.fmt, ks, rows, m.k) > LINEAR_SMEM


BATCH_LINEAR_BLOCKS, FIRST_BLOCKS = 48, 36  # of a matrix; of the stream's first behind a fork, which leaves SMs to the side


def plan_units(tiles, groups, ks, warps, cap, blocks=BATCH_LINEAR_BLOCKS):
    """`plan_units`: (grid, column ranges per block, tiles per block and round, groups staged at a time)."""
    reach = ceil_div(groups, ks)
    rb = min(ks, warps)
    while rb > 1 and (rb * reach > cap or ks % rb or warps % rb):
        rb -= 1
    jb = ceil_div(ks, rb)
    ib, most = max(blocks // jb, 1), warps // rb
    rounds = ceil_div(tiles, ib * most)
    tb = ceil_div(tiles, ib * rounds)
    have = rb * reach
    window = ceil_div(have, ceil_div(have, cap))
    return (ceil_div(tiles, rounds * tb), jb), rb, tb, window


def linear_batch(m, rows, hint=1, warps=16, first=False):
    tiles, groups, blocks = m.n // 16, m.k // 32, FIRST_BLOCKS if first else BATCH_LINEAR_BLOCKS
    if u4_applies(m, 1):
        ns, w = next(v for most, v in [(4, (2, 24)), (6, (3, 24)), (8, (4, 24)), (12, (6, warps)), (16, (8, warps)), (24, (12, 16)), (STEP_ROWS, (16, 8))] if rows <= most)
        per_group = ns * 72 * 4
        grid, rb, tb, window = plan_units(tiles, groups, u4_ksplit(tiles, groups), w, (LINEAR_SMEM - w * 256) // per_group, blocks)
        units = launch(f"k_linear_u4_batch<{ns},{w}>", grid, rb * tb * 32, window * per_group + rb * tb * 256, LINEAR_SMEM)
    else:
        nb = ceil_div(rows, 8)
        per_group = nb * (512 + (32 if m.fmt == "int4" else 0))
        grid, rb, tb, window = plan_units(tiles, groups, decode_ksplit(m, hint), 16, (LINEAR_SMEM - 1024) // per_group, blocks)
        units = launch(f"k_linear_fp16_batch<{FMT[m.fmt]},{nb},16>", grid, rb * tb * 32, 1024 + window * per_group, LINEAR_SMEM)
    return [units, launch("k_linear_parts", ceil_div(m.n, 64), 512)]


def linear(m, rows, steps=True, commit=False, hint=1, wide_window=True, warps=16, first=False):
    """K03 (`steps`, the rows of a step program, and the full head) or K04 (prefill, and K05's fallback gate).
    `warps`: of a batch kernel's block for 9 to 16 rows; 24 before 5b6fe71. `first`: the stream's first matrix
    behind a fork, for which the batch kernels had a block per SM before 5fcf539, as for any other."""
    if m.fmt != "bf16" and (m.n % 16 or m.k % 32) or m.wht64 and m.n % 64:
        raise DoesNotFit(f"K03: malformed {m.name} [{m.n}, {m.k}]")
    if m.fmt == "bf16":
        if not commit and not steps and m.n % 16 == 0 and m.k % 32 == 0:
            return launch_tiles(m, rows, commit, steps, hint)
        return [launch("k_linear_decode_bf16", ceil_div(m.n, 64), 256) for _ in split_rows(1 if commit else rows, 8)]
    if steps and linear_batch_takes(m, rows, commit, hint, wide_window):
        return linear_batch(m, rows, hint, warps, first)
    return launch_tiles(m, rows, commit, steps, hint)


# ---- K04's FP8 path: k04_fp8.cu, behind `--prefill-fp8` -------------------------------------------

FP8_MIN_N, FP8_ROW_TAIL, FP8_QUANT_THREADS, FP8_QUANT_BLOCKS = 1024, 16, 256, 6
FP8_FMT = {"mxfp8": 0, "int4": 1}
EPI_NONE, EPI_RELU2, EPI_ADD = 0, 1, 2
# The matrices of the trunk that the switch names, each with the epilogues its calls have (`Fp8Class`).
FP8_CLASSES = {
    "wqkv_gate": (EPI_NONE,),
    "gdp_o_proj": (EPI_NONE,),
    "mlp_w1": (EPI_RELU2,),
    "mlp_w2": (EPI_NONE,),
    "dsa_qkv": (EPI_NONE,),
    "dsa_o_proj": (EPI_NONE,),
    "latent_up": (EPI_NONE, EPI_ADD),
    "shared_w1": (EPI_RELU2,),
    "shared_w2": (EPI_ADD,),
}


def fp8_smem(fmt):
    """`Fp8Smem`: the tables of an INT4 tile's codes, a line of scales a warp, the scales of the block's rows and two
    windows of 256 columns, a record of 8 bytes a lane, batch and group."""
    tables, line = (256, 256) if fmt == "int4" else (0, 128)
    return tables + GEMM_WARPS * line + up(GEMM_ROWS, 16) + 2 * (GEMM_ROWS // 8 * 8 * 32 * 8)


def linear_fp8_takes(m, epilogue=EPI_NONE):
    """`spk_linear_fp8_takes` for a prefill call that asks for the path, with an output on an 8-byte boundary."""
    return m.fmt in FP8_FMT and not m.wht64 and epilogue in (EPI_NONE, EPI_RELU2, EPI_ADD) and m.n >= FP8_MIN_N and m.n % 16 == 0 and m.k > 0 and m.k % 64 == 0


def linear_fp8(g, m, rows, epilogue=EPI_NONE):
    """A prefill call that asks for the FP8 path: the activations to E4M3, a row a block at a time, and the GEMM over
    them. A call outside the path's rule is K04's."""
    if not linear_fp8_takes(m, epilogue):
        return linear(m, rows, steps=False)
    blocks = ceil_div(rows, GEMM_ROWS)
    slab = min(blocks, max(FP8_SLAB_BYTES // (m.k + FP8_ROW_TAIL) // GEMM_ROWS, 1))
    smem = fp8_smem(m.fmt)
    return [
        launch("k_fp8_quant", min(rows, g.sm_count * FP8_QUANT_BLOCKS), FP8_QUANT_THREADS),
        launch(f"k_fp8_gemm<{FP8_FMT[m.fmt]},{epilogue}>", (slab, ceil_div(m.n // 16, GEMM_WARPS), ceil_div(blocks, slab)), GEMM_WARPS * 32, smem, smem),
    ]


def fp8_pass(g, rows):
    """Every call of a prefill pass that `--prefill-fp8 all` marks."""
    named = matrices(g)
    return [x for name, epilogues in FP8_CLASSES.items() for e in epilogues for x in linear_fp8(g, named[name], rows, e)]


# ---- K05 ------------------------------------------------------------------------------------------

ROUTER_EXPERTS, ROUTER_ROUTES = 1024, 32  # that a lane's mask holds; and of a row, one a lane
ROUTER_GATE_SHAPE = (512, 3072)  # k03_linear.cu k_linear_gate_bf16: the Nano router gate
ROUTER_GATE_PAD, ROUTER_GATE_THREADS = 4, 128
ROUTER_GATE_SMEM = 2 * 16 * (128 + ROUTER_GATE_PAD) * 4


def router_gate(g, rows, in_flight=True):
    """The gate for up to eight rows. `in_flight`: False for the builds before 919bb23, whose kernel had twice the
    lanes to a block and one load of each in flight."""
    if not in_flight:
        return launch("k_router_gate", ceil_div(g.experts, 8), 256)
    return launch(f"k_router_gate<{'1,12' if rows == 1 else '3,12' if rows <= 3 else '8,6'}>", ceil_div(g.experts, 4), 128)


def k05(g, rows, entry_rows=0, gate_once=True, in_flight=True, steps=True, gate_tile=True):
    """`steps`: the router has a control block. Prefill and draft gates have none. `gate_once`: False for the builds up to 411c82a, which read the gate of a batch once per eight rows."""
    if g.top_k > min(g.experts, ROUTER_ROUTES) or g.experts > ROUTER_EXPERTS:
        raise DoesNotFit(f"K05: top-{g.top_k} of {g.experts} experts; at most {ROUTER_ROUTES} of {ROUTER_EXPERTS}")
    if rows > 8 and entry_rows and gate_once and g.d_model % 8 == 0 and 8 * g.d_model * 2 <= BLOCK_SHARED_DEFAULT:
        out = [launch("k_router_gate_rows", (ceil_div(g.experts, 32), ceil_div(rows, 8)), 512, 8 * g.d_model * 2)]
    elif steps:
        out = [router_gate(g, r, in_flight) for r in split_rows(rows, 8)]
    elif gate_tile and rows == 1 and (g.experts, g.d_model) == ROUTER_GATE_SHAPE:
        out = [launch("k_linear_gate_bf16", g.experts // 16, ROUTER_GATE_THREADS, ROUTER_GATE_SMEM)]
    else:
        out = linear(matrices(g)["router_gate"], rows, steps=False)
    smem = 4 * (8 * g.experts + 3 * 256 + 8)
    out.append(launch("k_router_select", 1 if rows <= 8 else ceil_div(rows, 8), 256, smem))
    if rows > 8:
        out.append(launch("k_router_fill", ceil_div(g.experts, 8), 256, g.experts * 4))
    return out


# ---- K06, K07, K08: k06_experts.cu, k06_batch.cu -----------------------------------------------------

W25, MXFP4, MXFP4_S2 = 0, 1, 2  # what the kernels are called with; the last is format 22, records with packed scales
LINE_ROWS = {"k06": 32, "k07": 0, "k08": 32}
BATCH_ROWS = 5  # from here on a step's W25 experts of this shape take k06_batch.cu
BATCH_SHAPE, BATCH_ROUTES = (4096, 768), 8  # the only [n_mid, k_lat] it has; the routes of an expert that share one read
BATCH_BLOCKS = {1: 4, 2: 1}  # blocks an SM, by stage
K08_BATCH_ROWS, K08_BATCH_BLOCKS = 2, 4  # from here on a step's W1 of MXFP4 experts of that shape takes k08_batch.cu; its blocks an SM
S2_SHAPE = (4096, 768)  # the only [n_mid, k_lat] whose packed scales k08_s2.cu reads
MOST_ROUTES, MOST_LATENT = 32, 8192  # of a row; and the floats of a row that k_expert_reduce adds up in shared memory


def expert_parts(fmt, n_mid, k_lat):
    """Offsets of a record's four parts (W1 codes, W1 scales, W2 codes, W2 scales), and its bytes."""
    if fmt == W25:
        code, s1, s2 = n_mid * k_lat // 4, n_mid * (k_lat // 64) * 2, k_lat * (n_mid // 64) * 2
    else:
        code, s1, s2 = n_mid * k_lat // 2, n_mid * (k_lat // 32), k_lat * (n_mid // 32)
    record = 2 * code + s1 + s2
    if fmt == MXFP4_S2:  # and the packed scales, up to a page
        record = up(record + 8 * n_mid + 33 * k_lat, 4096)
    return (0, code, code + s1, 2 * code + s1), record


def check_experts(what, g, group, routes=MOST_ROUTES):
    """Refuses experts that are not whole groups of `group` rows and columns, whose latent rows k_expert_reduce cannot
    hold, or that have more than `routes` a row."""
    if g.expert_hidden % group or g.expert_latent % group or g.expert_latent > MOST_LATENT or g.top_k > routes:
        raise DoesNotFit(f"{what}: top-{g.top_k} of experts [{g.expert_hidden}, {g.expert_latent}]")


def lines_fit(fmt, n_mid, k_lat):
    parts, record = expert_parts(fmt, n_mid, k_lat)
    if any(x & 127 for x in (record, *parts[1:])):
        return False
    columns, line = (64, 64) if fmt == W25 else (32, 128)
    g1, g2 = k_lat // columns, n_mid // columns
    return g1 >= 8 and 16 * g1 % line == 0 and 16 * g1 <= 4 * line and g2 >= 8 and 4 * g2 % line == 0 and 4 * g2 <= 4 * line


def gemm_words(tiles_per_warp):
    """`Xg<TPW, 256, 1>`: the words of a staged window, and the routes of an item."""
    routes, steps, scales = 96 // tiles_per_warp // 8 * 8, 256 // 16, 256 // 64
    return 24 * tiles_per_warp * 16 * steps + 24 * tiles_per_warp * 8 * scales + routes * 128, routes


K08_GEMM_SHAPE, K08_GEMM_GROUPS, K08_GEMM_CTL = (4096, 768), 1024, 4  # k08_prefill.cu: its experts, the most groups it takes, the words for a block's next item


def k08_gemm_words(stage):
    """`Pf<STAGE>` of k08_prefill.cu: the words of a staged window or of the epilogue's sums, and the routes of an item."""
    routes, columns = (96, 192) if stage == 1 else (48, 256)
    rows, groups = 24 * 16, columns // 32
    window = rows * groups * 4 + rows * (24 if stage == 1 else groups) // 4 + routes * columns // 2
    return max(window, 48 * (rows + 4)) + (2 * routes if stage == 1 else routes), routes


RING_PLACES, RING_ROUTES, RING_STAGE = 24, 96, 19200  # k07_ring.cu: places of routes; the words a block stages


def ring_rows(g):
    """The rows W1's output has room for when the engine sizes it for the ring (hybrid.rs `plan_for_ring`)."""
    return max(ceil_div(RING_PLACES * RING_ROUTES, g.top_k), STEP_ROWS)


def expert_ring(g, rows):
    """`spk_expert_ring` (--expert-ring): one grid runs both stages of a pass with more rows than W1's output has room
    for. Shorter passes are K07's as before."""
    if rows <= ring_rows(g):
        return k07(g, rows)
    check_experts("K07 ring", g, 64)
    if (g.expert_hidden, g.expert_latent) != BATCH_SHAPE:
        raise DoesNotFit(f"K07 ring: experts [{g.expert_hidden}, {g.expert_latent}]")
    need = 4 * (RING_STAGE + 2 + 2 * (min(g.experts, rows * g.top_k) + 1))
    if need > LINEAR_SMEM:
        raise DoesNotFit(f"K07 ring: {g.experts} experts need {need:,} B of shared memory; a block has {LINEAR_SMEM:,}", need, LINEAR_SMEM)
    return [
        launch("k_expert_ring", g.sm_count, 768, need, LINEAR_SMEM),
        launch("k_expert_reduce", rows, 256, 4 * (g.expert_latent + 8)),
    ]


def expert_batch(g, rows):
    """`spk_expert_batch`: W1 in items of 64 rows, whose routes' activations a block stages whole, and W2 in items of
    128, whose activations pass through two windows of 512 columns."""
    (n_mid, k_lat), r = BATCH_SHAPE, BATCH_ROUTES
    routes = rows * g.top_k
    maxg = min(g.experts, routes)
    line = 8 * 32  # column pairs of a code line
    w1 = r * (k_lat // 2 + 1) + 4 * 96 + r * 64 + 2 * r + 1  # activations, scales, the sums before W1's rotation, queue
    w2 = 2 * r * (line + 1) + 8 * 16 * 33 + r + 1  # two windows of activations, scales, queue
    out = []
    for stage, items, threads, words in ((1, n_mid // 64, 128, w1), (2, k_lat // 128, 256, w2)):
        grid = min((maxg + routes // r) * items, g.sm_count * BATCH_BLOCKS[stage])
        out.append(launch(f"k_expert_batch_w{stage}", grid, threads, 4 * (words + 2 * (maxg + 1))))
    return out


def mxfp4_batch(g, rows, maxg):
    """`spk_mxfp4_batch_w1`: W1 in items of 64 rows for up to eight routes of an expert, whose activations a block stages."""
    r = BATCH_ROUTES
    words = r * (g.expert_latent // 2 + 16) + 4 * 96 + 2 * r + 2  # activations, scales, the routes' rows, queue
    grid = min((maxg + rows * g.top_k // r) * (g.expert_hidden // 64), g.sm_count * K08_BATCH_BLOCKS)
    return launch("k_expert_batch_mxfp4", grid, 128, 4 * (words + 2 * (maxg + 1)))


K08_COLUMNS_ROWS = 600  # kPassRows of k08_columns.cu: beyond them W2 by column has its GEMM
K08_COLUMNS_SMEM = 98304  # kColSmemLimit of the same file: what its launchers opt in to, however little a call needs


def w2_columns(g, rows, line, maxg, crowded, behind):
    """`launch_columns` of k08_columns.cu: W2 by column, in items of 256 outputs of a route (`line`) or of two. crowded: the
    kernel for a tensor that has tiles with many far rows. A long pass whose W1 (`behind`) is the GEMM of
    k08_prefill.cu has `launch_columns_gemm`: items of 256 outputs of 64 routes, in windows of 256 columns, and one kernel
    for any tensor."""
    if rows > K08_COLUMNS_ROWS and behind.kernel == "k_expert_mxfp4_gemm<1>":
        routes, columns, warps = 64, 256, 16
        words = max(columns * 32 + routes * columns // 2, warps * 8 * 68) + columns // 32 * 64 + routes + K08_GEMM_CTL + 2 * (maxg + 1)
        worst = (maxg + rows * g.top_k // routes) * (g.expert_latent // 256)
        return launch("k_w2_columns_gemm", min(worst, g.sm_count), warps * 32, 4 * words, K08_COLUMNS_SMEM)
    steps, routes = (16, 1) if line else (32, 2)
    kernel = f"k_w2_columns<{'0,4' if line else '1,2'},{int(crowded)}>"
    smem = 4 * (2 * steps * 8 * 17 + 4 * 8 * 64 + maxg + 2) + routes * 8192 + 128 * steps * 2 + 2 * steps
    held = g.sm_count * max(blocks_per_sm(compiled(kernel)["registers"], 128, smem), 1)
    return launch(kernel, min(ceil_div(rows * g.top_k, routes) * (g.expert_latent // 256), held), 128, smem, K08_COLUMNS_SMEM)


def experts(g, fmt, rows, line_rows, queue=True, batch=False, packed=False, columns=0):
    """queue: k_expert_line's blocks take their items from a queue and hold the next one in a word of shared
    memory. Before 2c9914d each block had its items from the start. batch: k06_batch.cu may take the call, and
    k08_batch.cu W1 of one with MXFP4 experts.
    columns: 1 or 2 (SPK_AUX_W2_*) for MXFP4 experts whose W2 is by column, which k08_columns.cu has kernels for, in the
    same one shape.
    packed: MXFP4 experts with S2 planes (--packed-scales), whose kernels k08_s2.cu has for one shape. Records of
    MXFP4_S2 have them in every shape, and in another one the kernels for MXFP4 read the scales they kept."""
    n_mid, k_lat, routes = g.expert_hidden, g.expert_latent, rows * g.top_k
    check_experts("K06/K07" if fmt == W25 else "K08", g, 64 if fmt == W25 else 32)
    if packed and (n_mid, k_lat) != S2_SHAPE:
        raise DoesNotFit(f"K08 S2: experts [{n_mid}, {k_lat}] have no S2 planes")
    if columns and (n_mid, k_lat) != S2_SHAPE:
        raise DoesNotFit(f"K08: experts [{n_mid}, {k_lat}] have no W2 by column")
    s2 = packed or fmt == MXFP4_S2 and (n_mid, k_lat) == S2_SHAPE
    general = W25 if fmt == W25 else MXFP4
    maxg = min(g.experts, routes)
    groups = 2 * (maxg + 1)
    out = []
    lines = rows <= line_rows and lines_fit(fmt, n_mid, k_lat)
    if lines and batch and fmt == W25 and rows >= BATCH_ROWS and (n_mid, k_lat) == BATCH_SHAPE:
        out += expert_batch(g, rows)
    elif lines:
        for stage, n, k in ((1, n_mid, k_lat), (2, k_lat, n_mid)):
            out_rows = 64 if stage == 1 else 16
            share = 3 if stage == 1 and rows > 1 else 1
            starts = 2 if (k // (64 if fmt == W25 else 32)) % 8 else 1
            # W2's kernels are the same for both kinds of packed scales.
            kernel = f"k_s2_line<{fmt if stage == 1 else MXFP4},{stage},{share}>" if s2 else f"k_expert_line<{general},{stage},{share},{starts}>"
            smem = 4 * (share * (k // 2 + 2 * out_rows) + share + int(queue) + groups)
            held = g.sm_count * max(blocks_per_sm(compiled(kernel)["registers"], 128, smem), 1)
            out.append(launch(kernel, min(routes * (n // out_rows), held), 128, smem))
        if batch and fmt == MXFP4 and not s2 and rows >= K08_BATCH_ROWS and (n_mid, k_lat) == BATCH_SHAPE:
            out[0] = mxfp4_batch(g, rows, maxg)
    elif rows > LINE_ROWS["k08"] and fmt == MXFP4 and not packed and (n_mid, k_lat) == K08_GEMM_SHAPE and maxg <= K08_GEMM_GROUPS:
        for stage, n in ((1, n_mid), (2, k_lat)):
            words, item = k08_gemm_words(stage)
            worst = (maxg + routes // item) * ceil_div(ceil_div(n, 16), 24)
            out.append(launch(f"k_expert_mxfp4_gemm<{stage}>", min(worst, g.sm_count), 768, 4 * (words + K08_GEMM_CTL + groups), LINEAR_SMEM))
    elif (rows > 8 or not line_rows) and fmt == W25 and n_mid % 128 == 0 and k_lat % 128 == 0 and 4 * (max(gemm_words(1)[0], gemm_words(2)[0]) + groups) <= LINEAR_SMEM:
        for stage, n in ((1, n_mid), (2, k_lat)):
            words, item = gemm_words(stage)
            worst = (maxg + routes // item) * ceil_div(ceil_div(n, 16), 24 * stage)
            out.append(launch(f"k_expert_gemm<{stage},{stage},256,1>", min(worst, g.sm_count), 768, 4 * (words + groups), LINEAR_SMEM))
    else:
        nb = 1 if rows <= 8 and line_rows else 4
        for stage, subs, tiles in ((1, ceil_div(n_mid, 64), 4), (2, k_lat // 16, 1)):
            worst = (maxg + routes // (8 * nb)) * subs
            smem = 4 * (256 + 4 * 32 * nb * 4 + 8 * nb * 16 * tiles + groups)
            kernel = f"k_s2_wide<{fmt if stage == 1 else MXFP4},{stage}>" if s2 else f"k_expert<{general},{stage},{nb}>"
            out.append(launch(kernel, min(worst, g.sm_count * 8), 128, smem))
    if columns:
        out[1] = w2_columns(g, rows, lines, maxg, columns == 2, out[0])
    out.append(launch("k_expert_reduce", rows, 256, 4 * (k_lat + 8)))
    return out


def k06(g, rows, queue=True, batch=True):
    """batch: False for the builds before bbb05c4, whose line kernel took any number of rows."""
    return experts(g, W25, rows, LINE_ROWS["k06"], queue, batch)


def k07(g, rows):
    return experts(g, W25, rows, LINE_ROWS["k07"])


def k08(g, rows, queue=True, packed=False, fmt=MXFP4, columns=0, batch=True):
    """batch: False for the builds before k08_batch.cu, whose line kernel took W1 of any number of rows."""
    return experts(g, fmt, rows, LINE_ROWS["k08"], queue, batch, packed, columns)


# ---- K09, K10 ---------------------------------------------------------------------------------------

GDP_SMEM, GDP_MAX_ROWS = 101376, 8
GDP_MAX_CHAIN = GDP_MAX_ROWS - 1  # factor records a state may be rebuilt from: a window's rows but the last
STATE_PER_THREAD, SCAN_THREADS, PREP_WARPS = 8, 1024, 8
RUN_KEY, RUN_HOUSEHOLDER, RUN_ROWS, RUN_CHUNK = 128, 3, 32, 16  # k_gdp_prep_scan: its geometry, a block's state rows, tokens of a chunk
RUN_SMEM = 4 * 2 * RUN_CHUNK * ((RUN_HOUSEHOLDER + 1) * (RUN_KEY + RUN_ROWS) + 4)


def gdp_threads(g):
    per_row = g.key_dim // STATE_PER_THREAD
    threads = up(g.value_dim * per_row, 32)
    if g.key_dim % STATE_PER_THREAD or per_row & (per_row - 1) or per_row > 32 or threads > SCAN_THREADS or g.d_model % 2:
        raise DoesNotFit(f"K09/K10: key dimension {g.key_dim}, value dimension {g.value_dim} or d_model {g.d_model}")
    return per_row, threads


def k09_threads(g, factor=True):
    """`gdp_threads` of a geometry that K09 takes, at some number of rows at least."""
    per_row, threads = gdp_threads(g)
    if g.value_dim % 2 or g.value_dim > PREP_WARPS * 32:
        raise DoesNotFit(f"K09: value dimension {g.value_dim}; an even one, of at most {PREP_WARPS * 32}")
    if factor and g.householder * (g.key_dim + g.value_dim) + 1 > g.value_dim * g.key_dim:
        raise DoesNotFit("K09: a factor record does not fit a head's state")
    return per_row, threads


def factor_bytes(g):
    """One head's factor record (`SPK_GDP_FACTOR_COMMIT`), copied in whole 16 bytes where its share of the state allows."""
    b = 4 * (g.householder * (g.key_dim + g.value_dim) + 1)
    return up(b, 16) if up(b, 16) <= g.value_dim * g.key_dim * 4 else b


def k09_parts(g, rows, factor=True, max_chain=GDP_MAX_CHAIN):
    """{what: bytes} of a k_gdp_step block; each part starts at a multiple of 16."""
    roles, channels = g.householder + 1, g.key_dim + g.householder * (g.key_dim + g.value_dim)
    return {
        "conv window": up(channels * 6, 16),
        "conv weights": up(channels * 8, 16),
        "o_norm": up(g.value_dim * 2, 16),
        "u": up(rows * (channels + g.value_dim) * 2, 16),
        "x": up(rows * g.d_model * 2, 16),
        "gate weights": up(roles * g.d_model * 2, 16),
        "segments": up(roles * rows * PREP_WARPS * 32 * 4, 16),
        "records": up(rows * g.record_floats * 4, 16),
        "1/norms": up(rows * roles * 4, 16),
        "factor records": up(max_chain * factor_bytes(g), 16) if factor else 0,
    }


K09_LAYOUTS = ("apart", "sums over inputs", "sums and factors over inputs")


def k09_layout(g, rows, factor=True):
    """(which of K09_LAYOUTS, bytes of a block): the first that fits, or else the last the launcher tries.

    Every part has a place of its own; or the gates' sums and the records take the place of the gates' inputs, x and
    weights, which needs a warp for every segment, so that all segments are in registers when the first is stored; or
    the factor records are staged there too, as many at a time as fit where x was."""
    parts = k09_parts(g, rows, factor)
    inputs, sums = parts["x"] + parts["gate weights"], parts["segments"] + parts["records"] + parts["1/norms"]
    apart = sum(parts.values())
    if apart <= GDP_SMEM or gdp_threads(g)[1] // 32 < (g.householder + 1) * PREP_WARPS:
        return 0, apart
    over = apart - min(inputs, sums)
    if over <= GDP_SMEM or not factor or rows * g.d_model * 2 < factor_bytes(g):
        return 1, over
    return 2, over - parts["factor records"]


def k09(g, rows, entries=1, factor=True):
    per_row, threads = k09_threads(g, factor)
    if rows > GDP_MAX_ROWS:
        raise DoesNotFit(f"K09: {rows} rows per entry; a window has at most {GDP_MAX_ROWS}")
    need = k09_layout(g, rows, factor)[1]
    if need > GDP_SMEM:
        raise DoesNotFit(f"K09: {rows} rows need {need:,} B of shared memory; a block has {GDP_SMEM:,}", need, GDP_SMEM)
    special = per_row == 16 and rows <= 3
    return [launch(f"k_gdp_step<{16 if special else 0},{rows if special else 0}>", (g.gdp_heads, entries), threads, need, GDP_SMEM)]


def k10(g, rows):
    per_row, threads = gdp_threads(g)
    if g.key_dim > 256:
        raise DoesNotFit(f"K10: key dimension {g.key_dim}")
    roles = g.householder + 1
    if rows < 16:
        return [launch("k_gdp_prep", (g.gdp_heads, min(rows * roles, 16384)), 256), launch("k_gdp_scan", g.gdp_heads, threads)]
    out = [launch("k_gdp_gates", (ceil_div(g.gdp_heads * roles, 8), ceil_div(rows, 8)), 256)]
    part = g.value_dim // 4
    aligned = g.record_floats % 4 == 0 and g.conv_channels % 2 == 0 and part % 2 == 0
    norm = launch("k_gdp_norm", (g.gdp_heads, ceil_div(rows, 8)), 256)
    if aligned and (g.key_dim, g.householder) == (RUN_KEY, RUN_HOUSEHOLDER) and g.value_dim % RUN_ROWS == 0:
        return [*out, launch("k_gdp_prep_scan", (g.gdp_heads, g.value_dim // RUN_ROWS), 256, RUN_SMEM, RUN_SMEM), norm]
    out.append(launch("k_gdp_prep_rows", ceil_div(rows * roles * g.gdp_heads, PREP_WARPS), 256))
    part_threads = up(part * per_row, 32)
    if aligned and g.value_dim % 4 == 0 and part <= 64 and g.householder <= 4 and part_threads <= SCAN_THREADS // 2:
        smem = 8 * (4 * up(g.record_floats, 32) + 2 * part) + 8 * part
        out.append(launch("k_gdp_scan_rows", (g.gdp_heads, 4), part_threads, smem))
        out.append(norm)
    else:
        out.append(launch("k_gdp_scan", g.gdp_heads, threads))
    return out


# ---- K11, K12: k11_dsa.cu -----------------------------------------------------------------------------

SCORE_ROWS = 256  # hybrid.rs: the rows of scores the scratch holds
MAX_CONTEXT = 1048576  # engine MAX_PAGED_CONTEXT; the engine may serve less
SMQA_DECODE_ROWS, SMQA_CHUNK, SMQA_HEADS = 8, 32, 16
MAX_HEAD_DIM, MAX_IDX, MAX_IDX_HEADS = 256, 256, 8  # of attention; an indexer's key and head weights together; its heads


def check_k11(g, rows, entry_rows):
    if entry_rows and (rows % entry_rows or rows // entry_rows > MAX_ENTRIES):
        raise DoesNotFit(f"K11: {rows // entry_rows} entries; a step has at most {MAX_ENTRIES} (SPK_MAX_ENTRIES)")
    if g.head_dim > MAX_HEAD_DIM or g.head_dim % 4 or g.idx_dim % 4 or g.idx_heads > MAX_IDX_HEADS or g.idx_dim + g.idx_heads > MAX_IDX:
        raise DoesNotFit(f"K11: {g.idx_heads} indexer heads of {g.idx_dim}, or head dimension {g.head_dim}")


def k11_append(g, rows, from_ctl=True, max_context=MAX_CONTEXT, entry_rows=0):
    check_k11(g, rows, entry_rows)
    if g.d_model % 64:
        raise DoesNotFit(f"K11: d_model {g.d_model} is no multiple of 64")
    nout = g.idx_dim + g.idx_heads
    out = []
    for group in split_rows(rows, SCORE_ROWS * max_context // nout):
        if (entry_rows or not from_ctl) and group >= 4 and 4 * g.d_model * 2 <= BLOCK_SHARED_DEFAULT:
            out.append(launch("k_dsa_dots_rows", (ceil_div(nout, 8), ceil_div(group, 4)), 256, 4 * g.d_model * 2))
        else:
            out.append(launch("k_dsa_dots", (ceil_div(nout, 8), group), 256, g.d_model * 2))
        out.append(launch("k_dsa_append", group, 256))
    return out


SCAN_ROWS, SCAN_SHAPE = 32, (4, 128)  # k_dsa_scan_rows: the rows of an item, and the index it is for
SCAN_ROWS_SMEM = 4 * (16 * 257 * 4 + SCAN_ROWS * 4 * 65 + 256)  # keys, queries and head weights, the keys' scales


SEL_TOP, SEL_WARPS = 13, 16  # k_dsa_select_step: the bits its first read counts by, and its threads by 32
SEL_PF_TOP, SEL_PF_MIN_VIS = 12, 4608  # k_dsa_select_prefill: 2-read prefill select above 4,608 visible tokens


def k11_topk(g, rows, start=None, entry_rows=0, pairs=True, tiles=True, step=True):
    """`start`: the position of row 0 where the launcher knows it (prefill); None in a step. `pairs`: False for the
    builds before 6562d82, whose scan had no copy for two rows, nor the head weights beside the queries. `tiles`: False
    for the builds that had no k_dsa_scan_rows, the scan of 32 rows or more of a prefill pass. `step`: False for the
    builds whose steps had k_dsa_scan and the select of a prefill, whatever the index."""

    def fits(share):
        return keys + share * q <= BLOCK_SHARED_DEFAULT

    check_k11(g, rows, entry_rows)
    span = 256 if 256 * (g.idx_dim + 4) <= 40 * 1024 else 128
    keys, q = span * (g.idx_dim + 4), g.idx_heads * (g.idx_dim + pairs) * 4
    out, first = [], 0
    for group in split_rows(rows, SCORE_ROWS):
        if start is None or start + first + group > g.idx_topk:
            own = entry_rows or group  # the rows that see the same keys; a copy of the keys serves `share` of them
            if pairs:
                share = 4 if own >= 4 else own if entry_rows else 1
                while share > 1 and not fits(share):
                    share -= 1
            else:
                share = 4 if own >= 4 and fits(4) else 3 if own >= 2 and entry_rows and fits(3) else 1
            if tiles and start is not None and not entry_rows and group >= SCAN_ROWS and (g.idx_heads, g.idx_dim) == SCAN_SHAPE:
                out.append(launch("k_dsa_scan_rows", g.sm_count, 256, SCAN_ROWS_SMEM, SCAN_ROWS_SMEM))
            elif step and start is None and (g.idx_heads, g.idx_dim) == SCAN_SHAPE:
                out.append(launch("k_dsa_scan_step", g.sm_count * 2, 256, keys + min(own, 4) * q))
            else:
                out.append(launch(f"k_dsa_scan<{share}>", g.sm_count * 2, 256, keys + share * q))
        smem = 4 * ((1 << SEL_TOP) + g.idx_topk + 2 * SEL_WARPS + 4 + 256)
        pf_smem = 4 * ((1 << SEL_PF_TOP) + g.idx_topk + 2 * SEL_WARPS + 4 + 256)
        if step and start is None and smem <= BLOCK_SHARED_DEFAULT:
            out.append(launch("k_dsa_select_step", group, 32 * SEL_WARPS, smem))
        elif start is not None and start + first + group > SEL_PF_MIN_VIS and pf_smem <= BLOCK_SHARED_DEFAULT:
            out.append(launch("k_dsa_select_prefill", group, 32 * SEL_WARPS, pf_smem))
        else:
            out.append(launch("k_dsa_select", group, 512))
        first += group
    return out


def smqa_row_floats(heads, head_dim, blocks):
    return up(2 * heads * blocks, 32) + blocks * heads * up(head_dim, 32)


def k12(g, rows, parts_floats=None, entry_rows=0):
    """`parts_floats`: the scratch for partial sums; by default what hybrid.rs plans for a batched engine.
    A row of a batch is split over as many blocks as if its entry were the whole call: that split is the
    order of its sums."""
    if g.head_dim % 4 or g.head_dim > MAX_HEAD_DIM or g.attn_heads > SMQA_HEADS:
        raise DoesNotFit(f"K12: {g.attn_heads} heads of {g.head_dim}")
    chunks = ceil_div(g.idx_topk, SMQA_CHUNK)
    if parts_floats is None:
        parts_floats = STEP_ROWS * smqa_row_floats(g.attn_heads, g.head_dim, chunks)
    own = entry_rows or rows
    blocks = min(g.sm_count * 2 // (1 if own <= SMQA_DECODE_ROWS else own), chunks) if parts_floats else 1
    while blocks > 1 and own * smqa_row_floats(g.attn_heads, g.head_dim, blocks) > parts_floats:
        blocks -= 1
    blocks = ceil_div(chunks, ceil_div(chunks, max(blocks, 1)))
    if blocks > 1 and rows * smqa_row_floats(g.attn_heads, g.head_dim, blocks) > parts_floats:
        raise DoesNotFit(f"K12: the scratch for partial sums holds {parts_floats // smqa_row_floats(g.attn_heads, g.head_dim, blocks)} rows (hybrid.rs plans it), not {rows}")
    ng = ceil_div(g.head_dim, 128)
    row = (2 * g.head_dim + 8 * ng) // 4
    if g.head_dim % 32 == 0:
        words = 2 * SMQA_HEADS * SMQA_CHUNK + ng * SMQA_HEADS * 40
        out = [launch("k_smqa_tc", (rows, blocks), 256, 4 * (2 * SMQA_CHUNK * row + words + 2 * SMQA_CHUNK + 3 * SMQA_HEADS + 4), LINEAR_SMEM)]
    else:
        words = SMQA_HEADS * 256 + SMQA_HEADS * SMQA_CHUNK + ng * SMQA_CHUNK * SMQA_HEADS
        out = [launch("k_smqa", (rows, blocks), 256, 4 * (SMQA_CHUNK * row + words + SMQA_CHUNK + 3 * SMQA_HEADS + 2))]
    if blocks > 1:
        out.append(launch("k_smqa_merge", (rows, g.attn_heads), 256, 4 * (2 * blocks + 16)))
    return out


# ---- K13, L1: k13_head.cu, k13_screen.cu, l1_draft_screen.cu, head_rescore.cuh ---------------------------

SCREEN_CAP, SCREEN_MAX_D = 512, 4096
SCREEN_THREADS, SCREEN_BLOCKS = 480, 1093  # of k_head_screen: a block has 60 tiles, eight threads each


def rescore(m, rows, cap):
    tiles, groups = m.n // 16, m.k // 32
    u4 = groups % 16 == 0 and u4_smem(groups) <= LINEAR_SMEM
    ks = u4_ksplit(tiles, groups) if u4 else decode_ksplit(m)
    return launch("k_rescore_u4" if u4 else "k_rescore_mma", (min(cap, 128), rows), 32 * max(ks, 4))


# k_head_screen_rows<rows, tiles a warp, warps>, by the most rows it takes; and what it was before 7a314ff.
SCREEN_ROWS = {8: (8, 2, 12), 12: (12, 2, 12), 16: (16, 2, 12), 24: (24, 2, 8), STEP_ROWS: (32, 2, 8)}
SCREEN_ROWS_THAT_SPILL = {8: (8, 1, 32), 12: (12, 2, 16), 16: (16, 2, 12), 24: (24, 2, 12), STEP_ROWS: (32, 2, 8)}


def k13_screen(g, rows, entry_rows=0, cap=SCREEN_CAP, collect=True, shapes=SCREEN_ROWS, threads=SCREEN_THREADS):
    """The Q2 screen of the LM head and its rescore. `entry_rows` 0: the rows are one entry's."""
    m = matrices(g)["head"]
    tiles, d = m.n // 16, m.k
    window, blocks = entry_rows or rows, ceil_div(tiles, threads // 8)
    if m.n % 16 or d % 64 or d > SCREEN_MAX_D or blocks > SCREEN_BLOCKS:
        raise DoesNotFit(f"K13 screen: head [{m.n} x {d}]")
    if rows > STEP_ROWS or window > MAX_WINDOW or rows % window or rows // window > MAX_ENTRIES:
        raise DoesNotFit(f"K13 screen: {rows} rows, {window} per entry; at most {STEP_ROWS} (SPK_STEP_ROWS) and {MAX_WINDOW}")
    if rows <= 4:
        out = [launch(f"k_head_screen<{rows}>", blocks, threads, d * (1, 2, 4, 4)[rows - 1] * 4, SCREEN_MAX_D * 16)]
    else:
        rb, t, w = next(v for most, v in shapes.items() if rows <= most)
        row = rb * 4
        most = (BLOCK_SHARED - w * row) // row // 64 * 64
        window = up(ceil_div(d, ceil_div(d, most)), 64)
        out = [launch(f"k_head_screen_rows<{rb},{t},{w}>", min(ceil_div(tiles, 4 * t), 48), w * 32, (window + w) * row, BLOCK_SHARED)]
    if collect:
        out += [launch("k_head_collect", (16, rows), 1024), launch("k_head_order", rows, 1024), rescore(m, rows, cap)]
    return out


def head_post(g, m, rows, argmax, kernel="k_head_post"):
    want = 1 if argmax else ceil_div(m.n * rows, 262144) * 32
    return launch(kernel, min(max(want, 1), g.sm_count), 1024)


def shares_full_head(g, entries, window):
    """Whether device.rs hands K13 the bare full head of all entries at once: the released head, where the rows together
    take fewer reads of it (`shares_full_head`). A step's other full heads are launched by entry."""
    rows = entries * window
    released = (g.vocab, g.d_model) == (NANO.vocab, NANO.d_model)
    return released and rows <= STEP_ROWS and entries <= MAX_ENTRIES and ceil_div(rows, U4_MAX_ROWS) < entries * ceil_div(window, U4_MAX_ROWS)


def k13_full(g, rows, entry_rows=0):
    """The bare full head. Of several entries its rows are one window, with one check for all their control blocks."""
    m, shared = matrices(g)["head"], 0 < entry_rows < rows
    if shared and (rows % entry_rows or rows > STEP_ROWS or rows // entry_rows > MAX_ENTRIES):
        raise DoesNotFit(f"K13: {rows} rows, {entry_rows} an entry: not a full head that entries can share")
    return [*linear(m, rows), head_post(g, m, rows, argmax=False, kernel="k_head_check" if shared else "k_head_post")]


def one_entry(rows, entry_rows):
    """A full head with a screen or an argmax has one control block or none to write."""
    if 0 < entry_rows < rows:
        raise DoesNotFit(f"K13: {rows} rows, {entry_rows} an entry: not a full head that entries can share")


def k13_audit(g, rows, entry_rows=0):
    """The full head and the screen in one call."""
    one_entry(rows, entry_rows)
    return [*k13_full(g, rows), *k13_screen(g, rows, entry_rows)]


def l1_full(g, rows, entry_rows=0):
    """The draft head without its screen: the full INT4 head and an argmax."""
    one_entry(rows, entry_rows)
    m = matrices(g)["draft_head"]
    return [*linear(m, rows), head_post(g, m, rows, argmax=True)]


def l1(g, rows, entry_rows=0, cap=SCREEN_CAP):
    m = matrices(g)["draft_head"]
    d = m.k
    if m.n % 16 or d % 64 or m.n > 65536 or d > SCREEN_MAX_D:
        raise DoesNotFit(f"L1: head [{m.n} x {d}]")
    if rows > (MAX_ENTRIES if entry_rows else 4) or rows % (entry_rows or rows):
        raise DoesNotFit(f"L1: {rows} rows; at most {MAX_ENTRIES} of several entries, 4 of one")
    wide = BLOCK_SHARED - 32 * 4 * 8
    out = []
    for r in split_rows(rows, 8 if d * 32 <= wide and rows > 4 else 4):
        width = r if r <= 4 else 8
        blocks = 64 if r <= 4 or m.n > 48 * 1024 else 48
        smem = d * (1 if r == 1 else 2 if r == 2 else 4 if r <= 4 else 8) * 4
        out.append(launch(f"k_q2_screen<{width}>", blocks, up(16 * ceil_div(m.n // 16, blocks), 32), smem, SCREEN_MAX_D * 16 if r <= 4 else wide))
    return [*out, launch("k_q2_select", rows, 1024), rescore(m, rows, cap), launch("k_pick", rows, 128)]


# ---- K14, L2, the step graph's glue ----------------------------------------------------------------------


def k14(g, rows, logits=False):
    """`logits`: sampling from the full head's logits, which takes a greedy pre-pass."""
    if rows > 8:
        raise DoesNotFit(f"K14: {rows} rows; sample_verify handles 1..=8")
    out = [launch("k_sample_verify", 1, 1024)]
    if logits:
        parts = min(max(min(ceil_div(g.vocab, 4096), ceil_div(g.sm_count, rows)), 1), 64)
        out.insert(0, launch("k_pick_parts", (parts, rows), 1024))
    return out


W2_ROUND, W2_TILE, W2_MAX_ROWS, W2_MOST_ROUTES = 32, 256, 16, 32  # l2_sparse_w2.cu kRound, kTile, kMaxRows, kMaxTopK
W2_MOST_HIDDEN = 4096  # SPK_M2_W2_MAX_MID


def l2(g, rows):
    if rows > W2_MAX_ROWS:
        raise DoesNotFit(f"L2: {rows} rows; at most {W2_MAX_ROWS} (kMaxRows)")
    check_experts("L2", g, 32, W2_MOST_ROUTES)
    if g.expert_hidden > W2_MOST_HIDDEN:
        raise DoesNotFit(f"L2: experts [{g.expert_hidden}, {g.expert_latent}]; n_mid is at most {W2_MOST_HIDDEN} (SPK_M2_W2_MAX_MID)")
    smem = 4 * g.expert_hidden + 4 * W2_ROUND * W2_TILE
    return [launch("k_w2_sparse", (rows * g.top_k, ceil_div(g.expert_latent, W2_TILE)), 512, smem), launch("k_expert_reduce", rows, 256, 4 * (g.expert_latent + 8))]


def glue(entries, drafts=0):
    if entries > MAX_ENTRIES or drafts >= MAX_WINDOW:
        raise DoesNotFit(f"sg_begin: {entries} entries, {drafts} drafts; at most {MAX_ENTRIES} (SPK_SG_MAX_ENTRIES) and {MAX_WINDOW - 1}")
    return [launch("k_sg_begin", 1, 32 * entries), launch("k_sg_end", 1, 32 * entries)]


# ---- the launchers of a step and of a prefill pass ----------------------------------------------------------


def _each(entries, window):
    """`entry_rows` as hybrid.rs passes it: 0 for a single stream."""
    return window if entries > 1 else 0


LINEARS = "wqkv_gate", "gdp_o_proj", "mlp_w1", "mlp_w2", "shared_w1", "shared_w2", "eagle", "dsa_qkv", "dsa_o_proj", "wq_b", "latent_down", "latent_up"

# {name: (what its rows are, plan(geometry, entries, window))}, in kernel order. K14 is launched entry by entry (device.rs),
# and so is the full head in an audit; the plan is one entry's. "k13 shared head" is the bare full head as a step has it: one
# launch plan for all entries where that saves a read, else one entry's. The engine uses neither L2 nor the glue.
STEP = (
    {
        "k01 embed": ("step", lambda g, n, w: k01(g, n * w, w)),
        "k02 resid_norm": ("step", lambda g, n, w: k02(g, n * w)),
    }
    | {f"k03 {name}": ("step", lambda g, n, w, name=name: linear(matrices(g)[name], n * w)) for name in LINEARS}
    | {
        "k05 router": ("step", lambda g, n, w: k05(g, n * w, _each(n, w))),
        "k06 W25 experts": ("step", lambda g, n, w: k06(g, n * w)),
        "k08 MXFP4 experts": ("entries", lambda g, n, w: k08(g, n)),
        "k08 W2 by column": ("entries", lambda g, n, w: k08(g, n, columns=1)),
        "k08 packed scales": ("entries", lambda g, n, w: k08(g, n, packed=True)),
        "k08 MXFP4_S2 experts": ("entries", lambda g, n, w: k08(g, n, fmt=MXFP4_S2)),
        "k09 gdp": ("window", lambda g, n, w: k09(g, w, n)),
        "k11 append": ("step", lambda g, n, w: k11_append(g, n * w, entry_rows=_each(n, w))),
        "k11 top-k": ("step", lambda g, n, w: k11_topk(g, n * w, entry_rows=_each(n, w))),
        "k12 attention": ("step", lambda g, n, w: k12(g, n * w, entry_rows=_each(n, w))),
        "k13 screen": ("step", lambda g, n, w: k13_screen(g, n * w, _each(n, w))),
        "k13 full head": ("window", lambda g, n, w: k13_full(g, w)),
        "k13 shared head": ("step", lambda g, n, w: k13_full(g, n * w, w) if shares_full_head(g, n, w) else k13_full(g, w)),
        "k14 sample": ("window", lambda g, n, w: k14(g, w)),
        "k14 from logits": ("window", lambda g, n, w: k14(g, w, logits=True)),
        "l1 draft screen": ("entries", lambda g, n, w: l1(g, n, _each(n, 1))),
        "l2 sparse W2": ("entries", lambda g, n, w: l2(g, n)),
        "step graph glue": ("entries", lambda g, n, w: glue(n, w - 1)),
    }
)

NOT_IN_PREFILL = ("router_gate", "wk_wp", "head", "draft_head", "mtp_latent_down")  # K05, K11, K13 and L1 have them, or no pass does

# {name: plan(geometry, rows)} of a prefill pass.
PASS = {
    "k04 every matrix": lambda g, r: [x for m in matrices(g).values() if m.name not in NOT_IN_PREFILL for x in linear(m, r, steps=False)],
    "k04 with --prefill-fp8 all": fp8_pass,
    "k05 router, prefill": lambda g, r: k05(g, r, steps=False),
    "k07 W25 experts, prefill": k07,
    "k07 through the ring": expert_ring,
    "k08 experts, prefill": k08,
    "k08 W2 by column, prefill": lambda g, r: k08(g, r, columns=1),
    "k10 gdp, prefill": k10,
    "k11 append, prefill": lambda g, r: k11_append(g, r, from_ctl=False),
    "k11 top-k, prefill": lambda g, r: k11_topk(g, r, start=0),
    "k12 attention, prefill": lambda g, r: k12(g, r, parts_floats=0),
}


def step_of(kind, rows):
    """(entries, window) of a step that gives a launcher so many rows, or None. For rows of a whole step: one stream
    up to eight, or else at most sixteen streams of the narrowest window."""
    if kind == "window":
        return 1, rows
    if kind == "entries":
        return rows, 1
    if rows <= MAX_WINDOW:
        return 1, rows
    return next(((rows // w, w) for w in range(1, MAX_WINDOW + 1) if rows % w == 0 and rows // w <= MAX_ENTRIES), None)


def _by_rows(kind, plan):
    def by_rows(g, rows):
        if not (step := step_of(kind, rows)):
            raise DoesNotFit(f"no step has {rows} rows: at most {MAX_ENTRIES} streams, all with the same window of up to {MAX_WINDOW}")
        return plan(g, *step)

    return by_rows


def launchers():
    """{name: (what one call's rows are, plan(geometry, rows))}; prefill's last."""
    return {name: (kind, _by_rows(kind, plan)) for name, (kind, plan) in STEP.items()} | {name: ("pass", plan) for name, plan in PASS.items()}


MOST_ROWS = {"step": STEP_ROWS, "window": MAX_WINDOW, "entries": MAX_ENTRIES, "pass": 8192}
DECODE_ROWS, PASS_ROWS = [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32], [16, 256, 1024, 4096, 8192]


ROWS_ARE = {
    "step": "rows of a step, entries x window",
    "window": "rows of one entry's window, 1 + K",
    "entries": "one row per entry",
    "pass": "rows of a prefill pass",
}


def shared_of(x):
    """A launch's static and dynamic shared memory, or None for a kernel that budget.json does not have."""
    try:
        return x.shared
    except LookupError:
        return None


def most_dynamic(g=NANO):
    """{kernel: the most dynamic shared memory a launcher gives its blocks}, over every number of rows it takes."""
    out = {}
    for kind, plan in launchers().values():
        # 2,049 and 2,052: K11 scans one and four rows on their own, behind the whole groups that see no more than it selects.
        for rows in range(1, MOST_ROWS[kind] + 1) if kind != "pass" else [1, 4, 8, 2049, 2052, *PASS_ROWS]:
            try:
                launches = plan(g, rows)
            except DoesNotFit:
                continue
            for x in launches:
                out[x.kernel] = max(out.get(x.kernel, 0), x.dynamic)
    return out


def parse_rows(text):
    rows = []
    for part in text.split(","):
        lo, to, hi = part.partition("-")
        first, last = int(lo), int(hi if to else lo)
        if not 1 <= first <= last:
            raise ValueError(text)
        rows += range(first, last + 1)
    return rows


def parse_steps(text):
    steps = [tuple(map(int, part.split("x"))) for part in text.split(",")]
    if any(len(step) != 2 or min(step) < 1 for step in steps):
        raise ValueError(text)
    return steps


def overview(g, rows, plans):
    lines = []
    for name, (kind, plan) in plans.items():
        cells = []
        for r in rows:
            if r > MOST_ROWS[kind]:
                cells.append("")
                continue
            try:
                launches = plan(g, r)
            except DoesNotFit as e:
                cells.append(f"no: {e.need:,}" if e.need else "no")
                continue
            known = [n for x in launches if (n := shared_of(x)) is not None]
            most = max(x.dynamic for x in launches) if len(known) < len(launches) else 0
            cells.append(f"{max([most, *known]):,}" + "?" * (len(known) < len(launches)))
        lines.append([name, kind, *cells])
    return table(["launcher", "rows are", *map(str, rows)], lines, left=2)


def detail(g, rows, name, kind, plan):
    lines = []
    for r in rows or (PASS_ROWS if kind == "pass" else filter(lambda r: step_of(kind, r), range(1, MOST_ROWS[kind] + 1))):
        try:
            if r > MOST_ROWS[kind]:
                raise DoesNotFit(f"{r} {ROWS_ARE[kind]}; at most {MOST_ROWS[kind]}")
            for x, n in Counter(plan(g, r)).items():
                grid = "x".join(str(n) for n in x.grid[: 3 if x.grid[2] > 1 else 2 if x.grid[1] > 1 else 1])
                shared = shared_of(x)
                static, total, allowed, fits = ("?", "?", "?", "?") if shared is None else (f"{x.static:,}", f"{shared:,}", f"{x.allowed:,}", "yes" if shared <= x.allowed else "NO")
                lines.append([r, x.kernel, n, grid, x.threads, static, f"{x.dynamic:,}", total, allowed, fits])
        except DoesNotFit as e:
            lines.append([r, "refused", "", "", "", "", "", *(f"{b:,}" if b else "" for b in (e.need, e.allowed)), "NO"])
    return f"{name}: {ROWS_ARE[kind]}\n" + table(["rows", "kernel", "launches", "grid", "threads", "static B", "dynamic B", "total B", "allowed B", "fits"], lines, left=2)


def k09_table(g, rows):
    """What fills a k_gdp_step block, by the rows of a window. None if K09 has no block for any of them."""
    rows = [r for r in rows if r <= GDP_MAX_ROWS]
    try:
        k09_threads(g)
    except DoesNotFit:
        rows = []
    if not rows:
        return None
    parts, layouts = [k09_parts(g, r) for r in rows], [k09_layout(g, r) for r in rows]
    lines = [[what, *(f"{p[what]:,}" for p in parts)] for what in parts[0]]
    lines.append(["all of them", *(f"{sum(p.values()):,}" for p in parts)])
    lines.append(["a block takes", *(f"{need:,}" for _, need in layouts)])
    lines.append(["layout", *(i + 1 for i, _ in layouts)])
    return table(["part of a block, B", *map(str, rows)], lines) + "\nlayouts: " + ", ".join(f"{i}: {what}" for i, what in enumerate(K09_LAYOUTS, 1))


# The kernels of the experts add up a row's output in one of three orders (k06_experts.cu, at the top; those of k06_batch.cu,
# k08_batch.cu, k08_s2.cu, k08_prefill.cu and k08_columns.cu keep the order of the kernel that they stand for). Beyond the rows of one, a launcher takes the next.
SUMS = {
    **dict.fromkeys(("k_expert_line", "k_expert_batch_w1", "k_expert_batch_w2", "k_expert_batch_mxfp4", "k_s2_line"), "line"),
    **dict.fromkeys(("k_expert", "k_s2_wide", "k_expert_mxfp4_gemm"), "tile"),
    **dict.fromkeys(("k_w2_columns<0,4,0>", "k_w2_columns<0,4,1>"), "line"),
    **dict.fromkeys(("k_w2_columns<1,2,0>", "k_w2_columns<1,2,1>", "k_w2_columns_gemm"), "tile"),
    "k_expert_gemm": "gemm",
}


def sums(launches):
    return [SUMS[name] for x in launches if (name := x.kernel if x.kernel in SUMS else x.kernel.partition("<")[0]) in SUMS]


def step_table(g, entries, window):
    """What each launcher does with a step of so many streams and rows a stream."""
    lines, refused = [], 0
    for name, (_, plan) in STEP.items():
        try:
            launches = plan(g, entries, window)
        except DoesNotFit as e:
            refused += 1
            lines.append([name, "refuses", str(e)])
            continue
        kernels = Counter(x.kernel for x in launches)
        passes = sum(n for k, n in kernels.items() if k.startswith("k_linear") and k != "k_linear_parts")
        said = [", ".join(f"{n} x {k}" if n > 1 else k for k, n in kernels.items())]
        said += [f"{passes} passes over the matrix"] * (passes > 1)
        if (order := sums(launches)) and order != sums(plan(g, 1, window)):  # this table's K08 is the drafter's, so the text stays what it is
            said.append(f"not the sums of a stream alone, nor its bits: its {'drafts' if name.startswith('k08') else 'text'} can depend on its company")
        lines.append([name, len(launches), "; ".join(said)])
    return f"{entries} x {window}, {entries * window} rows: {refused} of {len(STEP)} launchers refuse\n" + table(["launcher", "launches", "kernels, or why not"], lines, left=3)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("only", nargs="*", help="launchers, by the start of their name: k09, 'k03 mlp', …")
    ap.add_argument("--rows", type=parse_rows, help="such as 1-8 or 1,3,24")
    ap.add_argument("--steps", type=parse_steps, help="streams x rows a stream, such as 8x3,16x1: what every launcher does with them, or why it refuses")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=N", help="another geometry: " + ", ".join(f.name for f in fields(Geometry)))
    a = ap.parse_args(argv)
    try:
        g = replace(NANO, **{k: int(v) for k, _, v in (s.partition("=") for s in a.set)})
    except (TypeError, ValueError) as e:
        ap.error(f"--set: {e}")
    plans = launchers()
    if a.steps:
        if a.only or a.rows:
            ap.error("--steps shows every launcher of a step, and takes no --rows")
        print("\n\n".join(step_table(g, *step) for step in a.steps))
        return 0
    if unknown := [start for start in a.only if not any(name.startswith(start) for name in plans)]:
        ap.error(f"no launcher starts with {' or '.join(unknown)}; there are: {', '.join(plans)}")
    if not a.only:
        print("Shared memory of the block that takes most in a call, static and dynamic, bytes. `no`: the launcher refuses the rows.\n")
        out = overview(g, a.rows or DECODE_ROWS, {n: p for n, p in plans.items() if p[0] != "pass"})
        out += "\n\n" + overview(g, a.rows or PASS_ROWS, {n: p for n, p in plans.items() if p[0] == "pass"})
    else:
        tables = []
        for name, (kind, plan) in plans.items():
            if name.startswith(tuple(a.only)):
                tables.append(detail(g, a.rows, name, kind, plan))
                if name == "k09 gdp":
                    tables.append(k09_table(g, a.rows or range(1, GDP_MAX_ROWS + 1)))
        out = "\n\n".join(filter(None, tables))
    print(out)
    if "?" in out:
        print("\n?: a kernel that is newer than budget.json, so its static shared memory is not known. `report.py --write` renews the file.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
