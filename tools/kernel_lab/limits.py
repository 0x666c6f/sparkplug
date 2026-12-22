#!/usr/bin/env python3
"""Rows x geometry -> the grids and the shared memory of every kernel launcher. No GPU, no compiler.

    python3 -IB tools/kernel_lab/limits.py                 bytes per block, every launcher, by rows
    python3 -IB tools/kernel_lab/limits.py k09 [k13 …]     each launch of these launchers in detail
    python3 -IB tools/kernel_lab/limits.py k09 --rows 1-8 --max-chain 7 --pieces 2

Each function below is the launch plan of one launcher of crates/sparkplug-cuda, with the names it has
there, and gives what that launcher would hand to CUDA: kernel, grid, threads per block and dynamic
shared memory. A launcher that would refuse the rows raises DoesNotFit. test_limits.py runs the real
launchers against a recording stand-in for the CUDA runtime and compares launch by launch, so a
change of a launcher's plan that is not repeated here fails there.

"Rows" are the activation rows of one call: for K09, K14 and the full head the window of one entry (1 + K),
for the drafter's launchers one row per entry, for the others all rows of a step (entries x window), and
in prefill the rows of a pass.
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
STEP_ROWS, MAX_ENTRIES, MAX_BATCH = 24, 8, 16  # rt_internal.h, sparkplug_cuda.h


def ceil_div(a, b):
    return -(-a // b)


def up(x, a):
    return ceil_div(x, a) * a


class DoesNotFit(Exception):
    """The launcher returns SPK_E_UNSUPPORTED or SPK_E_INVALID. `need`: the bytes it would take, if that is why."""

    def __init__(self, what, need=None):
        super().__init__(what)
        self.need = need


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


def k01(g, rows):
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
GEMM_ROWS, GEMM_WARPS = 96, 24
GEMM_SMEM = 4 * (4096 + GEMM_WARPS * 64) + GEMM_ROWS * 256 * 2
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
    if u4_applies(m, rows, commit):
        return [launch_u4(m)]
    if not commit and (steps or rows <= U4_MAX_ROWS) and u4_applies(m, 1):
        return [launch_u4(m) if r == 1 else launch_u4_rows(m, r) for r in split_rows(rows, u4_window_rows(m, rows))]
    if commit or steps or rows <= 8:
        ks = decode_ksplit(m, hint)
        per = 1 if commit else min(rows, 8)
        while per > 1 and decode_smem(m.fmt, ks, per, m.k) > LINEAR_SMEM:
            per -= 1
        if (need := decode_smem(m.fmt, ks, per, m.k)) > LINEAR_SMEM:
            raise DoesNotFit(f"K03: K = {m.k} does not fit the activation staging", need)
        kernel = f"k_linear_decode<{FMT[m.fmt]}>"
        return [launch(kernel, ceil_div(tiles, 4), 128 * ks, decode_smem(m.fmt, ks, r, m.k), LINEAR_SMEM) for r in split_rows(1 if commit else rows, per)]
    blocks = ceil_div(rows, GEMM_ROWS)
    slab = min(blocks, max((12 << 20) // (2 * m.k) // GEMM_ROWS, 1))
    return [launch(f"k_linear_gemm<{FMT[m.fmt]}>", (slab, ceil_div(tiles, GEMM_WARPS), ceil_div(blocks, slab)), GEMM_WARPS * 32, GEMM_SMEM, LINEAR_SMEM)]


def linear_batch_takes(m, rows, commit=False, hint=1, wide_window=True):
    """Whether the batch kernels take a step's rows, in one pass over the matrix (`spk_linear_batch_takes`).
    wide_window: also a window that `k_linear_u4_rows` cannot hold. Before b6f4d18 that took two launches of it."""
    if commit or rows < 2 or rows > STEP_ROWS or m.n % 16 or m.k % 32 or m.fmt == "bf16":
        return False
    u4 = u4_applies(m, 1)
    ks = u4_ksplit(m.n // 16, m.k // 32) if u4 else decode_ksplit(m, hint)
    if m.n * rows * ks * 4 > LINEAR_PARTS_BYTES:
        return False
    if rows <= U4_MAX_ROWS:
        return wide_window and u4 and u4_rows_smem(m.k // 32, rows, U4_WARPS) > LINEAR_SMEM
    return u4 or rows > 8 or decode_smem(m.fmt, ks, rows, m.k) > LINEAR_SMEM


def plan_units(tiles, groups, ks, warps, cap):
    """`plan_units`: (grid, column ranges per block, tiles per block and round, groups staged at a time)."""
    reach = ceil_div(groups, ks)
    rb = min(ks, warps)
    while rb > 1 and (rb * reach > cap or ks % rb or warps % rb):
        rb -= 1
    jb = ceil_div(ks, rb)
    ib, most = max(48 // jb, 1), warps // rb
    rounds = ceil_div(tiles, ib * most)
    tb = ceil_div(tiles, ib * rounds)
    have = rb * reach
    window = ceil_div(have, ceil_div(have, cap))
    return (ceil_div(tiles, rounds * tb), jb), rb, tb, window


def linear_batch(m, rows, hint=1):
    tiles, groups = m.n // 16, m.k // 32
    if u4_applies(m, 1):
        ns, w = next(v for most, v in [(4, (2, 24)), (6, (3, 24)), (8, (4, 24)), (12, (6, 24)), (16, (8, 24)), (STEP_ROWS, (12, 16))] if rows <= most)
        per_group = ns * 72 * 4
        grid, rb, tb, window = plan_units(tiles, groups, u4_ksplit(tiles, groups), w, (LINEAR_SMEM - w * 256) // per_group)
        first = launch(f"k_linear_u4_batch<{ns},{w}>", grid, rb * tb * 32, window * per_group + rb * tb * 256, LINEAR_SMEM)
    else:
        nb = 1 if rows <= 8 else 2 if rows <= 16 else 3
        per_group = nb * (512 + (32 if m.fmt == "int4" else 0))
        grid, rb, tb, window = plan_units(tiles, groups, decode_ksplit(m, hint), 16, (LINEAR_SMEM - 1024) // per_group)
        first = launch(f"k_linear_fp16_batch<{FMT[m.fmt]},{nb},16>", grid, rb * tb * 32, 1024 + window * per_group, LINEAR_SMEM)
    return [first, launch("k_linear_parts", ceil_div(m.n, 64), 512)]


def linear(m, rows, steps=True, commit=False, hint=1, wide_window=True):
    """K03 (`steps`, the rows of a step program) or K04 (prefill, the router's gate there, the full head)."""
    if m.fmt != "bf16" and (m.n % 16 or m.k % 32) or m.wht64 and m.n % 64:
        raise DoesNotFit(f"K03: malformed {m.name} [{m.n}, {m.k}]")
    if m.fmt == "bf16":
        if not commit and not steps and rows > 8 and m.n % 16 == 0 and m.k % 32 == 0:
            return launch_tiles(m, rows, commit, steps, hint)
        return [launch("k_linear_decode_bf16", ceil_div(m.n, 64), 256) for _ in split_rows(1 if commit else rows, 8)]
    if steps and linear_batch_takes(m, rows, commit, hint, wide_window):
        return linear_batch(m, rows, hint)
    return launch_tiles(m, rows, commit, steps, hint)


# ---- K05 ------------------------------------------------------------------------------------------


def k05(g, rows, entry_rows=0, gate_once=True):
    """`gate_once`: False for the builds up to b809f2a, which read the gate of a batch once per eight rows."""
    if rows > 8 and entry_rows and gate_once and 8 * g.d_model * 2 <= BLOCK_SHARED_DEFAULT:
        out = [launch("k_router_gate_rows", (ceil_div(g.experts, 32), ceil_div(rows, 8)), 512, 8 * g.d_model * 2)]
    elif rows <= 8 or entry_rows:
        out = [launch("k_router_gate", ceil_div(g.experts, 8), 256) for _ in split_rows(rows, 8)]
    else:
        out = linear(matrices(g)["router_gate"], rows, steps=False)
    smem = 4 * (8 * g.experts + 3 * 256 + 8)
    out.append(launch("k_router_select", 1 if rows <= 8 else ceil_div(rows, 8), 256, smem))
    if rows > 8:
        out.append(launch("k_router_fill", ceil_div(g.experts, 8), 256, g.experts * 4))
    return out


# ---- K06, K07, K08: k06_experts.cu ------------------------------------------------------------------

W25, MXFP4 = 0, 1
LINE_ROWS = {"k06": 32, "k07": 4, "k08": MAX_ENTRIES}


def expert_parts(fmt, n_mid, k_lat):
    """Offsets of a record's four parts (W1 codes, W1 scales, W2 codes, W2 scales), and its bytes."""
    if fmt == W25:
        code, s1, s2 = n_mid * k_lat // 4, n_mid * (k_lat // 64) * 2, k_lat * (n_mid // 64) * 2
    else:
        code, s1, s2 = n_mid * k_lat // 2, n_mid * (k_lat // 32), k_lat * (n_mid // 32)
    return (0, code, code + s1, 2 * code + s1), 2 * code + s1 + s2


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


def experts(g, fmt, rows, line_rows, queue=True):
    """queue: k_expert_line's blocks take their items from a queue and hold the next one in a word of shared
    memory. Before a738908 each block had its items from the start."""
    n_mid, k_lat, routes = g.expert_hidden, g.expert_latent, rows * g.top_k
    maxg = min(g.experts, routes)
    groups = 2 * (maxg + 1)
    out = []
    if rows <= line_rows and lines_fit(fmt, n_mid, k_lat):
        for stage, n, k in ((1, n_mid, k_lat), (2, k_lat, n_mid)):
            out_rows = 64 if stage == 1 else 16
            share = 3 if stage == 1 and rows > 1 else 1
            starts = 2 if (k // (64 if fmt == W25 else 32)) % 8 else 1
            kernel = f"k_expert_line<{fmt},{stage},{share},{starts}>"
            smem = 4 * (share * (k // 2 + 2 * out_rows) + share + int(queue) + groups)
            held = g.sm_count * max(blocks_per_sm(compiled(kernel)["registers"], 128, smem), 1)
            out.append(launch(kernel, min(routes * (n // out_rows), held), 128, smem))
    elif rows > 8 and fmt == W25 and n_mid % 128 == 0 and k_lat % 128 == 0 and 4 * (max(gemm_words(1)[0], gemm_words(2)[0]) + groups) <= LINEAR_SMEM:
        for stage, n in ((1, n_mid), (2, k_lat)):
            words, item = gemm_words(stage)
            worst = (maxg + routes // item) * ceil_div(ceil_div(n, 16), 24 * stage)
            out.append(launch(f"k_expert_gemm<{stage},{stage},256,1>", min(worst, g.sm_count), 768, 4 * (words + groups), LINEAR_SMEM))
    else:
        nb = 1 if rows <= 8 else 4
        for stage, subs, tiles in ((1, ceil_div(n_mid, 64), 4), (2, k_lat // 16, 1)):
            worst = (maxg + routes // (8 * nb)) * subs
            smem = 4 * (256 + 4 * 32 * nb * 4 + 8 * nb * 16 * tiles + groups)
            out.append(launch(f"k_expert<{fmt},{stage},{nb}>", min(worst, g.sm_count * 8), 128, smem))
    out.append(launch("k_expert_reduce", rows, 256, 4 * (k_lat + 8)))
    return out


def k06(g, rows, queue=True):
    return experts(g, W25, rows, LINE_ROWS["k06"], queue)


def k07(g, rows):
    return experts(g, W25, rows, LINE_ROWS["k07"])


def k08(g, rows, queue=True):
    return experts(g, MXFP4, rows, LINE_ROWS["k08"], queue)


# ---- K09, K10 ---------------------------------------------------------------------------------------

GDP_SMEM, GDP_MAX_ROWS, GDP_MAX_CHAIN = 101376, 8, 3
STATE_PER_THREAD, SCAN_THREADS, PREP_WARPS = 8, 1024, 8


def gdp_threads(g):
    per_row = g.key_dim // STATE_PER_THREAD
    threads = up(g.value_dim * per_row, 32)
    if g.key_dim % STATE_PER_THREAD or per_row & (per_row - 1) or per_row > 32 or threads > SCAN_THREADS or g.value_dim % 2 or g.d_model % 2:
        raise DoesNotFit(f"K09/K10: key dimension {g.key_dim}, value dimension {g.value_dim} or d_model {g.d_model}")
    return per_row, threads


def factor_bytes(g):
    """One head's factor record (`SPK_GDP_FACTOR_COMMIT`), copied in whole 16 bytes where its share of the state allows."""
    b = 4 * (g.householder * (g.key_dim + g.value_dim) + 1)
    return up(b, 16) if up(b, 16) <= g.value_dim * g.key_dim * 4 else b


def k09_parts(g, rows, factor=True, max_chain=GDP_MAX_CHAIN, pieces=1):
    """[(what, bytes)] of a k_gdp_step block, in the order of the kernel's layout; each starts at a multiple of 16.

    pieces: a kernel that stages the gates' operands, weights and x, in so many parts of d (today: whole). A gate
    is a sum over eight segments of d, added in order, so each part's segments can join a running sum before the
    next part takes their place: the same additions. The recurrence later keeps value_dim floats a role there."""
    roles, channels = g.householder + 1, g.key_dim + g.householder * (g.key_dim + g.value_dim)
    held = PREP_WARPS * 32 if pieces == 1 else max((ceil_div(PREP_WARPS, pieces) + 1) * 32, g.value_dim)
    return [
        ("gate weights", up(roles * ceil_div(g.d_model, pieces) * 2, 16)),
        ("x", up(rows * ceil_div(g.d_model, pieces) * 2, 16)),
        ("u", up(rows * (channels + g.value_dim) * 2, 16)),
        ("conv window", up(channels * 6, 16)),
        ("conv weights", up(channels * 8, 16)),
        ("o_norm", up(g.value_dim * 2, 16)),
        ("records", up(rows * g.record_floats * 4, 16)),
        ("1/norms", up(rows * roles * 4, 16)),
        ("segments", up(roles * rows * held * 4, 16)),
        ("factor records", up(max_chain * factor_bytes(g), 16) if factor else 0),
    ]


def k09(g, rows, entries=1, factor=True, max_chain=GDP_MAX_CHAIN, pieces=1):
    per_row, threads = gdp_threads(g)
    if rows > GDP_MAX_ROWS:
        raise DoesNotFit(f"K09: {rows} rows per entry; a window has at most {GDP_MAX_ROWS}")
    if factor and g.householder * (g.key_dim + g.value_dim) + 1 > g.value_dim * g.key_dim:
        raise DoesNotFit("K09: a factor record does not fit a head's state")
    need = sum(b for _, b in k09_parts(g, rows, factor, max_chain, pieces))
    if g.value_dim > PREP_WARPS * 32 or need > GDP_SMEM:
        raise DoesNotFit(f"K09: {rows} rows need {need:,} B of shared memory; a block has {GDP_SMEM:,}", need)
    special = per_row == 16 and rows in (1, 3)
    return [launch(f"k_gdp_step<{16 if special else 0},{rows if special else 0}>", (g.gdp_heads, entries), threads, need, GDP_SMEM)]


def k10(g, rows):
    per_row, threads = gdp_threads(g)
    if g.key_dim > 256:
        raise DoesNotFit(f"K10: key dimension {g.key_dim}")
    roles = g.householder + 1
    if rows < 16:
        return [launch("k_gdp_prep", (g.gdp_heads, min(rows * roles, 16384)), 256), launch("k_gdp_scan", g.gdp_heads, threads)]
    out = [
        launch("k_gdp_gates", (ceil_div(g.gdp_heads * roles, 8), ceil_div(rows, 8)), 256),
        launch("k_gdp_prep_rows", ceil_div(rows * roles * g.gdp_heads, PREP_WARPS), 256),
    ]
    part = g.value_dim // 4
    aligned = g.record_floats % 4 == 0 and g.conv_channels % 2 == 0 and part % 2 == 0
    part_threads = up(part * per_row, 32)
    if aligned and g.value_dim % 4 == 0 and part <= 64 and g.householder <= 4 and part_threads <= SCAN_THREADS // 2:
        smem = 8 * (4 * up(g.record_floats, 32) + 2 * part) + 8 * part
        out.append(launch(f"k_gdp_scan_rows<{16 if per_row == 16 else 0}>", (g.gdp_heads, 4), part_threads, smem))
        out.append(launch("k_gdp_norm", (g.gdp_heads, ceil_div(rows, 8)), 256))
    else:
        out.append(launch("k_gdp_scan", g.gdp_heads, threads))
    return out


# ---- K11, K12: k11_dsa.cu -----------------------------------------------------------------------------

SCORE_ROWS = 256  # hybrid.rs: the rows of scores the scratch holds
MAX_CONTEXT = 524288  # hybrid.rs MAX_CONTEXT_CAP; the engine may serve less
SMQA_DECODE_ROWS, SMQA_CHUNK, SMQA_HEADS = 4, 32, 16


def k11_append(g, rows, from_ctl=True, max_context=MAX_CONTEXT, entry_rows=0):
    nout = g.idx_dim + g.idx_heads
    out = []
    for group in split_rows(rows, SCORE_ROWS * max_context // nout):
        if (entry_rows or not from_ctl) and group >= 4 and 4 * g.d_model * 2 <= BLOCK_SHARED_DEFAULT:
            out.append(launch("k_dsa_dots_rows", (ceil_div(nout, 8), ceil_div(group, 4)), 256, 4 * g.d_model * 2))
        else:
            out.append(launch("k_dsa_dots", (ceil_div(nout, 8), group), 256, g.d_model * 2))
        out.append(launch("k_dsa_append", group, 256))
    return out


def k11_topk(g, rows, start=None, entry_rows=0):
    """`start`: the position of row 0 where the launcher knows it (prefill); None in a step."""

    def fits(share):
        return keys + share * q <= BLOCK_SHARED_DEFAULT

    span = 256 if 256 * (g.idx_dim + 4) <= 40 * 1024 else 128
    keys, q = span * (g.idx_dim + 4), g.idx_heads * g.idx_dim * 4
    out, first = [], 0
    for group in split_rows(rows, SCORE_ROWS):
        if start is None or start + first + group > g.idx_topk:
            own = entry_rows or group  # the rows that see the same keys; a copy of the keys serves `share` of them
            share = 4 if own >= 4 and fits(4) else 3 if own >= 2 and entry_rows and fits(3) else 1
            out.append(launch(f"k_dsa_scan<{share}>", g.sm_count * 2, 256, keys + share * q))
        out.append(launch("k_dsa_select", group, 512))
        first += group
    return out


def smqa_row_floats(heads, head_dim, blocks):
    return up(2 * heads * blocks, 32) + blocks * heads * up(head_dim, 32)


def k12(g, rows, parts_floats=None, entry_rows=0):
    """`parts_floats`: the scratch for partial sums; by default what hybrid.rs plans for a batched engine.
    A row of a batch is split over as many blocks as if its entry were the whole call: that split is the
    order of its sums."""
    if g.head_dim % 4 or g.head_dim > 256 or g.attn_heads > SMQA_HEADS:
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
        raise DoesNotFit(f"K12: the scratch for partial sums is too small for {rows} rows")
    ng = ceil_div(g.head_dim, 128)
    row = (2 * g.head_dim + 8 * ng) // 4
    if g.head_dim % 32 == 0:
        kernel, words = "k_smqa_tc", 2 * SMQA_HEADS * SMQA_CHUNK + ng * SMQA_HEADS * 40
    else:
        kernel, words = "k_smqa", SMQA_HEADS * 256 + SMQA_HEADS * SMQA_CHUNK + ng * SMQA_CHUNK * SMQA_HEADS
    out = [launch(kernel, (rows, blocks), 256, 4 * (SMQA_CHUNK * row + words + SMQA_CHUNK + 3 * SMQA_HEADS + 2))]
    if blocks > 1:
        out.append(launch("k_smqa_merge", (rows, g.attn_heads), 256, 4 * (2 * blocks + 16)))
    return out


# ---- K13, L1: k13_head.cu, k13_screen.cu, l1_draft_screen.cu, head_rescore.cuh ---------------------------

SCREEN_CAP, SCREEN_MAX_D = 512, 4096


def rescore(m, rows, cap):
    tiles, groups = m.n // 16, m.k // 32
    u4 = groups % 16 == 0 and u4_smem(groups) <= LINEAR_SMEM
    ks = u4_ksplit(tiles, groups) if u4 else decode_ksplit(m)
    return launch("k_rescore_u4" if u4 else "k_rescore_mma", (min(cap, 128), rows), 32 * max(ks, 4))


def k13_screen(g, rows, entry_rows=0, cap=SCREEN_CAP, collect=True):
    """The Q2 screen of the LM head and its rescore. `entry_rows` 0: one entry, which may have four rows at most."""
    m = matrices(g)["head"]
    tiles, d = m.n // 16, m.k
    window = entry_rows or rows
    if m.n % 16 or d % 64 or d > SCREEN_MAX_D or ceil_div(tiles, 64) > 1024:
        raise DoesNotFit(f"K13 screen: head [{m.n} x {d}]")
    if rows > (STEP_ROWS if entry_rows else 4) or window > MAX_BATCH or rows % window:
        raise DoesNotFit(f"K13 screen: {rows} rows, {entry_rows} per entry")
    if rows <= 4:
        out = [launch(f"k_head_screen<{rows}>", ceil_div(tiles, 64), 512, d * (1, 2, 4, 4)[rows - 1] * 4, SCREEN_MAX_D * 16)]
    else:
        rb, t, w = next(v for most, v in [(8, (8, 1, 32)), (12, (12, 2, 16)), (16, (16, 2, 12)), (STEP_ROWS, (24, 2, 12))] if rows <= most)
        row = rb * 4
        most = (BLOCK_SHARED - w * row) // row // 64 * 64
        window = up(ceil_div(d, ceil_div(d, most)), 64)
        out = [launch(f"k_head_screen_rows<{rb},{t},{w}>", min(ceil_div(tiles, 4 * t), 48), w * 32, (window + w) * row, BLOCK_SHARED)]
    if collect:
        out += [launch("k_head_collect", (16, rows), 1024), launch("k_head_order", rows, 1024), rescore(m, rows, cap)]
    return out


def head_post(g, m, rows, argmax):
    want = 1 if argmax else ceil_div(m.n * rows, 262144) * 32
    return launch("k_head_post", min(max(want, 1), g.sm_count), 1024)


def k13_full(g, rows):
    m = matrices(g)["head"]
    return [*linear(m, rows, steps=False), head_post(g, m, rows, argmax=False)]


def l1_full(g, rows):
    """The draft head without its screen: the full INT4 head and an argmax."""
    m = matrices(g)["draft_head"]
    return [*linear(m, rows, steps=False), head_post(g, m, rows, argmax=True)]


def l1(g, rows, entry_rows=0, cap=SCREEN_CAP):
    m = matrices(g)["draft_head"]
    d = m.k
    if m.n % 16 or d % 64 or m.n > 65536 or d > SCREEN_MAX_D:
        raise DoesNotFit(f"L1: head [{m.n} x {d}]")
    if rows > (MAX_ENTRIES if entry_rows else 4) or rows % (entry_rows or rows):
        raise DoesNotFit(f"L1: {rows} rows, {entry_rows} per entry")
    wide = BLOCK_SHARED - 32 * 4 * 8
    out = []
    for r in split_rows(rows, 8 if d * 32 <= wide and rows > 4 else 4):
        width = r if r <= 4 else 8
        blocks = 64 if r <= 4 else 48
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


W2_ROUND, W2_TILE = 32, 256  # l2_sparse_w2.cu kRound, kTile


def l2(g, rows):
    smem = 4 * g.expert_hidden + 4 * W2_ROUND * W2_TILE
    return [launch("k_w2_sparse", (rows * g.top_k, ceil_div(g.expert_latent, W2_TILE)), 512, smem), launch("k_expert_reduce", rows, 256, 4 * (g.expert_latent + 8))]


def glue(entries):
    return [launch("k_sg_begin", 1, 32 * entries), launch("k_sg_end", 1, 32 * entries)]


# ---- the launchers by rows ---------------------------------------------------------------------------------


def _batched(rows):
    """`entry_rows` of a step of `rows` rows: one entry's window up to four, then whole entries of at most three."""
    return 0 if rows <= 4 else next((w for w in (3, 2, 1) if rows % w == 0 and rows // w <= MAX_ENTRIES), 1)


def launchers(max_chain=GDP_MAX_CHAIN, pieces=1):
    """{name: (what one call's rows are, plan(geometry, rows))}, in kernel order; prefill's last."""
    out = {
        "k01 embed": ("step", k01),
        "k02 resid_norm": ("step", k02),
    }
    for name in ("wqkv_gate", "gdp_o_proj", "mlp_w1", "mlp_w2", "shared_w1", "shared_w2", "eagle", "dsa_qkv", "dsa_o_proj", "wq_b", "latent_down", "latent_up"):
        out[f"k03 {name}"] = ("step", lambda g, r, name=name: linear(matrices(g)[name], r))
    out |= {
        "k05 router": ("step", lambda g, r: k05(g, r, _batched(r))),
        "k06 W25 experts": ("step", k06),
        "k08 MXFP4 experts": ("step", k08),
        "k09 gdp": ("window", lambda g, r: k09(g, r, max_chain=max_chain, pieces=pieces)),
        "k11 append": ("step", lambda g, r: k11_append(g, r, entry_rows=_batched(r))),
        "k11 top-k": ("step", lambda g, r: k11_topk(g, r, entry_rows=_batched(r))),
        "k12 attention": ("step", lambda g, r: k12(g, r, entry_rows=_batched(r))),
        "k13 screen": ("step", lambda g, r: k13_screen(g, r, _batched(r))),
        "k13 full head": ("window", k13_full),
        "k14 sample": ("window", k14),
        "k14 from logits": ("window", lambda g, r: k14(g, r, logits=True)),
        "l1 draft screen": ("entries", lambda g, r: l1(g, r, 1 if r > 4 else 0)),
        "l2 sparse W2": ("entries", l2),
        "step graph glue": ("entries", lambda g, r: glue(r)),
        "k04 every matrix": ("pass", lambda g, r: [x for m in matrices(g).values() if m.name not in NOT_IN_PREFILL for x in linear(m, r, steps=False)]),
        "k05 router, prefill": ("pass", k05),
        "k07 W25 experts, prefill": ("pass", k07),
        "k10 gdp, prefill": ("pass", k10),
        "k11 append, prefill": ("pass", lambda g, r: k11_append(g, r, from_ctl=False)),
        "k11 top-k, prefill": ("pass", lambda g, r: k11_topk(g, r, start=0)),
        "k12 attention, prefill": ("pass", k12),
    }
    return out


NOT_IN_PREFILL = ("router_gate", "wk_wp", "head", "draft_head", "mtp_latent_down")  # K05, K11, K13 and L1 have them, or no pass does
MOST_ROWS = {"step": STEP_ROWS, "window": 8, "entries": MAX_ENTRIES, "pass": 8192}
DECODE_ROWS, PASS_ROWS = [1, 2, 3, 4, 5, 6, 8, 12, 16, 24], [16, 256, 1024, 4096, 8192]


ROWS_ARE = {
    "step": "rows of a step, entries x window",
    "window": "rows of one entry's window, 1 + K",
    "entries": "one row per entry",
    "pass": "rows of a prefill pass",
}


def largest(launches):
    return max(launches, key=lambda x: x.shared)


def most_dynamic(g=NANO):
    """{kernel: the most dynamic shared memory a launcher gives its blocks}, over every number of rows it takes."""
    out = {}
    for kind, plan in launchers().values():
        for rows in range(1, MOST_ROWS[kind] + 1) if kind != "pass" else [1, 4, 8, *PASS_ROWS]:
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
        lo, _, hi = part.partition("-")
        rows += range(int(lo), int(hi or lo) + 1)
    if not rows or min(rows) < 1:
        raise ValueError(text)
    return rows


def overview(g, rows, plans):
    lines = []
    for name, (kind, plan) in plans.items():
        cells = []
        for r in rows:
            if r > MOST_ROWS[kind]:
                cells.append("")
                continue
            try:
                cells.append(f"{largest(plan(g, r)).shared:,}")
            except DoesNotFit as e:
                cells.append(f"no: {e.need:,}" if e.need else "no")
        lines.append([name, kind, *cells])
    return table(["launcher", "rows are", *map(str, rows)], lines, left=2)


def detail(g, rows, name, kind, plan):
    lines = []
    for r in rows:
        if r > MOST_ROWS[kind]:
            continue
        try:
            for x, n in Counter(plan(g, r)).items():
                grid = "x".join(str(n) for n in x.grid[: 3 if x.grid[2] > 1 else 2 if x.grid[1] > 1 else 1])
                lines.append([r, x.kernel, n, grid, x.threads, f"{x.static:,}", f"{x.dynamic:,}", f"{x.shared:,}", f"{x.allowed:,}", "yes" if x.shared <= x.allowed else "NO"])
        except DoesNotFit as e:
            lines.append([r, "refused", "", "", "", "", "", f"{e.need:,}" if e.need else "", f"{GDP_SMEM:,}" if e.need else "", "NO"])
    return f"{name}: {ROWS_ARE[kind]}\n" + table(["rows", "kernel", "launches", "grid", "threads", "static B", "dynamic B", "total B", "allowed B", "fits"], lines, left=2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("only", nargs="*", help="launchers, by the start of their name: k09, 'k03 mlp', …")
    ap.add_argument("--rows", type=parse_rows, help="such as 1-8 or 1,3,24")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=N", help="another geometry: " + ", ".join(f.name for f in fields(Geometry)))
    ap.add_argument("--max-chain", type=int, default=GDP_MAX_CHAIN, help="what if K09 staged so many factor records (kMaxChain)")
    ap.add_argument("--pieces", type=int, default=1, help="what if K09 staged its gate weights and x in so many pieces, one after the other")
    a = ap.parse_args(argv)
    try:
        g = replace(NANO, **{k: int(v) for k, _, v in (s.partition("=") for s in a.set)})
    except (TypeError, ValueError) as e:
        ap.error(f"--set: {e}")
    if a.pieces < 1 or a.max_chain < 1:
        ap.error("--pieces and --max-chain are at least 1")
    plans = launchers(a.max_chain, a.pieces)
    chosen = {n: p for n, p in plans.items() if n.startswith(tuple(a.only))} if a.only else plans
    if not chosen:
        ap.error(f"no launcher starts with {' or '.join(a.only)}; there are: {', '.join(plans)}")
    if not a.only:
        print("Shared memory of the block that takes most in a call, static and dynamic, bytes. `no`: the launcher refuses the rows.\n")
        print(overview(g, a.rows or DECODE_ROWS, {n: p for n, p in plans.items() if p[0] != "pass"}))
        print("\n" + overview(g, a.rows or PASS_ROWS, {n: p for n, p in plans.items() if p[0] == "pass"}))
        return 0
    for i, (name, (kind, plan)) in enumerate(chosen.items()):
        print(("\n" if i else "") + detail(g, a.rows or (PASS_ROWS if kind == "pass" else range(1, MOST_ROWS[kind] + 1)), name, kind, plan))
        if name.startswith("k09"):
            one, two = (dict(k09_parts(g, r, max_chain=a.max_chain, pieces=a.pieces)) for r in (1, 2))
            print("\n" + table(["part of a block, bytes", "fixed", "per row"], [[p, f"{2 * one[p] - two[p]:,}", f"{two[p] - one[p]:,}"] for p in one] + [["total", f"{2 * sum(one.values()) - sum(two.values()):,}", f"{sum(two.values()) - sum(one.values()):,}"]]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
