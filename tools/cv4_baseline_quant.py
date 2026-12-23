#!/usr/bin/env python3
"""CV-4: the INT4-g32 and MXFP8 tensors of a `.splug` artifact equal what the baseline's own
quantizers produce from the checkpoint, bit for bit (CPU only, no GPU, writes nothing).

docs/SPEC.md §9.3: "CV-4 — INT4-g32 and MXFP8 quantizers equal tensors dumped from the baseline for
a sample of real layers." For each sampled tensor this script

  1. loads the source tensor(s) from the checkpoint and assembles them as the converter does
     (`convert/inventory.rs`: row-stacked matrices; the draft head is the shortlist's rows of
     `output.weight`);
  2. runs the baseline's quantizer on them. The functions are cut out of the baseline source tree
     with `ast` and exec'd here; the `vllm` package is never imported:
       INT4G32_T16                  quantize_int4_per_group_asym(weight, 32, mse_clip=True)
                                    vllm/model_executor/layers/quantization/online/int4.py
       MXFP8_T16, checkpoint scales quantize_weight_to_mxfp8(weight, qscale_weight)
       MXFP8_T16, online scales     quantize_weight_to_mxfp8(weight)       (latent projections)
                                    vllm/models/mistral/mistral_large5/nvidia/model.py
  3. unpacks codes, scales and zero points from the artifact's 16-row tiles
     (docs/WEIGHT_FORMAT.md §6.2-§6.4) and compares them bit for bit.

One line per tensor, followed by its first differing (row, group) cells with their source values,
then a summary. Exit status 0 only if something was compared and all of it is identical.

Usage (needs torch, numpy and safetensors, e.g. in a venv: `python3 -m venv /tmp/spk-cv4/venv &&
/tmp/spk-cv4/venv/bin/pip install torch numpy safetensors`; `-B` keeps Python from writing
`__pycache__` next to this file):

    /tmp/spk-cv4/venv/bin/python -B tools/cv4_baseline_quant.py \
        --artifact artifacts/nemochonk-nano.splug --checkpoint-dir <ckpt_dir> \
        --baseline-tree <baseline vLLM worktree> \
        (--inspect-json <file> | --sparkplug-bin target/release/sparkplug) \
        [--all | --sample N | --tensor NAME ...] [--threads 8] [--show N] [--sum-in-order]

`--inspect-json` is the output of `sparkplug convert --inspect <artifact> --json`. Without a
selection, one tensor of every kind is compared (21 kinds in the reference artifact).

The baseline runs its quantizers wherever the weight lives, on the GPU in production; here they run
on CPU tensors. One step depends on that. The INT4 quantizer keeps the MSE-clip shrink whose FP32
sum of 32 squared errors, `.sum(dim=-1)`, is strictly the lowest, and torch promises no order for
the additions of a sum (its CPU kernel adds in SIMD lanes; the converter, `formats/int4.rs`, adds
in index order). Where two shrinks have exactly the same squared error, the rounding of the two
sums decides, so such a group can differ between this run, the baseline on a GPU and the converter.
`--sum-in-order` tells that case from a defect: it repeats every INT4 comparison with the
baseline's quantizer changed in that one place, its error sum taken in index order. That is a
diagnostic, not the baseline's code: it changes neither the verdict nor the exit status.
"""
import sys

sys.dont_write_bytecode = True  # as `python -B`: never leave a `__pycache__` behind

import argparse
import ast
import hashlib
import json
import os
import struct
import subprocess
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ckpt_inventory import read_json, read_shard

TILE = 128
CHUNK_ROWS = 8192  # rows per quantizer call, the baseline's own chunk (`quantize_int4_to_mp_layout`)
INT4, MXFP8 = "INT4G32_T16", "MXFP8_T16"
INT4_PY = "vllm/model_executor/layers/quantization/online/int4.py"
MXFP8_UTILS_PY = "vllm/model_executor/layers/quantization/utils/mxfp8_utils.py"
ML5_MODEL_PY = "vllm/models/mistral/mistral_large5/nvidia/model.py"
KINDS = {"int4": "", "draft": " (shortlist rows of the LM head)", "ckpt": " (checkpoint scales)", "online": " (online scales)"}


# ---- the baseline's quantizers ----

class CpuPlatform:
    """Stands in for `vllm.platforms.current_platform`, which `quantize_weight_to_mxfp8` asks
    whether to move a CPU weight to the GPU first. Here everything stays on the CPU."""

    @staticmethod
    def is_cuda():
        return False


def sum_in_order(x):
    """`x.sum(dim=-1)` with the additions made in index order, in the precision of `x`: the
    converter's `err += d * d` (`formats/int4.rs`)."""
    total = x[..., 0].clone()
    for i in range(1, x.shape[-1]):
        total += x[..., i]
    return total


class SumInOrder(ast.NodeTransformer):
    """Rewrites every `<x>.sum(dim=-1)` into `sum_in_order(<x>)` and counts them."""

    count = 0

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and ast.unparse(node).endswith(".sum(dim=-1)"):
            self.count += 1
            call = ast.Call(func=ast.Name("sum_in_order", ast.Load()), args=[node.func.value], keywords=[])
            return ast.copy_location(call, node)
        return node


def cut(tree, rel, names, namespace):
    """Execs the top-level definitions `names` of the baseline file `rel` in `namespace` and
    returns them as the `ast.Module` that was compiled."""
    path = tree / rel
    try:
        text = path.read_text(encoding="utf-8")
        body = ast.parse(text, filename=str(path)).body
    except OSError as e:
        sys.exit(f"{path}: {e.strerror}")
    except (SyntaxError, ValueError) as e:
        sys.exit(f"{path}: {e}")
    found = {}
    for node in body:
        if isinstance(node, ast.FunctionDef):
            key = node.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
        else:
            continue
        if key in names:
            found[key] = node
    missing = [n for n in names if n not in found]
    if missing:
        sys.exit(f"{path}: no top-level definition of {', '.join(missing)}")
    module = ast.Module(body=sorted(found.values(), key=lambda node: node.lineno), type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    lines = text.splitlines()
    for name in names:
        node = found[name]
        source = "\n".join(lines[node.lineno - 1 : node.end_lineno])
        print(f"  {rel}:{node.lineno}-{node.end_lineno}  {name}  sha256 {hashlib.sha256(source.encode()).hexdigest()[:16]}")
    return module


def commit(tree):
    """The commit a source tree is at. Inside the checkout of something else, git would name that one's."""
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR")}  # a git hook's: they go before -C
    env["GIT_OPTIONAL_LOCKS"] = "0"  # read-only: not even an index refresh
    try:
        out = subprocess.run(["git", "-C", str(tree), "rev-parse", "--show-prefix", "HEAD"], capture_output=True, text=True, check=True, env=env, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return "unknown (not a git checkout)"
    inside, _, head = out.rstrip("\n").rpartition("\n")
    return f"unknown (no git checkout of its own, but {inside} in another)" if inside else head


def baseline(tree, with_sum_in_order):
    """The baseline's INT4 and MXFP8 quantizers as plain functions and, for `--sum-in-order`, the
    INT4 quantizer with its error sum taken in index order (else None)."""
    print(f"baseline tree {tree} at commit {commit(tree)}")
    int4 = {"torch": torch}
    module = cut(tree, INT4_PY, ["_UINT4_MAX", "_MSE_CLIP_SHRINKS", "quantize_int4_per_group_asym"], int4)
    mxfp8 = {"torch": torch, "current_platform": CpuPlatform()}
    cut(tree, MXFP8_UTILS_PY, ["MXFP8_VALUE_DTYPE", "MXFP8_BLOCK_SIZE"], mxfp8)
    cut(tree, ML5_MODEL_PY, ["mxfp8_scale_exponents", "quantize_weight_to_mxfp8"], mxfp8)
    in_order = None
    if with_sum_in_order:
        rewrite = SumInOrder()
        module = ast.fix_missing_locations(rewrite.visit(module))
        if rewrite.count != 1:
            sys.exit(f"--sum-in-order: expected one `.sum(dim=-1)` in quantize_int4_per_group_asym, found {rewrite.count}")
        changed = {"torch": torch, "sum_in_order": sum_in_order}
        exec(compile(module, str(tree / INT4_PY), "exec"), changed)
        in_order = changed["quantize_int4_per_group_asym"]
        print("  --sum-in-order: a second quantize_int4_per_group_asym whose one `.sum(dim=-1)` adds in index order (diagnostic)")
    return int4["quantize_int4_per_group_asym"], mxfp8["quantize_weight_to_mxfp8"], in_order


# ---- the checkpoint and the converter's assembly ----

class Checkpoint:
    """The checkpoint's SafeTensors shards. Tensors are read with the `safetensors` library; the
    headers are parsed here only to know which shard holds a tensor and which bytes it occupies."""

    def __init__(self, directory, keep_page_cache):
        self.keep_page_cache = keep_page_cache
        self.where = {}  # name -> (shard, dtype, shape, absolute offset, bytes)
        shards = sorted(directory.glob("consolidated*.safetensors"))
        if not shards:
            sys.exit(f"{directory}: no consolidated*.safetensors shards")
        for path in shards:
            for name, t in read_shard(path)[2].items():
                if name in self.where:  # which of the two the converter was meant to take, no file name says
                    sys.exit(f"{path}: {name} is in {self.where[name][0].name} too")
                self.where[name] = (path, t["dtype"], tuple(t["shape"]), t["offset"], t["bytes"])

    def tensor(self, name, dtype):
        """One tensor, owned by the caller. `dtype` is the SafeTensors name the converter expects."""
        if name not in self.where:
            sys.exit(f"checkpoint has no tensor {name}")
        path, found, shape, start, nbytes = self.where[name]
        if found != dtype:
            sys.exit(f"{name}: expected {dtype}, checkpoint has {found}")
        with safe_open(str(path), framework="pt") as f:
            t = f.get_tensor(name).clone()  # `get_tensor` views a mapping of the shard; the clone outlives it
        if tuple(t.shape) != shape:
            sys.exit(f"{name}: safetensors returned {tuple(t.shape)}, the header says {shape}")
        if not self.keep_page_cache and hasattr(os, "posix_fadvise"):
            # A source is streamed once: drop its pages as the converter does (`pagecache.rs`). On
            # GB10 the page cache competes with the GPU for the same memory. The artifact's pages
            # are never dropped: a served artifact lives in the page cache.
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, start, nbytes, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        return t


def source_map(params):
    """Artifact tensor name -> (kind, checkpoint tensor names): the INT4 and MXFP8 rows of
    `convert/inventory.rs` (docs/WEIGHT_FORMAT.md §4.1). Kinds: `int4` row-stacked BF16 weights;
    `draft` the shortlist's rows of the LM head; `ckpt` MXFP8 with the checkpoint's
    `qscale_weight` (names without `.weight`); `online` MXFP8 with the baseline's online scales."""
    src = {}

    def dsa(prefix, a):
        src[prefix + "dsa.qkv_proj"] = ("ckpt", [a + "wq", a + "wk", a + "wv"])
        src[prefix + "dsa.o_proj"] = ("ckpt", [a + "wo"])
        src[prefix + "dsa.indexer.wq_b"] = ("ckpt", [a + "indexer.wq_b"])

    def moe(prefix, s):
        src[prefix + "moe.latent_down"] = ("online", [s + "routed_expert_down_proj.weight"])
        src[prefix + "moe.latent_up"] = ("online", [s + "routed_expert_up_proj.weight"])
        src[prefix + "moe.shared.w1"] = ("int4", [s + "shared_experts.w1.weight"])
        src[prefix + "moe.shared.w2"] = ("int4", [s + "shared_experts.w2.weight"])

    if not isinstance(params, dict) or not isinstance(params.get("hybrid_layer_pattern"), str):
        sys.exit("params.json: no hybrid_layer_pattern")
    block, mixer = -1, None
    for sub, c in enumerate(params["hybrid_layer_pattern"]):  # M GDP mixer, * DSA mixer, - dense MLP, E latent MoE
        if c in "M*":
            block, mixer = block + 1, f"layers.{sub}."
            a = mixer + "attention."
            if c == "M":
                src[f"blk.{block}.gdp.wqkv_gate"] = ("int4", [a + w + ".weight" for w in ("wq", "wk", "wv", "wo_gate")])
                src[f"blk.{block}.gdp.o_proj"] = ("int4", [a + "wo.weight"])
            else:
                dsa(f"blk.{block}.", a)
        elif c == "-":  # a dense MLP is stored under its own sublayer index
            src[f"blk.{block}.mlp.w1"] = ("int4", [f"layers.{sub}.ffn.ffn.w1.weight"])
            src[f"blk.{block}.mlp.w2"] = ("int4", [f"layers.{sub}.ffn.ffn.w2.weight"])
        elif c == "E":  # a latent MoE is stored under its mixer's sublayer index
            moe(f"blk.{block}.", mixer)
        else:
            sys.exit(f"params.json: unknown character {c!r} in hybrid_layer_pattern")
    src["head.lm"] = ("int4", ["output.weight"])
    src["mtp.eagle"] = ("int4", ["mtp_linear.weight"])
    dsa("mtp.", "mtp_layers.0.attention.")
    moe("mtp.", "mtp_layers.0.")
    src["mtp.draft_head"] = ("draft", ["output.weight"])
    return src


def assemble(kind, names, ckpt, shortlist):
    """The matrix the converter quantizes: BF16 weight [N, K] and, for `ckpt`, F32 scales [N, K/32]."""
    if kind == "ckpt":
        weight = torch.cat([ckpt.tensor(b + ".weight", "BF16") for b in names])
        return weight, torch.cat([ckpt.tensor(b + ".qscale_weight", "F32") for b in names])
    weight = torch.cat([ckpt.tensor(n, "BF16") for n in names])
    if kind == "draft":
        if shortlist.max(initial=0) >= weight.shape[0]:
            sys.exit(f"mtp.shortlist_ids: {shortlist.max()} is no row of {names[0]}, which has {weight.shape[0]}")
        weight = weight[torch.from_numpy(shortlist.astype(np.int64))]
    return weight, None


# ---- the artifact's 16-row tiles (docs/WEIGHT_FORMAT.md §6.2-§6.4) ----

def up(x, a):
    return (x + a - 1) // a * a


def tile_bytes(fmt, k):
    return up((k // 32) * (296 if fmt == INT4 else 528), TILE)


def fragment_order():
    """`order[row, column]` = 8 * lane + element: where a 16 x 16 sub-tile keeps each element
    (`sparkplug_core::layouts::{frag_row, frag_col}`, the m16n8k16 A operand)."""
    order = np.empty((16, 16), np.intp)
    for lane in range(32):
        for e in range(8):
            order[lane // 4 + 8 * ((e // 2) % 2), 2 * (lane % 4) + e % 2 + 8 * (e // 4)] = 8 * lane + e
    return order


FRAGMENT = fragment_order()


def unpack(fmt, raw, k):
    """Whole tiles -> codes [N, K], scales [N, K/32] (BF16 bits or E8M0 bytes), zero points
    [N, K/32] (INT4 only, else None) and the number of non-zero padding bytes."""
    g = k // 32
    tiles = np.frombuffer(raw, np.uint8).reshape(-1, tile_bytes(fmt, k))
    t = tiles.shape[0]
    if fmt == INT4:
        # codes: one u32 per (k-step 2g+s, lane), nibble e is element e
        words = np.ascontiguousarray(tiles[:, : g * 256]).view("<u4").reshape(t, 2 * g, 32, 1)
        lanes = ((words >> (4 * np.arange(8, dtype=np.uint32))) & 0xF).astype(np.uint8)
        scales = np.ascontiguousarray(tiles[:, g * 256 : g * 288]).view("<u2")
        # zero points: one u64 per group, nibble r is row r
        zwords = np.ascontiguousarray(tiles[:, g * 288 : g * 296]).view("<u8").reshape(t, g, 1)
        zp = ((zwords >> (4 * np.arange(16, dtype=np.uint64))) & 0xF).astype(np.uint8)
        zp = zp.transpose(0, 2, 1).reshape(16 * t, g)
        used = g * 296
    else:
        lanes = tiles[:, : g * 512]  # codes: 8 bytes per (k-step, lane), byte e is element e
        scales = tiles[:, g * 512 : g * 528]
        zp = None
        used = g * 528
    codes = lanes.reshape(t, 2 * g, 256)[:, :, FRAGMENT].transpose(0, 2, 1, 3).reshape(16 * t, k)
    scales = scales.reshape(t, g, 16).transpose(0, 2, 1).reshape(16 * t, g)  # per group, 16 rows
    return codes, scales, zp, int(np.count_nonzero(tiles[:, used:]))


def unpack_slowly(fmt, raw, n, k):
    """`sparkplug_core::layouts::{int4_decode, mxfp8_decode}` transcribed loop for loop, keeping
    codes, scales and zero points apart. Only the self-test uses it."""
    g = k // 32
    stride = tile_bytes(fmt, k)
    codes = np.zeros((n, k), np.uint8)
    scales = np.zeros((n, g), np.uint16 if fmt == INT4 else np.uint8)
    zp = np.zeros((n, g), np.uint8)
    for t in range(n // 16):
        tile = raw[t * stride : (t + 1) * stride]
        for gi in range(g):
            for r in range(16):
                if fmt == INT4:
                    z = int.from_bytes(tile[g * 288 + gi * 8 : g * 288 + gi * 8 + 8], "little")
                    zp[16 * t + r, gi] = (z >> (4 * r)) & 0xF
                    so = g * 256 + gi * 32 + r * 2
                    scales[16 * t + r, gi] = int.from_bytes(tile[so : so + 2], "little")
                else:
                    scales[16 * t + r, gi] = tile[g * 512 + gi * 16 + r]
            for s in range(2):
                for l in range(32):
                    for e in range(8):
                        r = l // 4 + 8 * ((e // 2) % 2)
                        c = 32 * gi + 16 * s + 2 * (l % 4) + e % 2 + 8 * (e // 4)
                        if fmt == INT4:
                            wi = ((2 * gi + s) * 32 + l) * 4
                            codes[16 * t + r, c] = (int.from_bytes(tile[wi : wi + 4], "little") >> (4 * e)) & 0xF
                        else:
                            codes[16 * t + r, c] = tile[((2 * gi + s) * 32 + l) * 8 + e]
    return codes, scales, (zp if fmt == INT4 else None)


def self_test():
    """`unpack` against the byte positions pinned by the packers' unit tests (`formats/int4.rs`
    and `formats/mxfp8.rs`, `packed_tile_places_codes_per_spec`) and against the transcribed
    decoders on random tiles of three groups."""
    tile = bytearray(384)  # INT4 [16, 32]
    tile[5 * 4 + 1] = 0xA0  # code 0xA at (row 9, column 3): lane 5, element 3
    tile[32 * 4] = 0x30  # code 3 at (row 0, column 17): k-step 1, lane 0, element 1
    tile[256:288] = struct.pack("<16H", *[0x4000 if r == 5 else 0x3F80 for r in range(16)])
    tile[288 + 1] = 0x07  # zero point 7 of row 2
    codes, scales, zp, pad = unpack(INT4, bytes(tile), 32)
    want = np.zeros((16, 32), np.uint8)
    want[9, 3], want[0, 17] = 0xA, 3
    ok = np.array_equal(codes, want) and scales[:, 0].tolist() == [0x4000 if r == 5 else 0x3F80 for r in range(16)]
    ok = ok and zp[:, 0].tolist() == [7 if r == 2 else 0 for r in range(16)] and pad == 0
    tile = bytearray(640)  # MXFP8 [16, 32]
    tile[5 * 8 + 3], tile[32 * 8 + 1] = 0x5A, 0x11  # the same two positions
    tile[512:528] = bytes(120 if r == 4 else 127 for r in range(16))
    codes, scales, _, pad = unpack(MXFP8, bytes(tile), 32)
    want[9, 3], want[0, 17] = 0x5A, 0x11
    ok = ok and np.array_equal(codes, want) and scales[:, 0].tolist() == [120 if r == 4 else 127 for r in range(16)] and pad == 0
    rng = np.random.default_rng(4)
    for fmt in (INT4, MXFP8):
        raw = rng.integers(0, 256, 2 * tile_bytes(fmt, 96), dtype=np.uint8).tobytes()
        fast, slow = unpack(fmt, raw, 96), unpack_slowly(fmt, raw, 32, 96)
        ok = ok and all(np.array_equal(a, b) for a, b in zip(fast[:3], slow) if b is not None)
    if not ok:
        sys.exit("layout self-test failed: this script's tile unpacker disagrees with the format")
    print("layout self-test ok (packer test vectors; transcribed int4_decode / mxfp8_decode on random tiles)")


# ---- comparison ----

def pread(fd, offset, nbytes):
    out = bytearray()
    while len(out) < nbytes:
        part = os.pread(fd, nbytes - len(out), offset + len(out))
        if not part:
            sys.exit(f"artifact ends before offset {offset + nbytes}")
        out += part
    return bytes(out)


def scale_text(fmt, v):
    if fmt == INT4:
        return f"scale {int(v):#06x} ({(np.uint32(v) << np.uint32(16)).view(np.float32):.9g})"
    return f"scale E8M0 {int(v)} ({f'2^{int(v) - 127}' if v != 255 else 'NaN'})"


def int4_arrays(codes, scale, zero_point):
    """An INT4 quantizer's result as `unpack` returns it: codes, BF16 scale bits, zero points."""
    return codes.numpy(), scale.view(torch.int16).numpy().view(np.uint16), zero_point.numpy()


def mismatches(base, art):
    """Where two (codes, scales, zero points) triples differ, plane by plane. MXFP8 has no zero
    points: that mask is all False."""
    scales = base[1] != art[1]
    zp = base[2] != art[2] if base[2] is not None else np.zeros_like(scales)
    return OrderedDict(codes=base[0] != art[0], scales=scales, zp=zp)


def explain(fmt, row0, weight, base, art, cells, limit):
    """One line for each of the first `limit` (row, group) cells that differ: source range, both
    results and the first differing code."""
    w = weight.float().numpy()
    lines = []
    for r, gi in np.argwhere(cells)[:limit]:
        cols = slice(32 * gi, 32 * gi + 32)
        sides = []
        for codes, scales, zp in (base, art):
            sides.append(scale_text(fmt, scales[r, gi]) + (f" zp {zp[r, gi]}" if zp is not None else ""))
        diff = np.flatnonzero(base[0][r, cols] != art[0][r, cols])
        line = f"    row {row0 + r} group {gi}: weights in [{w[r, cols].min():.9g}, {w[r, cols].max():.9g}]; "
        line += f"baseline {sides[0]} | artifact {sides[1]} | {diff.size} of 32 codes differ"
        if diff.size:
            c = 32 * gi + diff[0]
            line += f", first at column {c}: weight {w[r, c]:.9g}, baseline code {base[0][r, c]:#04x}, artifact code {art[0][r, c]:#04x}"
        lines.append(line)
    return lines


def compare(t, kind, names, ckpt, artifact, quantizers, shortlist, show):
    """Compares one artifact tensor with the baseline's quantization of its sources. Returns the
    mismatch counts and the totals of codes, scales and zero points, the description of the first
    `show` differing cells and, for an INT4 tensor under `--sum-in-order`, the mismatch counts
    against the quantizer whose error sum adds in index order (else None)."""
    name, fmt, (n, k) = t["name"], t["format"], t["shape"]
    g, stride = k // 32, tile_bytes(fmt, k)
    if n % 16 or k % 32 or t["bytes"] != n // 16 * stride:
        sys.exit(f"{name}: {t['bytes']} bytes do not hold [{n}, {k}] in {stride}-byte tiles")
    weight, qscale = assemble(kind, names, ckpt, shortlist)
    if tuple(weight.shape) != (n, k):
        sys.exit(f"{name}: sources assemble to {tuple(weight.shape)}, the artifact holds [{n}, {k}]")
    quant_int4, quant_mxfp8, int4_in_order = quantizers
    bad = OrderedDict(codes=0, scales=0, zp=0, pad=0)
    in_order = OrderedDict(codes=0, scales=0, zp=0) if fmt == INT4 and int4_in_order else None
    details = []
    for r0 in range(0, n, CHUNK_ROWS):
        r1 = min(n, r0 + CHUNK_ROWS)
        *art, pad = unpack(fmt, pread(artifact, t["offset"] + r0 // 16 * stride, (r1 - r0) // 16 * stride), k)
        w = weight[r0:r1]
        if fmt == INT4:
            base = int4_arrays(*quant_int4(w, 32, mse_clip=True))
        else:
            codes, e8m0 = quant_mxfp8(w) if qscale is None else quant_mxfp8(w, qscale[r0:r1])
            base = (codes.view(torch.uint8).numpy(), e8m0.numpy(), None)
        differ = mismatches(base, art)
        for key, mask in differ.items():
            bad[key] += int(mask.sum())
        bad["pad"] += pad
        cells = differ["codes"].reshape(r1 - r0, g, 32).any(axis=2) | differ["scales"] | differ["zp"]
        if len(details) < show and cells.any():
            details += explain(fmt, r0, w, base, art, cells, show - len(details))
        if in_order is not None:
            for key, mask in mismatches(int4_arrays(*int4_in_order(w, 32, mse_clip=True)), art).items():
                in_order[key] += int(mask.sum())
    total = OrderedDict(codes=n * k, scales=n * g, zp=n * g if fmt == INT4 else 0)
    return bad, total, details, in_order


def counts(bad, total, fmt):
    zp = f"{bad['zp']} / {total['zp']}" if fmt == INT4 else "n/a"
    return (f"codes mismatches {bad['codes']} / {total['codes']}, scales mismatches {bad['scales']} / {total['scales']}, "
            f"zero-point mismatches {zp}")


def tally(table, label, bad, total):
    """Adds one tensor to the summary row `label`: [tensors, tensors that differ, mismatch counts,
    totals]."""
    row = table.setdefault(label, [0, 0, OrderedDict(), OrderedDict()])
    row[0] += 1
    row[1] += any(bad.values())
    for sums, values in ((row[2], bad), (row[3], total)):
        for key, v in values.items():
            sums[key] = sums.get(key, 0) + v


def summary(label, row):
    count, differ, bad, total = row
    zp = f", zero points {bad['zp']} / {total['zp']}" if total["zp"] else ""
    pad = f", non-zero padding bytes {bad['pad']}" if bad.get("pad") else ""
    return (f"{label}: {count} tensors, {differ} with mismatches; codes {bad['codes']} / {total['codes']}, "
            f"scales {bad['scales']} / {total['scales']}{zp}{pad}")


def spread(tensors, count):
    """A deterministic sample: one tensor of every kind (role and shape; file order), then the
    last, the middle and the remaining blocks of each kind."""
    kinds = OrderedDict()
    for t in tensors:
        parts = t["name"].split(".")
        kinds.setdefault(".".join(parts[2:] if parts[0] == "blk" else parts), []).append(t)
    if count is None:
        count = len(kinds)
    picked = []
    for rank in range(max(len(m) for m in kinds.values())):
        for members in kinds.values():
            order = list(OrderedDict.fromkeys([0, len(members) - 1, len(members) // 2, *range(len(members))]))
            if rank < len(order):
                picked.append(members[order[rank]])
    chosen = {t["name"] for t in picked[:count]}
    return [t for t in tensors if t["name"] in chosen]


def inspection(args):
    """What `sparkplug convert --inspect <artifact> --json` says of the artifact, from the file or from the CLI."""
    if args.inspect_json:
        said, source = read_json(args.inspect_json), args.inspect_json
    else:
        cmd = [args.sparkplug_bin, "convert", "--inspect", args.artifact, "--json"]
        source = " ".join(cmd)
        try:
            p = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=600)
            if p.returncode:
                sys.exit(f"{source}\nexit {p.returncode}\n{p.stderr}")
            said = json.loads(p.stdout)
        except (OSError, ValueError, subprocess.TimeoutExpired) as e:
            sys.exit(f"{source}: {e}")
    if not isinstance(said, dict) or not isinstance(said.get("tensors"), list):
        sys.exit(f"{source}: no tensors in it: not the output of `sparkplug convert --inspect <artifact> --json`")
    return said


def main():
    ap = argparse.ArgumentParser(description="CV-4: artifact INT4-g32 / MXFP8 tensors against the baseline's quantizers.")
    ap.add_argument("--artifact", required=True, help="the .splug file")
    ap.add_argument("--checkpoint-dir", required=True, help="params.json and consolidated*.safetensors")
    ap.add_argument("--baseline-tree", required=True, help="the baseline vLLM source tree (read only, never imported)")
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--inspect-json", help="output of `sparkplug convert --inspect <artifact> --json`")
    where.add_argument("--sparkplug-bin", help="the sparkplug CLI, to run that command")
    what = ap.add_mutually_exclusive_group()
    what.add_argument("--all", action="store_true", help="every INT4G32_T16 and MXFP8_T16 tensor")
    what.add_argument("--sample", type=int, metavar="N", help="N tensors spread over kinds and blocks (default: one per kind)")
    what.add_argument("--tensor", action="append", metavar="NAME", help="this tensor (repeatable)")
    ap.add_argument("--threads", type=int, default=8, help="torch CPU threads (default 8)")
    ap.add_argument("--show", type=int, default=5, metavar="N", help="differing (row, group) cells printed per tensor (default 5)")
    ap.add_argument("--sum-in-order", action="store_true",
                    help="diagnostic: also compare the INT4 tensors with the baseline quantizer whose error sum adds in index order")
    ap.add_argument("--keep-page-cache", action="store_true", help="do not drop the checkpoint pages read")
    args = ap.parse_args()
    if args.sample is not None and args.sample < 1:
        ap.error("--sample has to be at least 1")
    if args.threads < 1:
        ap.error("--threads has to be at least 1")
    if args.show < 0:
        ap.error("--show has to be at least 0")

    started = time.time()
    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    print(f"torch {torch.__version__} on cpu ({torch.get_num_threads()} threads), numpy {np.__version__}")
    self_test()
    quantizers = baseline(Path(args.baseline_tree), args.sum_in_order)

    inspect = inspection(args)
    try:
        artifact = os.open(args.artifact, os.O_RDONLY)
    except OSError as e:
        sys.exit(f"{args.artifact}: {e.strerror}")
    described, size = (inspect.get("header") or {}).get("file_bytes"), os.fstat(artifact).st_size
    if described not in (None, size):
        sys.exit(f"{args.artifact} has {size} bytes, the inspection is that of a file of {described}")
    by_name = {t["name"]: t for t in inspect["tensors"]}
    recipe = ((inspect.get("provenance") or {}).get("quantization") or {}).get("int4")  # null in an artifact without provenance
    if recipe and (recipe.get("group"), recipe.get("mse_clip")) != (32, True):
        sys.exit(f"artifact provenance: INT4 recipe {recipe} is not group 32 with the MSE clip")

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt = Checkpoint(ckpt_dir, args.keep_page_cache)
    sources = source_map(read_json(ckpt_dir / "params.json"))
    candidates = [t for t in inspect["tensors"] if t["format"] in (INT4, MXFP8)]
    if not candidates:
        sys.exit(f"nothing to compare: {args.artifact} has no INT4G32_T16 or MXFP8_T16 tensor")
    for t in candidates:
        kind = sources.get(t["name"], (None,))[0]
        if kind is None or (t["format"] == INT4) != (kind in ("int4", "draft")):
            sys.exit(f"{t['name']} ({t['format']}): no such tensor in the inventory of convert/inventory.rs")
    if args.all:
        chosen = candidates
    elif args.tensor:
        unknown = [n for n in args.tensor if n not in {t["name"] for t in candidates}]
        if unknown:
            sys.exit(f"not an INT4G32_T16 / MXFP8_T16 tensor of this artifact: {', '.join(unknown)}")
        chosen = [t for t in candidates if t["name"] in args.tensor]
    else:
        chosen = spread(candidates, args.sample)
    print(f"artifact {args.artifact}: {len(candidates)} INT4G32_T16 / MXFP8_T16 tensors, comparing {len(chosen)}\n")

    shortlist = None
    if any(sources[t["name"]][0] == "draft" for t in chosen):
        ids = by_name.get("mtp.shortlist_ids")  # the artifact's own copy of the shortlist (RAW_U32)
        if ids is None or ids["bytes"] % 4:
            sys.exit(f"{args.artifact}: no mtp.shortlist_ids to say which rows of the LM head mtp.draft_head has")
        shortlist = np.frombuffer(pread(artifact, ids["offset"], ids["bytes"]), "<u4")
    table, diagnostic = OrderedDict(), OrderedDict()  # class -> [tensors, tensors that differ, mismatch counts, totals]
    for t in chosen:
        t0 = time.time()
        kind, names = sources[t["name"]]
        bad, total, details, in_order = compare(t, kind, names, ckpt, artifact, quantizers, shortlist, args.show)
        pad = f", NON-ZERO PADDING BYTES {bad['pad']}" if bad["pad"] else ""
        print(f"{t['name']} {t['shape']} {t['format']}{KINDS[kind]}: {counts(bad, total, t['format'])}{pad}  ({time.time() - t0:.1f} s)")
        for line in details:
            print(line)
        tally(table, t["format"] + ("" if kind == "draft" else KINDS[kind]), bad, total)
        if in_order is not None:
            if any(bad.values()) or any(in_order.values()):
                print(f"    diagnostic, error sum in index order: {counts(in_order, total, INT4)}")
            tally(diagnostic, f"diagnostic, not the baseline's code: {INT4} with the baseline's error sum in index order", in_order, total)
        sys.stdout.flush()
    os.close(artifact)

    print("\n== CV-4 summary ==")
    for label, row in [*table.items(), *diagnostic.items()]:
        print(summary(label, row))
    differing = sum(row[1] for row in table.values())
    print(f"compared {len(chosen)} of {len(candidates)} tensors in {time.time() - started:.1f} s")
    print("CV-4 PASS: every compared code, scale and zero point is bit-identical to the baseline's" if not differing
          else f"CV-4 FAIL: {differing} of {len(chosen)} tensors differ from the baseline's quantizers as run here on CPU tensors")
    sys.exit(1 if differing else 0)


if __name__ == "__main__":
    main()
