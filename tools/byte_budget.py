#!/usr/bin/env python3
"""Exact `.splug` byte budget for NemoChonk-Nano-95B-A7B (stdlib only, CPU only, no GPU).

Usage:
    python3 -I tools/byte_budget.py <ckpt_dir> [--w25 <CHW25V01.bin>] [--recipe mxfp4|w25-int4-mxfp8]
                                    [--shortlist-rows 44800]

Without --recipe the budget is that of what `sparkplug convert` makes of the same files: mxfp4, or w25-int4-mxfp8 with --w25.

Reads only SafeTensors JSON headers, `params.json`, the size of `tekken.json` and (optionally)
the 64-byte header + directory of the CHW25V01 file. Never reads tensor payloads.

It is the reference implementation of the layout planner in docs/WEIGHT_FORMAT.md §8:
  * tile alignment 128 B, tensor alignment 4 KiB, section alignment 2 MiB
  * INT4G32_T16: 296 B per (16-row tile, 32-column group)   -> 4.625 bpw
  * MXFP8_T16 : 528 B per (16-row tile, 32-column group)   -> 8.25 bpw
  * W25Q2     : 884,736 B per matrix, 1,769,472 B per expert -> 2.25 bpw
  * MXFP4     : 3,342,336 B per expert                       -> 4.25 bpw
"""
import argparse
import base64
import math
import os
import struct
import sys
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ckpt_inventory import read_headers, read_json  # noqa: E402

TILE, PAGE, SECTION = 128, 4096, 2 * 1024 * 1024
N_META_SECTIONS = 4  # META_PARAMS, META_TOKENIZER_JSON, META_TOKTAB, META_PROVENANCE
MB, GIB = 1e6, 2**30
PRACTICAL_BW, PEAK_BW, CONSERVATIVE_BW = 225e9, 273e9, 200e9  # STUDY.md §1.3 / spark.cu ARCHITECTURE.md:44-45


def up(x, a):
    return (x + a - 1) // a * a


def tiles(n, k, group_bytes):
    if n % 16 or k % 32:  # `//` would leave the rest out of the budget
        raise ValueError(f"[{n}, {k}] does not fill tiles of 16 rows and groups of 32 columns")
    return (n // 16) * up((k // 32) * group_bytes, TILE)


def int4(n, k):
    return tiles(n, k, 296)


def mxfp8(n, k):
    return tiles(n, k, 528)


def raw(n, k, itemsize):
    return n * k * itemsize


EXPERT = 4096, 768  # hidden and latent units: the geometry that the three constants below are the bytes of
W25_MATRIX = 4096 * 768 * 2 // 8 + 4096 * 768 // 64 * 2  # codes + FP16 scales
W25_EXPERT = 2 * W25_MATRIX
MXFP4_EXPERT = 2 * (4096 * 768 // 2 + 4096 * 768 // 32)
assert W25_MATRIX == 884736 and W25_EXPERT == 1769472 and MXFP4_EXPERT == 3342336

MEAN_ROUTES = 8.46  # experts a trunk row keeps after pruning: STUDY.md §3.6 [MEASURED routes.log]


LIKELY_EXPERTS = 92  # of a layer's 512: STUDY.md §2.3's occupancy model has the rows of one text pick from so many


def distinct_experts(routes):
    """Experts one layer reads for this many routes of one text. For several texts: tools/kernel_lab/plan.py."""
    return LIKELY_EXPERTS * (1 - math.exp(-routes / LIKELY_EXPERTS))


def parse_pattern(pattern):
    """Return list of blocks: dict(block, sub (mixer sublayer), mixer 'M'|'*', ffn '-'|'E'|None, ffn_sub)."""
    blocks = []
    for i, c in enumerate(pattern):
        if c in "M*":
            blocks.append(dict(block=len(blocks), sub=i, mixer=c, ffn=None, ffn_sub=None))
        elif c not in "-E" or not blocks or blocks[-1]["ffn"] is not None:
            raise ValueError(f"layer pattern {pattern}: {c!r} at sublayer {i} is neither a mixer nor the FFN of the one before it")
        else:
            blocks[-1]["ffn"] = c
            blocks[-1]["ffn_sub"] = i
    return blocks


class Budget:
    def __init__(self, tensors):
        self.t = tensors
        self.rows = []  # (section, role, fmt, count, shape, bytes_each, read_class)

    def shape(self, name):
        return tuple(self.t[name]["shape"])

    def expect(self, name, shape, dtype=None):
        if name not in self.t:
            sys.exit(f"checkpoint has no tensor {name}")
        found = self.t[name]["dtype"]
        if self.shape(name) != tuple(shape) or found != (dtype or found):
            sys.exit(f"{name}: expected {dtype or found} {list(shape)}, checkpoint has {found} {list(self.shape(name))}")

    def add(self, section, role, fmt, shape, nbytes, read):
        self.rows.append([section, role, fmt, 1, tuple(shape), nbytes, read])

    def merged(self):
        out = OrderedDict()
        for sec, role, fmt, cnt, shape, nb, read in self.rows:
            key = (sec, role, fmt, shape, nb, read)
            out[key] = out.get(key, 0) + cnt
        return out


def token_table(path):
    """The figures of `tekken.json`, with the size of its pre-parsed table (docs/WEIGHT_FORMAT.md §5.3). Exits
    where the converter refuses the file (crates/sparkplug-format/src/toktab.rs): the table would be of another size."""
    tk = read_json(path)
    try:
        config = tk["config"]
        size, n_special = config["default_vocab_size"], config["default_num_special_tokens"]
        n_regular = size - n_special
        if len(tk["special_tokens"]) != n_special:
            raise ValueError(f"{len(tk['special_tokens'])} special tokens, its config says {n_special}")
        if not 0 <= n_regular <= len(tk["vocab"]):
            raise ValueError(f"a vocabulary of {len(tk['vocab'])} for the {n_regular} regular tokens of its config")
        tok_bytes = [len(base64.b64decode(v["token_bytes"], validate=True)) for v in tk["vocab"][:n_regular]]
        pattern_bytes = len(config["pattern"].encode())
        return dict(version=config["version"], vocab_entries_in_file=len(tk["vocab"]), n_regular=n_regular,
                    n_special=n_special, token_bytes_total=sum(tok_bytes), token_bytes_max=max(tok_bytes, default=0),
                    pattern_bytes=pattern_bytes, toktab_bytes=64 + 4 * (n_regular + 1) + sum(tok_bytes) + 64 * n_special + pattern_bytes,
                    default_vocab_size=size)
    except KeyError as e:
        sys.exit(f"{path}: no {e}")
    except (AttributeError, TypeError, ValueError) as e:
        sys.exit(f"{path}: {e}")


def read_w25(path, experts, sublayers):
    """Header and directory of a CHW25V01 file. Exits unless it is the one of this checkpoint, whole, by the rules of
    the converter (crates/sparkplug-format/src/formats/w25.rs): the figures of any other would pass for its figures."""
    blob = 2 * experts + experts * W25_EXPERT  # of a layer: the table of bit widths, then the experts
    offset = 64 + 64 * len(sublayers)
    want = dict(version=1, num_layers=len(sublayers), num_experts=experts, n_mid=EXPERT[0], k_lat=EXPERT[1], group_size=64,
                sign_mask=0x8777788878887888, file_bytes=offset + blob * len(sublayers))
    try:
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            head = f.read(64)
            if head[:8] != b"CHW25V01" or len(head) < 64:
                sys.exit(f"{path}: not a CHW25V01 file")
            hdr = struct.unpack("<8s6IQf5I", head)
            info = dict(magic=hdr[0], version=hdr[1], num_layers=hdr[2], num_experts=hdr[3], n_mid=hdr[4], k_lat=hdr[5],
                        group_size=hdr[6], sign_mask=hdr[7], avg_bpw=hdr[8], file_bytes=size)
            for name, value in want.items():
                if info[name] != value:
                    sys.exit(f"{path}: {name} is {info[name]}, for this checkpoint it has to be {value}")
            info["entries"] = [struct.unpack("<iIQQIIff6I", f.read(64)) for _ in sublayers]
    except OSError as e:
        sys.exit(f"{path}: {e.strerror}")
    for i, (entry, sub) in enumerate(zip(info["entries"], sublayers)):
        # ckpt_layer_idx, num_experts, data_offset, data_bytes, and the 3-bit rows of W1 and W2: there are none
        if entry[:6] != (sub, experts, offset + i * blob, blob, 0, 0):
            sys.exit(f"{path}: entry {i} of its directory is {entry[:6]}, for this checkpoint it has to be {(sub, experts, offset + i * blob, blob, 0, 0)}")
    return info


def build(ckpt, recipe, shortlist_rows, w25_path):
    tensors, shards = read_headers(ckpt)
    params = read_json(ckpt / "params.json")
    try:
        pattern, D, V, MLP = (params[k] for k in ("hybrid_layer_pattern", "dim", "vocab_size", "hidden_dim"))
        E, HID, LAT = (params["moe"][k] for k in ("num_experts", "expert_hidden_dim", "expert_latent_dim"))
        HQ, DK, DV, NH = (params["gdp"][k] for k in ("n_qk_heads", "qk_head_dim", "v_head_dim", "num_householder"))
        q_dim, k_dim, v_dim, o_dim = HQ * DK, HQ * NH * DK, HQ * NH * DV, HQ * DV
        blocks = parse_pattern(pattern)
        # What this file has as constants, or divides by, has to be so in the checkpoint.
        for what, got, want in (
            ("n_layers and the length of hybrid_layer_pattern", (params["n_layers"], len(pattern)), (72, 72)),
            ("the numbers of GDP mixers, DSA mixers, MoEs and dense MLPs", tuple(map(pattern.count, "M*E-")), (32, 8, 28, 4)),
            ("the experts of a MoE, their hidden and their latent units", (E, HID, LAT), (512, *EXPERT)),
            ("the rows of the GDP projections", (q_dim, k_dim, v_dim, o_dim), (3072, 9216, 4608, 1536)),
            ("dim % 64 and vocab_size % 16", (D % 64, V % 16), (0, 0)),
        ):
            if got != want:
                raise ValueError(f"{what} are {got}, this budget is of a model with {want}")
    except KeyError as e:
        sys.exit(f"{ckpt / 'params.json'}: no {e}")
    except (AttributeError, TypeError, ValueError) as e:
        sys.exit(f"{ckpt / 'params.json'}: {e}")
    if not 0 < shortlist_rows <= V:
        sys.exit(f"a shortlist of {shortlist_rows} rows: the vocabulary has {V}")
    b = Budget(tensors)

    for blk in blocks:
        p = f"layers.{blk['sub']}"
        b.expect(f"{p}.attention_norm.weight", (D,), "BF16")
        b.add("TRUNK", "norm.weight (mixer)", "BF16", (D,), D * 2, "small")
        b.add("TRUNK", "wide-residual logits (mixer: read/write/retention)", "BF16", (3, 3), 18, "small")
        if blk["mixer"] == "M":
            b.expect(f"{p}.attention.wq.weight", (q_dim, D), "BF16")
            b.expect(f"{p}.attention.wk.weight", (k_dim, D), "BF16")
            b.expect(f"{p}.attention.wv.weight", (v_dim, D), "BF16")
            b.expect(f"{p}.attention.wo_gate.weight", (o_dim, D), "BF16")
            b.expect(f"{p}.attention.wo.weight", (D, o_dim), "BF16")
            b.expect(f"{p}.attention.w_beta.weight", (HQ * NH, D), "BF16")
            b.expect(f"{p}.attention.w_decay.weight", (HQ, D), "BF16")
            b.expect(f"{p}.attention.q_conv1d.weight", (q_dim, 4), "BF16")
            b.expect(f"{p}.attention.k_conv1d.weight", (k_dim, 4), "BF16")
            b.expect(f"{p}.attention.v_conv1d.weight", (v_dim, 4), "BF16")
            b.expect(f"{p}.attention.o_norm.weight", (o_dim,), "BF16")
            n = q_dim + k_dim + v_dim + o_dim
            b.add("TRUNK", "gdp.wqkv_gate", "INT4G32_T16", (n, D), int4(n, D), "dense")
            b.add("TRUNK", "gdp.w_decay_beta", "BF16", (HQ + HQ * NH, D), raw(HQ + HQ * NH, D, 2), "dense")
            b.add("TRUNK", "gdp.conv1d", "BF16", (q_dim + k_dim + v_dim, 4), raw(q_dim + k_dim + v_dim, 4, 2), "dense")
            b.add("TRUNK", "gdp.decay (A_log, dt_bias)", "BF16", (2, HQ), 2 * HQ * 2, "small")
            b.add("TRUNK", "gdp.o_norm.weight", "BF16", (o_dim,), o_dim * 2, "small")
            b.add("TRUNK", "gdp.o_proj", "INT4G32_T16", (D, o_dim), int4(D, o_dim), "dense")
        else:
            b.expect(f"{p}.attention.wq.weight", (4096, D), "BF16")
            b.expect(f"{p}.attention.wk.weight", (256, D), "BF16")
            b.expect(f"{p}.attention.wv.weight", (256, D), "BF16")
            b.expect(f"{p}.attention.wo.weight", (D, 4096), "BF16")
            b.expect(f"{p}.attention.wq.qscale_weight", (4096, D // 32), "F32")
            b.expect(f"{p}.attention.indexer.wq_b.weight", (512, D), "BF16")
            b.expect(f"{p}.attention.indexer.wk.weight", (128, D), "BF16")
            b.expect(f"{p}.attention.indexer.weights_proj.weight", (4, D), "BF16")
            b.add("TRUNK", "dsa.qkv_proj", "MXFP8_T16", (4608, D), mxfp8(4608, D), "dense")
            b.add("TRUNK", "dsa.o_proj", "MXFP8_T16", (D, 4096), mxfp8(D, 4096), "dense")
            b.add("TRUNK", "dsa.indexer.wq_b", "MXFP8_T16", (512, D), mxfp8(512, D), "dense")
            b.add("TRUNK", "dsa.indexer.wk_weights_proj", "BF16", (132, D), raw(132, D, 2), "dense")
            b.add("TRUNK", "dsa.indexer.q_input_norm (weight,bias)", "BF16", (2, D), 2 * D * 2, "small")
            b.add("TRUNK", "dsa.indexer.k_norm (weight,bias)", "BF16", (2, 128), 2 * 128 * 2, "small")
        if blk["ffn"] == "-":
            f = f"layers.{blk['ffn_sub']}"
            b.expect(f"{f}.ffn.ffn.w1.weight", (MLP, D), "BF16")
            b.expect(f"{f}.ffn.ffn.w2.weight", (D, MLP), "BF16")
            b.add("TRUNK", "norm.weight (ffn)", "BF16", (D,), D * 2, "small")
            b.add("TRUNK", "wide-residual logits (ffn: read/write/retention)", "BF16", (3, 3), 18, "small")
            b.add("TRUNK", "mlp.w1", "INT4G32_T16", (MLP, D), int4(MLP, D), "dense")
            b.add("TRUNK", "mlp.w2", "INT4G32_T16", (D, MLP), int4(D, MLP), "dense")
        elif blk["ffn"] == "E":
            b.expect(f"{p}.gate.weight", (E, D), "BF16")
            b.expect(f"{p}.router_biases", (E,), "F32")
            b.expect(f"{p}.routed_expert_down_proj.weight", (LAT, D), "BF16")
            b.expect(f"{p}.routed_expert_up_proj.weight", (D, LAT), "BF16")
            b.expect(f"{p}.shared_experts.w1.weight", (HID, D), "BF16")
            b.expect(f"{p}.shared_experts.w2.weight", (D, HID), "BF16")
            b.expect(f"{p}.experts.0.w1.weight", (HID, LAT // 2), "U8")
            b.expect(f"{p}.experts.0.w1.weight_scale", (HID, LAT // 32), "U8")
            b.expect(f"{p}.experts.0.w2.weight", (LAT, HID // 2), "U8")
            b.expect(f"{p}.experts.0.w2.weight_scale", (LAT, HID // 32), "U8")
            b.add("TRUNK", "norm.weight (ffn)", "BF16", (D,), D * 2, "small")
            b.add("TRUNK", "wide-residual logits (ffn: read/write/retention)", "BF16", (3, 3), 18, "small")
            b.add("TRUNK", "moe.shortcut_norm.weight + shortcut read logits", "BF16", (D + 3,), D * 2 + 6, "small")
            b.add("TRUNK", "moe.gate", "BF16", (E, D), raw(E, D, 2), "dense")
            b.add("TRUNK", "moe.router_biases", "F32", (E,), E * 4, "small")
            b.add("TRUNK", "moe.latent_down", "MXFP8_T16", (LAT, D), mxfp8(LAT, D), "dense")
            b.add("TRUNK", "moe.routed_expert_norm.weight", "BF16", (LAT,), LAT * 2, "small")
            b.add("TRUNK", "moe.latent_up", "MXFP8_T16", (D, LAT), mxfp8(D, LAT), "dense")
            b.add("TRUNK", "moe.shared.w1", "INT4G32_T16", (HID, D), int4(HID, D), "dense")
            b.add("TRUNK", "moe.shared.w2", "INT4G32_T16", (D, HID), int4(D, HID), "dense")
            if recipe == "w25-int4-mxfp8":
                b.add(f"EXPERTS", "moe.experts (512 x [W1 codes|S1|W2 codes|S2])", "W25Q2", (E, 2, W25_MATRIX), E * W25_EXPERT, "moe")
            else:
                b.add(f"EXPERTS", "moe.experts (512 x [W1|S1|W2|S2])", "MXFP4", (E, MXFP4_EXPERT), E * MXFP4_EXPERT, "moe")
    b.expect("norm.weight", (D,), "BF16")
    b.add("TRUNK", "final norm.weight + readout logits", "BF16", (D + 3,), D * 2 + 6, "small")

    # HEAD
    b.expect("output.weight", (V, D), "BF16")
    b.add("HEAD", "lm_head", "INT4G32_T16", (V, D), int4(V, D), "head_full")
    b.add("HEAD", "lm_head.q2_screen.codes", "Q2G64 (I32)", (V // 16, D // 64, 64), (V // 16) * (D // 64) * 64 * 4, "head_q2")
    b.add("HEAD", "lm_head.q2_screen.params", "Q2G64 (F16 scale,offset)", (V // 16, D // 64, 16, 2), (V // 16) * (D // 64) * 16 * 2 * 2, "head_q2")
    # EMBED
    b.expect("tok_embeddings.weight", (V, D), "BF16")
    b.add("EMBED", "tok_embeddings", "BF16", (V, D), raw(V, D, 2), "rows")

    # MTP
    m = "mtp_layers.0"
    b.expect("mtp_linear.weight", (D, 2 * D), "BF16")
    b.expect(f"{m}.attention.wq.weight", (4096, D), "BF16")
    b.expect(f"{m}.experts.0.w1.weight", (HID, LAT // 2), "U8")
    b.expect(f"{m}.gate.weight", (E, D), "BF16")
    b.add("MTP", "mtp.norms (norm_e, norm_h, input, post_attn, shortcut, final)", "BF16", (6, D), 6 * D * 2, "small")
    b.add("MTP", "mtp.eagle_linear", "INT4G32_T16", (D, 2 * D), int4(D, 2 * D), "draft_fixed")
    b.add("MTP", "mtp.dsa.qkv_proj", "MXFP8_T16", (4608, D), mxfp8(4608, D), "draft_fixed")
    b.add("MTP", "mtp.dsa.o_proj", "MXFP8_T16", (D, 4096), mxfp8(D, 4096), "draft_fixed")
    b.add("MTP", "mtp.dsa.indexer.wq_b", "MXFP8_T16", (512, D), mxfp8(512, D), "draft_fixed")
    b.add("MTP", "mtp.dsa.indexer.wk_weights_proj", "BF16", (132, D), raw(132, D, 2), "draft_fixed")
    b.add("MTP", "mtp.dsa.indexer norms", "BF16", (2, D + 128), 2 * (D + 128) * 2, "small")
    b.add("MTP", "mtp.moe.gate", "BF16", (E, D), raw(E, D, 2), "draft_fixed")
    b.add("MTP", "mtp.moe.router_biases", "F32", (E,), E * 4, "small")
    b.add("MTP", "mtp.moe.latent_down", "MXFP8_T16", (LAT, D), mxfp8(LAT, D), "draft_fixed")
    b.add("MTP", "mtp.moe.routed_expert_norm.weight", "BF16", (LAT,), LAT * 2, "small")
    b.add("MTP", "mtp.moe.latent_up", "MXFP8_T16", (D, LAT), mxfp8(D, LAT), "draft_fixed")
    b.add("MTP", "mtp.moe.shared.w1", "INT4G32_T16", (HID, D), int4(HID, D), "draft_fixed")
    b.add("MTP", "mtp.moe.shared.w2", "INT4G32_T16", (D, HID), int4(D, HID), "draft_fixed")
    b.add("MTP", "mtp.draft_head (shortlist rows)", "INT4G32_T16", (shortlist_rows, D), int4(shortlist_rows, D), "draft_fixed")
    b.add("MTP", "mtp.draft_head.shortlist_ids", "U32", (shortlist_rows,), shortlist_rows * 4, "small")
    b.add("MTP", "mtp.moe.experts (512 x [W1|S1|W2|S2])", "MXFP4", (E, MXFP4_EXPERT), E * MXFP4_EXPERT, "draft_moe")

    build.tekken_stats = token_table(ckpt / "tekken.json")
    meta = OrderedDict()
    meta["params.json (raw)"] = (ckpt / "params.json").stat().st_size
    meta["tekken.json (raw)"] = (ckpt / "tekken.json").stat().st_size
    meta["TOKTAB (binary tokenizer table)"] = build.tekken_stats["toktab_bytes"]
    w25_info = None if w25_path is None else read_w25(w25_path, E, [x["sub"] for x in blocks if x["ffn"] == "E"])
    return b, params, blocks, shards, tensors, meta, w25_info


def layout(b, meta):
    """Assign offsets with the 128 B / 4 KiB / 2 MiB rules; returns (sections, file_bytes, pad_bytes)."""
    order = ["TRUNK", "HEAD", "MTP", "EMBED", "EXPERTS"]
    n_tensors = len(b.rows)
    index_bytes = PAGE  # file header page
    exp_layers = sum(1 for r in b.rows if r[0] == "EXPERTS")
    # 4 payload kinds (TRUNK, HEAD, MTP, EMBED) + one EXPERTS section per layer
    # + 4 metadata sections (params, tokenizer JSON, TOKTAB, provenance)
    n_sections = 4 + exp_layers + N_META_SECTIONS
    index_bytes += up(n_sections * 64, PAGE)
    index_bytes += up(n_tensors * 128, PAGE)
    index_bytes += up(n_tensors * 64, PAGE)  # string table budget: <= 64 B per name
    for v in meta.values():
        index_bytes += up(v, PAGE)
    off = up(index_bytes, SECTION)
    payload0 = off
    sections = []
    payload = 0
    for sec in order:
        rows = [r for r in b.rows if r[0] == sec]
        groups = [[r] for r in rows] if sec == "EXPERTS" else [rows]
        for g in groups:
            off = up(off, SECTION)
            start = off
            used = 0
            for r in g:
                off = up(off, PAGE)
                off += r[5]
                used += r[5]
            sections.append((sec, start, off - start, used, len(g)))
            payload += used
    end = up(off, PAGE) + PAGE  # footer page
    return sections, index_bytes, payload0, payload, end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt_dir")
    ap.add_argument("--w25", default=None)
    ap.add_argument("--recipe", choices=["mxfp4", "w25-int4-mxfp8"], help="default: mxfp4, or w25-int4-mxfp8 with --w25")
    ap.add_argument("--shortlist-rows", type=int, default=44800)
    args = ap.parse_args()
    args.recipe = args.recipe or ("w25-int4-mxfp8" if args.w25 else "mxfp4")
    if args.shortlist_rows < 1 or args.shortlist_rows % 256:  # as the converter: crates/sparkplug-format/src/formats/raw.rs
        ap.error("--shortlist-rows has to be a positive multiple of 256")
    ckpt = Path(args.ckpt_dir)
    b, params, blocks, shards, tensors, meta, w25 = build(ckpt, args.recipe, args.shortlist_rows, args.w25)

    print("== checkpoint ==")
    print("shards", len(shards), "file_bytes", sum(s["file_bytes"] for s in shards.values()),
          "tensors", len(tensors), "payload_bytes", sum(t["bytes"] for t in tensors.values()))
    print("blocks", len(blocks), "pattern", params["hybrid_layer_pattern"])
    print("GDP blocks ", [x["block"] for x in blocks if x["mixer"] == "M"])
    print("DSA blocks ", [x["block"] for x in blocks if x["mixer"] == "*"], "sublayers", [x["sub"] for x in blocks if x["mixer"] == "*"])
    print("MoE blocks ", [x["block"] for x in blocks if x["ffn"] == "E"])
    print("dense blocks", [x["block"] for x in blocks if x["ffn"] == "-"], "no-FFN blocks", [x["block"] for x in blocks if x["ffn"] is None])
    if w25:
        e0 = w25["entries"][0]
        print("== CHW25V01 ==")
        print({k: (v if k != "entries" else len(v)) for k, v in w25.items()}, "sign_mask_hex", hex(w25["sign_mask"]))
        print("entry0 (ckpt_layer_idx, num_experts, data_offset, data_bytes, w1_q3, w2_q3, w1_cos, w2_cos)", e0[:8])
        print("ckpt_layer_idx list", [e[0] for e in w25["entries"]])
        print("data_bytes set", sorted({e[3] for e in w25["entries"]}), "q3 counts", sorted({(e[4], e[5]) for e in w25["entries"]}))
        print("offsets first/last", w25["entries"][0][2], w25["entries"][-1][2])

    print(f"\n== .splug byte budget, recipe {args.recipe} ==")
    print("| section | role | format | count | shape | bytes each | bytes total | MB | bpw |")
    tot = OrderedDict()
    read = OrderedDict()
    for (sec, role, fmt, shape, nb, rd), cnt in b.merged().items():
        total = nb * cnt
        tot[sec] = tot.get(sec, 0) + total
        read[rd] = read.get(rd, 0) + total
        nw = None
        if fmt in ("INT4G32_T16", "MXFP8_T16") or (fmt == "BF16" and len(shape) == 2):
            nw = shape[0] * shape[1]
        bpw = f"{nb * 8 / nw:.3f}" if nw else ""
        print(f"| {sec} | {role} | {fmt} | {cnt} | {list(shape)} | {nb:,} | {total:,} | {total / MB:,.1f} | {bpw} |")
    grand = sum(tot.values())
    print("\n== section totals (unpadded payload) ==")
    for s, v in tot.items():
        print(f"{s:8s} {v:>15,d} B  {v / MB:>10,.1f} MB  {v / GIB:7.3f} GiB")
    print(f"{'TOTAL':8s} {grand:>15,d} B  {grand / MB:>10,.1f} MB  {grand / GIB:7.3f} GiB")
    for k, v in meta.items():
        print(f"meta {k}: {v:,} B")
    print("tekken", build.tekken_stats)
    sections, index_bytes, payload0, payload, end = layout(b, meta)
    print("\n== layout ==")
    print("tensor descriptors", len(b.rows), "sections", len(sections) + N_META_SECTIONS,
          f"({N_META_SECTIONS} metadata + {len(sections)} payload)")
    print(f"index region {index_bytes:,} B -> first payload offset {payload0:,} ({payload0 // SECTION} x 2 MiB)")
    for sec, start, span, used, n in sections[:6]:
        print(f"  {sec:8s} off={start:>15,d} span={span:>15,d} used={used:>15,d} tensors={n}")
    print(f"  ... {len(sections)} payload sections")
    print(f"file_bytes {end:,} B = {end / 1e9:.3f} GB = {end / GIB:.3f} GiB; padding {end - payload - sum(meta.values()):,} B")

    print("\n== read classes ==")
    for k, v in read.items():
        print(f"{k:12s} {v:>15,d} B {v / MB:>10,.1f} MB")

    # ---- decode-step ledger (c1) ----
    dense = read["dense"]
    q2 = read["head_q2"]
    head_full = read["head_full"]
    draft_fixed = read["draft_fixed"]
    k_mean = MEAN_ROUTES
    print("\n== decode-step weight bytes at c1 (see docs/SPEC.md §4) ==")
    for K in (0, 1, 2):
        M = 1 + K
        distinct = distinct_experts(k_mean * M)
        moe = 28 * distinct * (W25_EXPERT if args.recipe == "w25-int4-mxfp8" else MXFP4_EXPERT)
        draft_step = draft_fixed + 10 * MXFP4_EXPERT
        draft = K * draft_step
        state = 32 * 786432 * (1 + M)  # GDP: 1 state read + M state writes per layer
        total_w = dense + q2 + moe + draft
        print(f"K={K} M={M} distinct={distinct:5.2f} dense={dense / MB:8.1f} q2={q2 / MB:6.1f} moe={moe / MB:8.1f} "
              f"draft={draft / MB:6.1f} (per draft step {draft_step / MB:6.1f}) weights={total_w / MB:8.1f} MB "
              f"gdp_state={state / MB:6.1f} MB | t@200={total_w / CONSERVATIVE_BW * 1e3:6.2f} t@225={total_w / PRACTICAL_BW * 1e3:6.2f} "
              f"t@273={total_w / PEAK_BW * 1e3:6.2f} ms")
    print(f"full INT4 head instead of Q2 screen: +{(head_full - q2) / MB:.1f} MB")

    # ---- MAC counts per token (prefill compute roofline) ----
    mac = 0
    for (sec, role, fmt, shape, nb, rd), cnt in b.merged().items():
        if sec == "TRUNK" and rd == "dense" and len(shape) == 2 and "conv1d" not in role:
            mac += shape[0] * shape[1] * cnt
    moe_mac = 28 * k_mean * 2 * 4096 * 768
    print(f"\n== MACs per prefill token == dense trunk {mac:,} ; MoE at k={k_mean} {moe_mac:,.0f} ; total {mac + moe_mac:,.0f}")

    # ---- state / KV ----
    conv = 16896 * 3 * 2
    rec = 24 * 64 * 128 * 4
    print("\n== state ==")
    print(f"GDP per layer: conv {conv:,} B + recurrent {rec:,} B = {conv + rec:,} B; x32 = {32 * (conv + rec):,} B")
    kv_row = 528 + 132
    for ctx in (131072, 262144, 524288):
        print(f"ctx {ctx}: KV+indexer {ctx * kv_row * 9:,} B ({ctx * kv_row * 9 / GIB:.3f} GiB) for 8 trunk + 1 MTP DSA layers; "
              f"indexer scan per step (8 trunk layers) {ctx * 132 * 8 / MB:.1f} MB")


if __name__ == "__main__":
    main()
