#!/usr/bin/env python3
"""Dead hidden units of the routed experts (read-only, stdlib only, CPU only, no GPU).

Usage:
    python3 -I tools/dead_units.py <ckpt_dir> [--per-block 64] [--w1]

A hidden unit of a routed expert is dead when its column of the expert's `w2` (hidden 4,096 → latent
768, the expert's down projection) holds only zeros in the checkpoint's MXFP4 packing: whatever `w1`
computes for that unit is multiplied by zero. Removing the unit (its `w1` row and its `w2` column)
cannot change an output of the checkpoint (ADR-012: the census is E-M1, the lever E-B2).

Reads `params.json`, the SafeTensors headers and the `w2` payload of `--per-block` experts of every
latent MoE (evenly spaced expert ids; 512 = all, 22.5 GB of reads), and with `--w1` also their `w1`
payload, to count all-zero rows. Counts are scaled to 512 experts per block.

An E2M1 nibble is zero when its three low bits are zero (+0 and −0); two nibbles per byte.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from byte_budget import parse_pattern  # noqa: E402
from ckpt_inventory import read_headers, read_json  # noqa: E402

HID, LAT, EXPERTS = 4096, 768, 512
MAGNITUDE = int.from_bytes(b"\x77" * (HID // 2), "little")
ZERO_BYTES = b"\x00\x08\x80\x88"


def up(x, a):
    return (x + a - 1) // a * a


def moe_blocks(path):
    """(block, sublayer of its mixer) for every block whose FFN is a latent MoE. Exits where there is none, or its
    experts are not of the geometry that this file counts in."""
    params = read_json(path)
    try:
        geometry = tuple(params["moe"][k] for k in ("num_experts", "expert_hidden_dim", "expert_latent_dim"))
        blocks = [(b["block"], b["sub"]) for b in parse_pattern(params["hybrid_layer_pattern"]) if b["ffn"] == "E"]
    except (KeyError, TypeError, ValueError) as e:
        sys.exit(f"{path}: not the parameters of a model with latent MoEs: {e!r}")
    if geometry != (EXPERTS, HID, LAT):
        sys.exit(f"{path}: experts, hidden and latent units are {geometry}, this census is of {(EXPERTS, HID, LAT)}")
    if not blocks:
        sys.exit(f"{path}: no block has a latent MoE")
    return blocks


def find(tensors, name, shape):
    """Where a matrix of an expert is, before a byte of the checkpoint is read and a row printed."""
    if name not in tensors:
        sys.exit(f"checkpoint has no tensor {name}")
    t = tensors[name]
    if (t["dtype"], tuple(t["shape"])) != ("U8", shape):
        sys.exit(f"{name}: expected U8 {list(shape)}, checkpoint has {t['dtype']} {t['shape']}")
    return t


def read(root, t):
    """A matrix. A short one would count as dead: bytes that are not there are zeros to `dead_columns`."""
    with open(root / t["shard"], "rb") as f:
        f.seek(t["offset"])
        data = f.read(t["bytes"])
    if len(data) != t["bytes"]:
        sys.exit(f"{root / t['shard']}: cut short while it was read")
    return data


def dead_columns(w2):
    """Hidden units whose `w2` column is zero in all 768 rows."""
    acc, row = 0, HID // 2
    for r in range(LAT):
        acc |= int.from_bytes(w2[r * row : (r + 1) * row], "little")
    folded = (acc & MAGNITUDE).to_bytes(row, "little")
    return sum((b & 0x0F == 0) + (b & 0xF0 == 0) for b in folded)


def dead_rows(w1):
    row = LAT // 2
    return sum(1 for r in range(HID) if not w1[r * row : (r + 1) * row].strip(ZERO_BYTES))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ckpt_dir")
    ap.add_argument("--per-block", type=int, default=64, help="experts read per latent MoE (a divisor of 512; 512 = all)")
    ap.add_argument("--w1", action="store_true", help="also count all-zero rows of w1")
    args = ap.parse_args()
    if args.per_block < 1 or EXPERTS % args.per_block:
        ap.error("--per-block has to be a divisor of 512")
    root = Path(args.ckpt_dir)
    blocks = moe_blocks(root / "params.json")
    tensors, _ = read_headers(root)
    stride, scale = EXPERTS // args.per_block, EXPERTS / args.per_block
    ids = range(stride // 2, EXPERTS, stride)
    w2 = {(sub, e): find(tensors, f"layers.{sub}.experts.{e}.w2.weight", (LAT, HID // 2)) for _, sub in blocks for e in ids}
    w1 = {(sub, e): find(tensors, f"layers.{sub}.experts.{e}.w1.weight", (HID, LAT // 2)) for _, sub in blocks for e in ids if args.w1}

    print(f"experts read per block: {args.per_block} of {EXPERTS} (ids {', '.join(map(str, ids[:2]))}{', …' if len(ids) > 2 else ''})")
    print("| block | dead units, scaled to 512 experts | share of the block's units | min / median / max per expert | bytes removable, whole tiles |")
    print("|---:|---:|---:|---|---:|")
    total = total_rows = 0
    removable = []
    for block, sub in blocks:
        counts, zero_rows = [], 0
        for e in ids:
            counts.append(dead_columns(read(root, w2[sub, e])))
            if args.w1:
                zero_rows += dead_rows(read(root, w1[sub, e]))
        # With live units first: w1 keeps whole 16-row tiles, w2 whole 64-column rotation groups.
        saved = sum((HID - up(HID - d, 16)) + (HID - up(HID - d, 64)) for d in counts) / (2 * HID * len(counts))
        removable.append(saved)
        counts.sort()
        total += sum(counts)
        total_rows += zero_rows
        print(f"| {block} | {sum(counts) * scale:,.0f} | {sum(counts) / (HID * len(counts)):.3%} | {counts[0]} / {counts[len(counts) // 2]} / {counts[-1]} | {saved:.3%} |")
    units = len(blocks) * EXPERTS * HID
    print(f"\ndead units, scaled: {total * scale:,.0f} of {units:,} ({total * scale / units:.3%})")
    mean = lambda shares: f"{sum(shares) / len(shares):.3%}"
    split = f"; {mean(removable[:8])} in the first 8 latent MoE blocks, {mean(removable[8:])} in the others" if len(removable) > 8 else ""
    print(f"routed-expert bytes removable in whole tiles: {mean(removable)} of all{split}")
    if args.w1:
        print(f"all-zero rows of w1, scaled: {total_rows * scale:,.0f}")


if __name__ == "__main__":
    main()
