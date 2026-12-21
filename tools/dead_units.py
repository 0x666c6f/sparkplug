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
import json
import struct
from pathlib import Path

HID, LAT, EXPERTS = 4096, 768, 512
MAGNITUDE = int.from_bytes(b"\x77" * (HID // 2), "little")
ZERO_BYTES = b"\x00\x08\x80\x88"


def up(x, a):
    return (x + a - 1) // a * a


def moe_blocks(pattern):
    """(block, sublayer of its mixer) for every block whose FFN is a latent MoE."""
    blocks = []
    for i, c in enumerate(pattern):
        if c in "M*":
            blocks.append([len(blocks), i, None])
        else:
            blocks[-1][2] = c
    return [(b, sub) for b, sub, ffn in blocks if ffn == "E"]


def expert_index(root):
    index = {}
    for shard in sorted(root.glob("consolidated-*.safetensors")):
        with open(shard, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
        for name, v in header.items():
            if name != "__metadata__" and ".experts." in name and name.endswith(".weight"):
                begin, end = v["data_offsets"]
                index[name] = (shard, 8 + n + begin, end - begin, tuple(v["shape"]), v["dtype"])
    return index


def read(index, files, name, shape):
    shard, offset, nbytes, got, dtype = index[name]
    assert (got, dtype) == (shape, "U8"), (name, got, dtype)
    f = files.setdefault(shard, open(shard, "rb"))
    f.seek(offset)
    return f.read(nbytes)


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
    assert EXPERTS % args.per_block == 0, "--per-block must divide 512"
    root = Path(args.ckpt_dir)
    params = json.loads((root / "params.json").read_text())
    assert (params["moe"]["num_experts"], params["moe"]["expert_hidden_dim"], params["moe"]["expert_latent_dim"]) == (EXPERTS, HID, LAT)
    blocks = moe_blocks(params["hybrid_layer_pattern"])
    index, files = expert_index(root), {}
    stride, scale = EXPERTS // args.per_block, EXPERTS / args.per_block

    print(f"experts read per block: {args.per_block} of {EXPERTS} (ids {stride // 2}, {stride // 2 + stride}, …)")
    print("| block | dead units, scaled to 512 experts | share of the block's units | min / median / max per expert | bytes removable, whole tiles |")
    print("|---:|---:|---:|---|---:|")
    total = total_rows = 0
    removable = []
    for block, sub in blocks:
        counts, zero_rows = [], 0
        for i in range(args.per_block):
            e = stride // 2 + i * stride
            counts.append(dead_columns(read(index, files, f"layers.{sub}.experts.{e}.w2.weight", (LAT, HID // 2))))
            if args.w1:
                zero_rows += dead_rows(read(index, files, f"layers.{sub}.experts.{e}.w1.weight", (HID, LAT // 2)))
        # With live units first: w1 keeps whole 16-row tiles, w2 whole 64-column rotation groups.
        saved = sum((HID - up(HID - d, 16)) + (HID - up(HID - d, 64)) for d in counts) / (2 * HID * len(counts))
        removable.append(saved)
        counts.sort()
        total += sum(counts)
        total_rows += zero_rows
        print(f"| {block} | {sum(counts) * scale:,.0f} | {sum(counts) / (HID * len(counts)):.3%} | {counts[0]} / {counts[len(counts) // 2]} / {counts[-1]} | {saved:.3%} |")
    units = len(blocks) * EXPERTS * HID
    print(f"\ndead units, scaled: {total * scale:,.0f} of {units:,} ({total * scale / units:.3%})")
    first8 = sum(removable[:8]) / 8
    rest = sum(removable[8:]) / max(len(removable) - 8, 1)
    print(f"routed-expert bytes removable in whole tiles: {sum(removable) / len(removable):.3%} of all; {first8:.3%} in the first 8 latent MoE blocks, {rest:.3%} in the others")
    if args.w1:
        print(f"all-zero rows of w1, scaled: {total_rows * scale:,.0f}")


if __name__ == "__main__":
    main()
