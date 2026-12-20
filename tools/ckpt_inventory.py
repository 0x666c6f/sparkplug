#!/usr/bin/env python3
"""Read-only SafeTensors header inventory (stdlib only, CPU only, no GPU).

Usage:
    python3 -I tools/ckpt_inventory.py <ckpt_dir> [--names REGEX] [--json OUT]

Reads only the JSON header of each `consolidated-*.safetensors` shard
(8-byte little-endian length + header). Never reads tensor payloads.
Prints collapsed name groups (numeric path components replaced by N)
with count, bytes, dtype and the set of shapes.
"""
import argparse
import json
import re
import struct
from collections import defaultdict
from pathlib import Path


def read_headers(root: Path):
    tensors = {}
    shards = {}
    for shard in sorted(root.glob("consolidated-*.safetensors")):
        with open(shard, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(n))
        count = 0
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            b, e = v["data_offsets"]
            tensors[k] = dict(dtype=v["dtype"], shape=v["shape"], bytes=e - b, shard=shard.name)
            count += 1
        shards[shard.name] = dict(header_bytes=n, tensors=count, file_bytes=shard.stat().st_size)
    return tensors, shards


def norm(name: str) -> str:
    return re.sub(r"\.\d+(?=\.|$)", ".N", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt_dir")
    ap.add_argument("--names", default=None, help="only print raw tensors whose name matches REGEX")
    ap.add_argument("--json", default=None, help="write the full inventory to this path")
    args = ap.parse_args()

    tensors, shards = read_headers(Path(args.ckpt_dir))
    for name, s in shards.items():
        print(f"shard {name}: file_bytes={s['file_bytes']} header_bytes={s['header_bytes']} tensors={s['tensors']}")
    print("tensors", len(tensors), "payload_bytes", sum(t["bytes"] for t in tensors.values()))

    by_dt = defaultdict(lambda: [0, 0])
    for t in tensors.values():
        by_dt[t["dtype"]][0] += 1
        by_dt[t["dtype"]][1] += t["bytes"]
    for dt, (c, b) in sorted(by_dt.items(), key=lambda kv: -kv[1][1]):
        print(f"dtype {dt:8s} n={c:<6d} bytes={b}")

    if args.names:
        rx = re.compile(args.names)
        for k in sorted(tensors):
            if rx.search(k):
                t = tensors[k]
                print(f"{t['bytes']:>14d} {t['dtype']:8s} {str(t['shape']):28s} {k}")
    else:
        groups = defaultdict(lambda: [0, 0, set(), set()])
        for k, t in tensors.items():
            g = groups[norm(k)]
            g[0] += 1
            g[1] += t["bytes"]
            g[2].add(t["dtype"])
            g[3].add(tuple(t["shape"]))
        rows = sorted(groups.items(), key=lambda kv: -kv[1][1])
        print(len(rows), "collapsed groups")
        for g, (c, b, dts, shapes) in rows:
            sh = ",".join(str(list(s)) for s in sorted(shapes))
            print(f"{b:>15d} {b / 2**30:8.4f}GiB n={c:<6d} {'/'.join(sorted(dts)):8s} {sh[:64]:64s} {g}")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(tensors, f)


if __name__ == "__main__":
    main()
