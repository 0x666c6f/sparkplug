#!/usr/bin/env python3
"""Read-only SafeTensors header inventory (stdlib only, CPU only, no GPU).

Usage:
    python3 -I tools/ckpt_inventory.py <ckpt_dir> [--names REGEX] [--json OUT]

Reads only the JSON header of each `consolidated-*.safetensors` shard
(8-byte little-endian length + header). Never reads tensor payloads.
A checkpoint that is not whole is refused: see `read_headers`.
Prints collapsed name groups (numeric path components replaced by N)
with count, bytes, dtype and the set of shapes.
"""
import argparse
import json
import math
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Bytes per element. A tensor of another type is not held against its shape.
ITEM = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "BF16": 2, "F16": 2, "U16": 2, "I16": 2,
        "F32": 4, "U32": 4, "I32": 4, "F64": 8, "U64": 8, "I64": 8}
MAX_HEADER = 256 << 20  # the longest header that is read, as in crates/sparkplug-format/src/convert/safetensors.rs


def not_json(constant):
    raise ValueError(f"{constant} is not JSON")


def read_json(path):
    """What a JSON file holds. Exits by the file's name where it cannot be read. NaN and Infinity, which Python takes
    for numbers, are no JSON."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=not_json)
    except OSError as e:
        sys.exit(f"{path}: {e.strerror}")
    except (ValueError, RecursionError) as e:
        sys.exit(f"{path}: {e}")


def write_whole(path, text):
    """Writes a file at one stroke: if this is cut short, the old one is still there, and no part of the new one.

    A link stays, and the file it leads to is replaced with its permissions. What is no file, as /dev/stdout
    or a pipe, is written as it is: there is nothing to keep, and it must not be replaced by a file.
    """
    if not path or os.path.exists(path) and not os.path.isfile(path):  # of "" and a directory `open` says what is wrong
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return
    path = Path(os.path.realpath(path))
    fresh = path.with_name(f".{path.name}.{os.urandom(4).hex()}.tmp")
    f = open(fresh, "x", encoding="utf-8")
    try:
        with f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if path.exists():
            shutil.copymode(path, fresh)
        os.replace(fresh, path)
    except BaseException:
        fresh.unlink(missing_ok=True)
        raise


def once(pairs):
    """An object of a header, whose names come once: `json` keeps the last of two and does not tell."""
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError(f"{Counter(name for name, _ in pairs).most_common(1)[0][0]} is there twice")
    return found


def described(t):
    """Whether a header says of a tensor what the format asks. JSON also has numbers that count nothing: -1, 3.0, true."""
    counts = lambda x: isinstance(x, list) and all(type(i) is int and i >= 0 for i in x)
    return (isinstance(t, dict) and isinstance(t.get("dtype"), str) and counts(t.get("shape")) and counts(t.get("data_offsets"))
            and len(t["data_offsets"]) == 2 and t["data_offsets"][0] <= t["data_offsets"][1])


def read_shard(shard: Path):
    """The bytes of a shard's header, those of the file, and {tensor: its type, shape, bytes, shard and offset in the file}.

    Exits unless the header describes the file as the format asks, and as the converter does: a name comes
    once, a tensor has the bytes of its type and shape, and the tensors lie one after another from the
    first byte of the data to the last.
    """
    try:
        with open(shard, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            n = int.from_bytes(f.read(8), "little")
            if 8 + n > size:
                sys.exit(f"{shard}: {size} bytes cannot hold a header of {n}: cut short, or not a SafeTensors file")
            if n > MAX_HEADER:
                sys.exit(f"{shard}: a header of {n} bytes: not a SafeTensors file")
            header = json.loads(str(f.read(n), "utf-8"), object_pairs_hook=once)
    except OSError as e:
        sys.exit(f"{shard}: {e.strerror}")
    except (ValueError, RecursionError) as e:
        sys.exit(f"{shard}: not the header of a SafeTensors file: {e}")
    if not isinstance(header, dict):
        sys.exit(f"{shard}: not the header of a SafeTensors file: {str(header)[:80]}")
    tensors = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        if not described(v):
            sys.exit(f"{shard}: {k} is not described by a type, a shape and two offsets: {str(v)[:200]}")
        b, e = v["data_offsets"]
        if 8 + n + e > size:
            sys.exit(f"{shard}: cut short: {k} ends at byte {8 + n + e}, the file at {size}")
        if v["dtype"] in ITEM and e - b != math.prod(v["shape"]) * ITEM[v["dtype"]]:
            sys.exit(f"{shard}: {k} has {e - b} bytes, which are not {v['dtype']} {v['shape']}")
        tensors[k] = dict(dtype=v["dtype"], shape=v["shape"], bytes=e - b, shard=shard.name, offset=8 + n + b)
    last, end = "the header", 8 + n
    for k, t in sorted(tensors.items(), key=lambda kv: (kv[1]["offset"], kv[1]["bytes"])):
        if t["offset"] != end:
            sys.exit(f"{shard}: {k} begins at byte {t['offset']}, but {last} ends at {end}")
        last, end = k, end + t["bytes"]
    if end != size:
        sys.exit(f"{shard}: the {size - end} bytes behind {last} belong to no tensor")
    return n, size, tensors


def read_headers(root: Path):
    """{tensor: its type, shape, bytes, shard and offset in that file}, {shard: its sizes} of a checkpoint.

    Exits where a figure made from them would be wrong without a word: there is no shard, or fewer than
    their names say (`-00001-of-00004`); one ends before what its header lists, as an interrupted
    download leaves it, or is not what its header says (`read_shard`); a tensor is in two shards.
    """
    paths = sorted(root.glob("consolidated-*.safetensors"))
    if not paths:
        sys.exit(f"{root}: no consolidated-*.safetensors")
    for total, found in Counter(m[1] for p in paths if (m := re.search(r"-of-(\d+)\.safetensors$", p.name))).items():
        if found != int(total):
            sys.exit(f"{root}: {found} of the {int(total)} shards named -of-{total}")
    tensors = {}
    shards = {}
    for shard in paths:
        n, size, found = read_shard(shard)
        for k in found:
            if k in tensors:
                sys.exit(f"{shard}: {k} is in {tensors[k]['shard']} too")
        tensors.update(found)
        shards[shard.name] = dict(header_bytes=n, tensors=len(found), file_bytes=size)
    return tensors, shards


def norm(name: str) -> str:
    return re.sub(r"\.\d+(?=\.|$)", ".N", name)


def regex(text):
    try:
        return re.compile(text)
    except (re.error, OverflowError, RecursionError) as e:
        raise argparse.ArgumentTypeError(f"{text!r} is not a regular expression: {e}") from None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt_dir")
    ap.add_argument("--names", type=regex, default=None, help="only print raw tensors whose name matches REGEX")
    ap.add_argument("--json", default=None, help="write the full inventory to this path")
    args = ap.parse_args()

    tensors, shards = read_headers(Path(args.ckpt_dir))
    if args.json is not None:  # before the report, whose reader may leave early: `| head`
        try:
            write_whole(args.json, json.dumps(tensors, allow_nan=False))
        except OSError as e:
            sys.exit(f"{args.json}: {e.strerror}")
    for name, s in shards.items():
        print(f"shard {name}: file_bytes={s['file_bytes']} header_bytes={s['header_bytes']} tensors={s['tensors']}")
    print("tensors", len(tensors), "payload_bytes", sum(t["bytes"] for t in tensors.values()))

    by_dt = defaultdict(lambda: [0, 0])
    for t in tensors.values():
        by_dt[t["dtype"]][0] += 1
        by_dt[t["dtype"]][1] += t["bytes"]
    for dt, (c, b) in sorted(by_dt.items(), key=lambda kv: -kv[1][1]):
        print(f"dtype {dt:8s} n={c:<6d} bytes={b}")

    if args.names is not None:
        for k in sorted(tensors):
            if args.names.search(k):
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
            sh = sh if len(sh) <= 64 else sh[:63] + "…"  # [3072, 1 is not a shape that a tensor has
            print(f"{b:>15d} {b / 2**30:8.4f}GiB n={c:<6d} {'/'.join(sorted(dts)):8s} {sh:64s} {g}")


if __name__ == "__main__":
    main()
