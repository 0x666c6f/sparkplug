#!/usr/bin/env python3
"""splug_slice.py ARTIFACT [NAME COUNT OUT [--first N]]: cuts real weights out of a .splug for `proto_bench accuracy`
and `proto_bench experts --slice`.

Without NAME it lists the tensor table. With it, it writes COUNT tiles of 16 rows of a tiled matrix (INT4G32_T16,
MXFP8_T16), or COUNT expert records (MXFP4, W25Q2), starting at tile or record N, behind a header of 128 bytes
(`Slice` in mxf8.cuh). The artifact is opened read-only and only the header, the two tables and the bytes of the
slice are read (docs/WEIGHT_FORMAT.md §3).
"""
import os
import struct
import sys

FORMATS = {1: "RAW_BF16", 2: "RAW_F32", 3: "RAW_U32", 4: "RAW_E4M3", 16: "INT4G32_T16", 17: "MXFP8_T16", 18: "W25Q2", 19: "MXFP4"}
TILED, RECORDS = (16, 17), (18, 19)


def tensors(fd):
    head = os.pread(fd, 256, 0)
    if head[:8] != b"SPLUG\r\n\x1a":
        sys.exit("not a .splug file")
    recipe = struct.unpack_from("<I", head, 44)[0]
    _, _, _, at, count, size, names_at, names_bytes = struct.unpack_from("<QIIQIIQQ", head, 48)
    names, table = os.pread(fd, names_bytes, names_at), os.pread(fd, count * size, at)
    out = []
    for i in range(count):
        d = table[i * size:(i + 1) * size]
        name_at, name_len, _, layer, fmt, _, rank, offset, nbytes = struct.unpack_from("<IHHHHHHQQ", d, 0)
        _, _, stride = struct.unpack_from("<IIQ", d, 48)
        out.append(dict(name=names[name_at:name_at + name_len].decode(), layer=layer, format=fmt, shape=struct.unpack_from("<4I", d, 32)[:rank],
                        offset=offset, bytes=nbytes, stride=stride, sub=struct.unpack_from("<4Q", d, 64)))
    return recipe, out


def main(argv):
    first = 0
    if "--first" in argv:
        i = argv.index("--first")
        first = int(argv[i + 1])
        del argv[i:i + 2]
    if len(argv) not in (2, 5):
        sys.exit(__doc__)
    fd = os.open(argv[1], os.O_RDONLY)
    recipe, table = tensors(fd)
    if len(argv) == 2:
        print(f"recipe {recipe}, {len(table)} tensors")
        for t in table:
            print(f"{t['name']:36s} {FORMATS.get(t['format'], t['format']):12} {list(t['shape'])!s:20s} {t['bytes']:>14,d} B  stride {t['stride']:>9,d}")
        return
    name, count, out = argv[2], int(argv[3]), argv[4]
    t = next((t for t in table if t["name"] == name), None)
    if t is None:
        sys.exit(f"{name}: no such tensor")
    if t["format"] in TILED:
        n, k = t["shape"]
        have, rows = n // 16, 16 * count
    elif t["format"] in RECORDS:
        have, rows, k = t["shape"]
    else:
        sys.exit(f"{name}: format {t['format']} is neither tiles nor records")
    if count < 1 or first < 0 or first + count > have or have * t["stride"] != t["bytes"]:
        sys.exit(f"{name}: {have} tiles or records of {t['stride']} B in {t['bytes']} B; asked for {count} from {first}")
    data = os.pread(fd, count * t["stride"], t["offset"] + first * t["stride"])
    if len(data) != count * t["stride"]:
        sys.exit("short read")
    label = f"{name} +{first}".encode()[:55]
    with open(out, "wb") as f:
        f.write(struct.pack("<8s4I6Q56s", b"SPKSLICE", t["format"], rows, k, count, t["stride"], *t["sub"], len(data), label))
        f.write(data)
    print(f"{out}: {name}, {FORMATS[t['format']]}, {count} of {have} from {first}, [{rows} x {k}], {len(data):,d} B")


if __name__ == "__main__":
    main(sys.argv)
