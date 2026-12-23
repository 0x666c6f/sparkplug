"""trunk.py against a .splug artifact that is built here byte by byte from docs/WEIGHT_FORMAT.md (NumPy; PyTorch for the
hooks themselves).

The artifact's tensors are packed by the loops below, element by element as the format is documented, from codes and
scales that the test drew. What the loader returns has to be, bit for bit, what those codes and scales stand for,
computed here value by value and not by the decoders under test.

GOLDEN holds the loader against the engine: golden_trunk.rs writes the artifact of the crate's own fixture and prints
the digests of what `sparkplug_eagle3::load` reads of it. With E3_GOLDEN_SPLUG naming that file, the loader has to read
the same values. The file is 21 MB, most of it padding, and is not kept here.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import trunk as tk  # noqa: E402
from model import HAS_TORCH, Eagle3Arch  # noqa: E402

if HAS_TORCH:
    import torch

    import train_hass
    from dataset import ShardWriter

ARCH = Eagle3Arch.tiny()  # d = 64, 96 tokens, 6 layers, 8 experts of [128, 64]
MTP = ARCH.n_layers
ROWS = 32  # of the draft head

# Printed by golden_trunk.rs: the values and the FNV-1a 64 of what sparkplug_eagle3::load reads of its fixture.
GOLDEN = {
    "embed": (32768, 0x5790F6148BA630E7),
    "lm_head": (16384, 0x94EFFCC18FF59706),
    "head_ids": (256, 0xD8C1AD1D12C8B150),
    "router_bias": (8, 0xA5840B82902A5E7D),
    "expert_w1": (65536, 0x44437B23794F5267),
    "expert_w2": (65536, 0xE86CA2320F50BB70),
}
GOLDEN_FILE = (21041216, 0xB95F8F3C92A432A8)


# ---------------------------------------------------------------------------
# The formats, written out element by element
# ---------------------------------------------------------------------------


def crc32c_bitwise(data: bytes) -> int:
    """CRC32C a bit at a time: polynomial 0x1EDC6F41 reflected, initial value and final XOR 0xFFFFFFFF."""
    table = []
    for byte in range(256):
        value = byte
        for _ in range(8):
            value = (value >> 1) ^ 0x82F63B78 if value & 1 else value >> 1
        table.append(value)
    crc = 0xFFFFFFFF
    for byte in data:
        crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def fnv(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def lane_element(lane: int, e: int) -> Tuple[int, int]:
    """Row and column of element e of a lane in a 16 x 16 sub-tile (WEIGHT_FORMAT 6.2)."""
    return lane // 4 + 8 * ((e // 2) % 2), 2 * (lane % 4) + (e % 2) + 8 * (e // 4)


def ceil128(x: int) -> int:
    return (x + 127) // 128 * 128


def pack_int4(codes: np.ndarray, zero: np.ndarray, scale_bits: np.ndarray) -> bytes:
    """INT4G32_T16 (6.3) of codes [n, k], zero points [n, k/32] and BF16 scales [n, k/32]."""
    n, k = codes.shape
    g = k // 32
    stride = ceil128(g * 296)
    out = bytearray(n // 16 * stride)
    for t in range(n // 16):
        base = t * stride
        for gi in range(g):
            for s in range(2):
                for lane in range(32):
                    word = 0
                    for e in range(8):
                        row, col = lane_element(lane, e)
                        word |= int(codes[16 * t + row, 32 * gi + 16 * s + col]) << (4 * e)
                    struct.pack_into("<I", out, base + ((2 * gi + s) * 32 + lane) * 4, word)
            packed = 0
            for r in range(16):
                struct.pack_into("<H", out, base + g * 256 + gi * 32 + r * 2, int(scale_bits[16 * t + r, gi]))
                packed |= int(zero[16 * t + r, gi]) << (4 * r)
            struct.pack_into("<Q", out, base + g * 288 + gi * 8, packed)
    return bytes(out)


def pack_mxfp8(codes: np.ndarray, scales: np.ndarray) -> bytes:
    """MXFP8_T16 (6.4) of E4M3 codes [n, k] and E8M0 scales [n, k/32]."""
    n, k = codes.shape
    g = k // 32
    stride = ceil128(g * 528)
    out = bytearray(n // 16 * stride)
    for t in range(n // 16):
        base = t * stride
        for gi in range(g):
            for s in range(2):
                for lane in range(32):
                    for e in range(8):
                        row, col = lane_element(lane, e)
                        out[base + ((2 * gi + s) * 32 + lane) * 8 + e] = int(codes[16 * t + row, 32 * gi + 16 * s + col])
            for r in range(16):
                out[base + g * 512 + gi * 16 + r] = int(scales[16 * t + r, gi])
    return bytes(out)


def pack_mxfp4_matrix(codes: np.ndarray, scales: np.ndarray) -> bytes:
    """Packed E2M1 codes [rows, cols], the even element in the low nibble, then the E8M0 scales [rows, cols/32] (6.6)."""
    rows, cols = codes.shape
    packed = bytearray()
    for r in range(rows):
        for c in range(0, cols, 2):
            packed.append(int(codes[r, c]) | int(codes[r, c + 1]) << 4)
    return bytes(packed) + bytes(int(v) for v in scales.reshape(-1))


def bf16_value(bits: int) -> np.float32:
    return np.float32(struct.unpack("<f", struct.pack("<I", int(bits) << 16))[0])


def e8m0_value(e: int) -> np.float32:
    return np.float32(math.ldexp(1.0, int(e) - 127))  # 2^-127 is a subnormal FP32, and is one exactly


def e4m3_value(code: int) -> np.float32:
    sign, e, m = (-1.0 if code & 0x80 else 1.0), (code >> 3) & 0xF, code & 7
    return np.float32(sign * (math.ldexp(m / 8.0, -6) if e == 0 else math.ldexp(1.0 + m / 8.0, e - 7)))


def e2m1_value(code: int) -> np.float32:
    value = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)[code & 7]
    return np.float32(-value if code & 8 else value)


def int4_values(codes: np.ndarray, zero: np.ndarray, scale_bits: np.ndarray) -> np.ndarray:
    n, k = codes.shape
    return np.array([[(np.float32(codes[r, c]) - np.float32(zero[r, c // 32])) * bf16_value(scale_bits[r, c // 32]) for c in range(k)] for r in range(n)], dtype=np.float32)


def mxfp8_values(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    n, k = codes.shape
    return np.array([[e4m3_value(int(codes[r, c])) * e8m0_value(scales[r, c // 32]) for c in range(k)] for r in range(n)], dtype=np.float32)


def mxfp4_values(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    rows, cols = codes.shape
    with np.errstate(over="ignore"):  # 2 * 2^127 is an infinity, here as in the engine
        return np.array([[e2m1_value(int(codes[r, c])) * e8m0_value(scales[r, c // 32]) for c in range(cols)] for r in range(rows)], dtype=np.float32)


def same_bits(test: unittest.TestCase, got: np.ndarray, want: np.ndarray) -> None:
    """Bit for bit, so that a zero with the other sign is another value."""
    test.assertEqual((got.dtype, got.shape), (want.dtype, want.shape))
    np.testing.assert_array_equal(np.ascontiguousarray(got).view(np.uint8), np.ascontiguousarray(want).view(np.uint8))


# ---------------------------------------------------------------------------
# The container, written out field by field (WEIGHT_FORMAT 3)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Tensor:
    name: str
    role: int
    layer: int
    format: int
    shape: Tuple[int, ...]
    data: bytes
    section: int  # the kind of its section: 16 TRUNK, 17 HEAD, 18 MTP, 19 EMBED, 20 EXPERTS
    group: int = 0
    tile_rows: int = 0
    stride: int = 0
    crc: Optional[int] = None  # None: that of its bytes


def up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def build_splug(tensors: List[Tensor], align_section: int = 4096, version: int = 1) -> bytes:
    """A .splug file of these tensors, in their order, each run of one section kind a section."""
    strings, names = bytearray(), []
    for t in tensors:
        names.append((len(strings), len(t.name.encode())))
        strings += t.name.encode() + b"\x00"
    runs: List[List[int]] = []
    for i, t in enumerate(tensors):
        if not runs or tensors[runs[-1][-1]].section != t.section:
            runs.append([])
        runs[-1].append(i)
    section_table_at = 4096
    tensor_table_at = up(section_table_at + 64 * len(runs), 4096)
    string_table_at = up(tensor_table_at + 128 * len(tensors), 4096)
    payload_at = up(string_table_at + len(strings), align_section)

    out = bytearray(payload_at)
    at = payload_at
    section_table, descs = bytearray(), [b""] * len(tensors)
    for number, run in enumerate(runs):
        at = start = up(at, align_section)
        for i in run:
            t = tensors[i]
            at = up(at, 4096)
            out += bytes(at - len(out)) + t.data
            crc = crc32c_bitwise(t.data) if t.crc is None else t.crc
            shape = list(t.shape) + [0] * (4 - len(t.shape))
            descs[i] = struct.pack("<IHHHHHHQQ4IIIQ4QQII16s", *names[i], t.role, t.layer, t.format, number, len(t.shape), at, len(t.data), *shape, t.group, t.tile_rows, t.stride, 0, 0, 0, 0, 0, crc, 0, bytes(16))
            at += len(t.data)
        section_table += struct.pack("<IIQQII32s", tensors[run[0]].section, 0, start, at - start, 0, 0, bytes(32))
    footer_at = up(at, 4096)
    out += bytes(footer_at + 4096 - len(out))
    out[section_table_at : section_table_at + len(section_table)] = section_table
    out[tensor_table_at : tensor_table_at + 128 * len(tensors)] = b"".join(descs)
    out[string_table_at : string_table_at + len(strings)] = strings

    head = bytearray(256)
    head[0:8] = b"SPLUG\r\n\x1a"
    for offset, fmt, value in (
        (8, "<I", version), (12, "<I", 0), (16, "<I", 256), (20, "<I", 0x01020304), (24, "<Q", len(out)), (32, "<Q", 1), (40, "<I", 0x80000001), (44, "<I", 2),
        (48, "<Q", section_table_at), (56, "<I", len(runs)), (60, "<I", 64), (64, "<Q", tensor_table_at), (72, "<I", len(tensors)), (76, "<I", 128),
        (80, "<Q", string_table_at), (88, "<Q", len(strings)), (96, "<Q", payload_at), (104, "<Q", string_table_at + len(strings)),
        (112, "<I", 128), (116, "<I", 4096), (120, "<I", align_section), (124, "<I", 3), (216, "<Q", footer_at),
    ):  # fmt: skip
        struct.pack_into(fmt, head, offset, value)
    head[160:192] = bytes(range(32))  # payload_blake3: any bytes, which the footer repeats
    struct.pack_into("<I", head, 252, crc32c_bitwise(bytes(head[:252])))
    out[0:256] = head
    footer = bytearray(64)
    footer[0:8] = b"SPLUGEND"
    struct.pack_into("<QI", footer, 8, len(out), struct.unpack_from("<I", head, 252)[0])
    struct.pack_into("<I", footer, 20, crc32c_bitwise(bytes(footer[:20])))
    footer[24:56] = head[160:192]
    out[footer_at : footer_at + 64] = footer
    return bytes(out)


def reseal(raw: bytearray) -> bytes:
    """The header's and the footer's CRC32C again, for a file whose header a test changed."""
    struct.pack_into("<I", raw, 252, crc32c_bitwise(bytes(raw[:252])))
    (footer_at,) = struct.unpack_from("<Q", raw, 216)
    if footer_at + 64 <= len(raw):
        struct.pack_into("<I", raw, footer_at + 16, struct.unpack_from("<I", raw, 252)[0])
        struct.pack_into("<I", raw, footer_at + 20, crc32c_bitwise(bytes(raw[footer_at : footer_at + 20])))
    return bytes(raw)


class Drawn:
    """A trunk's tensors as codes and scales, the bytes that the formats make of them, and the values they stand for."""

    def __init__(self, seed: int = 5) -> None:
        rng = np.random.default_rng(seed)
        a, d = ARCH, ARCH.d_model
        g = d // 32
        self.embed_bits = (rng.standard_normal((a.vocab, d)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        self.embed_bits[3, :4] = [0x0000, 0x8000, 0x0001, 0x7F7F]  # zero, minus zero, the least and the largest
        self.head_ids = np.sort(rng.permutation(a.vocab)[:ROWS]).astype(np.int64)
        scale_bits = lambda n: (rng.uniform(0.001, 0.05, (n, g)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)  # noqa: E731
        self.head = (rng.integers(0, 16, (ROWS, d)), rng.integers(0, 16, (ROWS, g)), scale_bits(ROWS))
        self.full = (rng.integers(0, 16, (a.vocab, d)), rng.integers(0, 16, (a.vocab, g)), scale_bits(a.vocab))
        self.bias = rng.standard_normal(a.experts).astype(np.float32)
        self.bias[:2] = [0.0, -0.0]
        nk, kn = (a.n_mid, a.k_lat), (a.k_lat, a.n_mid)
        self.experts = [
            (rng.integers(0, 16, nk), rng.integers(100, 131, (nk[0], nk[1] // 32)), rng.integers(0, 16, kn), rng.integers(100, 131, (kn[0], kn[1] // 32)))
            for _ in range(a.experts)
        ]
        self.experts[0][1][0, :2] = [0, 252]  # the least scale, a subnormal, and the largest that every code has a value with
        self.other_experts = rng.integers(0, 256, len(self.record(0)) * a.experts, dtype=np.uint8).tobytes()  # those of block 1

        self.want_head = int4_values(*self.head)
        self.want_full = int4_values(*self.full)
        self.want_w1 = np.stack([mxfp4_values(e[0], e[1]) for e in self.experts])
        self.want_w2 = np.stack([mxfp4_values(e[2], e[3]) for e in self.experts])

    def record(self, e: int) -> bytes:
        w1, s1, w2, s2 = self.experts[e]
        return pack_mxfp4_matrix(w1, s1) + pack_mxfp4_matrix(w2, s2)

    def tensors(self) -> Dict[str, Tensor]:
        a, d = ARCH, ARCH.d_model
        record = len(self.record(0))
        tiled = dict(group=32, tile_rows=16, stride=ceil128(d // 32 * 296))
        return {
            t.name: t
            for t in (
                Tensor("blk.1.moe.router_biases", 0x51, 1, 2, (a.experts,), np.full(a.experts, 9.0, "<f4").tobytes(), 16),
                Tensor("head.int4", 0x60, 0xFFFF, 16, (a.vocab, d), pack_int4(*self.full), 17, **tiled),
                Tensor("mtp.moe.router_biases", 0x51, MTP, 2, (a.experts,), self.bias.astype("<f4").tobytes(), 18),
                Tensor("mtp.draft_head", 0x72, MTP, 16, (ROWS, d), pack_int4(*self.head), 18, **tiled),
                Tensor("mtp.shortlist_ids", 0x73, MTP, 3, (ROWS,), self.head_ids.astype("<u4").tobytes(), 18),
                Tensor("mtp.moe.experts", 0x57, MTP, 19, (a.experts, a.n_mid, a.k_lat), b"".join(self.record(e) for e in range(a.experts)), 18, stride=record),
                Tensor("embed.tok", 0x01, 0xFFFF, 1, (a.vocab, d), self.embed_bits.astype("<u2").tobytes(), 19, stride=2 * d),
                Tensor("blk.1.moe.experts", 0x57, 1, 19, (a.experts, a.n_mid, a.k_lat), self.other_experts, 20, stride=record),
            )
        }


DRAWN: Optional[Drawn] = None


def drawn() -> Drawn:
    global DRAWN
    if DRAWN is None:
        DRAWN = Drawn()
    return DRAWN


class _WithArtifact(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.path = self.dir / "trunk.splug"
        self.d = drawn()

    def write(self, raw: Optional[bytes] = None, **changed: Any) -> Path:
        """The artifact, with tensors replaced (a Tensor), changed (a dict of fields) or left out (None)."""
        if raw is None:
            tensors = self.d.tensors()
            for name, change in changed.items():
                name = name.replace("__", ".")
                if change is None:
                    del tensors[name]
                elif isinstance(change, Tensor):
                    tensors[name] = change
                else:
                    tensors[name] = dataclasses.replace(tensors[name], **change)
            raw = build_splug(list(tensors.values()))
        self.path.write_bytes(raw)
        return self.path

    def refused(self, want: str, raw: Optional[bytes] = None, arch: Eagle3Arch = ARCH, verify: bool = True, **changed: Any) -> str:
        with self.assertRaises(tk.SplugError) as caught:
            tk.read_trunk(self.write(raw, **changed), arch, verify=verify)
        message = str(caught.exception)
        self.assertTrue(message.startswith(f"{self.path}: "), message)
        self.assertIn(want, message)
        return message

    def assert_the_trunk(self, got: tk.TrunkArrays, head: str = "draft") -> None:
        same_bits(self, got.embed_bits, self.d.embed_bits)
        same_bits(self, got.router_bias, self.d.bias)
        same_bits(self, got.expert_w1, self.d.want_w1)
        same_bits(self, got.expert_w2, self.d.want_w2)
        if head == "draft":
            same_bits(self, got.lm_head, self.d.want_head)
            same_bits(self, got.head_ids, self.d.head_ids)
        elif head == "full":
            same_bits(self, got.lm_head, self.d.want_full)
            self.assertIsNone(got.head_ids)


class TestCrc(unittest.TestCase):
    def test_the_vectors_of_the_standard(self) -> None:
        """RFC 3720 B.4, and the check value of the CRC catalogue."""
        for data, want in (
            (b"", 0),
            (b"123456789", 0xE3069283),
            (bytes(32), 0x8A9136AA),
            (b"\xff" * 32, 0x62A8AB43),
            (bytes(range(32)), 0x46DD794E),
            (bytes(range(31, -1, -1)), 0x113FDB5C),
        ):
            self.assertEqual(tk.crc32c(data), want)
            self.assertEqual(crc32c_bitwise(data), want)

    def test_long_runs_of_bytes_are_read_side_by_side_to_the_same_value(self) -> None:
        rng = np.random.default_rng(3)
        lanes = tk._CRC_LANES
        for size in (lanes * 64 - 1, lanes * 64, lanes * 64 + 1, lanes * 65 + 3, lanes * 200 + 4095):
            data = rng.integers(0, 256, size, dtype=np.uint8).tobytes()
            want = crc32c_bitwise(data)
            self.assertEqual(tk.crc32c(data), want, size)
            self.assertEqual(tk.crc32c(np.frombuffer(data, np.uint8)), want)
            self.assertEqual(tk.crc32c(memoryview(data)), want)
        # Zeros and ones, which a wrong shift of the register would not change
        for fill in (0, 255):
            data = bytes([fill]) * (lanes * 100 + 17)
            self.assertEqual(tk.crc32c(data), crc32c_bitwise(data))

    def test_it_goes_on_from_a_value_as_over_the_whole(self) -> None:
        rng = np.random.default_rng(4)
        data = rng.integers(0, 256, tk._CRC_LANES * 150 + 11, dtype=np.uint8).tobytes()
        want = crc32c_bitwise(data)
        for cut in (0, 1, 1000, tk._CRC_LANES * 64, tk._CRC_LANES * 100 + 5, len(data) - 1, len(data)):
            self.assertEqual(tk.crc32c(data[cut:], tk.crc32c(data[:cut])), want, cut)

    def test_more_than_a_chunk(self) -> None:
        rng = np.random.default_rng(5)
        data = rng.integers(0, 256, tk._CRC_LANES * 300 + 77, dtype=np.uint8).tobytes()
        with mock.patch.object(tk, "_CRC_CHUNK", tk._CRC_LANES * 128):
            self.assertEqual(tk.crc32c(data), crc32c_bitwise(data))

    def test_arrays_of_other_types_are_their_bytes(self) -> None:
        values = np.arange(1000, dtype="<u4")
        self.assertEqual(tk.crc32c(values), crc32c_bitwise(values.tobytes()))
        self.assertEqual(tk.crc32c(values[::2]), crc32c_bitwise(values[::2].tobytes()))


class TestDecoders(unittest.TestCase):
    def test_the_values_of_the_small_types(self) -> None:
        same_bits(self, tk.E2M1, np.array([e2m1_value(c) for c in range(16)], dtype=np.float32))
        self.assertEqual(tk.E2M1.tolist(), [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
        self.assertTrue(np.signbit(tk.E2M1[8]))
        same_bits(self, tk.E8M0[:255], np.array([e8m0_value(e) for e in range(255)], dtype=np.float32))
        self.assertEqual((tk.E8M0[0].view(np.uint32), tk.E8M0[127], tk.E8M0[254]), (0x00400000, 1.0, 2.0**127))
        self.assertTrue(np.isnan(tk.E8M0[255]))
        codes = [c for c in range(256) if c & 0x7F != 0x7F]
        same_bits(self, tk.E4M3[codes], np.array([e4m3_value(c) for c in codes], dtype=np.float32))
        self.assertEqual((tk.E4M3[0x7E], tk.E4M3[0x01], tk.E4M3[0x38], tk.E4M3[0xB8]), (448.0, 2.0**-9, 1.0, -1.0))
        self.assertTrue(np.isnan(tk.E4M3[0x7F]) and np.isnan(tk.E4M3[0xFF]))

    def test_int4_tiles(self) -> None:
        rng = np.random.default_rng(1)
        for n, k in ((16, 32), (48, 96), (32, 64), (16 * 70, 32)):  # the last: more tiles than are decoded at a time
            codes, zero = rng.integers(0, 16, (n, k)), rng.integers(0, 16, (n, k // 32))
            scales = (rng.uniform(1e-4, 2.0, (n, k // 32)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
            raw = np.frombuffer(pack_int4(codes, zero, scales), np.uint8)
            self.assertEqual((len(raw), tk.int4_stride(k)), (n // 16 * ceil128(k // 32 * 296), ceil128(k // 32 * 296)))
            same_bits(self, tk.decode_int4(raw, n, k), int4_values(codes, zero, scales))

    def test_an_int4_code_is_where_the_format_puts_it(self) -> None:
        """One code that is not zero, at each place of a tile in turn."""
        n, k = 16, 64
        for row, col in ((0, 0), (0, 1), (1, 0), (8, 0), (0, 8), (15, 31), (7, 33), (9, 48), (15, 63)):
            codes = np.zeros((n, k), dtype=np.int64)
            codes[row, col] = 5
            scales = np.full((n, 2), 0x3F80, np.uint16)  # 1.0
            got = tk.decode_int4(np.frombuffer(pack_int4(codes, np.zeros((n, 2), np.int64), scales), np.uint8), n, k)
            self.assertEqual(np.argwhere(got).tolist(), [[row, col]])
            self.assertEqual(got[row, col], 5.0)
        # And the documented place of the first word: lane 0 holds rows 0 and 8, columns 0, 1, 8 and 9
        codes = np.zeros((n, k), dtype=np.int64)
        for e, (row, col) in enumerate(((0, 0), (0, 1), (8, 0), (8, 1), (0, 8), (0, 9), (8, 8), (8, 9))):
            codes[row, col] = e + 1
        raw = pack_int4(codes, np.zeros((n, 2), np.int64), np.full((n, 2), 0x3F80, np.uint16))
        self.assertEqual(struct.unpack_from("<I", raw, 0)[0], 0x87654321)

    def test_mxfp8_tiles(self) -> None:
        rng = np.random.default_rng(2)
        for n, k in ((16, 32), (32, 96), (16 * 66, 32)):
            codes = rng.integers(0, 256, (n, k))
            codes[codes & 0x7F == 0x7F] = 0x80  # no NaN: minus zero in its place
            scales = rng.integers(90, 150, (n, k // 32))
            raw = np.frombuffer(pack_mxfp8(codes, scales), np.uint8)
            self.assertEqual(len(raw), n // 16 * tk.mxfp8_stride(k))
            same_bits(self, tk.decode_mxfp8(raw, n, k), mxfp8_values(codes, scales))

    def test_mxfp4_matrices(self) -> None:
        rng = np.random.default_rng(3)
        for rows, cols in ((1, 32), (5, 64), (128, 64), (64, 128)):
            codes, scales = rng.integers(0, 16, (rows, cols)), rng.integers(0, 255, (rows, cols // 32))
            packed = np.frombuffer(pack_mxfp4_matrix(codes, scales), np.uint8)
            got = tk.decode_mxfp4(packed[: rows * cols // 2], packed[rows * cols // 2 :], rows, cols)
            same_bits(self, got, mxfp4_values(codes, scales))
        # Every code with the scale of one: the sixteen values, the even element from the low nibble
        codes = np.arange(32).reshape(1, 32) % 16
        packed = np.frombuffer(pack_mxfp4_matrix(codes, np.array([[127]])), np.uint8)
        self.assertEqual(packed[:2].tolist(), [0x10, 0x32])
        self.assertEqual(tk.decode_mxfp4(packed[:16], packed[16:], 1, 32)[0, :16].tolist(), tk.E2M1.tolist())

    def test_the_record_of_an_expert(self) -> None:
        self.assertEqual(tk.mxfp4_record(4096, 768), ((0, 1572864, 1671168, 3244032), 3342336))  # WEIGHT_FORMAT 6.6
        self.assertEqual(tk.mxfp4_record(128, 64), ((0, 4096, 4352, 8448), 8704))


class TestRead(_WithArtifact):
    def test_the_trunk_of_an_artifact_bit_for_bit(self) -> None:
        log: List[str] = []
        got = tk.read_trunk(self.write(), ARCH, log=log.append)
        self.assert_the_trunk(got)
        self.assertEqual((got.embed_bits.dtype, got.lm_head.dtype, got.head_ids.dtype, got.router_bias.dtype, got.expert_w1.dtype), (np.uint16, np.float32, np.int64, np.float32, np.float32))
        self.assertEqual((got.expert_w1.shape, got.expert_w2.shape), ((8, 128, 64), (8, 64, 128)))
        self.assertEqual(
            got.source,
            {
                "embed": "embed.tok (RAW_BF16 [96, 64])",
                "head_ids": "mtp.shortlist_ids (RAW_U32 [32])",
                "lm_head": "mtp.draft_head (INT4G32_T16 [32, 64])",
                "router_bias": "mtp.moe.router_biases (RAW_F32 [8])",
                "experts": "mtp.moe.experts (MXFP4 [8, 128, 64])",
            },
        )
        self.assertEqual(len(log), 4)
        self.assertTrue(all(line.startswith("[trunk] ") for line in log))

    def test_the_tensors_are_those_of_the_mtp_layer_and_not_of_a_block(self) -> None:
        got = tk.read_trunk(self.write(), ARCH)
        self.assertFalse((got.router_bias == 9.0).any())
        other = np.frombuffer(self.d.other_experts, np.uint8)[: 128 * 64 // 2]
        self.assertFalse(np.array_equal(got.expert_w1[0].view(np.uint8), tk.decode_mxfp4(other, np.full(128 * 2, 127, np.uint8), 128, 64).view(np.uint8)))

    def test_without_a_draft_head_the_whole_head_is_the_head(self) -> None:
        got = tk.read_trunk(self.write(mtp__draft_head=None, mtp__shortlist_ids=None), ARCH)
        self.assert_the_trunk(got, head="full")
        self.assertEqual(got.source["lm_head"], "head.int4 (INT4G32_T16 [96, 64])")
        self.assertNotIn("head_ids", got.source)

    def test_a_head_in_bf16_or_mxfp8(self) -> None:
        d = ARCH.d_model
        bits = (np.random.default_rng(8).standard_normal((ROWS, d)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        raw = Tensor("mtp.draft_head", 0x72, MTP, 1, (ROWS, d), bits.astype("<u2").tobytes(), 18, stride=2 * d)
        got = tk.read_trunk(self.write(mtp__draft_head=raw), ARCH)
        same_bits(self, got.lm_head, (bits.astype(np.uint32) << 16).view(np.float32))
        self.assert_the_trunk(got, head="other")

        rng = np.random.default_rng(9)
        codes, scales = rng.integers(0, 0x7F, (ROWS, d)), rng.integers(100, 130, (ROWS, d // 32))
        fp8 = Tensor("mtp.draft_head", 0x72, MTP, 17, (ROWS, d), pack_mxfp8(codes, scales), 18, group=32, tile_rows=16, stride=ceil128(d // 32 * 528))
        got = tk.read_trunk(self.write(mtp__draft_head=fp8), ARCH)
        same_bits(self, got.lm_head, mxfp8_values(codes, scales))
        self.assertEqual(got.source["lm_head"], "mtp.draft_head (MXFP8_T16 [32, 64])")

    def test_sections_two_megabytes_apart_as_a_converter_writes_them(self) -> None:
        raw = build_splug(list(self.d.tensors().values()), align_section=1 << 21)
        self.assertGreater(len(raw), 5 << 21)
        self.assert_the_trunk(tk.read_trunk(self.write(raw), ARCH))

    def test_the_container_is_read_as_the_format_says(self) -> None:
        art = tk.Splug(self.write())
        self.assertEqual((art.arch_id, art.recipe_id, art.file_bytes), (0x80000001, 2, self.path.stat().st_size))
        self.assertEqual([t.name for t in art.tensors], list(self.d.tensors()))
        head = art.get(tk.ROLE_MTP_DRAFT_HEAD, MTP)
        self.assertEqual((head.shape, head.format_name, head.group, head.tile_rows, head.stride_bytes, head.offset % 4096), ((32, 64), "INT4G32_T16", 32, 16, 640, 0))
        self.assertEqual(head.crc32c, crc32c_bitwise(pack_int4(*self.d.head)))
        self.assertIsNone(art.find(tk.ROLE_MTP_DRAFT_HEAD))
        self.assertIsNone(art.find(0x7777, MTP))


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestHooks(_WithArtifact):
    def test_the_hooks_hold_the_values_of_the_artifact(self) -> None:
        hooks = tk.load_trunk_hooks(self.write(), ARCH)
        hooks.check(ARCH)
        self.assertEqual((hooks.embed.dtype, hooks.lm_head.dtype, hooks.router_bias.dtype, hooks.expert_w1.dtype, hooks.expert_w2.dtype, hooks.head_ids.dtype), (torch.bfloat16, torch.float32, torch.float32, torch.float32, torch.float32, torch.int64))
        same_bits(self, hooks.embed.view(torch.int16).numpy().view(np.uint16), self.d.embed_bits)
        same_bits(self, hooks.embed.float().numpy(), (self.d.embed_bits.astype(np.uint32) << 16).view(np.float32))
        same_bits(self, hooks.lm_head.numpy(), self.d.want_head)
        same_bits(self, hooks.router_bias.numpy(), self.d.bias)
        same_bits(self, hooks.expert_w1.numpy(), self.d.want_w1)
        same_bits(self, hooks.expert_w2.numpy(), self.d.want_w2)
        self.assertEqual(hooks.head_ids.tolist(), self.d.head_ids.tolist())
        self.assertFalse(any(t.requires_grad for t in (hooks.embed, hooks.lm_head, hooks.router_bias, hooks.expert_w1, hooks.expert_w2)))
        # A token of the shortlist finds its row, and one that is not there does not
        rows, held = hooks.rows_of(torch.tensor([int(self.d.head_ids[5]), int(np.setdiff1d(np.arange(ARCH.vocab), self.d.head_ids)[0])]))
        self.assertEqual((int(rows[0]), held.tolist()), (5, [True, False]))

    def test_a_head_of_the_whole_vocabulary_has_no_ids(self) -> None:
        hooks = tk.load_trunk_hooks(self.write(mtp__draft_head=None, mtp__shortlist_ids=None), ARCH)
        self.assertIsNone(hooks.head_ids)
        same_bits(self, hooks.lm_head.numpy(), self.d.want_full)

    def shards(self, hooks: Any, folder: str, seed: int) -> None:
        """Sequences whose teacher is the head of these hooks on their readouts."""
        rng = np.random.default_rng(seed)
        writer = ShardWriter(d_model=ARCH.d_model, top_k=4, taps=ARCH.taps)
        for _ in range(4):
            taps = torch.from_numpy(rng.standard_normal((10, 3, ARCH.d_model)).astype(np.float32)).to(torch.bfloat16)
            logits = taps[:, 2].float() @ hooks.lm_head.T
            best = logits.topk(4, dim=-1)
            writer.add_sequence(rng.integers(0, ARCH.vocab, 10), taps.float().numpy(), hooks.head_ids[best.indices].numpy(), best.values.numpy())
        writer.write(self.dir / folder / "shard_000000.e3hs")

    def run_main(self, *args: str) -> int:
        out, err = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                return train_hass.main(["--arch", "tiny", "--device", "cpu", "--output-dir", str(self.dir / "out"), "--k-steps", "2", "--batch-size", "2", "--grad-accum", "1", "--epochs", "1", "--save-every", "0", *args])
        except SystemExit as exc:
            return int(exc.code or 0)
        finally:
            self.stdout, self.stderr = out.getvalue(), err.getvalue()

    def test_a_run_from_the_command_line_trains_against_the_trunk_of_the_artifact(self) -> None:
        hooks = tk.load_trunk_hooks(self.write(), ARCH)
        self.shards(hooks, "train", 1)
        with mock.patch.object(train_hass, "train", side_effect=train_hass.train) as train:
            self.assertEqual(self.run_main("--train-dir", str(self.dir / "train"), "--trunk", str(self.path)), 0, self.stderr)
        given = train.call_args.kwargs["hooks"]
        same_bits(self, given.lm_head.numpy(), self.d.want_head)
        same_bits(self, given.expert_w2.numpy(), self.d.want_w2)
        self.assertIn("[trunk] lm_head: mtp.draft_head (INT4G32_T16 [32, 64])", self.stdout)
        self.assertIn("Exported drafter overlay", self.stdout)
        self.assertTrue((self.dir / "out" / "eagle3_hass_final.safetensors").exists())

    def test_shards_of_another_trunk_are_refused_with_the_trunk_of_the_artifact(self) -> None:
        other = tk.load_trunk_hooks(self.write(), ARCH)
        other.lm_head = other.lm_head.flip(0)  # the rows of another head
        self.shards(other, "train", 2)
        with self.assertRaisesRegex(ValueError, "the head of the hooks makes another logit of the readout than the teacher's best"):
            self.run_main("--train-dir", str(self.dir / "train"), "--trunk", str(self.path))

    def test_an_artifact_that_is_none_ends_the_run_before_it_begins(self) -> None:
        self.shards(tk.load_trunk_hooks(self.write(), ARCH), "train", 3)
        raw = bytearray(self.path.read_bytes())
        art = tk.Splug(self.path)
        raw[art.get(tk.ROLE_MOE_EXPERTS, MTP).offset + 100] ^= 0x10
        self.path.write_bytes(bytes(raw))
        with mock.patch.object(train_hass, "train") as train:
            self.assertEqual(self.run_main("--train-dir", str(self.dir / "train"), "--trunk", str(self.path)), 2)
            self.assertIn("--trunk: ", self.stderr)
            self.assertIn("mtp.moe.experts: its bytes have the CRC32C", self.stderr)
            self.assertEqual(self.run_main("--train-dir", str(self.dir / "train"), "--trunk", str(self.dir / "missing.splug")), 2)
            self.assertIn("--trunk: ", self.stderr)
            train.assert_not_called()
            # Unchecked, the damaged tensor is read: the flag is for an artifact that `sparkplug convert --verify` has checked
            self.assertEqual(self.run_main("--train-dir", str(self.dir / "train"), "--trunk", str(self.path), "--trunk-unchecked"), 0)
            train.assert_called_once()

    def test_an_artifact_of_another_architecture_is_refused(self) -> None:
        self.write()
        with mock.patch.object(train_hass, "train") as train:
            self.assertEqual(self.run_main("--synthetic-steps", "1", "--trunk", str(self.path), "--arch", "nemochonk"), 2)
            self.assertIn("embed.tok: [96, 64] in RAW_BF16, and the architecture has", self.stderr)
            self.assertEqual(self.run_main("--synthetic-steps", "1", "--trunk-unchecked"), 2)
            self.assertIn("--trunk-unchecked says how to read --trunk, and there is none", self.stderr)
            train.assert_not_called()


class TestRefusals(_WithArtifact):
    def test_a_file_that_is_no_artifact(self) -> None:
        raw = bytearray(self.write().read_bytes())

        def with_header(offset: int, fmt: str, value: int, seal: bool = True) -> bytes:
            changed = bytearray(raw)
            struct.pack_into(fmt, changed, offset, value)
            return reseal(changed) if seal else bytes(changed)

        (footer_at,) = struct.unpack_from("<Q", raw, 216)
        no_end = bytearray(raw)
        no_end[footer_at : footer_at + 8] = b"SPLUGENX"
        footer_bit = bytearray(raw)
        footer_bit[footer_at + 9] ^= 1
        other_digest = bytearray(raw)
        other_digest[footer_at + 30] ^= 1
        reserved = bytearray(raw)
        reserved[230] = 1
        for name, damaged, want in (
            ("empty", b"", "0 bytes are no artifact"),
            ("a page", bytes(raw[:4096]), "4096 bytes are no artifact"),
            ("another file", b"E3HS" + bytes(raw[4:]), "it is no .splug file"),
            ("another byte order", with_header(20, "<I", 0x04030201), "endian tag 0x04030201"),
            ("another version", with_header(8, "<I", 2), ".splug version 2, and this reads version 1"),
            ("other records", with_header(76, "<I", 136), "records of 256, 64 and 136 bytes"),
            ("a bit of the header", with_header(41, "<B", 7, seal=False), "the header does not have its CRC32C: it is damaged"),
            ("reserved bytes", reseal(reserved), "reserved bytes of the header are not zero"),
            ("cut off", bytes(raw[:-4096]), f"{len(raw) - 4096} bytes, and its header says {len(raw)}: it is cut off"),
            ("cut off by a byte", bytes(raw[:-1]), "it is cut off, or something follows it"),
            ("something behind it", bytes(raw) + b"\x00", "it is cut off, or something follows it"),
            ("an alignment", with_header(116, "<I", 4000), "alignment constants that are not powers of two"),
            ("no footer", bytes(no_end), "the footer does not begin with SPLUGEND"),
            ("a bit of the footer", bytes(footer_bit), "the footer does not have its CRC32C"),
            ("a footer of another header", bytes(other_digest), "the footer is not that of this header"),
            ("a footer beyond the file", with_header(216, "<Q", len(raw)), "a footer at byte"),
            ("a footer anywhere", with_header(216, "<Q", footer_at + 8), "a footer at byte"),
            ("a payload in the first page", with_header(96, "<Q", 0), "a payload at byte 0"),
            ("a payload behind the footer", with_header(96, "<Q", footer_at + 4096), "a payload at byte"),
            ("a tensor table beyond the index", with_header(72, "<I", 10**6), "the tensor table lies outside the index"),
            ("a string table before the index", with_header(80, "<Q", 0), "the string table lies outside the index"),
            ("a section table beyond the index", with_header(56, "<I", 10**6), "the section table lies outside the index"),
        ):
            with self.subTest(name):
                self.refused(want, raw=damaged)

    def test_a_table_that_is_damaged(self) -> None:
        raw = bytearray(self.write().read_bytes())
        (table_at,) = struct.unpack_from("<Q", raw, 64)
        first, second = table_at, table_at + 128  # blk.1.moe.router_biases and head.int4

        def with_desc(at: int, fmt: str, value: int) -> bytes:
            changed = bytearray(raw)
            struct.pack_into(fmt, changed, at, value)
            return bytes(changed)

        (second_offset,) = struct.unpack_from("<Q", raw, second + 16)
        for name, damaged, want in (
            ("a name beyond the strings", with_desc(second + 0, "<I", 10**6), "tensor 1 has its name outside the string table"),
            ("a name that does not end", with_desc(second + 4, "<H", 3), "tensor 1 has its name outside the string table"),
            ("a rank", with_desc(second + 14, "<H", 5), "head.int4: a rank of 5"),
            ("reserved bytes", with_desc(second + 120, "<B", 1), "head.int4: a rank of 2, or reserved bytes that are not zero"),
            ("an offset between pages", with_desc(second + 16, "<Q", second_offset + 8), "head.int4: at byte"),
            ("a section that is none", with_desc(second + 12, "<H", 99), "head.int4: at byte"),
            ("bytes beyond the section", with_desc(second + 24, "<Q", 10**7), "leave its section"),
            ("an offset in another section", with_desc(second + 16, "<Q", struct.unpack_from("<Q", raw, first + 16)[0]), "head.int4: bytes"),
        ):
            with self.subTest(name):
                self.refused(want, raw=damaged)
        strings_at = struct.unpack_from("<Q", raw, 80)[0]
        not_utf8 = bytearray(raw)
        not_utf8[strings_at] = 0xFF
        self.refused("tensor 0 has a name that is not UTF-8", raw=bytes(not_utf8))

    def test_tensors_in_another_order_than_the_file(self) -> None:
        raw = bytearray(self.write().read_bytes())
        (table_at,) = struct.unpack_from("<Q", raw, 64)
        a, b = bytes(raw[table_at + 256 : table_at + 384]), bytes(raw[table_at + 384 : table_at + 512])  # two of one section
        raw[table_at + 256 : table_at + 512] = b + a
        self.refused("overlaps the tensor before it, or the table is not in the order of the file", raw=bytes(raw))

    def test_a_damaged_tensor_is_found_by_its_checksum(self) -> None:
        art = tk.Splug(self.write())
        good = self.path.read_bytes()
        for role, layer, name in (
            (tk.ROLE_EMBED_TOK, tk.LAYER_GLOBAL, "embed.tok"),
            (tk.ROLE_MTP_DRAFT_HEAD, MTP, "mtp.draft_head"),
            (tk.ROLE_MTP_SHORTLIST_IDS, MTP, "mtp.shortlist_ids"),
            (tk.ROLE_MOE_ROUTER_BIAS, MTP, "mtp.moe.router_biases"),
            (tk.ROLE_MOE_EXPERTS, MTP, "mtp.moe.experts"),
        ):
            desc = art.get(role, layer)
            for at in (0, desc.bytes // 2, desc.bytes - 1):
                with self.subTest(name, at=at):
                    damaged = bytearray(good)
                    damaged[desc.offset + at] ^= 0x04
                    message = self.refused(f"{name}: its bytes have the CRC32C", raw=bytes(damaged))
                    self.assertIn(f"and not {desc.crc32c:#010x}: the tensor is damaged", message)
        # The tensors that a drafter does not read are not read
        other = art.get(tk.ROLE_MOE_EXPERTS, 1)
        damaged = bytearray(good)
        damaged[other.offset] ^= 1
        self.assert_the_trunk(tk.read_trunk(self.write(bytes(damaged)), ARCH))

    def test_unchecked_a_damaged_tensor_is_read(self) -> None:
        art = tk.Splug(self.write())
        damaged = bytearray(self.path.read_bytes())
        damaged[art.get(tk.ROLE_MOE_ROUTER_BIAS, MTP).offset + 4 * 3] ^= 0x01
        got = tk.read_trunk(self.write(bytes(damaged)), ARCH, verify=False)
        self.assertNotEqual(got.router_bias[3], self.d.bias[3])

    def test_what_a_drafter_needs_and_the_artifact_does_not_have(self) -> None:
        for change, want in (
            ({"embed__tok": None}, "no EMBED_TOK among the global tensors"),
            ({"mtp__moe__router_biases": None}, f"no MOE_ROUTER_BIAS at layer {MTP}"),
            ({"mtp__moe__experts": None}, f"no MOE_EXPERTS at layer {MTP}: this artifact is not one of a trunk with an MTP block of that layer"),
            ({"mtp__draft_head": None}, f"no MTP_DRAFT_HEAD at layer {MTP}, which mtp.shortlist_ids is nothing without"),
            ({"mtp__shortlist_ids": None}, f"no MTP_SHORTLIST_IDS at layer {MTP}, which mtp.draft_head is nothing without"),
            ({"mtp__draft_head": None, "mtp__shortlist_ids": None, "head__int4": None}, "no HEAD_INT4 among the global tensors"),
        ):
            with self.subTest(want):
                self.refused(want, **change)
        # An artifact of a trunk with another number of layers has its MTP block elsewhere
        self.refused("no MOE_ROUTER_BIAS at layer 7", arch=dataclasses.replace(ARCH, n_layers=7))

    def test_tensors_that_are_not_what_the_architecture_has(self) -> None:
        t = self.d.tensors()
        d = ARCH.d_model
        for name, change, want in (
            ("embed of another shape", {"embed__tok": {"shape": (ARCH.vocab, d - 1)}}, "embed.tok: [96, 63] in RAW_BF16, and the architecture has 6144 values in RAW_BF16, [96, 64]"),
            ("embed in another format", {"embed__tok": {"format": 2}}, "embed.tok: [96, 64] in RAW_F32"),
            ("embed with fewer bytes", {"embed__tok": {"data": t["embed.tok"].data[:-4096]}}, "embed.tok: 8192 bytes, and [96, 64] in RAW_BF16 makes 12288"),
            ("a head of another width", {"mtp__draft_head": {"shape": (ROWS, d * 2)}}, "mtp.draft_head: [32, 128], and the architecture has [32, 64]"),
            ("a head of other rows than ids", {"mtp__draft_head": {"shape": (ROWS - 16, d)}}, "mtp.draft_head: [16, 64], and the architecture has [32, 64]"),
            ("a head in a format of experts", {"mtp__draft_head": {"format": 19}}, "mtp.draft_head: MXFP4 is not a format of a dense matrix"),
            ("a head in an unknown format", {"mtp__draft_head": {"format": 77}}, "mtp.draft_head: format 77 is not a format of a dense matrix"),
            ("a head in other tiles", {"mtp__draft_head": {"tile_rows": 8}}, "mtp.draft_head: [32, 64] in tiles of 8 rows, groups of 32 and 640 bytes, and INT4G32_T16 has 16, 32 and 640"),
            ("a head in other groups", {"mtp__draft_head": {"group": 64}}, "groups of 64"),
            ("a head of another stride", {"mtp__draft_head": {"stride": 768}}, "and 768 bytes, and INT4G32_T16 has 16, 32 and 640"),
            ("a head with fewer bytes", {"mtp__draft_head": {"data": t["mtp.draft_head"].data[:640]}}, "mtp.draft_head: 640 bytes, and [32, 64] in INT4G32_T16 makes 1280"),
            ("a head read as MXFP8", {"mtp__draft_head": {"format": 17}}, "and MXFP8_T16 has 16, 32 and 1152"),
            ("ids in another format", {"mtp__shortlist_ids": {"format": 2}}, "mtp.shortlist_ids: [32] in RAW_F32, and a shortlist is a list of tokens in RAW_U32"),
            ("ids of rank 2", {"mtp__shortlist_ids": {"shape": (ROWS, 1)}}, "mtp.shortlist_ids: [32, 1] in RAW_U32"),
            ("no ids", {"mtp__shortlist_ids": {"shape": (0,), "data": b""}}, "mtp.shortlist_ids: [0] in RAW_U32"),
            ("more ids than bytes", {"mtp__shortlist_ids": {"shape": (ROWS + 1,)}}, "mtp.shortlist_ids: 128 bytes, and [33] in RAW_U32 makes 132"),
            ("biases in BF16", {"mtp__moe__router_biases": {"format": 1}}, "mtp.moe.router_biases: [8] in RAW_BF16, and the architecture has 8 values in RAW_F32"),
            ("biases of other experts", {"mtp__moe__router_biases": {"shape": (4,)}}, "mtp.moe.router_biases: [4] in RAW_F32"),
            ("experts of another shape", {"mtp__moe__experts": {"shape": (8, 64, 128)}}, "mtp.moe.experts: [8, 64, 128], and the architecture has [8, 128, 64]"),
            ("experts in S2", {"mtp__moe__experts": {"format": 22}}, "mtp.moe.experts: MXFP4_S2 experts are not read here"),
            ("experts in another format", {"mtp__moe__experts": {"format": 18}}, "mtp.moe.experts: format 18 experts, and a drafter's are MXFP4"),
            ("experts of another record", {"mtp__moe__experts": {"stride": 8192}}, "mtp.moe.experts: records of 8192 bytes for [128, 64], and MXFP4 has 8704"),
            ("fewer experts than the shape says", {"mtp__moe__experts": {"data": t["mtp.moe.experts"].data[: 8704 * 7]}}, "mtp.moe.experts: 60928 bytes, and 8 records of 8704 are 69632"),
        ):
            with self.subTest(name):
                self.refused(want, **change)
        self.refused("and the architecture has 6208 values", arch=dataclasses.replace(ARCH, vocab=97))
        self.refused("and the architecture has [8, 128, 96]", arch=dataclasses.replace(ARCH, k_lat=96))
        self.refused("and the architecture has 16 values in RAW_F32", arch=dataclasses.replace(ARCH, experts=16))

    def test_a_shortlist_that_is_none(self) -> None:
        ids = self.d.head_ids
        for name, listed, want in (
            ("an id twice", np.concatenate([ids[:5], ids[4:-1]]), "mtp.shortlist_ids: the ids are not strictly increasing tokens below 96"),
            ("out of order", np.concatenate([ids[1:2], ids[0:1], ids[2:]]), "the ids are not strictly increasing"),
            ("beyond the vocabulary", np.concatenate([ids[:-1], [ARCH.vocab]]), "the ids are not strictly increasing tokens below 96"),
        ):
            with self.subTest(name):
                self.refused(want, mtp__shortlist_ids={"data": listed.astype("<u4").tobytes()})

    def test_two_tensors_of_a_role_in_a_layer(self) -> None:
        t = self.d.tensors()
        second = dataclasses.replace(t["mtp.moe.router_biases"], name="mtp.moe.router_biases.again")
        tensors = list(t.values())
        tensors.insert(3, second)
        self.refused(f"mtp.moe.router_biases.again: a second MOE_ROUTER_BIAS in layer {MTP}, after mtp.moe.router_biases", raw=build_splug(tensors))

    def test_values_that_are_no_numbers(self) -> None:
        t = self.d.tensors()
        bits = np.array(self.d.embed_bits)
        bits[50, 7] = 0x7F80
        self.refused("embed.tok: a value of the embedding is a NaN or an infinity", embed__tok={"data": bits.astype("<u2").tobytes()})
        bias = np.array(self.d.bias)
        bias[5] = np.nan
        self.refused("mtp.moe.router_biases: a value of the router_bias is a NaN or an infinity", mtp__moe__router_biases={"data": bias.astype("<f4").tobytes()})
        codes, zero, scales = (np.array(a) for a in self.d.head)
        scales[9, 1] = 0x7F80
        codes[9, 40], zero[9, 1] = 9, 0
        self.refused("mtp.draft_head: a value of the lm_head is a NaN or an infinity", mtp__draft_head={"data": pack_int4(codes, zero, scales)})
        record = bytearray(t["mtp.moe.experts"].data)
        record[8704 * 2 + 4096 + 3] = 255  # a scale of W1 of expert 2
        self.refused("mtp.moe.experts: a value of expert 2 is a NaN or an infinity: a scale of 255", mtp__moe__experts={"data": bytes(record)})
        # The largest scale, 2^127, has a value with the codes up to 1.5 and none with those from 2
        record = bytearray(t["mtp.moe.experts"].data)
        at = 8704 * 5
        record[at : at + 16] = b"\x3b" * 16  # row 0, group 0 of W1 of expert 5: 1.5 and -1.5
        record[at + 4096] = 254
        got = tk.read_trunk(self.write(mtp__moe__experts={"data": bytes(record)}), ARCH)
        self.assertEqual(got.expert_w1[5, 0, :4].tolist(), [-1.5 * 2.0**127, 1.5 * 2.0**127, -1.5 * 2.0**127, 1.5 * 2.0**127])
        record[at + 7] = 0x34  # 2 * 2^127
        self.refused("mtp.moe.experts: a value of expert 5 is a NaN or an infinity", mtp__moe__experts={"data": bytes(record)})

    def test_a_changed_byte_is_an_error_or_changes_nothing_that_is_read(self) -> None:
        """Anywhere in the file: the loader refuses it, or returns the values that it returns of the whole file."""
        good = self.write().read_bytes()
        rng = np.random.default_rng(21)
        (payload_at,) = struct.unpack_from("<Q", good, 96)
        used = [at for at in range(len(good)) if good[at]]  # not the padding, which is most of the file
        refused = same = 0
        for at in [*rng.choice(used, 150, replace=False).tolist(), *rng.integers(0, payload_at, 50).tolist()]:
            damaged = bytearray(good)
            damaged[at] ^= 1 << int(rng.integers(0, 8))
            self.path.write_bytes(bytes(damaged))
            try:
                got = tk.read_trunk(self.path, ARCH)
            except tk.SplugError:
                refused += 1
                continue
            self.assert_the_trunk(got)
            same += 1
        self.assertGreater(refused, 50)  # a byte of the header, of a table, or of a tensor that a drafter reads
        self.assertGreater(same, 0)  # a byte of a tensor of another block or of the whole head, which are not read, or of padding


class TestGolden(unittest.TestCase):
    """Against the engine's loader, on the artifact of the engine's own fixture."""

    @unittest.skipUnless(os.environ.get("E3_GOLDEN_SPLUG"), "E3_GOLDEN_SPLUG does not name the artifact that golden_trunk.rs writes")
    def test_the_loader_reads_what_the_engine_reads(self) -> None:
        path = Path(os.environ["E3_GOLDEN_SPLUG"])
        self.assertEqual((path.stat().st_size, fnv(path.read_bytes())), GOLDEN_FILE)
        arch = dataclasses.replace(Eagle3Arch.tiny(), vocab=512, shortlist=256)  # sparkplug_eagle3::fixture::tiny()
        got = tk.read_trunk(path, arch)
        values = {
            "embed": (got.embed_bits.astype(np.uint32) << 16).view(np.float32),
            "lm_head": got.lm_head,
            "head_ids": got.head_ids.astype("<u4"),
            "router_bias": got.router_bias,
            "expert_w1": got.expert_w1,
            "expert_w2": got.expert_w2,
        }
        for name, (count, digest) in GOLDEN.items():
            with self.subTest(name):
                self.assertEqual((values[name].size, f"{fnv(np.ascontiguousarray(values[name]).tobytes()):016x}"), (count, f"{digest:016x}"))


if __name__ == "__main__":
    unittest.main()
