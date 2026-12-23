"""FrozenTrunkHooks from a `.splug` artifact: what the drafter reads of the trunk, as the engine loads it.

The engine's drafter (crates/sparkplug-eagle3/src/splug.rs::load) takes four things of the trunk from the artifact that
it runs, and so does this, from the same tensors (docs/WEIGHT_FORMAT.md 3, 4.1 and 6):

  embed        EMBED_TOK (role 0x0001, global), RAW_BF16 [vocab, d]
  lm_head      MTP_DRAFT_HEAD (0x0072) with MTP_SHORTLIST_IDS (0x0073, RAW_U32, strictly increasing), both at the MTP
               layer, the number after the last block's. Without the pair, the full HEAD_INT4 (0x0060, global). A head is
               RAW_BF16, INT4G32_T16 or MXFP8_T16. Half of the pair is refused, as the engine refuses it
  router_bias  MOE_ROUTER_BIAS (0x0051) at the MTP layer, RAW_F32 [experts]
  experts      MOE_EXPERTS (0x0057) at the MTP layer, MXFP4 [experts, n_mid, k_lat]: a record per expert of
               W1 codes | S1 | W2 codes | S2, two E2M1 codes to a byte with the even element in the low nibble, and an
               E8M0 scale for each 32 input columns of a row

The values are the engine's, bit for bit: a BF16 value widened to FP32, (code - zero point) * scale in FP32 for INT4,
e4m3(code) * 2^(scale - 127) for MXFP8, and e2m1(code) * 2^(scale - 127) for MXFP4. What the engine does with them is
not always what PyTorch does: it multiplies an INT4 or MXFP8 head group by group, the scale after the sum of 32
products, and the trainer multiplies the dense matrix. The logits differ in their last bits.

What is checked before a value is used: the header and the footer with their CRC32C, the size of the file, that the
tables and every tensor read lie where the header says they can, the shape, format and size of each tensor as the
engine checks them, the CRC32C of the bytes of each tensor read, and that no value is a NaN or an infinity. What is not:
the BLAKE3 digests of the index and the payload, which Python has no function for. `sparkplug convert --verify` checks
them. An MXFP4_S2 artifact is refused: its records are not read here.

The CRC32C is computed here with NumPy, over many stretches of the bytes at a time. It takes about as long as reading
the tensors, and `verify=False` leaves it out.
"""

from __future__ import annotations

import functools
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from model import HAS_TORCH, Eagle3Arch, FrozenTrunkHooks

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

MAGIC, MAGIC_END = b"SPLUG\r\n\x1a", b"SPLUGEND"
ENDIAN_TAG, VERSION_MAJOR = 0x01020304, 1
HEADER_BYTES, SECTION_ENTRY_BYTES, TENSOR_DESC_BYTES, FOOTER_BYTES, INDEX_START = 256, 64, 128, 64, 4096
LAYER_GLOBAL = 0xFFFF
ROLE_EMBED_TOK, ROLE_MOE_ROUTER_BIAS, ROLE_MOE_EXPERTS = 0x0001, 0x0051, 0x0057
ROLE_HEAD_INT4, ROLE_MTP_DRAFT_HEAD, ROLE_MTP_SHORTLIST_IDS = 0x0060, 0x0072, 0x0073
RAW_BF16, RAW_F32, RAW_U32, INT4G32_T16, MXFP8_T16, MXFP4, MXFP4_S2 = 1, 2, 3, 16, 17, 19, 22
FORMAT_NAMES = {1: "RAW_BF16", 2: "RAW_F32", 3: "RAW_U32", 16: "INT4G32_T16", 17: "MXFP8_T16", 19: "MXFP4", 22: "MXFP4_S2"}
ROLE_NAMES = {0x0001: "EMBED_TOK", 0x0051: "MOE_ROUTER_BIAS", 0x0057: "MOE_EXPERTS", 0x0060: "HEAD_INT4", 0x0072: "MTP_DRAFT_HEAD", 0x0073: "MTP_SHORTLIST_IDS"}
TILE_ROWS, GROUP, ALIGN_TILE = 16, 32, 128


class SplugError(ValueError):
    """What is wrong with a .splug file, or with what it holds for a drafter. The message begins with its path."""


# ---------------------------------------------------------------------------
# CRC32C (Castagnoli, reflected, initial value and final XOR 0xFFFFFFFF)
# ---------------------------------------------------------------------------


def _crc_table() -> np.ndarray:
    table = np.arange(256, dtype=np.uint32)
    for _ in range(8):
        table = np.where(table & 1, (table >> 1) ^ np.uint32(0x82F63B78), table >> 1).astype(np.uint32)
    return table


_CRC_TABLE = _crc_table()
_CRC_LANES = 4096  # stretches of the bytes that are read side by side
_CRC_CHUNK = 1 << 26  # bytes that are laid out in lanes at a time
_ZERO_BYTE = np.array([int(_CRC_TABLE[(1 << b) & 0xFF]) ^ ((1 << b) >> 8) for b in range(32)], dtype=np.uint32)  # what a zero byte makes of each bit of the register


def _apply(matrix: np.ndarray, states: np.ndarray) -> np.ndarray:
    """A linear map of the CRC register over GF(2), given by what it makes of each bit, for many registers at once."""
    out = np.zeros_like(states)
    for bit in range(32):
        out ^= np.where((states >> np.uint32(bit)) & np.uint32(1), matrix[bit], np.uint32(0)).astype(np.uint32)
    return out


@functools.lru_cache(maxsize=64)
def _zero_bytes(count: int) -> np.ndarray:
    """What `count` zero bytes make of each bit of the register."""
    result, power = (np.uint32(1) << np.arange(32, dtype=np.uint32)), _ZERO_BYTE
    while count:
        if count & 1:
            result = _apply(power, result)
        power = _apply(power, power)
        count >>= 1
    return result


def _crc_in_lanes(buf: np.ndarray, state: int) -> int:
    """The register after `buf`, whose length is a multiple of the number of lanes.

    Each lane reads its own stretch from a register of zeros, the first from the one so far. The register is linear in
    what it was and what it read: that of two stretches in a row is the first's, moved on by as many zero bytes as the
    second has, xor the second's.
    """
    length = len(buf) // _CRC_LANES
    columns = np.ascontiguousarray(buf.reshape(_CRC_LANES, length).T)
    states = np.zeros(_CRC_LANES, dtype=np.uint32)
    states[0] = state
    index = np.empty(_CRC_LANES, dtype=np.uint32)
    looked_up = np.empty(_CRC_LANES, dtype=np.uint32)
    for column in columns:
        np.bitwise_xor(states, column, out=index)
        index &= np.uint32(0xFF)
        np.take(_CRC_TABLE, index, out=looked_up)
        states >>= np.uint32(8)
        states ^= looked_up
    step = _zero_bytes(length)
    while len(states) > 1:
        states = _apply(step, states[0::2]) ^ states[1::2]
        step = _apply(step, step)
    return int(states[0])


def crc32c(data: Union[bytes, bytearray, memoryview, np.ndarray], crc: int = 0) -> int:
    """The CRC32C of bytes, or of what `crc` is the CRC32C of followed by them, as zlib.crc32 goes on from a value."""
    buf = np.frombuffer(data, dtype=np.uint8) if not isinstance(data, np.ndarray) else np.ascontiguousarray(data).view(np.uint8).reshape(-1)
    state = crc ^ 0xFFFFFFFF
    at = 0
    while len(buf) - at >= _CRC_LANES * 64:  # below that a lane is too short to be worth its setup
        size = min(len(buf) - at, _CRC_CHUNK) // _CRC_LANES * _CRC_LANES
        state = _crc_in_lanes(buf[at : at + size], state)
        at += size
    table = _CRC_TABLE.tolist()
    for byte in buf[at:].tolist():
        state = table[(state ^ byte) & 0xFF] ^ (state >> 8)
    return state ^ 0xFFFFFFFF


# ---------------------------------------------------------------------------
# The values of the small float types (crates/sparkplug-core/src/numerics.rs)
# ---------------------------------------------------------------------------


def _e8m0_values() -> np.ndarray:
    """2^(e - 127). That of 0 is subnormal, and 255 is a NaN."""
    bits = np.arange(256, dtype=np.uint32) << np.uint32(23)
    bits[0], bits[255] = 0x00400000, 0x7FC00000
    return bits.view(np.float32)


def _e4m3_values() -> np.ndarray:
    values = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign, e, m = (-1.0 if code & 0x80 else 1.0), (code >> 3) & 0xF, code & 7
        values[code] = np.nan if (e, m) == (15, 7) else sign * (m / 8.0 * 2.0**-6 if e == 0 else (1.0 + m / 8.0) * 2.0 ** (e - 7))
    return values


E8M0 = _e8m0_values()
E4M3 = _e4m3_values()
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)


def _lane_of_element() -> Tuple[np.ndarray, np.ndarray]:
    """For each row and column of a 16 x 16 sub-tile: the lane and the element of the lane that hold it (WEIGHT_FORMAT 6.2)."""
    lane, element = np.zeros((16, 16), dtype=np.intp), np.zeros((16, 16), dtype=np.intp)
    for l in range(32):
        for e in range(8):
            row, col = l // 4 + 8 * ((e // 2) % 2), 2 * (l % 4) + (e % 2) + 8 * (e // 4)
            lane[row, col], element[row, col] = l, e
    return lane, element


_LANE, _ELEMENT = _lane_of_element()


def _up(x: int, a: int) -> int:
    return -(-x // a) * a


def int4_stride(k: int) -> int:
    return _up((k // GROUP) * 296, ALIGN_TILE)


def mxfp8_stride(k: int) -> int:
    return _up((k // GROUP) * 528, ALIGN_TILE)


def _in_rows(q: np.ndarray) -> np.ndarray:
    """[tiles, groups, k-steps, 16 rows, 16 columns] -> [tiles * 16, k]."""
    tiles, groups = q.shape[:2]
    return q.transpose(0, 3, 1, 2, 4).reshape(tiles * 16, groups * 32)


def decode_int4(raw: np.ndarray, n: int, k: int) -> np.ndarray:
    """FP32 [n, k] of an INT4G32_T16 tensor: (code - zero point) * scale, as layouts.rs::int4_decode and GroupMatrix::dense."""
    g, stride = k // GROUP, int4_stride(k)
    tiles = np.ascontiguousarray(raw).view(np.uint8).reshape(n // TILE_ROWS, stride)
    out = np.empty((n, k), dtype=np.float32)
    nibbles = np.arange(8, dtype=np.uint32) * np.uint32(4)
    rows = np.arange(16, dtype=np.uint64) * np.uint64(4)
    for a in range(0, len(tiles), 64):
        part = tiles[a : a + 64]
        t = len(part)
        words = np.ascontiguousarray(part[:, : g * 256]).view("<u4").reshape(t, g, 2, 32)
        codes = ((words[..., None] >> nibbles) & np.uint32(0xF)).astype(np.float32)  # [t, g, s, lane, element]
        scale_bits = np.ascontiguousarray(part[:, g * 256 : g * 288]).view("<u2").reshape(t, g, 16)
        scale = (scale_bits.astype(np.uint32) << np.uint32(16)).view(np.float32)
        packed = np.ascontiguousarray(part[:, g * 288 : g * 296]).view("<u8").reshape(t, g)
        zero = ((packed[..., None] >> rows) & np.uint64(0xF)).astype(np.float32)  # [t, g, row]
        q = codes[:, :, :, _LANE, _ELEMENT] - zero[:, :, None, :, None]
        with np.errstate(over="ignore", invalid="ignore"):  # an infinity or a NaN is a value here, which read_trunk refuses
            out[a * 16 : (a + t) * 16] = _in_rows(q * scale[:, :, None, :, None])
    return out


def decode_mxfp8(raw: np.ndarray, n: int, k: int) -> np.ndarray:
    """FP32 [n, k] of an MXFP8_T16 tensor: e4m3(code) * 2^(scale - 127), as layouts.rs::mxfp8_decode and GroupMatrix::dense."""
    g, stride = k // GROUP, mxfp8_stride(k)
    tiles = np.ascontiguousarray(raw).view(np.uint8).reshape(n // TILE_ROWS, stride)
    out = np.empty((n, k), dtype=np.float32)
    for a in range(0, len(tiles), 64):
        part = tiles[a : a + 64]
        t = len(part)
        codes = E4M3[part[:, : g * 512].reshape(t, g, 2, 32, 8)]
        scale = E8M0[part[:, g * 512 : g * 528].reshape(t, g, 16)]
        with np.errstate(over="ignore", invalid="ignore"):
            out[a * 16 : (a + t) * 16] = _in_rows(codes[:, :, :, _LANE, _ELEMENT] * scale[:, :, None, :, None])
    return out


def decode_mxfp4(codes: np.ndarray, scales: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """FP32 [rows, cols] of packed E2M1 codes and E8M0 scales, as layouts.rs::mxfp4_matrix_decode."""
    codes = codes.reshape(rows, cols // 2)
    values = np.empty((rows, cols), dtype=np.float32)
    values[:, 0::2] = E2M1[codes & 0xF]
    values[:, 1::2] = E2M1[codes >> 4]
    scale = E8M0[scales.reshape(rows, cols // GROUP)]
    with np.errstate(over="ignore", invalid="ignore"):
        return (values.reshape(rows, cols // GROUP, GROUP) * scale[:, :, None]).reshape(rows, cols)


def mxfp4_record(n_mid: int, k_lat: int) -> Tuple[Tuple[int, int, int, int], int]:
    """Where W1 codes, S1, W2 codes and S2 begin in the record of an expert, and its size."""
    w1, s1, w2, s2 = n_mid * k_lat // 2, n_mid * (k_lat // GROUP), k_lat * n_mid // 2, k_lat * (n_mid // GROUP)
    return (0, w1, w1 + s1, w1 + s1 + w2), w1 + s1 + w2 + s2


# ---------------------------------------------------------------------------
# The container (docs/WEIGHT_FORMAT.md 3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TensorDesc:
    name: str
    role: int
    layer: int
    format: int
    section_index: int
    shape: Tuple[int, ...]
    offset: int
    bytes: int
    group: int
    tile_rows: int
    stride_bytes: int
    crc32c: int

    @property
    def format_name(self) -> str:
        return FORMAT_NAMES.get(self.format, f"format {self.format}")


class Splug:
    """The header and the tables of a .splug file, once they are what a whole artifact of version 1 has."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        with self.path.open("rb") as f:
            size = f.seek(0, 2)
            if size < INDEX_START + FOOTER_BYTES:
                raise self._refuse(f"{size} bytes are no artifact: the first page and a footer are more")
            f.seek(0)
            head = f.read(HEADER_BYTES)
            if head[:8] != MAGIC:
                raise self._refuse(f"begins with {head[:8]!r} and not with {MAGIC!r}: it is no .splug file")
            u32, u64 = (lambda at: struct.unpack_from("<I", head, at)[0]), (lambda at: struct.unpack_from("<Q", head, at)[0])
            if u32(20) != ENDIAN_TAG:
                raise self._refuse(f"endian tag {u32(20):#010x}, and a .splug file has {ENDIAN_TAG:#010x}")
            if u32(8) != VERSION_MAJOR:
                raise self._refuse(f".splug version {u32(8)}, and this reads version {VERSION_MAJOR}")
            if (u32(16), u32(60), u32(76)) != (HEADER_BYTES, SECTION_ENTRY_BYTES, TENSOR_DESC_BYTES):
                raise self._refuse(f"records of {u32(16)}, {u32(60)} and {u32(76)} bytes, and version 1 has {HEADER_BYTES}, {SECTION_ENTRY_BYTES} and {TENSOR_DESC_BYTES}")
            if crc32c(head[:252]) != u32(252):
                raise self._refuse("the header does not have its CRC32C: it is damaged")
            if any(head[224:252]):
                raise self._refuse("reserved bytes of the header are not zero")
            self.file_bytes, self.arch_id, self.recipe_id = u64(24), u32(40), u32(44)
            if self.file_bytes != size:
                raise self._refuse(f"{size} bytes, and its header says {self.file_bytes}: it is cut off, or something follows it")
            align_tile, align_tensor, align_section = u32(112), u32(116), u32(120)
            if any(a == 0 or a & (a - 1) for a in (align_tile, align_tensor, align_section)):
                raise self._refuse("alignment constants that are not powers of two")
            payload, footer_at = u64(96), u64(216)
            if footer_at % align_tensor or footer_at + FOOTER_BYTES > size:
                raise self._refuse(f"a footer at byte {footer_at} of {size}")
            f.seek(footer_at)
            footer = f.read(FOOTER_BYTES)
            if footer[:8] != MAGIC_END:
                raise self._refuse("the footer does not begin with SPLUGEND: the file was not written to its end")
            if crc32c(footer[:20]) != struct.unpack_from("<I", footer, 20)[0]:
                raise self._refuse("the footer does not have its CRC32C: it is damaged")
            if struct.unpack_from("<QI", footer, 8) != (self.file_bytes, u32(252)) or footer[24:56] != head[160:192]:
                raise self._refuse("the footer is not that of this header")
            if payload % align_section or not INDEX_START <= payload <= footer_at:
                raise self._refuse(f"a payload at byte {payload}")
            f.seek(INDEX_START)
            index = f.read(payload - INDEX_START)

        def region(offset: int, length: int, what: str) -> bytes:
            if offset < INDEX_START or offset + length > payload:
                raise self._refuse(f"the {what} lies outside the index, bytes {INDEX_START} to {payload}")
            return index[offset - INDEX_START : offset - INDEX_START + length]

        sections = region(u64(48), u32(56) * SECTION_ENTRY_BYTES, "section table")
        strings = region(u64(80), u64(88), "string table")
        table = region(u64(64), u32(72) * TENSOR_DESC_BYTES, "tensor table")
        section_ranges = [struct.unpack_from("<QQ", sections, at + 8) for at in range(0, len(sections), SECTION_ENTRY_BYTES)]
        self.tensors: List[TensorDesc] = []
        end_before = 0
        for at in range(0, len(table), TENSOR_DESC_BYTES):
            name_off, name_len, role, layer, fmt, section, rank, offset, size_, *shape = struct.unpack_from("<IHHHHHHQQ4I", table, at)
            group, tile_rows, stride = struct.unpack_from("<IIQ", table, at + 48)
            (crc,) = struct.unpack_from("<I", table, at + 104)
            if name_off + name_len >= len(strings) or strings[name_off + name_len] != 0:
                raise self._refuse(f"tensor {at // TENSOR_DESC_BYTES} has its name outside the string table")
            try:
                name = strings[name_off : name_off + name_len].decode("utf-8")
            except UnicodeDecodeError:
                raise self._refuse(f"tensor {at // TENSOR_DESC_BYTES} has a name that is not UTF-8") from None
            if rank > 4 or any(table[at + 112 : at + 128]):
                raise self._refuse(f"{name}: a rank of {rank}, or reserved bytes that are not zero")
            if offset % align_tensor or section >= len(section_ranges):
                raise self._refuse(f"{name}: at byte {offset}, which is not a multiple of {align_tensor}, or in a section that is none")
            start, length = section_ranges[section]
            if offset < start or offset + size_ > start + length or start + length > footer_at:
                raise self._refuse(f"{name}: bytes {offset} to {offset + size_} leave its section")
            if end_before > offset:
                raise self._refuse(f"{name}: overlaps the tensor before it, or the table is not in the order of the file")
            end_before = offset + size_
            self.tensors.append(TensorDesc(name, role, layer, fmt, section, tuple(shape[:rank]), offset, size_, group, tile_rows, stride, crc))

    def _refuse(self, what: str) -> SplugError:
        return SplugError(f"{self.path}: {what}")

    def find(self, role: int, layer: int = LAYER_GLOBAL) -> Optional[TensorDesc]:
        """The tensor of a role in a layer, if the artifact has one. Two of them are refused, as the engine refuses them."""
        found = [t for t in self.tensors if (t.role, t.layer) == (role, layer)]
        if len(found) > 1:
            raise self._refuse(f"{found[1].name}: a second {ROLE_NAMES.get(role, hex(role))} in layer {layer}, after {found[0].name}")
        return found[0] if found else None

    def get(self, role: int, layer: int = LAYER_GLOBAL) -> TensorDesc:
        found = self.find(role, layer)
        if found is None:
            where = "among the global tensors" if layer == LAYER_GLOBAL else f"at layer {layer}"
            raise self._refuse(f"no {ROLE_NAMES.get(role, hex(role))} {where}: this artifact is not one of a trunk with an MTP block of that layer")
        return found

    def read(self, desc: TensorDesc, expected: int, verify: bool = True) -> np.ndarray:
        """The bytes of a tensor, which have to be as many as its shape and format make them, and to have its CRC32C."""
        if desc.bytes != expected:
            raise self._refuse(f"{desc.name}: {desc.bytes} bytes, and {list(desc.shape)} in {desc.format_name} makes {expected}")
        raw = np.fromfile(self.path, dtype=np.uint8, count=desc.bytes, offset=desc.offset)
        if len(raw) != desc.bytes:
            raise self._refuse(f"{desc.name}: the file ends within it")
        if verify:
            self.check(desc, crc32c(raw))
        return raw

    def check(self, desc: TensorDesc, crc: int) -> None:
        if crc != desc.crc32c:
            raise self._refuse(f"{desc.name}: its bytes have the CRC32C {crc:#010x} and not {desc.crc32c:#010x}: the tensor is damaged")

    def matrix(self, desc: TensorDesc, n: int, k: int, verify: bool = True) -> np.ndarray:
        """FP32 [n, k] of a dense linear tensor, as splug.rs::matrix reads it."""
        if desc.shape != (n, k):
            raise self._refuse(f"{desc.name}: {list(desc.shape)}, and the architecture has [{n}, {k}]")
        if desc.format == RAW_BF16:
            bits = self.read(desc, n * k * 2, verify).view("<u2")
            return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(n, k)
        if desc.format not in (INT4G32_T16, MXFP8_T16):
            raise self._refuse(f"{desc.name}: {desc.format_name} is not a format of a dense matrix")
        stride, decode = (int4_stride(k), decode_int4) if desc.format == INT4G32_T16 else (mxfp8_stride(k), decode_mxfp8)
        if n % TILE_ROWS or k % GROUP or (desc.tile_rows, desc.group, desc.stride_bytes) != (TILE_ROWS, GROUP, stride):
            raise self._refuse(
                f"{desc.name}: [{n}, {k}] in tiles of {desc.tile_rows} rows, groups of {desc.group} and {desc.stride_bytes} bytes, "
                f"and {desc.format_name} has {TILE_ROWS}, {GROUP} and {stride}"
            )
        return decode(self.read(desc, n // TILE_ROWS * stride, verify), n, k)


# ---------------------------------------------------------------------------
# What a drafter reads of the trunk
# ---------------------------------------------------------------------------


@dataclass
class TrunkArrays:
    """The trunk's tensors as NumPy has them. `source` names the tensor of the artifact that each one is from."""

    embed_bits: np.ndarray  # uint16 [vocab, d]: BF16 bit patterns
    lm_head: np.ndarray  # float32 [rows, d]
    head_ids: Optional[np.ndarray]  # int64 [rows], or None for a head of the whole vocabulary
    router_bias: np.ndarray  # float32 [experts]
    expert_w1: np.ndarray  # float32 [experts, n_mid, k_lat]
    expert_w2: np.ndarray  # float32 [experts, k_lat, n_mid]
    source: Dict[str, str]


def read_trunk(path: Union[str, Path], arch: Eagle3Arch, verify: bool = True, log: Optional[Callable[[str], None]] = None) -> TrunkArrays:
    """Reads what a drafter of `arch` reads of the trunk in a .splug artifact. A SplugError where the engine would
    refuse the artifact for it, where a tensor is damaged, and where a value is not finite."""
    art = Splug(path)
    say = log or (lambda line: None)
    d, layer = arch.d_model, arch.n_layers
    source: Dict[str, str] = {}

    def finite(name: str, desc: TensorDesc, values: np.ndarray) -> np.ndarray:
        if not np.isfinite(values).all():
            raise art._refuse(f"{desc.name}: a value of the {name} is a NaN or an infinity")
        source[name] = f"{desc.name} ({desc.format_name} {list(desc.shape)})"
        say(f"[trunk] {name}: {source[name]}")
        return values

    embed = art.get(ROLE_EMBED_TOK)
    if embed.format != RAW_BF16 or int(np.prod(embed.shape, dtype=object)) != arch.vocab * d:
        raise art._refuse(f"{embed.name}: {list(embed.shape)} in {embed.format_name}, and the architecture has {arch.vocab * d} values in RAW_BF16, [{arch.vocab}, {d}]")
    embed_bits = art.read(embed, arch.vocab * d * 2, verify).view("<u2").reshape(arch.vocab, d)
    if ((embed_bits & 0x7F80) == 0x7F80).any():
        raise art._refuse(f"{embed.name}: a value of the embedding is a NaN or an infinity")
    source["embed"] = f"{embed.name} ({embed.format_name} {list(embed.shape)})"
    say(f"[trunk] embed: {source['embed']}")

    head, ids = art.find(ROLE_MTP_DRAFT_HEAD, layer), art.find(ROLE_MTP_SHORTLIST_IDS, layer)
    head_ids: Optional[np.ndarray] = None
    if head is None and ids is None:
        whole = art.get(ROLE_HEAD_INT4)
        lm_head = finite("lm_head", whole, art.matrix(whole, arch.vocab, d, verify))
    elif head is None or ids is None:
        there, lacking = (head, "MTP_SHORTLIST_IDS") if ids is None else (ids, "MTP_DRAFT_HEAD")
        raise art._refuse(f"no {lacking} at layer {layer}, which {there.name} is nothing without")  # type: ignore[union-attr]
    else:
        if ids.format != RAW_U32 or len(ids.shape) != 1 or ids.shape[0] == 0:
            raise art._refuse(f"{ids.name}: {list(ids.shape)} in {ids.format_name}, and a shortlist is a list of tokens in RAW_U32")
        listed = art.read(ids, 4 * ids.shape[0], verify).view("<u4").astype(np.int64)
        if (listed[1:] <= listed[:-1]).any() or listed[-1] >= arch.vocab:
            raise art._refuse(f"{ids.name}: the ids are not strictly increasing tokens below {arch.vocab}")
        head_ids = listed
        source["head_ids"] = f"{ids.name} ({ids.format_name} {list(ids.shape)})"
        lm_head = finite("lm_head", head, art.matrix(head, len(listed), d, verify))

    bias = art.get(ROLE_MOE_ROUTER_BIAS, layer)
    if bias.format != RAW_F32 or int(np.prod(bias.shape, dtype=object)) != arch.experts:
        raise art._refuse(f"{bias.name}: {list(bias.shape)} in {bias.format_name}, and the architecture has {arch.experts} values in RAW_F32")
    router_bias = finite("router_bias", bias, art.read(bias, 4 * arch.experts, verify).view("<f4").astype(np.float32))

    experts = art.get(ROLE_MOE_EXPERTS, layer)
    n_mid, k_lat = arch.n_mid, arch.k_lat
    if experts.shape != (arch.experts, n_mid, k_lat):
        raise art._refuse(f"{experts.name}: {list(experts.shape)}, and the architecture has [{arch.experts}, {n_mid}, {k_lat}]")
    if experts.format == MXFP4_S2:
        raise art._refuse(f"{experts.name}: MXFP4_S2 experts are not read here. The artifact that it was transcoded from has them in MXFP4, with the same values")
    if experts.format != MXFP4:
        raise art._refuse(f"{experts.name}: {experts.format_name} experts, and a drafter's are MXFP4")
    (_, s1, w2, s2), record = mxfp4_record(n_mid, k_lat)
    if n_mid % GROUP or k_lat % GROUP or experts.stride_bytes != record:
        raise art._refuse(f"{experts.name}: records of {experts.stride_bytes} bytes for [{n_mid}, {k_lat}], and MXFP4 has {record}")
    if experts.bytes != arch.experts * record:
        raise art._refuse(f"{experts.name}: {experts.bytes} bytes, and {arch.experts} records of {record} are {arch.experts * record}")
    expert_w1 = np.empty((arch.experts, n_mid, k_lat), dtype=np.float32)
    expert_w2 = np.empty((arch.experts, k_lat, n_mid), dtype=np.float32)
    crc = 0
    unreal: Optional[int] = None
    with art.path.open("rb") as f:  # an expert at a time: the records of a whole trunk are 1.7 GB, and their values 12.9 GB
        f.seek(experts.offset)
        for e in range(arch.experts):
            raw = np.frombuffer(f.read(record), dtype=np.uint8)
            if len(raw) != record:
                raise art._refuse(f"{experts.name}: the file ends within it")
            if verify:
                crc = crc32c(raw, crc)
            expert_w1[e] = decode_mxfp4(raw[:s1], raw[s1:w2], n_mid, k_lat)
            expert_w2[e] = decode_mxfp4(raw[w2:s2], raw[s2:], k_lat, n_mid)
            if unreal is None and not (np.isfinite(expert_w1[e]).all() and np.isfinite(expert_w2[e]).all()):
                unreal = e
                if not verify:
                    break
    if verify:
        art.check(experts, crc)  # before the values are judged: a damaged tensor is to be called that
    if unreal is not None:
        raise art._refuse(f"{experts.name}: a value of expert {unreal} is a NaN or an infinity: a scale of 255, or one that its code is too large for")
    source["experts"] = f"{experts.name} ({experts.format_name} {list(experts.shape)})"
    say(f"[trunk] experts: {source['experts']}")
    return TrunkArrays(embed_bits, lm_head, head_ids, router_bias, expert_w1, expert_w2, source)


def load_trunk_hooks(
    path: Union[str, Path],
    arch: Eagle3Arch,
    device: Union[str, "torch.device"] = "cpu",
    verify: bool = True,
    log: Optional[Callable[[str], None]] = None,
) -> FrozenTrunkHooks:
    """FrozenTrunkHooks of the trunk in a .splug artifact, on `device`: the embedding in BF16, as it is stored, and the
    head, the router biases and the experts in FP32."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for FrozenTrunkHooks. read_trunk gives the arrays without it")
    arrays = read_trunk(path, arch, verify, log)
    hooks = FrozenTrunkHooks(
        embed=torch.from_numpy(arrays.embed_bits.view(np.int16)).view(torch.bfloat16).to(device),
        lm_head=torch.from_numpy(arrays.lm_head).to(device),
        router_bias=torch.from_numpy(arrays.router_bias).to(device),
        expert_w1=torch.from_numpy(arrays.expert_w1).to(device),
        expert_w2=torch.from_numpy(arrays.expert_w2).to(device),
        head_ids=None if arrays.head_ids is None else torch.from_numpy(arrays.head_ids).to(device),
    )
    hooks.check(arch)
    return hooks
