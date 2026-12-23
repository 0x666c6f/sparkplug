"""Reader of the SPK3TAPS v1 shards that `sparkplug export-taps` writes (crates/sparkplug-eagle3/src/export.rs).

Layout (.spk3taps, little-endian, without padding):
  Header (48 bytes):
    magic        : 8s   = b"SPK3TAPS"
    version      : u16  = 1
    flags        : u16  bit 0: the taps are unit-RMS normed, all three of them. Bit 1: the logits are FP16, and BF16
                        otherwise. Every other bit is zero
    tap count    : u16  = 3
    layers       : 3 u16, strictly increasing trunk layers
    hidden_size  : u32  d
    top_k        : u32  K, from 1 to vocab_size
    vocab_size   : u32
    num_sequences: u64
    total_tokens : u64
  Then each sequence:
    length       : u32  L, at least 1
    token_ids    : u32  [L]
    taps         : u16  [L, 3, d]   BF16, finite
    top_k_ids    : u32  [L, K]      best first
    top_k_logits : u16  [L, K]      no NaN. -inf stands for a token that the trunk cannot say
  The logits of row i are for the token after token i.

A file is read through a memory map, a block of rows at a time, so a shard of any size takes little memory. What the
Rust reader refuses is refused here with the same checks, and each error names the file and says what is wrong with it:
a header that is none, a size that is not what the header makes it, lengths that do not add up, ids outside the
vocabulary, a NaN among the logits, a tap that is not finite. The format has no checksum, so a flipped bit in a tap or a
logit that leaves it a number cannot be seen.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from files import atomic_write

TAPS_MAGIC = b"SPK3TAPS"
TAPS_VERSION = 1
FLAG_UNIT_RMS = 1
FLAG_F16_LOGITS = 2
TAPS_HEADER = struct.Struct("<8sHHH3HIIIQQ")
assert TAPS_HEADER.size == 48
MAX_SEQUENCE = (1 << 32) - 1  # tokens: a length is a u32


class TapsError(ValueError):
    """What is wrong with a .spk3taps file. The message begins with its path."""


@dataclass(frozen=True)
class TapHeader:
    layers: Tuple[int, int, int]
    hidden_size: int
    top_k: int
    vocab_size: int
    unit_rms: bool
    f16_logits: bool
    num_sequences: int
    total_tokens: int

    @property
    def row_bytes(self) -> int:
        """Of one token: its id, three taps, K ids and K logits."""
        return 4 + 2 * 3 * self.hidden_size + 6 * self.top_k

    @property
    def file_bytes(self) -> int:
        return TAPS_HEADER.size + 4 * self.num_sequences + self.total_tokens * self.row_bytes

    def pack(self) -> bytes:
        flags = FLAG_UNIT_RMS * self.unit_rms | FLAG_F16_LOGITS * self.f16_logits
        return TAPS_HEADER.pack(
            TAPS_MAGIC, TAPS_VERSION, flags, 3, *self.layers, self.hidden_size, self.top_k, self.vocab_size, self.num_sequences, self.total_tokens
        )


def _counts_fit(sequences: int, tokens: int) -> bool:
    """Whether so many sequences can have so many tokens: each has one or more, and a length is a u32."""
    return sequences <= tokens <= sequences * MAX_SEQUENCE


def read_tap_header(raw: bytes, path: Union[str, Path]) -> TapHeader:
    """The header in the first 48 bytes of a file, or a TapsError that says why it is none."""
    if len(raw) < TAPS_HEADER.size:
        raise TapsError(f"{path}: {len(raw)} bytes are no SPK3TAPS header, which has {TAPS_HEADER.size}")
    magic, version, flags, n_taps, l0, l1, l2, d, k, vocab, sequences, tokens = TAPS_HEADER.unpack(raw[: TAPS_HEADER.size])
    if magic != TAPS_MAGIC:
        raise TapsError(f"{path}: begins with {magic!r} and not with {TAPS_MAGIC!r}: it is no SPK3TAPS file")
    if version != TAPS_VERSION:
        raise TapsError(f"{path}: SPK3TAPS version {version}, and this reads version {TAPS_VERSION}")
    if flags & ~(FLAG_UNIT_RMS | FLAG_F16_LOGITS):
        raise TapsError(f"{path}: flags {flags:#06x} have bits that version {TAPS_VERSION} does not know")
    if n_taps != 3:
        raise TapsError(f"{path}: {n_taps} taps, and SPK3TAPS version {TAPS_VERSION} has three")
    if not l0 < l1 < l2:
        raise TapsError(f"{path}: tap layers {(l0, l1, l2)} are not strictly increasing")
    if d == 0 or not 1 <= k <= vocab:
        raise TapsError(f"{path}: hidden size {d}, top_k {k} and a vocabulary of {vocab}: no trunk has these")
    if not _counts_fit(sequences, tokens):
        raise TapsError(f"{path}: {sequences} sequences cannot have {tokens} tokens")
    return TapHeader((l0, l1, l2), d, k, vocab, bool(flags & FLAG_UNIT_RMS), bool(flags & FLAG_F16_LOGITS), sequences, tokens)


@dataclass(frozen=True)
class TapSequence:
    """One sequence of a shard: views into its memory map, which are read when they are sliced.

    The views are as the file has them, unchecked. `tokens`, `taps_bits`, `teacher_ids` and `teacher_logits` give a block
    of rows once it is what the Rust reader takes, and raise a TapsError that names the row otherwise.
    """

    path: Path
    index: int  # in its shard
    header: TapHeader
    token_ids: np.ndarray  # u32 [L]
    taps: np.ndarray  # u16 [L, 3, d], BF16
    top_k_ids: np.ndarray  # u32 [L, K]
    top_k_logits: np.ndarray  # u16 [L, K], BF16 or FP16 as the header says

    def __len__(self) -> int:
        return int(self.token_ids.shape[0])

    def _refuse(self, row: int, what: str) -> TapsError:
        return TapsError(f"{self.path}: sequence {self.index}, row {row}: {what}")

    def _ids(self, name: str, ids: np.ndarray, start: int) -> np.ndarray:
        ids = np.array(ids)
        beyond = np.flatnonzero((ids >= self.header.vocab_size).reshape(len(ids), -1).any(axis=1))
        if len(beyond):
            worst = int(ids[beyond[0]].max())
            raise self._refuse(start + int(beyond[0]), f"{name} {worst} is outside the vocabulary of {self.header.vocab_size}")
        return ids

    def tokens(self, start: int, stop: int) -> np.ndarray:
        """u32 [rows]: what the trunk read at rows start..stop, all of them in the vocabulary."""
        return self._ids("token", self.token_ids[start:stop], start)

    def teacher_ids(self, start: int, stop: int) -> np.ndarray:
        """u32 [rows, K]: the trunk's best tokens after rows start..stop, all of them in the vocabulary."""
        return self._ids("teacher's token", self.top_k_ids[start:stop], start)

    def taps_bits(self, start: int, stop: int) -> np.ndarray:
        """u16 [rows, 3, d]: the BF16 taps of rows start..stop, all of them finite."""
        bits = np.array(self.taps[start:stop])
        odd = (bits & 0x7F80) == 0x7F80
        if odd.any():
            row, tap, at = (int(v) for v in np.argwhere(odd)[0])
            value = float((np.uint32(bits[row, tap, at]) << np.uint32(16)).view(np.float32))
            raise self._refuse(start + row, f"the tap of layer {self.header.layers[tap]} holds {value}, and taps are finite")
        return bits

    def teacher_logits(self, start: int, stop: int) -> np.ndarray:
        """float32 [rows, K]: the trunk's logits after rows start..stop, whatever the file has them in.

        None is a NaN, as the Rust reader has it. And each row is best first: the writer sorts them, so a row that is not
        was changed since.
        """
        bits = np.array(self.top_k_logits[start:stop])
        nan = np.flatnonzero(((bits & 0x7FFF) > (0x7C00 if self.header.f16_logits else 0x7F80)).any(axis=1))
        if len(nan):
            raise self._refuse(start + int(nan[0]), "a teacher logit is NaN")
        if self.header.f16_logits:
            logits = bits.view(np.float16).astype(np.float32)
        else:
            logits = (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)
        unsorted = np.flatnonzero((logits[:, 1:] > logits[:, :-1]).any(axis=1))
        if len(unsorted):
            raise self._refuse(start + int(unsorted[0]), "the teacher's logits are not best first")
        return logits

    def check(self, start: int = 0, stop: Optional[int] = None) -> None:
        """Raises a TapsError for the first of rows start..stop that is not what a writer leaves."""
        stop = len(self) if stop is None else stop
        self.tokens(start, stop)
        self.taps_bits(start, stop)
        self.teacher_ids(start, stop)
        self.teacher_logits(start, stop)


class TapShardReader:
    """A .spk3taps file, once its header, its size and the lengths of its sequences are what a whole shard has.

    That is checked when the reader is made, and takes four bytes of each sequence. The rows are mapped when the first
    sequence is asked for, and their values are checked by the TapSequence, block by block, as they are read. `close`
    lets go of the map: the lengths stay, and a sequence that is asked for later maps the file again.
    """

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self._map: Optional[np.memmap] = None
        self._starts: List[Tuple[int, int]] = []  # of each sequence: where its tokens begin, and how many it has
        with self.path.open("rb") as f:
            self.header = h = read_tap_header(f.read(TAPS_HEADER.size), self.path)
            self._size = self._whole(f.seek(0, 2))
            at, tokens_left = TAPS_HEADER.size, h.total_tokens
            for index in range(h.num_sequences):
                f.seek(at)
                (length,) = struct.unpack("<I", f.read(4))
                # As the Rust reader: a length that is none, or that leaves the other sequences too few or too many tokens.
                if length == 0 or length > tokens_left or not _counts_fit(h.num_sequences - index - 1, tokens_left - length):
                    raise TapsError(
                        f"{self.path}: sequence {index} at byte {at} has a length of {length}, with {tokens_left} tokens left "
                        f"for {h.num_sequences - index} sequences: the file is damaged"
                    )
                self._starts.append((at + 4, length))
                at += 4 + length * h.row_bytes
                tokens_left -= length
        assert at == self._size and tokens_left == 0  # what the counts make of a file of the right size

    def _whole(self, size: int) -> int:
        h = self.header
        if size != h.file_bytes:
            cut = "it is cut off" if size < h.file_bytes else "something follows its last sequence"
            raise TapsError(
                f"{self.path}: {size} bytes, and its header makes it {h.file_bytes} "
                f"({h.num_sequences} sequences, {h.total_tokens} tokens of {h.row_bytes} bytes each): {cut}, or the header is damaged"
            )
        return size

    def close(self) -> None:
        self._map = None

    def __enter__(self) -> "TapShardReader":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __len__(self) -> int:
        return self.header.num_sequences

    @property
    def lengths(self) -> List[int]:
        return [length for _, length in self._starts]

    def __getitem__(self, index: int) -> TapSequence:
        h = self.header
        at, length = self._starts[index]
        if self._map is None:
            self._whole(self.path.stat().st_size)  # as it was when its lengths were read
            self._map = np.memmap(self.path, dtype=np.uint8, mode="r")
        arrays = []
        for dtype, shape in (("<u4", (length,)), ("<u2", (length, 3, h.hidden_size)), ("<u4", (length, h.top_k)), ("<u2", (length, h.top_k))):
            end = at + int(np.dtype(dtype).itemsize) * int(np.prod(shape, dtype=object))
            arrays.append(self._map[at:end].view(dtype).reshape(shape))
            at = end
        return TapSequence(self.path, index, h, *arrays)

    def __iter__(self) -> Iterator[TapSequence]:
        return (self[i] for i in range(len(self)))


def write_tap_shard(path: Union[str, Path], header: TapHeader, sequences: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> Path:
    """Writes sequences as they are, each of them tokens, taps, ids and logits in the types of the file, under a header
    whose counts are theirs. Nothing is checked: this is for tests and for small files, and the engine writes the real ones.
    """
    header = replace(header, num_sequences=len(sequences), total_tokens=sum(len(seq[0]) for seq in sequences))
    with atomic_write(path) as f:
        f.write(header.pack())
        for tokens, taps, ids, logits in sequences:
            f.write(struct.pack("<I", len(tokens)))
            for dtype, part in (("<u4", tokens), ("<u2", taps), ("<u4", ids), ("<u2", logits)):
                f.write(np.ascontiguousarray(part, dtype=dtype))
    return Path(path)
