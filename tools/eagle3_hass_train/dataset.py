"""Binary/mmap shard format for HASS 3-tap EAGLE-3 on-policy trajectories.

Shard layout (.e3hs, little-endian):
  Header (64 bytes):
    magic        : 4s   = b"E3HS"
    version      : u32  = 1, or 2 for a shard with prompt_lens
    d_model      : u32  (e.g. 3072)
    top_k        : u32  (e.g. 64)
    n_taps       : u32  (3 for {2, 20, 39})
    num_seqs     : u64
    total_tokens : u64
    tap0_layer   : u32  (2)
    tap1_layer   : u32  (20)
    tap2_layer   : u32  (39)
    reserved     : 16s  (zeros)
  Arrays (contiguous, immediately following header):
    seq_offsets        : int64  [num_seqs + 1]
    prompt_lens        : int64  [num_seqs]        (version 2 only)
                         how many tokens at the start of each sequence the trunk was given: the first that it wrote
                         itself is tokens[prompt_len]. A shard of version 1 does not say, and a reader takes 0
    tokens             : int32  [total_tokens]
                         tokens[i] is what the trunk read at row i, not what it answered. The teacher's logits of row i
                         are for the token after it, tokens[i + 1], as in the SPK3TAPS files of
                         crates/sparkplug-eagle3/src/export.rs
    taps_bf16          : uint16 [total_tokens, n_taps, d_model]
                         taps[:, 0] = unit_rms_bf16(xa_3)   (layer 2 output)
                         taps[:, 1] = unit_rms_bf16(xa_21)  (layer 20 output)
                         taps[:, 2] = fin                   (layer 39 readout, verbatim)
    teacher_topk_ids   : int32  [total_tokens, top_k]
                         best first: the trainer takes [:, 0] for the token that the trunk would say
    teacher_topk_logits: float16[total_tokens, top_k]
                         -inf stands for a token that the trunk cannot say, as in the SPK3TAPS files

A reader takes a shard for corrupt whose size is not what the header says, or whose offsets do not cut the tokens into
sequences of one token or more.
"""

from __future__ import annotations

import operator
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from files import atomic_write
from model import bf16_u16_to_f32, f32_to_bf16_u16

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


LONG_SEQUENCES = ("error", "truncate", "skip")  # what becomes of a sequence of more than max_seq_len tokens
SHARD_MAGIC = b"E3HS"
SHARD_VERSION = 1
SHARD_VERSION_PROMPTS = 2  # with prompt_lens
HEADER_STRUCT = struct.Struct("<4sIIIIQQIII16s")
assert HEADER_STRUCT.size == 64


@dataclass(frozen=True)
class ShardHeader:
    d_model: int
    top_k: int
    n_taps: int
    num_seqs: int
    total_tokens: int
    taps: Tuple[int, int, int] = (2, 20, 39)
    version: int = SHARD_VERSION

    @property
    def file_bytes(self) -> int:
        per_token = 4 + 2 * self.n_taps * self.d_model + 6 * self.top_k
        per_seq = 16 if self.version == SHARD_VERSION_PROMPTS else 8
        return HEADER_STRUCT.size + 8 + per_seq * self.num_seqs + self.total_tokens * per_token


def _token_ids(name: str, ids: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """A copy as int32, once no value would change on the way."""
    ids = np.asarray(ids)
    if ids.shape != shape:
        raise ValueError(f"{name} shape {ids.shape} != {shape}")
    if ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() > np.iinfo(np.int32).max:
        raise ValueError(f"{name} must be token ids: integers from 0 to 2**31 - 1")
    return np.array(ids, dtype=np.int32)


class ShardWriter:
    """Buffers on-policy sequences and writes one contiguous .e3hs mmap shard.

    With a prompt_len for its sequences the shard is of version 2, and without one of version 1, byte for byte the
    file that this wrote before there were prompt lengths.
    """

    def __init__(
        self,
        d_model: int,
        top_k: int = 64,
        n_taps: int = 3,
        taps: Tuple[int, int, int] = (2, 20, 39),
    ) -> None:
        self.d_model = int(d_model)
        self.top_k = int(top_k)
        self.n_taps = int(n_taps)
        self.taps = tuple(int(t) for t in taps)
        if min(self.d_model, self.top_k, self.n_taps) < 1 or len(self.taps) != 3 or min(self.taps) < 0:
            raise ValueError(f"no shard has d_model={d_model}, top_k={top_k}, n_taps={n_taps}, taps={taps}")
        self._tokens: List[np.ndarray] = []
        self._taps_u16: List[np.ndarray] = []
        self._topk_ids: List[np.ndarray] = []
        self._topk_logits: List[np.ndarray] = []
        self._prompt_lens: List[int] = []  # as many as there are sequences, or none
        self._offsets: List[int] = [0]

    def add_sequence(
        self,
        tokens: np.ndarray,
        taps: np.ndarray,
        teacher_topk_ids: np.ndarray,
        teacher_topk_logits: np.ndarray,
        prompt_len: Optional[int] = None,
    ) -> None:
        """Append one trajectory of length L. The writer keeps copies, so that the caller can fill its arrays again.

        taps may be uint16 (raw BF16 bit patterns) or floating point (rounded to BF16). prompt_len is how many of the
        tokens the trunk was given, 0 to L: all sequences of a shard have one, or none has.
        """
        length = np.shape(tokens)[0] if np.ndim(tokens) == 1 else 0
        if length == 0:
            raise ValueError(f"tokens must be 1D non-empty, got {np.shape(tokens)}")
        if prompt_len is not None:
            try:
                prompt_len = operator.index(prompt_len)
            except TypeError:
                raise ValueError(f"prompt_len must be a whole number of tokens, not {prompt_len!r}") from None
            if not 0 <= prompt_len <= length:
                raise ValueError(f"prompt_len is {prompt_len}, and the sequence has {length} tokens")
        if self._tokens and (prompt_len is None) != (not self._prompt_lens):
            raise ValueError("a shard has the prompt_len of every sequence or of none: its readers go by its version")
        tok = _token_ids("tokens", tokens, (length,))
        ids = _token_ids("teacher_topk_ids", teacher_topk_ids, (length, self.top_k))

        taps = np.asarray(taps)
        if taps.shape != (length, self.n_taps, self.d_model):
            raise ValueError(f"taps shape {taps.shape} != {(length, self.n_taps, self.d_model)}")
        if taps.dtype != np.uint16 and taps.dtype.kind != "f":
            raise ValueError(f"taps must be uint16 bit patterns or floating point, not {taps.dtype}")
        taps_u16 = np.array(taps) if taps.dtype == np.uint16 else f32_to_bf16_u16(taps)
        if ((taps_u16 & 0x7F80) == 0x7F80).any():
            raise ValueError("taps that are not finite in BF16")

        logits = np.asarray(teacher_topk_logits)
        if logits.shape != (length, self.top_k):
            raise ValueError(f"teacher_topk_logits shape {logits.shape} != {(length, self.top_k)}")
        with np.errstate(over="ignore"):
            logits = np.array(logits, dtype=np.float16)
        if not (logits < np.inf).all():
            raise ValueError("teacher_topk_logits that are not numbers, or beyond float16")

        self._tokens.append(tok)
        self._taps_u16.append(taps_u16)
        self._topk_ids.append(ids)
        self._topk_logits.append(logits)
        if prompt_len is not None:
            self._prompt_lens.append(prompt_len)
        self._offsets.append(self._offsets[-1] + length)

    def write(self, path: Union[str, Path]) -> Path:
        num_seqs = len(self._tokens)
        total_tokens = self._offsets[-1]
        if num_seqs == 0 or total_tokens == 0:
            raise ValueError("Cannot write an empty shard")

        out = Path(path)
        hdr = HEADER_STRUCT.pack(
            SHARD_MAGIC,
            SHARD_VERSION_PROMPTS if self._prompt_lens else SHARD_VERSION,
            self.d_model,
            self.top_k,
            self.n_taps,
            num_seqs,
            total_tokens,
            self.taps[0],
            self.taps[1],
            self.taps[2],
            b"\x00" * 16,
        )
        with atomic_write(out) as f:
            f.write(hdr)
            f.write(np.asarray(self._offsets, dtype="<i8"))
            f.write(np.asarray(self._prompt_lens, dtype="<i8"))  # nothing in version 1
            for dtype, parts in (
                ("<i4", self._tokens),
                ("<u2", self._taps_u16),
                ("<i4", self._topk_ids),
                ("<f2", self._topk_logits),
            ):
                for part in parts:
                    f.write(np.ascontiguousarray(part, dtype=dtype))
        return out


def write_shard_in_blocks(
    path: Union[str, Path],
    d_model: int,
    top_k: int,
    taps: Tuple[int, int, int],
    lengths: Sequence[int],
    prompt_lens: Optional[Sequence[int]],
    tokens: Iterable[np.ndarray],
    taps_u16: Iterable[np.ndarray],
    teacher_topk_ids: Iterable[np.ndarray],
    teacher_topk_logits: Iterable[np.ndarray],
) -> Path:
    """Writes one .e3hs shard whose rows come in blocks, so that no more than a block of them is in memory.

    `lengths` are the tokens of each sequence, and `prompt_lens` how many of them were given to the trunk, or None for a
    shard of version 1. The four iterables are read one after the other, as the file has its arrays: each gives blocks of
    rows, of any sizes, that together are the rows of all sequences in order. Tokens and ids are integers, taps BF16 bit
    patterns in uint16, logits float16. The values are held to what ShardWriter holds them to, and the file takes the
    place of `path` only when all of it is written: an error leaves no trace of it.
    """
    lengths = [operator.index(n) for n in lengths]
    total = sum(lengths)
    if not lengths or min(lengths) < 1:
        raise ValueError("a shard has one sequence or more, each of one token or more")
    if min(d_model, top_k) < 1 or len(taps) != 3 or min(taps) < 0:
        raise ValueError(f"no shard has d_model={d_model}, top_k={top_k}, taps={taps}")
    if prompt_lens is not None:
        prompt_lens = [operator.index(p) for p in prompt_lens]
        if len(prompt_lens) != len(lengths) or any(not 0 <= p <= n for p, n in zip(prompt_lens, lengths)):
            raise ValueError("prompt_lens are one for each sequence, from 0 to its length")

    def ids(name: str, block: np.ndarray) -> np.ndarray:
        if block.dtype.kind not in "iu" or (block.size and (block.min() < 0 or block.max() > np.iinfo(np.int32).max)):
            raise ValueError(f"{name} must be token ids: integers from 0 to 2**31 - 1")
        return block.astype("<i4")

    def bits(name: str, block: np.ndarray) -> np.ndarray:
        if block.dtype != np.uint16:
            raise ValueError(f"{name} must be BF16 bit patterns in uint16, not {block.dtype}")
        if ((block & 0x7F80) == 0x7F80).any():
            raise ValueError(f"{name} that are not finite in BF16")
        return block.astype("<u2")

    def logits(name: str, block: np.ndarray) -> np.ndarray:
        if block.dtype != np.float16:
            raise ValueError(f"{name} must be float16, not {block.dtype}")
        if not (block < np.inf).all():
            raise ValueError(f"{name} that are not numbers, or beyond float16")
        return block.astype("<f2")

    version = SHARD_VERSION if prompt_lens is None else SHARD_VERSION_PROMPTS
    out = Path(path)
    with atomic_write(out) as f:
        f.write(HEADER_STRUCT.pack(SHARD_MAGIC, version, d_model, top_k, 3, len(lengths), total, *taps, b"\x00" * 16))
        f.write(np.concatenate([[0], np.cumsum(lengths)]).astype("<i8"))
        f.write(np.asarray(prompt_lens or [], dtype="<i8"))
        for name, blocks, row, checked in (
            ("tokens", tokens, (), ids),
            ("taps", taps_u16, (3, d_model), bits),
            ("teacher_topk_ids", teacher_topk_ids, (top_k,), ids),
            ("teacher_topk_logits", teacher_topk_logits, (top_k,), logits),
        ):
            rows = 0
            for block in blocks:
                block = np.asarray(block)
                if block.shape[1:] != row:
                    raise ValueError(f"a block of {name} has the shape {block.shape}, and a row of them {row}")
                f.write(checked(name, block))
                rows += len(block)
            if rows != total:
                raise ValueError(f"{rows} rows of {name} for sequences of {total} tokens")
    return out


class MmapShard:
    """Read-only memory-mapped view over a single .e3hs shard. One map, and so one open file, serves all its arrays."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        with self.path.open("rb") as f:
            raw_hdr = f.read(HEADER_STRUCT.size)
        if len(raw_hdr) != HEADER_STRUCT.size:
            raise ValueError(f"Truncated shard header: {self.path}")
        (
            magic,
            version,
            d_model,
            top_k,
            n_taps,
            num_seqs,
            total_tokens,
            t0,
            t1,
            t2,
            reserved,
        ) = HEADER_STRUCT.unpack(raw_hdr)
        if magic != SHARD_MAGIC:
            raise ValueError(f"Invalid shard magic {magic!r} in {self.path}")
        if version not in (SHARD_VERSION, SHARD_VERSION_PROMPTS):
            raise ValueError(f"Unsupported shard version {version} in {self.path}")

        self.header = ShardHeader(
            d_model=d_model,
            top_k=top_k,
            n_taps=n_taps,
            num_seqs=num_seqs,
            total_tokens=total_tokens,
            taps=(t0, t1, t2),
            version=version,
        )
        self.knows_prompts = version == SHARD_VERSION_PROMPTS

        if reserved.strip(b"\x00") or min(d_model, top_k, n_taps, num_seqs) < 1 or total_tokens < num_seqs:
            raise ValueError(f"Corrupt shard header in {self.path}: {self.header}")
        size = self.path.stat().st_size
        if size != self.header.file_bytes:
            raise ValueError(f"Truncated or corrupt shard {self.path}: {size} bytes, not {self.header.file_bytes}")

        self._map: Optional[np.memmap] = np.memmap(self.path, dtype=np.uint8, mode="r")
        self._at = HEADER_STRUCT.size
        # In memory, since every sequence is found through them
        self.seq_offsets = np.array(self._array("<i8", (num_seqs + 1,)))
        self.prompt_lens = np.array(self._array("<i8", (num_seqs,))) if self.knows_prompts else np.zeros(num_seqs, dtype=np.int64)
        self.tokens = self._array("<i4", (total_tokens,))
        self.taps_u16 = self._array("<u2", (total_tokens, n_taps, d_model))
        self.teacher_topk_ids = self._array("<i4", (total_tokens, top_k))
        self.teacher_topk_logits = self._array("<f2", (total_tokens, top_k))

        starts, ends = self.seq_offsets[:-1], self.seq_offsets[1:]
        if starts[0] != 0 or ends[-1] != total_tokens or not (starts < ends).all():
            self.close()
            raise ValueError(f"Corrupt sequence offsets in {self.path}")
        if self.prompt_lens.min() < 0 or (self.prompt_lens > ends - starts).any():
            self.close()
            raise ValueError(f"Corrupt prompt lengths in {self.path}: a sequence has no more of a prompt than it has tokens")

    def _array(self, dtype: str, shape: Tuple[int, ...]) -> np.ndarray:
        """The next array of the file."""
        assert self._map is not None
        start, self._at = self._at, self._at + int(np.dtype(dtype).itemsize) * int(np.prod(shape, dtype=object))
        return self._map[start : self._at].view(dtype).reshape(shape)

    def close(self) -> None:
        """Lets go of the file. Sequences that were read before are copies, and stay."""
        self._map = self.tokens = self.taps_u16 = self.teacher_topk_ids = self.teacher_topk_logits = None

    def __enter__(self) -> "MmapShard":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __reduce__(self) -> Tuple[object, ...]:
        """A worker process opens the file itself. A map would be sent to it byte by byte."""
        return MmapShard, (self.path,)

    def __len__(self) -> int:
        return self.header.num_seqs

    def check_teacher(self, vocab: int) -> None:
        """Raises a ValueError for a token outside the vocabulary, a row that does not have its best token first, or a
        teacher that is a row early or late.

        A run would not show the last one. It would look good: a teacher that is late is for the token that the drafter reads.
        """
        for name in ("tokens", "teacher_topk_ids"):
            ids = getattr(self, name)
            if ids.min() < 0 or ids.max() >= vocab:
                raise ValueError(f"{self.path}: {name} go from {ids.min()} to {ids.max()}, and there are {vocab} tokens")
        if not (self.teacher_topk_logits[:, :1] >= self.teacher_topk_logits).all():
            raise ValueError(f"{self.path}: rows of teacher_topk_logits do not have their best token first")
        # The trunk wrote much of the text, so its best token is often the next one. Chance puts no other a fifth ahead of that.
        best = np.array(self.teacher_topk_ids[:-2, 0])
        own, following, after = (int(np.count_nonzero(self.tokens[i : i + len(best)] == best)) for i in range(3))
        if max(own, after) > following + len(best) // 5:
            raise ValueError(
                f"{self.path}: of {len(best)} rows, the teacher's best token is the row's own in {own}, the next one in {following} "
                f"and the one after that in {after}. Tokens and teacher are a row apart: the teacher of row i is for token i + 1"
            )

    def get_sequence(self, idx: int, max_len: Optional[int] = None) -> Dict[str, np.ndarray]:
        if self._map is None:
            raise ValueError(f"{self.path} is closed")
        idx = operator.index(idx)
        if not 0 <= idx < len(self):
            raise IndexError(f"sequence {idx} of {len(self)} in {self.path}")
        if max_len is not None and max_len < 1:
            raise ValueError(f"max_len must be at least 1, not {max_len}")
        start = int(self.seq_offsets[idx])
        end = int(self.seq_offsets[idx + 1])
        if max_len is not None and (end - start) > max_len:
            end = start + max_len
        return {
            "prompt_len": min(int(self.prompt_lens[idx]), end - start),  # of the tokens that are read
            "tokens": np.array(self.tokens[start:end], dtype=np.int64, copy=True),
            "taps_u16": np.array(self.taps_u16[start:end], dtype=np.uint16, copy=True),
            "teacher_topk_ids": np.array(self.teacher_topk_ids[start:end], dtype=np.int64, copy=True),
            "teacher_topk_logits": np.array(self.teacher_topk_logits[start:end], dtype=np.float32, copy=True),
        }


class MmapShardDataset:
    """Multi-shard trajectory dataset compatible with PyTorch DataLoader and pure NumPy.

    A sequence of more than max_seq_len tokens is an error unless `long_sequences` says what to do with it: "truncate"
    reads its first max_seq_len tokens, and "skip" none of it. Either way `long` and `tokens_left_out` count what that
    took: most of a long sequence is what the trunk wrote, and its end is all of it that a cut leaves out.
    """

    def __init__(
        self,
        shard_paths: Sequence[Union[str, Path]],
        max_seq_len: int = 1024,
        min_seq_len: int = 8,
        return_torch: bool = False,
        long_sequences: str = "error",
    ) -> None:
        if max_seq_len < 1:
            raise ValueError(f"max_seq_len must be at least 1, not {max_seq_len}")
        if long_sequences not in LONG_SEQUENCES:
            raise ValueError(f"long_sequences must be one of {', '.join(LONG_SEQUENCES)}, not {long_sequences!r}")
        self.shards: List[MmapShard] = [MmapShard(p) for p in shard_paths]
        if not self.shards:
            raise ValueError("No shard files provided")
        first = self.shards[0].header
        self.d_model = first.d_model
        self.top_k = first.top_k
        self.n_taps = first.n_taps
        self.taps = first.taps
        self.knows_prompts = self.shards[0].knows_prompts  # where the prompt of each sequence ends
        self.max_seq_len = int(max_seq_len)
        self.min_seq_len = int(min_seq_len)
        self.return_torch = bool(return_torch)

        self.long_sequences = long_sequences

        self._index: List[Tuple[int, int]] = []
        self.longest = 0  # tokens of the longest sequence, as it is read
        self.tokens = 0  # of all sequences, as they are read
        self.long = 0  # sequences of more than max_seq_len tokens, among those of min_seq_len or more
        self.tokens_left_out = 0  # of them: what a cut or a skip takes
        longest_there_is = 0
        for s_idx, shard in enumerate(self.shards):
            h = shard.header
            # Not one with prompt lengths beside one without: the rows of its prompts would count, and those of the other not.
            if (h.d_model, h.top_k, h.n_taps, h.taps, h.version) != (self.d_model, self.top_k, self.n_taps, self.taps, first.version):
                raise ValueError(f"Shard header mismatch in {shard.path}: {h}, and the first shard has {first}")
            lengths = np.diff(shard.seq_offsets)
            read = lengths >= self.min_seq_len
            long = read & (lengths > self.max_seq_len)
            self.long += int(long.sum())
            longest_there_is = max(longest_there_is, int(lengths[read].max(initial=0)))
            if long_sequences == "skip":
                self.tokens_left_out += int(lengths[long].sum())
                read &= ~long
            else:
                self.tokens_left_out += int((lengths[long] - self.max_seq_len).sum())
            as_read = np.minimum(lengths[read], self.max_seq_len)
            self._index += [(s_idx, seq_i) for seq_i in np.flatnonzero(read).tolist()]
            self.tokens += int(as_read.sum())
            self.longest = max(self.longest, int(as_read.max(initial=0)))
        if self.long and long_sequences == "error":
            self.close()
            raise ValueError(
                f"{self.long} of {len(self._index)} sequences are longer than max_seq_len={self.max_seq_len}, the longest of "
                f"{longest_there_is} tokens. A larger max_seq_len reads them whole. long_sequences='truncate' reads the first "
                f"{self.max_seq_len} tokens of each and leaves out {self.tokens_left_out} tokens, and 'skip' reads none of them"
            )

    @classmethod
    def from_dir(
        cls,
        shard_dir: Union[str, Path],
        pattern: str = "*.e3hs",
        **kwargs: object,
    ) -> "MmapShardDataset":
        paths = sorted(Path(shard_dir).glob(pattern))
        if not paths:
            raise ValueError(f"No shard files provided: there is no {pattern} in {shard_dir}")
        return cls(paths, **kwargs)  # type: ignore[arg-type]

    def check_teacher(self, vocab: int) -> None:
        """MmapShard.check_teacher for every shard. It reads all of the ids and logits, and none of the taps."""
        for shard in self.shards:
            shard.check_teacher(vocab)

    def chains(self, ahead: int, from_prompts: bool = False) -> int:
        """How many rows have a row `ahead` rows behind them in their sequence, as it is read: the chains that a pass
        `ahead - 1` is held against.

        Without from_prompts only the rows from which the engine drafts count: the last of a prompt, and all that follow.
        """
        total = 0
        for s_idx in sorted({s for s, _ in self._index}):
            shard = self.shards[s_idx]
            seqs = np.array([seq_i for s, seq_i in self._index if s == s_idx])
            lengths = np.minimum(np.diff(shard.seq_offsets)[seqs], self.max_seq_len)
            first = np.zeros_like(lengths) if from_prompts else np.maximum(np.minimum(shard.prompt_lens[seqs], lengths) - 1, 0)
            total += int(np.maximum(lengths - ahead - first, 0).sum())
        return total

    def close(self) -> None:
        for shard in self.shards:
            shard.close()

    def __enter__(self) -> "MmapShardDataset":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        s_idx, seq_i = self._index[idx]
        item = self.shards[s_idx].get_sequence(seq_i, max_len=self.max_seq_len)
        if not self.return_torch:
            item["taps_f32"] = bf16_u16_to_f32(item["taps_u16"])
            return item

        if not HAS_TORCH:
            raise ImportError("PyTorch is required when return_torch=True")
        taps_bf16 = torch.from_numpy(item["taps_u16"].view(np.int16)).view(torch.bfloat16)
        return {
            "prompt_len": torch.tensor(item["prompt_len"]),
            "tokens": torch.from_numpy(item["tokens"]),
            "taps": taps_bf16,
            "teacher_topk_ids": torch.from_numpy(item["teacher_topk_ids"]),
            "teacher_topk_logits": torch.from_numpy(item["teacher_topk_logits"]),
        }


def collate_trajectories_torch(batch: Sequence[Dict[str, "torch.Tensor"]]) -> Dict[str, "torch.Tensor"]:
    """Right-pad variable-length trajectories in a batch to max length with attention mask.

    prompt_len is 0 for a trajectory that does not say where its prompt ends.
    """
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for collate_trajectories_torch")
    bsz = len(batch)
    max_t = max(int(x["tokens"].shape[0]) for x in batch)
    n_taps, d_model = batch[0]["taps"].shape[1], batch[0]["taps"].shape[2]
    top_k = batch[0]["teacher_topk_ids"].shape[1]

    tokens = torch.zeros(bsz, max_t, dtype=torch.long)
    taps = torch.zeros(bsz, max_t, n_taps, d_model, dtype=torch.bfloat16)
    topk_ids = torch.zeros(bsz, max_t, top_k, dtype=torch.long)
    topk_logits = torch.zeros(bsz, max_t, top_k, dtype=torch.float32)
    mask = torch.zeros(bsz, max_t, dtype=torch.bool)

    for i, item in enumerate(batch):
        t = int(item["tokens"].shape[0])
        tokens[i, :t] = item["tokens"]
        taps[i, :t] = item["taps"]
        topk_ids[i, :t] = item["teacher_topk_ids"]
        topk_logits[i, :t] = item["teacher_topk_logits"]
        mask[i, :t] = True

    return {
        "tokens": tokens,
        "taps": taps,
        "teacher_topk_ids": topk_ids,
        "teacher_topk_logits": topk_logits,
        "mask": mask,
        "prompt_len": torch.tensor([int(item.get("prompt_len", 0)) for item in batch], dtype=torch.long),
    }
