"""Binary/mmap shard format for HASS 3-tap EAGLE-3 on-policy trajectories.

Shard layout (.e3hs, little-endian):
  Header (64 bytes):
    magic        : 4s   = b"E3HS"
    version      : u32  = 1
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
    tokens             : int32  [total_tokens]
                         tokens[i] is what the trunk read at row i, not what it answered. The teacher's logits of row i
                         are for the token after it, tokens[i + 1], as in the SPK3TAPS files of
                         crates/sparkplug-eagle3/src/export.rs
    taps_bf16          : uint16 [total_tokens, n_taps, d_model]
                         taps[:, 0] = unit_rms_bf16(xa_3)   (layer 2 output)
                         taps[:, 1] = unit_rms_bf16(xa_21)  (layer 20 output)
                         taps[:, 2] = fin                   (layer 39 readout, verbatim)
    teacher_topk_ids   : int32  [total_tokens, top_k]
    teacher_topk_logits: float16[total_tokens, top_k]
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from model import bf16_u16_to_f32, f32_to_bf16_u16

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


SHARD_MAGIC = b"E3HS"
SHARD_VERSION = 1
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


class ShardWriter:
    """Buffers on-policy sequences and writes one contiguous .e3hs mmap shard."""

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
        self._tokens: List[np.ndarray] = []
        self._taps_u16: List[np.ndarray] = []
        self._topk_ids: List[np.ndarray] = []
        self._topk_logits: List[np.ndarray] = []
        self._offsets: List[int] = [0]

    def add_sequence(
        self,
        tokens: np.ndarray,
        taps: np.ndarray,
        teacher_topk_ids: np.ndarray,
        teacher_topk_logits: np.ndarray,
    ) -> None:
        """Append one trajectory of length L.

        taps may be uint16 (raw BF16 bit patterns) or float32 (rounded to BF16).
        """
        tok = np.ascontiguousarray(tokens, dtype=np.int32)
        if tok.ndim != 1 or tok.shape[0] == 0:
            raise ValueError(f"tokens must be 1D non-empty, got {tok.shape}")
        length = tok.shape[0]

        if taps.dtype == np.uint16:
            taps_u16 = np.ascontiguousarray(taps, dtype=np.uint16)
        else:
            taps_u16 = f32_to_bf16_u16(np.asarray(taps, dtype=np.float32))
        if taps_u16.shape != (length, self.n_taps, self.d_model):
            raise ValueError(f"taps shape {taps_u16.shape} != {(length, self.n_taps, self.d_model)}")

        ids = np.ascontiguousarray(teacher_topk_ids, dtype=np.int32)
        if ids.shape != (length, self.top_k):
            raise ValueError(f"teacher_topk_ids shape {ids.shape} != {(length, self.top_k)}")

        logits = np.ascontiguousarray(teacher_topk_logits, dtype=np.float16)
        if logits.shape != (length, self.top_k):
            raise ValueError(f"teacher_topk_logits shape {logits.shape} != {(length, self.top_k)}")

        self._tokens.append(tok)
        self._taps_u16.append(taps_u16)
        self._topk_ids.append(ids)
        self._topk_logits.append(logits)
        self._offsets.append(self._offsets[-1] + length)

    def write(self, path: Union[str, Path]) -> Path:
        num_seqs = len(self._tokens)
        total_tokens = self._offsets[-1]
        if num_seqs == 0 or total_tokens == 0:
            raise ValueError("Cannot write an empty shard")

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        hdr = HEADER_STRUCT.pack(
            SHARD_MAGIC,
            SHARD_VERSION,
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
        offsets = np.asarray(self._offsets, dtype="<i8")
        tokens = np.concatenate(self._tokens, axis=0).astype("<i4", copy=False)
        taps_u16 = np.concatenate(self._taps_u16, axis=0).astype("<u2", copy=False)
        topk_ids = np.concatenate(self._topk_ids, axis=0).astype("<i4", copy=False)
        topk_logits = np.concatenate(self._topk_logits, axis=0).astype("<f2", copy=False)

        with out.open("wb") as f:
            f.write(hdr)
            f.write(offsets.tobytes())
            f.write(tokens.tobytes())
            f.write(taps_u16.tobytes())
            f.write(topk_ids.tobytes())
            f.write(topk_logits.tobytes())
        return out


class MmapShard:
    """Read-only memory-mapped view over a single .e3hs shard."""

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
            _,
        ) = HEADER_STRUCT.unpack(raw_hdr)
        if magic != SHARD_MAGIC:
            raise ValueError(f"Invalid shard magic {magic!r} in {self.path}")
        if version != SHARD_VERSION:
            raise ValueError(f"Unsupported shard version {version} in {self.path}")

        self.header = ShardHeader(
            d_model=d_model,
            top_k=top_k,
            n_taps=n_taps,
            num_seqs=num_seqs,
            total_tokens=total_tokens,
            taps=(t0, t1, t2),
        )

        off = HEADER_STRUCT.size
        self.seq_offsets = np.memmap(self.path, dtype="<i8", mode="r", offset=off, shape=(num_seqs + 1,))
        off += (num_seqs + 1) * 8
        self.tokens = np.memmap(self.path, dtype="<i4", mode="r", offset=off, shape=(total_tokens,))
        off += total_tokens * 4
        self.taps_u16 = np.memmap(
            self.path, dtype="<u2", mode="r", offset=off, shape=(total_tokens, n_taps, d_model)
        )
        off += total_tokens * n_taps * d_model * 2
        self.teacher_topk_ids = np.memmap(
            self.path, dtype="<i4", mode="r", offset=off, shape=(total_tokens, top_k)
        )
        off += total_tokens * top_k * 4
        self.teacher_topk_logits = np.memmap(
            self.path, dtype="<f2", mode="r", offset=off, shape=(total_tokens, top_k)
        )

    def __len__(self) -> int:
        return self.header.num_seqs

    def get_sequence(self, idx: int, max_len: Optional[int] = None) -> Dict[str, np.ndarray]:
        start = int(self.seq_offsets[idx])
        end = int(self.seq_offsets[idx + 1])
        if max_len is not None and (end - start) > max_len:
            end = start + max_len
        return {
            "tokens": np.array(self.tokens[start:end], dtype=np.int64, copy=True),
            "taps_u16": np.array(self.taps_u16[start:end], dtype=np.uint16, copy=True),
            "teacher_topk_ids": np.array(self.teacher_topk_ids[start:end], dtype=np.int64, copy=True),
            "teacher_topk_logits": np.array(self.teacher_topk_logits[start:end], dtype=np.float32, copy=True),
        }


class MmapShardDataset:
    """Multi-shard trajectory dataset compatible with PyTorch DataLoader and pure NumPy."""

    def __init__(
        self,
        shard_paths: Sequence[Union[str, Path]],
        max_seq_len: int = 1024,
        min_seq_len: int = 8,
        return_torch: bool = False,
    ) -> None:
        self.shards: List[MmapShard] = [MmapShard(p) for p in shard_paths]
        if not self.shards:
            raise ValueError("No shard files provided")
        self.d_model = self.shards[0].header.d_model
        self.top_k = self.shards[0].header.top_k
        self.n_taps = self.shards[0].header.n_taps
        self.max_seq_len = int(max_seq_len)
        self.min_seq_len = int(min_seq_len)
        self.return_torch = bool(return_torch)

        self._index: List[Tuple[int, int]] = []
        for s_idx, shard in enumerate(self.shards):
            if shard.header.d_model != self.d_model or shard.header.top_k != self.top_k:
                raise ValueError(f"Shard header mismatch in {shard.path}")
            for seq_i in range(len(shard)):
                seq_len = int(shard.seq_offsets[seq_i + 1] - shard.seq_offsets[seq_i])
                if seq_len >= self.min_seq_len:
                    self._index.append((s_idx, seq_i))

    @classmethod
    def from_dir(
        cls,
        shard_dir: Union[str, Path],
        pattern: str = "*.e3hs",
        **kwargs: object,
    ) -> "MmapShardDataset":
        paths = sorted(Path(shard_dir).glob(pattern))
        return cls(paths, **kwargs)  # type: ignore[arg-type]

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
            "tokens": torch.from_numpy(item["tokens"]),
            "taps": taps_bf16,
            "teacher_topk_ids": torch.from_numpy(item["teacher_topk_ids"]),
            "teacher_topk_logits": torch.from_numpy(item["teacher_topk_logits"]),
        }


def collate_trajectories_torch(batch: Sequence[Dict[str, "torch.Tensor"]]) -> Dict[str, "torch.Tensor"]:
    """Right-pad variable-length trajectories in a batch to max length with attention mask."""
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
    }
