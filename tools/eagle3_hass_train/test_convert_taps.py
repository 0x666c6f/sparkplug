"""convert_taps.py: SPK3TAPS files built byte by byte from the documented format, and what becomes of them (NumPy only).

GOLDEN holds this against the engine: golden_taps.rs writes three shards of the same rows with
`sparkplug_eagle3::export` and prints their sizes and digests, and the files that this test builds from the documented
format and the same draws have to be those bytes. The shard with taps normed by the engine then says what u() of the
raw shard's taps has to be, bit for bit.
"""

from __future__ import annotations

import contextlib
import io
import json
import struct
import sys
import tempfile
import tracemalloc
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import convert_taps as ct  # noqa: E402
from dataset import MmapShard, MmapShardDataset  # noqa: E402
from model import round_bf16_np, unit_rms_bf16_np  # noqa: E402
from taps import FLAG_F16_LOGITS, FLAG_UNIT_RMS, TapsError, TapShardReader  # noqa: E402
from taps_input import token_digest  # noqa: E402
from test_taps import D, K, LAYERS, VOCAB, Seq, bf16, sequence, tap_file  # noqa: E402

EPS = 1e-5

# Printed by golden_taps.rs: the bytes and the FNV-1a 64 of the shards that sparkplug_eagle3::export writes.
GOLDEN = {
    "raw": (184840, 0xC2ED3624075EB8B9),
    "unit": (184840, 0x4B82FF49E1DD14DC),
    "raw_f16": (184840, 0x94EEA3EA20097535),
}
G_SEED, G_D, G_K, G_VOCAB, G_LENGTHS = 913, 3072, 7, 40, (3, 1, 6)


def fnv(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def bf16_bits(value: np.float32) -> int:
    """FP32 -> BF16, to the nearest and to the even one of two that are as near. Written for one value, and not as model.py has it."""
    (bits,) = struct.unpack("<I", struct.pack("<f", float(value)))
    low, high = bits & 0xFFFF, bits >> 16
    return high + (low > 0x8000 or (low == 0x8000 and high & 1 == 1))


def u_reference(bits: np.ndarray, eps: float = EPS) -> List[int]:
    """u() of one vector of BF16 bit patterns as forward.rs::unit_rms_bf16 computes it, value by value in FP32."""
    x = [np.float32(struct.unpack("<f", struct.pack("<I", int(b) << 16))[0]) for b in bits]
    total = np.float32(0)
    for v in x:
        total = np.float32(total + v * v)
    r = np.float32(1) / np.sqrt(np.float32(total / np.float32(len(x)) + np.float32(eps)))
    return [bf16_bits(np.float32(v * r)) for v in x]


def golden_sequences(unit_rms: bool, f16: bool) -> List[Seq]:
    """The sequences of golden_taps.rs, from the same draws in the same order."""
    call = 0

    def draw(n: int, scale: np.float32) -> np.ndarray:
        nonlocal call
        z = np.arange(n, dtype=np.uint64) + np.uint64((G_SEED << 48 | call << 32) + 1)
        call += 1
        z = z * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        return round_bf16_np(scale * ((z >> np.uint64(40)).astype(np.float32) / np.float32(1 << 23) - np.float32(1)))

    seqs, r = [], 0
    for s, length in enumerate(G_LENGTHS):
        tokens = np.array([(s * 31 + i * 7 + 3) % G_VOCAB for i in range(length)], dtype=np.uint32)
        taps, ids, logits = np.zeros((length, 3, G_D), np.uint16), np.zeros((length, G_K), np.uint32), np.zeros((length, G_K), np.uint16)
        for i in range(length):
            for t in range(3):
                x = draw(G_D, np.float32(1e-4) if (r, t) == (5, 0) else np.float32(0.05) * np.float32(1 + r + 3 * t))
                raw = np.zeros(G_D, np.uint16) if (r, t) == (2, 1) else (x.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
                taps[i, t] = u_reference(raw) if unit_rms else raw
            full = np.floor(draw(G_VOCAB, np.float32(6.0)) * np.float32(2)) / np.float32(2)
            if r % 4 == 3:
                full[5:] = [np.nan if j % 2 == 0 else -np.inf for j in range(5, G_VOCAB)]
            # The K best, the lower id first among equal ones. A NaN counts as minus infinity, and is stored as that.
            scores = [-np.inf if np.isnan(v) else float(v) for v in full]
            best = sorted(range(G_VOCAB), key=lambda j: (-scores[j], j))[:G_K]
            ids[i] = best
            values = np.array([scores[j] for j in best], dtype=np.float32)
            logits[i] = values.astype(np.float16).view(np.uint16) if f16 else [bf16_bits(v) for v in values]
            r += 1
        seqs.append((tokens, taps, ids, logits))
    return seqs


def golden_file(name: str) -> bytes:
    unit_rms, f16 = name == "unit", name == "raw_f16"
    return tap_file(golden_sequences(unit_rms, f16), d=G_D, k=G_K, vocab=G_VOCAB, flags=FLAG_UNIT_RMS * unit_rms | FLAG_F16_LOGITS * f16)


class _WithFiles(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.taps, self.out, self.val = self.dir / "taps", self.dir / "shards" / "train", self.dir / "shards" / "val"
        self.taps.mkdir()
        self.rng = np.random.default_rng(11)
        self.log: List[str] = []

    def sequences(self, *lengths: int, **kw: Any) -> List[Seq]:
        return [sequence(self.rng, n, **kw) for n in lengths]

    def write(self, seqs: Sequence[Seq], name: str = "shard_000000.spk3taps", **header: Any) -> Path:
        path = self.taps / name
        path.write_bytes(tap_file(seqs, **header))
        return path

    def convert(self, inputs: Optional[Sequence[Path]] = None, **kw: Any) -> Dict[str, Any]:
        return ct.convert(inputs or [self.taps], self.out, log=self.log.append, **kw)

    def refused(self, want: str, **kw: Any) -> str:
        """The error of a conversion, which leaves nothing where the shards would be."""
        before = sorted(p for p in self.dir.rglob("*") if self.taps not in p.parents)
        with self.assertRaises(ValueError) as caught:
            self.convert(**kw)
        self.assertIn(want, str(caught.exception))
        self.assertEqual(sorted(p for p in self.dir.rglob("*") if self.taps not in p.parents), before, "a refused conversion leaves no file")
        return str(caught.exception)

    def shards(self, directory: Optional[Path] = None) -> List[MmapShard]:
        shards = [MmapShard(p) for p in sorted((directory or self.out).glob("*.e3hs"))]
        for shard in shards:
            self.addCleanup(shard.close)
        return shards

    def rows(self, directory: Optional[Path] = None) -> Tuple[np.ndarray, ...]:
        """All rows of a directory's shards in order: tokens, taps, ids, logits, and the lengths of the sequences."""
        shards = self.shards(directory)
        arrays = [np.concatenate([np.array(getattr(s, name)) for s in shards]) for name in ("tokens", "taps_u16", "teacher_topk_ids", "teacher_topk_logits")]
        return (*arrays, np.concatenate([np.diff(s.seq_offsets) for s in shards]))

    def assert_converted(self, seqs: Sequence[Seq], directory: Optional[Path] = None, f16: bool = False) -> None:
        """The shards hold these sequences as the converter is to leave them, row for row."""
        tokens, taps, ids, logits, lengths = self.rows(directory)
        self.assertEqual(lengths.tolist(), [len(s[0]) for s in seqs])
        np.testing.assert_array_equal(tokens, np.concatenate([s[0] for s in seqs]))
        raw = np.concatenate([s[1] for s in seqs])
        want = np.array([[u_reference(row[0]), u_reference(row[1]), row[2].tolist()] for row in raw], dtype=np.uint16)
        np.testing.assert_array_equal(taps, want)
        np.testing.assert_array_equal(ids, np.concatenate([s[2] for s in seqs]))
        bits = np.concatenate([s[3] for s in seqs])
        values = bits.view(np.float16).astype(np.float32) if f16 else (bits.astype(np.uint32) << 16).view(np.float32)
        np.testing.assert_array_equal(logits.astype(np.float32), values)


class TestRows(_WithFiles):
    def test_what_becomes_of_a_row(self) -> None:
        seqs = self.sequences(5, 1, 9)
        self.write(seqs)
        said = self.convert()
        self.assert_converted(seqs)
        (shard,) = self.shards()
        self.assertEqual((shard.header.d_model, shard.header.top_k, shard.header.n_taps, shard.header.taps, shard.header.version), (D, K, 3, LAYERS, 1))
        self.assertEqual((shard.tokens.dtype, shard.taps_u16.dtype, shard.teacher_topk_ids.dtype, shard.teacher_topk_logits.dtype), (np.int32, np.uint16, np.int32, np.float16))
        self.assertFalse(shard.knows_prompts)
        self.assertEqual(said["outputs"][str(self.out)]["tokens"], 15)

    def test_the_readout_is_left_as_it_was_and_the_other_two_are_normed(self) -> None:
        seqs = self.sequences(6)
        self.write(seqs)
        self.convert()
        _, taps, _, _, _ = self.rows()
        raw = seqs[0][1]
        np.testing.assert_array_equal(taps[:, 2], raw[:, 2])  # bit for bit
        values = (taps.astype(np.uint32) << 16).view(np.float32)
        np.testing.assert_allclose(np.sqrt((values[:, :2] ** 2).mean(axis=-1)), 1.0, rtol=2e-3)
        self.assertGreater(np.abs(np.sqrt(((raw[:, 2].astype(np.uint32) << 16).view(np.float32) ** 2).mean(axis=-1)) - 1).min(), 0.05)
        self.assertFalse((taps[:, :2] == raw[:, :2]).all())

    def test_the_teacher_of_row_i_is_for_token_i_plus_1_as_it_was(self) -> None:
        """No row is moved: the logits that the trunk made after reading token i stay beside token i."""
        seqs = self.sequences(7, 4)
        self.write(seqs)
        self.convert()
        tokens, _, ids, logits, lengths = self.rows()
        at = 0
        for (seq_tokens, _, seq_ids, seq_logits), length in zip(seqs, lengths):
            for i in range(length):
                np.testing.assert_array_equal(ids[at + i], seq_ids[i])
                self.assertEqual(float(logits[at + i, 0]), float((np.uint32(seq_logits[i, 0]) << np.uint32(16)).view(np.float32)))
                if i + 1 < length:  # the trunk's best guess after token i is token i + 1 in these files
                    self.assertEqual(int(ids[at + i, 0]), int(tokens[at + i + 1]))
                    self.assertEqual(int(tokens[at + i + 1]), int(seq_tokens[i + 1]))
            at += length
        MmapShardDataset.from_dir(self.out, max_seq_len=16, min_seq_len=1).check_teacher(VOCAB)

    def test_logits_keep_their_values_whatever_they_were_in(self) -> None:
        for f16 in (False, True):
            with self.subTest(f16=f16):
                seqs = self.sequences(8, f16=f16)
                seqs[0][3][2, -2:] = 0xFC00 if f16 else 0xFF80  # minus infinity: a token that the trunk cannot say
                path = self.write(seqs, flags=FLAG_F16_LOGITS * f16)
                self.convert()
                self.assert_converted(seqs, f16=f16)
                _, _, _, logits, _ = self.rows()
                self.assertEqual(logits[2, -2:].tolist(), [-np.inf, -np.inf])
                if f16:
                    np.testing.assert_array_equal(logits.view(np.uint16), seqs[0][3])  # bit for bit
                path.unlink()
                for p in self.out.iterdir():
                    p.unlink()

    def test_every_bf16_logit_that_fp16_has_is_kept_exactly(self) -> None:
        values = np.array([65280.0, -65280.0, 2.0**-14, -(2.0**-14), 1.0078125, 0.0, 100.5, -0.0], dtype=np.float32)
        self.assertEqual([bf16_bits(v) for v in values], bf16(values).tolist())  # all of them are BF16 values
        seq = sequence(self.rng, 2, k=8)
        seq[3][:] = bf16(-np.sort(-values))
        self.write([seq], k=8)
        self.convert()
        _, _, _, logits, _ = self.rows()
        np.testing.assert_array_equal(logits.astype(np.float32), np.tile(-np.sort(-values), (2, 1)))

    def test_u_is_the_engines_bit_for_bit(self) -> None:
        """Against a count value by value, on vectors of the trunk's width, where the order of the sum shows."""
        x = self.rng.standard_normal((40, 3072)).astype(np.float32) * self.rng.uniform(0.01, 50, (40, 1)).astype(np.float32)
        bits = bf16(x)
        got = ct.unit_rms_taps(np.stack([bits, bits[::-1], bits], axis=1), EPS)
        want = np.array([u_reference(row) for row in bits], dtype=np.uint16)
        np.testing.assert_array_equal(got[:, 0], want)
        np.testing.assert_array_equal(got[:, 1], want[::-1])
        np.testing.assert_array_equal(got[:, 2], bits)
        # A sum in pairs, as np.mean has it, is not that sum: the reason why unit_rms_bf16_np adds one by one
        values = (bits.astype(np.uint32) << 16).view(np.float32)
        paired = round_bf16_np(values / np.sqrt(np.mean(values * values, axis=-1, keepdims=True) + np.float32(EPS)))
        self.assertGreater(int((bf16(paired) != want).sum()), 0)
        np.testing.assert_array_equal(bf16(unit_rms_bf16_np(values, EPS)), want)

    def test_u_of_nothing_is_nothing_and_eps_counts(self) -> None:
        bits = np.zeros((2, 3, 16), np.uint16)
        bits[1] = bf16(np.full((3, 16), 1e-3))
        got = ct.unit_rms_taps(bits, EPS)
        self.assertFalse(got[0].any())
        self.assertEqual(got[1, 0].tolist(), u_reference(bits[1, 0]))
        self.assertNotEqual(got[1, 0].tolist(), u_reference(bits[1, 0], 1e-6))
        self.assertEqual(ct.unit_rms_taps(bits, 1e-6)[1, 1].tolist(), u_reference(bits[1, 1], 1e-6))
        self.assertEqual(got[1, 2].tolist(), bits[1, 2].tolist())


class TestGolden(_WithFiles):
    """Against the engine's own writer and its own u(), through GOLDEN."""

    def test_the_files_built_here_are_the_bytes_that_the_engine_writes(self) -> None:
        for name, (size, digest) in GOLDEN.items():
            with self.subTest(name):
                raw = golden_file(name)
                self.assertEqual((len(raw), f"{fnv(raw):016x}"), (size, f"{digest:016x}"))

    def test_the_converter_norms_taps_as_the_engine_norms_them(self) -> None:
        for name in ("raw", "raw_f16"):
            with self.subTest(name):
                path = self.write([], name=f"{name}.spk3taps")
                path.write_bytes(golden_file(name))
                self.convert(inputs=[path])
                unit = self.taps / "unit.spk3taps"
                unit.write_bytes(golden_file("unit"))
                tokens, taps, ids, logits, lengths = self.rows()
                with TapShardReader(unit) as normed, TapShardReader(path) as raw:
                    self.assertTrue(normed.header.unit_rms and not raw.header.unit_rms)
                    theirs = np.concatenate([np.array(seq.taps) for seq in normed])
                    given = np.concatenate([np.array(seq.taps) for seq in raw])
                    np.testing.assert_array_equal(taps[:, :2], theirs[:, :2])  # u() of the engine, bit for bit
                    np.testing.assert_array_equal(taps[:, 2], given[:, 2])  # and the readout that it was given
                    self.assertFalse((theirs[:, 2] == given[:, 2]).all())
                    np.testing.assert_array_equal(ids, np.concatenate([np.array(seq.top_k_ids) for seq in raw]))
                    np.testing.assert_array_equal(logits.astype(np.float32), np.concatenate([seq.teacher_logits(0, len(seq)) for seq in normed]))
                self.assertEqual(lengths.tolist(), list(G_LENGTHS))
                self.assertFalse(taps[2, 1].any())  # the vector of zeros
                self.assertTrue(np.isneginf(logits[3, 5:]).all())  # the row with few numbers
                for p in [path, unit, *self.out.iterdir()]:
                    p.unlink()


class TestShards(_WithFiles):
    def test_a_shard_is_full_when_the_next_sequence_would_take_it_beyond_the_limit(self) -> None:
        self.assertEqual(ct.plan_shards([3, 4, 5, 1, 20, 2, 2, 7], 8), [[0, 1], [2, 3], [4], [5, 6], [7]])
        self.assertEqual(ct.plan_shards([3, 5], 8), [[0, 1]])
        self.assertEqual(ct.plan_shards([9], 8), [[0]])
        self.assertEqual(ct.plan_shards([1, 1, 1], 1), [[0], [1], [2]])
        self.assertEqual(ct.plan_shards([], 8), [])

    def test_sequences_go_into_several_shards_whole_and_in_order(self) -> None:
        seqs = self.sequences(3, 4, 5, 1, 20, 2, 2, 7)
        self.write(seqs[:3], "shard_000000.spk3taps")
        self.write(seqs[3:4], "shard_000001.spk3taps")
        self.write(seqs[4:], "shard_000002.spk3taps")
        said = self.convert(shard_tokens=8)
        self.assertEqual([p.name for p in sorted(self.out.glob("*.e3hs"))], [f"shard_{i:06d}.e3hs" for i in range(5)])
        self.assertEqual([np.diff(s.seq_offsets).tolist() for s in self.shards()], [[3, 4], [5, 1], [20], [2, 2], [7]])
        self.assert_converted(seqs)
        self.assertEqual([s["tokens"] for s in said["outputs"][str(self.out)]["shards"]], [7, 6, 20, 4, 7])
        self.assertEqual(len(self.log), 5)

    def test_the_rows_are_the_same_however_they_are_cut_into_blocks_and_shards(self) -> None:
        seqs = self.sequences(13, 1, 30, 2)
        self.write(seqs)
        self.convert(block_rows=1024)
        whole = (self.out / "shard_000000.e3hs").read_bytes()
        want = self.rows()
        for block_rows, shard_tokens in ((1, 262144), (7, 262144), (13, 262144), (5, 16)):
            with self.subTest(block_rows=block_rows, shard_tokens=shard_tokens):
                other = self.dir / f"other-{block_rows}-{shard_tokens}"
                ct.convert([self.taps], other, block_rows=block_rows, shard_tokens=shard_tokens, log=self.log.append)
                if shard_tokens > 100:
                    self.assertEqual((other / "shard_000000.e3hs").read_bytes(), whole)
                for got, expected in zip(self.rows(other), want):
                    np.testing.assert_array_equal(got, expected)

    def test_no_more_than_a_block_of_rows_is_in_memory(self) -> None:
        d, rows = 512, 3000
        seqs = [sequence(self.rng, n, d=d) for n in (1700, 1300)]
        self.write(seqs, d=d)
        size = (self.taps / "shard_000000.spk3taps").stat().st_size
        self.assertGreater(size, rows * 3 * d * 2)  # 9 MB
        tracemalloc.start()
        try:
            self.convert(block_rows=32, shard_tokens=2000)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        # A block is 32 rows of 3 * 512 values, 98 kB as bit patterns, and a few times that while it is normed
        self.assertLess(peak, 3_000_000, f"{peak} bytes for a file of {size}")
        self.assertEqual([np.diff(s.seq_offsets).tolist() for s in self.shards()], [[1700], [1300]])

    def test_files_and_directories_are_read_in_the_order_of_the_export(self) -> None:
        seqs = self.sequences(4, 5, 6)
        for i, name in enumerate(("shard_000002.spk3taps", "shard_000000.spk3taps", "shard_000001.spk3taps")):
            self.write([seqs[i]], name)
        (self.taps / "notes.txt").write_text("not a shard")
        self.convert()
        self.assert_converted([seqs[1], seqs[2], seqs[0]])  # a directory: by name
        other = self.dir / "other"
        ct.convert([self.taps / "shard_000002.spk3taps", self.taps / "shard_000001.spk3taps"], other, log=self.log.append)
        self.assert_converted([seqs[0], seqs[2]], other)  # files: as they are given

    def test_files_with_and_without_sequences(self) -> None:
        seqs = self.sequences(4, 5)
        self.write([], "shard_000000.spk3taps")
        self.write(seqs, "shard_000001.spk3taps")
        self.write([], "shard_000002.spk3taps")
        self.convert()
        self.assert_converted(seqs)

    def test_the_summary_says_what_is_there_and_from_what(self) -> None:
        seqs = self.sequences(4, 5, 6)
        self.write(seqs)
        said = self.convert(shard_tokens=9)
        summary = json.loads((self.out / ct.SUMMARY).read_text())
        self.assertEqual(
            {k: summary[k] for k in ("tap_layers", "d_model", "top_k", "vocab_size", "eps", "shard_version", "val_every", "sequences", "tokens", "prompt_tokens")},
            {"tap_layers": [2, 20, 39], "d_model": D, "top_k": K, "vocab_size": VOCAB, "eps": EPS, "shard_version": 1, "val_every": 0, "sequences": 3, "tokens": 15, "prompt_tokens": None},
        )
        self.assertEqual(summary["inputs"], [{"file": "shard_000000.spk3taps", "bytes": (self.taps / "shard_000000.spk3taps").stat().st_size, "sequences": 3, "tokens": 15}])
        self.assertEqual([(s["file"], s["sequences"], s["tokens"]) for s in summary["shards"]], [("shard_000000.e3hs", 2, 9), ("shard_000001.e3hs", 1, 6)])
        self.assertEqual([s["bytes"] for s in summary["shards"]], [(self.out / s["file"]).stat().st_size for s in summary["shards"]])
        self.assertEqual(said["outputs"][str(self.out)], {k: summary[k] for k in ("sequences", "tokens", "prompt_tokens", "shards")})
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), [ct.SUMMARY, "shard_000000.e3hs", "shard_000001.e3hs"])  # and nothing of the work


class TestValidation(_WithFiles):
    def test_every_nth_sequence_is_for_validation(self) -> None:
        seqs = self.sequences(*range(2, 13))
        self.write(seqs)
        said = self.convert(val_output=self.val, val_every=4, shard_tokens=20)
        held = [s for i, s in enumerate(seqs) if i % 4 == 3]
        self.assertEqual(len(held), 2)
        self.assert_converted([s for i, s in enumerate(seqs) if i % 4 != 3])
        self.assert_converted(held, self.val)
        self.assertEqual(json.loads((self.val / ct.SUMMARY).read_text())["sequences"], 2)
        self.assertEqual(json.loads((self.out / ct.SUMMARY).read_text())["val_every"], 4)
        self.assertEqual(list(said["outputs"]), [str(self.out), str(self.val)])

    def test_a_split_that_is_none(self) -> None:
        self.write(self.sequences(4, 5, 6))
        self.refused("no sequence for", val_output=self.val, val_every=4)
        self.refused("--val-output and --val-every go together", val_output=self.val)
        self.refused("--val-output and --val-every go together", val_every=3)
        self.refused("--val-every is 2 or more", val_output=self.val, val_every=1)
        self.refused("--val-every is 2 or more", val_output=self.val, val_every=-2)
        self.refused("--output and --val-output are two directories", val_output=self.out, val_every=2)
        self.refused("--output and --val-output are two directories", val_output=self.out / ".." / "train", val_every=2)


class TestManifest(_WithFiles):
    def manifest(self, seqs: Sequence[Seq], prompts: Sequence[int], **over: Any) -> Path:
        path = self.dir / "manifest.jsonl"
        lines = [{"line": i + 1, "id": f"p{i}", "tokens": len(s[0]), "prompt_tokens": p, "sha256": token_digest(s[0].tolist())} for i, (s, p) in enumerate(zip(seqs, prompts))]
        for i, change in over.items():
            lines[int(i[1:])].update(change)
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        return path

    def test_with_a_manifest_the_shards_say_where_the_prompts_end(self) -> None:
        seqs = self.sequences(5, 3, 9, 4, 6)
        self.write(seqs[:2], "shard_000000.spk3taps")
        self.write(seqs[2:], "shard_000001.spk3taps")
        prompts = [2, 3, 0, 1, 5]
        said = self.convert(manifest=self.manifest(seqs, prompts), shard_tokens=10, val_output=self.val, val_every=3)
        train, val = self.shards(), self.shards(self.val)
        self.assertTrue(all(s.knows_prompts and s.header.version == 2 for s in train + val))
        self.assertEqual(np.concatenate([s.prompt_lens for s in train]).tolist(), [2, 3, 1, 5])
        self.assertEqual(np.concatenate([s.prompt_lens for s in val]).tolist(), [0])
        self.assert_converted([seqs[i] for i in (0, 1, 3, 4)])
        self.assert_converted([seqs[2]], self.val)
        self.assertEqual((said["shard_version"], said["outputs"][str(self.out)]["prompt_tokens"], said["outputs"][str(self.val)]["prompt_tokens"]), (2, 11, 0))
        with MmapShardDataset.from_dir(self.out, max_seq_len=16, min_seq_len=1) as ds:
            self.assertEqual([ds[i]["prompt_len"] for i in range(len(ds))], [2, 3, 1, 5])

    def test_a_manifest_of_another_input_is_refused(self) -> None:
        seqs = self.sequences(5, 3, 9)
        self.write(seqs)
        other = np.array(seqs[1][0])
        other[1] = (other[1] + 1) % VOCAB
        more = seqs + self.sequences(2)
        for name, manifest, want in (
            ("one sequence more", lambda: self.manifest(more, [1, 1, 1, 1]), "has 4 sequences, and the .spk3taps files 3: an export that stopped early, or files that are missing"),
            ("one fewer", lambda: self.manifest(seqs[:2], [1, 1]), "has 2 sequences, and the .spk3taps files 3: the manifest is of another input"),
            ("another length", lambda: self.manifest(seqs, [1, 1, 1], s2={"tokens": 8}), "sequence 2, number 3 of the run, has 9 tokens, and line 3 of"),
            ("other ids", lambda: self.manifest(seqs, [1, 1, 1], s1={"sha256": token_digest(other.tolist())}), "sequence 1, number 2 of the run, does not have the token ids of line 2 of the manifest (p1)"),
            ("another order", lambda: self.manifest([seqs[0], seqs[2], seqs[1]], [1, 1, 1]), "has 3 tokens, and line 2 of"),
        ):
            with self.subTest(name):
                self.refused(want, manifest=manifest())
        path = self.dir / "manifest.jsonl"
        path.write_text("{}\n")
        self.refused("line 1 is no line of a manifest", manifest=path)

    def test_the_same_ids_in_another_order_are_another_sequence(self) -> None:
        seqs = self.sequences(5, 5)
        self.write(seqs)
        self.refused("number 1 of the run, does not have the token ids of line 1", manifest=self.manifest(seqs[::-1], [1, 1]))


class TestRefusals(_WithFiles):
    def test_taps_that_the_engine_normed_are_refused(self) -> None:
        self.write(self.sequences(4), flags=FLAG_UNIT_RMS)
        message = self.refused("its taps are normed to unit RMS, all three of them")
        self.assertIn("sparkplug export-taps --raw-taps", message)
        self.assertIn("shard_000000.spk3taps", message)

    def test_files_of_two_exports_are_refused(self) -> None:
        self.write(self.sequences(4), "shard_000000.spk3taps")
        for header, seqs in (
            ({"layers": (2, 21, 39)}, self.sequences(4)),
            ({"vocab": VOCAB + 1}, self.sequences(4)),
            ({"d": D + 1}, self.sequences(4, d=D + 1)),
            ({"k": K + 1}, self.sequences(4, k=K + 1)),
        ):
            with self.subTest(**header):
                self.write(seqs, "shard_000001.spk3taps", **header)
                self.refused("these are not files of one export")
        # The type of the logits is not of the trunk: both are read
        f16 = self.sequences(3, f16=True)
        self.write(f16, "shard_000001.spk3taps", flags=FLAG_F16_LOGITS)
        self.convert()
        self.assertEqual(self.rows()[4].tolist(), [4, 3])

    def test_a_damaged_file_among_good_ones_leaves_nothing(self) -> None:
        good = self.sequences(4, 5)
        self.write(good, "shard_000000.spk3taps")
        bad = [tuple(np.array(a) for a in s) for s in self.sequences(6, 3)]
        for name, change, want in (
            ("a token", lambda s: s[1][0].__setitem__(2, VOCAB + 5), f"shard_000001.spk3taps: sequence 1, row 2: token {VOCAB + 5} is outside the vocabulary"),
            ("a tap", lambda s: s[0][1].__setitem__((5, 1, 0), 0x7FC0), "shard_000001.spk3taps: sequence 0, row 5: the tap of layer 20 holds nan"),
            ("a tap of the readout", lambda s: s[0][1].__setitem__((0, 2, 7), 0xFF80), "sequence 0, row 0: the tap of layer 39 holds -inf"),
            ("a teacher's token", lambda s: s[1][2].__setitem__((1, 3), 2**31), f"sequence 1, row 1: teacher's token {2**31} is outside the vocabulary"),
            ("a NaN logit", lambda s: s[0][3].__setitem__((4, 3), 0x7FFF), "sequence 0, row 4: a teacher logit is NaN"),
            ("logits out of order", lambda s: s[0][3].__setitem__((3, 2), int(bf16(500.0))), "sequence 0, row 3: the teacher's logits are not best first"),
            ("a logit beyond FP16", lambda s: s[0][3].__setitem__((3, 0), int(bf16(1e5))), "sequence 0, row 3: a teacher logit of 99840.0 is beyond FP16"),
            ("an infinite logit", lambda s: s[1][3].__setitem__((2, 0), 0x7F80), "sequence 1, row 2: a teacher logit of inf is beyond FP16"),
        ):
            with self.subTest(name):
                damaged = [tuple(np.array(a) for a in s) for s in bad]
                change(damaged)
                self.write(damaged, "shard_000001.spk3taps")  # type: ignore[arg-type]
                for block_rows in (1024, 2):
                    self.refused(want, block_rows=block_rows, val_output=self.val, val_every=2)
        # Cut off, and with a length that is none
        raw = tap_file(bad)  # type: ignore[arg-type]
        (self.taps / "shard_000001.spk3taps").write_bytes(raw[:-3])
        self.refused("shard_000001.spk3taps: " + str(len(raw) - 3) + " bytes, and its header makes it " + str(len(raw)))
        (self.taps / "shard_000001.spk3taps").write_bytes(raw[:48] + struct.pack("<I", 0) + raw[52:])
        self.refused("sequence 0 at byte 48 has a length of 0")
        (self.taps / "shard_000001.spk3taps").write_bytes(b"E3HS" + raw[4:])
        self.refused("it is no SPK3TAPS file")

    def test_a_refusal_in_a_directory_that_was_there_leaves_what_it_had(self) -> None:
        self.out.mkdir(parents=True)
        (self.out / "notes.txt").write_text("mine")
        bad = [tuple(np.array(a) for a in s) for s in self.sequences(6, 3)]
        bad[1][1][2, 0, 0] = 0x7F80
        self.write(bad)  # type: ignore[arg-type]
        self.refused("sequence 1, row 2", shard_tokens=6)  # after a first shard was written whole
        self.assertEqual([p.name for p in self.out.iterdir()], ["notes.txt"])

    def test_a_directory_with_shards_takes_no_others(self) -> None:
        self.write(self.sequences(4, 5))
        self.convert()
        before = {p.name: p.read_bytes() for p in self.out.iterdir()}
        self.refused("has shards already (shard_000000.e3hs and others)")
        other = self.dir / "other"
        with self.assertRaisesRegex(ct.ConvertError, "has shards already"):
            ct.convert([self.taps], other, val_output=self.out, val_every=2, log=self.log.append)
        self.assertFalse(other.exists())
        (self.out / "shard_000000.e3hs").unlink()
        self.refused(f"has shards already ({ct.SUMMARY})")
        (self.out / "shard_000000.e3hs").write_bytes(before["shard_000000.e3hs"])
        self.assertEqual({p.name: p.read_bytes() for p in self.out.iterdir()}, before)
        file = self.dir / "a-file"
        file.write_text("x")
        with self.assertRaisesRegex(ct.ConvertError, "is not a directory"):
            ct.convert([self.taps], file, log=self.log.append)

    def test_inputs_that_are_none(self) -> None:
        self.refused("no *.spk3taps file in this directory")
        self.refused("no such file or directory", inputs=[self.taps / "missing.spk3taps"])
        path = self.write([])
        self.refused("no sequence in 1 files")
        self.write(self.sequences(3))
        self.refused("a .spk3taps file is named twice", inputs=[path, self.taps])
        self.refused("a .spk3taps file is named twice", inputs=[path, self.taps / ".." / "taps" / path.name])

    def test_settings_that_are_none(self) -> None:
        self.write(self.sequences(3))
        for kw, want in (
            ({"shard_tokens": 0}, "--shard-tokens and --block-rows must be 1 or more"),
            ({"block_rows": 0}, "--shard-tokens and --block-rows must be 1 or more"),
            ({"eps": 0.0}, "--eps must be a positive number that FP32 has, not 0.0"),
            ({"eps": -1e-5}, "--eps must be a positive number"),
            ({"eps": float("nan")}, "--eps must be a positive number"),
            ({"eps": float("inf")}, "--eps must be a positive number"),
            ({"eps": 1e-60}, "--eps must be a positive number that FP32 has"),
        ):
            with self.subTest(**kw):
                self.refused(want, **kw)

    def test_a_teacher_that_is_a_row_late_is_what_the_trainer_would_refuse(self) -> None:
        """The converter moves no row, so shards whose teacher guesses the row's own token come from an export that does."""
        seqs = []
        for n in (40, 30):
            tokens, taps, ids, logits = sequence(self.rng, n)
            tokens = np.array(self.rng.permutation(VOCAB)[:n], dtype=np.uint32)
            ids = np.array(ids)
            for i in range(n):
                others = np.setdiff1d(np.arange(VOCAB), [tokens[i]])
                ids[i] = np.concatenate([[tokens[i]], self.rng.permutation(others)[: K - 1]])
            seqs.append((tokens, taps, ids, logits))
        self.write(seqs)
        message = self.refused("the trainer would refuse shard_000000.e3hs")
        self.assertIn("sequences 1 to 2 of the run", message)
        self.assertIn("Tokens and teacher are a row apart", message)


class TestMain(_WithFiles):
    def run_main(self, *args: str) -> int:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = ct.main(["--input", str(self.taps), "--output", str(self.out), *args])
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return code

    def test_a_run_from_the_command_line(self) -> None:
        seqs = self.sequences(4, 5, 6, 7)
        self.write(seqs)
        self.assertEqual(self.run_main("--shard-tokens", "9", "--val-output", str(self.val), "--val-every", "2", "--block-rows", "3"), 0)
        self.assert_converted([seqs[0], seqs[2]])
        self.assert_converted([seqs[1], seqs[3]], self.val)
        self.assertIn(f"{self.out}: 2 sequences, 10 tokens in 2 shards", self.stdout)
        self.assertIn(f"{self.val}: 2 sequences, 12 tokens in 2 shards", self.stdout)
        self.assertIn("[convert] ", self.stdout)
        self.assertIn("without --manifest the shards do not say where their prompts end", self.stderr)

    def test_with_a_manifest_nothing_is_said_about_prompts(self) -> None:
        seqs = self.sequences(4, 5)
        self.write(seqs)
        manifest = self.dir / "m.jsonl"
        manifest.write_text("".join(json.dumps({"tokens": len(s[0]), "prompt_tokens": 2, "sha256": token_digest(s[0].tolist())}) + "\n" for s in seqs))
        self.assertEqual(self.run_main("--manifest", str(manifest)), 0)
        self.assertEqual(self.stderr, "")
        self.assertEqual(self.shards()[0].prompt_lens.tolist(), [2, 2])

    def test_a_refusal_is_exit_code_1_and_says_why(self) -> None:
        self.write(self.sequences(4), flags=FLAG_UNIT_RMS)
        self.assertEqual(self.run_main(), 1)
        self.assertIn("convert_taps: ", self.stderr)
        self.assertIn("--raw-taps", self.stderr)
        self.assertFalse(self.out.exists())
        raw = tap_file(self.sequences(4))
        (self.taps / "shard_000000.spk3taps").write_bytes(raw[:-1])
        self.assertEqual(self.run_main(), 1)
        self.assertIn("it is cut off", self.stderr)
        self.assertEqual(self.run_main("--manifest", str(self.dir / "missing.jsonl")), 1)
        self.assertIn("convert_taps: ", self.stderr)


if __name__ == "__main__":
    unittest.main()
