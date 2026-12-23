"""dataset.py: what the writer refuses, and what the reader makes of a shard that something has damaged.

Runs with both pytest and python3 -m unittest, on the CPU. Without PyTorch the tests that need it are skipped.
"""

from __future__ import annotations

import os
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List
from unittest import mock

import numpy as np

TOOL_DIR = Path(__file__).resolve().parent
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))
os.environ.setdefault("OMP_NUM_THREADS", "1")  # Before torch loads: for such small models more threads only cost time.

from dataset import HAS_TORCH, HEADER_STRUCT, MmapShard, MmapShardDataset, ShardWriter, collate_trajectories_torch  # noqa: E402
from model import f32_to_bf16_u16  # noqa: E402

D, TOP_K = 4, 3
OPEN_FILES = Path("/proc/self/fd")


def setUpModule() -> None:
    mock.patch("os.fsync").start()  # The disk may be busy, and no test here pulls the plug.


def tearDownModule() -> None:
    mock.patch.stopall()


def sequence(length: int, seed: int = 0) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "tokens": rng.integers(0, 50, length),
        "taps": rng.standard_normal((length, 3, D)).astype(np.float32),
        "teacher_topk_ids": rng.integers(0, 50, (length, TOP_K)),
        "teacher_topk_logits": -np.sort(-rng.standard_normal((length, TOP_K)).astype(np.float32), axis=1),
    }


class _InTempDir(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def shard(self, *lengths: int, name: str = "a.e3hs", **others: object) -> Path:
        writer = ShardWriter(**{"d_model": D, "top_k": TOP_K, **others})
        for seed, length in enumerate(lengths):
            writer.add_sequence(**sequence(length, seed))
        return writer.write(self.dir / name)


class TestWriter(_InTempDir):
    def test_what_no_shard_can_hold_is_refused(self) -> None:
        """Before it is in the shard: a value that the format would change, or that no trainer can use."""
        good = sequence(5)
        nan_taps, inf_taps = good["taps"].copy(), f32_to_bf16_u16(good["taps"])
        nan_taps[2, 1, 3], inf_taps[4, 0, 0] = np.nan, 0xFF80
        nan_logits, inf_logits = good["teacher_topk_logits"].copy(), good["teacher_topk_logits"].copy()
        nan_logits[1, 1], inf_logits[0, 0] = np.nan, 1e6  # beyond FP16
        for what, others in {
            "no tokens": {"tokens": np.zeros(0, np.int64)},
            "two axes": {"tokens": good["tokens"][None]},
            "tokens that are no integers": {"tokens": good["tokens"] + 0.7},
            "a negative token": {"tokens": good["tokens"] - 50},
            "a token beyond int32": {"tokens": good["tokens"] + (1 << 33)},
            "a negative teacher's token": {"teacher_topk_ids": good["teacher_topk_ids"] - 50},
            "teacher's tokens that are no integers": {"teacher_topk_ids": good["teacher_topk_ids"].astype(np.float32)},
            "a row too few": {"teacher_topk_ids": good["teacher_topk_ids"][:4]},
            "bit patterns with a sign": {"taps": f32_to_bf16_u16(good["taps"]).view(np.int16)},
            "a NaN in a tap": {"taps": nan_taps},
            "an infinity in a tap": {"taps": inf_taps},
            "a tap too few": {"taps": good["taps"][:, :2]},
            "a logit that is a NaN": {"teacher_topk_logits": nan_logits},
            "a logit beyond FP16": {"teacher_topk_logits": inf_logits},
        }.items():
            writer = ShardWriter(d_model=D, top_k=TOP_K)
            with self.subTest(what):
                with self.assertRaises(ValueError):
                    writer.add_sequence(**{**good, **others})
                with self.assertRaisesRegex(ValueError, "empty shard"):
                    writer.write(self.dir / "none.e3hs")
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_dimensions_that_no_reader_takes_are_refused(self) -> None:
        for others in ({"d_model": 0}, {"top_k": 0}, {"n_taps": -1}, {"taps": (2,)}, {"taps": (-1, 2, 3)}):
            with self.subTest(others), self.assertRaises(ValueError):
                ShardWriter(**{"d_model": D, "top_k": TOP_K, **others})

    def test_a_token_that_the_trunk_cannot_say_keeps_its_logit(self) -> None:
        seq = sequence(5)
        seq["teacher_topk_logits"][:, -1] = -np.inf
        writer = ShardWriter(d_model=D, top_k=TOP_K)
        writer.add_sequence(**seq)
        with MmapShard(writer.write(self.dir / "a.e3hs")) as shard:
            shard.check_teacher(50)
            self.assertTrue(np.isneginf(shard.get_sequence(0)["teacher_topk_logits"][:, -1]).all())

    def test_the_caller_can_fill_its_arrays_again(self) -> None:
        buffers = {k: v.astype({"taps": np.uint16, "teacher_topk_logits": np.float16}.get(k, np.int32)) for k, v in sequence(5).items()}
        writer, want = ShardWriter(d_model=D, top_k=TOP_K), []
        for seed in range(3):
            for name, value in sequence(5, seed).items():
                buffers[name][:] = f32_to_bf16_u16(value) if name == "taps" else value
            writer.add_sequence(**buffers)
            want.append({k: v.copy() for k, v in buffers.items()})
        with MmapShard(writer.write(self.dir / "a.e3hs")) as shard:
            for i, seq in enumerate(want):
                got = shard.get_sequence(i)
                for name in ("tokens", "taps_u16", "teacher_topk_ids", "teacher_topk_logits"):
                    np.testing.assert_array_equal(got[name], seq[name.removesuffix("_u16")], err_msg=f"{name} of sequence {i}")

    def test_a_write_that_fails_leaves_the_old_shard(self) -> None:
        path = self.shard(5)
        old = path.read_bytes()
        with mock.patch("os.fsync", side_effect=OSError("disk full")), self.assertRaises(OSError):
            self.shard(5, 9)
        self.assertEqual((path.read_bytes(), list(self.dir.iterdir())), (old, [path]))


class TestDamagedShard(_InTempDir):
    def test_each_damage_is_a_value_error_that_names_the_file(self) -> None:
        path = self.shard(4, 6)
        good = path.read_bytes()
        fields = list(HEADER_STRUCT.unpack(good[:64]))
        offsets = np.frombuffer(good[64:88], "<i8")

        def header(**others: object) -> bytes:
            names = ("magic", "version", "d_model", "top_k", "n_taps", "num_seqs", "total_tokens", "t0", "t1", "t2", "reserved")
            return HEADER_STRUCT.pack(*(others.get(n, v) for n, v in zip(names, fields))) + good[64:]

        def with_offsets(*values: int) -> bytes:
            return good[:64] + np.array(values, "<i8").tobytes() + good[64 + 8 * len(values) :]

        self.assertEqual(offsets.tolist(), [0, 4, 10])
        for what, content in {
            "no header": good[:63],
            "another format": header(magic=b"E3HT"),
            "another version": header(version=2),
            "something where nothing is": header(reserved=b"\0" * 15 + b"\1"),
            "no values": header(d_model=0),
            "no sequences": header(num_seqs=0),
            "more sequences than any file has": header(num_seqs=1 << 60),
            "more tokens than any file has": header(total_tokens=1 << 60),
            "fewer tokens than sequences": header(total_tokens=1),
            "a byte too few": good[:-1],
            "a byte too many": good + b"\0",
            "a first sequence that begins later": with_offsets(1, 4, 10),
            "a last one that ends early": with_offsets(0, 4, 9),
            "one that ends before it begins": with_offsets(0, 11, 10),
            "one without tokens": with_offsets(0, 0, 10),
            "a negative offset": with_offsets(0, -4, 10),
            "no offsets at all": with_offsets(0, 0, 0),
        }.items():
            path.write_bytes(content)
            with self.subTest(what), self.assertRaisesRegex(ValueError, "a.e3hs"):
                MmapShard(path)

    def test_tokens_and_order_are_checked_for_the_trunk_that_reads_them(self) -> None:
        path = self.shard(4, 6)
        good = path.read_bytes()
        tokens, ids, logits = 64 + 24, 64 + 24 + 40 + 2 * 10 * 3 * D, 64 + 24 + 40 + 2 * 10 * 3 * D + 4 * 10 * TOP_K
        self.assertEqual(len(good), logits + 2 * 10 * TOP_K)

        def patched(at: int, value: bytes) -> bytes:
            return good[:at] + value + good[at + len(value) :]

        MmapShard(path).check_teacher(50)
        for what, content, message in (
            ("a token beyond the vocabulary", patched(tokens + 4, b"\x32\0\0\0"), "50 tokens"),
            ("a negative token", patched(tokens + 4, b"\xff" * 4), "tokens go from -1"),
            ("a teacher's token beyond it", patched(ids + 40, b"\x00\0\0\x01"), "teacher_topk_ids"),
            ("a better token than the first", patched(logits + 2, np.float16(99).tobytes()), "best token first"),
            ("a logit that is a NaN", patched(logits + 2, np.float16(np.nan).tobytes()), "best token first"),
        ):
            path.write_bytes(content)
            with self.subTest(what), MmapShard(path) as shard, self.assertRaisesRegex(ValueError, message):
                shard.check_teacher(50)

    def test_a_teacher_a_row_early_or_late_is_refused(self) -> None:
        """The metrics of such a run are fine, and its drafter is worth nothing: a late teacher is for the token that it reads."""
        rng, seq = np.random.default_rng(0), sequence(60)
        text, own_words = rng.integers(0, 50, 63), rng.random(60) < 0.5  # the other half is the user's, or was drawn
        seq["tokens"] = text[:60]
        for row, message in ((1, None), (0, "the row's own in 31,"), (2, "the one after that in 30")):
            seq["teacher_topk_ids"][:, 0] = np.where(own_words, text[row : row + 60], rng.integers(0, 50, 60))
            writer = ShardWriter(d_model=D, top_k=TOP_K)
            writer.add_sequence(**seq)
            with self.subTest(row=row), MmapShard(writer.write(self.dir / "a.e3hs")) as shard:
                if message is None:
                    shard.check_teacher(50)
                    continue
                with self.assertRaisesRegex(ValueError, message):
                    shard.check_teacher(50)


class TestReader(_InTempDir):
    def test_only_a_sequence_of_the_shard_is_read(self) -> None:
        shard = MmapShard(self.shard(4, 6))
        self.assertEqual(len(shard.get_sequence(np.int64(1))["tokens"]), 6)
        self.assertEqual(len(shard.get_sequence(1, max_len=2)["taps_u16"]), 2)
        for index in (-1, 2):
            with self.subTest(index), self.assertRaises(IndexError):
                shard.get_sequence(index)
        for length in (0, -3):
            with self.subTest(max_len=length), self.assertRaises(ValueError):
                shard.get_sequence(1, max_len=length)
        shard.close()
        with self.assertRaisesRegex(ValueError, "closed"):
            shard.get_sequence(0)

    @unittest.skipUnless(OPEN_FILES.is_dir(), "this system does not list the open files of a process")
    def test_a_shard_is_one_open_file_and_none_when_it_is_closed(self) -> None:
        paths = [self.shard(4, 6, name=f"{i}.e3hs") for i in range(5)]
        before = len(os.listdir(OPEN_FILES))
        with MmapShardDataset(paths, min_seq_len=1) as ds:
            kept = ds[0]
            self.assertLessEqual(len(os.listdir(OPEN_FILES)) - before, len(paths))
        self.assertEqual(len(os.listdir(OPEN_FILES)), before)
        np.testing.assert_array_equal(kept["tokens"], sequence(4)["tokens"])

    def test_a_worker_process_gets_the_path_and_not_the_data(self) -> None:
        with MmapShardDataset([self.shard(4000)], max_seq_len=4000) as ds:
            sent = pickle.dumps(ds)
            self.assertLess(len(sent), 2000)
            np.testing.assert_array_equal(pickle.loads(sent)[0]["taps_u16"], ds[0]["taps_u16"])

    def test_shards_of_different_trunks_are_not_mixed(self) -> None:
        first = self.shard(9)
        for others in ({"taps": (1, 2, 3)}, {"top_k": 1}, {"d_model": 2}):
            seq, writer = sequence(9), ShardWriter(**{"d_model": D, "top_k": TOP_K, **others})
            seq = {**seq, "taps": seq["taps"][:, :, : writer.d_model]}
            seq.update({k: seq[k][:, : writer.top_k] for k in ("teacher_topk_ids", "teacher_topk_logits")})
            writer.add_sequence(**seq)
            other = writer.write(self.dir / "other.e3hs")
            with self.subTest(others), self.assertRaisesRegex(ValueError, "other.e3hs"):
                MmapShardDataset([first, other])

    def test_the_set_knows_its_sequences(self) -> None:
        self.shard(3, 12, 8, name="a.e3hs")
        self.shard(30, 7, name="b.e3hs")
        for longest, max_seq_len in ((30, 1024), (20, 20), (10, 10)):
            ds = MmapShardDataset.from_dir(self.dir, max_seq_len=max_seq_len, long_sequences="truncate")  # those of eight tokens or more
            lengths: List[int] = [len(ds[i]["tokens"]) for i in range(len(ds))]
            self.assertEqual((ds.longest, lengths), (longest, [min(n, max_seq_len) for n in (12, 8, 30)]))
            self.assertEqual(ds.tokens, sum(lengths))
        self.assertEqual(MmapShardDataset.from_dir(self.dir, min_seq_len=31).longest, 0)
        with self.assertRaises(ValueError):
            MmapShardDataset.from_dir(self.dir, max_seq_len=0)
        with self.assertRaisesRegex(ValueError, "no \\*.parquet in"):
            MmapShardDataset.from_dir(self.dir, pattern="*.parquet")

    def test_a_sequence_that_is_too_long_is_not_cut_without_a_word(self) -> None:
        """It used to be: a set read the first max_seq_len tokens of each, and nothing said that there were more."""
        self.shard(3, 12, 8, name="a.e3hs")
        self.shard(30, 7, 21, name="b.e3hs")
        before = len(os.listdir(OPEN_FILES)) if OPEN_FILES.is_dir() else 0
        with self.assertRaisesRegex(ValueError, r"2 of 4 sequences are longer than max_seq_len=20, the longest of 30 tokens.*leaves out 11 tokens") as refused:
            MmapShardDataset.from_dir(self.dir, max_seq_len=20)
        self.assertRegex(str(refused.exception), "long_sequences='truncate'.*'skip'")
        if OPEN_FILES.is_dir():
            self.assertEqual(len(os.listdir(OPEN_FILES)), before)  # The set that is refused holds no shard open.
        with self.assertRaisesRegex(ValueError, "1 of 5 sequences are longer than max_seq_len=29"):
            MmapShardDataset.from_dir(self.dir, max_seq_len=29, min_seq_len=7)

        def read(**settings: object) -> List[int]:
            with MmapShardDataset.from_dir(self.dir, **settings) as ds:
                lengths = [len(ds[i]["tokens"]) for i in range(len(ds))]
                self.assertEqual((ds.tokens, ds.longest), (sum(lengths), max(lengths, default=0)))
                return [lengths, ds.long, ds.tokens_left_out]

        # A sequence of exactly max_seq_len tokens is not a long one, and one below min_seq_len is none at all.
        self.assertEqual(read(max_seq_len=30), [[12, 8, 30, 21], 0, 0])
        self.assertEqual(read(max_seq_len=21, long_sequences="truncate"), [[12, 8, 21, 21], 1, 9])
        self.assertEqual(read(max_seq_len=20, long_sequences="truncate"), [[12, 8, 20, 20], 2, 11])
        self.assertEqual(read(max_seq_len=20, long_sequences="skip"), [[12, 8], 2, 51])
        self.assertEqual(read(max_seq_len=8, long_sequences="skip"), [[8], 3, 63])
        self.assertEqual(read(max_seq_len=2, min_seq_len=31, long_sequences="skip"), [[], 0, 0])
        cut = MmapShardDataset.from_dir(self.dir, max_seq_len=20, long_sequences="truncate")
        whole = MmapShardDataset.from_dir(self.dir, max_seq_len=30)
        for name in ("tokens", "taps_u16", "teacher_topk_ids", "teacher_topk_logits"):
            np.testing.assert_array_equal(cut[2][name], whole[2][name][:20])  # the first tokens, with their rows
        for policy in ("", "cut", "Truncate", None):
            with self.subTest(policy), self.assertRaisesRegex(ValueError, "long_sequences must be one of error, truncate, skip"):
                MmapShardDataset.from_dir(self.dir, long_sequences=policy)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
    def test_a_batch_is_padded_to_its_longest_sequence(self) -> None:
        ds = MmapShardDataset([self.shard(9, 12)], return_torch=True)
        batch = collate_trajectories_torch([ds[0], ds[1]])
        self.assertEqual(batch["mask"].sum(dim=1).tolist(), [9, 12])
        self.assertEqual(batch["tokens"][0].tolist(), sequence(9)["tokens"].tolist() + [0, 0, 0])
        np.testing.assert_array_equal(f32_to_bf16_u16(batch["taps"][1].float().numpy()), f32_to_bf16_u16(sequence(12, 1)["taps"]))


if __name__ == "__main__":
    unittest.main()
