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
from typing import Any, Dict, Iterator, List
from unittest import mock

import numpy as np

TOOL_DIR = Path(__file__).resolve().parent
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))
os.environ.setdefault("OMP_NUM_THREADS", "1")  # Before torch loads: for such small models more threads only cost time.

from dataset import HAS_TORCH, HEADER_STRUCT, MmapShard, MmapShardDataset, ShardWriter, collate_trajectories_torch, write_shard_in_blocks  # noqa: E402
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


class TestWriterInBlocks(_InTempDir):
    """write_shard_in_blocks: the same file as ShardWriter, from rows that come a few at a time."""

    def columns(self, lengths: List[int]) -> Dict[str, np.ndarray]:
        seqs = [sequence(n, seed) for seed, n in enumerate(lengths)]
        return {
            "tokens": np.concatenate([s["tokens"] for s in seqs]),
            "taps_u16": np.concatenate([f32_to_bf16_u16(s["taps"]) for s in seqs]),
            "teacher_topk_ids": np.concatenate([s["teacher_topk_ids"] for s in seqs]),
            "teacher_topk_logits": np.concatenate([s["teacher_topk_logits"].astype(np.float16) for s in seqs]),
        }

    @staticmethod
    def blocks(array: np.ndarray, rows: int) -> Iterator[np.ndarray]:
        return (array[i : i + rows] for i in range(0, len(array), rows))

    def write(self, lengths: List[int], rows: int = 3, name: str = "b.e3hs", prompt_lens: Any = None, **columns: Any) -> Path:
        cols = {**self.columns(lengths), **columns}
        return write_shard_in_blocks(self.dir / name, D, TOP_K, (2, 20, 39), lengths, prompt_lens, *(self.blocks(c, rows) if isinstance(c, np.ndarray) else c for c in cols.values()))

    def test_it_is_the_file_that_the_writer_in_memory_writes(self) -> None:
        lengths = [5, 1, 9, 2]
        want = self.shard(*lengths).read_bytes()
        for rows in (1, 3, 4, 100):
            self.assertEqual(self.write(lengths, rows).read_bytes(), want, rows)
        # And with prompt lengths, the file of version 2
        writer = ShardWriter(d_model=D, top_k=TOP_K)
        for seed, (length, prompt) in enumerate(zip(lengths, (2, 1, 0, 2))):
            writer.add_sequence(**sequence(length, seed), prompt_len=prompt)
        want = writer.write(self.dir / "v2.e3hs").read_bytes()
        self.assertEqual(self.write(lengths, prompt_lens=[2, 1, 0, 2]).read_bytes(), want)
        with MmapShard(self.dir / "b.e3hs") as shard:
            self.assertEqual((shard.header.version, shard.prompt_lens.tolist()), (2, [2, 1, 0, 2]))

    def test_blocks_of_any_sizes_and_types_of_ids(self) -> None:
        lengths = [4, 6]
        cols = self.columns(lengths)
        uneven = [cols["tokens"][:1].astype(np.uint32), cols["tokens"][1:1], cols["tokens"][1:8].astype(np.int64), cols["tokens"][8:].astype(np.uint8)]
        self.assertEqual(self.write(lengths, tokens=iter(uneven)).read_bytes(), self.shard(*lengths).read_bytes())

    def test_what_it_refuses_leaves_no_file(self) -> None:
        lengths = [4, 6]
        cols = self.columns(lengths)

        def changed(name: str, at: Any, value: Any, dtype: Any = None) -> np.ndarray:
            array = np.array(cols[name], dtype=dtype or cols[name].dtype)
            array[at] = value
            return array

        for kw, want in (
            ({"tokens": cols["tokens"][:-1]}, "9 rows of tokens for sequences of 10 tokens"),
            ({"taps_u16": np.concatenate([cols["taps_u16"], cols["taps_u16"][:1]])}, "11 rows of taps for sequences of 10 tokens"),
            ({"teacher_topk_logits": cols["teacher_topk_logits"][:4]}, "4 rows of teacher_topk_logits for sequences of 10 tokens"),
            ({"tokens": changed("tokens", 3, -1)}, "tokens must be token ids: integers from 0 to 2**31 - 1"),
            ({"tokens": changed("tokens", 3, 2**31, np.int64)}, "tokens must be token ids"),
            ({"tokens": cols["tokens"].astype(np.float32)}, "tokens must be token ids"),
            ({"teacher_topk_ids": changed("teacher_topk_ids", (9, 2), -5)}, "teacher_topk_ids must be token ids"),
            ({"teacher_topk_ids": cols["teacher_topk_ids"][:, :2]}, "a block of teacher_topk_ids has the shape (3, 2), and a row of them (3,)"),
            ({"taps_u16": cols["taps_u16"][:, :2]}, "a block of taps has the shape (3, 2, 4), and a row of them (3, 4)"),
            ({"taps_u16": cols["taps_u16"].astype(np.float32)}, "taps must be BF16 bit patterns in uint16, not float32"),
            ({"taps_u16": changed("taps_u16", (7, 1, 0), 0x7F80)}, "taps that are not finite in BF16"),
            ({"taps_u16": changed("taps_u16", (0, 2, 3), 0xFFC0)}, "taps that are not finite in BF16"),
            ({"teacher_topk_logits": cols["teacher_topk_logits"].astype(np.float32)}, "teacher_topk_logits must be float16, not float32"),
            ({"teacher_topk_logits": changed("teacher_topk_logits", (2, 0), np.inf)}, "teacher_topk_logits that are not numbers, or beyond float16"),
            ({"teacher_topk_logits": changed("teacher_topk_logits", (2, 2), np.nan)}, "teacher_topk_logits that are not numbers"),
            ({"prompt_lens": [1]}, "prompt_lens are one for each sequence, from 0 to its length"),
            ({"prompt_lens": [5, 0]}, "prompt_lens are one for each sequence, from 0 to its length"),
            ({"prompt_lens": [0, -1]}, "prompt_lens are one for each sequence"),
        ):
            with self.subTest(want):
                with self.assertRaisesRegex(ValueError, want.replace("(", r"\(").replace(")", r"\)").replace("*", r"\*")):
                    self.write(lengths, **kw)
                self.assertEqual(list(self.dir.iterdir()), [])
        for bad_lengths in ([], [4, 0, 6], [-1, 11]):
            with self.assertRaisesRegex(ValueError, "a shard has one sequence or more, each of one token or more"):
                write_shard_in_blocks(self.dir / "b.e3hs", D, TOP_K, (2, 20, 39), bad_lengths, None, iter(()), iter(()), iter(()), iter(()))
        with self.assertRaisesRegex(ValueError, "no shard has d_model=0"):
            write_shard_in_blocks(self.dir / "b.e3hs", 0, TOP_K, (2, 20, 39), [1], None, iter(()), iter(()), iter(()), iter(()))
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_minus_infinity_is_a_logit(self) -> None:
        cols = self.columns([4])
        logits = np.array(cols["teacher_topk_logits"])
        logits[1, 2] = -np.inf
        with MmapShard(self.write([4], teacher_topk_logits=logits)) as shard:
            self.assertEqual(float(shard.teacher_topk_logits[1, 2]), -np.inf)

    def test_an_error_while_the_rows_come_leaves_the_file_that_was_there(self) -> None:
        path = self.write([4, 6])
        before = path.read_bytes()

        def broken() -> Iterator[np.ndarray]:
            yield self.columns([4, 6])["taps_u16"][:5]
            raise OSError("the input is gone")

        with self.assertRaisesRegex(OSError, "the input is gone"):
            self.write([4, 6], taps_u16=broken())
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual([p.name for p in self.dir.iterdir()], ["b.e3hs"])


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
            "another version": header(version=3),
            "the version with prompt lengths, without them": header(version=2),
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


class TestPromptLengths(_InTempDir):
    """Version 2 says how many tokens of each sequence the trunk was given. Version 1 does not, and is read as before."""

    def with_prompts(self, lengths: List[int], prompts: List[int], name: str = "p.e3hs") -> Path:
        writer = ShardWriter(d_model=D, top_k=TOP_K)
        for seed, (length, prompt) in enumerate(zip(lengths, prompts)):
            writer.add_sequence(**sequence(length, seed), prompt_len=prompt)
        return writer.write(self.dir / name)

    def test_a_shard_without_them_is_the_file_that_it_always_was(self) -> None:
        """Byte for byte, from the layout in the README: a header of 64 bytes with version 1, and four arrays."""
        seqs = [sequence(4, 0), sequence(6, 1)]
        want = HEADER_STRUCT.pack(b"E3HS", 1, D, TOP_K, 3, 2, 10, 2, 20, 39, b"\0" * 16) + np.array([0, 4, 10], "<i8").tobytes()
        want += b"".join(seq["tokens"].astype("<i4").tobytes() for seq in seqs)
        want += b"".join(f32_to_bf16_u16(seq["taps"]).astype("<u2").tobytes() for seq in seqs)
        want += b"".join(seq["teacher_topk_ids"].astype("<i4").tobytes() for seq in seqs)
        want += b"".join(seq["teacher_topk_logits"].astype("<f2").tobytes() for seq in seqs)
        path = self.shard(4, 6)
        self.assertEqual(path.read_bytes(), want)
        with MmapShard(path) as shard:
            self.assertEqual((shard.knows_prompts, shard.header.version, shard.prompt_lens.tolist()), (False, 1, [0, 0]))
            self.assertEqual(shard.get_sequence(1)["prompt_len"], 0)
        with MmapShardDataset([path], min_seq_len=1) as ds:
            self.assertFalse(ds.knows_prompts)
            self.assertEqual([ds[i]["prompt_len"] for i in range(2)], [0, 0])

    def test_a_shard_with_them_has_one_more_array_and_another_version(self) -> None:
        plain = self.shard(4, 6, 9).read_bytes()
        path = self.with_prompts([4, 6, 9], [2, 0, 9])
        got = path.read_bytes()
        self.assertEqual(got[:4] + got[8:64], plain[:4] + plain[8:64])
        self.assertEqual((got[4:8], got[64:96], got[96:120]), (b"\2\0\0\0", plain[64:96], np.array([2, 0, 9], "<i8").tobytes()))
        self.assertEqual(got[120:], plain[96:])
        with MmapShard(path) as shard:
            self.assertEqual((shard.knows_prompts, shard.header.version, shard.header.file_bytes), (True, 2, len(got)))
            self.assertEqual(shard.prompt_lens.tolist(), [2, 0, 9])
            for i, seq in enumerate((sequence(4, 0), sequence(6, 1), sequence(9, 2))):
                item = shard.get_sequence(i)
                self.assertEqual(item["prompt_len"], [2, 0, 9][i])
                np.testing.assert_array_equal(item["tokens"], seq["tokens"])
                np.testing.assert_array_equal(item["taps_u16"], f32_to_bf16_u16(seq["taps"]))
                np.testing.assert_array_equal(item["teacher_topk_ids"], seq["teacher_topk_ids"])
            shard.check_teacher(50)
            # A sequence that is cut has no more of a prompt than it has tokens.
            self.assertEqual([shard.get_sequence(2, max_len=n)["prompt_len"] for n in (9, 5, 1)], [9, 5, 1])
            self.assertEqual([shard.get_sequence(0, max_len=n)["prompt_len"] for n in (4, 3, 2, 1)], [2, 2, 2, 1])

    def test_every_sequence_of_a_shard_has_one_or_none_has(self) -> None:
        for first, second in ((None, 2), (2, None)):
            writer = ShardWriter(d_model=D, top_k=TOP_K)
            writer.add_sequence(**sequence(5), prompt_len=first)
            with self.subTest(first=first), self.assertRaisesRegex(ValueError, "of every sequence or of none"):
                writer.add_sequence(**sequence(6, 1), prompt_len=second)
            with MmapShard(writer.write(self.dir / "a.e3hs")) as shard:  # The sequence that was refused is not in it.
                self.assertEqual((len(shard), shard.knows_prompts), (1, first is not None))
        writer = ShardWriter(d_model=D, top_k=TOP_K)
        for bad, message in ((-1, "prompt_len is -1"), (6, "prompt_len is 6, and the sequence has 5 tokens"), (2.0, "whole number"), ("2", "whole number")):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, message):
                writer.add_sequence(**sequence(5), prompt_len=bad)
        with self.assertRaisesRegex(ValueError, "empty shard"):
            writer.write(self.dir / "none.e3hs")
        for fine in (0, 5, np.int64(3)):
            writer.add_sequence(**sequence(5), prompt_len=fine)
        with MmapShard(writer.write(self.dir / "b.e3hs")) as shard:
            self.assertEqual(shard.prompt_lens.tolist(), [0, 5, 3])

    def test_a_damaged_shard_with_them_is_refused(self) -> None:
        path = self.with_prompts([4, 6], [2, 6])
        good = path.read_bytes()

        def with_lengths(*values: int) -> bytes:
            return good[:88] + np.array(values, "<i8").tobytes() + good[104:]

        for what, content in {
            "a byte too few": good[:-1],
            "the eight bytes of a length too few": good[:-8],
            "the version without them": good[:4] + b"\1\0\0\0" + good[8:],
            "a negative length": with_lengths(-1, 6),
            "a prompt longer than its sequence": with_lengths(5, 6),
            "one longer than the second": with_lengths(2, 7),
            "one beyond anything": with_lengths(1 << 62, 0),
        }.items():
            path.write_bytes(content)
            with self.subTest(what), self.assertRaisesRegex(ValueError, "p.e3hs"):
                MmapShard(path)
        path.write_bytes(with_lengths(4, 0))
        with MmapShard(path) as shard:
            self.assertEqual(shard.prompt_lens.tolist(), [4, 0])

    def test_a_set_is_of_shards_that_all_say_it_or_of_shards_that_do_not(self) -> None:
        without, with_them = self.shard(9, 12), self.with_prompts([9, 10], [3, 4])
        for paths, name in (([without, with_them], "p.e3hs"), ([with_them, without], "a.e3hs")):
            with self.subTest(name), self.assertRaisesRegex(ValueError, f"Shard header mismatch in .*{name}"):
                MmapShardDataset(paths)
        with MmapShardDataset([with_them, self.with_prompts([8, 30], [8, 25], name="q.e3hs")], max_seq_len=20, long_sequences="truncate") as ds:
            self.assertTrue(ds.knows_prompts)
            self.assertEqual([ds[i]["prompt_len"] for i in range(4)], [3, 4, 8, 20])

    def test_the_set_counts_the_chains_that_the_engine_would_draft(self) -> None:
        lengths, prompts = [9, 12, 8, 30, 5], [3, 0, 8, 25, 1]
        first = self.with_prompts(lengths[:3], prompts[:3])
        second = self.with_prompts(lengths[3:], prompts[3:], name="q.e3hs")
        for max_seq_len, policy in ((30, "error"), (20, "truncate"), (20, "skip"), (9, "truncate")):
            with MmapShardDataset([first, second], max_seq_len=max_seq_len, long_sequences=policy) as ds:
                read = [(min(n, max_seq_len), min(p, max_seq_len)) for n, p in zip(lengths, prompts) if n >= 8 and not (policy == "skip" and n > max_seq_len)]
                self.assertEqual(len(ds), len(read))
                for ahead in (1, 2, 5, 8, 40):
                    with self.subTest(max_seq_len=max_seq_len, policy=policy, ahead=ahead):
                        self.assertEqual(ds.chains(ahead), sum(max(n - ahead - max(p - 1, 0), 0) for n, p in read))
                        self.assertEqual(ds.chains(ahead, from_prompts=True), sum(max(n - ahead, 0) for n, _ in read))
        with MmapShardDataset([self.shard(9, 12, 3)]) as ds:  # Shards without the lengths: every row is one to draft from.
            self.assertEqual([ds.chains(ahead) for ahead in (1, 5, 9, 12)], [8 + 11, 4 + 7, 3, 0])
        with MmapShardDataset([self.shard(3)]) as ds:
            self.assertEqual((len(ds), ds.chains(1)), (0, 0))

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
    def test_a_batch_has_the_prompt_length_of_each_sequence(self) -> None:
        import torch

        with MmapShardDataset([self.with_prompts([9, 12], [3, 12])], return_torch=True) as ds:
            self.assertEqual((ds[0]["prompt_len"].dtype, int(ds[0]["prompt_len"])), (torch.int64, 3))
            batch = collate_trajectories_torch([ds[1], ds[0]])
        self.assertEqual((batch["prompt_len"].dtype, batch["prompt_len"].tolist()), (torch.int64, [12, 3]))
        with MmapShardDataset([self.shard(9, 12)], return_torch=True) as ds:
            items = [ds[0], ds[1]]
        self.assertEqual(collate_trajectories_torch(items)["prompt_len"].tolist(), [0, 0])
        for item in items:
            del item["prompt_len"]  # as whoever makes the sequences of a batch by hand
        self.assertEqual(collate_trajectories_torch(items)["prompt_len"].tolist(), [0, 0])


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
