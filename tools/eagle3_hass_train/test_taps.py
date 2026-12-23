"""taps.py against SPK3TAPS files that are built here byte by byte from the documented format (NumPy only).

The format is that of crates/sparkplug-eagle3/src/export.rs. `tap_file` below packs it with struct, without the module
under test, so the reader is held against the layout and not against its own writer. test_convert_taps.py holds the same
bytes against what the engine writes.
"""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from taps import FLAG_F16_LOGITS, FLAG_UNIT_RMS, TapHeader, TapsError, TapShardReader, read_tap_header, write_tap_shard  # noqa: E402

D, K, VOCAB = 8, 4, 50
LAYERS = (2, 20, 39)
Seq = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # tokens u32 [L], taps u16 [L, 3, d], ids u32 [L, K], logits u16 [L, K]


def bf16(values: Any) -> np.ndarray:
    """The BF16 bit patterns of values that BF16 has, or the nearest below in magnitude."""
    return (np.asarray(values, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def sequence(rng: np.random.Generator, length: int, d: int = D, k: int = K, vocab: int = VOCAB, f16: bool = False) -> Seq:
    """A sequence as a trunk might leave it: the best token of each row is the next one of the sequence."""
    tokens = rng.integers(0, vocab, length + 1, dtype=np.uint32)
    taps = bf16(rng.standard_normal((length, 3, d)) * rng.uniform(0.1, 30, (length, 3, 1)))
    ids = np.stack([np.concatenate([[nxt], rng.permutation(np.setdiff1d(np.arange(vocab), [nxt]))[: k - 1]]) for nxt in tokens[1:]]).astype(np.uint32)
    values = -np.sort(-rng.uniform(-8, 12, (length, k)).astype(np.float32), axis=1)
    values[:, -1] = np.where(rng.random(length) < 0.3, -np.inf, values[:, -1])
    return tokens[:-1], taps, ids, values.astype(np.float16).view(np.uint16) if f16 else bf16(values)


def header_bytes(sequences: int, tokens: int, d: int = D, k: int = K, vocab: int = VOCAB, flags: int = 0, version: int = 1, n_taps: int = 3, layers: Sequence[int] = LAYERS, magic: bytes = b"SPK3TAPS") -> bytes:
    return struct.pack("<8sHHH3HIIIQQ", magic, version, flags, n_taps, *layers, d, k, vocab, sequences, tokens)


def tap_file(seqs: Sequence[Seq], **header: Any) -> bytes:
    """The bytes of a shard: the header, then for each sequence its length, tokens, taps, ids and logits."""
    out = [header_bytes(len(seqs), sum(len(s[0]) for s in seqs), **header)]
    for tokens, taps, ids, logits in seqs:
        out += [struct.pack("<I", len(tokens)), tokens.astype("<u4").tobytes(), taps.astype("<u2").tobytes(), ids.astype("<u4").tobytes(), logits.astype("<u2").tobytes()]
    return b"".join(out)


ROW = 4 + 2 * 3 * D + 6 * K


class _WithFiles(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.rng = np.random.default_rng(7)
        self.seqs = [sequence(self.rng, n) for n in (3, 1, 6)]

    def file(self, raw: bytes, name: str = "shard_000000.spk3taps") -> Path:
        path = self.dir / name
        path.write_bytes(raw)
        return path

    def refused(self, raw: bytes) -> str:
        with self.assertRaises(TapsError) as caught:
            with TapShardReader(self.file(raw)) as reader:
                for seq in reader:
                    seq.check()
        message = str(caught.exception)
        self.assertTrue(message.startswith(f"{self.dir / 'shard_000000.spk3taps'}: "), message)
        return message


class TestReader(_WithFiles):
    def test_a_shard_is_read_as_it_was_written(self) -> None:
        with TapShardReader(self.file(tap_file(self.seqs))) as reader:
            self.assertEqual(reader.header, TapHeader(LAYERS, D, K, VOCAB, False, False, 3, 10))
            self.assertEqual((len(reader), reader.lengths), (3, [3, 1, 6]))
            self.assertEqual((reader.header.row_bytes, reader.header.file_bytes), (ROW, 48 + 3 * 4 + 10 * ROW))
            for seq, (tokens, taps, ids, logits) in zip(reader, self.seqs):
                seq.check()
                n = len(seq)
                self.assertEqual(n, len(tokens))
                self.assertEqual((seq.tokens(0, n).dtype, seq.taps_bits(0, n).dtype, seq.teacher_ids(0, n).dtype, seq.teacher_logits(0, n).dtype), (np.uint32, np.uint16, np.uint32, np.float32))
                np.testing.assert_array_equal(seq.tokens(0, n), tokens)
                np.testing.assert_array_equal(seq.taps_bits(0, n), taps)
                np.testing.assert_array_equal(seq.teacher_ids(0, n), ids)
                np.testing.assert_array_equal(seq.teacher_logits(0, n).view(np.uint32) >> 16, logits)
                # A block of rows is those rows
                if n > 2:
                    np.testing.assert_array_equal(seq.taps_bits(1, n - 1), taps[1 : n - 1])
                    np.testing.assert_array_equal(seq.teacher_ids(2, n), ids[2:])
            self.assertEqual(reader[2].index, 2)

    def test_the_layout_is_the_documented_one_byte_for_byte(self) -> None:
        """One sequence of one row, written out by hand."""
        raw = (
            b"SPK3TAPS" + bytes([1, 0, 2, 0, 3, 0]) + bytes([2, 0, 20, 0, 39, 0])  # magic, version, flags (FP16 logits), taps, layers
            + bytes([1, 0, 0, 0, 2, 0, 0, 0, 9, 0, 0, 0])  # d = 1, K = 2, vocab = 9
            + bytes([1, 0, 0, 0, 0, 0, 0, 0]) * 2  # one sequence, one token
            + bytes([1, 0, 0, 0])  # its length
            + bytes([7, 0, 0, 0])  # token 7
            + bytes([0x80, 0x3F, 0x00, 0xC0, 0x00, 0x00])  # taps 1.0, -2.0, 0.0 in BF16
            + bytes([8, 0, 0, 0, 3, 0, 0, 0])  # the teacher's tokens 8 and 3
            + bytes([0x00, 0x3E, 0x00, 0xFC])  # their logits 1.5 and -inf in FP16
        )
        with TapShardReader(self.file(raw)) as reader:
            self.assertEqual(reader.header, TapHeader((2, 20, 39), 1, 2, 9, False, True, 1, 1))
            self.assertEqual(reader.header.pack(), raw[:48])
            seq = reader[0]
            self.assertEqual(seq.tokens(0, 1).tolist(), [7])
            self.assertEqual((seq.taps_bits(0, 1).astype(np.uint32) << 16).view(np.float32).tolist(), [[[1.0], [-2.0], [0.0]]])
            self.assertEqual(seq.teacher_ids(0, 1).tolist(), [[8, 3]])
            self.assertEqual(seq.teacher_logits(0, 1).tolist(), [[1.5, -np.inf]])

    def test_the_writer_writes_what_the_format_says(self) -> None:
        header = TapHeader(LAYERS, D, K, VOCAB, False, False, 0, 0)
        path = write_tap_shard(self.dir / "w.spk3taps", header, self.seqs)
        self.assertEqual(path.read_bytes(), tap_file(self.seqs))
        f16 = [sequence(self.rng, 2, f16=True)]
        path = write_tap_shard(self.dir / "f.spk3taps", TapHeader(LAYERS, D, K, VOCAB, True, True, 9, 9), f16)
        self.assertEqual(path.read_bytes(), tap_file(f16, flags=FLAG_UNIT_RMS | FLAG_F16_LOGITS))

    def test_logits_in_fp16_are_the_same_numbers(self) -> None:
        seqs = [sequence(self.rng, 5, f16=True)]
        with TapShardReader(self.file(tap_file(seqs, flags=FLAG_F16_LOGITS))) as reader:
            self.assertTrue(reader.header.f16_logits and not reader.header.unit_rms)
            np.testing.assert_array_equal(reader[0].teacher_logits(0, 5), seqs[0][3].view(np.float16).astype(np.float32))
            reader[0].check()

    def test_a_shard_without_sequences_is_one(self) -> None:
        with TapShardReader(self.file(header_bytes(0, 0))) as reader:
            self.assertEqual((len(reader), reader.lengths, list(reader)), (0, [], []))

    def test_a_closed_reader_keeps_its_lengths_and_maps_again_when_asked(self) -> None:
        reader = TapShardReader(self.file(tap_file(self.seqs)))
        reader.close()
        self.assertEqual(reader.lengths, [3, 1, 6])
        np.testing.assert_array_equal(reader[1].tokens(0, 1), self.seqs[1][0])
        reader.close()
        # A file that changed since its lengths were read is not read by them
        with reader.path.open("ab") as f:
            f.write(b"\x00")
        with self.assertRaisesRegex(TapsError, "something follows its last sequence"):
            reader[0]


class TestRefusals(_WithFiles):
    def test_a_header_that_is_none(self) -> None:
        for raw, want in (
            (b"", "0 bytes are no SPK3TAPS header, which has 48"),
            (tap_file(self.seqs)[:47], "47 bytes are no SPK3TAPS header"),
            (tap_file(self.seqs, magic=b"SPK3TAPZ"), "begins with b'SPK3TAPZ' and not with b'SPK3TAPS': it is no SPK3TAPS file"),
            (b"E3HS" + bytes(60), "it is no SPK3TAPS file"),
            (tap_file(self.seqs, version=2), "SPK3TAPS version 2, and this reads version 1"),
            (tap_file(self.seqs, version=0), "SPK3TAPS version 0"),
            (tap_file(self.seqs, flags=4), "flags 0x0004 have bits that version 1 does not know"),
            (tap_file(self.seqs, flags=0x8001), "flags 0x8001 have bits"),
            (tap_file(self.seqs, n_taps=2), "2 taps, and SPK3TAPS version 1 has three"),
            (tap_file(self.seqs, layers=(2, 2, 39)), "tap layers (2, 2, 39) are not strictly increasing"),
            (tap_file(self.seqs, layers=(20, 2, 39)), "are not strictly increasing"),
            (tap_file(self.seqs, d=0), "hidden size 0, top_k 4 and a vocabulary of 50: no trunk has these"),
            (tap_file(self.seqs, k=0), "hidden size 8, top_k 0"),
            (tap_file(self.seqs, k=51), "top_k 51 and a vocabulary of 50"),
            (header_bytes(3, 2), "3 sequences cannot have 2 tokens"),
            (header_bytes(0, 1), "0 sequences cannot have 1 tokens"),
            (header_bytes(1, 2**32), "1 sequences cannot have 4294967296 tokens"),
        ):
            with self.subTest(want):
                self.assertIn(want, self.refused(raw))
                with self.assertRaisesRegex(TapsError, "^somewhere: "):
                    read_tap_header(raw[:48], "somewhere")

    def test_a_file_that_is_cut_off_or_goes_on(self) -> None:
        raw = tap_file(self.seqs)
        for cut, want in (
            (raw[:-1], f"{len(raw) - 1} bytes, and its header makes it {len(raw)} (3 sequences, 10 tokens of {ROW} bytes each): it is cut off"),
            (raw[: len(raw) - ROW], "it is cut off"),
            (raw[:48], "48 bytes, and its header makes it"),
            (raw[:49], "it is cut off"),
            (raw + b"\x00", "something follows its last sequence"),
            (raw + raw[48:], "something follows its last sequence"),
        ):
            with self.subTest(want, size=len(cut)):
                self.assertIn(want, self.refused(cut))

    def test_a_file_cut_anywhere_is_refused(self) -> None:
        raw = tap_file(self.seqs)
        for size in sorted({*range(0, 60), *self.rng.integers(60, len(raw), 60).tolist(), len(raw) - 1}):
            with self.subTest(size=size):
                self.refused(raw[:size])

    def test_lengths_that_do_not_add_up(self) -> None:
        raw = bytearray(tap_file(self.seqs))
        second = 48 + 4 + 3 * ROW  # where the length of the second sequence is
        self.assertEqual(struct.unpack_from("<I", raw, second), (1,))
        for at, length, want in (
            (48, 0, "sequence 0 at byte 48 has a length of 0, with 10 tokens left for 3 sequences: the file is damaged"),
            (48, 4, f"sequence 1 at byte {48 + 4 + 4 * ROW} has a length of"),  # the next finds no length where it looks
            (48, 9, "sequence 0 at byte 48 has a length of 9, with 10 tokens left for 3 sequences"),
            (48, 11, "sequence 0 at byte 48 has a length of 11"),
            (48, 2**32 - 1, "has a length of 4294967295"),
            (second, 0, f"sequence 1 at byte {second} has a length of 0, with 7 tokens left for 2 sequences"),
            (second, 7, f"sequence 1 at byte {second} has a length of 7, with 7 tokens left for 2 sequences"),
        ):
            with self.subTest(at=at, length=length):
                damaged = bytearray(raw)
                struct.pack_into("<I", damaged, at, length)
                message = self.refused(bytes(damaged))
                self.assertIn(want, message)
                self.assertIn("the file is damaged", message)

    def test_the_last_sequence_takes_all_tokens_that_are_left(self) -> None:
        raw = bytearray(tap_file(self.seqs))
        last = 48 + 4 + 3 * ROW + 4 + ROW
        for length in (5, 7):
            struct.pack_into("<I", raw, last, length)
            self.assertIn(f"sequence 2 at byte {last} has a length of {length}, with 6 tokens left for 1 sequences", self.refused(bytes(raw)))

    def damaged(self, seq: int, column: int, where: Tuple[int, ...], value: int, **header: Any) -> str:
        seqs = [tuple(np.array(a) for a in s) for s in self.seqs]
        seqs[seq][column][where] = value
        return self.refused(tap_file(seqs, **header))  # type: ignore[arg-type]

    def test_values_that_no_writer_leaves(self) -> None:
        for name, args, want in (
            ("a token", (0, 0, (2,), VOCAB), f"sequence 0, row 2: token {VOCAB} is outside the vocabulary of {VOCAB}"),
            ("a token", (2, 0, (0,), 2**32 - 1), "sequence 2, row 0: token 4294967295 is outside the vocabulary"),
            ("a teacher's token", (2, 2, (5, 3), VOCAB + 1), f"sequence 2, row 5: teacher's token {VOCAB + 1} is outside the vocabulary of {VOCAB}"),
            ("a NaN logit", (1, 3, (0, 1), 0x7FC0), "sequence 1, row 0: a teacher logit is NaN"),
            ("a NaN logit with a sign", (2, 3, (4, 0), 0xFF81), "sequence 2, row 4: a teacher logit is NaN"),
            ("an infinite tap", (0, 1, (1, 0, 3), 0x7F80), "sequence 0, row 1: the tap of layer 2 holds inf, and taps are finite"),
            ("a tap of minus infinity", (2, 1, (3, 1, 0), 0xFF80), "sequence 2, row 3: the tap of layer 20 holds -inf, and taps are finite"),
            ("a NaN tap", (2, 1, (5, 2, 7), 0x7FC0), "sequence 2, row 5: the tap of layer 39 holds nan, and taps are finite"),
            ("a logit above the best", (2, 3, (1, 1), int(bf16(100.0))), "sequence 2, row 1: the teacher's logits are not best first"),
        ):
            with self.subTest(name):
                self.assertIn(want, self.damaged(*args))

    def test_what_is_a_nan_goes_by_the_type_of_the_logits(self) -> None:
        # 0x7E00 is a NaN in FP16, and a number in BF16: 2**125
        self.assertIn("a teacher logit is NaN", self.damaged(0, 3, (0, 0), 0x7E00, flags=FLAG_F16_LOGITS))
        seqs = [tuple(np.array(a) for a in s) for s in self.seqs]
        seqs[0][3][0, 0] = 0x7E00
        with TapShardReader(self.file(tap_file(seqs))) as reader:  # type: ignore[arg-type]
            reader[0].check()
            self.assertEqual(float(reader[0].teacher_logits(0, 1)[0, 0]), 2.0**125)

    def test_minus_infinity_is_a_logit_and_equal_logits_are_in_order(self) -> None:
        seqs = [tuple(np.array(a) for a in s) for s in self.seqs]
        seqs[0][3][1] = [int(bf16(2.0)), int(bf16(2.0)), 0xFF80, 0xFF80]
        with TapShardReader(self.file(tap_file(seqs))) as reader:  # type: ignore[arg-type]
            reader[0].check()
            self.assertEqual(reader[0].teacher_logits(1, 2).tolist(), [[2.0, 2.0, -np.inf, -np.inf]])

    def test_a_block_is_checked_and_not_the_rows_around_it(self) -> None:
        seqs = [tuple(np.array(a) for a in s) for s in self.seqs]
        seqs[2][1][4, 0, 0] = 0x7F80
        with TapShardReader(self.file(tap_file(seqs))) as reader:  # type: ignore[arg-type]
            reader[0].check(), reader[1].check()
            reader[2].check(0, 4), reader[2].check(5, 6)
            reader[2].tokens(0, 6), reader[2].teacher_ids(0, 6), reader[2].teacher_logits(0, 6)
            with self.assertRaisesRegex(TapsError, "sequence 2, row 4"):
                reader[2].check(3, 6)

    def test_every_error_is_one_of_the_file(self) -> None:
        """Bytes that are changed anywhere give a TapsError or a shard that reads: nothing else is raised."""
        raw = tap_file(self.seqs)
        read = 0
        for _ in range(300):
            damaged = bytearray(raw)
            for at in self.rng.integers(0, len(raw), int(self.rng.integers(1, 4))):
                damaged[at] = int(self.rng.integers(0, 256))
            try:
                with TapShardReader(self.file(bytes(damaged))) as reader:
                    for seq in reader:
                        seq.check()
                read += 1
            except TapsError:
                pass
        self.assertGreater(read, 0)  # the format has no checksum: most changed taps are still numbers


if __name__ == "__main__":
    unittest.main()
