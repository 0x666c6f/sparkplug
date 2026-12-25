#!/usr/bin/env python3
"""parquet_lite.py against files that pyarrow wrote, and against bytes that are not what they should be."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixture_rows  # noqa: E402
import parquet_lite  # noqa: E402
from parquet_lite import ParquetError, Unsupported, _hybrid, _Thrift, snappy_decompress  # noqa: E402


def varint(n):
    out = bytearray()
    while n >= 0x80:
        out.append(n & 0x7F | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


class Files(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def write(self, data, name="t.parquet"):
        path = os.path.join(self.dir.name, name)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def test_a_snappy_file_with_dictionaries_reads_as_its_rows(self):
        rows = parquet_lite.read_rows(self.write(fixture_rows.parquet("V1_SNAPPY_DICT")))
        self.assertEqual(len(rows), 12)
        self.assertTrue(rows == fixture_rows.rows(), "the rows differ from what was written")

    def test_pages_of_version_2_without_dictionaries_in_three_row_groups_read_the_same(self):
        rows = parquet_lite.read_rows(self.write(fixture_rows.parquet("V2_GZIP_PLAIN")))
        self.assertTrue(rows == fixture_rows.rows(), "the rows differ from what was written")

    def test_nulls_lists_and_booleans_keep_their_types(self):
        rows = parquet_lite.read_rows(self.write(fixture_rows.parquet("V1_SNAPPY_DICT")))
        self.assertIsNone(rows[1]["sub_category"])
        self.assertEqual(rows[0]["sub_category"], "sub0")
        self.assertEqual([len(r["turns"]) for r in rows[:6]], [1, 2, 1, 1, 1, 3])
        self.assertEqual([r["multiturn"] for r in rows[:6]], [False, True, False, False, False, True])
        self.assertIs(type(rows[0]["multiturn"]), bool)

    def test_what_is_no_parquet_file_is_refused_by_name(self):
        for data in (b"", b"PAR1", b"not a parquet file at all", b"PAR1" + b"\0" * 20 + b"PARX"):
            with self.assertRaises(ParquetError) as e:
                parquet_lite.read_rows(self.write(data))
            self.assertIn("not a Parquet file", str(e.exception))

    def test_a_footer_longer_than_the_file_is_refused(self):
        data = bytearray(fixture_rows.parquet("V1_SNAPPY_DICT"))
        data[-8:-4] = (len(data) * 2).to_bytes(4, "little")
        with self.assertRaises(ParquetError) as e:
            parquet_lite.read_rows(self.write(bytes(data)))
        self.assertIn("longer than the file", str(e.exception))

    def test_a_damaged_file_fails_with_a_parquet_error_wherever_the_damage_is(self):
        good = fixture_rows.parquet("V1_SNAPPY_DICT")
        size = int.from_bytes(good[-8:-4], "little")
        # Every seventh byte of the pages and of the metadata in turn, set to another value: an error of this module
        # or rows, never another exception and never a loop without end.
        refused = 0
        for at in range(4, len(good) - 8, 7):
            data = bytearray(good)
            data[at] ^= 0xFF
            try:
                rows = parquet_lite.read_rows(self.write(bytes(data)))
                self.assertEqual(len(rows), 12)
            except ParquetError:
                refused += 1
        self.assertGreater(refused, 20)
        self.assertGreater(size, 0)

    def test_a_short_category_page_cannot_supply_default_indices(self):
        data = bytearray(fixture_rows.parquet("V1_SNAPPY_DICT"))
        size = int.from_bytes(data[-8:-4], "little")
        footer = _Thrift(memoryview(data)[-8 - size:-8]).struct()
        start = next(c[3][9] for c in footer[4][0][1] if c[3][3] == [b"category"])
        # Uncompressed data page. Shorten both sizes from eight to six, or just the decoded size.
        self.assertEqual(data[start:start + 6], bytes.fromhex("150615101510"))
        for stored in (12, 16):
            data[start + 3], data[start + 5] = 12, stored
            with self.subTest(stored=stored), self.assertRaises(ParquetError):
                parquet_lite.read_rows(self.write(data))

    def test_the_decoded_page_must_match_its_size(self):
        data = bytearray(fixture_rows.parquet("V1_SNAPPY_DICT"))
        data[7] += 2  # Increase the first dictionary page's decoded size by one.
        with self.assertRaises(ParquetError):
            parquet_lite.read_rows(self.write(data))

    def test_values_must_fit_their_section(self):
        for data, end in [(b"\x02", 1), (b"\x02\x01", 1), (b"\x03\xff", 1), (b"\x03", 2)]:
            with self.subTest(data=data), self.assertRaises(ParquetError):
                _hybrid(data, 0, end, 1, 1)
        for kind in (0, 6):
            with self.subTest(kind=kind), self.assertRaises(ParquetError):
                parquet_lite._plain(b"", 0, kind, 1, False)

    def test_a_truncated_file_is_refused(self):
        good = fixture_rows.parquet("V1_SNAPPY_DICT")
        for cut in (100, len(good) // 2, len(good) - 9):
            with self.assertRaises(ParquetError):
                parquet_lite.read_rows(self.write(good[:cut] + good[-8:]))


class Snappy(unittest.TestCase):
    def test_literals_and_copies(self):
        # "abcd" as a literal, then 8 bytes copied from 4 back (an overlap), then a copy with a 2-byte offset.
        block = varint(16) + bytes([3 << 2]) + b"abcd" + bytes([(8 - 4) << 2 | 1, 4]) + bytes([(4 - 1) << 2 | 2, 12, 0])
        self.assertEqual(snappy_decompress(block), b"abcdabcdabcdabcd")

    def test_a_long_literal_has_its_length_in_the_bytes_after_the_tag(self):
        text = bytes(range(256)) * 2
        block = varint(len(text)) + bytes([61 << 2]) + (len(text) - 1).to_bytes(2, "little") + text
        self.assertEqual(snappy_decompress(block), text)

    def test_an_overlapping_copy_repeats_the_last_bytes(self):
        block = varint(11) + bytes([1 << 2]) + b"xy" + bytes([(9 - 4) << 2 | 1, 2])
        self.assertEqual(snappy_decompress(block), b"xyxyxyxyxyx")

    def test_a_short_copy_offset_is_not_zero_extended(self):
        for kind, short, size in [(1, b"", 5), (2, b"\x01", 2), (3, b"\x01\0\0", 2)]:
            with self.subTest(kind=kind), self.assertRaises(ParquetError):
                snappy_decompress(varint(size) + b"\0a" + bytes([kind]) + short)

    def test_bad_blocks_are_refused(self):
        for block, what in (
            (b"", "without its length"),
            (varint(4) + bytes([3 << 2]) + b"ab", "past the end"),
            (varint(4) + bytes([0 << 2 | 1, 9]), "before the start"),
            (varint(9) + bytes([3 << 2]) + b"abcd", "says it has 9"),
        ):
            with self.assertRaises(ParquetError) as e:
                snappy_decompress(block)
            self.assertIn(what, str(e.exception))


class Hybrid(unittest.TestCase):
    def test_runs_and_packed_groups(self):
        # Three times 5 as a run, then one packed group of eight values of 3 bits: 0..7.
        packed = sum(v << (3 * i) for i, v in enumerate(range(8))).to_bytes(3, "little")
        buf = bytes([3 << 1, 5]) + bytes([1 << 1 | 1]) + packed
        self.assertEqual(_hybrid(buf, 0, len(buf), 3, 11), [5, 5, 5, 0, 1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(_hybrid(buf, 0, len(buf), 3, 5), [5, 5, 5, 0, 1], "a packed group may hold more values than are asked for")

    def test_a_width_of_zero_needs_no_bytes(self):
        self.assertEqual(_hybrid(b"", 0, 0, 0, 4), [0, 0, 0, 0])

    def test_too_few_values_are_an_error(self):
        with self.assertRaises(ParquetError):
            _hybrid(bytes([2 << 1, 1]), 0, 2, 1, 3)


class Thrift(unittest.TestCase):
    def test_a_struct_with_every_kind_of_field(self):
        # 1: i32 -3; 2: binary "ab"; 3: list<i64> [1, 2]; 4: true; 5: struct {1: i16 7}; 20: i64 300 (a long field id)
        buf = (bytes([0x15, 5]) + bytes([0x18, 2]) + b"ab" + bytes([0x19, 0x26, 2, 4]) + bytes([0x11]) + bytes([0x1C, 0x14, 14, 0])
               + bytes([0x06, 40]) + varint(600) + bytes([0]))
        self.assertEqual(_Thrift(buf).struct(), {1: -3, 2: b"ab", 3: [1, 2], 4: True, 5: {1: 7}, 20: 300})

    def test_metadata_that_end_early_are_refused(self):
        with self.assertRaises(ParquetError):
            _Thrift(bytes([0x15])).struct()
        with self.assertRaises(ParquetError):
            _Thrift(bytes([0x18, 9]) + b"ab").struct()


class Left(unittest.TestCase):
    def test_what_the_reader_leaves_out_has_an_error_of_its_own(self):
        self.assertTrue(issubclass(Unsupported, ParquetError))
        with self.assertRaises(Unsupported) as e:
            parquet_lite._decompress(4, b"", 0)
        self.assertIn("BROTLI", str(e.exception))


if __name__ == "__main__":
    unittest.main()
