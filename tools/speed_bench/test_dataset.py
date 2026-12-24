#!/usr/bin/env python3
"""dataset.py: files from a Hub that is a server of this test, masked rows, and what a run selects."""
import hashlib
import http.server
import json
import os
import re
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset  # noqa: E402
import fixture_rows  # noqa: E402
from dataset import DatasetError  # noqa: E402

REV = "0123456789abcdef0123456789abcdef01234567"


class Hub(http.server.BaseHTTPRequestHandler):
    """The two paths of the Hub that dataset.py asks for, for one split with one file."""

    files = {}  # path -> bytes that are served
    listed = {}  # path -> (size, sha256) that the listing claims
    hits = []

    def log_message(self, *_):
        pass

    def do_GET(self):
        Hub.hits.append(self.path)
        tree = re.fullmatch(rf"/api/datasets/{dataset.REPO}/tree/([0-9a-f]{{40}})/(.+)", self.path)
        resolve = re.fullmatch(rf"/datasets/{dataset.REPO}/resolve/([0-9a-f]{{40}})/(.+)", self.path)
        if tree:
            split = tree.group(2)
            body = json.dumps([{"type": "file", "path": p, "size": size, "lfs": {"oid": digest}} for p, (size, digest) in Hub.listed.items()
                               if p.startswith(split + "/")] + [{"type": "directory", "path": split + "/more", "size": 0}]).encode()
        elif resolve and resolve.group(2) in Hub.files:
            body = Hub.files[resolve.group(2)]
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class Fetch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.endpoint = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        data = fixture_rows.parquet("V1_SNAPPY_DICT")
        self.path = "throughput_1k/test-00000-of-00001.parquet"
        Hub.files = {self.path: data}
        Hub.listed = {self.path: (len(data), hashlib.sha256(data).hexdigest())}
        Hub.hits = []

    def fetch(self, split="throughput_1k"):
        return dataset.fetch(split, self.dir.name, revision=REV, endpoint=self.endpoint)

    def test_a_split_is_downloaded_once_into_the_cache_under_its_revision(self):
        files = self.fetch()
        local = os.path.join(self.dir.name, REV, self.path)
        self.assertEqual(files, [{"path": self.path, "bytes": 2951, "sha256": Hub.listed[self.path][1], "local": local}])
        self.assertEqual(len(dataset.load_rows([local])), 12)
        self.assertEqual(sum("/resolve/" in h for h in Hub.hits), 1)
        self.fetch()
        self.assertEqual(sum("/resolve/" in h for h in Hub.hits), 1, "a file that is there and right is not downloaded again")
        self.assertFalse([f for f in os.listdir(os.path.dirname(local)) if ".part" in f])

    def test_a_cached_file_that_was_changed_is_downloaded_again(self):
        self.fetch()
        local = os.path.join(self.dir.name, REV, self.path)
        with open(local, "r+b") as f:
            f.write(b"XXXX")
        # The clock of a file system can be too coarse to tell this write from the download a moment before.
        stat = os.stat(local)
        os.utime(local, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        self.fetch()
        self.assertEqual(sum("/resolve/" in h for h in Hub.hits), 2)
        self.assertEqual(dataset.sha256_of(local), Hub.listed[self.path][1])

    def test_a_download_that_is_not_what_the_revision_lists_is_refused_and_not_kept(self):
        Hub.files[self.path] = Hub.files[self.path][:-1] + b"Z"
        with self.assertRaises(DatasetError) as e:
            self.fetch()
        self.assertIn("but the revision lists 2951 bytes, SHA-256 " + Hub.listed[self.path][1], str(e.exception))
        self.assertFalse(os.path.exists(os.path.join(self.dir.name, REV, self.path)))

    def test_a_download_of_another_size_is_refused(self):
        Hub.files[self.path] += b"more"
        with self.assertRaises(DatasetError) as e:
            self.fetch()
        self.assertIn("downloaded 2955 bytes", str(e.exception))

    def test_a_split_without_files_and_an_unknown_split_are_errors(self):
        with self.assertRaises(DatasetError) as e:
            self.fetch("throughput_2k")
        self.assertIn("no Parquet file is listed for split 'throughput_2k'", str(e.exception))
        with self.assertRaises(DatasetError) as e:
            self.fetch("quantitative")
        self.assertIn("unknown split 'quantitative'", str(e.exception))

    def test_a_hub_that_is_not_there_is_an_error_that_names_the_address(self):
        with self.assertRaises(DatasetError) as e:
            dataset.fetch("throughput_1k", self.dir.name, revision=REV, endpoint="http://127.0.0.1:9")
        self.assertIn("http://127.0.0.1:9/api/datasets/nvidia/SPEED-Bench/tree/", str(e.exception))

    def test_the_pinned_revision_of_the_default_split_needs_no_listing(self):
        files = dataset.list_files("qualitative")
        self.assertEqual(files, [("qualitative/test-00000-of-00001.parquet", 363713, "bb5ddc59123d0d3aebfb5bd70654dd6b56dde00a44b27153f408616073d08afb")])
        self.assertEqual(len(dataset.REVISION), 40)

    def test_a_pinned_file_is_checked_against_its_pinned_digest(self):
        # The default split at the pinned revision, from this test's Hub: what it serves is not the pinned file.
        Hub.files = {"qualitative/test-00000-of-00001.parquet": fixture_rows.parquet("V1_SNAPPY_DICT")}
        with self.assertRaises(DatasetError) as e:
            dataset.fetch("qualitative", self.dir.name, endpoint=self.endpoint)
        self.assertIn("downloaded 2951 bytes", str(e.exception))
        self.assertIn("but the revision lists 363713 bytes", str(e.exception))
        self.assertFalse(any("/api/" in h for h in Hub.hits), "the pinned files need no listing")


class Rows(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def write(self, name, data):
        path = os.path.join(self.dir.name, name)
        with open(path, "wb" if isinstance(data, bytes) else "w") as f:
            f.write(data)
        return path

    def rows(self):
        return dataset.load_rows([self.write("t.parquet", fixture_rows.parquet("V1_SNAPPY_DICT"))])

    def test_rows_have_the_fields_of_the_dataset_and_know_whether_they_are_masked(self):
        rows = self.rows()
        self.assertEqual(set(rows[0]), {*dataset.FIELDS, "masked"})
        self.assertEqual([r["question_id"] for r in rows if r["masked"]], ["q07", "q10", "q11"])
        self.assertEqual(dataset.MASK, fixture_rows.MASK)

    def test_a_placeholder_in_any_turn_masks_a_row(self):
        self.assertTrue(dataset.is_masked(["fine", dataset.MASK]))
        self.assertTrue(dataset.is_masked([dataset.MASK + "\n\nSummarize:\n\n{article}"]))
        self.assertFalse(dataset.is_masked(["FULL BENCHMARK DATA", "fetched from the source"]))

    def test_masked_rows_are_counted_and_left_out(self):
        selected, counts = dataset.select(self.rows())
        self.assertEqual(list(selected), ["coding", "math", "writing"])
        self.assertEqual(counts["coding"], {"total": 4, "masked": 0, "resolved": 0, "unmasked": 4, "skipped_masked": 0, "selected": 4})
        self.assertEqual(counts["math"], {"total": 4, "masked": 2, "resolved": 0, "unmasked": 2, "skipped_masked": 2, "selected": 2})
        self.assertEqual(counts["writing"], {"total": 4, "masked": 1, "resolved": 0, "unmasked": 3, "skipped_masked": 1, "selected": 3})
        self.assertEqual([r["question_id"] for r in selected["math"]], ["q01", "q04"])
        self.assertEqual(dataset.totals(counts), {"total": 12, "masked": 3, "resolved": 0, "unmasked": 9, "skipped_masked": 3, "selected": 9})
        self.assertFalse(any(r["masked"] for rows in selected.values() for r in rows))

    def test_the_first_rows_of_each_category_are_taken_in_file_order(self):
        selected, counts = dataset.select(self.rows(), max_per_category=2)
        self.assertEqual({c: [r["question_id"] for r in rows] for c, rows in selected.items()},
                         {"coding": ["q00", "q03"], "math": ["q01", "q04"], "writing": ["q02", "q05"]})
        self.assertEqual([n["selected"] for n in counts.values()], [2, 2, 2])
        self.assertEqual(counts["coding"]["unmasked"], 4, "the cap changes what is sent, not what could be")

    def test_only_the_named_categories_run_and_an_unknown_one_is_an_error(self):
        selected, counts = dataset.select(self.rows(), categories=["writing", "coding"])
        self.assertEqual((list(selected), list(counts)), (["coding", "writing"], ["coding", "writing"]))
        with self.assertRaises(DatasetError) as e:
            dataset.select(self.rows(), categories=["coding", "poetry"])
        self.assertIn("unknown category poetry: the split has coding, math, writing", str(e.exception))

    def test_a_resolved_file_supplies_the_turns_of_masked_rows(self):
        lines = [
            {"question_id": "q07", "turns": ["What is 7 times 7?", "And 8 times 8?"]},
            # As AIPerf's prepare script writes a row: the user messages are its turns.
            {"question_id": "q11", "category": "writing", "messages": [{"role": "user", "content": "Summarize:\n\nA text."}]},
            {"question_id": "q10", "turns": [dataset.MASK]},  # still masked: resolves nothing
            {"question_id": "q00", "turns": ["another text for a row that was never masked"]},
            {"question_id": "q99", "turns": ["no such row"]},
        ]
        resolved = dataset.resolved_turns(self.write("r.jsonl", "".join(json.dumps(line) + "\n" for line in lines)))
        self.assertEqual(sorted(resolved), ["q00", "q07", "q11", "q99"])
        selected, counts = dataset.select(self.rows(), resolved=resolved)
        self.assertEqual(counts["math"], {"total": 4, "masked": 2, "resolved": 1, "unmasked": 3, "skipped_masked": 1, "selected": 3})
        self.assertEqual(counts["writing"], {"total": 4, "masked": 1, "resolved": 1, "unmasked": 4, "skipped_masked": 0, "selected": 4})
        math = {r["question_id"]: r for r in selected["math"]}
        self.assertEqual(math["q07"]["turns"], ["What is 7 times 7?", "And 8 times 8?"])
        self.assertTrue(math["q07"]["resolved"])
        self.assertEqual(selected["coding"][0]["turns"], fixture_rows.rows()[0]["turns"], "a row that was not masked keeps the text of the Hub")
        self.assertEqual(selected["writing"][-1]["turns"], ["Summarize:\n\nA text."])

    def test_rows_of_a_jsonl_file_load_like_those_of_the_hub(self):
        text = "".join(json.dumps(r) + "\n" for r in fixture_rows.rows()) + "\n"
        rows = dataset.load_rows([self.write("rows.jsonl", text)])
        self.assertTrue(rows == self.rows())

    def test_two_files_are_one_table(self):
        a = [dict(r) for r in fixture_rows.rows()[:5]]
        b = [dict(r) for r in fixture_rows.rows()[5:]]
        paths = [self.write(f"{n}.jsonl", "".join(json.dumps(r) + "\n" for r in part)) for n, part in (("a", a), ("b", b))]
        self.assertEqual([r["question_id"] for r in dataset.load_rows(paths)], [f"q{i:02d}" for i in range(12)])

    def test_bad_rows_are_errors_that_name_their_place(self):
        for row, what in (
            ({"category": "c", "turns": ["x"]}, "`question_id` and `category` have to be non-empty strings"),
            ({"question_id": "a", "category": "c", "turns": []}, "`turns` has to be a list of at least one string"),
            ({"question_id": "a", "category": "c", "turns": ["x", 3]}, "`turns` has to be a list of at least one string"),
            ({"question_id": "a", "category": "c"}, "`turns` has to be a list of at least one string"),
        ):
            with self.assertRaises(DatasetError) as e:
                dataset.load_rows([self.write("bad.jsonl", json.dumps(row) + "\n")])
            self.assertIn("bad.jsonl: row 0: " + what, str(e.exception))
        twice = json.dumps({"question_id": "a", "category": "c", "turns": ["x"]}) + "\n"
        with self.assertRaises(DatasetError) as e:
            dataset.load_rows([self.write("twice.jsonl", twice * 2)])
        self.assertIn("row 1: question_id 'a' comes twice", str(e.exception))
        with self.assertRaises(DatasetError) as e:
            dataset.load_rows([self.write("text.jsonl", "{\n")])
        self.assertIn("text.jsonl:1: not JSON", str(e.exception))
        with self.assertRaises(DatasetError) as e:
            dataset.load_rows([self.write("broken.parquet", b"PAR1 but no more")])
        self.assertIn("not a Parquet file", str(e.exception))

    def test_a_row_without_the_optional_fields_has_them_as_none(self):
        rows = dataset.load_rows([self.write("few.jsonl", json.dumps({"question_id": "a", "category": "c", "turns": ["x", "y"]}) + "\n")])
        self.assertEqual(rows, [{"question_id": "a", "category": "c", "sub_category": None, "turns": ["x", "y"], "source": None, "src_id": None,
                                 "difficulty": None, "multiturn": True, "masked": False}])


class Names(unittest.TestCase):
    def test_the_splits_and_categories_of_the_benchmark(self):
        self.assertEqual(len(dataset.SPLITS), 7)
        self.assertEqual(len(dataset.QUALITATIVE_CATEGORIES), 11)
        self.assertEqual(len(dataset.THROUGHPUT_CATEGORIES), 3)
        self.assertEqual(sorted(dataset.QUALITATIVE_CATEGORIES), list(dataset.QUALITATIVE_CATEGORIES))


if __name__ == "__main__":
    unittest.main()
