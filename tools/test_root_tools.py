#!/usr/bin/env python3
"""Tests of the scripts directly under tools/: they refuse input that they could only misread, a failure has an exit
status and leaves the files that were there, and no figure is that of something else. tools/ci/test_analysis.py has
their figures on whole input; here are the ways in which input, options and tools go wrong.

Offline, standard library only, no GPU: the checkpoints are toys with holes for payloads, and torch, numpy,
mistral_common and the CUDA toolkit are stand-ins.

Usage:
    python3 -IB tools/test_root_tools.py
"""
import base64
import contextlib
import errno
import importlib
import io
import json
import math
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import byte_budget  # noqa: E402
import ckpt_inventory  # noqa: E402
import dead_units  # noqa: E402
import ptxas_spill_audit as audit  # noqa: E402
import roofline_200tps as roofline  # noqa: E402

SHARD = "consolidated-00001-of-00001.safetensors"
FULL = mock.patch("os.replace", side_effect=OSError(errno.ENOSPC, "No space left on device"))


def run(tool, *args, stdout=None):
    """(exit status, standard output, standard error) of a script."""
    out, err, status = stdout or io.StringIO(), io.StringIO(), 0
    with mock.patch.object(sys, "argv", [tool.__name__, *map(str, args)]), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            tool.main()
        except SystemExit as e:
            status = e.code or 0
            if isinstance(status, str):  # as the interpreter ends
                print(status, file=sys.stderr)
                status = 1
    return status, out.getvalue(), err.getvalue()


def shard(path, header, data=b"", length=None):
    """Writes a SafeTensors file with this header, whatever it says, and these bytes behind it, or a hole of so many."""
    text = header if isinstance(header, bytes) else json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text) if length is None else length) + text)
        if isinstance(data, int):
            f.truncate(f.tell() + data)
        else:
            f.write(data)


def laid_out(tensors):
    """The header of {name: (type, shape)}, the tensors one after another, and the bytes that they take."""
    header, end = {}, 0
    for name, (dtype, shape) in tensors.items():
        begin, end = end, end + math.prod(shape) * ckpt_inventory.ITEM[dtype]
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [begin, end]}
    return header, end


class Files(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name).resolve()

    def refused(self, tool, *args, says, status=1):
        """Asserts that a call ends with this status and message, and without a figure."""
        got, out, err = run(tool, *args)
        self.assertEqual((got, out), (status, ""), err)
        self.assertIn(says, err)


class WrittenWhole(Files):
    """`write_whole`, with which the inventory, the spill audit and the golden corpus write their files."""

    def setUp(self):
        super().setUp()
        self.path = self.root / "out.json"

    def test_a_file_is_replaced_and_keeps_its_permissions(self):
        self.path.write_text("the old one, which is longer")
        self.path.chmod(0o604)
        ckpt_inventory.write_whole(self.path, "the new one …")
        self.assertEqual((self.path.read_text(encoding="utf-8"), stat.S_IMODE(self.path.stat().st_mode)), ("the new one …", 0o604))
        self.assertEqual(os.listdir(self.root), ["out.json"])

    def test_a_new_file_has_the_permissions_of_any_new_file(self):
        self.addCleanup(os.umask, os.umask(0o027))
        ckpt_inventory.write_whole(str(self.path), "new")
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o640)

    def test_a_write_that_is_cut_short_leaves_the_old_file_and_nothing_else(self):
        full = OSError(errno.ENOSPC, "No space left on device")
        for call, error in (("os.fsync", full), ("os.replace", full), ("os.fsync", KeyboardInterrupt())):
            for before in ({"out.json": "old"}, {}):
                with self.subTest(call, error=error, before=before):
                    self.path.unlink(missing_ok=True)
                    for name, text in before.items():
                        (self.root / name).write_text(text)
                    with mock.patch(call, side_effect=error), self.assertRaises(type(error)):
                        ckpt_inventory.write_whole(self.path, "new")
                    self.assertEqual({p.name: p.read_text() for p in self.root.iterdir()}, before)

    def test_a_link_stays_and_leads_to_the_new_file(self):
        (self.root / "real").mkdir()
        target = self.root / "real/there.json"
        target.write_text("old")
        self.path.symlink_to("real/there.json")
        ckpt_inventory.write_whole(self.path, "new")
        self.assertEqual((self.path.is_symlink(), target.read_text(), os.listdir(target.parent)), (True, "new", ["there.json"]))

    def test_a_pipe_is_written_and_not_replaced(self):
        os.mkfifo(self.path)
        got = []
        reader = threading.Thread(target=lambda: got.append(self.path.read_text()), daemon=True)
        reader.start()
        ckpt_inventory.write_whole(self.path, "new")
        reader.join(10)
        self.assertEqual((got, stat.S_ISFIFO(self.path.stat().st_mode)), (["new"], True))


class Json(Files):
    def test_what_is_no_json_is_refused_by_its_name(self):
        path = self.root / "x.json"
        for text, says in ((b'{"a": 1', "Expecting"), (b"\xff\xfe", "utf-8"), (b"[NaN]", "NaN is not JSON"), (b"[-Infinity]", "-Infinity is not JSON"), (None, "No such file or directory")):
            path.unlink(missing_ok=True)
            if text is not None:
                path.write_bytes(text)
            with self.subTest(text), self.assertRaises(SystemExit) as e:
                ckpt_inventory.read_json(path)
            self.assertTrue(e.exception.code.startswith(f"{path}: ") and says in e.exception.code, e.exception.code)


class Inventory(Files):
    def test_a_header_has_to_describe_its_file(self):
        t = lambda begin, end, **of: {"dtype": "U8", "shape": [end - begin], "data_offsets": [begin, end], **of}
        no_tensor, no_header = "is not described by a type, a shape and two offsets", "not the header of a SafeTensors file"
        for why, header, data, says in (
            ("a name comes twice", b'{"a": {"dtype":"U8","shape":[4],"data_offsets":[0,4]}, "a": {"dtype":"U8","shape":[2],"data_offsets":[4,6]}}', 6, "a is there twice"),
            ("two tensors overlap", {"a": t(0, 8), "b": t(4, 12)}, 12, "b begins at byte"),
            ("a hole between two", {"a": t(0, 4), "b": t(8, 12)}, 12, "b begins at byte"),
            ("a hole before the first", {"a": t(4, 8)}, 8, "but the header ends at"),
            ("bytes behind the last", {"a": t(0, 4)}, 400, "the 396 bytes behind a belong to no tensor"),
            ("bytes and no tensor", {}, 3, "the 3 bytes behind the header belong to no tensor"),
            ("offsets from the end to the start, of a type that is not checked", {"a": t(8, 2, dtype="NEW", shape=[4])}, 12, no_tensor),
            ("an offset before the data", {"a": t(-4, 0, shape=[4])}, 0, no_tensor),
            ("two negative dimensions, whose product is right", {"a": t(0, 4, shape=[-2, -2])}, 4, no_tensor),
            ("numbers with a point", {"a": t(0, 4, shape=[4.0])}, 4, no_tensor),
            ("a truth value for a number", {"a": t(0, 1, shape=[True])}, 1, no_tensor),
            ("a text for a shape", {"a": t(0, 1, shape="")}, 1, no_tensor),
            ("three offsets", {"a": t(0, 4, data_offsets=[0, 4, 8])}, 4, no_tensor),
            ("no offsets", {"a": {"dtype": "U8", "shape": [4]}}, 4, no_tensor),
            ("a type that is a number", {"a": t(0, 4, dtype=8)}, 4, no_tensor),
            ("a tensor that is a number", {"a": 5}, 4, no_tensor),
            ("a list", [1, 2], 4, no_header),
            ("no JSON", b'{"a": nonsense', 4, no_header),
            ("no text", b'{"\xff": 1}', 4, no_header),
            ("nested without end", b"[" * 100_000, 4, no_header),
            ("a file that was reserved and never written", b"\0" * 64, 0, no_header),
        ):
            with self.subTest(why):
                shard(self.root / SHARD, header, data, length=0 if why.startswith("a file that was reserved") else None)
                self.refused(ckpt_inventory, self.root, says=says)
                self.refused(ckpt_inventory, self.root, says=f"{SHARD}: ")

    def test_a_header_that_no_checkpoint_has_is_not_read(self):
        too_long = ckpt_inventory.MAX_HEADER + 1
        shard(self.root / SHARD, b"", too_long, length=too_long)
        self.refused(ckpt_inventory, self.root, says=f"a header of {too_long} bytes: not a SafeTensors file")

    def test_a_shard_that_cannot_be_opened_is_named(self):
        (self.root / SHARD).symlink_to("where-the-download-was")
        self.refused(ckpt_inventory, self.root, says=f"{SHARD}: No such file or directory")
        (self.root / SHARD).unlink()
        (self.root / SHARD).mkdir()
        self.refused(ckpt_inventory, self.root, says=f"{SHARD}: Is a directory")

    def test_what_the_format_allows_is_read(self):
        """In any order, without elements, without dimensions, and of a type that this tool does not know."""
        of = lambda dtype, shape, begin, end: {"dtype": dtype, "shape": shape, "data_offsets": [begin, end]}
        shard(self.root / SHARD, {
            "last": of("NEW", [9], 6, 9), "empty": of("F32", [0, 7], 6, 6), "first": of("BF16", [1, 1], 0, 2), "__metadata__": {"format": "pt"}, "scalar": of("F32", [], 2, 6),
            "none": of("U8", [0], 0, 0),
        }, b"aabbbbccc")
        tensors, shards = ckpt_inventory.read_headers(self.root)
        data = (self.root / SHARD).read_bytes()
        self.assertEqual({k: data[t["offset"] :][: t["bytes"]] for k, t in tensors.items()}, {"last": b"ccc", "empty": b"", "first": b"aa", "scalar": b"bbbb", "none": b""})
        self.assertEqual(shards[SHARD]["tensors"], 5)
        self.assertIn("tensors 5 payload_bytes 9\n", run(ckpt_inventory, self.root)[1])

    def whole(self):
        header, size = laid_out({"layers.0.a": ("U8", (4,)), "layers.1.a": ("U8", (4,)), "b": ("BF16", (2,))})
        shard(self.root / SHARD, header, size)

    def test_a_pattern_is_checked_before_the_checkpoint_is_read(self):
        for pattern in ("[", "a{2,1}"):
            self.refused(ckpt_inventory, self.root / "nowhere", "--names", pattern, says="is not a regular expression", status=2)

    def test_an_empty_pattern_is_a_pattern(self):
        self.whole()
        for pattern, names in (("", ["b", "layers.0.a", "layers.1.a"]), ("1", ["layers.1.a"]), ("nothing", [])):
            _, out, _ = run(ckpt_inventory, self.root, "--names", pattern)
            self.assertEqual([line.split()[-1] for line in out.splitlines() if not line.startswith(("shard", "tensors", "dtype"))], names)
        self.assertIn("2 collapsed groups\n", run(ckpt_inventory, self.root)[1])

    def test_the_inventory_as_json(self):
        self.whole()
        out = self.root / "inventory.json"
        self.assertEqual(run(ckpt_inventory, self.root, "--json", out)[0], 0)
        self.assertEqual(json.loads(out.read_text()), ckpt_inventory.read_headers(self.root)[0])
        for path, says in ((self.root / "no/dir.json", "No such file or directory"), (self.root, "Is a directory"), ("", "No such file or directory")):
            self.refused(ckpt_inventory, self.root, "--json", path, says=f"{path}: {says}")
        out.write_text("old")
        with FULL:
            self.refused(ckpt_inventory, self.root, "--json", out, says=f"{out}: No space left on device")
        self.assertEqual((out.read_text(), sorted(os.listdir(self.root))), ("old", [SHARD, "inventory.json"]))

    def test_the_json_is_there_when_the_reader_of_the_report_has_left(self):
        class Gone(io.StringIO):
            def write(self, _):
                raise BrokenPipeError

        self.whole()
        with self.assertRaises(BrokenPipeError):
            run(ckpt_inventory, self.root, "--json", self.root / "inventory.json", stdout=Gone())
        self.assertEqual(len(json.loads((self.root / "inventory.json").read_text())), 3)

    def test_a_list_of_shapes_that_is_cut_says_so(self):
        header, size = laid_out({f"layers.{i}.a": ("U8", (1, 1000 + i)) for i in range(8)})
        shard(self.root / SHARD, header, size)
        line = run(ckpt_inventory, self.root)[1].splitlines()[-1]
        self.assertIn("[1, 1000],[1, 1001],[1, 1002],[1, 1003],[1, 1004],[1, 1005],[1,… layers.N.a", line)


class Budget(Files):
    """The checkpoint that byte_budget.py asks for, as in tools/ci/test_analysis.py, and what may be wrong with it."""

    PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    PARAMS = {
        "dim": 3072, "n_layers": 72, "hidden_dim": 12288, "vocab_size": 262144, "hybrid_layer_pattern": PATTERN,
        "moe": {"num_experts": 512, "expert_hidden_dim": 4096, "expert_latent_dim": 768},
        "gdp": {"n_qk_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "num_householder": 3},
    }
    TOKENS = [{"token_bytes": base64.b64encode(t).decode()} for t in (b"a", b"bc", b"def", b"past the end")]
    CONFIG = {"version": "v15", "pattern": "x+", "default_vocab_size": 5, "default_num_special_tokens": 2}
    MOES = [mixer.start() for mixer in re.finditer(".(?=E)", PATTERN)]
    TOTAL = f"TOTAL    {54_303_415_742:>15,d} B"
    TOTAL_W25 = f"TOTAL    {31_754_837_438:>15,d} B"

    def setUp(self):
        super().setUp()
        self.tensors = self.checkpoint(self.PARAMS)

    def json(self, name, content):
        (self.root / name).write_text(json.dumps(content))

    def checkpoint(self, params):
        self.json("params.json", params)
        self.json("tekken.json", {"config": self.CONFIG, "vocab": self.TOKENS, "special_tokens": [{}, {}]})
        asked = {}
        with mock.patch.object(byte_budget, "read_headers", return_value=({}, {})), \
                mock.patch.object(byte_budget.Budget, "expect", lambda _, name, shape, dtype: asked.update({name: (dtype, shape)})):
            byte_budget.build(self.root, "mxfp4", 44_800, None)
        shard(self.root / SHARD, *laid_out(asked))
        return asked

    def test_a_shortlist_is_one_the_converter_takes(self):
        for rows in (0, -44_800, 16, 100, 44_801, "all"):  # -44800 rows made the artifact 159 MB smaller
            self.refused(byte_budget, self.root, "--shortlist-rows", rows, says="--shortlist-rows", status=2)
        self.refused(byte_budget, self.root, "--shortlist-rows", 262_400, says="a shortlist of 262400 rows: the vocabulary has 262144")
        for rows, total in ((44_800, self.TOTAL), (256, "TOTAL "), (262_144, "TOTAL ")):
            status, out, err = run(byte_budget, self.root, "--shortlist-rows", rows)
            self.assertEqual((status, total in out, err), (0, True, ""), rows)

    def w25(self, fields={}, entry={}, longer=0):
        """The W25 file of the checkpoint, with a hole for the experts, but for some fields of its header and of entry 3."""
        header = [b"CHW25V01", 1, 28, 512, 4096, 768, 64, 0x8777788878887888, 2.25, *[0] * 5]
        for i, value in fields.items():
            header[i] = value
        blob = 2 * 512 + 512 * byte_budget.W25_EXPERT
        path, size = self.root / "w25.bin", 64 + 28 * (64 + blob)
        with open(path, "wb") as f:
            f.write(struct.pack("<8s6IQf5I", *header))
            for i, sub in enumerate(self.MOES):
                of = [sub, 512, 64 + 28 * 64 + i * blob, blob, 0, 0, 0.99, 0.98, *[0] * 6]
                for k, value in entry.items() if i == 3 else ():
                    of[k] = value
                f.write(struct.pack("<iIQQIIff6I", *of))
            f.truncate(size + longer)
        return path

    def test_the_w25_file_of_the_checkpoint_is_described(self):
        status, out, err = run(byte_budget, self.root, "--w25", self.w25())
        self.assertEqual((status, err), (0, ""))
        for says in ("'num_layers': 28,", "'file_bytes': 25367181120, 'entries': 28}", f"ckpt_layer_idx list {self.MOES}\n", "q3 counts [(0, 0)]\n", self.TOTAL_W25):
            self.assertIn(says, out)
        # The file does not say which recipe is wanted if somebody does.
        status, out, err = run(byte_budget, self.root, "--w25", self.w25(), "--recipe", "mxfp4")
        self.assertEqual((status, err, self.TOTAL in out), (0, "", True))

    def test_any_other_w25_file_is_refused(self):
        for why, change, says in (
            ("another file", {"fields": {0: b"GARBAGE!"}}, "not a CHW25V01 file"),
            ("another version", {"fields": {1: 2}}, "version is 2,"),
            ("a layer is missing", {"fields": {2: 27}}, "num_layers is 27, for this checkpoint it has to be 28"),
            ("more layers than a file has bytes for", {"fields": {2: 2**32 - 1}}, "num_layers is 4294967295,"),
            ("other experts", {"fields": {3: 256}}, "num_experts is 256,"),
            ("experts of other hidden units", {"fields": {4: 2048}}, "n_mid is 2048,"),
            ("experts of other latent units", {"fields": {5: 512}}, "k_lat is 512,"),
            ("other groups", {"fields": {6: 32}}, "group_size is 32,"),
            ("another rotation", {"fields": {7: 0}}, "sign_mask is 0,"),
            ("the last byte is missing", {"longer": -1}, "file_bytes is 25367181119,"),
            ("a byte too many", {"longer": 1}, "file_bytes is 25367181121,"),
            ("a layer of another checkpoint", {"entry": {0: 11}}, "entry 3 of its directory is (11,"),
            ("a layer with other experts", {"entry": {1: 511}}, "entry 3 of its directory"),
            ("a layer that is somewhere else", {"entry": {2: 0}}, "entry 3 of its directory"),
            ("a layer of another size", {"entry": {3: 1}}, "entry 3 of its directory"),
            ("rows of three bits in W1", {"entry": {4: 7}}, "entry 3 of its directory"),
            ("rows of three bits in W2", {"entry": {5: 7}}, "entry 3 of its directory"),
        ):
            with self.subTest(why):
                self.refused(byte_budget, self.root, "--w25", self.w25(**change), says=says)
        for size in (0, 40):
            os.truncate(self.w25(), size)
            self.refused(byte_budget, self.root, "--w25", self.root / "w25.bin", says="w25.bin: not a CHW25V01 file")
        for path in ("", self.root / "nowhere"):  # an empty one, as of a variable that is not set, is not "no file"
            self.refused(byte_budget, self.root, "--w25", path, says=f"{path}: No such file or directory")

    def test_the_parameters_have_to_be_those_that_the_formulas_are_for(self):
        moe, gdp = self.PARAMS["moe"], self.PARAMS["gdp"]
        for why, change, says in (
            ("fewer experts, whose rows were still called 512 x", {"moe": {**moe, "num_experts": 256}}, "their latent units are (256, 4096, 768)"),
            ("smaller experts", {"moe": {**moe, "expert_hidden_dim": 2048}}, "their latent units are (512, 2048, 768)"),
            ("other heads", {"gdp": {**gdp, "n_qk_heads": 12}}, "the rows of the GDP projections are (1536, 4608, 2304, 768)"),
            ("fewer layers", {"n_layers": 71}, "n_layers and the length of hybrid_layer_pattern are (71, 72)"),
            ("a shorter pattern", {"hybrid_layer_pattern": self.PATTERN[:-2], "n_layers": 70}, "are (70, 70)"),
            ("a dense MLP for a MoE", {"hybrid_layer_pattern": self.PATTERN.replace("E", "-", 1)}, "are (32, 8, 27, 5)"),
            ("a letter that is no layer", {"hybrid_layer_pattern": self.PATTERN.replace("E", "X", 1)}, "'X' at sublayer 6"),
            ("a width that is no whole number of tiles", {"dim": 3104}, "dim % 64 and vocab_size % 16 are (32, 0)"),
            ("no experts at all", {"moe": None}, "params.json: "),
            ("a pattern that is a number", {"hybrid_layer_pattern": 72}, "params.json: "),
        ):
            with self.subTest(why):
                self.json("params.json", {**self.PARAMS, **change})
                self.refused(byte_budget, self.root, says=says)
        self.json("params.json", {k: v for k, v in self.PARAMS.items() if k != "gdp"})
        self.refused(byte_budget, self.root, says="params.json: no 'gdp'")
        (self.root / "params.json").unlink()
        self.refused(byte_budget, self.root, says="params.json: No such file or directory")

    def test_another_geometry_is_refused_without_asserts_too(self):
        """`python3 -O` leaves every `assert` out: the budget of a checkpoint that nobody checked had exit status 0."""
        self.json("params.json", {**self.PARAMS, "gdp": {**self.PARAMS["gdp"], "n_qk_heads": 12}})
        p = subprocess.run([sys.executable, "-IBO", byte_budget.__file__, str(self.root)], capture_output=True, text=True)
        self.assertEqual((p.returncode, p.stdout, "the rows of the GDP projections" in p.stderr), (1, "", True), p.stderr)

    def test_the_dense_mlps_have_the_width_of_the_checkpoint(self):
        self.checkpoint({**self.PARAMS, "hidden_dim": 8192})
        mlp = {role: (shape, nbytes) for _, role, _, _, shape, nbytes, _ in byte_budget.build(self.root, "mxfp4", 44_800, None)[0].rows if role.startswith("mlp.")}
        self.assertEqual(mlp, {"mlp.w1": ((8192, 3072), byte_budget.int4(8192, 3072)), "mlp.w2": ((3072, 8192), byte_budget.int4(3072, 8192))})

    def test_a_tensor_has_to_be_there_as_it_is_expected(self):
        name, (dtype, shape) = "layers.4.attention.wk.weight", self.tensors["layers.4.attention.wk.weight"]
        for why, change, says in (
            ("it is not there", None, f"checkpoint has no tensor {name}"),
            ("it has another shape", (dtype, shape[::-1]), f"{name}: expected BF16 [9216, 3072], checkpoint has BF16 [3072, 9216]"),
            ("it has another type", ("F16", shape), f"{name}: expected BF16 [9216, 3072], checkpoint has F16 [9216, 3072]"),
        ):
            with self.subTest(why):
                tensors = {**self.tensors, name: change}
                shard(self.root / SHARD, *laid_out({k: v for k, v in tensors.items() if v}))
                self.refused(byte_budget, self.root, says=says)

    def test_the_tokenizer_has_to_be_one_the_converter_takes(self):
        whole = {"config": self.CONFIG, "vocab": self.TOKENS, "special_tokens": [{}, {}]}
        config = lambda **of: {**whole, "config": {**self.CONFIG, **of}}
        for why, tekken, says in (
            ("a vocabulary that is cut", {**whole, "vocab": self.TOKENS[:2]}, "a vocabulary of 2 for the 3 regular tokens"),
            ("more special tokens than tokens", {**config(default_num_special_tokens=6), "special_tokens": [{}] * 6}, "a vocabulary of 4 for the -1 regular tokens"),
            ("special tokens that the config does not count", {**whole, "special_tokens": [{}]}, "1 special tokens, its config says 2"),
            ("a token that is no base64", {**whole, "vocab": [{"token_bytes": "Y!Q=="}, *self.TOKENS]}, "tekken.json: "),
            ("no vocabulary", {"config": self.CONFIG, "special_tokens": [{}, {}]}, "tekken.json: no 'vocab'"),
            ("no pattern", config(pattern=None), "tekken.json: "),
        ):
            with self.subTest(why):
                self.json("tekken.json", tekken)
                self.refused(byte_budget, self.root, says=says)
        (self.root / "tekken.json").write_text("{")
        self.refused(byte_budget, self.root, says="tekken.json: Expecting")

    def test_a_vocabulary_of_special_tokens_alone_has_a_table(self):
        self.json("tekken.json", {"config": {**self.CONFIG, "default_vocab_size": 2}, "vocab": self.TOKENS, "special_tokens": [{}, {}]})
        status, out, err = run(byte_budget, self.root)
        self.assertEqual((status, err), (0, ""))
        self.assertIn("'n_regular': 0, 'n_special': 2, 'token_bytes_total': 0, 'token_bytes_max': 0, 'pattern_bytes': 2, 'toktab_bytes': 198", out)

    def test_a_part_of_a_tile_is_no_shape(self):
        for layout in (byte_budget.int4, byte_budget.mxfp8):
            for shape in ((17, 32), (16, 33)):
                with self.assertRaisesRegex(ValueError, "does not fill tiles"):
                    layout(*shape)

    def test_a_pattern_is_mixers_each_with_one_ffn_at_most(self):
        self.assertEqual([(b["sub"], b["mixer"], b["ffn"], b["ffn_sub"]) for b in byte_budget.parse_pattern("M-*EM")], [(0, "M", "-", 1), (2, "*", "E", 3), (4, "M", None, None)])
        for pattern, at in (("EM", 0), ("ME-", 2), ("MX", 1)):
            with self.assertRaisesRegex(ValueError, f"at sublayer {at} is neither a mixer nor the FFN"):
                byte_budget.parse_pattern(pattern)


class DeadUnits(Files):
    HID, LAT = dead_units.HID, dead_units.LAT
    MOE = {"num_experts": 512, "expert_hidden_dim": HID, "expert_latent_dim": LAT}

    def checkpoint(self, dead, per_block=1, pattern=None, moe=MOE, shape=(LAT, HID // 2)):
        """A latent MoE for each of `dead`, whose experts have that many dead units, and of its experts those that are read."""
        pattern = "ME" * len(dead) if pattern is None else pattern
        (self.root / "params.json").write_text(json.dumps({"hybrid_layer_pattern": pattern, "moe": moe}))
        stride = 512 // per_block
        w2 = lambda n: (bytes(n // 2) + b"\x11" * (self.HID // 2 - n // 2)) * self.LAT
        experts = {f"layers.{2 * i}.experts.{e}.w2.weight": w2(n) for i, n in enumerate(dead) for e in range(stride // 2, 512, stride)}
        header, _ = laid_out({name: ("U8", shape) for name in experts})
        shard(self.root / SHARD, header, b"".join(experts.values()))

    def census(self, per_block=1):
        status, out, err = run(dead_units, self.root, "--per-block", per_block)
        self.assertEqual((status, err), (0, ""))
        return out

    def test_the_mean_of_a_few_blocks_is_over_those_that_are_there(self):
        """It was the sum of two shares over eight: 12.5% of units of which every second one is dead."""
        for blocks in (1, 2, 8):
            self.checkpoint([2048] * blocks)
            self.assertIn("\nrouted-expert bytes removable in whole tiles: 50.000% of all\n", self.census())

    def test_the_first_eight_blocks_and_the_others(self):
        self.checkpoint([1024] * 8 + [0, 1024])
        self.assertIn("in whole tiles: 22.500% of all; 25.000% in the first 8 latent MoE blocks, 12.500% in the others\n", self.census())

    def test_the_experts_that_are_named_are_those_that_are_read(self):
        for per_block, ids in ((1, "256"), (2, "128, 384"), (4, "64, 192, …")):
            self.checkpoint([0], per_block)
            self.assertIn(f"experts read per block: {per_block} of 512 (ids {ids})\n", self.census(per_block))

    def test_no_row_is_printed_of_a_checkpoint_that_lacks_an_expert(self):
        self.checkpoint([0, 0], pattern="MEMEME")
        self.refused(dead_units, self.root, "--per-block", 1, says="checkpoint has no tensor layers.4.experts.256.w2.weight")
        self.checkpoint([0, 0])
        self.refused(dead_units, self.root, "--per-block", 1, "--w1", says="checkpoint has no tensor layers.0.experts.256.w1.weight")
        self.checkpoint([0], shape=(self.HID // 2, self.LAT))
        self.refused(dead_units, self.root, "--per-block", 1, says="layers.0.experts.256.w2.weight: expected U8 [768, 2048], checkpoint has U8 [2048, 768]")

    def test_a_model_of_another_make_is_refused(self):
        for why, change, says in (
            ("no MoE", {"pattern": "M-M-"}, "no block has a latent MoE"),
            ("an FFN before the first mixer", {"pattern": "EM"}, "'E' at sublayer 0"),
            ("a block with two FFNs", {"pattern": "ME-"}, "'-' at sublayer 2"),
            ("fewer experts", {"moe": {**self.MOE, "num_experts": 256}}, "are (256, 4096, 768), this census is of (512, 4096, 768)"),
            ("no experts at all", {"moe": None}, "params.json: "),
        ):
            with self.subTest(why):
                self.checkpoint([0], **change)
                self.refused(dead_units, self.root, "--per-block", 1, says=says)

    def test_bytes_that_go_while_they_are_read_are_not_dead_units(self):
        self.checkpoint([0])
        tensors, _ = ckpt_inventory.read_headers(self.root)
        os.truncate(self.root / SHARD, (self.root / SHARD).stat().st_size - self.HID)
        with self.assertRaises(SystemExit) as e:
            dead_units.read(self.root, tensors["layers.0.experts.256.w2.weight"])
        self.assertIn("cut short while it was read", e.exception.code)


class Refusal(Exception):
    """`MistralCommonException` of the stand-in."""


class Golden(Files):
    """tok_golden.py with a stand-in for its library: a tokenizer that renders and refuses what a test tells it to."""

    def library(self, answer, version="2.0.0rc1", tokenizer="v15"):
        class Message:
            def __init__(self, **of):
                self.of = of

            @classmethod
            def from_openai(cls, m):
                return cls(**m)

            def model_copy(self, update):
                return type(self)(**{**self.of, **update})

        def from_file(path):
            if "config" not in json.loads(Path(path).read_text()):
                raise Refusal(f"Unrecognized tokenizer file: {path}")
            of = types.SimpleNamespace(tokenizer=types.SimpleNamespace(version=types.SimpleNamespace(value=tokenizer)))
            cases = iter(self.tool.CASES)  # the script renders them in their order
            return types.SimpleNamespace(instruct_tokenizer=of, encode_chat_completion=lambda _: types.SimpleNamespace(tokens=answer(next(cases)[0])))

        request = lambda messages, reasoning_effort: (messages, reasoning_effort)
        holds = {
            "": {"__version__": version}, ".exceptions": {"MistralCommonException": Refusal}, ".protocol": {}, ".protocol.instruct": {},
            ".protocol.instruct.messages": dict.fromkeys(("AssistantMessage", "SystemMessage", "UserMessage"), Message),
            ".protocol.instruct.request": {"ChatCompletionRequest": request}, ".tokens": {}, ".tokens.tokenizers": {},
            ".tokens.tokenizers.mistral": {"MistralTokenizer": types.SimpleNamespace(from_file=from_file)},
        }
        modules = {}
        for name, content in holds.items():
            module = modules[f"mistral_common{name}"] = types.ModuleType(f"mistral_common{name}")
            vars(module).update(content, __path__=[])
        return modules

    def corpus(self, *args, answer=None, holds='{"config": {}}', **of):
        """What the script says, and what is in the file that had `old` in it before."""
        tekken, out = self.root / "tekken.json", self.root / "corpus.json"
        tekken.write_text(holds)
        out.write_text("old")
        with mock.patch.dict(sys.modules, self.library(answer or self.by_name, **of)):
            self.tool = importlib.import_module("tok_golden")
            said = run(self.tool, *(args or (tekken, out)))
        self.assertEqual(sorted(os.listdir(self.root)), ["corpus.json", "tekken.json"])
        return *said, out.read_text(encoding="utf-8")

    @staticmethod
    def by_name(case):
        if case.endswith("_refused"):
            raise Refusal(f"not {case}")
        return [1, len(case)]

    def test_the_corpus_has_what_the_library_says(self):
        status, out, err, corpus = self.corpus()
        self.assertEqual((status, out, err), (0, f"47 cases, 9 rejected -> {self.root}/corpus.json\n", ""))
        doc = json.loads(corpus)
        self.assertEqual((doc["tokenizer"], len(doc["cases"])), ("v15", 47))
        self.assertEqual(doc["cases"][0], {"name": "one_user", "request": {"messages": [{"role": "user", "content": "Hello!"}]}, "tokens": [1, 8]})
        self.assertEqual({c["name"]: c["error"] for c in doc["cases"] if "error" in c}, {n: f"Refusal: not {n}" for n, *_ in self.tool.CASES if n.endswith("_refused")})
        self.assertTrue(corpus.endswith("}\n") and "日本語" in corpus)

    def test_a_defect_is_no_rejection(self):
        """It was: with an error in the script, all 47 cases were "rejected", and the corpus replaced by that."""
        def broken(_):
            raise AttributeError("no attribute 'tokens'")

        with self.assertRaises(AttributeError):
            self.corpus(answer=broken)
        self.assertEqual((self.root / "corpus.json").read_text(), "old")

    def test_a_case_that_goes_against_its_name_is_not_written(self):
        def turned(case):
            if case == "one_user":
                raise Refusal("no users today")
            return [1] if case == "assistant_last_refused" else self.by_name(case)

        status, out, err, corpus = self.corpus(answer=turned)
        self.assertEqual((status, out, corpus), (1, "", "old"))
        self.assertIn("2 of 47 cases went against their name, nothing was written:\none_user: Refusal: no users today\nassistant_last_refused: accepted\n", err)

    def test_another_library_or_tokenizer_writes_nothing(self):
        for of, says in (({"version": "1.9.0"}, "mistral_common 1.9.0, expected 2.0.0rc1"), ({"tokenizer": "v3"}, "a tokenizer of v3, the corpus is of v15")):
            status, out, err, corpus = self.corpus(**of)
            self.assertEqual((status, out, says in err, corpus), (1, "", True, "old"), err)

    def test_files_that_cannot_be_read_or_written_are_named(self):
        tekken, out = self.root / "tekken.json", self.root / "corpus.json"
        for args, holds, says in (
            ((self.root / "nowhere.json", out), "", "nowhere.json: FileNotFoundError"),
            ((tekken, out), "{", "tekken.json: JSONDecodeError"),
            ((tekken, out), "{}", "tekken.json: Refusal: Unrecognized tokenizer file"),
            ((tekken, self.root / "no/dir.json"), '{"config": {}}', "dir.json: No such file or directory"),
        ):
            status, said, err, corpus = self.corpus(*args, holds=holds)
            self.assertEqual((status, said, says in err, corpus), (1, "", True, "old"), err)
        with FULL:
            self.assertEqual(self.corpus(), (1, "", f"{out}: No space left on device\n", "old"))

    def test_the_call_is_checked(self):
        for args, status, says in ((("tekken.json",), 2, "arguments are required: out"), (("a", "b", "c"), 2, "unrecognized arguments: c"), (("--help",), 0, "")):
            got, out, err, corpus = self.corpus(*args)
            self.assertEqual((got, says in err, corpus), (status, True, "old"), err)
        self.assertIn("tekken out", out)


# A CUDA toolkit whose sources are JSON, {kernel: what the reports say of it}, and so is all that it makes of them.
TOOLKIT = r'''
import json, os, sys, time
from pathlib import Path

home, tool, args = Path(sys.argv[0]).parent, sys.argv[1], sys.argv[2:]
says = json.loads((home / "says").read_text())
with open(home / "calls", "a") as f:
    f.write(json.dumps([tool, os.environ.get("CUDA_VISIBLE_DEVICES"), args]) + "\n")


def verbose(kernels):
    for k, v in kernels.items():
        if k not in says["leaves_out"]:
            print(f"ptxas info    : Compiling entry function '{k}' for 'sm_121a'\nptxas info    : Function properties for {k}\n"
                  f"    {v.get('stack', 0)} bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\nptxas info    : Used 24 registers, used 0 barriers")


if args == ["--version"]:
    print(says["version"])
elif tool == "nvcc":
    src, kept, obj = (Path(args[args.index(option) + 1]) for option in ("-c", "--keep-dir", "-o"))
    kernels = json.loads(src.read_text())
    of = kernels.pop("compiler", {})
    if "error" in of:
        sys.exit(of["error"])
    time.sleep(of.get("sleeps", 0))
    made = json.dumps(kernels)
    ptx = f"//{made}\n.version 9.0\n.target sm_121a\n" + "".join(f".visible .entry {k}(\n.param .u64 p\n)\n.maxntid {v['threads']}, 1, 1\n{{\nret;\n}}\n" for k, v in kernels.items())
    if not of.get("no_ptx"):
        (kept / f"{src.stem}.compute_121a.ptx").write_text(ptx)
    (kept / f"{src.stem}.compute_121a.sm_121a.cubin").write_text(made)
    obj.write_text(made)
    sys.stdout.buffer.write(bytes.fromhex(of.get("bytes", "")) + b"\n")
    verbose(kernels)
    # Two compilers that write to one place: each waits until both have, as if they ran side by side.
    (home / f"met{os.getpid()}").touch()
    until = time.time() + 20
    while len(list(home.glob("met*"))) < of.get("meets", 0) and time.time() < until:
        time.sleep(0.01)
elif tool == "ptxas":
    verbose(json.loads(Path(args[args.index("-v") + 1]).read_text().splitlines()[0][2:]))
elif tool == "cuobjdump":
    for k, v in json.loads(Path(args[-1]).read_text()).items():
        if args[0] == "-res-usage":
            print(f" Function {k}:\n  REG:24 STACK:{v.get('stack', 0)} SHARED:0 LOCAL:0 {v.get('constant', 'CONSTANT[0]:924')} TEXTURE:0")
        else:
            print(f"\t\tFunction : {k}\n" + "".join(f"        /*{16 * i:04x}*/                   MOV R1, R2 ;\n" for i in range(v.get("instr", 3))))
elif tool == "cu++filt":
    for name in sys.stdin.read().splitlines():
        print(f"void {name}<(int)1>(int)")
'''


class SpillAudit(Files):
    """The audit with a toolkit of its own, so that directories, exit codes and processes are real."""

    def setUp(self):
        super().setUp()
        self.cuda, self.work = self.toolkit("cuda"), self.root / "work"
        (self.root / "crate").mkdir()
        crate = mock.patch.object(audit, "CRATE", self.root / "crate")
        crate.start()
        self.addCleanup(crate.stop)

    def toolkit(self, name, version="Cuda compilation tools, release 13.0, V13.0.88", leaves_out=()):
        home = self.root / name
        (home / "bin").mkdir(parents=True)
        (home / "toolkit.py").write_text(TOOLKIT)
        (home / "says").write_text(json.dumps({"version": version, "leaves_out": leaves_out}))
        for tool in ("nvcc", "ptxas", "cuobjdump", "cu++filt"):
            (home / "bin" / tool).write_text(f'#!/bin/sh\nexec "{sys.executable}" -IS "{home}/toolkit.py" {tool} "$@"\n')
            (home / "bin" / tool).chmod(0o755)
        return home

    def calls(self):
        return [json.loads(line) for line in (self.cuda / "calls").read_text().splitlines()] if (self.cuda / "calls").exists() else []

    def source(self, name, compiler=None, **kernels):
        path = self.root / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({**({"compiler": compiler} if compiler else {}), **kernels}))
        return path

    def audit(self, *args):
        return run(audit, "--no-quiet", "--cuda", self.cuda, "--work", self.work, *args)

    @staticmethod
    def rows(table):
        """{file: (kernel, threads, instructions)} of a table."""
        cells = [[c.strip(" `*") for c in line.split("|")[1:-1]] for line in table.splitlines() if ".cu |" in line]
        return {c[0]: (c[1], c[4], c[12]) for c in cells}

    def two_of_one_name(self, meets):
        small, large = {"threads": 256, "instr": 3}, {"threads": 1024, "instr": 9}
        return self.source("v1/kern.cu", {"meets": meets}, k_same=small), self.source("v2/kern.cu", {"meets": meets}, k_same=large)

    def test_files_of_one_name_have_their_own_numbers(self):
        """They were compiled in one directory, and the table gave one of them the numbers of the other."""
        one, two = self.two_of_one_name(meets=2)
        status, out, err = self.audit("--jobs", 2, one, two)
        self.assertEqual(status, 0, err)
        self.assertEqual(self.rows(out), {str(one): ("k_same<1>", "256", "3"), str(two): ("k_same<1>", "1024", "9")})
        self.assertIn("2 kernels in 2 files", err)
        self.assertEqual([json.loads((self.work / d / "kern.o").read_text())["k_same"]["threads"] for d in ("kern", "kern.2")], [256, 1024])
        self.assertEqual(sorted(os.listdir(self.work)), ["kern", "kern.2"], "no directory of the compiler is left")

    def test_two_audits_at_once_have_their_own_numbers(self):
        """As when two checkouts are audited on one machine, with the default --work."""
        script = f"import sys, pathlib; sys.path.insert(0, {str(TOOLS)!r}); import ptxas_spill_audit as audit; audit.CRATE = pathlib.Path({str(audit.CRATE)!r}); audit.main()"
        call = [sys.executable, "-IBc", script, "--no-quiet", "--cuda", str(self.cuda), "--work", str(self.work)]
        both = [subprocess.Popen([*call, str(f)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for f in self.two_of_one_name(meets=2)]
        said = [p.communicate() for p in both]
        self.assertEqual([p.returncode for p in both], [0, 0], said)
        self.assertEqual([self.rows(out) for out, _ in said], [{"kern.cu": ("k_same<1>", "256", "3")}, {"kern.cu": ("k_same<1>", "1024", "9")}])

    def test_what_an_earlier_run_left_is_not_read(self):
        self.assertEqual(self.audit(self.source("a.cu", k_a={"threads": 1024}))[0], 0)
        status, out, err = self.audit(self.source("a.cu", {"no_ptx": True}, k_a={"threads": 256}))
        self.assertEqual((status, out), (1, ""))
        self.assertIn("a.cu: nvcc kept no a.compute_121a.ptx", err)

    def test_what_the_compiler_made_can_be_read_afterwards(self):
        (self.work / "a").mkdir(parents=True)
        (self.work / "a/notes.txt").write_text("somebody's")
        for source, status in (({"k_a": {"threads": 256}}, 0), ({"k_a": {"threads": 256, "constant": ""}}, 1)):
            self.assertEqual(self.audit(self.source("a.cu", **source))[0], status)
            self.assertEqual(os.listdir(self.work), ["a"])
            self.assertEqual(sorted(os.listdir(self.work / "a")), ["a.compute_121a.ptx", "a.compute_121a.sm_121a.cubin", "a.o", "notes.txt", "ptxas.log"])
            self.assertEqual(json.loads((self.work / "a/a.o").read_text()), source)

    def test_an_audit_does_not_need_the_place_for_what_the_compiler_made(self):
        self.work.mkdir()
        (self.work / "a").write_text("a file")
        status, out, err = self.audit(self.source("a.cu", k_a={"threads": 256}))
        self.assertEqual((status, self.rows(out)), (0, {"a.cu": ("k_a<1>", "256", "3")}))
        self.assertIn(f"note: the files of the compiler are not in {self.work / 'a'}", err)

    def test_the_gate_wants_a_kernel_in_every_file(self):
        """It went by the names of the files: one of two that are called alike was enough for both."""
        full, empty = self.source("one/same.cu", k_a={"threads": 256}), self.source("two/same.cu")
        for files in ((full, empty), (empty, full)):
            status, _, err = self.audit("--fail-on-spill", *files)
            self.assertEqual((status, err.splitlines()[-1]), (1, f"no kernel to check in {empty}"))
        status, out, _ = self.audit("--fail-on-spill", full, full)
        self.assertEqual((status, list(self.rows(out))), (0, ["same.cu"]), "a file that is given twice is one file")
        self.assertEqual(self.audit("--fail-on-spill", full, self.source("three/same.cu", k_b={"threads": 256, "stack": 8}))[0], 1)

    def test_a_link_to_a_source_is_that_source(self):
        self.source("real/other.cu", k_a={"threads": 256})
        (self.root / "a.cu").symlink_to("real/other.cu")
        status, out, err = self.audit("--fail-on-spill", self.root / "a.cu")
        self.assertEqual((status, self.rows(out)), (0, {"a.cu": ("k_a<1>", "256", "3")}), err)

    def test_relative_paths_are_those_of_the_caller(self):
        """nvcc runs in the crate: it looked for them there."""
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        self.source("a.cu", k_a={"threads": 256})
        self.toolkit("other", version="V13.5.79")
        path = mock.patch.dict(os.environ, PATH=f"{self.root / 'other/bin'}{os.pathsep}{os.environ['PATH']}")
        path.start()
        self.addCleanup(path.stop)
        for compare, column in (([], ""), (["--compare", "other/bin/ptxas"], "V13.5.79"), (["--compare", "ptxas"], "V13.5.79")):  # the last is on the PATH
            status, out, err = run(audit, "--no-quiet", "--cuda", "cuda", "--work", "work", *compare, "a.cu")
            self.assertEqual((status, column in out, (self.work / "a/a.compute_121a.ptx").is_file()), (0, True, True), err)

    def test_a_wrong_call_ends_before_anything_is_compiled(self):
        a, saved = self.source("a.cu", k_a={"threads": 256}), self.root / "saved.json"
        self.assertEqual(self.audit("--json", saved, a)[0], 0)
        (self.cuda / "calls").unlink()
        for args, says in (
            (("--jobs", 0, a), "--jobs has to be at least 1"),
            (("--jobs", -1, a), "--jobs has to be at least 1"),
            (("--json", self.root / "no/dir.json", a), "no file can be written to"),
            (("--md", self.root, a), "no file can be written to"),
            (("--from", saved, a), "--from compiles nothing"),
            (("--from", saved, "--compare", self.cuda / "bin/ptxas"), "--from compiles nothing"),
        ):
            got, out, err = self.audit(*args)
            self.assertEqual((got, out, says in err), (2, "", True), err)
        self.assertEqual(self.calls(), [])
        self.refused(audit, "--no-quiet", says="kernels: no .cu file")

    def test_a_table_is_not_lost_with_the_file_for_it(self):
        saved = self.root / "saved.json"
        saved.write_text("old")
        with FULL:
            status, out, err = self.audit("--json", saved, "--md", self.root / "a.md", self.source("a.cu", k_a={"threads": 256}))
        self.assertEqual((status, saved.read_text(), self.rows(out)), (1, "old", {"a.cu": ("k_a<1>", "256", "3")}))
        self.assertIn(f"{saved}: No space left on device\n{self.root / 'a.md'}: No space left on device\n", err)
        self.assertEqual([p.name for p in self.root.iterdir() if p.name.startswith((".", "a.md"))], [])

    def test_a_saved_audit_has_to_be_whole(self):
        saved, a = self.root / "saved.json", self.source("a.cu", k_a={"threads": 256})
        _, table, _ = self.audit("--json", saved, a)
        whole = json.loads(saved.read_text())
        self.assertEqual(run(audit, "--from", saved)[:2], (0, table))
        without = lambda key: json.dumps({**whole, "rows": [{k: v for k, v in r.items() if k != key} for r in whole["rows"]]})
        for why, text, says in (
            ("cut", saved.read_text()[:-20], "saved.json: "),
            ("a list", "[1]", "not a saved --json"),
            ("no meta", '{"rows": []}', "KeyError('meta')"),
            ("no version", '{"rows": [], "meta": {"notes": [], "versions": {}}}', "it lacks the version of ptxas"),
            ("a row that is a number", json.dumps({**whole, "rows": [1]}), "not a saved --json"),
            ("no count of loads from the stack, which would pass for none", without("ldl"), "it lacks k_a<1>: ldl"),
            ("no spills", without("spill_st"), "it lacks k_a<1>: spill_st"),
            ("a number that is none", saved.read_text().replace('"instr": 3', '"instr": NaN'), "NaN is not JSON"),
        ):
            with self.subTest(why):
                saved.write_text(text)
                self.refused(audit, "--from", saved, "--fail-on-spill", says=says)
        self.refused(audit, "--from", self.root / "nowhere.json", says="nowhere.json: No such file or directory")

    def test_a_tool_that_fails_ends_the_audit_with_what_it_said(self):
        says = "a.cu(7): error: expected a ;"
        self.refused(audit, "--no-quiet", "--fail-on-spill", "--cuda", self.cuda, "--work", self.work, self.source("a.cu", {"error": says}, k_a={"threads": 256}), says=says)

        # Only the compiler that sleeps has a short limit. Under one for all tools a slow machine ends `ptxas --version` first.
        def limited(cmd, *args, **options):
            return run_tool(cmd, *args, **{**options, "timeout": 0.1 if f"{self.cuda}/bin/nvcc" in cmd else options["timeout"]})

        run_tool, sleeps = subprocess.run, self.source("a.cu", {"sleeps": 15}, k_a={"threads": 256})
        with mock.patch.object(audit.subprocess, "run", limited):
            status, out, err = self.audit("--fail-on-spill", sleeps)
        self.assertEqual((status, out), (1, ""), err)
        self.assertRegex(err, r"^\S+/bin/nvcc .*\n.* timed out after 0\.1 seconds")
        a = self.source("a.cu", k_a={"threads": 256, "constant": ""})
        self.refused(audit, "--no-quiet", "--cuda", self.cuda, "--work", self.work, a, says="cuobjdump -res-usage printed no value for k_a: CONSTANT[0]")
        self.refused(audit, "--no-quiet", "--cuda", self.root / "nowhere", "--work", self.work, a, says="nowhere/bin/ptxas")
        self.refused(audit, "--no-quiet", "--cuda", self.toolkit("mute", version="no number"), "--work", self.work, a, says="mute/bin/ptxas --version names no version: no number")
        self.refused(audit, "--no-quiet", "--cuda", self.cuda, "--work", a, a, says=f"{a}: File exists")
        (self.root / "crate").rmdir()
        self.refused(audit, "--no-quiet", "--cuda", self.cuda, "--work", self.work, a, says="[Errno 2] No such file or directory")

    def test_a_second_ptxas_that_leaves_a_kernel_out_is_no_comparison(self):
        a = self.source("a.cu", k_a={"threads": 256}, k_b={"threads": 256})
        status, out, _ = self.audit("--compare", self.toolkit("other", version="V13.5.79") / "bin/ptxas", a)
        self.assertEqual((status, [line.split(" | ")[-1] for line in out.splitlines()[:4]]), (0, ["V13.5.79 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|", "= |", "= |"]))
        leaves = self.toolkit("leaves", version="V13.5.79", leaves_out=["k_b"]) / "bin/ptxas"
        self.refused(audit, "--no-quiet", "--cuda", self.cuda, "--work", self.work, "--compare", leaves, a, says=f"a.cu: {leaves} -v has nothing on k_b")

    def test_no_child_process_sees_a_gpu(self):
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"):
            self.assertEqual(self.audit(self.source("a.cu", k_a={"threads": 256}))[0], 0)
        self.assertEqual({(tool, devices) for tool, devices, _ in self.calls()}, {(tool, "") for tool in ("nvcc", "ptxas", "cuobjdump", "cu++filt")})

    def test_without_a_demangler_the_names_are_as_they_are(self):
        tool = self.cuda / "bin/cu++filt"
        for script in ("exit 1", "echo one name for two", "exec sleep 15"):
            tool.write_text(f"#!/bin/sh\n{script}\n")
            with mock.patch.object(audit, "TIMEOUT_S", 1):
                self.assertEqual(audit.demangle(tool, ["_Z1av", "_Z1bv"]), {"_Z1av": "_Z1av", "_Z1bv": "_Z1bv"}, script)
        tool.unlink()
        status, out, _ = self.audit(self.source("a.cu", k_a={"threads": 256}))
        self.assertEqual((status, self.rows(out)), (0, {"a.cu": ("k_a", "256", "3")}))

    def test_a_remark_in_another_encoding_does_not_end_the_audit(self):
        remark = "warning: déjà vu".encode("latin-1").hex()
        status, _, err = self.audit(self.source("a.cu", {"bytes": remark}, k_a={"threads": 256}))
        self.assertEqual((status, "note: a.cu: warning: d\ufffdj\ufffd vu" in err), (0, True), err)


class Cv4(Files):
    """cv4_baseline_quant.py with stand-ins for torch and numpy: all but the comparison of a tensor, which needs them."""

    LM = {"name": "head.lm", "format": "INT4G32_T16", "shape": [16, 32], "bytes": 384, "offset": 0}
    DRAFT = {**LM, "name": "mtp.draft_head"}

    def setUp(self):
        super().setUp()
        with mock.patch.dict(sys.modules, {name: mock.MagicMock(__version__="0") for name in ("numpy", "torch", "safetensors")}):
            self.cv4 = importlib.import_module("cv4_baseline_quant")
        (self.root / "params.json").write_text(json.dumps({"hybrid_layer_pattern": "M-"}))
        self.artifact = self.root / "a.splug"
        self.artifact.write_bytes(bytes(1000))

    def verdict(self, inspection=None, *args):
        """What the script says where every tensor is as the baseline has it. `inspection`: the JSON, or the CLI to ask."""
        inspection = {"tensors": [self.LM]} if inspection is None else inspection
        if isinstance(inspection, Path):
            source = "--sparkplug-bin", inspection
        else:
            source = "--inspect-json", self.root / "inspect.json"
            source[1].write_text(json.dumps(inspection))
        compared = {"codes": 0, "scales": 0, "zp": 0, "pad": 0}, {"codes": 512, "scales": 16, "zp": 16}, [], None
        with mock.patch.multiple(self.cv4, self_test=mock.DEFAULT, baseline=mock.DEFAULT, Checkpoint=mock.DEFAULT, compare=lambda *_: compared):
            return run(self.cv4, "--artifact", self.artifact, "--checkpoint-dir", self.root, "--baseline-tree", self.root, *source, *args)

    def no_verdict(self, *args, says, status=1):
        got, out, err = self.verdict(*args)
        self.assertEqual((got, "CV-4" in out, says in err), (status, False, True), err)

    def cli(self, script):
        path = self.root / "sparkplug"
        path.write_text(f"#!/bin/sh\n{script}\n")
        path.chmod(0o755)
        return path

    def test_the_inspection_is_asked_of_the_cli(self):
        said = json.dumps({"tensors": [self.LM]})
        status, out, err = self.verdict(self.cli(f"test \"$*\" = 'convert --inspect {self.artifact} --json' && echo '{said}'"))
        self.assertEqual((status, "CV-4 PASS" in out), (0, True), err)

    def test_a_cli_that_fails_is_heard(self):
        for script, says in (
            ("echo 'a.splug: index_blake3 does not match' >&2; exit 5", "exit 5\na.splug: index_blake3 does not match"),
            ("echo no JSON", "Expecting value"),
            ("echo '[]'", "no tensors in it"),
        ):
            self.no_verdict(self.cli(script), says=says)
        self.no_verdict(self.root / "nowhere", says="No such file or directory")

    def test_the_inspection_has_to_be_that_of_the_artifact(self):
        self.no_verdict({}, says="no tensors in it: not the output of `sparkplug convert --inspect <artifact> --json`")
        self.no_verdict({"header": {"file_bytes": 999}, "tensors": [self.LM]}, says="a.splug has 1000 bytes, the inspection is that of a file of 999")
        self.assertEqual(self.verdict({"header": {"file_bytes": 1000}, "tensors": [self.LM]})[0], 0)
        self.artifact.unlink()
        self.no_verdict(says="a.splug: No such file or directory")

    def test_an_artifact_without_provenance_is_compared(self):
        """`--inspect --json` then says "provenance": null."""
        for provenance in (None, {}, {"quantization": None}, {"quantization": {"int4": {"group": 32, "mse_clip": True}}}):
            self.assertEqual(self.verdict({"tensors": [self.LM], "provenance": provenance})[0], 0, provenance)
        self.no_verdict({"tensors": [self.LM], "provenance": {"quantization": {"int4": {"group": 64, "mse_clip": True}}}}, says="is not group 32 with the MSE clip")

    def test_numbers_that_are_none_are_a_wrong_call(self):
        for args, says in ((("--threads", 0), "--threads has to be at least 1"), (("--threads", -3), "--threads has to be at least 1"), (("--show", -1), "--show has to be at least 0")):
            self.no_verdict(None, *args, says=says, status=2)
        self.assertEqual(self.verdict(None, "--show", 0)[0], 0)

    def test_the_draft_head_needs_its_shortlist(self):
        for more in ([], [{"name": "mtp.shortlist_ids", "format": "RAW_U32", "shape": [1], "bytes": 3, "offset": 0}]):
            status, out, err = self.verdict({"tensors": [self.DRAFT, *more]})
            self.assertEqual((status, "CV-4" in out, "no mtp.shortlist_ids" in err), (1, False, True), err)
        weight = mock.MagicMock(shape=(64, 32))
        self.cv4.torch.cat = lambda parts: parts[0]
        ckpt = types.SimpleNamespace(tensor=lambda name, dtype: weight)
        ids = lambda highest: mock.MagicMock(max=lambda initial=None: highest)
        self.cv4.assemble("draft", ["output.weight"], ckpt, ids(63))
        with self.assertRaises(SystemExit) as e:
            self.cv4.assemble("draft", ["output.weight"], ckpt, ids(64))
        self.assertEqual(e.exception.code, "mtp.shortlist_ids: 64 is no row of output.weight, which has 64")

    def test_parameters_without_a_pattern_are_refused(self):
        for params in ([], {}, {"hybrid_layer_pattern": 72}):
            (self.root / "params.json").write_text(json.dumps(params))
            self.no_verdict(says="params.json: no hybrid_layer_pattern")

    def test_a_tensor_is_in_one_shard(self):
        """The last file by name won, and the artifact was said to differ from the baseline."""
        one, two = self.root / SHARD, self.root / "consolidated.safetensors"
        header, size = laid_out({"output.weight": ("BF16", (16, 32)), "b": ("U8", (4,))})
        shard(one, header, size)
        self.assertEqual(self.cv4.Checkpoint(self.root, False).where["b"], (one, "U8", (4,), one.stat().st_size - 4, 4))
        shard(two, *laid_out({"output.weight": ("BF16", (16, 32))}))
        with self.assertRaises(SystemExit) as e:
            self.cv4.Checkpoint(self.root, False)
        self.assertEqual(e.exception.code, f"{two}: output.weight is in {SHARD} too")
        os.truncate(two, 5)
        with self.assertRaises(SystemExit) as e:
            self.cv4.Checkpoint(self.root, False)
        self.assertIn(f"{two}: 5 bytes cannot hold a header", e.exception.code)

    def test_a_scale_that_is_no_number_is_called_that(self):
        self.assertEqual([self.cv4.scale_text("MXFP8_T16", v) for v in (0, 127, 254, 255)], ["scale E8M0 0 (2^-127)", "scale E8M0 127 (2^0)", "scale E8M0 254 (2^127)", "scale E8M0 255 (NaN)"])

    def test_the_source_of_the_baseline_is_named_where_it_cannot_be_read(self):
        source = self.root / "x.py"
        cut = lambda: self.cv4.cut(self.root, "x.py", ["f"], {})
        for text, says in ((None, "No such file or directory"), (b"def f(:", "invalid syntax"), (b"x = '\xff'", "utf-8"), (b"g = 1", "no top-level definition of f")):
            if text is not None:
                source.write_bytes(text)
            with self.subTest(text), self.assertRaises(SystemExit) as e:
                cut()
            self.assertTrue(e.exception.code.startswith(f"{source}: ") and says in e.exception.code, e.exception.code)

    @unittest.skipUnless(shutil.which("git"), "needs git")
    def test_the_commit_is_that_of_the_tree(self):
        def repository(name):
            path = self.root / name
            env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
            git = lambda *args: subprocess.run(["git", "-C", path, "-c", "user.name=x", "-c", "user.email=x@example.com", *args], check=True, capture_output=True, text=True, env=env).stdout.strip()
            (path / "tree").mkdir(parents=True)
            git("init", "-q")
            git("commit", "-q", "--allow-empty", "-m", name)
            return path, git("rev-parse", "HEAD")

        (one, first), (two, second) = repository("one"), repository("two")
        self.assertNotEqual(first, second)
        self.assertEqual((self.cv4.commit(one), self.cv4.commit(two)), (first, second))
        self.assertEqual(self.cv4.commit(one / "tree"), "unknown (no git checkout of its own, but tree/ in another)")
        with mock.patch.dict(os.environ, GIT_DIR=str(two / ".git")):  # as in a hook of that repository
            self.assertEqual(self.cv4.commit(one), first)
        self.assertTrue(self.cv4.commit(self.root / "nowhere").startswith("unknown"))


class Roofline(Files):
    def report(self):
        status, out, err = run(roofline)
        self.assertEqual((status, err), (0, ""))
        return out

    def test_the_self_check_checks_without_asserts_too(self):
        """`python3 -O` leaves every `assert` out: --check said "self-checks passed" of any figure."""
        source = Path(roofline.__file__).read_text(encoding="utf-8")
        copy = self.root / "roofline.py"
        for what, old, new in (
            ("as it is", "", ""),
            ("a figure of check()", "LAUNCH_S = 2.5e-6 ", "LAUNCH_S = 2.6e-6 "),
            ("a count of check()", "(412 if c.l4 else 482)", "(412 if c.l4 else 483)"),
            ("a size that is checked at once", "HEAD_FULL = int4(VOCAB, D)", "HEAD_FULL = int4(VOCAB, D) + 1"),
            ("a record that is checked at once", "393216 * h + 58880", "393216 * h + 58881"),
        ):
            self.assertIn(old, source)
            copy.write_text(source.replace(old, new, 1), encoding="utf-8")
            for options in ("-IB", "-IBO"):
                p = subprocess.run([sys.executable, options, str(copy), "--check"], capture_output=True, text=True)
                passed = not old
                self.assertEqual((p.returncode == 0, "passed" in p.stdout), (passed, passed), (what, options, p.stderr))

    def test_the_tp2_figures_say_which_adr_009_they_follow(self):
        """The file said that it reproduces what ADR-009 publishes: 12.18 ms and 175.9 tok/s are those of its first
        version, and the revised one has 12.31 ms and 174.1 tok/s, which follow from its own bytes and waits."""
        self.assertIn("ADR-009 as first written", roofline.__doc__)
        self.assertIn("12.31 ms and 174.1 tok/s", roofline.__doc__)
        k2 = roofline.Cfg()
        self.assertAlmostEqual(roofline.tp2_step_s(k2) * 1e3, 12.18, delta=0.006)
        self.assertAlmostEqual(roofline.A2 / roofline.tp2_step_s(k2), 175.9, delta=0.06)
        revised = roofline.ADR009_REVISED_RANK_BYTES / roofline.PRACTICAL + roofline.launches(k2) * roofline.LAUNCH_S + roofline.ADR009_REVISED_WAIT_S
        self.assertAlmostEqual(revised * 1e3, 12.31, delta=0.006)
        self.assertAlmostEqual(roofline.A2 / revised, 174.1, delta=0.06)
        source = Path(roofline.__file__).read_text(encoding="utf-8")
        copy = self.root / "roofline.py"
        copy.write_text(source.replace("2181.6e6, 1.30e-3", "2181.6e6, 1.40e-3", 1), encoding="utf-8")
        p = subprocess.run([sys.executable, "-IB", str(copy), "--check"], capture_output=True, text=True)
        self.assertEqual((p.returncode == 0, "passed" in p.stdout), (False, False), p.stderr)

    def test_a_block_that_fits_in_the_time_takes_that_time(self):
        """Of one more MB of a block, each of two ranks streams half: but of what both read, all. The column said 110.0 MB
        for K = 2 under TP = 2, which would take 312 µs."""
        rows = [[c.strip() for c in line.split("|")[1:-1]] for line in self.report().split("against 300 µs\n")[1].split("\n###")[0].splitlines() if line.startswith("| K")]
        self.assertEqual(len(rows), 8)
        for name, bandwidth, block, streaming, fixed, _, fits, _ in rows:
            ranks = 2 if "TP = 2" in name else 1
            more = (float(fits) - float(block)) / ranks / float(bandwidth) * 1e3  # MB over GB/s, in µs
            self.assertAlmostEqual(float(streaming) + more + float(fixed), 300, delta=0.5, msg=name)

    def test_a_target_out_of_reach_has_no_acceptance(self):
        """The search ended at its upper bound, 0.999, and that was printed as what a drafter needs."""
        line = lambda: next(x for x in self.report().splitlines() if x.startswith("- per-position acceptance a one-pass drafter needs"))
        self.assertRegex(line(), r"its bytes: 0\.\d{3}, 0\.\d{3}, 0\.\d{3}$")
        with mock.patch.object(roofline, "TARGET", 2000.0):
            self.assertTrue(line().endswith("its bytes: —, —, —"), line())
            self.assertRegex(self.report(), r"K = 12: mean_a \d+\.\d\d, a constant p of —\n")

    def test_a_second_report_is_the_same(self):
        first = self.report()
        self.assertEqual(self.report(), first)
        self.assertEqual(re.findall(r"^### (\d+)\.", first, re.M), [str(i) for i in range(1, 22)])


if __name__ == "__main__":
    unittest.main()
