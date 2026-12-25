#!/usr/bin/env python3
"""Tests of the scripts of tools/ that compute from a checkpoint or from what a compiler says: their figures on toy
input, and that they refuse input which they could only misread. No checkpoint, no toolkit, no library, no GPU.

Usage:
    python3 -IB tools/ci/test_analysis.py
"""
import base64
import contextlib
import io
import json
import math
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import byte_budget  # noqa: E402
import ckpt_inventory  # noqa: E402
import dead_units  # noqa: E402
import ptxas_spill_audit as audit  # noqa: E402
import roofline_200tps as roofline  # noqa: E402

BUILD_RS = ROOT / "crates/sparkplug-cuda/build.rs"
CORPUS = ROOT / "crates/sparkplug-format/tests/data/tok_golden_v15.json"


def run(tool, *args):
    """(exit status, standard output, standard error) of a script."""
    out, err, status = io.StringIO(), io.StringIO(), 0
    with mock.patch.object(sys, "argv", [tool.__name__, *map(str, args)]), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            tool.main()
        except SystemExit as e:
            status = e.code or 0
            if isinstance(status, str):  # as the interpreter ends
                print(status, file=sys.stderr)
                status = 1
    return status, out.getvalue(), err.getvalue()


def imported_without(libraries, script):
    """A script whose libraries are not on every machine, with stand-ins for them."""
    with mock.patch.dict(sys.modules, {name: mock.MagicMock(__version__="0") for name in libraries}):
        return __import__(script)


def shard(path, tensors, cut=0):
    """Writes a SafeTensors file of {name: (type, shape, bytes)}, but for its last `cut` bytes. No bytes: a hole."""
    header, end = {"__metadata__": {"format": "pt"}}, 0
    for name, (dtype, shape, data) in tensors.items():
        begin, end = end, end + (math.prod(shape) * ckpt_inventory.ITEM[dtype] if data is None else len(data))
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [begin, end]}
    text = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        for name, (_, _, data) in tensors.items():
            if data is not None:
                f.seek(8 + len(text) + header[name]["data_offsets"][0])
                f.write(data)
        f.truncate(8 + len(text) + end - cut)


class Files(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)


class Inventory(Files):
    FIRST, SECOND = "consolidated-00001-of-00002.safetensors", "consolidated-00002-of-00002.safetensors"
    A, B, C = ("BF16", (2, 3), b"abcdefghijkl"), ("U8", (5,), b"mnopq"), ("F32", (), b"rstu")

    def whole(self):
        shard(self.root / self.FIRST, {"layers.0.a": self.A, "layers.1.a": self.A})
        shard(self.root / self.SECOND, {"b": self.B, "c": self.C})

    def test_a_whole_checkpoint(self):
        self.whole()
        tensors, shards = ckpt_inventory.read_headers(self.root)
        self.assertEqual({k: (t["dtype"], tuple(t["shape"]), t["shard"]) for k, t in tensors.items()}, {
            "layers.0.a": ("BF16", (2, 3), self.FIRST), "layers.1.a": ("BF16", (2, 3), self.FIRST), "b": ("U8", (5,), self.SECOND), "c": ("F32", (), self.SECOND),
        })
        for name, (_, _, data) in {"layers.1.a": self.A, "b": self.B, "c": self.C}.items():
            t = tensors[name]
            self.assertEqual((self.root / t["shard"]).read_bytes()[t["offset"] :][: t["bytes"]], data, name)
        self.assertEqual([s["tensors"] for s in shards.values()], [2, 2])
        status, out, err = run(ckpt_inventory, self.root)
        self.assertEqual((status, err), (0, ""))
        self.assertIn("tensors 4 payload_bytes 33\n", out)
        self.assertIn("3 collapsed groups\n", out)

    def test_what_is_not_whole_is_refused(self):
        def only_one():
            (self.root / self.SECOND).unlink()

        def twice():
            shard(self.root / self.SECOND, {"layers.1.a": self.A})

        def another_shape():
            shard(self.root / self.SECOND, {"b": ("BF16", (5,), b"mnopq")})

        def cut_to(size):
            def cut():
                with open(self.root / self.SECOND, "r+b") as f:
                    f.truncate(size if size >= 0 else (self.root / self.SECOND).stat().st_size + size)
            return cut

        for why, spoil, says in (
            ("a shard is missing", only_one, "1 of the 2 shards"),
            ("a shard lacks its last byte", cut_to(-1), "cut short: c ends at"),
            ("a shard ends in its header", cut_to(60), "60 bytes cannot hold a header of"),
            ("a shard ends in the length of its header", cut_to(5), "5 bytes cannot hold a header of"),
            ("a shard is empty", cut_to(0), "0 bytes cannot hold a header of"),
            ("an error page was saved", lambda: (self.root / self.SECOND).write_text("<!DOCTYPE html>"), "not a SafeTensors file"),
            ("a tensor is in two shards", twice, f"layers.1.a is in {self.FIRST} too"),
            ("a tensor has other bytes", another_shape, "b has 5 bytes, which are not BF16 [5]"),
        ):
            with self.subTest(why):
                self.whole()
                spoil()
                status, out, err = run(ckpt_inventory, self.root)
                self.assertEqual((status, out), (1, ""), "no figure of a checkpoint that is not whole")
                self.assertIn(says, err)

    def test_a_directory_without_a_checkpoint_is_refused(self):
        for root in (self.root, self.root / "nowhere"):
            status, out, err = run(ckpt_inventory, root)
            self.assertEqual((status, out, err), (1, "", f"{root}: no consolidated-*.safetensors\n"))


class DeadUnits(Files):
    HID, LAT = dead_units.HID, dead_units.LAT
    SHARD = "consolidated-00001-of-00001.safetensors"
    DEAD = [*range(90), *range(200, 220, 2)]  # 100 units, in the low and the high half of their byte

    def w2(self, dead=(), but_for_one_row=()):
        """A `w2` with zeros of both signs in the columns `dead`. Those of `but_for_one_row` have one value more."""
        row = bytearray(b"\x11" * (self.HID // 2))
        for u in (*dead, *but_for_one_row):
            row[u // 2] = row[u // 2] & 0xF0 >> 4 * (u % 2) | (8 if u % 3 else 0) << 4 * (u % 2)
        rows = bytearray(row * self.LAT)
        for u in but_for_one_row:
            rows[(self.LAT - 1) * len(row) + u // 2] |= 1 << 4 * (u % 2)
        return "U8", (self.LAT, self.HID // 2), bytes(rows)

    def checkpoint(self, cut=0):
        """Two latent MoE blocks, a block with a dense MLP, and the one expert in each that `--per-block 1` reads."""
        moe = {"num_experts": 512, "expert_hidden_dim": self.HID, "expert_latent_dim": self.LAT}
        (self.root / "params.json").write_text(json.dumps({"hybrid_layer_pattern": "MEM-*E", "moe": moe}))
        live = b"\x11" * (self.LAT // 2)
        w1 = "U8", (self.HID, self.LAT // 2), live * (self.HID - 5) + (b"\x08\x80" * len(live))[: len(live)] * 5
        shard(self.root / self.SHARD, {
            "layers.0.experts.256.w1.weight": w1, "layers.0.experts.256.w2.weight": self.w2(self.DEAD, but_for_one_row=(1000, 1001, 1002)),
            "layers.4.experts.256.w1.weight": w1, "layers.4.experts.256.w2.weight": self.w2(),
        }, cut)

    def test_the_census_counts_what_is_dead_and_nothing_else(self):
        self.checkpoint()
        status, out, err = run(dead_units, self.root, "--per-block", 1, "--w1")
        self.assertEqual((status, err), (0, ""))
        # 3,996 live units of 4,096 take 4,000 rows of w1 and 4,032 columns of w2: (96 + 64) / 8,192 can go.
        self.assertIn("| 0 | 51,200 | 2.441% | 100 / 100 / 100 | 1.953% |\n| 2 | 0 | 0.000% | 0 / 0 / 0 | 0.000% |\n", out)
        self.assertIn("dead units, scaled: 51,200 of 4,194,304 (1.221%)\n", out)
        self.assertIn("all-zero rows of w1, scaled: 5,120\n", out)

    def test_bytes_that_are_not_there_are_not_dead_units(self):
        self.checkpoint(cut=self.LAT * self.HID // 4)  # half of the last expert's w2
        status, out, err = run(dead_units, self.root, "--per-block", 1)
        self.assertEqual((status, out), (1, ""))
        self.assertIn("cut short: layers.4.experts.256.w2.weight ends at", err)

    def test_a_sample_that_is_no_divisor_is_a_wrong_call(self):
        for n in (0, -64, 3, 1024):
            status, _, err = run(dead_units, self.root, "--per-block", n)
            self.assertEqual((status, "has to be a divisor of 512" in err), (2, True), n)


class Budget(Files):
    """The reference checkpoint as byte_budget.py expects it, with holes for payloads. The figures are those of
    `cv1_…` in crates/sparkplug-format/src/convert/plan.rs: gate CV-1 says that the two planners agree."""

    PARAMS = {
        "dim": 3072, "n_layers": 72, "hidden_dim": 12288, "vocab_size": 262144,
        "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        "moe": {"num_experts": 512, "expert_hidden_dim": 4096, "expert_latent_dim": 768},
        "gdp": {"n_qk_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "num_householder": 3},
    }
    META = {"params.json": 3_908, "tekken.json": 33_528_416, "TOKTAB": 3_236_820}
    SHARD = "consolidated-00001-of-00001.safetensors"

    def setUp(self):
        super().setUp()
        (self.root / "params.json").write_text(json.dumps(self.PARAMS))
        vocab = [{"token_bytes": base64.b64encode(t).decode()} for t in (b"a", b"bc", b"def", b"past the end")]
        config = {"version": "v15", "pattern": "x+", "default_vocab_size": 5, "default_num_special_tokens": 2}
        (self.root / "tekken.json").write_text(json.dumps({"config": config, "vocab": vocab, "special_tokens": [{}, {}]}))
        asked = {}
        with mock.patch.object(byte_budget, "read_headers", return_value=({}, {})), \
                mock.patch.object(byte_budget.Budget, "expect", lambda _, name, shape, dtype: asked.update({name: (dtype, shape, None)})):
            self.build()
        shard(self.root / self.SHARD, asked)

    def build(self, recipe="w25-int4-mxfp8"):
        return byte_budget.build(self.root, recipe, 44_800, None)

    def test_the_layout_is_that_of_the_converter(self):
        for recipe, payload, end in (("w25-int4-mxfp8", 31_754_837_438, 31_794_925_568), ("mxfp4", 54_303_415_742, 54_343_503_872)):
            b, *_ = self.build(recipe)
            sections, *rest = byte_budget.layout(b, self.META)
            self.assertEqual((len(b.rows), len(sections), rest), (666, 32, [36_913_152, 37_748_736, payload, end]), recipe)

    def test_the_budget_of_a_checkpoint(self):
        status, out, err = run(byte_budget, self.root)
        self.assertEqual((status, err), (0, ""))
        self.assertIn(f"TOTAL    {54_303_415_742:>15,d} B", out)
        status, out, err = run(byte_budget, self.root, "--recipe", "w25-int4-mxfp8")
        self.assertEqual((status, err), (0, ""))
        self.assertIn(f"TOTAL    {31_754_837_438:>15,d} B", out)
        self.assertIn("'n_regular': 3, 'n_special': 2, 'token_bytes_total': 6, 'token_bytes_max': 3", out)
        with open(self.root / self.SHARD, "r+b") as f:
            f.truncate((self.root / self.SHARD).stat().st_size - 1)
        status, out, err = run(byte_budget, self.root)
        self.assertEqual((status, out, "cut short" in err), (1, "", True))

    def test_the_roofline_counts_the_same_bytes(self):
        read = {}
        for (*_, nbytes, kind), count in self.build()[0].merged().items():
            read[kind] = read.get(kind, 0) + nbytes * count
        self.assertEqual((roofline.DENSE_TRUNK, roofline.Q2, roofline.HEAD_FULL, roofline.DRAFT_FIXED), tuple(read[k] for k in ("dense", "head_q2", "head_full", "draft_fixed")))
        self.assertEqual((roofline.W25_EXPERT, roofline.MXFP4_EXPERT), (byte_budget.W25_EXPERT, byte_budget.MXFP4_EXPERT))


class Roofline(unittest.TestCase):
    def test_it_reproduces_the_figures_of_the_documents(self):
        self.assertEqual(run(roofline, "--check"), (0, "roofline_200tps: self-checks passed\n", ""))


class SpillAudit(Files):
    """The audit of toy kernels, with a compiler that says what these tests tell it to."""

    CLEAN = ["MOV R1, c[0x0][0x37c]", "LDG.E R2, desc[UR4][R2.64]", "EXIT"]

    def compiler(self, kernels, spoil=lambda report, text: text):
        """`audit.run` for {file: {kernel: (stack, spill, instructions)}}. `spoil` changes what one report says."""

        def reports(src):
            of = kernels[src]
            ptxas = "".join(
                f"ptxas info    : Compiling entry function '{k}' for 'sm_121a'\nptxas info    : Function properties for {k}\n"
                f"    {stack} bytes stack frame, {spill} bytes spill stores, {spill} bytes spill loads\nptxas info    : Used 24 registers, used 0 barriers\n"
                for k, (stack, spill, _) in of.items()
            )
            usage = "Resource usage:\n" + "".join(f" Function {k}:\n  REG:24 STACK:{stack} SHARED:0 LOCAL:0 CONSTANT[0]:924 TEXTURE:0\n" for k, (stack, *_) in of.items())
            ptx = ".version 9.0\n.target sm_121a\n" + "".join(f".visible .entry {k}(\n\t.param .u64 {k}_param_0\n)\n.maxntid 256, 1, 1\n{{\n\tret;\n}}\n" for k in of)
            sass = "".join(f"\t\tFunction : {k}\n" + "".join(f"        /*{16 * i:04x}*/                   {op} ;\n" for i, op in enumerate(code)) for k, (*_, code) in of.items())
            return {name: spoil(name, text) for name, text in (("ptxas", ptxas), ("usage", usage), ("ptx", ptx), ("sass", sass))}

        def run_tool(cmd, cwd=None):
            tool, args = Path(cmd[0]).name, [str(a) for a in cmd[1:]]
            if args == ["--version"]:
                return "Cuda compilation tools, release 13.0, V13.0.88\n"
            said = reports(Path(args[-1]).name.split(".")[0] if tool == "cuobjdump" else Path(args[args.index("-c") + 1]).stem)
            if tool == "cuobjdump":
                return said["usage" if args[0] == "-res-usage" else "sass"]
            src = Path(args[args.index("-c") + 1])
            (Path(args[args.index("--keep-dir") + 1]) / f"{src.stem}.compute_121a.ptx").write_text(said["ptx"])
            return said["ptxas"]

        return run_tool

    def audit(self, kernels, *args, spoil=lambda report, text: text):
        with mock.patch.multiple(audit, run=self.compiler(kernels, spoil), demangle=lambda _, names: {n: n for n in names}):
            return run(audit, "--no-quiet", "--work", self.root, *args, *(f"{k}.cu" for k in kernels))

    def test_the_gate_judges_every_kernel(self):
        for why, kernel, status in (
            ("clean", (0, 0, self.CLEAN), 0),
            ("a spill", (8, 4, self.CLEAN), 1),
            ("an array on the stack", (32, 0, self.CLEAN), 1),
            ("local memory, of which only the machine code tells", (0, 0, ["LDL R0, [R1]", *self.CLEAN]), 1),
            ("a 32-bit address", (0, 0, ["ULEA UR4, UR6, UR7, 0x2", *self.CLEAN, "LDG.E R2, desc[UR8][UR4.64]"]), 1),
        ):
            with self.subTest(why):
                got, out, err = self.audit({"a": {"k_a": (0, 0, self.CLEAN)}, "b": {"k_b": kernel}}, "--fail-on-spill")
                self.assertEqual(got, status, err)
                self.assertIn("2 kernels in 2 files", err)
                self.assertIn("`k_a`", out)
                self.assertEqual(self.audit({"b": {"k_b": kernel}})[0], 0, "a report, without the gate")

    def test_the_gate_does_not_pass_without_a_kernel(self):
        none, one = {}, {"k_a": (0, 0, self.CLEAN)}
        self.assertEqual(self.audit({"a": one, "none": none})[0], 0, "a report may have a file without kernels")
        for kernels, says in (({"none": none}, "no kernel to check in none.cu"), ({"a": one, "none": none}, "no kernel to check in none.cu")):
            status, _, err = self.audit(kernels, "--fail-on-spill")
            self.assertEqual((status, err.splitlines()[-1]), (1, says))
        saved = self.root / "saved.json"
        saved.write_text(json.dumps({"rows": [], "meta": {"notes": [], "versions": {"ptxas": "V13.0.88"}}}))
        status, _, err = run(audit, "--from", saved, "--fail-on-spill")
        self.assertEqual((status, err.splitlines()[-1]), (1, "no kernel to check in any file"))

    def test_a_report_in_another_format_ends_the_audit(self):
        for report, old, new, says in (
            ("ptx", ".entry", ".kernel", "the PTX has nothing on k_a"),
            ("ptxas", "Compiling entry function", "Compiling kernel", "ptxas -v has nothing on k_a"),
            ("usage", " Function ", " Kernel ", "cuobjdump -res-usage has nothing on k_a"),
            ("sass", "Function :", "Kernel :", "cuobjdump -sass has nothing on k_a"),
            ("sass", "/*", "0x", "cuobjdump -sass has nothing on k_a"),
        ):
            with self.subTest(report, no=old):
                status, out, err = self.audit({"a": {"k_a": (0, 0, self.CLEAN)}}, spoil=lambda name, text: text.replace(old, new) if name == report else text)
                self.assertEqual((status, out), (1, ""), "no table without the numbers")
                self.assertIn(f"a.cu: {says}", err)

    def test_a_saved_audit_gives_the_same_table_and_verdict(self):
        saved = self.root / "saved.json"
        status, table, _ = self.audit({"a": {"k_a": (8, 4, ["STL [R1], R0", *self.CLEAN])}}, "--json", saved, "--fail-on-spill")
        self.assertEqual((status, run(audit, "--from", saved, "--fail-on-spill")[:2]), (1, (1, table)))
        self.assertIn("| a.cu | **`k_a`** | 24 | 255 | 256 | – | 6 | 0 | 924 | 8 | 4 / 4 | 0 / 1 | 4 |", table)

    def test_the_check_for_32_bit_addresses_is_that_of_build_rs(self):
        """On the examples in the tests of build.rs: who changes the check there has to change its copy here."""
        rust = BUILD_RS.read_text(encoding="utf-8")
        code = re.findall(r'let sass = "(Function : .*?)";\s*assert\w*!\(sass_uniform_lea_hazards\(sass\)\.(?:is_empty\(\)|len\(\), (\d+))', rust, re.S)
        widths = re.findall(r'sass_written_registers\("([^"]+)", "([^"]+)"\), (\[[^\]]*\])', rust)
        self.assertTrue(len(code) >= 2 and len(widths) >= 5, "the examples of build.rs were not found")
        for text, hazards in code:
            self.assertEqual(sum(len(f["ulea"]) for f in audit.parse_sass(text).values()), int(hazards or 0), text)
        for op, dest, registers in widths:
            self.assertEqual(audit.written(op, dest), json.loads(registers), op)

    def test_a_pointer_loaded_over_an_address_is_no_hazard(self):
        # From k_expert_line<0, 1, 3, 2> under CUDA 13.5: `.128` writes UR12 to UR15.
        code = ["ULEA UR14, UR6, UR7, 0x2", "LDS R53, [UR14+0x610]", "LDCU.128 UR12, c[0x0][0x390]", "MOV.64 R10, UR14"]
        self.assertEqual(self.audit({"a": {"k_a": (0, 0, code)}}, "--fail-on-spill")[0], 0)
        self.assertEqual(self.audit({"a": {"k_a": (0, 0, [code[0], code[3]])}}, "--fail-on-spill")[0], 1)


class Cv4(Files):
    """The verdict of cv4_baseline_quant.py. What it says of one tensor needs torch and a baseline: that is told here."""

    LM = {"name": "head.lm", "format": "INT4G32_T16", "shape": [16, 32], "bytes": 384, "offset": 0}

    def verdict(self, tensors, *args, differing=0):
        cv4 = imported_without(["numpy", "torch", "safetensors"], "cv4_baseline_quant")
        (self.root / "params.json").write_text(json.dumps({"hybrid_layer_pattern": "M-"}))
        (self.root / "a.splug").touch()
        (self.root / "inspect.json").write_text(json.dumps({"tensors": tensors}))
        compared = {"codes": differing, "scales": 0, "zp": 0, "pad": 0}, {"codes": 512, "scales": 16, "zp": 16}, [], None
        with mock.patch.multiple(cv4, self_test=mock.DEFAULT, baseline=mock.DEFAULT, Checkpoint=mock.DEFAULT, compare=lambda *_: compared):
            return run(cv4, "--artifact", self.root / "a.splug", "--checkpoint-dir", self.root, "--baseline-tree", self.root, "--inspect-json", self.root / "inspect.json", *args)

    def test_a_tensor_decides(self):
        for differing, status, says in ((0, 0, "CV-4 PASS: "), (3, 1, "CV-4 FAIL: 1 of 1 tensors differ")):
            for args in ((), ("--all",), ("--sample", 5), ("--tensor", "head.lm")):
                got, out, _ = self.verdict([self.LM], *args, differing=differing)
                self.assertEqual((got, says in out), (status, True), (args, out))

    def test_nothing_compared_is_no_pass(self):
        for args in ((), ("--all",), ("--sample", 1)):
            status, out, err = self.verdict([{**self.LM, "format": "BF16"}], *args)
            self.assertEqual((status, "CV-4" in out), (1, False), args)
            self.assertIn("a.splug has no INT4G32_T16 or MXFP8_T16 tensor", err)
        for n in (0, -1):
            status, out, err = self.verdict([self.LM], "--sample", n)
            self.assertEqual((status, out, "has to be at least 1" in err), (2, "", True))


class Golden(unittest.TestCase):
    def test_the_corpus_has_the_cases_of_the_script(self):
        """`mistral_common` made it, and is not here: this holds the requests, and which of them are refused."""
        of = "mistral_common.protocol.instruct", "mistral_common.tokens.tokenizers"
        tok_golden = imported_without(["mistral_common", "mistral_common.protocol", of[0], f"{of[0]}.messages", f"{of[0]}.request", "mistral_common.tokens", of[1], f"{of[1]}.mistral"], "tok_golden")
        corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
        cases = [{"name": n, "request": {"messages": m, **({} if effort is None else {"reasoning_effort": effort})}} for n, m, effort in tok_golden.CASES]
        self.assertEqual([{k: c[k] for k in ("name", "request")} for c in corpus["cases"]], cases, "run tools/tok_golden.py again")
        self.assertEqual([c["name"] for c in corpus["cases"] if "error" in c], [c["name"] for c in cases if c["name"].endswith("_refused")])
        self.assertIn(f"mistral_common {tok_golden.VERSION},", corpus["generator"])


if __name__ == "__main__":
    unittest.main()
