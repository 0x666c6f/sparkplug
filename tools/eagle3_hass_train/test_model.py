"""model.py against the crate, the `safetensors` library, and what a broken input does to it.

Runs with both pytest and python3 -m unittest, on the CPU. Without PyTorch the tests of the drafter are skipped.
"""

from __future__ import annotations

import json
import os
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple
from unittest import mock

import numpy as np

TOOL_DIR = Path(__file__).resolve().parent
CRATE = TOOL_DIR.parent.parent / "crates" / "sparkplug-eagle3" / "src"
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))
os.environ.setdefault("OMP_NUM_THREADS", "1")  # Before torch loads: for such small models more threads only cost time.

from model import (  # noqa: E402
    HAS_TORCH,
    Eagle3Arch,
    build_default_metadata,
    compute_mxfp8_qscale_f32,
    expected_inventory,
    read_safetensors_header,
    round_bf16_np,
    write_safetensors_raw,
)

try:
    import safetensors
except ImportError:
    safetensors = None

if HAS_TORCH:
    import torch
    from model import Eagle3ThreeTapDrafter, FrozenTrunkHooks, kv_fp8_torch
    from test_rollout import golden_case


def setUpModule() -> None:
    mock.patch("os.fsync").start()  # The disk may be busy, and no test here pulls the plug.


def tearDownModule() -> None:
    mock.patch.stopall()


class _InTempDir(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)


class TestTheCrateHasTheSame(unittest.TestCase):
    def test_architecture(self) -> None:
        text = (CRATE / "arch.rs").read_text(encoding="utf-8")
        for name in ("nemochonk_nano", "tiny"):
            with self.subTest(arch=name):
                body = re.search(rf"pub fn {name}\(\) -> Eagle3Arch \{{(.*?)\n    \}}", text, re.S).group(1)
                want = {k: float(v.replace("_", "")) for k, v in re.findall(r"(\w+): ([\d._e-]+)[ ,]", body)}
                want["taps"] = [int(t) for t in re.search(r"taps: \[([\d, ]+)\]", body).group(1).split(",")]
                arch = getattr(Eagle3Arch, name)()
                got = {k: list(v) if k == "taps" else v for k, v in vars(arch).items()}
                self.assertEqual(got, want)

    def test_metadata(self) -> None:
        text = (CRATE / "fixture.rs").read_text(encoding="utf-8")
        body = re.search(r"V7_STOCK_METADATA: .*? = \[(.*?)\n\];", text, re.S).group(1)
        want = dict(re.findall(r'\("([^"]+)", "([^"]+)"\)', body))
        self.assertEqual(len(want), 16)
        got = build_default_metadata(
            epoch=3,
            opt_step=642,
            ss_prob=0.25,
            val_alpha=[0.6439, 0.5748, 0.5426, 0.5186, 0.5034],
            val_e_l={3: 2.3272, 4: 2.5140, 5: 2.6473},
        )
        self.assertEqual(got, want)

    def test_metadata_names_the_l1_loss_where_it_has_a_part(self) -> None:
        self.assertEqual(build_default_metadata(l1_weight=0.1)["l1_weight"], "0.1")
        with self.assertRaises(ValueError):
            build_default_metadata(val_alpha=[float("nan")])


class TestSafeTensorsFile(_InTempDir):
    TENSORS = {
        "b.weight": ("BF16", (2, 2), b"\x80\x3f" * 4),
        "a.weight": ("BF16", (3,), b"\x00\x40" * 3),
        "a.qscale_weight": ("F32", (1,), struct.pack("<f", 0.5)),
    }

    @unittest.skipUnless(HAS_TORCH and safetensors, "PyTorch or safetensors is not installed in this environment")
    def test_it_is_the_file_that_the_library_writes(self) -> None:
        """To the byte: F32 before BF16, each by name, and a header padded so that the payload is aligned."""
        from safetensors.torch import save

        dtypes = {"F32": torch.float32, "BF16": torch.bfloat16}
        tensors = {k: torch.frombuffer(bytearray(raw), dtype=dtypes[d]).reshape(s) for k, (d, s, raw) in self.TENSORS.items()}
        for metadata in (None, {"base_model": "é"}, {"base_model": "four"}):
            with self.subTest(metadata=metadata):
                path = write_safetensors_raw(self.dir / "ours.safetensors", self.TENSORS, metadata)
                self.assertEqual(path.read_bytes(), save(tensors, metadata))
                self.assertEqual(read_safetensors_header(path)[1] % 8, 0)

    def test_what_is_no_tensor_of_a_drafter_is_refused(self) -> None:
        for name, tensor in (("x", ("F16", (1,), b"\0\0")), ("x", ("BF16", (2,), b"\0\0")), ("__metadata__", ("BF16", (1,), b"\0\0"))):
            with self.subTest(name=name, tensor=tensor), self.assertRaisesRegex(ValueError, name):
                write_safetensors_raw(self.dir / "out", {name: tensor})
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_a_write_that_fails_leaves_the_old_file(self) -> None:
        path = self.dir / "out.safetensors"
        write_safetensors_raw(path, self.TENSORS)
        old = path.read_bytes()
        with self.subTest("metadata that no UTF-8 holds"), self.assertRaises(ValueError):
            write_safetensors_raw(path, self.TENSORS, {"note": "\ud800"})
        with self.subTest("no space for the last tensor"), self.assertRaises(OSError):
            with mock.patch("os.fsync", side_effect=OSError("disk full")):
                write_safetensors_raw(path, self.TENSORS)
        self.assertEqual(path.read_bytes(), old)
        self.assertEqual(list(self.dir.iterdir()), [path])

    def test_a_header_that_does_not_describe_the_file_is_refused(self) -> None:
        def file(header: object, payload: bytes = b"\0" * 8) -> bytes:
            raw = header if isinstance(header, bytes) else json.dumps(header).encode()
            return struct.pack("<Q", len(raw)) + raw + payload

        def entry(start: int, end: int, dtype: str = "F32", shape: Tuple[object, ...] = (1,)) -> Dict[str, object]:
            return {"dtype": dtype, "shape": list(shape), "data_offsets": [start, end]}

        path = self.dir / "in.safetensors"
        path.write_bytes(file({"a": entry(0, 4), "b": entry(4, 8)}))
        self.assertEqual(sorted(read_safetensors_header(path)[0]), ["a", "b"])
        for what, content in {
            "nothing": b"",
            "no whole length": b"\x10\0\0",
            "a header longer than the file": struct.pack("<Q", 1 << 62) + b"{}",
            "a header that is cut off": file({"a": entry(0, 8, shape=(2,))})[:20],
            "no JSON": file(b"{not json}"),
            "no UTF-8": file(b'{"\xff": 1}'),
            "no object": file([1, 2]),
            "nesting without an end": file(b"[" * 200_000),
            "an entry that is none": file({"a": 3}),
            "no offsets": file({"a": {"dtype": "F32", "shape": [2]}}),
            "a hole": file({"a": entry(0, 2, "BF16"), "b": entry(4, 8)}),
            "two tensors in one place": file({"a": entry(0, 8, shape=(2,)), "b": entry(4, 8)}),
            "an end before its start": file({"a": entry(0, 8, shape=(2,)), "b": entry(8, 4)}),
            "a shape of another size": file({"a": entry(0, 8, shape=(3,))}),
            "a size that is no number": file({"a": entry(0, 8, shape=("2",))}),
            "bytes that no tensor has": file({"a": entry(0, 4)}),
            "a payload that is cut off": file({"a": entry(0, 16, shape=(4,))}),
        }.items():
            path.write_bytes(content)
            with self.subTest(what), self.assertRaisesRegex(ValueError, "in.safetensors"):
                read_safetensors_header(path)


class TestQscale(unittest.TestCase):
    def test_it_is_the_smallest_power_of_two_that_fits_the_group(self) -> None:
        rng = np.random.default_rng(0)
        w = rng.standard_normal((32, 64)).astype(np.float32) * np.exp2(rng.integers(-20, 20, (32, 1))).astype(np.float32)
        largest = np.abs(round_bf16_np(w)).reshape(32, 2, 32).max(axis=-1)
        scaled = largest / compute_mxfp8_qscale_f32(w)
        self.assertLessEqual(scaled.max(), 448.0)
        self.assertGreater(scaled.min(), 224.0)

    def test_a_weight_without_a_scale_is_refused(self) -> None:
        good = np.ones((2, 64), np.float32)
        for bad in (np.nan, np.inf, -np.inf, 3.402e38):  # the last one is finite until it is rounded to BF16
            w = good.copy()
            w[1, 40] = bad
            with self.subTest(weight=bad), self.assertRaisesRegex(ValueError, "not finite"):
                compute_mxfp8_qscale_f32(w)
        for w, group in ((good[0], 32), (good[:, :40], 32), (good, 0)):
            with self.subTest(shape=w.shape, group=group), self.assertRaises(ValueError):
                compute_mxfp8_qscale_f32(w, group)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestKvAsStored(unittest.TestCase):
    def test_it_is_the_nearest_e4m3_value(self) -> None:
        """Against a search among all of them. Of two as near, it is the one with an even code."""
        codes = np.array([c for c in range(256) if c & 0x7F != 0x7F])
        exponent, mantissa = codes >> 3 & 15, (codes & 7) / 8
        values = np.where(codes & 0x80, -1, 1) * (mantissa + (exponent > 0)) * np.exp2(np.maximum(exponent, 1) - 7)
        rng = np.random.default_rng(3)
        x = rng.standard_normal((40, 256)) * np.exp2(rng.uniform(-9, 9, (40, 256)))
        x[0] = 0.0
        x[1, :5] = (448.0, 1.0625, 1.1875, 2.0**-10, 3 * 2.0**-10)  # with a scale of 1: ties, two of them below 2^-6
        x[1, 5:128] = 0.0
        x = round_bf16_np(x.astype(np.float32))
        got = kv_fp8_torch(torch.from_numpy(x).to(torch.bfloat16)).float().numpy()
        for row, stored in zip(x.reshape(-1, 128).astype(np.float64), got.reshape(-1, 128)):
            largest = np.abs(row).max()
            scale = np.exp2(np.ceil(np.log2(largest / 448.0))) if largest else 1.0
            nearest = np.argmin(np.abs(row[:, None] / scale - values) + 1e-12 * (codes & 1), axis=1)
            np.testing.assert_array_equal(stored, values[nearest] * scale)

    def test_the_gradient_goes_through(self) -> None:
        x = torch.randn(3, 128, requires_grad=True)
        (kv_fp8_torch(x) * torch.arange(128.0)).sum().backward()
        self.assertTrue(torch.equal(x.grad, torch.arange(128.0).expand(3, -1)))


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestTrunkHooks(unittest.TestCase):
    def _tensors(self, **others: object) -> Dict[str, object]:
        a = Eagle3Arch.tiny()
        return {
            "embed": torch.zeros(a.vocab, a.d_model),
            "lm_head": torch.zeros(a.shortlist, a.d_model),
            "router_bias": torch.zeros(a.experts),
            "expert_w1": torch.zeros(a.experts, a.n_mid, a.k_lat),
            "expert_w2": torch.zeros(a.experts, a.k_lat, a.n_mid),
            "head_ids": torch.arange(a.shortlist),
            **others,
        }

    def test_no_gradient_gathers_in_the_trunk(self) -> None:
        a = Eagle3Arch.tiny()
        trunk = {k: v if k == "head_ids" else torch.nn.Parameter(torch.randn_like(v)) for k, v in self._tensors().items()}
        hooks = FrozenTrunkHooks(**trunk)
        hooks.check(a)
        normed, _ = Eagle3ThreeTapDrafter(a).forward_block(torch.zeros(1, 3, dtype=torch.long), torch.randn(1, 3, a.d_model), hooks)
        Eagle3ThreeTapDrafter(a).project_logits(normed, hooks).sum().backward()
        self.assertEqual([k for k, v in trunk.items() if v.grad is not None], [])

    def test_the_ids_of_the_head_are_tokens(self) -> None:
        a = Eagle3Arch.tiny()
        ids = torch.arange(a.shortlist)
        for what, bad in (("beyond", ids + a.vocab - a.shortlist + 1), ("negative", ids - 1), ("no integers", ids.float())):
            with self.subTest(what), self.assertRaises(ValueError):
                FrozenTrunkHooks(**self._tensors(head_ids=bad))
        with self.assertRaisesRegex(ValueError, "no rows"):
            FrozenTrunkHooks(**self._tensors(head_ids=ids[:0], lm_head=torch.zeros(0, a.d_model)))
        self.assertEqual(FrozenTrunkHooks(**self._tensors(head_ids=ids.int())).head_ids.dtype, torch.int64)

    def test_bit_patterns_are_not_taken_for_values(self) -> None:
        """NumPy has no BF16, so that a table read with it is one of integers until someone views it as BF16."""
        for name in ("embed", "lm_head", "router_bias", "expert_w1", "expert_w2"):
            patterns = self._tensors()[name].to(torch.bfloat16).view(torch.int16)
            with self.subTest(name), self.assertRaisesRegex(ValueError, f"{name} of the trunk is torch.int16"):
                FrozenTrunkHooks(**self._tensors(**{name: patterns}))

    def test_half_of_the_experts_are_not_taken_for_none(self) -> None:
        for name in ("expert_w1", "expert_w2"):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "belong together"):
                FrozenTrunkHooks(**self._tensors(**{name: None}))
        FrozenTrunkHooks(**self._tensors(expert_w1=None, expert_w2=None)).check(Eagle3Arch.tiny())

    def test_a_trunk_of_another_shape_is_refused(self) -> None:
        a = Eagle3Arch.tiny()
        for name in ("embed", "lm_head", "router_bias", "expert_w1", "expert_w2"):
            tensor = self._tensors()[name]
            hooks = FrozenTrunkHooks(**self._tensors(**{name: torch.zeros(*tensor.shape[:-1], tensor.shape[-1] + 1)}))
            with self.subTest(name), self.assertRaisesRegex(ValueError, name):
                hooks.check(a)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestDrafter(_InTempDir):
    def test_the_file_holds_the_drafter_that_was_trained(self) -> None:
        """FP32 weights in training, BF16 in the file: both draft the same, to the last bit."""
        model, hooks, tokens, taps = golden_case()
        torch.manual_seed(0)
        with torch.no_grad():
            for weight in model.parameters():
                weight.mul_(1 + 0.01 * torch.rand_like(weight))  # not BF16 any more
        path = model.export_safetensors(self.dir / "drafter.safetensors")
        again = Eagle3ThreeTapDrafter(model.arch)
        _, missing = again.load_base_mtp_weights(self._read(path), with_fusion=True)
        self.assertEqual(missing, [])
        for bf16 in (False, True):
            with self.subTest(autocast=bf16), torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                trained, loaded = (m.forward_block(tokens, m.fuse_taps(*taps.unbind(dim=2)), hooks)[0] for m in (model, again))
                self.assertTrue(torch.equal(trained, loaded))

    @staticmethod
    def _read(path: Path) -> Dict[str, "torch.Tensor"]:
        header, start = read_safetensors_header(path)
        raw = path.read_bytes()[start:]
        out = {}
        for name, entry in header.items():
            if name != "__metadata__":
                dtype = {"F32": torch.float32, "BF16": torch.bfloat16}[entry["dtype"]]
                begin, end = entry["data_offsets"]
                out[name] = torch.frombuffer(bytearray(raw[begin:end]), dtype=dtype).reshape(entry["shape"])
        return out

    def test_row_by_row_through_the_cache_is_the_same_as_all_at_once(self) -> None:
        model, hooks, tokens, taps = golden_case()
        hidden = model.fuse_taps(*taps.unbind(dim=2))
        with torch.no_grad():
            whole, _ = model.forward_block(tokens, hidden, hooks)
            cache, rows = None, []
            for part in ([0], [1], [2, 3, 4], [5], [6, 7, 8, 9, 10, 11]):
                out, cache = model.forward_block(tokens[:, part], hidden[:, part], hooks, kv_cache=cache)
                rows.append(out)
        torch.testing.assert_close(torch.cat(rows, dim=1), whole, rtol=0, atol=0.02)

    def test_close_experts_are_told_apart_and_of_two_alike_it_is_the_lower(self) -> None:
        """The engine sorts FP32 keys. In BF16, as autocast has them, 2.004 is 2."""
        a = Eagle3Arch.tiny()
        model = Eagle3ThreeTapDrafter(a)
        layer = model.mtp_layers[0]
        hooks = FrozenTrunkHooks.random_synthetic(a, torch.device("cpu"))
        x = torch.zeros(1, 1, a.d_model, dtype=torch.bfloat16)
        x[..., 0], x[..., 1] = 1.0, 2.0**-6
        for low, picked in ((1.0, {6, 7}), (0.0, {0, 7})):  # expert 6 has a little more than 0 to 5, or as much
            with torch.no_grad():
                layer.gate.weight.zero_()
                layer.gate.weight[:, 0] = 2.0
                layer.gate.weight[6, 1] = low / 4
                layer.gate.weight[7, 0] = 3.0
            for bf16 in (False, True):
                seen: List[int] = []
                table = mock.MagicMock(wraps=hooks.expert_w1)
                table.__getitem__.side_effect = lambda e: (seen.append(e), hooks.expert_w1[e])[1]
                watched = mock.Mock(router_bias=hooks.router_bias, expert_w1=table, expert_w2=hooks.expert_w2)
                with self.subTest(low=low, autocast=bf16), torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    layer._routed_moe(x, watched)
                    self.assertEqual(set(seen), picked)

    def test_the_backward_pass_keeps_no_copy_of_an_expert(self) -> None:
        """One is 12.6 MB at full size, where a pass over 4 x 1,024 tokens has some 40,000 routes."""
        a = Eagle3Arch.tiny()
        layer = Eagle3ThreeTapDrafter(a).mtp_layers[0]
        hooks = FrozenTrunkHooks.random_synthetic(a, torch.device("cpu"))  # in BF16, as a trunk has them
        own = {t.untyped_storage().data_ptr() for t in (hooks.expert_w1, hooks.expert_w2)}
        experts, copies = 0, []

        def keep(t: "torch.Tensor") -> "torch.Tensor":
            nonlocal experts
            if set(t.shape[-2:]) == {a.n_mid, a.k_lat}:
                experts += 1
                if t.untyped_storage().data_ptr() not in own:
                    copies.append(tuple(t.shape))
            return t

        with torch.autograd.graph.saved_tensors_hooks(keep, lambda t: t):
            layer._routed_moe(torch.randn(3, 5, a.d_model), hooks)  # 30 routes, so that no table of rows is as large as a matrix
        self.assertGreater(experts, 0)
        self.assertEqual(copies, [])

    def test_a_small_gradient_is_as_exact_as_a_large_one(self) -> None:
        """A step's loss is a mean over thousands of rows. FP16 would leave the gradient of one a digit or two, or none."""
        model, hooks, tokens, taps = golden_case()
        for bf16 in (False, True):
            grads = []
            for scale in (1.0, 2.0**-20):
                model.zero_grad()
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                    normed, _ = model.forward_block(tokens, model.fuse_taps(*taps.unbind(dim=2)), hooks)
                    loss = model.project_logits(normed, hooks).logsumexp(dim=-1).sum()
                (loss * scale).backward()
                grads.append({name: weight.grad / scale for name, weight in model.named_parameters()})
            differ = [name for name, grad in grads[0].items() if not torch.equal(grad, grads[1][name])]
            with self.subTest(autocast=bf16):
                self.assertGreater(min(float(grad.abs().max()) for grad in grads[0].values()), 0.0)
                self.assertEqual(differ, [])

    def test_a_drafter_that_is_not_finite_is_not_exported(self) -> None:
        path = self.dir / "drafter.safetensors"
        for name in ("mtp_norm", "mtp_fc_3tap.weight", "mtp_layers.0.gate.weight"):
            for bad in (float("nan"), float("-inf"), 3.402e38):
                model = Eagle3ThreeTapDrafter(Eagle3Arch.tiny())
                with torch.no_grad():
                    model.get_parameter(name).view(-1)[-1] = bad
                with self.subTest(name=name, value=bad), self.assertRaisesRegex(ValueError, name):
                    model.export_safetensors(path)
        self.assertFalse(path.exists())


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestLoadingWeights(unittest.TestCase):
    def setUp(self) -> None:
        self.arch = Eagle3Arch.tiny()
        torch.manual_seed(1)
        self.weights = {s.name: torch.randn(s.shape) for s in expected_inventory(self.arch) if s.dtype == "BF16"}
        self.model = Eagle3ThreeTapDrafter(self.arch)

    def test_the_names_of_a_file_and_of_a_state_dict_both_load(self) -> None:
        """All 17 of them: the seven norms are `mtp_norm.weight` in the one and `mtp_norm` in the other."""
        loaded, missing = self.model.load_base_mtp_weights(self.weights)
        self.assertEqual((len(loaded), missing), (17, []))
        for name, value in self.model.state_dict().items():
            want = self.weights[name if name in self.weights else f"{name}.weight"]
            self.assertTrue(torch.equal(value, want * (name != "mtp_fc_3tap.weight")), name)
        other = Eagle3ThreeTapDrafter(self.arch)
        self.assertEqual(len(other.load_base_mtp_weights(self.model.state_dict())[0]), 17)
        self.assertTrue(torch.equal(other.mtp_norm, self.model.mtp_norm))

    def test_the_fusion_loads_only_where_it_is_wanted(self) -> None:
        self.model.load_base_mtp_weights(self.weights, with_fusion=True)
        self.assertTrue(torch.equal(self.model.mtp_fc_3tap.weight, self.weights["mtp_fc_3tap.weight"]))
        self.model.load_base_mtp_weights(self.weights)
        self.assertEqual(int(self.model.mtp_fc_3tap.weight.count_nonzero()), 0)

    def test_what_is_missing_is_named(self) -> None:
        del self.weights["mtp_norm.weight"], self.weights["mtp_layers.0.gate.weight"]
        loaded, missing = self.model.load_base_mtp_weights(self.weights)
        self.assertEqual((len(loaded), sorted(missing)), (15, ["mtp_layers.0.gate.weight", "mtp_norm"]))

    def test_a_tensor_that_does_not_fit_is_refused_and_none_is_loaded(self) -> None:
        name = "mtp_linear.weight"
        good = self.weights[name]
        broken = good.clone()
        broken[3, 5] = float("nan")
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        for what, bad in {
            "one that broadcasts": torch.ones(1),
            "a transposed one": good.T,
            "codes instead of values": good.to(torch.int8),
            "one with a NaN": broken,
        }.items():
            with self.subTest(what), self.assertRaisesRegex(ValueError, name):
                self.model.load_base_mtp_weights({**self.weights, name: bad})
            for key, value in self.model.state_dict().items():
                self.assertTrue(torch.equal(value, before[key]), key)


if __name__ == "__main__":
    unittest.main()
