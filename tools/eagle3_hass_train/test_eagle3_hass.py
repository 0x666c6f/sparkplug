"""CPU unit tests for tools/eagle3_hass_train (ADR-013).

Runs with both pytest and python3 -m unittest.
Verifies:
  1. All 25 exported SafeTensors tensor names, shapes, dtypes, and F32-then-BF16
     payload byte layout match crates/sparkplug-eagle3/src/inventory.rs directly.
  2. compute_mxfp8_qscale_f32 matches inventory.rs::reference_qscale bit-for-bit.
  3. Zero-initialized mtp_fc_3tap produces exact residual identity (h_fused == fin).
  4. Binary/mmap .e3hs shard writer & reader roundtrip.
  5. Async OpenAI-compatible on-policy collector against a local mock HTTP server.
  6. Schedule & E[L] metric helpers (ss_prob ramp 0.0 -> 0.35, E[L] at K=1..5).
  7. Full PyTorch Eagle3ThreeTapDrafter forward, zero-init residual identity,
     SafeTensors export, and K=5 HASS forward + backward + AdamW step on CPU
     (skipped cleanly when torch is not installed).
"""

from __future__ import annotations

import asyncio
import http.server
import json
import os
import re
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

TOOL_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOL_DIR.parent.parent
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))
os.environ.setdefault("OMP_NUM_THREADS", "1")  # Before torch loads: for such small models more threads only cost time.

from dataset import MmapShardDataset, ShardWriter  # noqa: E402
from generate_onpolicy import collect_trajectories  # noqa: E402
from model import (  # noqa: E402
    HAS_TORCH,
    Eagle3Arch,
    bf16_u16_to_f32,
    build_default_metadata,
    compute_mxfp8_qscale_f32,
    compute_mxfp8_qscale_f32_from_amax,
    expected_inventory,
    f32_to_bf16_u16,
    file_layout,
    fuse_3tap_np,
    read_safetensors_header,
    round_bf16_np,
    unit_rms_bf16_np,
    write_safetensors_raw,
)
from train_hass import (  # noqa: E402
    HassConfig,
    cosine_lr_multiplier,
    expected_accepted_length,
    scheduled_sampling_prob,
)

if HAS_TORCH:
    import torch
    from model import Eagle3ThreeTapDrafter, FrozenTrunkHooks
    from train_hass import hass_unroll_step, make_synthetic_batch


def _parse_inventory_rs(arch: Eagle3Arch) -> List[Tuple[str, str, Tuple[int, ...]]]:
    """Parse hf_tensors_of() directly from crates/sparkplug-eagle3/src/inventory.rs."""
    inv_path = REPO_ROOT / "crates" / "sparkplug-eagle3" / "src" / "inventory.rs"
    text = inv_path.read_text(encoding="utf-8")

    env = {
        "d": arch.d_model,
        "q": arch.dsa_q,
        "hd": arch.head_dim,
        "e": arch.experts,
        "lat": arch.k_lat,
        "sh": arch.shared_hidden,
    }

    def eval_dim(expr: str) -> int:
        expr = expr.strip()
        # Safe integer arithmetic over known dimension identifiers
        return int(eval(expr.replace("/", "//"), {"__builtins__": {}}, env))

    parsed: List[Tuple[str, str, Tuple[int, ...]]] = []
    # Match t("name", Dtype::Bf16, &[...]) and t(&b("name"), Dtype::F32, &[...])
    pat = re.compile(
        r't\(\s*(?:"([^"]+)"|&b\("([^"]+)"\)|FC_3TAP)\s*,\s*Dtype::(Bf16|F32)\s*,\s*&\[([^\]]+)\]\s*\)'
    )
    for m in pat.finditer(text):
        plain_name, block_name, dtype_rust, dims_str = m.groups()
        if plain_name is not None:
            name = plain_name
        elif block_name is not None:
            name = f"mtp_layers.0.{block_name}"
        else:
            name = "mtp_fc_3tap.weight"
        dtype = "BF16" if dtype_rust == "Bf16" else "F32"
        shape = tuple(eval_dim(p) for p in dims_str.split(",") if p.strip())
        parsed.append((name, dtype, shape))

    parsed.sort(key=lambda x: x[0])
    return parsed


class TestInventoryAndFormat(unittest.TestCase):
    def test_25_tensors_match_inventory_rs_nemochonk(self) -> None:
        arch = Eagle3Arch.nemochonk_nano()
        rust_specs = _parse_inventory_rs(arch)
        py_specs = [(s.name, s.dtype, s.shape) for s in expected_inventory(arch, include_3tap=True)]
        self.assertEqual(len(rust_specs), 25)
        self.assertEqual(py_specs, rust_specs)

        # Published stock file payload bytes: 219,652,592 - 8 - 3,048 = 219,649,536
        layout = file_layout(arch, include_3tap=True)
        total_payload = layout[-1][2]
        self.assertEqual(total_payload, 219_649_536)

        # F32 qscale tensors (7) come before BF16 weights (18), each in ASCII order
        dtypes = [spec.dtype for spec, _, _ in layout]
        self.assertEqual(dtypes[:7], ["F32"] * 7)
        self.assertEqual(dtypes[7:], ["BF16"] * 18)
        self.assertEqual([s.name for s, _, _ in layout[:7]], sorted(s.name for s, _, _ in layout[:7]))
        self.assertEqual([s.name for s, _, _ in layout[7:]], sorted(s.name for s, _, _ in layout[7:]))

    def test_25_tensors_match_inventory_rs_tiny_and_safetensors_roundtrip(self) -> None:
        arch = Eagle3Arch.tiny()
        rust_specs = _parse_inventory_rs(arch)
        layout = file_layout(arch, include_3tap=True)
        self.assertEqual(len(layout), 25)

        raw_tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {}
        for spec, _, _ in layout:
            if spec.dtype == "F32":
                arr = np.ones(spec.shape, dtype="<f4")
                raw_tensors[spec.name] = ("F32", spec.shape, arr.tobytes())
            else:
                arr = np.zeros(spec.shape, dtype="<u2")
                raw_tensors[spec.name] = ("BF16", spec.shape, arr.tobytes())

        meta = build_default_metadata(
            epoch=3,
            opt_step=642,
            ss_prob=0.25,
            val_alpha=[0.6439, 0.5748, 0.5426, 0.5186, 0.5034],
            val_e_l={3: 2.3272, 4: 2.5140, 5: 2.6473},
        )
        with tempfile.TemporaryDirectory() as tmp:
            st_path = Path(tmp) / "tiny_drafter.safetensors"
            write_safetensors_raw(st_path, raw_tensors, metadata=meta)
            header, data_start = read_safetensors_header(st_path)

            self.assertEqual(header["__metadata__"]["use_3tap"], "True")
            self.assertEqual(header["__metadata__"]["n_taps"], "3")
            self.assertEqual(header["__metadata__"]["method"], "eagle3_v7_3tap_hass_onpolicy")
            self.assertEqual(header["__metadata__"]["val_E_L_K3"], "2.3272")

            # Check every tensor name, shape, dtype, and contiguous offset matches file_layout
            file_tensors = []
            for spec, off, end in layout:
                entry = header[spec.name]
                self.assertEqual(entry["dtype"], spec.dtype)
                self.assertEqual(tuple(entry["shape"]), spec.shape)
                self.assertEqual(entry["data_offsets"], [off, end])
                file_tensors.append((spec.name, entry["dtype"], tuple(entry["shape"])))

            file_tensors.sort(key=lambda x: x[0])
            self.assertEqual(file_tensors, rust_specs)
            self.assertEqual(st_path.stat().st_size, data_start + layout[-1][2])

    def test_reference_qscale_bit_exact(self) -> None:
        # Compare against the exact Rust formula in inventory.rs::reference_qscale
        test_vals = np.array([0.0, 1e-40, 1e-10, 448.0 * 2.0**-13, 0.05, 1.0, 448.0, 1e38], dtype=np.float32)
        got = compute_mxfp8_qscale_f32_from_amax(test_vals)
        for amax, val in zip(test_vals, got):
            x = np.float32(amax) * np.float32(1.0 / 448.0)
            bits = struct.unpack("<I", struct.pack("<f", float(x)))[0]
            exp = (bits >> 23) & 0xFF
            mant = bits & 0x7FFFFF
            round_up = 1 if (mant != 0 and (exp != 0 or mant > 0x400000)) else 0
            e8m0 = min(exp + round_up, 254)
            want = 0.0 if e8m0 == 0 else struct.unpack("<f", struct.pack("<I", e8m0 << 23))[0]
            self.assertEqual(float(val), want)
            # Non-zero scales must be exact powers of two (zero mantissa)
            if val != 0.0:
                v_bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
                self.assertEqual(v_bits & 0x7FFFFF, 0)

        # Group-of-32 matrix test
        w = np.linspace(-2.0, 2.0, 4 * 64, dtype=np.float32).reshape(4, 64)
        qs = compute_mxfp8_qscale_f32(w)
        self.assertEqual(qs.shape, (4, 2))
        self.assertEqual(qs.dtype, np.float32)
        self.assertTrue(np.all(qs > 0.0))


class TestThreeTapFusionAndMetrics(unittest.TestCase):
    def test_zero_init_fc_3tap_is_exact_residual_identity(self) -> None:
        d = 64
        rng = np.random.default_rng(123)
        t0 = unit_rms_bf16_np(rng.standard_normal(d).astype(np.float32), eps=1e-5)
        t1 = unit_rms_bf16_np(rng.standard_normal(d).astype(np.float32), eps=1e-5)
        fin = round_bf16_np(rng.standard_normal(d).astype(np.float32) * 3.0)
        fc_zero = np.zeros((d, 3 * d), dtype=np.float32)

        fused = fuse_3tap_np(fc_zero, t0, t1, fin, eps=1e-5)
        np.testing.assert_array_equal(fused, fin)

        # Unit selector on 3rd tap gives bf16(u(fin) + fin)
        fc_sel = np.zeros((d, 3 * d), dtype=np.float32)
        fc_sel[:, 2 * d :] = np.eye(d, dtype=np.float32)
        want = round_bf16_np(unit_rms_bf16_np(fin, eps=1e-5) + fin)
        np.testing.assert_array_equal(fuse_3tap_np(fc_sel, t0, t1, fin, eps=1e-5), want)

    def test_schedules_and_expected_accepted_length(self) -> None:
        self.assertAlmostEqual(scheduled_sampling_prob(0, 100, 0.0, 0.35), 0.0)
        self.assertAlmostEqual(scheduled_sampling_prob(99, 100, 0.0, 0.35), 0.35)
        self.assertAlmostEqual(cosine_lr_multiplier(0, 100, 10, 0.1), 0.1)
        self.assertAlmostEqual(cosine_lr_multiplier(9, 100, 10, 0.1), 1.0)
        self.assertAlmostEqual(cosine_lr_multiplier(100, 100, 10, 0.1), 0.1)

        # The π of ADR-013 §2.2, how many of the chains still stand at each draft, and the E[L] that go with it.
        el = expected_accepted_length([0.6439, 0.4111, 0.2722, 0.1868, 0.1333])
        self.assertEqual({k: round(v, 3) for k, v in el.items()}, {1: 1.644, 2: 2.055, 3: 2.327, 4: 2.514, 5: 2.647})


class TestShardDatasetAndCollector(unittest.TestCase):
    def test_shard_writer_and_mmap_roundtrip(self) -> None:
        d, top_k = 64, 16
        rng = np.random.default_rng(7)
        writer = ShardWriter(d_model=d, top_k=top_k, n_taps=3, taps=(2, 20, 39))

        seqs = []
        for length in (10, 14):
            tok = rng.integers(0, 96, size=(length,), dtype=np.int32)
            taps_f32 = rng.standard_normal((length, 3, d)).astype(np.float32)
            taps_u16 = f32_to_bf16_u16(taps_f32)
            ids = rng.integers(0, 96, size=(length, top_k), dtype=np.int32)
            logits = rng.standard_normal((length, top_k)).astype(np.float16)
            writer.add_sequence(tok, taps_u16, ids, logits)
            seqs.append((tok, taps_u16, ids, logits))

        with tempfile.TemporaryDirectory() as tmp:
            shard_path = Path(tmp) / "shard_0000.e3hs"
            writer.write(shard_path)
            ds = MmapShardDataset.from_dir(tmp, max_seq_len=32, min_seq_len=8, return_torch=False)
            self.assertEqual(len(ds), 2)

            for i, (tok, taps_u16, ids, logits) in enumerate(seqs):
                item = ds[i]
                np.testing.assert_array_equal(item["tokens"], tok.astype(np.int64))
                np.testing.assert_array_equal(item["taps_u16"], taps_u16)
                np.testing.assert_array_equal(item["taps_f32"], bf16_u16_to_f32(taps_u16))
                np.testing.assert_array_equal(item["teacher_topk_ids"], ids.astype(np.int64))
                np.testing.assert_allclose(item["teacher_topk_logits"], logits.astype(np.float32), rtol=0, atol=0)

    def test_onpolicy_collector_against_mock_server(self) -> None:
        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                user_msg = req["messages"][-1]["content"]
                resp = {
                    "id": "cmpl-mock",
                    "model": req.get("model", "nemochonk-nano"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": f"echo:{user_msg}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 7},
                }
                body = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args: object) -> None:
                return

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                prompts_path = Path(tmp) / "prompts.jsonl"
                out_path = Path(tmp) / "out.jsonl"
                prompts_path.write_text(
                    "\n".join(json.dumps({"id": f"p{i}", "prompt": f"hello {i}"}) for i in range(6)) + "\n",
                    encoding="utf-8",
                )
                url = f"http://127.0.0.1:{port}/v1/chat/completions"
                stats1 = asyncio.run(collect_trajectories(prompts_path, out_path, base_url=url, concurrency=4))
                self.assertEqual(stats1["completed"], 6)
                self.assertEqual(stats1["failed"], 0)
                self.assertEqual(stats1["completion_tokens"], 42)

                # Resume should skip all 6 already-collected IDs
                stats2 = asyncio.run(collect_trajectories(prompts_path, out_path, base_url=url, concurrency=4))
                self.assertEqual(stats2["skipped"], 6)
                self.assertEqual(stats2["completed"], 0)
        finally:
            server.shutdown()
            server.server_close()


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestPyTorchDrafterAndHassStep(unittest.TestCase):
    def test_zero_init_residual_and_export_and_hass_k5_step(self) -> None:
        arch = Eagle3Arch.tiny()
        device = torch.device("cpu")
        drafter_3tap = Eagle3ThreeTapDrafter(arch, use_3tap=True).to(device)
        drafter_plain = Eagle3ThreeTapDrafter(arch, use_3tap=False).to(device)

        # Copy all shared weights so only mtp_fc_3tap (zero-initialized) differs
        drafter_plain.load_state_dict(
            {k: v for k, v in drafter_3tap.state_dict().items() if k != "mtp_fc_3tap.weight"}
        )

        hooks = FrozenTrunkHooks.random_synthetic(arch, device=device, seed=11)
        batch = make_synthetic_batch(arch, batch_size=2, seq_len=12, top_k=16, device=device, seed=22)

        t0, t1, fin = batch["taps"][:, :, 0, :], batch["taps"][:, :, 1, :], batch["taps"][:, :, 2, :]
        h_fused = drafter_3tap.fuse_taps(t0, t1, fin)
        self.assertTrue(torch.equal(h_fused, fin))

        with torch.no_grad():
            out_3tap, _ = drafter_3tap.forward_block(batch["tokens"], h_fused, hooks=hooks)
            out_plain, _ = drafter_plain.forward_block(batch["tokens"], fin, hooks=hooks)
        self.assertTrue(torch.equal(out_3tap, out_plain))

        # Verify K=5 HASS forward + backward + AdamW step
        cfg = HassConfig(arch="tiny", k_steps=5, device="cpu", use_bf16_autocast=False)
        opt = torch.optim.AdamW(drafter_3tap.parameters(), lr=1e-3)
        opt.zero_grad(set_to_none=True)
        loss, metrics = hass_unroll_step(drafter_3tap, hooks, batch, cfg, ss_prob=0.25)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("E_L_K5", metrics)
        loss.backward()
        self.assertIsNotNone(drafter_3tap.mtp_fc_3tap.weight.grad)
        self.assertGreater(float(drafter_3tap.mtp_fc_3tap.weight.grad.abs().sum()), 0.0)
        opt.step()

        # Export SafeTensors and verify all 25 tensors match inventory.rs
        with tempfile.TemporaryDirectory() as tmp:
            out_st = drafter_3tap.export_safetensors(Path(tmp) / "exported.safetensors")
            header, _ = read_safetensors_header(out_st)
            exported_specs = sorted(
                (k, v["dtype"], tuple(v["shape"]))
                for k, v in header.items()
                if k != "__metadata__"
            )
            self.assertEqual(exported_specs, _parse_inventory_rs(arch))


if __name__ == "__main__":
    unittest.main()
