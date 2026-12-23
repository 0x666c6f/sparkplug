"""The steps from trajectories to a trained drafter, each fed with what the one before it wrote (NumPy and PyTorch).

  taps_input.py   trajectories.jsonl -> the token ids for `sparkplug export-taps`, and the manifest
  export-taps     played here: the engine is not run by a test. What it would write for those ids is built with the
                  writer of taps.py, whose files test_convert_taps.py holds against the engine's, byte for byte
  convert_taps.py SPK3TAPS -> .e3hs shards, with the prompt lengths of the manifest
  train_hass.py   a run on those shards with the hooks that trunk.py reads from a .splug artifact

The trunk is the tiny artifact of test_trunk.py. A teacher's logits are its draft head on the readouts, as the engine's
are, so the trainer's check of the head against the shards passes here for the reason that it passes on real ones.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import convert_taps  # noqa: E402
import taps_input  # noqa: E402
import trunk as tk  # noqa: E402
from dataset import MmapShard  # noqa: E402
from model import HAS_TORCH, Eagle3Arch  # noqa: E402
from taps import TapHeader, write_tap_shard  # noqa: E402
from test_trunk import Drawn, build_splug  # noqa: E402

if HAS_TORCH:
    import torch

    import train_hass

ARCH = Eagle3Arch.tiny()
K = 4


def values(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def called(main: Callable[[List[str]], int], *args: Any) -> tuple:
    """The exit code of a command line and what it printed."""
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main([str(a) for a in args])
    except SystemExit as exc:
        code = int(exc.code or 0)
    return code, out.getvalue(), err.getvalue()


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestPipeline(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.rng = np.random.default_rng(17)
        self.splug = self.dir / "trunk.splug"
        self.splug.write_bytes(build_splug(list(Drawn(seed=6).tensors().values())))
        self.hooks = tk.load_trunk_hooks(self.splug, ARCH)

    def trajectories(self, count: int) -> List[dict]:
        """Records that carry their ids, as a server that is not run here would have laid them out."""
        records = []
        for i in range(count):
            prompt, answer = int(self.rng.integers(2, 6)), int(self.rng.integers(6, 12))
            ids = self.rng.integers(0, ARCH.vocab, prompt + answer).tolist()
            records.append({"id": f"t{i}", "token_ids": ids, "prompt_tokens": prompt})
        with (self.dir / "trajectories.jsonl").open("w") as f:
            f.writelines(json.dumps(r) + "\n" for r in records)
        return records

    def export_taps(self, lines: List[dict], files: int) -> List[np.ndarray]:
        """What `export-taps --raw-taps` writes for these lines: raw BF16 taps and the best K logits of the draft head on
        the readout, in BF16. Returns the taps of each sequence."""
        header = TapHeader(ARCH.taps, ARCH.d_model, K, ARCH.vocab, unit_rms=False, f16_logits=False, num_sequences=0, total_tokens=0)
        sequences, all_taps = [], []
        for line in lines:
            self.assertEqual(list(line), ["token_ids"])  # the one key that export-taps reads
            tokens = np.array(line["token_ids"], dtype=np.uint32)
            taps = torch.from_numpy(self.rng.standard_normal((len(tokens), 3, ARCH.d_model)).astype(np.float32) * 3.0).to(torch.bfloat16)
            best = (taps[:, 2].float() @ self.hooks.lm_head.T).topk(K, dim=-1)
            bits = taps.view(torch.int16).numpy().view(np.uint16)
            logits = best.values.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
            sequences.append((tokens, bits, self.hooks.head_ids[best.indices].numpy().astype(np.uint32), logits))
            all_taps.append(bits)
        per_file = -(-len(sequences) // files)
        (self.dir / "taps").mkdir()
        for n in range(files):
            write_tap_shard(self.dir / "taps" / f"taps-{n:05}.spk3taps", header, sequences[n * per_file : (n + 1) * per_file])
        return all_taps

    def test_from_trajectories_to_a_drafter(self) -> None:
        records = self.trajectories(9)
        d = self.dir

        code, out, err = called(taps_input.main, "--trajectories", d / "trajectories.jsonl", "--output", d / "in.jsonl", "--manifest", d / "manifest.jsonl")
        self.assertEqual((code, err), (0, ""), out + err)
        lines = [json.loads(line) for line in (d / "in.jsonl").read_text().splitlines()]
        self.assertEqual([line["token_ids"] for line in lines], [r["token_ids"] for r in records])

        taps = self.export_taps(lines, files=2)

        code, out, err = called(
            convert_taps.main, "--input", d / "taps", "--output", d / "train", "--val-output", d / "val", "--val-every", 3,
            "--manifest", d / "manifest.jsonl", "--shard-tokens", 40, "--block-rows", 7,
        )  # fmt: skip
        self.assertEqual(code, 0, out + err)
        train_files, val_files = sorted((d / "train").glob("*.e3hs")), sorted((d / "val").glob("*.e3hs"))
        self.assertGreater(len(train_files), 1)

        # The shards hold every sequence once, with its prompt, the two taps normed and the readout as it was
        seen = {}
        for file in train_files + val_files:
            with MmapShard(file) as shard:
                self.assertTrue(shard.knows_prompts)
                self.assertLessEqual(len(shard.tokens), 40)
                for i in range(len(shard)):
                    a, b = int(shard.seq_offsets[i]), int(shard.seq_offsets[i + 1])
                    seen[tuple(int(t) for t in shard.tokens[a:b])] = (int(shard.prompt_lens[i]), np.array(shard.taps_u16[a:b]), file.parent.name)
        self.assertEqual(len(seen), len(records))
        for n, record in enumerate(records):
            prompt, got, where = seen[tuple(record["token_ids"])]
            self.assertEqual(prompt, record["prompt_tokens"])
            self.assertEqual(where, "val" if (n + 1) % 3 == 0 else "train")
            np.testing.assert_array_equal(got[:, 2], taps[n][:, 2])
            raw = values(taps[n][:, :2]).astype(np.float64)
            normed = raw / np.sqrt((raw * raw).mean(axis=-1, keepdims=True) + ARCH.eps)
            np.testing.assert_allclose(values(got[:, :2]), normed, rtol=5e-3)  # u(), to what BF16 holds of it

        code, out, err = called(
            train_hass.main, "--arch", "tiny", "--device", "cpu", "--trunk", self.splug, "--train-dir", d / "train", "--val-dir", d / "val",
            "--output-dir", d / "run", "--k-steps", 2, "--batch-size", 2, "--grad-accum", 1, "--epochs", 2, "--save-every", 0,
        )  # fmt: skip
        self.assertEqual(code, 0, out + err)
        self.assertNotIn("do not say where their prompts end", out + err)
        self.assertIn("Exported drafter overlay", out)
        from safetensors import safe_open

        with safe_open(str(d / "run" / "eagle3_hass_final.safetensors"), framework="pt") as drafter:
            meta = drafter.metadata()
        self.assertEqual(meta["prompt_rows"], "masked")  # the run went by the prompt lengths of the manifest
        self.assertIn("val_alpha", meta)

    def test_shards_of_normed_readouts_do_not_pass_for_those_of_the_trunk(self) -> None:
        """What `export-taps` writes without --raw-taps is refused by the converter, and shards that were made of it some
        other way by the trainer: the head on a normed readout is not the teacher."""
        self.trajectories(4)
        d = self.dir
        self.assertEqual(called(taps_input.main, "--trajectories", d / "trajectories.jsonl", "--output", d / "in.jsonl", "--manifest", d / "manifest.jsonl")[0], 0)
        self.export_taps([json.loads(line) for line in (d / "in.jsonl").read_text().splitlines()], files=1)
        file = d / "taps" / "taps-00000.spk3taps"
        raw = bytearray(file.read_bytes())
        raw[10] |= 1  # the flag of u() on all three taps, which the header has at byte 10
        normed = d / "normed"
        normed.mkdir()
        (normed / file.name).write_bytes(bytes(raw))
        code, out, err = called(convert_taps.main, "--input", normed, "--output", d / "train")
        self.assertEqual(code, 1, out + err)
        self.assertIn("--raw-taps", err)
        self.assertFalse((d / "train").exists())


if __name__ == "__main__":
    unittest.main()
