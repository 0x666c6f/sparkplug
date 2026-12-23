"""train_hass.py: what a run refuses, how it goes on after a crash, and what it makes of numbers that are none.

Runs with both pytest and python3 -m unittest, on the CPU. Without PyTorch every test here is skipped, but one.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from unittest import mock

import numpy as np

TOOL_DIR = Path(__file__).resolve().parent
if str(TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_DIR))
os.environ.setdefault("OMP_NUM_THREADS", "1")  # Before torch loads: for such small models more threads only cost time.

import train_hass  # noqa: E402
from dataset import MmapShard, ShardWriter  # noqa: E402
from model import HAS_TORCH, Eagle3Arch, expected_inventory, f32_to_bf16_u16, read_safetensors_header, write_safetensors_raw  # noqa: E402
from train_hass import HassConfig, cosine_lr_multiplier, main  # noqa: E402

if HAS_TORCH:
    import torch
    from model import Eagle3ThreeTapDrafter, FrozenTrunkHooks
    from train_hass import STATE_FILE, draft_rollout, evaluate_hass, hass_unroll_step, make_synthetic_batch, topk_kl_and_ce_loss, train

try:
    import safetensors
except ImportError:
    safetensors = None

TINY = Eagle3Arch.tiny()
FINAL = "eagle3_hass_final.safetensors"


def setUpModule() -> None:
    mock.patch("os.fsync").start()  # The disk may be busy, and no test here pulls the plug.


def tearDownModule() -> None:
    mock.patch.stopall()


class TestConfig(unittest.TestCase):
    def test_a_setting_that_no_run_can_have_is_named(self) -> None:
        nan, inf = float("nan"), float("inf")
        for name, values in {
            "arch": ("nemochonk_nano", ""),
            "k_steps": (0, -1),
            "step_weights": ((), (1.0,), (1.0, 1.0, 1.0, 1.0, -0.1), (0.0,) * 5, (1.0, 1.0, 1.0, 1.0, nan), (inf,) * 5),
            "ss_start": (-0.1, nan),
            "ss_end": (1.1, nan),
            "lr": (0.0, -1e-4, nan, inf),
            "min_lr_ratio": (-0.1, 1.1),
            "warmup_ratio": (1.5, nan),
            "weight_decay": (-0.01, inf),
            "grad_clip": (0.0, nan),
            "grad_accum": (0,),
            "batch_size": (0,),
            "epochs": (0,),
            "max_seq_len": (1,),
            "long_sequences": ("", "cut", None),
            "count_prompt_rows": (None, 1, "no"),
            "log_every": (-1,),
            "save_every": (-1,),
        }.items():
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    HassConfig(**{name: value}).validate()
        for weights in ({"kl_weight": -1.0}, {"l1_weight": nan}, {"kl_weight": 0.0, "ce_weight": 0.0, "cos_weight": 0.0}):
            with self.subTest(weights), self.assertRaisesRegex(ValueError, "weights of KL"):
                HassConfig(**weights).validate()
        for fine in ({}, {"k_steps": 3}, {"k_steps": 6, "step_weights": [1.0] * 6}, {"grad_clip": inf}, {"log_every": 0, "save_every": 0}):
            HassConfig(**fine).validate()


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class _WithShards(unittest.TestCase):
    """Random trajectories of the tiny trunk: there is nothing to learn from them, but a run does with them all that it does."""

    SETTINGS = dict(arch="tiny", device="cpu", k_steps=2, batch_size=2, grad_accum=1, epochs=1, lr=1e-2, log_every=0, save_every=0)

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        self.stdout = self.stderr = ""

    def shard(
        self,
        seqs: int,
        folder: str = "train",
        length: Union[int, Sequence[int]] = 10,
        seed: int = 0,
        prompts: Optional[Sequence[int]] = None,
        name: str = "shard_0000.e3hs",
        **others: Any,
    ) -> Path:
        """Sequence i begins with token i, and with a prompt of prompts[i] tokens if the shard is to say where its prompts end."""
        rng, top_k = np.random.default_rng(seed), 4
        writer = ShardWriter(**{"d_model": TINY.d_model, "top_k": top_k, "taps": TINY.taps, **others})
        for i, length in enumerate([length] * seqs if isinstance(length, int) else length):
            writer.add_sequence(
                np.concatenate([[i], rng.integers(0, TINY.vocab, length - 1)]),
                rng.standard_normal((length, 3, writer.d_model)).astype(np.float32),
                rng.integers(0, TINY.vocab, (length, top_k)),
                -np.sort(-rng.standard_normal((length, top_k)), axis=1),
                prompt_len=None if prompts is None else prompts[i],
            )
        return writer.write(self.root / folder / name)

    def train(self, val: bool = False, out: Optional[Path] = None, call: Dict[str, Any] = {}, **settings: Any) -> Path:
        cfg = HassConfig(**{**self.SETTINGS, **settings})
        call = {"train_dir": self.root / "train", "val_dir": self.root / "val" if val else None, "output_dir": out or self.out, **call}
        with contextlib.redirect_stderr(io.StringIO()) as stderr, contextlib.redirect_stdout(io.StringIO()) as stdout:
            try:
                return train(cfg, **call)
            finally:
                self.stdout, self.stderr = stdout.getvalue(), stderr.getvalue()

    def files(self) -> Dict[str, bytes]:
        return {p.name: p.read_bytes() for p in self.out.iterdir()}

    def assert_same(self, got: Dict[str, bytes], want: Dict[str, bytes]) -> None:
        """Names what differs. assertEqual would show how, and take minutes for bytes like these."""
        self.assertEqual(sorted(got), sorted(want))
        self.assertEqual([name for name in want if got[name] != want[name]], [])

    @staticmethod
    def metadata(path: Path) -> Dict[str, str]:
        return read_safetensors_header(path)[0]["__metadata__"]

    def poison(self, path: Path, sequences: List[int]) -> None:
        """Puts a NaN into a tap of these sequences, which the writer refuses."""
        with MmapShard(path) as shard:
            h, offsets = shard.header, shard.seq_offsets
        taps = 64 + 8 * (h.num_seqs + 1) + 4 * h.total_tokens
        raw = bytearray(path.read_bytes())
        for i in sequences:
            at = taps + 2 * 3 * h.d_model * int(offsets[i]) + 2 * 2 * h.d_model  # the first value of the readout of its first row
            raw[at : at + 2] = b"\xc0\x7f"
        path.write_bytes(raw)


class TestRefusals(_WithShards):
    def test_shards_that_no_run_can_use_are_refused_before_it_begins(self) -> None:
        def another_trunk() -> None:
            self.shard(4, taps=(1, 3, 4))

        def another_size() -> None:
            self.shard(4, d_model=32)

        def unsorted_teacher() -> None:
            path = self.shard(4)
            raw = bytearray(path.read_bytes())
            raw[-2:] = np.float16(99).tobytes()
            path.write_bytes(raw)

        def a_token_beyond_the_vocabulary() -> None:
            path = self.shard(4)
            raw = bytearray(path.read_bytes())
            raw[64 + 8 * 5 + 4 : 64 + 8 * 5 + 8] = np.int32(TINY.vocab).tobytes()
            path.write_bytes(raw)

        for prepare, message in (
            (lambda: None, "no \\*.e3hs in"),
            (another_trunk, r"taps of layers \(1, 3, 4\)"),
            (another_size, "32 values each"),
            (unsorted_teacher, "best token first"),
            (a_token_beyond_the_vocabulary, "96 tokens"),
            (lambda: self.shard(4, length=TINY.idx_topk + 2), "max_seq_len can be 17 at most"),
            (lambda: self.shard(1), "1 sequences are 0 batches of 2"),
            (lambda: self.shard(4, length=5), "0 sequences are 0 batches"),  # shorter than the eight tokens that count
        ):
            (self.root / "train").mkdir(exist_ok=True)
            prepare()
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.train()
            self.assertFalse(self.out.exists())

    def test_sequences_that_are_too_long_are_refused_or_cut_or_left_out_as_the_run_is_told(self) -> None:
        """A run used to cut them to max_seq_len tokens without a word, and with them most of what the trunk wrote."""
        long = TINY.idx_topk + 1
        self.shard(4, length=[long, 10, 12, 9])
        self.shard(3, folder="val", length=[long + 5, 10, 11])
        with self.assertRaisesRegex(ValueError, f"{self.root / 'val'}: 1 of 3 sequences are longer"):
            self.train(val=True, max_seq_len=long)
        self.shard(6, length=[long + 1, 10, long + 3, 12, long, 9])
        with self.assertRaisesRegex(ValueError, f"{self.root / 'train'}: 2 of 6 sequences are longer than max_seq_len={long}, the longest of {long + 3}"):
            self.train(max_seq_len=long)
        with self.assertRaisesRegex(ValueError, f"max_seq_len can be {long} at most, and long_sequences says"):
            self.train()  # 1,024 tokens are more than the rollout takes
        self.assertFalse(self.out.exists())

        read: List[int] = []

        def step(model: Any, hooks: Any, batch: Dict[str, Any], *args: Any, **kwargs: Any) -> Any:
            read.extend(batch["mask"].sum(dim=1).tolist())
            return hass_unroll_step(model, hooks, batch, *args, **kwargs)

        with mock.patch.object(train_hass, "hass_unroll_step", side_effect=step):
            self.train(max_seq_len=long, long_sequences="truncate", ss_end=0.0)
        self.assertEqual(sorted(read), sorted([long, 10, long, 12, long, 9]))
        self.assertRegex(self.stderr, rf"\[data\] .*train: 2 sequences of more than max_seq_len={long} tokens are cut to their first tokens. That takes 4 tokens, 4\.7% of what the set has")
        read.clear()
        with mock.patch.object(train_hass, "hass_unroll_step", side_effect=step):
            self.train(max_seq_len=long, long_sequences="skip", out=self.root / "skipped", ss_end=0.0)
        self.assertEqual(sorted(read), sorted([10, 12, long, 9]))
        self.assertRegex(self.stderr, rf"2 sequences of more than max_seq_len={long} tokens are left out. That takes {2 * long + 4} tokens")
        self.shard(4, length=[long, 10, 12, 9])
        self.train(max_seq_len=long, out=self.root / "whole")
        self.assertNotIn("max_seq_len", self.stderr)  # Nothing to say where nothing is left out.
        with self.assertRaisesRegex(ValueError, "long_sequences must be one of error, truncate, skip, not 'cut'"):
            self.train(long_sequences="cut")

    def test_a_validation_set_without_a_chain_is_refused_before_hours_of_training(self) -> None:
        self.shard(4)
        self.shard(4, folder="val", length=8)
        with mock.patch.object(train_hass, "hass_unroll_step") as step, self.assertRaisesRegex(ValueError, "k_steps=8"):
            self.train(val=True, k_steps=8, step_weights=(1.0,) * 8)
        step.assert_not_called()

    @unittest.skipIf(os.geteuid() == 0, "root can write everywhere")
    def test_a_directory_that_takes_no_files_is_found_out_before_hours_of_training(self) -> None:
        """As one that a container made, as root, for the run before."""
        self.shard(4)
        self.out.mkdir()
        self.out.chmod(0o555)
        for save_every in (1, 0):
            with self.subTest(save_every=save_every), mock.patch.object(train_hass, "hass_unroll_step", side_effect=hass_unroll_step) as step:
                with self.assertRaisesRegex(PermissionError, str(self.out)):
                    self.train(save_every=save_every)
                step.assert_not_called()

    def test_calls_that_make_no_sense(self) -> None:
        self.shard(4)
        trunk = FrozenTrunkHooks(embed=torch.zeros(96, 32), lm_head=torch.zeros(96, 32), router_bias=torch.zeros(8))
        for call, message in (
            ({"train_dir": None}, "train_dir is required"),
            ({"synthetic_steps": -1}, "synthetic_steps must be 0 or more"),
            ({"synthetic_steps": 2, "resume": True}, "saves no state"),
            ({"hooks": trunk}, r"embed of the trunk is \(96, 32\)"),
        ):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.train(call=call)
        with self.assertRaisesRegex(ValueError, "batch_size must be at least 1"):
            self.train(batch_size=0)
        self.assertFalse(self.out.exists())


class TestPromptRows(_WithShards):
    """Shards of version 2 say how many tokens of each sequence the trunk was given. The engine drafts from the last row
    of such a prompt and from every row behind it, and a run counts those chains alone."""

    LENGTHS, PROMPTS = [12, 9, 14, 10, 11, 8, 13, 9], [4, 0, 9, 10, 1, 3, 6, 2]

    def seen(self, **settings: Any) -> List[Dict[str, Any]]:
        """What hass_unroll_step is given, batch by batch, in a run of one epoch."""
        batches: List[Dict[str, Any]] = []

        def step(model: Any, hooks: Any, batch: Dict[str, Any], *args: Any, **kwargs: Any) -> Any:
            batches.append(batch)
            return hass_unroll_step(model, hooks, batch, *args, **kwargs)

        with mock.patch.object(train_hass, "hass_unroll_step", side_effect=step):
            self.train(**settings)
        return batches

    def test_a_run_is_told_where_the_prompts_end_and_says_what_it_counts(self) -> None:
        self.shard(8, length=self.LENGTHS, prompts=self.PROMPTS)
        batches = self.seen(ss_end=0.0)
        self.assertNotIn("[data]", self.stderr)
        got = {int(b["tokens"][i, 0]): int(b["prompt_len"][i]) for b in batches for i in range(2)}
        self.assertEqual(got, dict(enumerate(self.PROMPTS)))  # Sequence i begins with token i.
        self.assertEqual(self.metadata(self.out / FINAL)["prompt_rows"], "masked")
        masked = (self.out / FINAL).read_bytes()

        self.out = self.root / "counted"
        batches = self.seen(ss_end=0.0, count_prompt_rows=True)
        self.assertEqual([b for b in batches if "prompt_len" in b], [])
        self.assertNotIn("[data]", self.stderr)  # as it was told to
        self.assertNotIn("prompt_rows", self.metadata(self.out / FINAL))
        self.assertNotEqual((self.out / FINAL).read_bytes(), masked)

    def test_shards_without_prompt_lengths_train_as_before_and_the_run_says_so(self) -> None:
        self.shard(8, length=self.LENGTHS)
        self.shard(3, folder="val", length=[9, 12, 10])
        batches = self.seen(val=True, ss_end=0.0)
        self.assertEqual([int(b["prompt_len"].sum()) for b in batches], [0] * len(batches))
        for folder in ("train", "val"):
            self.assertRegex(self.stderr, rf"\[data\] .*{folder}: these shards do not say where their prompts end. The rows of the prompts count")
        self.assertNotIn("prompt_rows", self.metadata(self.out / FINAL))
        as_before = (self.out / FINAL).read_bytes()
        self.out = self.root / "counted"
        self.train(val=True, ss_end=0.0, count_prompt_rows=True)
        self.assertEqual(self.stderr, "")
        self.assertEqual((self.out / FINAL).read_bytes(), as_before)  # The setting changes nothing for shards like these.

    def test_the_loss_of_a_step_has_no_row_of_a_prompt(self) -> None:
        """Whatever the teacher of a prompt's rows says, the step is the same. Without the prompt lengths it is not.

        Their taps stay as they are: those are what every later row attends to.
        """

        def grads(prompts: Optional[List[int]], seed: int, **settings: Any) -> "torch.Tensor":
            path = self.shard(8, length=self.LENGTHS, prompts=prompts)
            with MmapShard(path) as shard:
                rng, raw = np.random.default_rng(seed), bytearray(path.read_bytes())
                for name in ("teacher_topk_ids", "teacher_topk_logits"):
                    array = getattr(shard, name)
                    for start, n in zip(shard.seq_offsets.tolist(), self.PROMPTS):
                        # The rows that only chains from within the prompt are held against: all up to the last of the prompt.
                        rows = array[start : start + n]
                        other = rows.copy()
                        if name == "teacher_topk_ids":
                            other[:] = rng.integers(0, TINY.vocab, rows.shape)
                        else:
                            other[:] = -np.sort(-rng.standard_normal(rows.shape), axis=1)
                        at = rows.__array_interface__["data"][0] - shard._map.__array_interface__["data"][0]
                        raw[at : at + rows.nbytes] = other.tobytes()
            path.write_bytes(raw)
            got: List["torch.Tensor"] = []

            def step(optimizer: Any) -> None:
                got.append(torch.cat([weight.grad.flatten() for weight in optimizer.param_groups[0]["params"]]))

            with mock.patch.object(torch.optim.AdamW, "step", autospec=True, side_effect=step):
                self.train(batch_size=8, k_steps=3, step_weights=(1.0,) * 3, l1_weight=1.0, ss_end=0.0, out=self.root / f"out{len(list(self.root.iterdir()))}", **settings)
            return got[0]

        self.assertEqual(float((grads(self.PROMPTS, 1) - grads(self.PROMPTS, 2)).abs().max()), 0.0)
        self.assertGreater(float((grads(None, 1) - grads(None, 2)).abs().max()), 0.0)
        self.assertGreater(float((grads(self.PROMPTS, 1, count_prompt_rows=True) - grads(self.PROMPTS, 2, count_prompt_rows=True)).abs().max()), 0.0)

    def test_a_step_is_the_same_however_it_is_cut_into_batches(self) -> None:
        """A row counts as much as any other of its step, also when half of the rows of a batch are a prompt's."""
        self.shard(8, length=[17, 8, 8, 12, 9, 16, 8, 10], prompts=[5, 8, 0, 11, 1, 2, 7, 4])
        settings = dict(kl_weight=1.0, ce_weight=1.0, cos_weight=1.0, l1_weight=1.0, k_steps=8, step_weights=(1.0,) * 8, grad_clip=np.inf, log_every=1)
        grads, losses = [], []

        def step(optimizer: Any) -> None:
            grads.append(torch.cat([weight.grad.flatten() for weight in optimizer.param_groups[0]["params"]]))

        with mock.patch.object(torch.optim.AdamW, "step", autospec=True, side_effect=step):
            for batch_size, accum in ((8, 1), (4, 2), (2, 4), (1, 8)):
                self.train(batch_size=batch_size, grad_accum=accum, ss_end=0.0, out=self.root / f"out{batch_size}", **settings)
                losses.append(float(re.search(r"loss=(\S+)", self.stdout).group(1)))
        self.assertEqual(len(grads), len(losses))
        for grad, loss in zip(grads, losses):
            self.assertLess(float((grad - grads[0]).norm() / grads[0].norm()), 0.01)  # what BF16 makes of the gradient
            self.assertAlmostEqual(loss, losses[0], delta=2e-3)

    def test_sets_without_a_row_behind_a_prompt_are_refused_before_hours_of_training(self) -> None:
        self.shard(4, length=[10, 9, 12, 8], prompts=[10, 9, 12, 8])  # nothing but prompts
        with mock.patch.object(train_hass, "hass_unroll_step") as step:
            with self.assertRaisesRegex(ValueError, f"{self.root / 'train'}: no sequence has a token behind its prompt"):
                self.train()
            self.shard(4, length=[10, 9, 12, 8], prompts=[10, 9, 11, 8])  # one chain, of one pass
            self.shard(3, folder="val", length=[10, 12, 9], prompts=[9, 11, 3])  # 2, 2 and 7 rows from which the engine drafts
            with self.assertRaisesRegex(ValueError, f"{self.root / 'val'}: no sequence has k_steps=7 tokens behind its prompt"):
                self.train(val=True, k_steps=7, step_weights=(1.0,) * 7)
            step.assert_not_called()
        self.assertFalse(self.out.exists())
        self.train(val=True, k_steps=6, step_weights=(1.0,) * 6)  # one chain of the third sequence
        self.out = self.root / "counted"
        self.train(val=True, k_steps=7, step_weights=(1.0,) * 7, count_prompt_rows=True)

    def test_a_step_of_nothing_but_prompt_rows_is_skipped_and_the_run_says_so(self) -> None:
        """Its loss is 0 and so is its gradient. The optimizer would still move the weights: by their decay, and by what
        it remembers of the steps before."""
        self.shard(4, length=[10, 9, 12, 8], prompts=[10, 9, 5, 8])  # Only the third sequence has rows behind its prompt.
        before: List[Dict[str, Any]] = []
        learns: List[bool] = []

        def step(model: Any, hooks: Any, batch: Dict[str, Any], *args: Any, **kwargs: Any) -> Any:
            before.append({k: v.clone() for k, v in model.state_dict().items()})
            learns.append(int(batch["tokens"][0, 0]) == 2)  # Sequence i begins with token i.
            return hass_unroll_step(model, hooks, batch, *args, **kwargs)

        with mock.patch.object(train_hass, "hass_unroll_step", side_effect=step):
            path = self.train(batch_size=1, weight_decay=0.1, warmup_ratio=0.0, log_every=1)
        self.assertEqual(sorted(learns), [False, False, False, True])
        # What each step but the last did to the weights: the next one saw them.
        changed = [any(not torch.equal(a[k], b[k]) for k in a) for a, b in zip(before, before[1:])]
        self.assertEqual(changed, learns[:-1])
        for n, learned in enumerate(learns, start=1):
            said = f"[warn] step {n} has no row to learn from" in self.stderr
            self.assertEqual(said, not learned, self.stderr)
            loss = re.search(rf"step {n}/4\] .* loss=(\S+)", self.stdout).group(1)
            self.assertEqual(loss == "none", not learned, self.stdout)
        self.assertNotIn("has no finite gradient", self.stderr)  # Such steps are not the ones that end a run.
        self.assertEqual(self.metadata(path)["opt_step"], "4")

    def test_what_a_validation_measures_is_of_the_rows_that_the_trunk_wrote(self) -> None:
        """val_alpha of a set is that of the same set without its prompt rows' chains, counted by hand."""
        self.shard(4)
        path = self.shard(4, folder="val", length=[12, 9, 14, 11], prompts=[4, 0, 9, 7])
        cfg = HassConfig(**{**self.SETTINGS, "k_steps": 3, "step_weights": (1.0,) * 3})
        final = self.train(val=True, k_steps=3, step_weights=(1.0,) * 3)
        model = Eagle3ThreeTapDrafter(TINY)
        hooks = FrozenTrunkHooks.random_synthetic(TINY, torch.device("cpu"), seed=cfg.seed)
        from safetensors.torch import load_file

        model.load_base_mtp_weights(load_file(final), with_fusion=True)
        model.eval()
        chains, hits = 0, [0, 0, 0]
        with MmapShard(path) as shard, torch.no_grad():
            for i, prompt in enumerate([4, 0, 9, 7]):
                seq = shard.get_sequence(i)
                tokens = torch.from_numpy(seq["tokens"])[None]
                taps = torch.from_numpy(seq["taps_u16"].view(np.int16)).view(torch.bfloat16)[None]
                with train_hass.bf16_autocast(cfg, torch.device("cpu")):
                    drafts = [out.drafts[0] for out in draft_rollout(model, hooks, tokens, taps, 3, 0.0)]
                for t in range(max(prompt - 1, 0), tokens.shape[1] - 3):
                    chains += 1
                    for j in range(3):
                        hits[j] += int(drafts[j][t] == seq["teacher_topk_ids"][t + 1 + j, 0])
        self.assertEqual(chains, (12 - 3 - 3) + (9 - 3) + (14 - 3 - 8) + (11 - 3 - 6))
        self.assertEqual(json.loads(self.metadata(final)["val_alpha"]), [round(n / chains, 4) for n in hits])

    def test_shards_with_and_without_prompt_lengths_are_not_mixed(self) -> None:
        self.shard(4, prompts=[3] * 4)
        self.shard(4, name="shard_0001.e3hs")
        with self.assertRaisesRegex(ValueError, "Shard header mismatch in .*shard_0001.e3hs"):
            self.train()

    def test_the_command_line_has_the_setting(self) -> None:
        self.shard(8, length=self.LENGTHS, prompts=self.PROMPTS)
        args = ["--output-dir", str(self.out), "--arch", "tiny", "--device", "cpu", "--train-dir", str(self.root / "train")]
        args += ["--k-steps", "2", "--batch-size", "2", "--grad-accum", "1", "--epochs", "1", "--log-every", "0"]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(args), 0)
            self.assertEqual(self.metadata(self.out / FINAL)["prompt_rows"], "masked")
            (self.out / FINAL).unlink()
            self.assertEqual(main(args + ["--count-prompt-rows"]), 0)
            self.assertNotIn("prompt_rows", self.metadata(self.out / FINAL))


class TestSchedule(_WithShards):
    def test_the_schedule_ends_with_the_last_step(self) -> None:
        """Seven batches, ten times, are 17 steps of four and two batches left over. No step is beyond the schedule."""
        self.shard(15)
        rates: List[float] = []
        with mock.patch.object(torch.optim.AdamW, "step", autospec=True, side_effect=lambda opt: rates.append(opt.param_groups[0]["lr"])):
            with mock.patch.object(train_hass, "hass_unroll_step", side_effect=hass_unroll_step) as batches:
                path = self.train(epochs=10, grad_accum=4, warmup_ratio=0.2, lr=1.0, ss_end=0.5)
        self.assertEqual(rates, [cosine_lr_multiplier(i, 17, 3, 0.1) for i in range(17)])
        self.assertEqual(batches.call_count, 17 * 4)
        meta = self.metadata(path)
        self.assertEqual((meta["opt_step"], meta["epoch"], meta["ss_prob"]), ("17", "10", "0.5"))

    def test_an_epoch_reads_each_sequence_once_in_an_order_of_its_own(self) -> None:
        self.shard(9)
        read: List[int] = []

        def step(model: Any, hooks: Any, batch: Dict[str, Any], *_: object, **__: object) -> Tuple[Any, Dict[str, float]]:
            read.extend(batch["tokens"][:, 0].tolist())
            return model.mtp_norm.sum() * 0.0, {"loss": 0.0}

        with mock.patch.object(train_hass, "hass_unroll_step", step):
            for seed in (1, 1, 2):
                self.train(epochs=2, seed=seed)
        epochs = [read[i : i + 8] for i in range(0, 48, 8)]
        for epoch in epochs:
            self.assertEqual(len(set(epoch)), 8)  # four batches of two. The ninth waits for another epoch
        self.assertEqual(epochs[:2], epochs[2:4])
        self.assertEqual(len({tuple(e) for e in epochs}), 4)

    def test_a_step_is_the_same_however_it_is_cut_into_batches(self) -> None:
        """Each row counts as much as any other of its step, in a short batch as in a long one.

        The head has a row for a third of the tokens, so that the rows with a part in KL and in CE are others again. All
        four terms weigh the same here, and the shortest sequences have no row for the last pass.
        """
        self.shard(8, length=[17, 8, 8, 12, 9, 16, 8, 10])
        settings = dict(kl_weight=1.0, ce_weight=1.0, cos_weight=1.0, l1_weight=1.0, k_steps=8, step_weights=(1.0,) * 8, grad_clip=np.inf, log_every=1)
        grads, losses = [], []

        def step(optimizer: Any) -> None:
            grads.append(torch.cat([weight.grad.flatten() for weight in optimizer.param_groups[0]["params"]]))

        with mock.patch.object(torch.optim.AdamW, "step", autospec=True, side_effect=step):
            for batch_size, accum in ((8, 1), (4, 2), (2, 4), (1, 8)):
                # Without scheduled sampling, whose draws depend on the shape of a batch.
                self.train(batch_size=batch_size, grad_accum=accum, ss_end=0.0, **settings)
                losses.append(float(re.search(r"loss=(\S+)", self.stdout).group(1)))
        self.assertEqual(len(grads), len(losses))
        for grad, loss in zip(grads, losses):
            self.assertLess(float((grad - grads[0]).norm() / grads[0].norm()), 0.01)  # what BF16 makes of the gradient
            self.assertAlmostEqual(loss, losses[0], delta=2e-3)

    def test_the_same_seed_gives_the_same_file(self) -> None:
        self.shard(6)
        files = [self.train(seed=seed, ss_start=0.5, ss_end=0.5).read_bytes() for seed in (3, 3, 4)]
        self.assertEqual(files[0], files[1])
        self.assertNotEqual(files[0], files[2])


class TestMetadata(_WithShards):
    def test_a_file_says_how_it_was_trained_and_what_was_measured_of_it(self) -> None:
        self.shard(8)
        self.shard(3, folder="val")
        path = self.train(val=True, epochs=2, save_every=2, l1_weight=0.1)
        meta = self.metadata(path)
        self.assertEqual(json.loads(meta["step_weights"]), [1.0, 0.95])  # of its two passes
        self.assertEqual(meta["l1_weight"], "0.1")
        self.assertEqual((len(json.loads(meta["val_alpha"])), "val_E_L_K2" in meta, "val_E_L_K3" in meta), (2, True, False))
        steps = sorted(p.name for p in self.out.iterdir() if p != path)
        self.assertEqual(steps, [f"eagle3_hass_step{n:06d}.safetensors" for n in (2, 4, 6, 8)])
        for name in steps:
            # The last validation was of another drafter, which had fewer steps.
            self.assertEqual([k for k in self.metadata(self.out / name) if k.startswith("val_")], [])


class TestLog(_WithShards):
    def test_what_a_run_says_is_in_its_log_at_once(self) -> None:
        """Python keeps what goes to a file until it is some kilobytes, and those are gone with a process that is killed."""
        self.shard(4)
        self.shard(3, folder="val")
        log, seen = self.root / "log", []

        def save(*_: Any) -> None:
            seen.append((log.read_text().count("loss="), log.read_text().count("[val ep")))

        with open(log, "w") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(io.StringIO()), mock.patch.object(train_hass, "_save_state", save):
            train(HassConfig(**{**self.SETTINGS, "epochs": 2, "log_every": 1, "save_every": 1}), self.root / "train", self.root / "val", self.out)
        self.assertEqual(seen, [(1, 0), (2, 0), (3, 1), (4, 1)])


class TestNumbersThatAreNone(_WithShards):
    def test_a_batch_without_a_finite_loss_is_left_out(self) -> None:
        self.poison(self.shard(6), [3])
        for accum in (1, 2, 6):  # a step has nothing else, or something else
            with self.subTest(grad_accum=accum):
                path = self.train(batch_size=1, grad_accum=accum)
                self.assertEqual(self.stderr.count("the loss of a batch is nan"), 1)
                self.assertEqual(self.stderr.count("has no finite gradient"), 1 if accum == 1 else 0)
                self.assertEqual(self.metadata(path)["opt_step"], str(6 // accum))
                start = self.train(batch_size=1, lr=1e-30, out=self.root / "start")
                self.assertNotEqual(path.read_bytes()[-1000:], start.read_bytes()[-1000:])

    def test_a_gradient_that_is_not_finite_changes_nothing(self) -> None:
        self.shard(6)
        seen: List[Any] = []

        def step(model: Any, *_: object, **__: object) -> Tuple[Any, Dict[str, float]]:
            seen.append({k: v.clone() for k, v in model.state_dict().items()})
            loss = model.mtp_norm.sum()
            return (loss * 0.0).sqrt() if len(seen) == 2 else loss, {"loss": 1.0}  # √0 is finite, its slope is not

        with mock.patch.object(train_hass, "hass_unroll_step", step):
            self.train()
        changed = [any(not torch.equal(a[k], b[k]) for k in a) for a, b in zip(seen, seen[1:])]
        self.assertEqual(changed, [True, False])
        self.assertIn("step 2 has no finite gradient", self.stderr)

    def test_a_run_gives_up_when_nothing_is_finite_any_more(self) -> None:
        self.poison(self.shard(30), list(range(30)))
        with self.assertRaisesRegex(RuntimeError, "10 steps in a row"):
            self.train(batch_size=1)
        self.assertFalse((self.out / FINAL).exists())

    def test_a_token_that_the_trunk_cannot_say_has_no_part_in_the_loss(self) -> None:
        hooks = FrozenTrunkHooks(embed=torch.zeros(6, 4), lm_head=torch.zeros(6, 4), router_bias=torch.zeros(2))
        logits = torch.randn(3, 6, generator=torch.Generator().manual_seed(0)).requires_grad_()
        ids, teacher = torch.tensor([[1, 2, 5], [0, 3, 4], [2, 1, 0]]), torch.tensor([[2.0, 1.0, 0.5], [3.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        never = float("-inf")
        with_never = torch.tensor([[2.0, 1.0, never], [3.0, 0.0, never], [never] * 3])
        kl, ce = topk_kl_and_ce_loss(logits, ids, with_never, torch.ones(3, dtype=torch.bool), hooks)
        want = topk_kl_and_ce_loss(logits, ids[:, :2], teacher[:, :2], torch.tensor([True, True, False]), hooks)
        self.assertEqual((kl.item(), ce.item()), tuple(w.item() for w in want))
        (kl + ce).backward()
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))


class TestResume(_WithShards):
    def setUp(self) -> None:
        super().setUp()
        self.shard(9)
        self.shard(3, folder="val", seed=1)

    # Scheduled sampling draws random numbers, so that a run has to go on in the middle of them, too.
    RUN = dict(val=True, epochs=3, save_every=1, ss_start=0.5, ss_end=0.9, warmup_ratio=0.3)

    def interrupted(self, stop: int, saved: bool, **settings: Any) -> None:
        """A run that is killed when it has saved the state of a step, or as it is about to."""
        save = train_hass._save_state

        def killed(path: Path, run: Any, opt_step: int, *rest: Any) -> None:
            if opt_step == stop and not saved:
                raise KeyboardInterrupt
            save(path, run, opt_step, *rest)
            if opt_step == stop:
                raise KeyboardInterrupt

        with mock.patch.object(train_hass, "_save_state", killed), self.assertRaises(KeyboardInterrupt):
            self.train(**{**self.RUN, **settings})

    def test_it_ends_with_the_file_that_the_run_would_have_written(self) -> None:
        """After each step: within an epoch, at its end with the validation still to come, and when all steps are done.

        With three batches to a step, a step begins in one epoch and ends in the next.
        """
        for accum, steps in ((1, 12), (3, 4)):
            self.out = self.root / f"whole{accum}"
            self.train(**self.RUN, grad_accum=accum)
            whole = self.files()
            self.assertEqual(len(whole), steps + 1)
            self.out = self.root / f"resumed{accum}"
            for stop in range(1, steps + 1):
                for saved in (True, False)[: 2 if 1 < stop < 5 else 1]:
                    with self.subTest(grad_accum=accum, stop=stop, saved=saved):
                        self.interrupted(stop, saved, grad_accum=accum)
                        self.train(**self.RUN, grad_accum=accum, call={"resume": True})
                        self.assert_same(self.files(), whole)

    def test_how_often_it_saves_and_says_something_may_change(self) -> None:
        whole = self.train(**self.RUN, out=self.root / "whole").read_bytes()
        self.interrupted(5, True)
        resumed = self.train(**{**self.RUN, "save_every": 0, "log_every": 1}, call={"resume": True})
        self.assertEqual(resumed.read_bytes(), whole)

    def test_a_state_from_before_a_setting_goes_on_with_what_a_run_did_then(self) -> None:
        """A run that had no word for long sequences cut them, and one that knew of no prompts counted their rows."""
        then = {"long_sequences": "truncate", "count_prompt_rows": True}
        whole = self.train(**self.RUN, **then, out=self.root / "whole").read_bytes()
        self.interrupted(5, True, **then)
        path = self.out / STATE_FILE
        state = torch.load(path, weights_only=True)
        self.assertEqual({name: state["run"].pop(name) for name in then}, then)
        torch.save(state, path)
        with self.assertRaisesRegex(ValueError, "other long_sequences, count_prompt_rows:"):
            self.train(**self.RUN, call={"resume": True})
        with self.assertRaisesRegex(ValueError, "other count_prompt_rows:"):
            self.train(**self.RUN, long_sequences="truncate", call={"resume": True})
        self.assertEqual(self.train(**self.RUN, **then, call={"resume": True}).read_bytes(), whole)

    def test_only_the_same_run_goes_on(self) -> None:
        self.interrupted(5, True)
        state = (self.out / STATE_FILE).read_bytes()
        for changed in ({"lr": 1e-3}, {"seed": 1}, {"batch_size": 1}, {"step_weights": (1.0, 0.5)}, {"long_sequences": "skip"}, {"count_prompt_rows": True}):
            with self.subTest(changed), self.assertRaisesRegex(ValueError, f"other {next(iter(changed))}:"):
                self.train(**{**self.RUN, **changed}, call={"resume": True})
        self.shard(11)
        with self.assertRaisesRegex(ValueError, "other shards"):
            self.train(**self.RUN, call={"resume": True})
        self.assertEqual((self.out / STATE_FILE).read_bytes(), state)

    def test_a_new_run_does_not_write_over_an_unfinished_one(self) -> None:
        self.interrupted(5, True)
        before = self.files()
        for call in ({}, {"synthetic_steps": 1}):
            with self.subTest(call), self.assertRaisesRegex(ValueError, "unfinished run"):
                self.train(**self.RUN, call=call)
        self.assert_same(self.files(), before)

    def test_the_numbers_of_a_sweep_can_be_resumed(self) -> None:
        """torch.load takes back no NumPy number, neither from the settings nor from the optimizer."""
        sweep = {"lr": np.geomspace(1e-3, 1e-1, 3)[1], "weight_decay": np.float32(0.5), "batch_size": np.int64(2), "step_weights": np.ones(2)}
        whole = self.train(**{**self.RUN, **sweep}, out=self.root / "whole").read_bytes()
        self.interrupted(5, True, **sweep)
        self.assertEqual(self.train(**{**self.RUN, **sweep}, call={"resume": True}).read_bytes(), whole)

    def test_what_is_no_state_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "nothing to resume"):
            self.train(**self.RUN, call={"resume": True})
        self.interrupted(5, True)
        path = self.out / STATE_FILE
        whole = path.read_bytes()
        for content in (b"", whole[: len(whole) // 2], b"no archive at all"):
            path.write_bytes(content)
            with self.subTest(length=len(content)), self.assertRaisesRegex(ValueError, "not the state of a run"):
                self.train(**self.RUN, call={"resume": True})
        torch.save([1, 2], path)
        with self.assertRaisesRegex(ValueError, "not the state of a run"):
            self.train(**self.RUN, call={"resume": True})

    def test_a_state_with_a_damaged_weight_is_refused(self) -> None:
        """The bytes of a bad disk are numbers like all others, and a run would go on from them."""
        self.interrupted(5, True)
        path = self.out / STATE_FILE
        whole = path.read_bytes()
        weight = torch.load(path, weights_only=True)["model"]["mtp_linear.weight"].numpy().tobytes()
        at = whole.index(weight) + len(weight) // 2
        path.write_bytes(whole[:at] + bytes(4) + whole[at + 4 :])
        with self.assertRaisesRegex(ValueError, "not the state of a run: .* is damaged"):
            self.train(**self.RUN, call={"resume": True})
        path.write_bytes(whole)
        self.train(**self.RUN, call={"resume": True})


@unittest.skipUnless(safetensors, "safetensors is not installed in this environment")
class TestInit(_WithShards):
    def setUp(self) -> None:
        super().setUp()
        self.shard(2)
        self.path = self.root / "base.safetensors"
        rng = np.random.default_rng(0)
        self.tensors = {
            s.name: ("BF16", s.shape, f32_to_bf16_u16(rng.standard_normal(s.shape).astype(np.float32)).tobytes())
            for s in expected_inventory(TINY)
            if s.dtype == "BF16"
        }

    def start_from(self, tensors: Dict[str, Any], **settings: Any) -> Dict[str, bytes]:
        """The BF16 weights that a run begins with: those that it writes if no step changes them."""
        write_safetensors_raw(self.path, {**tensors, "tok_embeddings.weight": ("BF16", (1, 1), b"\0\0")})
        with mock.patch.object(torch.optim.AdamW, "step"):
            path = self.train(call={"init_checkpoint": self.path}, **settings)
        header, start = read_safetensors_header(path)
        raw = path.read_bytes()[start:]
        return {k: raw[slice(*v["data_offsets"])] for k, v in header.items() if v.get("dtype") == "BF16"}

    def test_a_base_checkpoint_gives_all_but_the_fusion(self) -> None:
        fusion = self.tensors.pop("mtp_fc_3tap.weight")
        want = {k: raw for k, (_, _, raw) in self.tensors.items()}
        self.assert_same(self.start_from(self.tensors), {**want, "mtp_fc_3tap.weight": bytes(len(fusion[2]))})
        self.assert_same(self.start_from(self.tensors, use_3tap=False), want)

    def test_a_drafter_goes_on_with_its_fusion(self) -> None:
        self.assert_same(self.start_from(self.tensors), {k: raw for k, (_, _, raw) in self.tensors.items()})

    def test_a_file_without_the_whole_block_is_refused(self) -> None:
        del self.tensors["mtp_norm.weight"], self.tensors["mtp_linear.weight"]
        with self.assertRaisesRegex(ValueError, "lacks 2 of the drafter's 18 tensors.*mtp_"):
            self.start_from(self.tensors)
        self.path.write_bytes(b"no safetensors")
        with self.assertRaisesRegex(ValueError, "base.safetensors"):
            self.train(call={"init_checkpoint": self.path})
        self.assertFalse((self.out / FINAL).exists())


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TestSteps(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = Eagle3ThreeTapDrafter(TINY)
        self.hooks = FrozenTrunkHooks.random_synthetic(TINY, torch.device("cpu"))
        self.cfg = HassConfig(arch="tiny", device="cpu")

    def test_the_rollout_ends_where_the_engine_begins_to_select_its_context(self) -> None:
        """forward.rs::select keeps the whole context up to idx_topk rows."""
        for length in (TINY.idx_topk + 1, TINY.idx_topk + 2):
            batch = make_synthetic_batch(TINY, batch_size=1, seq_len=length)
            passes = draft_rollout(self.model, self.hooks, batch["tokens"], batch["taps"], 2, 0.0)
            if length == TINY.idx_topk + 1:
                self.assertEqual(len(list(passes)), 2)
            else:
                with self.assertRaisesRegex(ValueError, "17 rows"):
                    next(passes)

    def test_each_pass_has_a_weight(self) -> None:
        batch = make_synthetic_batch(TINY)
        with self.assertRaisesRegex(ValueError, "5 step_weights for 6 passes"):
            hass_unroll_step(self.model, self.hooks, batch, dataclasses.replace(self.cfg, k_steps=6), ss_prob=0.0)

    def test_a_validation_leaves_the_model_as_it_was(self) -> None:
        batch = make_synthetic_batch(TINY)
        for training in (True, False):
            self.model.train(training)
            evaluate_hass(self.model, self.hooks, iter([batch]), self.cfg, torch.device("cpu"))
            self.assertEqual(self.model.training, training)
        self.model.train()
        with self.assertRaises(KeyError):
            evaluate_hass(self.model, self.hooks, [{}], self.cfg, torch.device("cpu"))
        self.assertTrue(self.model.training)

    def test_no_chain_is_no_result(self) -> None:
        batch = make_synthetic_batch(TINY, seq_len=5)
        with self.assertRaisesRegex(ValueError, "k_steps=5"):
            evaluate_hass(self.model, self.hooks, [batch], self.cfg, torch.device("cpu"))


class TestCommandLine(_WithShards):
    def _main(self, *args: str) -> int:
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            try:
                return main(["--output-dir", str(self.out), "--arch", "tiny", *args])
            except SystemExit as exc:
                return int(exc.code)
            finally:
                self.stdout, self.stderr = out.getvalue(), err.getvalue()

    def test_arguments_are_checked(self) -> None:
        for args, message in (
            (["--synthetic-steps", "2", "--k-steps", "6"], "step_weights must be a weight for each of 6 passes"),
            (["--synthetic-steps", "2", "--step-weights", "1,x"], "--step-weights"),
            (["--synthetic-steps", "2", "--log-every", "-1"], "log_every"),
            (["--synthetic-steps", "2", "--lr", "nan"], "lr must be positive"),
            (["--synthetic-steps", "-1"], "--synthetic-steps must be 0 or more"),
            ([], "--train-dir is required"),
        ):
            with self.subTest(args):
                self.assertEqual(self._main("--device", "cpu", *args), 2)
                self.assertIn(message, self.stderr)
        self.assertFalse(self.out.exists())

    def test_a_synthetic_run(self) -> None:
        args = ["--synthetic-steps", "2", "--k-steps", "6", "--step-weights", "1,1,1,1,1,0.5", "--log-every"]
        self.assertEqual(self._main("--device", "cpu", *args, "0"), 0)
        self.assertEqual(json.loads(self.metadata(self.out / FINAL)["step_weights"]), [1.0] * 5 + [0.5])
        self.assertNotIn("loss=", self.stdout)
        self.assertEqual(self._main("--device", "cpu", *args, "1"), 0)
        self.assertRegex(self.stdout, r"step 2/2\].*loss=\d+\.\d+ E\[L@K3\]=1\.\d+ E\[L@K6\]=1\.\d+")
        self.assertEqual(list(self.out.iterdir()), [self.out / FINAL])

    def test_a_run_on_shards_goes_on_from_the_command_line(self) -> None:
        self.shard(8)
        args = ["--device", "cpu", "--train-dir", str(self.root / "train"), "--k-steps", "2", "--batch-size", "2", "--grad-accum", "1", "--epochs", "1"]
        self.assertEqual(self._main(*args), 0)
        whole = (self.out / FINAL).read_bytes()
        (self.out / FINAL).unlink()
        with mock.patch("train_hass.Eagle3ThreeTapDrafter.export_safetensors", side_effect=[None, None, OSError("disk full")]):
            with self.assertRaises(OSError):
                self._main(*args, "--save-every", "1")
        self.assertEqual(self._main(*args, "--resume"), 0)
        self.assertEqual((self.out / FINAL).read_bytes(), whole)

    def test_a_run_without_its_gpu_is_refused_and_not_moved_to_the_cpu(self) -> None:
        """It used to go on there with a line on stderr, at a speed that no run of full size survives."""
        self.shard(8)
        on_shards = ["--train-dir", str(self.root / "train"), "--k-steps", "2", "--batch-size", "2", "--grad-accum", "1", "--epochs", "1"]
        with mock.patch("torch.cuda.is_available", return_value=False), mock.patch.object(train_hass, "hass_unroll_step") as step:
            for args in (["--device", "cuda", "--synthetic-steps", "1"], ["--device", "cuda", *on_shards], ["--device", "cuda:0", "--synthetic-steps", "1"]):
                with self.subTest(args):
                    self.assertEqual(self._main(*args), 2)
                    self.assertRegex(self.stderr, r"device 'cuda(:0)?' was asked for, and CUDA is not available here")
                    self.assertIn("--device cpu", self.stderr)
            with self.assertRaisesRegex(ValueError, "CUDA is not available"):
                self.train(device="cuda")
            step.assert_not_called()
        self.assertFalse(self.out.exists())
        self.assertEqual(self._main("--device", "cpu", "--synthetic-steps", "1"), 0)  # The CPU is there for who names it.

    def test_a_device_that_this_machine_does_not_have_is_refused(self) -> None:
        with mock.patch("torch.cuda.is_available", return_value=True), mock.patch("torch.cuda.device_count", return_value=1):
            self.assertEqual(train_hass.device_of("cuda:0"), torch.device("cuda:0"))
            self.assertEqual(train_hass.device_of("cuda"), torch.device("cuda"))
            with self.assertRaisesRegex(ValueError, "this machine has 1 GPUs"):
                train_hass.device_of("cuda:1")
        self.assertEqual(train_hass.device_of("cpu"), torch.device("cpu"))
        for name in ("gpu", "", "cuda:x"):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "none that PyTorch knows"):
                train_hass.device_of(name)
        self.assertEqual(self._main("--device", "gpu", "--synthetic-steps", "1"), 2)
        self.assertIn("none that PyTorch knows", self.stderr)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
