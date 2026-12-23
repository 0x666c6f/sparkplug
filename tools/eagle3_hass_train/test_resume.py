"""What train_hass.py says of a run that cannot go on, and what its E[L] counts.

NumPy and PyTorch are stand-ins here, so that this suite runs without them. test_train.py resumes real runs."""

from __future__ import annotations

import contextlib
import importlib
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
STAND_INS = ("numpy", "torch", "torch.nn", "torch.nn.functional")
OWN = ("train_hass", "dataset", "model")  # what imports them


class WithoutTorch(unittest.TestCase):
    def setUp(self) -> None:
        stands_in = mock.patch.dict(sys.modules, {name: mock.MagicMock() for name in STAND_INS})
        stands_in.start()
        self.addCleanup(stands_in.stop)  # It also takes out again what was imported meanwhile.
        for name in OWN:
            sys.modules.pop(name, None)
        for wrapper in ("no_grad", "inference_mode"):
            getattr(sys.modules["torch"], wrapper).return_value = lambda function: function
        self.hass = importlib.import_module("train_hass")
        self.hass.np.generic = type("generic", (), {})
        self.shards = mock.MagicMock(shards=[], longest=100)
        self.shards.__len__.return_value = 100
        parts = {"Eagle3ThreeTapDrafter": mock.DEFAULT, "FrozenTrunkHooks": mock.DEFAULT, "_open_shards": mock.Mock(return_value=self.shards)}
        patched = mock.patch.multiple(self.hass, **parts)
        patched.start()
        self.addCleanup(patched.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.state = self.out / self.hass.STATE_FILE


class Resume(WithoutTorch):
    def refused(self, *args: str, says: str) -> None:
        """The run ends as one with wrong arguments does: with the reason in a line, and nothing written or deleted."""
        before = {path: path.read_bytes() for path in self.out.iterdir()}
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as ended:
            self.hass.main(["--output-dir", str(self.out), "--arch", "tiny", "--device", "cpu", "--train-dir", "shards", *args])
        self.assertEqual(ended.exception.code, 2)
        self.assertIn(says, err.getvalue().splitlines()[-1])
        self.assertEqual({path: path.read_bytes() for path in self.out.iterdir()}, before)

    def archive(self, state: object) -> None:
        with zipfile.ZipFile(self.state, "w") as archive:
            archive.writestr("data.pkl", b"torch.load is a stand-in")
        self.hass.torch.load.return_value = state

    def test_there_is_no_state(self) -> None:
        self.refused("--resume", says=f"nothing to resume: there is no {self.state}")
        self.hass._open_shards.assert_not_called()  # Shards take long to open, and it is known before.

    def test_a_file_that_is_no_state(self) -> None:
        for content in (b"", b"no archive at all"):
            self.state.write_bytes(content)
            with self.subTest(content):
                self.refused("--resume", says=f"{self.state} is not the state of a run: ")
        for state in ([1, 2], {}, {"run": {}}):
            self.archive(state)
            with self.subTest(state):
                self.refused("--resume", says=f"{self.state} is not the state of a run: ")

    def test_a_state_of_another_run(self) -> None:
        self.archive({"run": {"lr": 1.0}, "opt_step": 1, "model": {}, "optimizer": {}, "rng": None, "cuda_rng": None})
        self.refused("--resume", says=f"{self.state} is from a run with other ")

    def test_a_run_that_does_not_ask_for_the_state_that_is_there(self) -> None:
        self.state.write_bytes(b"")
        self.refused(says=f"{self.state} is from an unfinished run: resume it, or delete the file")

    def test_a_synthetic_run_has_no_state(self) -> None:
        self.refused("--resume", "--synthetic-steps", "1", says="a synthetic run saves no state to resume from")

    def test_an_error_of_another_kind_is_not_hidden(self) -> None:
        """A line says too little of a defect, and of a disk that fails."""
        for error in (OSError("disk full"), ValueError("a defect")):
            with self.subTest(error), mock.patch.object(self.hass, "_open_shards", side_effect=error), self.assertRaises(type(error)):
                self.hass.main(["--output-dir", str(self.out), "--arch", "tiny", "--device", "cpu", "--train-dir", "shards"])


class ExpectedLength(WithoutTorch):
    """val_E_L_K{k} is 1 + the mean number of drafts accepted before the first refusal, among the first k (README.md §4)."""

    # For each chain, whether the trunk agrees with the draft of each pass. The batches are not of one size.
    BATCHES = ([(1, 1, 0), (0, 1, 1), (1, 0, 1)], [(1, 1, 1)])

    def test_it_counts_the_drafts_before_the_first_refusal(self) -> None:
        def unrolled(model, hooks, batch, cfg, ss_prob):
            chains = batch["chains"]
            m = {"chains": len(chains)}
            for j in range(cfg.k_steps):
                m[f"alpha_k{j+1}"] = sum(chain[j] for chain in chains) / len(chains)
                m[f"accepted_k{j+1}"] = sum(all(chain[: j + 1]) for chain in chains) / len(chains)
            return None, m

        loader = [{"chains": mock.Mock(to=mock.Mock(return_value=chains))} for chains in self.BATCHES]
        cfg = self.hass.HassConfig(arch="tiny", k_steps=3, step_weights=(1.0, 1.0, 1.0))
        with mock.patch.object(self.hass, "hass_unroll_step", unrolled):
            val_alpha, val_e_l = self.hass.evaluate_hass(mock.MagicMock(), None, loader, cfg, mock.MagicMock())
        chains = [chain for batch in self.BATCHES for chain in batch]
        before = [next((j for j, agrees in enumerate(chain) if not agrees), len(chain)) for chain in chains]
        self.assertEqual(before, [2, 0, 1, 3])
        for k in (1, 2, 3):
            self.assertAlmostEqual(val_e_l[k], 1 + sum(min(n, k) for n in before) / len(before))
        self.assertEqual(val_alpha, [3 / 4, 3 / 4, 3 / 4])


if __name__ == "__main__":
    unittest.main()
