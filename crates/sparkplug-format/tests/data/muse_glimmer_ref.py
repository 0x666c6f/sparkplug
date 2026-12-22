"""Logits of transformers' own Muse-Glimmer on the tiny Muse fixture: `muse_glimmer_ref.json`.

    cargo run -p sparkplug-format --example fixture_checkpoint -- muse 7 /tmp/ref
    python3 -I muse_glimmer_ref.py /tmp/ref/tiny-muse-w8 > muse_glimmer_ref.json

Needs torch (CPU is enough) and a transformers that has `muse_glimmer`; the committed file says which
versions wrote it. The checkpoint has to load without a missing or an unexpected tensor, which also
holds the fixture's names and shapes to the model's. `tests/muse.rs` compares the oracle of
`fixture::muse` with these numbers.
"""
import json
import sys

import torch
import transformers
from transformers import MuseGlimmerForConditionalGeneration

TOKENS = [1] + [16 + (i * 37 + 11) % 496 for i in range(39)]
# Inside the window of 8, at its edge, just past it, and far past it.
POSITIONS = [0, 1, 6, 7, 8, 9, 20, 39]
IDS = list(range(0, 512, 32)) + [511]


def main(checkpoint):
    torch.set_num_threads(2)
    model, info = MuseGlimmerForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float64, output_loading_info=True, attn_implementation="eager")
    for kind in ("missing_keys", "unexpected_keys", "mismatched_keys"):
        assert not info[kind], (kind, info[kind])
    model.eval()
    ids = torch.tensor([TOKENS])
    with torch.no_grad():
        logits = model(input_ids=ids, use_cache=False).logits[0]
        # Token by token, over the cache: the window of a decode step is the window of a prompt.
        cache, steps = None, []
        for t in TOKENS:
            out = model(input_ids=torch.tensor([[t]]), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            steps.append(out.logits[0, 0])
        assert (torch.stack(steps) - logits).abs().max() < 1e-4, "decoding differs from a prompt"
    json.dump(
        {
            "transformers": transformers.__version__,
            "commit": commit(),
            "torch": torch.__version__,
            "seed": 7,
            "tokens": TOKENS,
            "positions": POSITIONS,
            "ids": IDS,
            "logits": [[round(logits[p, i].item(), 7) for i in IDS] for p in POSITIONS],
        },
        sys.stdout,
    )
    print()


def commit():
    """The commit pip installed transformers from, when it was a GitHub archive."""
    try:
        from importlib.metadata import distribution

        url = json.loads(distribution("transformers").read_text("direct_url.json"))["url"]
        return url.rsplit("/", 1)[1].split(".")[0]
    except Exception:
        return "unknown"


if __name__ == "__main__":
    main(sys.argv[1])
