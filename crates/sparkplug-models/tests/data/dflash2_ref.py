"""What the reference code of the DFlash-2 drafter drafts on the tiny fixture: `dflash2_ref.json`.

    cargo run -p sparkplug-format --example fixture_checkpoint -- muse-int4-bf16 7 /tmp/ref
    cargo run -p sparkplug-format --example fixture_checkpoint -- dflash-bf16 7 /tmp/ref
    python3 -I dflash2_ref.py /tmp/ref/tiny-muse-four-bf16 /tmp/ref/tiny-dflash2-bf16 DFLASH/src > dflash2_ref.json

DFLASH is a copy of https://github.com/z-lab/dflash, the code that the drafter's model card names; the
committed file says at which commit. Needs torch (CPU is enough) and a transformers that has `muse_glimmer`.
Both checkpoints have to load without a missing or an unexpected tensor, which holds the fixtures' names and
shapes to the models'. `tests/dflash.rs` compares the scalar reference of `common/dflash.rs` with these
numbers.
"""
import json
import sys
import time

import torch
import transformers
from transformers import MuseGlimmerForConditionalGeneration

DFLASH_COMMIT = "1a3834c3"
TOKENS = [496] + [16 + (i * 37 + 11) % 464 for i in range(47)]
# Tokens before the block. The drafter's window is 12 positions, its block 8.
STARTS = [1, 4, 5, 11, 12, 13, 30, 40]
BLOCK = 8
COLUMNS = list(range(0, 256, 37))
IDS = list(range(0, 512, 64)) + [20, 90, 200, 333, 511]
PROMPT, ANSWER = 12, 60


def load(kind, path):
    model, info = kind.from_pretrained(path, dtype=torch.float64, output_loading_info=True)
    for keys in ("missing_keys", "unexpected_keys", "mismatched_keys"):
        assert not info[keys], (path, keys, info[keys])
    return model.eval()


def main(target_dir, drafter_dir, source):
    sys.path.insert(0, source)
    from dflash import model as reference

    torch.set_num_threads(2)
    target = load(MuseGlimmerForConditionalGeneration, target_dir)
    drafter = load(reference.DFlash2DraftModel, drafter_dir)
    ids = torch.tensor([TOKENS])

    def block(start):
        out = target(ids[:, :start], use_cache=False, output_hidden_states=True)
        tokens = torch.full((1, BLOCK), drafter.mask_token_id)
        tokens[0, 0] = TOKENS[start]
        rows = drafter(
            target_hidden=reference.extract_context_feature(out.hidden_states, drafter.target_layer_ids),
            noise_embedding=reference._raw_input_embeddings(target, tokens),
            position_ids=torch.arange(start + BLOCK)[None],
        )[:, 1:]
        logits = drafter.compute_logits(rows, target.lm_head)
        drafts, _, _ = drafter.propose(rows, tokens[:, 0], target.lm_head, 0.0)
        return {
            "start": start,
            "drafts": drafts[0].tolist(),
            "rows": rounded(rows[0][:, COLUMNS]),
            "scores": rounded(logits[0][:, IDS]),
        }

    with torch.inference_mode():
        blocks = [block(start) for start in STARTS]
        # Its times are a GPU's.
        reference._cuda_time = time.perf_counter
        prompt = ids[:, :PROMPT]
        text = reference.dflash_generate(drafter, target, prompt, ANSWER, None, block_size=BLOCK, return_stats=True)
        alone = reference.dflash_generate(drafter, target, prompt, ANSWER, None, block_size=1)
        assert torch.equal(text.output_ids, alone), "the text with drafts is another"
    json.dump(
        {
            "dflash": DFLASH_COMMIT,
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "seed": 7,
            "tokens": TOKENS,
            "columns": COLUMNS,
            "ids": IDS,
            "blocks": blocks,
            "prompt": PROMPT,
            "text": text.output_ids[0].tolist(),
            "emitted": text.acceptance_lengths,
        },
        sys.stdout,
    )
    print()


def rounded(rows):
    return [[round(x, 7) for x in row] for row in rows.tolist()]


if __name__ == "__main__":
    main(*sys.argv[1:])
