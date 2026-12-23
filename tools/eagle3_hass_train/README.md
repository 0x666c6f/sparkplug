# EAGLE-3 3-Tap HASS Drafter Trainer (`ADR-013`)

Self-contained PyTorch training and on-policy data pipeline for the 25-tensor 3-tap EAGLE-3 drafter consumed by `crates/sparkplug-eagle3` and `sparkplug convert --base ... --eagle3 ...`.

- **100% lossless target distribution**: the 95B trunk, routed experts, router biases, embeddings, and LM head remain frozen. Only the ~110M-parameter MTP overlay (`219.6 MB`, 18 BF16 weights + 7 F32 `qscale_weight` tensors) is trained and exported.
- **Exact sparkplug parity**: tensor names, shapes, BF16/F32 dtypes, F32-then-BF16 SafeTensors payload ordering, `compute_mxfp8_qscale_f32` upward power-of-2 scales, tap indices `{2, 20, 39}`, and `__metadata__` keys match `crates/sparkplug-eagle3/src/inventory.rs` and `forward.rs`.
- **The engine's own draft chain**: the K-step rollout that the loss runs through drafts what `forward.rs::draft` drafts, token for token (`test_rollout.py`).

## 1. Collect On-Policy Trajectories

Run against a live Sparkplug OpenAI-compatible server (`c16` default concurrency, resumable JSONL):

```bash
python3 tools/eagle3_hass_train/generate_onpolicy.py \
  --prompts prompts.jsonl \
  --output trajectories.jsonl \
  --url http://127.0.0.1:8000/v1/chat/completions \
  --model nemochonk-nano \
  --concurrency 16 \
  --max-tokens 1024 \
  --temperature 0.0
```

Each input line accepts `{"id": "...", "messages": [...]}` or `{"id": "...", "prompt": "..."}`.

## 2. Binary Mmap Shard Format (`.e3hs`)

`dataset.py` provides `ShardWriter` and `MmapShardDataset` for prefill-extracted trajectories:

| Array | Dtype | Shape | Notes |
|---|---|---|---|
| `seq_offsets` | `int64` | `[num_seqs + 1]` | Prefix sums of sequence lengths |
| `tokens` | `int32` | `[total_tokens]` | On-policy token IDs: token `i` is what the trunk read at row `i`, as in `export.rs` |
| `taps_bf16` | `uint16` (BF16) | `[total_tokens, 3, d_model]` | `t0 = u(xa_3)`, `t1 = u(xa_21)`, `t2 = fin` (verbatim) |
| `teacher_topk_ids` | `int32` | `[total_tokens, 64]` | Top-64 target logit token IDs of row `i`, which are for token `i + 1` |
| `teacher_topk_logits` | `float16` | `[total_tokens, 64]` | Top-64 target logit values |

## 3. Train

A run on shards needs what the drafter reads of the trunk that made them, as `FrozenTrunkHooks`: the embedding, the LM head (`head_ids` names the token of each row of a shortlist), the router biases and the routed experts. Nothing here loads these from a file yet, so such a run starts from Python:

```python
from pathlib import Path

from model import FrozenTrunkHooks
from train_hass import HassConfig, train

train(
    HassConfig(),  # K = 5, scheduled sampling 0 -> 0.35, 0.65 KL + 0.35 CE + 0.05 cosine, lr 3e-4, 3 epochs
    train_dir=Path("data/shards/train"),
    val_dir=Path("data/shards/val"),
    output_dir=Path("runs/eagle3_hass_v1"),
    init_checkpoint=Path("/path/to/base_mtp_weights.safetensors"),
    hooks=FrozenTrunkHooks(embed=..., lm_head=..., head_ids=..., router_bias=..., expert_w1=..., expert_w2=...),
)
```

Without `hooks`, and so from the command line, `--arch nemochonk` refuses shards: a random trunk would teach the drafter nothing. The routed experts stand in the way of a full-size run too: `_routed_moe` copies two matrices for each token and route, 51 GB for `w1` alone at 4 x 1,024 tokens.

Quick synthetic smoke check on CPU or GPU (no shards required):

```bash
python3 tools/eagle3_hass_train/train_hass.py \
  --arch tiny --device cpu --synthetic-steps 2 --output-dir /tmp/eagle3_smoke
```

### The rollout

`draft_rollout` starts a chain at every row of the trunk. Pass `j` of the chain from row `t`

- reads `tokens[t + 1 + j]`, or its own last draft instead with the probability of scheduled sampling (`j > 0`);
- takes `h_fused` of row `t` for its hidden state (`j = 0`), and then the output of pass `j - 1`, never the trunk's;
- attends to rows `0..t` of the trunk and to passes `1..j` of its own chain;
- is held against row `t + 1 + j` of the trunk: its top-64 logits (KL, CE), without the tokens that a shortlist head does not have, and its readout (cosine, L1).

### The metrics

Both are counted over all chains of the validation set that have a row of the trunk to judge each of their K passes. These chains read the recorded tokens, not their own drafts.

- `val_alpha[j]`: the share of the chains whose draft at pass `j` is the target's best token, whatever came before.
- `val_E_L_K{k}`: 1 + the mean number of drafts accepted before the first refusal, among the first `k`. The product of `val_alpha` is something else (ADR-013 §2.2).

## 4. Graft Into a `.splug` Artifact

```bash
sparkplug convert \
  --base nemochonk-nano.splug \
  --eagle3 runs/eagle3_hass_v1/eagle3_hass_final.safetensors \
  -o nemochonk-nano-eagle3.splug \
  --reproducible

sparkplug convert --verify nemochonk-nano-eagle3.splug
sparkplug convert --inspect nemochonk-nano-eagle3.splug --json | jq .provenance.eagle3
```

## 5. Run Unit Tests

```bash
pytest tools/eagle3_hass_train
# or
python3 -m unittest discover -s tools/eagle3_hass_train -p "test_*.py"
```

They take a few seconds on the CPU. Without PyTorch the tests that need it are skipped, and `tools/ci/ci.sh` runs none of them. The drafts that `test_rollout.py` compares with come from `golden_rollout.rs`: run it again when `forward.rs` computes something else.
