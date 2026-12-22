"""What transformers' own Qwen4 MoE computes on the tiny Qwen4 fixture: `qwen4_moe_ref.json`.

    cargo run -p sparkplug-format --example fixture_checkpoint -- qwen4 7 /tmp/ref
    python3 -I qwen4_moe_ref.py /tmp/ref/tiny-qwen4-bf16 > qwen4_moe_ref.json

Needs torch (CPU is enough) and a transformers that has `qwen4_moe`; the committed file says which
versions wrote it. The checkpoint has to load without a missing or an unexpected tensor, which also
holds the fixture's names and shapes to the model's.

transformers does not run the draft layer (`mtp.`). Here it is put together from transformers' own
classes the way vLLM (`vllm/models/qwen4_exp`) and SGLang (`qwen4_exp_mtp.py`) do.

The sparse index scores a group of tokens by a sum of ReLUs, so groups that score exactly zero are
common, and which of them fill a budget is open: transformers takes `torch.topk`'s order, which is
not specified. It also has a deterministic variant, a stable sort that takes the oldest group first.
That one runs here.
"""
import json
import sys

import torch
import transformers
from safetensors import safe_open
from transformers import Qwen4MoeForConditionalGeneration
from transformers.models.qwen4_moe import modeling_qwen4_moe as q4

# `<|endoftext|>` of the fixture's tokenizer, the first of its special tokens.
EOS = 496
# Two ends of text in a row and a third one: n-grams do not reach across them. With these tokens the
# index has to choose between groups of equal scores twice (`ties`).
TOKENS = [EOS if i in (9, 10, 25) else 16 + (i * 53 + 5) % 480 for i in range(44)]
# Alone, in the first group of four, at the last full budget, just past it, and far past it.
POSITIONS = [0, 1, 3, 10, 18, 19, 22, 43]
IDS = list(range(0, 512, 32)) + [511]
DRAFT_POSITIONS = [0, 4, 21, 42]
SPARSE = [2, 4]


def main(checkpoint):
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    model, info = Qwen4MoeForConditionalGeneration.from_pretrained(checkpoint, dtype=torch.float32, output_loading_info=True, attn_implementation="eager")
    for kind in ("missing_keys", "unexpected_keys", "mismatched_keys"):
        assert not info[kind], (kind, info[kind])
    model.eval()
    text = model.model.language_model
    select = q4.select_topk_indices
    q4.select_topk_indices = lambda scores, budget: select(scores, budget, deterministic=True)
    seen = Seen(text)
    logits = model(input_ids=torch.tensor([TOKENS]), use_cache=False).logits[0]
    rows, groups, streams, ties = seen.rows[0], [seen.groups[l] for l in SPARSE], seen.streams, seen.ties
    assert min(seen.margins) > 1e-4, f"a choice too close to call: {min(seen.margins)}"
    assert ties, "no choice between equal scores"

    # Token by token, over the cache.
    cache, steps = None, []
    for t in TOKENS:
        out = model(input_ids=torch.tensor([[t]]), cache=cache, use_cache=True)
        cache = out.cache
        steps.append(out.logits[0, 0])
    worst = (torch.stack(steps) - logits).abs().max().item()
    assert worst < 1e-3, f"decoding differs from a prompt by {worst}"

    draft = Draft(checkpoint, model)
    first, after = draft(streams[:, :-1], TOKENS[1:])
    # The next step of a chain: the draft layer's own streams, and a token it proposed.
    proposed = first[-1].argmax().item()
    chained, _ = draft(torch.cat([streams[:, :-1], after[:, -1:]], 1), TOKENS[1:] + [proposed])
    assert (chained[:-1] - first).abs().max() < 1e-4

    pick = lambda table, at: [[round(table[p, i].item(), 6) for i in IDS] for p in at]
    json.dump(
        {
            "transformers": transformers.__version__,
            "commit": commit(),
            "torch": torch.__version__,
            "seed": 7,
            "decode_error": worst,
            "ties": ties,
            "tokens": TOKENS,
            "ids": IDS,
            "positions": POSITIONS,
            "logits": pick(logits, POSITIONS),
            "ngram_rows": rows,
            "sparse_blocks": SPARSE,
            "groups": groups,
            "draft_positions": DRAFT_POSITIONS,
            "draft_logits": pick(first, DRAFT_POSITIONS),
            "chain_token": proposed,
            "chain_logits": pick(chained, [-1])[0],
        },
        sys.stdout,
    )
    print()


class Seen:
    """What one pass over a whole prompt chose, block by block."""

    def __init__(self, text):
        self.rows, self.groups, self.margins, self.ties, self.streams = [], {}, [], 0, None
        group, budget = text.config.indexer_compress_ratio, text.config.indexer_budget // text.config.indexer_compress_ratio
        table = text.layers[text.config.ple_layer_ids[0] - 1].ple.ple_embedding.ngram_embedding
        table.register_forward_pre_hook(lambda _, a: self.rows.append(a[0][0].tolist()))
        text.hyper_connection_mixer.register_forward_pre_hook(lambda _, a: self.first("streams", a[0]))

        def selected(l):
            def hook(module, args, kwargs, out):
                if l in self.groups:
                    return
                self.groups[l] = []
                scores = torch.einsum("bqhd,bkd->bqhk", args[0], args[1]).relu().sum(-2)[0] / module.index_head_dim**0.5
                for p, row in enumerate(out[0].tolist()):
                    complete, chosen = (p + 1) // group, sorted(i for i in row if i >= 0)
                    tail = list(range(complete * group, p + 1))
                    whole = sorted({i // group for i in chosen if i < complete * group})
                    assert chosen == [g * group + i for g in whole for i in range(group)] + tail, (l, p, chosen)
                    assert len(whole) == min(budget, complete)
                    self.groups[l].append(whole)
                    if complete > budget:
                        s = scores[p, :complete].sort(descending=True).values
                        if s[budget - 1] == s[budget]:
                            self.ties += 1
                        else:
                            self.margins.append((s[budget - 1] - s[budget]).item())

            return hook

        for l, layer in enumerate(text.layers):
            if layer.layer_type != "linear_attention":
                layer.self_attn.indexer.selector.register_forward_hook(selected(l), with_kwargs=True)
            layer.mlp.gate.register_forward_hook(self.routed)

    def first(self, name, value):
        if getattr(self, name) is None:
            setattr(self, name, value)

    def routed(self, module, _, out):
        s = out[0].sort(dim=-1, descending=True).values
        self.margins.append((s[:, module.top_k - 1] - s[:, module.top_k]).min().item())


class Draft:
    def __init__(self, checkpoint, model):
        self.model, self.text = model, model.model.language_model
        c = self.text.config
        self.embed_norm = q4.Qwen4MoeTextRMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        # One mean square over all streams.
        self.hidden_norm = q4.Qwen4MoeTextRMSNorm(c.hidden_size * c.hc_count, eps=c.rms_norm_eps)
        self.embed, self.hidden = (torch.nn.Linear(c.hidden_size, c.hidden_size, bias=False) for _ in range(2))
        # Any sparse layer without an n-gram layer has the draft layer's shape.
        self.layer = q4.Qwen4MoeTextDecoderLayer(c, SPARSE[0]).eval()
        self.mixer = q4.Qwen4MoeTextGatedResidual(c, use_combine=False)
        parts = {
            "pre_fc_norm_embedding.": self.embed_norm,
            "pre_fc_norm_hidden.": self.hidden_norm,
            "fc_embedding.": self.embed,
            "fc_hidden.": self.hidden,
            "layers.0.": self.layer,
            "hyper_connection_mixer.": self.mixer,
        }
        state = {p: {} for p in parts}
        for shard in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
            with safe_open(f"{checkpoint}/{shard}", "pt") as f:
                for n in f.keys():
                    if n.startswith("mtp."):
                        p = next(p for p in parts if n.startswith("mtp." + p))
                        state[p][n.removeprefix("mtp." + p)] = f.get_tensor(n).float()
        for p, module in parts.items():
            module.load_state_dict(state[p], strict=True)

    def __call__(self, streams, tokens):
        """Position `p` sees the target's streams after token `p` and token `p + 1`."""
        # The masks and the rotations of a prompt of this length, as the model makes them.
        held = {}
        h = self.text.layers[SPARSE[0]].register_forward_pre_hook(lambda _, a, k: held.update(k), with_kwargs=True)
        self.model(input_ids=torch.tensor([tokens]), use_cache=False)
        h.remove()
        c = self.text.config
        e = self.embed(self.embed_norm(self.text.embed_tokens(torch.tensor([tokens]))))
        x = e.unsqueeze(-2) + self.hidden(self.hidden_norm(streams).unflatten(-1, (c.hc_count, c.hidden_size)))
        out = self.layer(x.flatten(-2), **{k: held[k] for k in ("position_embeddings", "attention_mask", "conv_mask")})
        return self.model.lm_head(self.mixer(out))[0], out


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
