"""transformers' own RoPE functions on the golden cases of `rope_tables.json`.

    python3 -I rope_ref.py rope_tables.json

Needs torch (CPU is enough) and transformers 5. The golden tables are the formulae in decimal
arithmetic, rounded once (`rope_tables.py`); transformers evaluates the same formulae in f32. This
measures the distance: the largest difference of a frequency in units in the last place, and whether
the attention factor is the same f32. It fails when a case is more than 8 units away or a factor
differs, which would mean that the formulae do.

Run 2026-12-21 with transformers 5.28.0.dev0 (0012fdd57534259b2415c32ae0b7430bdf6bc4ea) and torch
2.16.0: 18 cases, at most 5 units, every attention factor the same.
"""
import json
import struct
import sys

import torch
import transformers
from transformers import LlamaConfig
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding


def bits(x):
    return struct.unpack("<i", struct.pack("<f", x))[0]


def unhex(h):
    return struct.unpack(">f", bytes.fromhex(h))[0]


def main(path):
    torch.set_num_threads(2)
    worst = 0
    cases = json.load(open(path))
    for c in cases:
        config = LlamaConfig(
            hidden_size=c["head_dim"] * 2,
            num_attention_heads=2,
            head_dim=c["head_dim"],
            max_position_embeddings=c["max_position_embeddings"],
            rope_parameters=dict(c["rope_parameters"]),
        )
        kind = config.rope_parameters["rope_type"]
        init = LlamaRotaryEmbedding.compute_default_rope_parameters if kind == "default" else ROPE_INIT_FUNCTIONS[kind]
        table, factor = init(config, device="cpu")
        want = [unhex(h) for h in c["inv_freq"]]
        got = table.float().tolist()
        assert len(got) == len(want), c["name"]
        ulp = max(abs(bits(g) - bits(w)) for g, w in zip(got, want))
        same = bits(factor) == bits(unhex(c["attention_factor"]))
        print(f"{c['name']:32s} {kind:8s} {ulp:2d} ulp, attention factor {factor:.9f} {'the same' if same else 'DIFFERENT'}")
        assert ulp <= 8 and same, c["name"]
        worst = max(worst, ulp)
    print(f"transformers {transformers.__version__}, torch {torch.__version__}: {len(cases)} cases, at most {worst} ulp")


if __name__ == "__main__":
    main(sys.argv[1])
