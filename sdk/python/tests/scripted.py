"""Tiny checkpoints that say what a test tells them to.

The stock fixture answers with noise, which is enough to check the shape of every reply but not to run
an agent. This module writes a checkpoint that ``sparkplug convert`` turns into an artifact like any
other, and that the real server then serves like any other: a dense model of one block whose attention
and MLP add nothing, so that the last token alone decides which one comes next. The answer to a user,
the answer to the results of tools and the rest of any other text are therefore fixed texts. They are so
too where the server does not let the model say a piece, as with a schema: it goes on with the next one.

Its weights are set by hand, not trained. It is a stand-in for tests and says nothing about any model.
"""
from __future__ import annotations

import base64
import json
import struct
import subprocess
from pathlib import Path
from typing import Sequence

from sparkplug_client import MISTRAL

WIDTH = 128
HIDDEN = 32
# Every control token has the id that the released model gives it: a prompt of `MISTRAL` is made of these.
_NAMES = {id: name for name, id in MISTRAL.control_tokens.items()}
SPECIALS = [_NAMES.get(id, f"<SPECIAL_{id}>") for id in range(max(_NAMES) + 1)]
# The split pattern of the released model's tokenizer.
PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def bf16(x: float) -> bytes:
    return struct.pack("<f", x)[2:]


class Matrix:
    """A BF16 tensor, zero but for the elements that are set."""

    def __init__(self, *shape: int, fill: float = 0.0) -> None:
        self.shape = shape
        size = 1
        for n in shape:
            size *= n
        self.data = bytearray(bf16(fill) * size)

    def __setitem__(self, at: "tuple[int, int]", x: float) -> None:
        offset = 2 * (at[0] * self.shape[1] + at[1])
        self.data[offset:offset + 2] = bf16(x)


def safetensors(tensors: "dict[str, Matrix]") -> bytes:
    header, at = {}, 0
    for name, t in tensors.items():
        header[name] = {"dtype": "BF16", "shape": list(t.shape), "data_offsets": [at, at + len(t.data)]}
        at += len(t.data)
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    return struct.pack("<Q", len(head)) + head + b"".join(bytes(t.data) for t in tensors.values())


def write_checkpoint(directory: Path, user: Sequence[str], tool: Sequence[str] = (), otherwise: Sequence[str] = (" and", " so on.")) -> None:
    """Writes a checkpoint whose answer to a user is `user`, to the results of tools `tool`, and which
    ends any other text with `otherwise`. Each is a list of pieces that become one token each; a piece
    with the name of a control token is that token.

    A piece that the server does not let through is left out, and the answer goes on with the next one. Two
    such pieces in a row are too many: then all tokens are alike to the model, and it says noise of any length."""
    pieces = [b"%c" % b for b in range(256)]  # Every tokenizer has a token per byte.
    # The slots of the embedding: 0 for the tokens that are in no script. Behind each, what the model wants
    # to say next, and what if it may not.
    slots, follows, instead = {}, [], []

    def token(piece: str) -> int:
        if piece in SPECIALS:
            return SPECIALS.index(piece)
        pieces.append(piece.encode())
        return len(SPECIALS) + len(pieces) - 1

    def slot(id: int) -> int:
        if id in slots:
            raise ValueError(f"the token {id} is in the scripts twice: what comes after it would not be clear")
        slots[id] = len(slots) + 1
        return slots[id]

    for start, script in [("[/INST]", user), ("[/TOOL_RESULTS]", tool), (None, otherwise)]:
        at = [0 if start is None else slot(token(start))]
        ids = [token(piece) for piece in script]
        at += map(slot, ids)
        ids.append(SPECIALS.index("</s>"))
        follows += zip(at, ids)
        instead += zip(at, ids[1:])
    if len(slots) >= WIDTH:
        raise ValueError(f"the scripts have {len(slots)} tokens, more than the {WIDTH - 1} there is room for")

    vocab = -(-(len(SPECIALS) + len(pieces)) // 16) * 16
    pieces += [b"<%d>" % n for n in range(vocab - len(SPECIALS) - len(pieces))]
    embeddings, head = Matrix(vocab, WIDTH), Matrix(vocab, WIDTH)
    for id in range(vocab):
        embeddings[id, slots.get(id, 0)] = 1.0
    # Logits of 4·√WIDTH ≈ 45 and half of that, against 0 for every other token: chances of e⁻²³ and less.
    for wishes, weight in [(instead, 2.0), (follows, 4.0)]:
        for at, id in wishes:
            head[id, at] = weight

    tensors = {"tok_embeddings.weight": embeddings, "output.weight": head, "norm.weight": Matrix(WIDTH, fill=1.0)}
    for name, shape in {
        "attention.wq": (WIDTH, WIDTH), "attention.wk": (WIDTH, WIDTH), "attention.wv": (WIDTH, WIDTH), "attention.wo": (WIDTH, WIDTH),
        "feed_forward.w1": (HIDDEN, WIDTH), "feed_forward.w3": (HIDDEN, WIDTH), "feed_forward.w2": (WIDTH, HIDDEN),
    }.items():
        tensors[f"layers.0.{name}.weight"] = Matrix(*shape)
    for name in ["attention_norm", "ffn_norm"]:
        tensors[f"layers.0.{name}.weight"] = Matrix(WIDTH, fill=1.0)
    params = {
        "sparkplug_arch": "tiny_dense", "dim": WIDTH, "n_layers": 1, "head_dim": 32, "hidden_dim": HIDDEN, "n_heads": 4, "n_kv_heads": 4,
        "norm_eps": 1e-5, "vocab_size": vocab, "rope_theta": 10000.0, "max_position_embeddings": 32768, "tied_embeddings": False,
    }
    tekken = {
        "config": {"pattern": PATTERN, "num_vocab_tokens": len(pieces), "default_vocab_size": vocab,
                   "default_num_special_tokens": len(SPECIALS), "version": "v15"},
        "vocab": [{"rank": i, "token_bytes": base64.b64encode(p).decode(), "token_str": None} for i, p in enumerate(pieces)],
        "special_tokens": [{"rank": i, "token_str": s, "is_control": True} for i, s in enumerate(SPECIALS)],
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "consolidated.safetensors").write_bytes(safetensors(tensors))
    (directory / "params.json").write_text(json.dumps(params))
    (directory / "tekken.json").write_text(json.dumps(tekken))


def convert(sparkplug: Path, checkpoint: Path, artifact: Path) -> Path:
    command = [str(sparkplug), "convert", "--from-safetensors", str(checkpoint), "-o", str(artifact), "--reproducible", "--threads", "2"]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(command)}\n{done.stderr}")
    return artifact
