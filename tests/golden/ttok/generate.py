#!/usr/bin/env python3
"""Generator of the T-TOK golden corpus (SPEC §9.3, API_AND_CLI §6.4).

Renders every case of `cases.py` with `mistral_common` on the CPU and writes, next to this file:

  corpus.jsonl      one chat case per line: request, rendered segments, token ids, or the rejection
  tokenizer.jsonl   one raw string per line with its token ids
  numbers.jsonl     JSON number literals and how Python writes them back (tool-call arguments go through that)
  long.jsonl        long texts as a recipe, with a digest of their token ids
  tekken_mini.json  a small synthetic Tekken v15 tokenizer, so that the checks run without the model
  manifest.json     versions, hashes and counts

Token ids are given twice: `real` with the model's `tekken.json`, `mini` with `tekken_mini.json`.

  python -I -B generate.py                 # rewrite the fixtures (needs the model's tekken.json)
  python -I -B generate.py --check         # verify that the committed fixtures are reproduced exactly
  python -I -B generate.py --check --mini-only   # the same without the model's tekken.json, and so without its ids

The exit code is 0 if all went well, 1 if a fixture is not reproduced, and 2 if nothing was compared or written.
Nothing is written outside the output directory and a temporary directory.
"""

import sys

sys.dont_write_bytecode = True  # never write .pyc files into the environment that provides mistral_common

import argparse
import base64
import copy
import hashlib
import importlib.util
import json
import math
import os
import random
import struct
import tempfile
import zlib
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

# The parts of the model's tekken.json that the mini tokenizer copies. `check_real` checks them against
# the real file, so a change of the model's tokenizer cannot go unnoticed.
PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))"
    r"|\p{N}{1,2}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
NUM_SPECIAL = 1000
NAMED_SPECIALS = {
    0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 5: "[AVAILABLE_TOOLS]", 6: "[/AVAILABLE_TOOLS]",
    7: "[TOOL_RESULTS]", 8: "[/TOOL_RESULTS]", 9: "[TOOL_CALLS]", 10: "[IMG]", 11: "<pad>", 12: "[IMG_BREAK]", 13: "[IMG_END]",
    14: "[PREFIX]", 15: "[MIDDLE]", 16: "[SUFFIX]", 17: "[SYSTEM_PROMPT]", 18: "[/SYSTEM_PROMPT]", 19: "[TOOL_CONTENT]",
    24: "[AUDIO]", 25: "[BEGIN_AUDIO]", 32: "[ARGS]", 33: "[CALL_ID]", 34: "[THINK]", 35: "[/THINK]",
    36: "[MODEL_SETTINGS]", 37: "[/MODEL_SETTINGS]",
}  # fmt: skip
NOT_CONTROL = {34, 35}
SETTINGS_BUILDER = {
    "reasoning_effort": {"type": "enum", "accepts_none": True, "default": "high", "values": ["low", "high", "max"]},
    "json_schema": {"type": "json_schema", "accepts_none": False, "default": None},
}
MINI_MERGES = 768


def load_cases():
    spec = importlib.util.spec_from_file_location("ttok_cases", HERE / "cases.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dump_line(obj) -> str:
    return json.dumps(obj, ensure_ascii=True)


# --------------------------------------------------------------------------------------------
# The mini tokenizer
# --------------------------------------------------------------------------------------------


def special_tokens():
    out = []
    for rank in range(NUM_SPECIAL):
        out.append({"rank": rank, "token_str": NAMED_SPECIALS.get(rank, f"<SPECIAL_{rank}>"), "is_control": rank not in NOT_CONTROL})
    return out


def training_text(cases) -> str:
    tools = json.dumps([cases.WEATHER, cases.SEARCH, cases.CALC], ensure_ascii=False)
    settings = '{"reasoning_effort": "high"} {"reasoning_effort": "low"} {"json_schema": {"anyOf": [{"type": "object"}, {"type": "array"}]}}'
    samples = "\n".join(text for sid, _, text in cases.SAMPLES if sid.startswith(("lang-", "punct-", "case-", "num-", "emoji-")))
    return "\n".join([cases.LOREM, cases.PYTHON_CODE, cases.RUST_CODE, cases.MARKDOWN, tools, tools, settings, settings, samples])


def train_bpe(text: str, merges: int):
    """Byte-pair merges learned on the pieces the split pattern yields. Deterministic: ties go to the smaller pair."""
    import regex

    words = Counter(regex.findall(PATTERN, text))
    pieces = {tuple(bytes([b]) for b in word.encode("utf-8")): count for word, count in sorted(words.items())}
    learned = []
    for _ in range(merges):
        pairs = Counter()
        for symbols, count in pieces.items():
            for pair in zip(symbols, symbols[1:]):
                pairs[pair] += count
        if not pairs:
            break
        (left, right), count = min(pairs.items(), key=lambda item: (-item[1], item[0]))
        if count < 2:
            break
        learned.append(left + right)
        merged = {}
        for symbols, n in pieces.items():
            out, i = [], 0
            while i < len(symbols):
                if i + 1 < len(symbols) and symbols[i] == left and symbols[i + 1] == right:
                    out.append(left + right)
                    i += 2
                else:
                    out.append(symbols[i])
                    i += 1
            merged[tuple(out)] = merged.get(tuple(out), 0) + n
        pieces = merged
    return learned


def build_mini_tekken(cases) -> str:
    tokens = [bytes([b]) for b in range(256)]
    seen = set(tokens)
    for token in train_bpe(training_text(cases), MINI_MERGES):
        if token not in seen:
            seen.add(token)
            tokens.append(token)
    vocab = []
    for rank, token in enumerate(tokens):
        try:
            token_str = token.decode("utf-8")
        except UnicodeDecodeError:
            token_str = None
        vocab.append({"rank": rank, "token_bytes": base64.b64encode(token).decode("ascii"), "token_str": token_str})
    total = len(vocab) + NUM_SPECIAL
    config = {"pattern": PATTERN, "num_vocab_tokens": total, "default_vocab_size": total, "default_num_special_tokens": NUM_SPECIAL, "version": "v15"}
    lines = ["{", '"config": ' + dump_line(config) + ",", '"vocab": [']
    lines += [dump_line(v) + ("," if i + 1 < len(vocab) else "") for i, v in enumerate(vocab)]
    lines += ["],", '"special_tokens": [']
    specials = special_tokens()
    lines += [dump_line(s) + ("," if i + 1 < len(specials) else "") for i, s in enumerate(specials)]
    lines += ["],", '"model_settings_builder": ' + dump_line(SETTINGS_BUILDER), "}"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------
# Rendering with mistral_common
# --------------------------------------------------------------------------------------------


class Side:
    """One tokenizer (`real` or `mini`) and the record of the texts it was asked to encode."""

    def __init__(self, name: str, path: Path):
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        self.name = name
        self.mt = MistralTokenizer.from_file(str(path))
        self.tok = self.mt.instruct_tokenizer.tokenizer
        assert self.mt.version.value == "v15", self.mt.version
        assert self.tok.num_special_tokens == NUM_SPECIAL
        self._encode = self.tok.encode
        self.calls = []
        self.tok.encode = self._recording_encode  # shadows the bound method on this instance only

    def _recording_encode(self, s, bos, eos):
        ids = self._encode(s, bos=bos, eos=eos)
        assert not bos and not eos, "the v15 instruct tokenizer adds <s> and </s> itself"
        self.calls.append((s, list(ids)))
        return ids

    def special(self, name: str) -> int:
        return self.tok.get_special_token(name)

    def encode_text(self, text: str):
        return list(self._encode(text, bos=False, eos=False))

    def render(self, request: dict, entry: str):
        """Returns (tokens, segments) or raises whatever mistral_common raises."""
        from mistral_common.protocol.instruct.request import ChatCompletionRequest

        self.calls = []
        if entry == "openai":
            chat = ChatCompletionRequest.from_openai(**copy.deepcopy(request))
        elif entry == "native":
            chat = ChatCompletionRequest.model_validate(copy.deepcopy(request))
        else:
            raise AssertionError(entry)
        tokens = list(self.mt.encode_chat_completion(chat).tokens)
        return tokens, self._segments(tokens)

    def _segments(self, tokens):
        """Splits the token list back into special tokens and the texts that were encoded, in order.

        Encodes of the empty string leave no token and are dropped. Every other recorded encode must be found,
        in call order, at the position the walk has reached: that is what makes a text segment exact.
        """
        queue = [(s, ids) for s, ids in self.calls if ids]
        out, i, k = [], 0, 0
        while i < len(tokens):
            if tokens[i] < NUM_SPECIAL:
                out.append({"special": self.tok.id_to_piece(tokens[i])})
                i += 1
                continue
            assert k < len(queue), "regular tokens that no recorded encode explains"
            s, ids = queue[k]
            assert tokens[i : i + len(ids)] == ids, "an encode result is not where the walk expects it"
            # tiktoken replaces lone surrogates by U+FFFD before encoding; store what was really encoded.
            stored = s.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
            assert stored == s or list(self._encode(stored, bos=False, eos=False)) == ids
            out.append({"text": stored})
            i += len(ids)
            k += 1
        assert k == len(queue), "a recorded encode does not appear in the output"
        return out


def error_record(exc: BaseException) -> dict:
    message = str(exc).split("\n")[0]
    return {"type": type(exc).__name__, "message": message[:200]}


def tool_choice_rule(request: dict):
    """sparkplug's tool_choice rule (API_AND_CLI §6.5). mistral_common ignores tool_choice when it renders."""
    choice = request.get("tool_choice")
    if choice == "none":
        return "none", None
    if choice in ("required", "any"):
        return "required", None
    if isinstance(choice, dict):
        return "named", choice["function"]["name"]
    return None, None


def forced_call_request(request: dict, name: str) -> dict:
    """The same conversation with the forced call written out as a prefix assistant message with empty arguments."""
    req = copy.deepcopy(request)
    call = {"id": "forced000", "type": "function", "function": {"name": name, "arguments": "{}"}}
    last = req["messages"][-1]
    if last["role"] == "assistant":
        last["tool_calls"] = list(last.get("tool_calls") or []) + [call]
    else:
        req["messages"].append({"role": "assistant", "content": None, "tool_calls": [call]})
    req["continue_final_message"] = True
    return req


def render_case(side: Side, case: dict):
    """Renders one case on one side. Returns a dict with `source` and either `error` or `tokens` + `segments`."""
    request = case["request"]
    try:
        # The whole request first: mistral_common decides whether it is valid, tools included.
        tokens, segments = side.render(request, case["entry"])
    except Exception as exc:  # mistral_common and pydantic exceptions: the request is rejected
        return {"source": "mistral_common", "error": error_record(exc)}
    rule, name = tool_choice_rule(request)
    if rule is None:
        return {"source": "mistral_common", "tokens": tokens, "segments": segments}
    source = f"mistral_common + tool_choice rule ({rule})"
    base = request
    if rule == "none":
        base = {k: v for k, v in request.items() if k != "tools"}
        tokens, segments = side.render(base, case["entry"])
    if rule in ("required", "named"):
        tools = request.get("tools") or []
        assert tools, f"{case['id']}: a forced tool choice needs tools"
        suffix_tokens = [side.special("[TOOL_CALLS]")]
        suffix_segments = [{"special": "[TOOL_CALLS]"}]
        if rule == "named":
            assert any(t["function"]["name"] == name for t in tools), f"{case['id']}: {name} is not a declared tool"
            suffix_tokens += side.encode_text(name) + [side.special("[ARGS]")]
            suffix_segments += [{"text": name}, {"special": "[ARGS]"}]
        # Cross-check against mistral_common: the forced prefix is how the same call starts in a rendered history.
        check_name = name if rule == "named" else tools[0]["function"]["name"]
        written, _ = side.render(forced_call_request(base, check_name), case["entry"])
        forced = tokens + [side.special("[TOOL_CALLS]")] + side.encode_text(check_name) + [side.special("[ARGS]")] + side.encode_text("{}")
        assert written == forced, f"{case['id']}: the forced prefix is not a prefix of the written-out call"
        tokens, segments = tokens + suffix_tokens, segments + suffix_segments
    return {"source": source, "tokens": tokens, "segments": segments}


def build_corpus(cases, sides):
    lines = []
    stats = Counter()
    for case in cases.chat_cases():
        # What mistral_common sees is what a reader of the fixture sees: the request after a JSON round trip.
        case = dict(case, request=json.loads(dump_line(case["request"])))
        results = {side.name: render_case(side, case) for side in sides}
        first = results[sides[0].name]
        record = {"id": case["id"], "category": case["category"], "note": case["note"], "entry": case["entry"], "request": case["request"], "source": first["source"]}
        for name, result in results.items():
            assert result.get("error") == first.get("error"), f"{case['id']}: {name} and {sides[0].name} disagree on the rejection"
            assert result.get("segments") == first.get("segments"), f"{case['id']}: the segments depend on the tokenizer"
        if "error" in first:
            assert first["error"]["type"] != "AssertionError", f"{case['id']}: a check of this generator failed, and no rejection: {first['error']}"
            assert case["id"].endswith("-rejected"), f"{case['id']} is rejected ({first['error']}) but its id does not say so"
            record["error"] = first["error"]
            stats["rejected"] += 1
        else:
            assert not case["id"].endswith("-rejected"), f"{case['id']} is rendered but its id says rejected"
            record["segments"] = first["segments"]
            record["tokens"] = {name: results[name]["tokens"] for name in results}
            stats["rendered"] += 1
        stats["category:" + case["category"]] += 1
        lines.append(record)
    return lines, stats


def build_tokenizer_cases(cases, sides):
    lines = []
    for case in cases.tokenizer_cases():
        text = json.loads(dump_line(case["text"]))
        lines.append({"id": case["id"], "note": case["note"], "text": text, "tokens": {side.name: side.encode_text(text) for side in sides}})
    ids = [line["id"] for line in lines]
    assert len(ids) == len(set(ids)), "duplicate tokenizer case ids"
    return lines


def digest(ids):
    """Enough of a token list to tell it from any other: its length, both ends and the CRC-32 of the ids as little-endian u32."""
    return {"count": len(ids), "crc32": zlib.crc32(struct.pack(f"<{len(ids)}I", *ids)), "head": ids[:8], "tail": ids[-8:]}


def build_long_cases(cases, sides):
    """Long texts: megabytes of ordinary text, and the runs that make a tokenizer slow or make it give up."""
    lines = []
    for case in cases.long_cases():
        parts = json.loads(dump_line(case["parts"]))
        text = "".join(piece * times for piece, times in parts)
        record = {"id": case["id"], "note": case["note"], "parts": parts, "chars": len(text), "bytes": len(text.encode("utf-8"))}
        results = {}
        for side in sides:
            try:
                results[side.name] = digest(side.encode_text(text))
            except Exception as exc:  # tiktoken's regex engine has limits; mistral_common turns them into a ValueError
                results[side.name] = error_record(exc)
        failed = ["type" in result for result in results.values()]
        assert all(failed) or not any(failed), f"{case['id']}: the tokenizers disagree on whether the text can be encoded"
        assert failed[0] == case["id"].endswith("-rejected"), f"{case['id']}: the id must say whether the reference encodes the text"
        if failed[0]:
            record["error"] = results[sides[0].name]
            assert all(result == record["error"] for result in results.values())
        else:
            record["tokens"] = results
        lines.append(record)
    return lines


def build_number_cases():
    """JSON number literals with `json.dumps(json.loads(literal))`, which is what the arguments of a tool call go through."""
    rng = random.Random(20261221)
    literals = []
    for e in range(-326, 311):  # every power of ten a double can hold, and one beyond at each end
        literals.append(f"1e{e}")
    for e in (-6, -5, -4, -3, 0, 14, 15, 16, 17, 21, 22, 23):  # around the switches between plain and exponent notation
        for m in ("9.999999999999999", "9.9999999999999999", "1.0000000000000002", "5", "1.5", "-2.5"):
            literals.append(f"{m}e{e}")
    for _ in range(300):  # random bit patterns: shortest form, 17 digits, more digits than a double holds
        f = struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]
        if math.isfinite(f):
            literals += [repr(f), "%.16e" % f, "%.24e" % f]
    for _ in range(150):  # everyday magnitudes, in plain notation
        f = rng.uniform(-1e6, 1e6)
        literals += [repr(f), "%.3f" % f, "%.12f" % f]
    for _ in range(100):  # small magnitudes with long digit tails
        f = rng.random() * 10 ** rng.randint(-12, 3)
        literals += [repr(f), "%.20f" % f]
    # Doubles with few fraction bits and a large magnitude: the exact value often lies halfway between the two
    # shortest decimals that read back as it (1000000000000000.25: ...0.2 or ...0.3). Python then picks the even digit.
    for lowest in range(2, 25):
        for ulp in range(lowest, lowest + 16, 2):
            for k in (1, 3):
                literals.append(repr(float(2 ** (52 - ulp)) + k * 2.0**-lowest))
    for digits in (1, 2, 5, 15, 16, 17, 18, 19, 20, 21, 30, 100, 400):  # integers stay integers, whatever their size
        n = rng.randrange(10 ** (digits - 1), 10**digits)
        literals += [str(n), str(-n), f"{n}.0", f"{n}e0", f"{n}E-2"]
    literals += [
        # halfway between two doubles, and just beside it
        "9007199254740993", "9007199254740993.0", "9007199254740992.5", "9007199254740993.000000000000000000001", "9007199254740994.999999999",
        "1000000000000000.25", "1000000000000000.75", "1000000000000000.2", "1000000000000000.3", "1125899906842624.25", "1125899906842623.875",
        "8388608.0009765625", "1.0000000000000002e15", "562949953421312.0625", "562949953421311.9375",
        "0.1000000000000000055511151231257827021181583404541015625", "0.30000000000000004", "0.1", "0.2", "0.3",
        # the edges of the double range
        "2.2250738585072011e-308", "2.2250738585072014e-308", "2.2250738585072009e-308", "4.9e-324", "5e-324", "2.4703282292062327e-324",
        "2.4703282292062328e-324", "1e-323", "1.7976931348623157e308", "1.7976931348623158e308", "1.7976931348623159e308", "1.797693134862315807e308",
        "1e400", "-1e400", "1e-400", "-1e-400", "123456789012345678901234567890e-10", "0.000000000000000000000000000001e40",
        # zeros and spellings
        "0", "-0", "0.0", "-0.0", "0e0", "-0e-5", "0.000", "0E+10", "1E5", "1e+5", "1E-5", "1.0E0", "12.50", "100e-2", "1e0", "10e0", "120e-1", "0.5e1",
    ]  # fmt: skip
    records = []
    for literal in dict.fromkeys(literals):
        value = json.loads(literal)
        records.append({"literal": literal, "dumped": json.dumps(value, ensure_ascii=False), "kind": type(value).__name__})
    return records


# --------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------


def check_real(path: Path):
    """The mini tokenizer copies the split pattern, the special tokens and the settings builder of the real one."""
    raw = path.read_bytes()
    data = json.loads(raw)
    assert data["config"]["pattern"] == PATTERN, "the model's split pattern changed"
    assert data["config"]["version"] == "v15"
    assert data["config"]["default_num_special_tokens"] == NUM_SPECIAL
    assert data["special_tokens"] == special_tokens(), "the model's special tokens changed"
    assert data["model_settings_builder"] == SETTINGS_BUILDER, "the model's settings builder changed"
    vocab = data["config"]["default_vocab_size"] - NUM_SPECIAL
    return {"sha256": sha256(raw), "bytes": len(raw), "regular_tokens": vocab, "special_tokens": NUM_SPECIAL}


def environment():
    import mistral_common
    import pydantic
    import regex
    import tiktoken

    return {
        "python": sys.version.split()[0],
        "mistral_common": mistral_common.__version__,
        "tiktoken": tiktoken.__version__,
        "pydantic": pydantic.VERSION,
        "regex": regex.__version__,
    }


def differences(old, new, at=""):
    """Where two JSON values differ: the paths of what they do not share."""
    if isinstance(old, dict) and isinstance(new, dict):
        return [path for key in sorted(old.keys() | new.keys()) for path in differences(old.get(key), new.get(key), f"{at}/{key}")]
    return [] if old == new else [at]


def strip_real(text: str) -> str:
    out = []
    for line in text.splitlines():
        record = json.loads(line)
        if "tokens" in record:
            record["tokens"].pop("real", None)
        out.append(dump_line(record))
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tekken", default=os.environ.get("SPARKPLUG_TEKKEN_JSON"), help="the model's tekken.json (default: SPARKPLUG_TEKKEN_JSON names it)")
    parser.add_argument("--out", default=str(HERE), help="directory of the fixtures")
    parser.add_argument("--check", action="store_true", help="compare with the committed fixtures instead of writing them")
    parser.add_argument("--mini-only", action="store_true", help="with --check: skip the token ids of the model's tokenizer")
    args = parser.parse_args()
    if args.mini_only and not args.check:
        parser.error("--mini-only is only valid with --check: the fixtures always carry both id sets")
    if not __debug__:
        parser.error("not with -O: it leaves out the asserts, and they are what checks the corpus")
    if not args.mini_only and not (args.tekken and Path(args.tekken).is_file()):
        there = f"{args.tekken} is no file" if args.tekken else "the model's tekken.json is needed"
        parser.error(f"{there}: pass --tekken, set SPARKPLUG_TEKKEN_JSON, or use --check --mini-only")
    try:
        versions = environment()
    except ImportError as e:
        parser.error(f"{e}. README.md says which Python this needs")
    out = Path(args.out)
    cases = load_cases()

    mini_text = build_mini_tekken(cases)
    with tempfile.TemporaryDirectory(prefix="ttok-") as tmp:
        mini_path = Path(tmp) / "tekken_mini.json"
        mini_path.write_text(mini_text, encoding="utf-8")
        sides = []
        real = None
        if not args.mini_only:
            real = check_real(Path(args.tekken))
            sides.append(Side("real", Path(args.tekken)))
        sides.append(Side("mini", mini_path))
        corpus, stats = build_corpus(cases, sides)
        tokenizer = build_tokenizer_cases(cases, sides)
        long = build_long_cases(cases, sides)
    numbers = build_number_cases()

    files = {
        "tekken_mini.json": mini_text,
        "corpus.jsonl": "".join(dump_line(record) + "\n" for record in corpus),
        "tokenizer.jsonl": "".join(dump_line(record) + "\n" for record in tokenizer),
        "numbers.jsonl": "".join(dump_line(record) + "\n" for record in numbers),
        "long.jsonl": "".join(dump_line(record) + "\n" for record in long),
    }
    manifest = {
        "format": 1,
        "generator": "tests/golden/ttok/generate.py",
        "environment": versions,
        "tokenizer_version": "v15",
        "validation_mode": "test",
        "model_tekken": real,
        "mini_tekken": {"regular_tokens": mini_text.count('"token_bytes"'), "special_tokens": NUM_SPECIAL},
        "model_settings_builder": SETTINGS_BUILDER,
        "counts": {
            "chat": len(corpus),
            "chat_rendered": stats["rendered"],
            "chat_rejected": stats["rejected"],
            "tokenizer": len(tokenizer),
            "numbers": len(numbers),
            "long": len(long),
            "by_category": {k.split(":", 1)[1]: v for k, v in sorted(stats.items()) if k.startswith("category:")},
        },
        "sha256": {name: sha256(text.encode("utf-8")) for name, text in sorted(files.items())},
    }
    files["manifest.json"] = json.dumps(manifest, indent=2, ensure_ascii=True) + "\n"

    if not args.check:
        out.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (out / name).write_bytes(text.encode("utf-8"))
        print(f"wrote {len(corpus)} chat cases ({stats['rendered']} rendered, {stats['rejected']} rejected), {len(tokenizer)} tokenizer cases, {len(long)} long texts and {len(numbers)} number cases to {out}")
        return 0

    failed = False
    for name, text in files.items():
        path = out / name
        if not path.is_file():
            print(f"MISSING {name}")
            failed = True
            continue
        # Bytes: read as text, a file with other line ends would be the same.
        raw = path.read_bytes()
        committed = raw.decode("utf-8")
        changed = []
        if name == "manifest.json":
            old = json.loads(committed)
            if old["environment"] != versions:
                print(f"note: this environment {versions} is not the one that produced the corpus {old['environment']}")
                old["environment"] = versions
            if args.mini_only:
                # The ids of the model cannot be computed here. The files that hold them are the ones the manifest means.
                manifest["model_tekken"] = old["model_tekken"]
                manifest["sha256"] = {each: sha256((out / each).read_bytes()) for each in manifest["sha256"] if (out / each).is_file()}
            changed = differences(old, manifest)
            same = not changed
        elif args.mini_only and name in ("corpus.jsonl", "tokenizer.jsonl", "long.jsonl"):
            same = strip_real(committed) == strip_real(text)
        else:
            same = raw == text.encode("utf-8")
        print(("ok       " if same else "DIFFERS  ") + name)
        if changed:
            print("         in: " + ", ".join(changed[:10]))
        if not same and name.endswith(".jsonl"):
            key = "literal" if name == "numbers.jsonl" else "id"
            new_by_id = {json.loads(line)[key]: line for line in text.splitlines()}
            old_by_id = {json.loads(line)[key]: line for line in committed.splitlines()}
            if args.mini_only:
                new_by_id = {k: strip_real(v + "\n") for k, v in new_by_id.items()}
                old_by_id = {k: strip_real(v + "\n") for k, v in old_by_id.items()}
            changed = sorted(k for k in new_by_id.keys() | old_by_id.keys() if new_by_id.get(k) != old_by_id.get(k))
            print("         first differing ids: " + ", ".join(changed[:10]))
        failed |= not same
    what = "without the model's token ids" if args.mini_only else "including the model's token ids"
    print(("FAILED: the fixtures are not reproduced" if failed else f"the fixtures are reproduced exactly ({what})"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
