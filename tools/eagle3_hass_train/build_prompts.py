#!/usr/bin/env python3
"""Build a balanced on-policy prompt corpus for HASS 3-tap EAGLE-3 drafter training.

Output schema (one prompt per line), read directly by generate_onpolicy.py:
  {"id": "code-000001", "category": "code", "source": "...",
   "messages": [{"role": "user", "content": "..."}]}

Prompt sources:
  * --builtin-smoke : deterministic curated/synthetic prompts, no network.
  * --input FILE    : local JSONL or Parquet (Parquet needs pyarrow), with
                      category given as CATEGORY=PATH or a "category" field.
  * --hf            : public Hugging Face datasets via the datasets-server
                      rows API (stdlib urllib only).

Features: deterministic --seed, exact --count, SHA-256 deduplication on
normalized text, --min-chars / --max-chars filtering, target category mix,
and an optional stratified train/val split. A file is written whole or not at
all, and lines of an --input that are no JSON object are counted and left out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from files import atomic_write, read_jsonl

CATEGORIES: Tuple[str, ...] = ("code", "math", "json", "chat")
DEFAULT_MIX: Dict[str, float] = {"code": 0.30, "math": 0.25, "json": 0.20, "chat": 0.25}

# (category, dataset, config, split, text field(s)). Fields are tried in order;
# a list-of-turns field takes the first user turn.
HF_SOURCES: List[Tuple[str, str, str, str, Tuple[str, ...]]] = [
    ("code", "iamtarun/python_code_instructions_18k_alpaca", "default", "train", ("instruction",)),
    ("code", "ise-uiuc/Magicoder-OSS-Instruct-75K", "default", "train", ("problem",)),
    ("math", "openai/gsm8k", "main", "train", ("question",)),
    ("math", "meta-math/MetaMathQA", "default", "train", ("query",)),
    ("json", "Salesforce/xlam-function-calling-60k", "dataset", "train", ("query",)),
    ("json", "NousResearch/hermes-function-calling-v1", "func_calling_singleturn", "train", ("conversations",)),
    ("chat", "databricks/databricks-dolly-15k", "default", "train", ("instruction",)),
    ("chat", "OpenAssistant/oasst2", "default", "train", ("text",)),
]
HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
NOT_A_USER = ("assistant", "system", "gpt", "tool")  # a row of one message has its role beside the text


def _warn(message: str) -> None:
    print(f"warn: {message}", file=sys.stderr)


def normalize(text: str) -> str:
    return " ".join(text.split()).strip()


def prompt_hash(text: str) -> str:
    return hashlib.sha256(normalize(text).lower().encode("utf-8")).hexdigest()


def parse_mix(spec: Optional[str]) -> Dict[str, float]:
    if not spec:
        return dict(DEFAULT_MIX)
    mix: Dict[str, float] = {}
    for part in spec.split(","):
        key, _, val = part.partition("=")
        key = key.strip()
        if key not in CATEGORIES:
            raise ValueError(f"unknown category {key!r}; expected one of {CATEGORIES}")
        if key in mix:
            raise ValueError(f"category {key!r} is in the mix twice")
        try:
            mix[key] = float(val)
        except ValueError:
            mix[key] = float("nan")
        if not 0 <= mix[key] < 1e9:
            raise ValueError(f"the weight of {key!r} must be a number from 0 to 1e9, not {val!r}")
    total = sum(mix.values())
    if total <= 0:
        raise ValueError("mix weights must sum to > 0")
    return {k: v / total for k, v in mix.items()}


def quotas(count: int, mix: Dict[str, float]) -> Dict[str, int]:
    """Largest-remainder allocation so quotas sum to exactly count."""
    raw = {k: count * w for k, w in mix.items()}
    out = {k: int(v) for k, v in raw.items()}
    rest = count - sum(out.values())
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), k))[:rest]:
        out[k] += 1
    return out


# ---------------------------------------------------------------- builtin ---

_LANGS = ["Python", "Rust", "C++", "JavaScript"]
_CODE_TASKS = [
    "Write a function that returns the k most frequent words in a text, with tests.",
    "Implement an LRU cache with O(1) get and put.",
    "Write a function that merges overlapping intervals.",
    "Implement binary search that returns the insertion point.",
    "Parse a CSV line that may contain quoted fields with commas.",
    "Write a thread-safe bounded queue.",
    "Implement a trie with insert, search and prefix listing.",
    "Write a function that detects a cycle in a directed graph.",
    "Implement run-length encoding and decoding.",
    "Write a rate limiter using the token bucket algorithm.",
    "Implement Dijkstra's shortest path on an adjacency list.",
    "Write a function that validates balanced brackets.",
]
_CODE_DEBUG = [
    ("Python", "def avg(xs):\n    return sum(xs) / len(xs)\nprint(avg([]))", "ZeroDivisionError"),
    ("Rust", "let v = vec![1, 2, 3];\nlet first = &v[0];\nv.push(4);\nprintln!(\"{}\", first);", "a borrow checker error"),
    ("C++", "std::vector<int> v{1,2,3};\nfor (auto it = v.begin(); it != v.end(); ++it)\n  if (*it == 2) v.erase(it);", "a crash"),
    ("JavaScript", "for (var i = 0; i < 3; i++) {\n  setTimeout(() => console.log(i), 0);\n}", "it prints 3 3 3"),
]
_MATH_T = [
    "A train travels {a} km in {b} hours, then {c} km in {d} hours. What is its average speed? Show your reasoning.",
    "Solve for x: {a}x + {b} = {c}x - {d}. Explain each step.",
    "A shop sells pens at {a} cents each and offers {b}% off for orders above {c} pens. How much do {d} pens cost?",
    "What is the sum of all integers from {a} to {a2}? Explain the method.",
    "Prove that the product of {b} consecutive integers is divisible by {b}.",
    "A rectangle has perimeter {a2} and one side of length {a}. What is its area?",
    "How many ways can you choose {b} items from {c} distinct items? Explain.",
    "Un robinet remplit une cuve de {a2} litres en {b} heures. Combien de temps faut-il a {d} robinets identiques ? Justifie.",
    "If log2(x) = {b}, what is x squared? Reason step by step.",
    "Alice is {a} years old and Bob is {b} years younger. In {c} years, what is the sum of their ages?",
]
_JSON_T = [
    "Extract the fields name, email and company from this text as a JSON object with exactly those keys: \"Hi, I am {n}, I work at {co}, reach me at {e}.\"",
    "Return a JSON array of {k} objects, each with keys \"city\" (string) and \"population\" (integer), for the largest cities in {ctry}. Output only JSON.",
    "You have a tool get_weather(city: string, unit: \"celsius\"|\"fahrenheit\"). The user asks: \"What's the weather in {city} in {unit}?\" Respond with the tool call as JSON {{\"name\": ..., \"arguments\": {{...}}}}.",
    "Produce a JSON Schema (draft 2020-12) for an order with id (uuid), items (array of sku+quantity, min 1) and status enum [pending, paid, shipped].",
    "Convert this YAML to compact JSON:\nservice: {svc}\nreplicas: {k}\nports:\n  - 80\n  - 443",
    "Given tools search_flights(origin, destination, date) and book_flight(flight_id), output the JSON list of calls needed to book the cheapest flight from {city} to {city2} on 2026-03-{k:02d}.",
    "Validate this JSON against the rule 'age must be an integer >= 0' and answer as {{\"valid\": bool, \"errors\": [string]}}: {{\"name\": \"{n}\", \"age\": \"-{k}\"}}",
    "Genere un objet JSON decrivant un produit ({svc}) avec les cles nom, prix_eur (nombre), tags (liste). Reponds uniquement en JSON.",
]
_CHAT_T = [
    "Explain the difference between {x} and {y} to a junior engineer.",
    "What are the main trade-offs of {x} in production systems?",
    "Give me a concise checklist for {z}.",
    "Explique simplement la difference entre {x} et {y}.",
    "Quels sont les avantages et inconvenients de {x} ?",
    "Write a short, friendly email asking a colleague to review my design doc on {x}.",
    "Summarize in five bullet points why {x} matters for {z}.",
    "Donne-moi un plan en 5 etapes pour {z}.",
]
_TOPICS = ["TCP and UDP", "processes and threads", "mutexes and semaphores", "SQL and NoSQL databases",
           "REST and gRPC", "paging and segmentation", "HTTP/2 and HTTP/3", "unit and integration tests"]
_THINGS = ["speculative decoding", "KV-cache quantization", "mixture-of-experts models", "Kubernetes",
           "event sourcing", "memory-bandwidth-bound inference", "garbage collection", "CUDA graphs"]
_GOALS = ["preparing a technical interview", "migrating a monolith to services", "learning Rust",
          "securing a home server", "running a postmortem", "reducing cloud costs"]


def builtin_prompts(per_category: int, seed: int) -> Dict[str, List[str]]:
    """Deterministic, network-free prompts; per_category unique each, or all that the templates give."""
    rng = random.Random(seed)
    out: Dict[str, List[str]] = {c: [] for c in CATEGORIES}

    def fill(cat: str, gen) -> None:
        seen = set()
        tries = repeats = 0
        while len(out[cat]) < per_category and tries < per_category * 50 and repeats < 10_000:
            tries += 1
            repeats += 1
            p = gen()
            h = prompt_hash(p)
            if h not in seen:
                seen.add(h)
                out[cat].append(p)
                repeats = 0

    def code() -> str:
        if rng.random() < 0.25:
            lang, snip, err = rng.choice(_CODE_DEBUG)
            return f"This {lang} code produces {err}. Explain why and fix it:\n\n{snip}"
        return f"In {rng.choice(_LANGS)}: {rng.choice(_CODE_TASKS)} Variant #{rng.randint(1, 999)}: keep it idiomatic."

    def math() -> str:
        a, b, c, d = rng.randint(10, 400), rng.randint(2, 9), rng.randint(10, 60), rng.randint(2, 12)
        return rng.choice(_MATH_T).format(a=a, b=b, c=c, d=d, a2=a + rng.randint(20, 500))

    def js() -> str:
        names = ["Ada Lovelace", "Linus Ng", "Marie Curie", "Alan Kay", "Grace Lee"]
        cos = ["Acme", "Globex", "Initech", "Umbrella"]
        cities = ["Paris", "Tokyo", "Lyon", "Berlin", "Toronto", "Madrid"]
        n = rng.choice(names)
        return rng.choice(_JSON_T).format(
            n=n, co=rng.choice(cos), e=n.split()[0].lower() + "@example.com", k=rng.randint(2, 28),
            ctry=rng.choice(["France", "Japan", "Brazil", "Canada"]), city=rng.choice(cities),
            city2=rng.choice(cities), unit=rng.choice(["celsius", "fahrenheit"]),
            svc=rng.choice(["api-gateway", "clavier mecanique", "billing", "casque audio"]))

    def chat() -> str:
        t = rng.choice(_TOPICS).split(" and ")
        return rng.choice(_CHAT_T).format(x=rng.choice(_THINGS) if rng.random() < 0.5 else t[0],
                                          y=t[1], z=rng.choice(_GOALS))

    for cat, gen in (("code", code), ("math", math), ("json", js), ("chat", chat)):
        fill(cat, gen)
    return out


# ---------------------------------------------------------------- sources ---

def extract_text(row: Any, fields: Sequence[str]) -> Optional[str]:
    """What the user says in a row, or None if nothing in it is known to be that."""
    if not isinstance(row, dict) or row.get("role") in NOT_A_USER:
        return None
    for f in fields:
        v = row.get(f)
        if isinstance(v, str) and v.strip():
            return v
        if isinstance(v, list):
            for turn in v:
                if isinstance(turn, dict):
                    role = turn.get("role", turn.get("from"))
                    content = turn.get("content", turn.get("value"))
                    if role in ("user", "human") and isinstance(content, str) and content.strip():
                        return content
    for key in ("prompt", "instruction", "question", "query", "text"):
        v = row.get(key)
        if isinstance(v, str) and v.strip():
            return v
    msgs = row.get("messages")
    if isinstance(msgs, list):
        return extract_text({"m": msgs}, ("m",))
    return None


def iter_local(path: Path) -> Iterator[Dict[str, Any]]:
    if path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq  # optional dependency
        except ImportError as exc:
            raise RuntimeError(f"{path}: a Parquet file needs pyarrow") from exc
        for batch in pq.ParquetFile(str(path)).iter_batches():
            yield from batch.to_pylist()
        return
    malformed: List[int] = []
    for number, row in read_jsonl(path):
        if isinstance(row, dict):
            yield row
        else:
            malformed.append(number)
    if malformed:
        _warn(f"{path}: left out {len(malformed)} lines that are no JSON object, the first of them line {malformed[0]}")


def fetch_hf_rows(dataset: str, config: str, split: str, offset: int, length: int,
                  timeout: float = 30.0) -> List[Dict[str, Any]]:
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split,
                                "offset": offset, "length": length})
    req = urllib.request.Request(f"{HF_ROWS_URL}?{q}", headers={"User-Agent": "sparkplug-build-prompts"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [r.get("row", {}) for r in data.get("rows", [])]


def hf_candidates(category: str, need: int, rng: random.Random) -> Iterator[Tuple[str, str]]:
    sources = [s for s in HF_SOURCES if s[0] == category]
    per_src = max(100, need * 3 // max(1, len(sources)))
    for _, ds, cfg, split, fields in sources:
        got = 0
        start = rng.randint(0, 2000) * 100
        # From a random row to the end of the set, and then from its beginning up to there: no row comes twice.
        for offset, stop in ((start, None), (0, start)):
            while got < per_src and (stop is None or offset < stop):
                try:
                    rows = fetch_hf_rows(ds, cfg, split, offset, 100)
                except Exception as exc:  # network/API errors: skip source, keep going
                    _warn(f"{ds}@{offset}: {exc}")
                    break
                texts = [t for t in (extract_text(row, fields) for row in rows) if t]
                got += len(texts)
                yield from ((t, ds) for t in texts)
                if rows and not got:
                    _warn(f"{ds}@{offset}: no text in {len(rows)} rows")
                if not rows or not got:
                    break
                offset += 100


# ---------------------------------------------------------------- builder ---

def select(candidates: Dict[str, List[Tuple[str, str]]], q: Dict[str, int], seed: int,
           min_chars: int, max_chars: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    seen: set = set()
    records: List[Dict[str, Any]] = []
    for cat in CATEGORIES:
        want = q.get(cat, 0)
        if not want:
            continue
        pool = list(candidates.get(cat, []))
        rng.shuffle(pool)
        picked = 0
        for text, src in pool:
            if picked >= want:
                break
            text = text.strip()
            if not (min_chars <= len(text) <= max_chars):
                continue
            try:
                h = prompt_hash(text)
            except UnicodeEncodeError:  # half a surrogate pair: no file or request takes it
                continue
            if h in seen:
                continue
            seen.add(h)
            picked += 1
            records.append({"id": f"{cat}-{picked:06d}", "category": cat, "source": src,
                            "sha256": h, "messages": [{"role": "user", "content": text}]})
        if picked < want:
            raise RuntimeError(f"category {cat!r}: only {picked}/{want} prompts after filtering/dedup")
    rng.shuffle(records)
    return records


def split_stratified(records: List[Dict[str, Any]], val_frac: float, seed: int
                     ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed + 1)
    train: List[Dict[str, Any]] = []
    val: List[Dict[str, Any]] = []
    for cat in CATEGORIES:
        group = [r for r in records if r["category"] == cat]
        if not group:
            continue
        n_val = round(len(group) * val_frac)
        if val_frac > 0 and len(group) > 1:
            n_val = min(max(1, n_val), len(group) - 1)
        idx = list(range(len(group)))
        rng.shuffle(idx)
        vset = set(idx[:n_val])
        for i, r in enumerate(group):
            (val if i in vset else train).append(r)
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> int:
    n = 0
    with atomic_write(path) as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True).encode("utf-8", "backslashreplace") + b"\n")
            n += 1
    return n


def build(args: argparse.Namespace) -> Dict[str, Any]:
    mix = parse_mix(args.mix)
    q = quotas(args.count, mix)
    candidates: Dict[str, List[Tuple[str, str]]] = {c: [] for c in CATEGORIES}
    if args.builtin_smoke:
        per = max(q.values()) * 2 + 10
        for cat, prompts in builtin_prompts(per, args.seed).items():
            candidates[cat].extend((p, "builtin") for p in prompts)
    for spec in args.input or []:
        forced, sep, p = spec.partition("=")
        path = Path(p if sep and forced in CATEGORIES else spec)
        cat_forced = forced if sep and forced in CATEGORIES else None
        rows = useless = 0
        for row in iter_local(path):
            cat = cat_forced or row.get("category")
            text = extract_text(row, ())
            rows += 1
            if cat in CATEGORIES and text:
                candidates[cat].append((text, path.name))
            else:
                useless += 1
        if useless:
            _warn(f"{path}: left out {useless} of {rows} rows, without a user's text or a category (CATEGORY=PATH gives one)")
    if args.hf:
        rng = random.Random(args.seed)
        for cat in CATEGORIES:
            if q.get(cat):
                candidates[cat].extend(hf_candidates(cat, q[cat], rng))
    records = select(candidates, q, args.seed, args.min_chars, args.max_chars)
    out = Path(args.out_dir)
    stats: Dict[str, Any] = {"count": len(records), "quotas": q, "seed": args.seed}
    if args.val_frac > 0:
        train, val = split_stratified(records, args.val_frac, args.seed)
        stats["train"] = write_jsonl(out / "train.jsonl", train)
        stats["val"] = write_jsonl(out / "val.jsonl", val)
        stats["val_by_category"] = {c: sum(r["category"] == c for r in val) for c in CATEGORIES}
    else:
        stats["prompts"] = write_jsonl(out / "prompts.jsonl", records)
    return stats


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--count", type=int, default=5000, help="Exact number of prompts (default 5000)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mix", default=None, help="e.g. code=0.3,math=0.25,json=0.2,chat=0.25")
    ap.add_argument("--min-chars", type=int, default=16)
    ap.add_argument("--max-chars", type=int, default=6000)
    ap.add_argument("--val-frac", type=float, default=0.05, help="Stratified val fraction; 0 writes prompts.jsonl")
    ap.add_argument("--builtin-smoke", action="store_true", help="Use built-in prompts (no network)")
    ap.add_argument("--input", action="append", help="Local JSONL/Parquet, optionally CATEGORY=PATH")
    ap.add_argument("--hf", action="store_true", help="Sample public Hugging Face datasets over HTTP")
    args = ap.parse_args(argv)
    if not (args.builtin_smoke or args.input or args.hf):
        ap.error("choose at least one source: --builtin-smoke, --input or --hf")
    if args.count <= 0 or not (0 <= args.val_frac < 1):
        ap.error("--count must be > 0 and 0 <= --val-frac < 1")
    if args.min_chars > args.max_chars:
        ap.error(f"--min-chars {args.min_chars} is above --max-chars {args.max_chars}")
    try:
        parse_mix(args.mix)
    except ValueError as exc:
        ap.error(f"--mix: {exc}")
    return args


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    try:
        stats = build(args)
    except (OSError, RuntimeError, ValueError) as exc:  # pyarrow's are ValueErrors
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
