"""The rows of SPEED-Bench: fetched from the Hugging Face Hub at a pinned revision, checked, and selected.

Nothing of the dataset is part of this repository: its licence (NVIDIA Evaluation Dataset License
Agreement, and those of its sources) does not allow that. The files are downloaded when a run needs
them, into a cache directory, and checked against the size and SHA-256 the Hub lists for the revision.

Some rows are masked upstream: their turns hold a placeholder instead of the text, which the official
tooling fetches from the source datasets. Such rows are counted and left out, unless a file of
resolved turns has them (`resolved_turns`).
"""
import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import parquet_lite  # beside this file: the script that imports this module has its directory on sys.path

REPO = "nvidia/SPEED-Bench"
# v1.1 of the dataset.
REVISION = "9a5e0b3efca111030a2c0fbaa05180d33f06d0d4"
ENDPOINT = "https://huggingface.co"
SPLITS = ("qualitative", "throughput_1k", "throughput_2k", "throughput_8k", "throughput_16k", "throughput_32k", "throughput_100k")
QUALITATIVE_CATEGORIES = ("coding", "humanities", "math", "multilingual", "qa", "rag", "reasoning", "roleplay", "stem", "summarization", "writing")
THROUGHPUT_CATEGORIES = ("high_entropy", "low_entropy", "mixed")
# What a masked turn starts with (the official prepare script's TURNS_PLACEHOLDER).
MASK = "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH"
# Files of the pinned revision that need no listing from the Hub: path, bytes, SHA-256.
PINNED_FILES = {
    "qualitative": [("qualitative/test-00000-of-00001.parquet", 363_713, "bb5ddc59123d0d3aebfb5bd70654dd6b56dde00a44b27153f408616073d08afb")],
}
FIELDS = ("question_id", "category", "sub_category", "turns", "source", "src_id", "difficulty", "multiturn")
USER_AGENT = "speed-bench-runner"
TIMEOUT_S = 120


class DatasetError(Exception):
    """The dataset could not be fetched, or is not what it should be."""


def _open(url, token=None):
    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=TIMEOUT_S)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise DatasetError(f"{url}: {exc}") from exc


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def list_files(split, revision=REVISION, repo=REPO, endpoint=ENDPOINT, token=None):
    """The Parquet files of a split at a revision: (path, bytes, SHA-256 or None), in the order of their names."""
    if revision == REVISION and repo == REPO and split in PINNED_FILES:
        return list(PINNED_FILES[split])
    url = f"{endpoint}/api/datasets/{repo}/tree/{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(split)}"
    with _open(url, token) as resp:
        try:
            entries = json.load(resp)
        except ValueError as exc:
            raise DatasetError(f"{url}: no JSON listing ({exc})") from exc
    files = []
    for e in entries if isinstance(entries, list) else []:
        if isinstance(e, dict) and e.get("type") == "file" and str(e.get("path", "")).endswith(".parquet"):
            files.append((e["path"], e.get("size"), (e.get("lfs") or {}).get("oid")))
    if not files:
        raise DatasetError(f"{url}: no Parquet file is listed for split {split!r}")
    return sorted(files)


def _verified(path, size, digest):
    """Whether the file at `path` is the one the listing describes. A sidecar keeps a digest that was checked once."""
    if not path.is_file() or (size is not None and path.stat().st_size != size):
        return False
    if digest is None:
        return True
    note = path.with_name(path.name + ".sha256")
    stamp = f"{digest} {path.stat().st_size} {path.stat().st_mtime_ns}"
    if note.is_file() and note.read_text().strip() == stamp:
        return True
    if sha256_of(path) != digest:
        return False
    note.write_text(stamp + "\n")
    return True


def fetch(split, cache_dir, revision=REVISION, repo=REPO, endpoint=ENDPOINT, token=None, log=lambda _msg: None):
    """Downloads what is missing of a split into `cache_dir` and returns [{"path", "bytes", "sha256", "local"}].

    A file that is there with the listed size and digest is not downloaded again; one that is not what the
    Hub lists is an error, never a silent pass.
    """
    if split not in SPLITS:
        raise DatasetError(f"unknown split {split!r}: one of {', '.join(SPLITS)}")
    out = []
    for path, size, digest in list_files(split, revision, repo, endpoint, token):
        local = Path(cache_dir) / revision / path
        if not _verified(local, size, digest):
            local.parent.mkdir(parents=True, exist_ok=True)
            url = f"{endpoint}/datasets/{repo}/resolve/{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(path)}"
            log(f"downloading {url}")
            part = local.with_name(local.name + f".part{os.getpid()}")
            try:
                with _open(url, token) as resp, open(part, "wb") as f:
                    for block in iter(lambda: resp.read(1 << 20), b""):
                        f.write(block)
                os.replace(part, local)
            except OSError as exc:
                raise DatasetError(f"{url}: {exc}") from exc
            finally:
                part.unlink(missing_ok=True)
            if not _verified(local, size, digest):
                got = f"{local.stat().st_size} bytes, SHA-256 {sha256_of(local)}"
                local.unlink()
                raise DatasetError(f"{url}: downloaded {got}, but the revision lists {size} bytes, SHA-256 {digest}")
        out.append({"path": path, "bytes": local.stat().st_size, "sha256": digest or sha256_of(local), "local": str(local)})
    return out


def _read_table(path):
    """Rows of a Parquet or JSONL file as dicts."""
    path = Path(path)
    if path.suffix in (".jsonl", ".json"):
        rows = []
        with open(path, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if line.strip():
                    try:
                        row = json.loads(line)
                    except ValueError as exc:
                        raise DatasetError(f"{path}:{n}: not JSON ({exc})") from exc
                    if not isinstance(row, dict):
                        raise DatasetError(f"{path}:{n}: a row has to be an object")
                    rows.append(row)
        return rows
    try:
        return parquet_lite.read_rows(path)
    except parquet_lite.Unsupported as lite:
        try:
            import pyarrow.parquet as pq  # optional: only for files the built-in reader leaves out
        except ImportError:
            raise DatasetError(f"{lite}; install pyarrow to read it") from lite
        return pq.ParquetFile(path).read().to_pylist()
    except (parquet_lite.ParquetError, OSError) as exc:
        raise DatasetError(str(exc)) from exc


def _turns_of(row, where):
    """The user turns of a row: `turns`, or the user messages of `messages` (the official prepared files)."""
    turns = row.get("turns")
    if turns is None and isinstance(row.get("messages"), list):
        turns = [m.get("content") for m in row["messages"] if isinstance(m, dict) and m.get("role") == "user"]
    if not isinstance(turns, list) or not turns or not all(isinstance(t, str) for t in turns):
        raise DatasetError(f"{where}: `turns` has to be a list of at least one string")
    return turns


def load_rows(paths):
    """The rows of the given files, in order, each with the fields of FIELDS and `masked`."""
    rows, seen = [], set()
    for path in paths:
        for n, raw in enumerate(_read_table(path)):
            where = f"{path}: row {n}"
            qid, category = raw.get("question_id"), raw.get("category")
            if not isinstance(qid, str) or not qid or not isinstance(category, str) or not category:
                raise DatasetError(f"{where}: `question_id` and `category` have to be non-empty strings")
            if qid in seen:
                raise DatasetError(f"{where}: question_id {qid!r} comes twice")
            seen.add(qid)
            row = {k: raw.get(k) for k in FIELDS}
            row["turns"] = _turns_of(raw, where)
            row["multiturn"] = bool(raw.get("multiturn")) if raw.get("multiturn") is not None else len(row["turns"]) > 1
            row["masked"] = is_masked(row["turns"])
            rows.append(row)
    return rows


def is_masked(turns):
    """Whether any turn still holds the upstream placeholder instead of its text."""
    return any(MASK in t for t in turns)


def resolved_turns(path):
    """{question_id: turns} from a JSONL file of rows with `question_id` and `turns` or `messages`.

    This is what `speed_bench_prepare.py --format raw` of AIPerf writes: the hook for rows that are masked
    on the Hub. A row that still holds the placeholder resolves nothing.
    """
    out = {}
    for n, raw in enumerate(_read_table(path)):
        qid = raw.get("question_id")
        if not isinstance(qid, str) or not qid:
            raise DatasetError(f"{path}: row {n}: `question_id` has to be a non-empty string")
        turns = _turns_of(raw, f"{path}: row {n}")
        if not is_masked(turns):
            out[qid] = turns
    return out


def select(rows, categories=None, max_per_category=None, resolved=None):
    """Picks the rows a run sends, and counts what it leaves out.

    Returns (selected, counts): `selected` maps each category, in alphabetical order, to its rows in file
    order: the first `max_per_category` that are not masked. `counts` maps each category to
    {"total", "masked", "resolved", "unmasked", "skipped_masked", "selected"}:

      total           rows of the category in the split
      masked          of those, rows whose turns hold the placeholder in the file
      resolved        masked rows whose turns the resolved file supplied
      unmasked        total - masked + resolved: rows that can be sent
      skipped_masked  masked - resolved: rows left out because their text is not there
      selected        rows this run sends (unmasked, capped by `max_per_category`)
    """
    resolved = resolved or {}
    present = sorted({r["category"] for r in rows})
    if categories is None:
        categories = present
    else:
        unknown = [c for c in categories if c not in present]
        if unknown:
            raise DatasetError(f"unknown categor{'y' if len(unknown) == 1 else 'ies'} {', '.join(unknown)}: the split has {', '.join(present)}")
        categories = sorted(set(categories))
    if max_per_category is not None and max_per_category < 1:
        raise DatasetError("--max-per-category has to be at least 1")
    selected, counts = {}, {}
    for c in categories:
        selected[c] = []
        counts[c] = {"total": 0, "masked": 0, "resolved": 0, "unmasked": 0, "skipped_masked": 0, "selected": 0}
    for r in rows:
        c = r["category"]
        if c not in counts:
            continue
        n = counts[c]
        n["total"] += 1
        if r["masked"]:
            n["masked"] += 1
            if r["question_id"] not in resolved:
                n["skipped_masked"] += 1
                continue
            n["resolved"] += 1
            r = dict(r, turns=list(resolved[r["question_id"]]), masked=False, resolved=True)
        n["unmasked"] += 1
        if max_per_category is None or n["selected"] < max_per_category:
            n["selected"] += 1
            selected[c].append(r)
    return selected, counts


def totals(counts):
    """The counts of all categories together."""
    out = {"total": 0, "masked": 0, "resolved": 0, "unmasked": 0, "skipped_masked": 0, "selected": 0}
    for n in counts.values():
        for k in out:
            out[k] += n[k]
    return out
