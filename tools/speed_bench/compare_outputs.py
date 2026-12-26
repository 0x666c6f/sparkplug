#!/usr/bin/env python3
"""Whether runs of speed_bench.py gave the same answers: the files of --save-outputs, the first against each other.

    python3 tools/speed_bench/compare_outputs.py k0.jsonl k1.jsonl k2.jsonl auto.jsonl
    python3 tools/speed_bench/compare_outputs.py --json-out same.json reference.jsonl candidate.jsonl

Speculative decoding must not change what a model says: at temperature 0 every draft length has to give
the same text. An answer is the same if its text, its reasoning text, its finish reason and its number of
tokens are; unverified counts cannot establish exact equality or a count-only difference. Answers are matched
by question_id and turn. A turn after one that differs had another history,
so it is counted apart (`after_divergence`), not as a difference of its own.

Exit status: 0 if every file agrees with the first on every answer of the first; 1 if not; 2 if a file
cannot be read.
"""
import argparse
import json
import sys

FINISH_REASONS = ("stop", "length")
FIELDS = ("content", "reasoning", "finish_reason", "completion_tokens")
SCHEMA = "sparkplug.speed_bench_compare/2"


def load(path):
    """{(question_id, turn): answer} of an outputs file."""
    out = {}
    with open(path, "rb") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line.decode("utf-8"))
                for field in ("question_id", "category"):
                    if not isinstance(row[field], str) or not row[field].strip():
                        raise ValueError(f"invalid {field}")
                if type(row["turn"]) is not int or row["turn"] < 0:
                    raise ValueError("invalid turn")
                if type(row["ok"]) is not bool:
                    raise ValueError("invalid ok")
                if "tokens_estimated" in row and type(row["tokens_estimated"]) is not bool:
                    raise ValueError("invalid tokens_estimated")
                if row["ok"]:
                    if not isinstance(row["content"], str) or not isinstance(row["reasoning"], str):
                        raise ValueError("invalid content or reasoning")
                    if row["finish_reason"] not in FINISH_REASONS:
                        raise ValueError("invalid finish_reason")
                    if type(row["completion_tokens"]) is not int or row["completion_tokens"] < 0:
                        raise ValueError("invalid completion_tokens")
                key = (row["question_id"], row["turn"])
            except (ValueError, KeyError, TypeError, RecursionError) as exc:
                raise ValueError(f"{path}:{n}: not a line of --save-outputs ({exc})") from exc
            if key in out:
                raise ValueError(f"{path}:{n}: {key[0]} turn {key[1]} comes twice")
            out[key] = row
    if not out:
        raise ValueError(f"{path}: no answers")
    return out


def compare(reference, other):
    """Counts and the keys that differ between two loaded files.

    {"answers": answers of the reference, "identical", "different", "after_divergence", "missing", "extra",
     "failed": answers that are not `ok` on either side, "unknown_counts": otherwise equal answers without two reported counts,
     "first_differences": [{question_id, turn, fields}]}
    """
    out = {"answers": len(reference), "identical": 0, "different": 0, "after_divergence": 0, "missing": 0, "extra": 0, "failed": 0,
           "unknown_counts": 0, "first_differences": []}
    diverged = set()
    for key in sorted(reference, key=lambda k: (k[0], k[1])):
        qid, turn = key
        a, b = reference[key], other.get(key)
        if b is None:
            # A conversation that went another way may also have ended earlier.
            out["after_divergence" if qid in diverged else "missing"] += 1
            continue
        if not a["ok"] or not b["ok"]:
            out["failed"] += 1
            diverged.add(qid)
            continue
        # Old output files omitted this flag; the integer alone cannot say whether it was reported.
        comparable_count = a.get("tokens_estimated") is False and b.get("tokens_estimated") is False
        fields = [f for f in FIELDS if (f != "completion_tokens" or comparable_count) and a[f] != b[f]]
        if not fields:
            out["identical" if comparable_count else "unknown_counts"] += 1
        elif qid in diverged:
            out["after_divergence"] += 1
        else:
            out["different"] += 1
            diverged.add(qid)
            if len(out["first_differences"]) < 20:
                out["first_differences"].append({"question_id": qid, "turn": turn, "fields": fields})
    out["extra"] = sum(1 for key in other if key not in reference and key[0] not in diverged)
    out["same"] = bool(reference) and out["identical"] == out["answers"] and out["extra"] == 0
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="compare_outputs.py", description=__doc__.split("\n\n")[0])
    p.add_argument("reference", help="a file that speed_bench.py --save-outputs wrote")
    p.add_argument("others", nargs="+", metavar="other", help="files to hold against it")
    p.add_argument("--json-out", metavar="FILE", help="write the counts as JSON")
    args = p.parse_args(argv)
    try:
        reference = load(args.reference)
        results = {path: compare(reference, load(path)) for path in args.others}
    except (OSError, ValueError) as exc:
        print(f"compare_outputs: {exc}", file=sys.stderr)
        return 2
    for path, r in results.items():
        different = any(r[k] for k in ("different", "after_divergence", "missing", "extra", "failed"))
        verdict = "identical" if r["same"] else "DIFFERENT" if different else "UNVERIFIED"
        print(f"{path}: {verdict}: {r['identical']} of {r['answers']} answers identical, {r['different']} different, "
              f"{r['after_divergence']} after a divergence, {r['missing']} missing, {r['extra']} extra, {r['failed']} failed, "
              f"{r['unknown_counts']} unknown token counts")
        for d in r["first_differences"]:
            print(f"  {d['question_id']} turn {d['turn']}: {', '.join(d['fields'])}")
    if args.json_out:
        try:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump({"schema": SCHEMA, "reference": args.reference, "others": results, "same": all(r["same"] for r in results.values())}, f, indent=1)
                f.write("\n")
        except OSError as exc:
            print(f"compare_outputs: {exc}", file=sys.stderr)
            return 2
    return 0 if all(r["same"] for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
