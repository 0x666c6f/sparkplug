"""The SPEED-Bench metrics of a run: acceptance from the server's counters, rates from the client's clock.

Acceptance (arXiv:2604.09557, Eq. 1) comes from two scrapes of a Sparkplug server's `/metrics`, one before
and one after the requests of a category; everything below is computed from the differences, so the server
must serve nobody else in between.

  AR_i   conditional acceptance rate of draft position i: accepted_i ÷ reached_i, where reached_i counts the
         windows in which draft i was verified after drafts 1..i-1 were accepted
  joint  P(accept x_1..x_i) for a window that has i drafts: accepted_i ÷ drafted_i
  AL     acceptance length, tokens per verification step with the one free token of the target model:
         1 + accepted draft tokens ÷ verification steps

Series read, in order of preference:

  sparkplug_decode_step_by_shape_seconds_count{streams,k,source}     decode steps by window
  sparkplug_decode_step_by_shape_seconds_sum{streams,k,source}       and the seconds they took
  sparkplug_draft_tokens_total{streams,k,source,position}            drafts verified, position from 0
  sparkplug_draft_tokens_accepted_total{streams,k,source,position}   drafts accepted
  sparkplug_mtp_drafted_total{position} / sparkplug_mtp_accepted_total{position}
                                                                     the MTP drafter's totals: the fallback
"""
import math
import re

PREFIX = "sparkplug_"
STEPS = PREFIX + "decode_step_by_shape_seconds_count"
STEP_TIME = PREFIX + "decode_step_by_shape_seconds_sum"
DRAFTED = PREFIX + "draft_tokens_total"
ACCEPTED = PREFIX + "draft_tokens_accepted_total"
MTP_DRAFTED = PREFIX + "mtp_drafted_total"
MTP_ACCEPTED = PREFIX + "mtp_accepted_total"
ALL_STEPS = PREFIX + "decode_step_seconds_count"
DECODE_TOKENS = PREFIX + "decode_tokens_total"
MEAN_ACCEPTED = PREFIX + "mean_accepted_tokens"
DECODE_RATE = PREFIX + "decode_tokens_per_second"

_SAMPLE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{(.*)\})?\s+(\S+)(?:\s+\S+)?$")
_LABEL = re.compile(r'\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*"((?:[^"\\]|\\.)*)"\s*,?')


class MetricsError(Exception):
    """A scrape that cannot be read, or two scrapes that do not belong together."""


def parse(text):
    """{(name, ((label, value), …) sorted): number} of a Prometheus text exposition."""
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _SAMPLE.match(line)
        if not m:
            raise MetricsError(f"not a sample of the Prometheus text format: {line[:120]!r}")
        name, labels, value = m.groups()
        pairs, pos = [], 0
        while labels and pos < len(labels):
            lm = _LABEL.match(labels, pos)
            if not lm:
                raise MetricsError(f"labels that cannot be read: {line[:120]!r}")
            pairs.append((lm.group(1), re.sub(r"\\(.)", lambda e: "\n" if e.group(1) == "n" else e.group(1), lm.group(2))))
            pos = lm.end()
        try:
            out[(name, tuple(sorted(pairs)))] = float(value)
        except ValueError as exc:
            raise MetricsError(f"not a number: {line[:120]!r}") from exc
    return out


def _int(label, what):
    try:
        return int(label)
    except (TypeError, ValueError) as exc:
        raise MetricsError(f"{what}: {label!r} is not a whole number") from exc


def snapshot(text):
    """What a scrape says about steps and drafts.

    {"steps": {(source, k): n}, "step_s": {(source, k): seconds}, "drafted" / "accepted": {(source, k, position from 1): n},
     "mtp_drafted" / "mtp_accepted": {position from 1: n}, "all_steps", "decode_tokens", "mean_accepted_tokens",
     "decode_tokens_per_second": number or None}
    """
    samples = parse(text)
    snap = {"steps": {}, "step_s": {}, "drafted": {}, "accepted": {}, "mtp_drafted": {}, "mtp_accepted": {}}
    totals = {MTP_DRAFTED: [], MTP_ACCEPTED: []}
    for (name, labels), value in samples.items():
        labels = dict(labels)
        if name in (STEPS, STEP_TIME):
            key = (labels.get("source", "none"), _int(labels.get("k"), name))
            which = snap["steps" if name == STEPS else "step_s"]
            which[key] = which.get(key, 0) + value
        elif name in (DRAFTED, ACCEPTED):
            key = (labels.get("source", "none"), _int(labels.get("k"), name), _int(labels.get("position"), name) + 1)
            which = snap["drafted" if name == DRAFTED else "accepted"]
            which[key] = which.get(key, 0) + value
        elif name in totals:
            totals[name].append((_int(labels.get("position", labels.get("pos")), name), value))
    for name, key in ((MTP_DRAFTED, "mtp_drafted"), (MTP_ACCEPTED, "mtp_accepted")):
        # Positions count from 0 on the server; a scrape that starts at 1 is taken as it is.
        base = 1 if totals[name] and min(p for p, _ in totals[name]) >= 1 else 0
        snap[key] = {p + 1 - base: v for p, v in totals[name]}
    for key, name in (("all_steps", ALL_STEPS), ("decode_tokens", DECODE_TOKENS), ("mean_accepted_tokens", MEAN_ACCEPTED), ("decode_tokens_per_second", DECODE_RATE)):
        snap[key] = samples.get((name, ()))
    return snap


def delta(before, after):
    """What happened between two snapshots of the same server process."""
    out = {}
    for key in ("steps", "drafted", "accepted", "mtp_drafted", "mtp_accepted"):
        out[key] = {}
        for k in set(before[key]) | set(after[key]):
            d = after[key].get(k, 0) - before[key].get(k, 0)
            if d < 0:
                raise MetricsError(f"a counter went down between two scrapes ({key} {k}): the server was restarted during the run")
            if d:
                out[key][k] = int(round(d))
    out["step_s"] = {k: after["step_s"].get(k, 0) - before["step_s"].get(k, 0) for k in out["steps"]}
    for key in ("all_steps", "decode_tokens"):
        a, b = after[key], before[key]
        out[key] = None if a is None else int(round(a - (b or 0)))
        if out[key] is not None and out[key] < 0:
            raise MetricsError(f"a counter went down between two scrapes ({key}): the server was restarted during the run")
    out["mean_accepted_tokens"] = after["mean_accepted_tokens"]
    out["decode_tokens_per_second"] = after["decode_tokens_per_second"]
    return out


def add(deltas):
    """The sum of several deltas: the counts of a whole run from those of its categories."""
    out = {"steps": {}, "step_s": {}, "drafted": {}, "accepted": {}, "mtp_drafted": {}, "mtp_accepted": {}, "all_steps": None, "decode_tokens": None,
           "mean_accepted_tokens": None, "decode_tokens_per_second": None}
    for d in deltas:
        for key in ("steps", "step_s", "drafted", "accepted", "mtp_drafted", "mtp_accepted"):
            for k, v in d[key].items():
                out[key][k] = out[key].get(k, 0) + v
        for key in ("all_steps", "decode_tokens"):
            if d[key] is not None:
                out[key] = (out[key] or 0) + d[key]
        for key in ("mean_accepted_tokens", "decode_tokens_per_second"):
            if d[key] is not None:
                out[key] = d[key]
    return out


def _ratio(a, b):
    return a / b if b else None


def _positions(cells):
    """Per-position counts and rates of a set of cells {k or label: {"drafted": {i: n}, "accepted": {i: n}}}."""
    depth = max((i for c in cells for i in c["drafted"]), default=0)
    out, exact, product = [], True, 1.0
    for i in range(1, depth + 1):
        drafted = sum(c["drafted"].get(i, 0) for c in cells)
        accepted = sum(c["accepted"].get(i, 0) for c in cells)
        # A window verifies draft i only behind drafts 1..i-1, and its drafts i..k only if those held.
        reached = sum((c["drafted"].get(1, 0) if i == 1 else c["accepted"].get(i - 1, 0)) for c in cells if c["drafted"].get(i, 0))
        # Where a cell holds windows of different depths, the windows that reached draft i cannot be told apart
        # from those that ended before it.
        exact &= all(c["drafted"].get(i, 0) in (0, c["drafted"].get(1, 0)) for c in cells)
        conditional = _ratio(accepted, reached)
        product = product * conditional if conditional is not None and product is not None else None
        out.append({"position": i, "drafted": drafted, "accepted": accepted, "reached": reached, "conditional": conditional,
                    "joint": _ratio(accepted, drafted), "eq1_product": product})
    return out, exact


def _view(cells, steps):
    positions, exact = _positions(cells)
    accepted = sum(p["accepted"] for p in positions)
    drafted = sum(p["drafted"] for p in positions)
    drafted_steps = positions[0]["drafted"] if positions else 0
    eq1 = None
    if positions and all(p["eq1_product"] is not None for p in positions):
        eq1 = 1 + sum(p["eq1_product"] for p in positions)
    return {
        "gamma": len(positions),
        "drafted_steps": drafted_steps,
        "proposed_draft_tokens": drafted,
        "accepted_draft_tokens": accepted,
        "acceptance_rate": _ratio(accepted, drafted),
        "acceptance_length": None if steps is None else (1 + accepted / steps if steps else None),
        "acceptance_length_drafted_steps": 1 + accepted / drafted_steps if drafted_steps else None,
        "acceptance_length_eq1": eq1,
        "exact": exact,
        "positions": positions,
    }


def acceptance(d):
    """The acceptance metrics of a delta, for the JSON output (README.md, "Output").

    `acceptance_length` counts every decode step, also those that verified no draft (K = 0, or a step the
    engine chose to run without drafts), so it is what the stream gained. `acceptance_length_drafted_steps`
    counts only the steps that verified at least one draft. `acceptance_length_eq1` is Eq. 1 with the measured
    AR_i: what a drafter makes that proposes `gamma` drafts in every step.
    """
    if d["steps"]:
        source = "by_shape"
        steps = sum(d["steps"].values())
        by_k, seconds = {}, {}
        for (src, k), n in d["steps"].items():
            by_k[k] = by_k.get(k, 0) + n
            seconds[k] = seconds.get(k, 0) + d["step_s"].get((src, k), 0)
        groups = {}
        for which in ("drafted", "accepted"):
            for (src, k, i), n in d[which].items():
                cell = groups.setdefault(src, {}).setdefault(k, {"drafted": {}, "accepted": {}})
                cell[which][i] = cell[which].get(i, 0) + n
        groups = {src: list(cells.values()) for src, cells in groups.items() if src != "none"}
    elif d["mtp_drafted"]:
        source = "mtp_totals"
        steps, by_k = d["all_steps"], None
        groups = {"mtp": [{"drafted": dict(d["mtp_drafted"]), "accepted": dict(d["mtp_accepted"])}]}
    else:
        # No draft was verified. With a count of steps that is K = 0; without one, nothing is known.
        source = "mtp_totals" if d["all_steps"] is not None else None
        steps, by_k, groups = d["all_steps"], None, {}
    out = _view([c for cells in groups.values() for c in cells], steps)
    out.update({
        "source": source,
        "verify_steps": steps,
        "steps_by_k": None if by_k is None else {str(k): by_k[k] for k in sorted(by_k)},
        "step_ms_by_k": None if by_k is None else {str(k): 1e3 * seconds[k] / by_k[k] for k in sorted(by_k)},
        "by_source": {src: _view(cells, steps) for src, cells in sorted(groups.items())},
        "server_decode_tokens": d["decode_tokens"],
        "server_mean_accepted_tokens": d["mean_accepted_tokens"],
        "server_decode_tokens_per_second": d["decode_tokens_per_second"],
    })
    if source is None:
        out["acceptance_length"] = None
    elif steps and not out["positions"]:
        out["acceptance_length"] = 1.0
    return out


# ---- The client's clock.


def quantile(values, q):
    """The q-quantile (0..1) of a list, with linear interpolation; None of nothing."""
    if not values:
        return None
    s = sorted(values)
    at = (len(s) - 1) * q
    lo, hi = math.floor(at), math.ceil(at)
    return s[lo] + (s[hi] - s[lo]) * (at - lo)


def spread(values):
    """How a list of numbers lies: for per-stream rates and TTFTs."""
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {"n": len(values), "mean": sum(values) / len(values), "median": quantile(values, 0.5), "min": min(values), "max": max(values),
            "p25": quantile(values, 0.25), "p75": quantile(values, 0.75)}


def union_length(intervals):
    """The time covered by at least one of the intervals [(start, end)]."""
    total, edge = 0.0, None
    for start, end in sorted(i for i in intervals if i[1] > i[0]):
        if edge is None or start > edge:
            total += end - start
            edge = end
        elif end > edge:
            total += end - edge
            edge = end
    return total


def stream_decode_tokens(completion_tokens, chunks):
    """The tokens of a stream that arrived after its first chunk, as far as the client can tell.

    A step commits one token or several, and the server sends them in one chunk; how many the first chunk held is
    not in the stream. It is taken to hold as many as the others on average: tokens × (chunks - 1) ÷ chunks.
    With a token a chunk that is tokens - 1, the usual convention.
    """
    if not completion_tokens or chunks < 2:
        return None
    return completion_tokens * (chunks - 1) / chunks


def timing(requests, wall_s):
    """The rates of a set of finished requests (README.md, "Output").

    Each request: {"ok", "completion_tokens", "prompt_tokens", "chunks", "sent", "first", "last", "done"} with
    times in seconds on one monotonic clock ("first"/"last": first and last chunk with text; None without stream).
    """
    ok = [r for r in requests if r.get("ok")]
    tokens = sum(r.get("completion_tokens") or 0 for r in ok)
    intervals, decode_tokens, rates, ttfts = [], 0.0, [], []
    for r in ok:
        if r.get("first") is None or r.get("last") is None:
            continue
        ttfts.append(r["first"] - r["sent"])
        n = stream_decode_tokens(r.get("completion_tokens"), r.get("chunks") or 0)
        if n is not None and r["last"] > r["first"]:
            intervals.append((r["first"], r["last"]))
            decode_tokens += n
            rates.append(n / (r["last"] - r["first"]))
    active = union_length(intervals)
    return {
        "requests": len(requests),
        "errors": len(requests) - len(ok),
        "truncated": sum(1 for r in ok if r.get("finish_reason") == "length"),
        "prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in ok),
        "cached_prompt_tokens": sum(r.get("cached_tokens") or 0 for r in ok),
        "completion_tokens": tokens,
        "wall_s": wall_s,
        "output_tps": _ratio(tokens, wall_s),
        "decode_s": active or None,
        "decode_output_tps": _ratio(decode_tokens, active),
        "mean_active_streams": _ratio(sum(e - s for s, e in intervals), active),
        "stream_decode_tps": spread(rates),
        "ttft_s": spread(ttfts),
    }
