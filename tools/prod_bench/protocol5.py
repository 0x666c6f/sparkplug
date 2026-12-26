"""Opt-in SparkModelBench adapter. Never launches a server or awards a rank."""
import argparse
import codecs
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
from statistics import median
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import protocol5_quality as evidence  # noqa: E402
sys.path.pop(0)
DIGEST = "79a5dbedd4839608a0de504df0ad9c0c02522c8991cc5a46605f3afa6caa4cba"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(items):
    result = {}
    for key, value in items:
        require(key not in result, f"duplicate field {key}")
        result[key] = value
    return result


def finite(s):
    v = float(s)
    require(math.isfinite(v), "non-finite number")
    return v


def parse(data):
    return json.loads(data, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)


def read(path):
    return parse(path.read_bytes())


def save(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, allow_nan=False, indent=2)
        file.write("\n")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checksum(path):
    return sha(path.read_bytes())


def same(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def count(n, low=1, high=2**32-1):
    return type(n) is int and low <= n <= high


def positive(t):
    return type(t) in (float, int) and math.isfinite(t) and t > 0


def duration(t):
    return type(t) in (float, int) and math.isfinite(t) and t >= 0


def manifest():
    p = HERE / "protocol5.json"
    require(checksum(p) == DIGEST, "pin manifest changed")
    return read(p)


def checkout(root, pins):
    def git(directory, *args):
        return subprocess.check_output(["git", "-C", directory, *args], text=True).strip()

    require(not root.is_relative_to(HERE.parents[1]), "use a separate checkout")
    for name, commit in {"": pins["suite"], **pins["upstreams"]}.items():
        folder = root / "upstream" / name if name else root
        require(git(folder, "rev-parse", "HEAD") == commit, f"wrong revision {folder}")
        require(not git(folder, "status", "--porcelain", "--untracked-files=all",
                        "--ignore-submodules=none"), f"dirty checkout {folder}")
        if name:
            require(git(root, "rev-parse", "HEAD:upstream/" + name) == commit, "gitlink")
    plan, corpus = root / "protocol.json", root / "fidelity_corpus.json"
    require(checksum(plan) == pins["protocol_sha256"] and checksum(corpus) == pins["corpus_sha256"],
            "plan or corpus digest")
    return read(plan), read(corpus)


def metadata(m, full, pins):
    require("CHANGE ME" not in json.dumps(m).upper(), "unfilled metadata")
    for k in ("hardware", "topology", "model", "model_revision", "quantisation", "kv_cache_dtype",
              "serving_engine", "competing_traffic", "clock_policy", "k_policy", "flags", "baseline"):
        require(isinstance(m[k], str) and m[k].strip() and "CHANGE ME" not in m[k].upper(), k)
    require(m["source"] in ("live", "synthetic"), "source")
    require(m["source"] == "live" or m["baseline"] != "public-first44800", "synthetic baseline")
    digests = (("artifact_sha256", "tokenizer_sha256") if m["source"] == "live"
               else ("fixture_artifact_blake3", "tokenizer_source_sha256"))
    for k in (*digests, "binary_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", m[k]), k)
    require(re.fullmatch("[0-9a-f]{40}", m["engine_revision"]), "engine revision")
    require(count(m["mtp_k"], 0, 7) and m["k_policy"] in ("auto", "fixed"), "K policy")
    require(count(m["max_concurrency"], 8 if full else 1, 16)
            and count(m["slots"], m["max_concurrency"]), "capacity")
    require(count(m["context_limit"], 262152 if full else 8200), "insufficient context")
    if full:
        require(m["baseline"] == "public-first44800", "full provenance")
    if m["baseline"] == "public-first44800":
        require(m["shortlist_ids_le_blake3"] == pins["prefix_ids_le_blake3"], "public prefix")
        require(m["model"] == "mistralai/NemoChonk-Nano-95B-A7B-Preview"
                and re.fullmatch("[0-9a-f]{40}", m["model_revision"])
                and m["quantisation"].lower() == "mxfp4", "Nano checkpoint or precision")
    if full:
        require(re.fullmatch("sha256:[0-9a-f]{64}", m["quality_image"]), "quality image")


def components():
    return {f: checksum(HERE / f) for f in ("protocol5.py", "protocol5_capture.py",
                                           "protocol5_external.py", "protocol5_quality.py")}


def command(root, out, run, pins, adapter=HERE):
    prefix = [sys.executable, "-IB", str(adapter / "protocol5_capture.py"), "client"]
    if run["mode"] == "smoke":
        return prefix + [str(adapter / "protocol5_external.py"), "smoke", str(root), str(out)]
    return prefix + [str(root / "run.py"), "--base-url", run["base"],
            "--model", run["model"], "--metadata", str(out / "metadata.json"),
            "--out", str(out / "official"), "--comparison-id", pins["comparison_id"],
            "--trial", run["trial"], "--effort", pins["effort"], "--lanes", *pins["lanes"]]


def collect(root, out, run, pins):
    # A private child-only recorder also covers the Quality CLI's own subprocess.
    # No changes to the external checkout, benchmark functions, URL or model.
    require(os.pathsep not in str(out), "capture path contains PATH separator")
    folder = out / "transport"
    folder.mkdir()
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")
               and not k.startswith(("PYTHON", "OPENAI_", "SPARKPLUG_"))}
        argv = command(root, out, run, pins)
        env.update(SPARKPLUG_CAPTURE=str(folder), SPARKPLUG_ENDPOINT=run["base"],
                   SPARKPLUG_CLIENT=argv[4])
        if run["mode"] == "full":
            # The pinned Quality CLI has an env python3 shebang. Bind that one
            # child to the same recorder without modifying either checkout.
            quality = root / "upstream/rigmark-quality/rigmark"
            require(quality.read_bytes().startswith(b"#!/usr/bin/env python3\n"), "quality launcher")
            shim = Path(temp) / "python3"
            shim.write_text('#!/bin/sh\n[ "$1" = "$SPARKPLUG_QUALITY" ] || exit 78\n'
                            'exec "$SPARKPLUG_PYTHON" -IB "$SPARKPLUG_RECORDER" quality "$@"\n')
            shim.chmod(0o700)
            env.update(PATH=temp+os.pathsep+os.environ.get("PATH", os.defpath),
                       SPARKPLUG_QUALITY=str(quality), SPARKPLUG_RECORDER=argv[2],
                       SPARKPLUG_PYTHON=sys.executable)
        with (out / "client.log").open("xb") as log:
            result = subprocess.run(argv, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL)
        save(out / "client.json", dict(argv=argv, suite=str(root), adapter=str(HERE),
                                       out=str(out), returncode=result.returncode))
        result.check_returncode()


def transport(out, base):
    rows, models = [], 0
    for folder in sorted((out / "transport").iterdir()):
        require(re.fullmatch(r"\d{20}-\d+", folder.name) and folder.is_dir()
                and {p.name for p in folder.iterdir()} ==
                {"request.json", "response.json", "request.bin", "response.bin"}, "transport evidence")
        meta = read(folder / "request.json")
        url = meta["url"]
        require(url.startswith(base+"/") and read(folder / "response.json")["status"] == 200,
                "endpoint or response status")
        path = url[len(base):]
        if path == "/v1/models" and meta["method"] == "GET":
            models += 1
            require(models == 1 and not (folder / "request.bin").read_bytes()
                    and isinstance(read(folder / "response.bin")["data"], list), "models probe")
            continue
        require(meta["method"] == "POST", "request method")
        rows.append((path, (folder / "request.bin").read_bytes().decode(),
                     (folder / "response.bin").read_bytes().decode()))
    return rows


def cache(usage):
    n, m = usage["prompt_tokens"], usage["completion_tokens"]
    require(count(n) and count(m) and count(usage["total_tokens"], n+m, n+m)
            and count(usage["prompt_tokens_details"]["cached_tokens"], 0, n-1),
            "cache usage")
    reasoning = usage.get("completion_tokens_details", {}).get("reasoning_tokens", 0)
    require(count(reasoning, 0, m), "reasoning usage")
    return reasoning


def rendered_suffix(token, finish):
    # Plain Nano completions, no custom stops. A control marker has no content.
    endings = {"</s>", "<|eot|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>"}
    require(token and (token in endings) == (finish == "stop"), "echo stop token")
    if token in endings or token in {"<s>", "<unk>", "<pad>"} or re.fullmatch(
            r"<special_[0-9]+>|\[/?(?:INST|AVAILABLE_TOOLS|TOOL_RESULTS|TOOL_CALLS|"
            r"SYSTEM_PROMPT|ARGS|CALL_ID|THINK|MODEL_SETTINGS)\]", token):
        return ""
    if re.fullmatch(r"bytes:(?:\\x[0-9a-f]{2})+", token):
        data = bytes.fromhex(token[6:].replace("\\x", ""))
        rendered = data.decode("utf-8", errors="replace")
        require(rendered.encode() != data, "unexpected byte token")
        return rendered
    return token


def echo(request, reply, text, model, row):
    expected = dict(model=model, prompt=text, temperature=0, echo=True, max_tokens=1, logprobs=1)
    require(same(request, expected) and not reply.get("error") and reply["model"] == model, "echo request")
    usage = reply["usage"]
    cache(usage)
    n = usage["prompt_tokens"]
    require(count(n, 64) and count(usage["completion_tokens"], 1, 1)
            and count(usage["total_tokens"], n+1, n+1), "echo usage")
    choice, = reply["choices"]
    require(count(choice["index"], 0, 0) and choice["finish_reason"] in ("stop", "length")
            and choice["text"].startswith(text), "echo completion")
    lp = choice["logprobs"]
    tokens, offsets, scores, top = (lp[k] for k in ("tokens", "text_offset", "token_logprobs", "top_logprobs"))
    require(all(isinstance(x, list) and len(x) == n+1 for x in (tokens, offsets, scores, top)),
            "truncated echo")
    require(all(isinstance(t, str) for t in tokens), "token type")
    require(tokens[0] == "<s>" and scores[0] is top[0] is None and count(offsets[0], 0, 0),
            "initial unscored token")
    # Nano adds BOS. Split UTF-8 bytes contribute characters only when complete.
    decoder = codecs.getincrementaldecoder("utf-8")()
    parts, pos = [], 0
    for i in range(1, n+1):
        token, value = tokens[i], scores[i]
        require(count(offsets[i], 0) and offsets[i] == pos, "shifted prompt offsets")
        require(type(value) in (float, int) and -9999 < value <= .01
                and same(top[i][token], value),
                "invalid token probability")
        if i < n:
            data = (bytes.fromhex(token[6:].replace("\\x", ""))
                    if re.fullmatch(r"bytes:(?:\\x[0-9a-f]{2})+", token) else token.encode())
            part = decoder.decode(data, final=i == n-1)
            parts.append(part)
            pos += len(part)
    require("".join(parts) == text, "prompt token alignment")
    require(choice["text"][len(text):] == rendered_suffix(tokens[n], choice["finish_reason"]),
            "generated echo suffix")
    total = 0.
    for v in scores[32:n]:
        total -= min(0., v)
    require(count(row["prompt_tokens"], n, n) and count(row["scored_tokens"], n-32, n-32)
            and duration(row["wall_s"])
            and count(row["non_finite"], 0, 0) and row["nll_sum"] == round(total, 6)
            and row["mean_nll"] == round(total/(n-32), 6)
            and row["ppl"] == round(math.exp(min(total/(n-32), 50.)), 4), "NLL evidence mismatch")


def stream(row, cap, exact=False):
    require(row["stream_done_marker"] is True and row["finish_reason"] in ("stop", "length")
            and count(row["prompt_tokens"]) and count(row["completion_tokens"], cap if exact else 1, cap)
            and count(row["cached_prompt_tokens"], 0, row["prompt_tokens"]-1)
            and (row["finish_reason"] != "length" or row["completion_tokens"] == cap)
            and positive(row["ttft_seconds"]) and sha(row["output"].encode()) == row["output_sha256"],
            "incomplete stream")
    events, n = row["measured_sse_events"], row["completion_tokens"]
    seconds, rate = row["decode_seconds"], row["decode_tokens_per_second"]
    last, wall, tail = row["time_to_last_output_seconds"], row["wall_seconds"], row["response_tail_seconds"]
    first, visible = row["ttft_seconds"], row["time_to_first_visible_seconds"]
    require((duration(visible) and first <= visible <= last if row["output"] else visible is None)
            and (events != 1 or (first == last and seconds == 0)), "stream visibility or single event")
    require(count(events, 2 if n > 1 else 1) and all(map(duration, (seconds, rate, last, wall, tail)))
            and (seconds > 0 and rate > 0 if n > 1 else rate == 0)
            and abs(last-row["ttft_seconds"]-seconds) <= 1.501e-6
            and abs(wall-last-tail) <= 1.501e-6
            and abs(rate*seconds-(n-1)) <= .000501*seconds + .000000501*rate + 1e-7, "stream timing")


def stats(values):
    return dict(median=round(median(values), 3), minimum=round(min(values), 3),
                maximum=round(max(values), 3), p90=round(sorted(values)[round(.9*(len(values)-1))], 3))


def prefill(raw, bodies, depth, pairs, model, seen):
    require(len(bodies) == 2*pairs, "pair count")
    receipt = {}
    for lane in ("cold", "warm_replay"):
        runs = raw[lane]["runs"]
        require(len(runs) == pairs, "run count")
        for i, row in enumerate(runs):
            stream(row, 8, True)
            a, b = bodies[2*i:2*i+2]
            require(a == b, "different replay body")
            q = parse(a)
            ids, salt = q["prompt"], q["cache_salt"]
            require(isinstance(ids, list) and len(ids) == depth and all(count(v, 0) for v in ids)
                    and isinstance(salt, str) and salt and same(q, dict(
                        model=model, prompt=ids, cache_salt=salt, ignore_eos=True,
                        add_special_tokens=False, stream=True, stream_options={"include_usage": True},
                        temperature=0.0, max_tokens=8)),
                    "exact prefill request")
            if lane == "cold":
                key = sha(json.dumps(ids).encode())
                require(key not in seen and salt not in seen, "duplicate prompt or salt")
                seen.update((key, salt))
            require(row["cache_salt_sha256"] == sha(salt.encode()) and count(row["run"], i+1, i+1)
                    and count(row["requested_prompt_tokens"], depth, depth) and row["prompt_tokens"] == depth
                    and row["effective_prefill_tokens_per_second"] == round(depth/max(row["ttft_seconds"], 1e-9), 3)
                    and count(row["cached_prompt_tokens"], 0, 0 if lane == "cold" else depth-1),
                    "unverified cache or pair identity")
        receipt[lane] = {"cached_tokens": [x["cached_prompt_tokens"] for x in runs]}
        for key, field in (("ttft_s", "ttft_seconds"), ("tokens_s", "effective_prefill_tokens_per_second")):
            group = stats([x[field] for x in runs])
            value = group["median"]
            require(positive(value) and same(group, raw[lane][field]), "prefill summary")
            receipt[lane][key] = value
    return receipt


def files(root, exclude):
    result = {}
    for p in sorted(root.rglob("*")):
        require(not p.is_symlink() and (p.is_dir() or p.is_file()), "irregular evidence")
        if p.is_file() and p != root / exclude:
            result[p.relative_to(root).as_posix()] = checksum(p)
    return result


def match_stream(body, model, row, c4=False):
    """Join original SSE bytes to a RigMark or field guide receipt."""
    usage = finish = None
    chunks, reasoning, output, visible = [], [], [], []
    done = False
    # SSE uses physical lines. U+0085, U+2028 and U+2029 are JSON content.
    for raw in body.split("\n"):
        line = raw.removesuffix("\r") if c4 else raw.strip()
        if not line.startswith("data:"):
            continue
        require(not done, "data after DONE")
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            continue
        item = parse(data)
        require(not item.get("error") and item["model"] == model, "stream identity")
        if item.get("usage") is not None:
            require(usage is None, "duplicate usage")
            usage = item["usage"]
            cache(usage)
            require(count(usage["completion_tokens"]), "completion count")
        if not item.get("choices"):
            continue
        choice, = item["choices"]
        require(count(choice.get("index", 0), 0, 0) and finish is None, "stream choice")
        finish = choice.get("finish_reason")
        delta = choice.get("delta") or {}
        text = delta.get("content") or choice.get("text") or ""
        thought = (delta.get("reasoning") or "") + (delta.get("reasoning_content") or "")
        if thought or text:
            chunks.append(thought+text)
            reasoning.append(thought)
            output.append(text)
        if delta.get("content") or delta.get("reasoning_content"):
            visible.append(bool(delta.get("content")))
    require(done and usage and finish and finish == row["finish_reason"], "stream completion")
    if c4:
        require(same(usage, row["usage"]) and visible == [e["visible"] for e in row["events"]],
                "C4 response")
        return
    if any(output):
        first_visible = next(i for i, part in enumerate(output) if part)
        t = row["time_to_first_visible_seconds"]
        require(duration(t) and row["ttft_seconds"] <= t <= row["time_to_last_output_seconds"]
                and (first_visible != 0 or t == row["ttft_seconds"])
                and (first_visible != len(output)-1 or t == row["time_to_last_output_seconds"]),
                "first visible event")
    else:
        require(row["time_to_first_visible_seconds"] is None, "no visible event")
    require(usage["prompt_tokens"] == row["prompt_tokens"]
            and usage["prompt_tokens_details"]["cached_tokens"] == row["cached_prompt_tokens"]
            and usage["completion_tokens"] == row["completion_tokens"]
            and len(chunks) == row["measured_sse_events"] and "".join(output) == row["output"]
            and len(row["output"]) == row["output_characters"]
            and len("".join(reasoning)) == row["reasoning_characters"]
            and sha("".join(reasoning).encode()) == row["reasoning_sha256"]
            and sha("".join(chunks).encode()) == row["stream_sha256"], "stream receipt")


def match_quality(events, exchanges, model, calls=(), notices=()):
    previous = []
    remaining = list(calls)
    reminders = [n["message"] for n in notices]
    for e in events:
        q, body = exchanges.pop(0)
        messages = q["messages"]
        require(q["stream"] is False and q["seed"] == 20261011 and q["top_p"] == 1
                and q["reasoning_effort"] == "low" and q["max_tokens"] == 16384
                and messages and same(previous, messages[:len(previous)]),
                "quality history")
        if previous:
            extra = messages[len(previous):]
            if extra:
                notice, = extra
                require(notice["role"] == "user" and notice["content"] in reminders, "quality notice")
                reminders.remove(notice["content"])
        reply = parse(body)
        choice, = reply["choices"]
        require(not reply.get("error") and reply["model"] == model and same(reply["usage"], e["usage"])
                and choice["finish_reason"] == e["finish_reason"] and same(choice["message"], e["message"]),
                "quality reply")
        previous = messages + [{k: v for k, v in choice["message"].items()
                                if k in ("role", "content", "tool_calls", "reasoning_content")}]
        for call in choice["message"].get("tool_calls") or []:
            actual = remaining.pop(0)
            spec = call.get("function", {})
            require(actual["name"] == spec.get("name", "") and actual["arguments"] == spec.get("arguments", "{}"),
                    "quality tool identity")
            previous.append(dict(role="tool", tool_call_id=call["id"], content=json.dumps(actual["result"])))
    require(not remaining, "extra tool calls")


def decode(raw, lane, requests, trial):
    require(len({q["messages"][-1]["content"] for q in requests}) == 15, "duplicate decode prompt")
    require(raw["trial"] == trial and set(raw["decode"]) == set(lane) == {"code", "prose", "structured"},
            "decode trial or groups")
    sent, seen, flags, review = [], {}, [], []
    for kind in ("code", "prose", "structured"):
        group = raw["decode"][kind]
        rows = group["runs"]
        require(len(rows) == 5, "decode coverage")
        passed = 0
        for i, row in enumerate(rows, 1):
            stream(row, 8192)
            valid = row["completion_validation"]["valid"]
            require(type(valid) is bool and row["finish_reason"] == "stop" and row["output"].strip()
                    and count(row["run"], i, i), "unfinished decode")
            passed += valid
            sent.append(row["request"])
            key = sha(" ".join(row["output"].split()).encode())
            label = f"{kind}/{i}"
            prompt = sha(row["request"]["messages"][-1]["content"].encode())
            if key in seen:
                other, prior = seen[key]
                flags.append([other, label])
                review.append(dict(cases=[other, label], prompt_sha256=[prior, prompt],
                                   normalized_answer_sha256=key))
            seen[key] = label, prompt
        require(same(lane[kind]["gate"], dict(passed=passed, total=5)), "decode gate")
    require(same(requests, sent) and same(flags, raw["duplicate_outputs"]), "decode request or warnings")
    return review


def staggered(raw, summary, trial, i, prompts):
    require(raw["salt"] == f"{trial}-{i}" and raw["complete"] is True and raw["portable"] is False
            and positive(raw["wall_s"]) and len(raw["requests"]) == 4, "C4 round")
    streams = []
    for j, r in enumerate(raw["requests"]):
        usage = r["usage"]
        cache(usage)
        require(r["stream"] == j and r["scheduled_s"] == j and r["start_s"] >= j and r["done"] is True
                and r["complete"] is True and not r.get("error") and positive(r["ttft_s"])
                and r["finish_reason"] in ("stop", "length") and count(usage["prompt_tokens"])
                and count(usage["completion_tokens"], 400, 400) and any(e["visible"] for e in r["events"]),
                "incomplete C4 stream")
        times = [e["s"] for e in r["events"]]
        visible = [e["s"] for e in r["events"] if e["visible"]]
        require(all(type(e["visible"]) is bool for e in r["events"])
                and all(map(duration, [r["start_s"], *times, r["end_s"]]))
                and r["start_s"] <= min(times) and times == sorted(times) and max(times) <= r["end_s"]
                and r["ttft_s"] == times[0]-r["start_s"]
                and r["max_visible_gap_s"] == max((b-a for a, b in zip(visible, visible[1:])), default=None),
                "C4 events")
        prompts.append(r["prompt_sha256"])
        streams.append({k: r[k] for k in ("ttft_s", "max_visible_gap_s", "usage")})
    wall = max(r["end_s"] for r in raw["requests"])-min(r["start_s"] for r in raw["requests"])
    require(raw["wall_s"] == wall and same(summary, dict(complete=True, wall_s=wall, streams=streams)),
            "C4 summary")


def concurrency(raw, summary):
    require(set(raw) == set(summary) == {"1", "2", "4", "8"}, "concurrency levels")
    for level, record in raw.items():
        rounds, rates, ttfts, totals = record["rounds"], [], [], []
        require(len(rounds) == 3, "concurrency rounds")
        for i, row in enumerate(rounds, 1):
            require(row["round"] == i and len(row["streams"]) == int(level), "stream count")
            total = 0
            for r in row["streams"]:
                stream(r, 256)
                require(r["wall_seconds"] <= row["wall_seconds"]+1.001e-6, "stream beyond round")
                total += r["completion_tokens"]
                ttfts.append(r["ttft_seconds"])
                rates.append(r["decode_tokens_per_second"])
            # Source rounds wall time to microseconds and the rate to 0.001.
            wall, rate = row["wall_seconds"], row["aggregate_end_to_end_tokens_per_second"]
            require(row["completion_tokens"] == total and positive(wall) and positive(rate)
                    and abs(total-rate*wall) <= .000501*wall + .000000501*rate + 1e-7, "aggregate")
            totals.append(total)
        for field, values in (("per_stream_decode_tokens_per_second", rates),
                              ("per_stream_ttft_seconds", ttfts),
                              ("aggregate_end_to_end_tokens_per_second",
                               [r["aggregate_end_to_end_tokens_per_second"] for r in rounds])):
            require(same(stats(values), record[field]), "round statistics")
        require(same(summary[level], dict(
            aggregate_tokens_s=round(median(r["aggregate_end_to_end_tokens_per_second"] for r in rounds), 3),
            stream_tokens_s=round(median(rates), 3), stream_ttft_s=round(median(ttfts), 3),
            output_tokens=totals)), "concurrency summary")


def grade_evidence(r):
    evidence.grade_evidence(r, parse)


def quality(r, summary, task, model, image, previous_finish=None):
    finish = evidence.check_window(r, previous_finish)
    q = r["request"]
    require(r["requested_model"] == model and r["task"] == task and r["model_match"] is True
            and r["runtime_image_id"] == image and same(q, dict(max_tokens=16384, task_seconds=300,
                reasoning_effort="low", temperature=0, top_p=1, seed=20261011, thinking="default", max_steps=0)),
            "quality controls")
    require(re.fullmatch("[0-9a-f]{32}", r["run_group"]) and r["checks"]
            and all(type(v) is bool for v in r["checks"].values())
            and r["observed_models"] == [model]*len(r["events"])
            and r["artefact_passed"] is all(r["checks"].values())
            and r["passed"] is (r["artefact_passed"] and r["failure"] is None)
            and duration(r["elapsed_seconds"]), "quality evidence")
    require(r["failure"] is None and r["conversation_finished"] is True and r["events"]
            and type(r["artefact_passed"]) is bool,
            "unfinished quality task")
    grade_evidence(r)
    total = prompt = reasoning = 0
    require(r["events"][-1]["finish_reason"] == "stop" and r["answer"].strip()
            and r["steps"] == len(r["events"]), "missing quality final answer")
    for i, event in enumerate(r["events"], 1):
        require(event["step"] == i, "quality step")
        reasoning += cache(event["usage"])
        prompt += event["usage"]["prompt_tokens"]
        value = event["usage"]["completion_tokens"]
        require(count(value, 1, 16384) and event["finish_reason"] in ("stop", "tool_calls"), "quality event")
        total += value
    require(same(r["usage"], dict(completion_tokens=total, prompt_tokens=prompt, reasoning_tokens=reasoning))
            and r["events"][-1]["message"]["content"] == r["answer"]
            and not r["events"][-1]["message"].get("tool_calls")
            and all(e["message"].get("tool_calls") for e in r["events"][:-1]), "quality totals")
    require(same(summary, dict(passed=r["artefact_passed"], finished=True, wall_s=r["elapsed_seconds"],
                               failure=r["failure"], tokens=total)), "quality summary")
    return finish


def needles(raw, summary):
    cases = raw["cases"]
    expected = {(d, t, q) for d in (16384, 32768, 65536, 131072) for t in range(2) for q in range(3)}
    require(same(raw["summary"], summary) and len(cases) == summary["total"] == 24, "needles")
    for r in cases:
        key = (r["depth"], r["table"], r["query"])
        require(key in expected and r["error"] is None and r["finish_reason"] == "stop"
                and r["key"] and r["code"] and re.fullmatch(r"[0-9]{8}", r["expected"])
                and r["passed"] is (r["got"] == r["expected"]) and duration(r["wall_s"])
                and count(r["prompt_tokens"]) and count(r["completion_tokens"], 1, 2048)
                and count(r["cached_prompt_tokens"], 0, r["prompt_tokens"]-1)
                and type(r["passed"]) is bool and isinstance(r["output_tail"], str), "needle identity or completion")
        expected.remove(key)
    require(sum(c["passed"] for c in cases) == summary["passed"], "needle total")
    require(summary["pass_rate"] == round(summary["passed"]/24, 4), "needle rate")
    for d in (16384, 32768, 65536, 131072):
        group = summary["depths"][str(d)]
        require(group["total"] == 6 and group["passed"] == sum(c["passed"] for c in cases if c["depth"] == d),
                "needle depth")


def fidelity(raw, summary, corpus, exchanges, model, pins):
    require(same(raw["summary"], summary) and summary["supported"] is True and summary["api_mode"] == "echo"
            and summary["corpus_sha256"] == pins["corpus_sha256"] and summary["skip_tokens"] == 32,
            "fidelity settings")
    items = corpus["short"] + [corpus["long_32k"]]
    require(len({i["id"] for i in items}) == 47 and len({i["text"] for i in items}) == 47, "NLL repeats")
    require(len(items) == len(raw["chunks"]) == len(exchanges) == 47, "NLL count")
    for i, (row, item, (q, response)) in enumerate(zip(raw["chunks"], items, exchanges)):
        require(row["id"] == item["id"] and row["category"] == item["category"]
                and row["bucket"] == ("short" if i < 46 else "long_32k"),
                "NLL chunk identity")
        echo(q, response, item["text"], model, row)
    for name, rows in (("short", raw["chunks"][:-1]), ("overall", raw["chunks"])):
        group = summary[name]
        total = sum(r["scored_tokens"] for r in rows)
        mean = sum(r["nll_sum"] for r in rows)/total
        require(same(group, dict(chunks=len(rows), non_finite=0, scored_tokens=total, mean_nll=round(mean, 6),
                                ppl=round(math.exp(min(mean, 50.)), 4), wall_s=round(sum(r["wall_s"] for r in rows), 2))),
                "NLL aggregate")
    keys = ("prompt_tokens", "scored_tokens", "mean_nll", "non_finite", "ppl", "wall_s")
    require(same(summary["long_32k"], {k: raw["chunks"][-1][k] for k in keys}), "long NLL")


def trial_result(root, run, pins, plan, meta):
    inventory = files(root, "SHA256SUMS")
    expected = {"result.json", "CARD.md", "rigmark.json", "concurrency.json", "fidelity.json", "needles.json"}
    expected.update(f"prefill-{d}.json" for d in plan["prefill_depths"])
    expected.update(f"c4-{i}.json" for i in range(4))
    expected.update(f'quality/{run["model"].replace("/", "-")}-{t}.json' for t in plan["quality_tasks"])
    require(set(inventory) == expected, "official receipt roster")
    sums = "".join(f"{h}  {name}\n" for name, h in inventory.items())
    require((root / "SHA256SUMS").read_bytes() == sums.encode() and (root / "CARD.md").stat().st_size,
            "original checksums or card")
    r = read(root / "result.json")
    for k in ("suite", "upstreams", "comparison_id", "effort"):
        require(r[k] == pins[k], k)
    require(r["errors"] == {} and r["portable"] is False and not r.get("experimental")
            and same(r["protocol"], plan) and r["model"] == run["model"] and r["trial"] == run["trial"]
            and same(r["appliance"], meta) and r["requested"] == pins["lanes"]
            and set(r["lanes"]) == set(pins["lanes"]), "incomplete or mixed suite")
    return r["lanes"]


def examine(out, pins, plan, corpus, wire):
    run, meta = read(out / "run.json"), read(out / "metadata.json")
    mode, model, trial = run["mode"], run["model"], run["trial"]
    require(run["components"] == components(), "different adapter")
    require(mode in ("smoke", "full") and run["pins"] == DIGEST and re.fullmatch("[0-9a-f]{24}", trial)
            and loopback(run["base"]) and valid_model(model),
            "fresh invocation required")
    metadata(meta, mode == "full", pins)
    seen, exchanges, bodies, chats = set(), [], [], {8192: [], 400: [], 2048: [], 256: []}
    replies, streams, turns, order = [], {}, [], []
    for path, data, body in wire:
        q = parse(data)
        if path == "/tokenize":
            parse(body)
            order.append(8)
            continue  # Replayed against the pinned generator in verify().
        require(q["model"] == model and q["temperature"] == 0, "request controls")
        if path == "/v1/completions" and q.get("echo") is True:
            order.append(1)
            exchanges.append((q, parse(body)))
        elif path == "/v1/completions":
            bodies.append(data)
            order.append(8)
            replies.append(body)
        else:
            require(path == "/v1/chat/completions", "endpoint")
            cap = q["max_tokens"]
            order.append(cap)
            if cap == 16384:
                turns.append((q, body))
                continue
            text = q["messages"][-1]["content"]
            require(text.strip() and text not in seen, "duplicate prompt")
            seen.add(text)
            streams[text] = body
            if cap == 2048:
                cache(parse(body)["usage"])
            if q["max_tokens"] == 400:
                require(q["ignore_eos"] is True and q["chat_template_kwargs"]["enable_thinking"] is False,
                        "C4 controls")
            else:
                require(q["reasoning_effort"] == "low", "effort")
            chats[q["max_tokens"]].append(q)

    def match_pairs(raw, offset, n):
        for i in range(n):
            for j, arm in enumerate(("cold", "warm_replay")):
                match_stream(replies[offset+2*i+j], model, raw[arm]["runs"][i])

    if mode == "smoke":
        require(order == [1]+[8]*4, "smoke order")
        require(not seen and len(exchanges) == 1, "unexpected smoke workload")
        score, pair = read(out / "short.json"), read(out / "pair.json")
        echo(*exchanges[0], corpus["short"][0]["text"], model, score)
        info = prefill(pair, bodies, 8192, 1, model, seen)
        match_pairs(pair, 0, 1)
        return dict(check="smoke", scored=score["scored_tokens"],
                    cold=info["cold"]["cached_tokens"], replay=info["warm_replay"]["cached_tokens"])

    root = out / "official"
    lanes = trial_result(root, run, pins, plan, meta)
    require({k: len(v) for k, v in chats.items()} == {8192: 15, 400: 16, 2048: 24, 256: 45},
            "chat request counts")
    require(order == [8192]*15 + [8]*60 + [400]*16 + [16384]*len(turns)
            + [2048]*24 + [1]*47 + [256]*45, "trial order")
    decoding = read(root / "rigmark.json")
    warnings = decode(decoding, lanes["decode"], chats[8192], trial)
    for group in decoding["decode"].values():
        for row in group["runs"]:
            match_stream(streams[row["request"]["messages"][-1]["content"]], model, row)
    require(len(bodies) == 30, "prefill coverage")
    curve = {}
    for i, depth in enumerate(plan["prefill_depths"]):
        raw = read(root / f"prefill-{depth}.json")
        curve[str(depth)] = prefill(raw, bodies[6*i:6*i+6], depth, 3, model, seen)
        match_pairs(raw, 6*i, 3)
    require(same(curve, lanes["prefill"]), "prefill summary")
    prompts = []
    require(set(lanes["c4"]) == {"warmup", "1", "2", "3"}, "C4 coverage")
    for i in range(4):
        raw = read(root / f"c4-{i}.json")
        staggered(raw, lanes["c4"][str(i) if i else "warmup"], trial, i, prompts)
        for q in chats[400][4*i:4*i+4]:
            text = q["messages"][0]["content"]
            row, = [r for r in raw["requests"] if r["prompt_sha256"] == sha(text.encode())]
            match_stream(streams[text], model, row, c4=True)
    require(sorted(prompts) == sorted(sha(q["messages"][0]["content"].encode()) for q in chats[400]),
            "C4 prompts")
    sweep = read(root / "concurrency.json")
    concurrency(sweep, lanes["concurrency"])
    offset = 0
    for width in plan["concurrency"]["levels"]:
        for rnd in sweep[str(width)]["rounds"]:
            batch = sorted(chats[256][offset:offset+width], key=lambda q: q["seed"])
            for q, row in zip(batch, rnd["streams"]):
                match_stream(streams[q["messages"][-1]["content"]], model, row)
            offset += width
    require(set(lanes["quality"]) == set(plan["quality_tasks"]), "quality coverage")
    groups = set()
    previous_finish = None
    for task in plan["quality_tasks"]:
        raw = read(root / "quality" / f"{model.replace('/', '-')}-{task}.json")
        previous_finish = quality(raw, lanes["quality"][task], task, model, meta["quality_image"], previous_finish)
        prompt = turns[0][0]["messages"][-1]["content"]
        require(prompt.strip() and prompt not in seen, "duplicate task")
        seen.add(prompt)
        match_quality(raw["events"], turns, model, raw["calls"], raw["governor_notices"])
        groups.add(raw["run_group"])
    require(not turns and len(groups) == 1, "mixed quality runs")
    needles(read(root / "needles.json"), lanes["needles"])
    fidelity(read(root / "fidelity.json"), lanes["fidelity"], corpus, exchanges, model, pins)
    return dict(check="full", trial=trial, duplicate_output_review=warnings,
                official_lanes=lanes)


def validate(root, out, pins, plan, corpus, *, replay=False):
    run = read(out / "run.json")
    wire = transport(out, run["base"])
    report = examine(out, pins, plan, corpus, wire)
    full = report["check"] == "full"
    required = {"metadata.json", "run.json", "client.log", "client.json", "client.ready", "transport"}
    required.update({"official", "quality.ready"} if full else {"short.json", "pair.json"})
    if replay:
        required.update({"exit.json", "inventory.json", "validator.log", "validator.json"})
        require(same(read(out / "validator.json"), {"returncode": 0}), "validator exit")
    require({p.name for p in out.iterdir()} == required,
            "unexpected receipt roster")
    for path in out.iterdir():
        require(not path.is_symlink() and (path.is_dir() if path.name in ("official", "transport")
                                            else path.is_file()), "irregular receipt entry")
    client = read(out / "client.json")
    # Absolute interpreter and checkout paths may change on a reviewer's machine.
    argv = client["argv"]
    suite, dest, adapter = (Path(client[key]) for key in ("suite", "out", "adapter"))
    original = command(suite, dest, run, pins, adapter)
    require(all(p.is_absolute() for p in (suite, dest, adapter, Path(argv[0])))
            and count(client["returncode"], 0, 0) and argv[1:] == original[1:]
            and (out / "client.ready").read_text() == original[4]
            and (not full or (out / "quality.ready").read_text() == str(suite / "upstream/rigmark-quality/rigmark")),
            "client exit or mode")
    # Verified upstream code never runs in this interpreter.
    argv = [sys.executable, "-IB", str(HERE / "protocol5_external.py"), "replay", str(root), str(out)]
    if replay:
        subprocess.run(argv, cwd=root, check=True, input=json.dumps(wire).encode(), stdout=sys.stderr)
    else:
        with (out / "validator.log").open("xb") as log:
            result = subprocess.run(argv, cwd=root, input=json.dumps(wire).encode(),
                                    stdout=log, stderr=subprocess.STDOUT)
        save(out / "validator.json", dict(returncode=result.returncode))
        result.check_returncode()
    return report


def seal(out, status):
    # Bind the final exit to the inventory without publishing success first.
    final = dict(status, sealed=True, success=status["collection"] and status["validation"])
    data = (json.dumps(final, allow_nan=False, indent=2) + "\n").encode()
    try:
        inventory = files(out, "inventory.json")
        require("exit.json" not in inventory, "preexisting exit record")
        inventory["exit.json"] = sha(data)
        save(out / "inventory.json", inventory)
        with (out / "exit.json").open("xb") as file:
            file.write(data)
    except BaseException as error:
        failed = dict(status, sealed=False, success=False, seal_error=type(error).__name__,
                      seal_reason=str(error))
        failed.setdefault("stage", "seal")
        if not (out / "exit.json").exists():
            save(out / "exit.json", failed)
        raise


def verify(root, out, pins, plan, corpus):
    require((out / "inventory.json").is_file() and not (out / "inventory.json").is_symlink(),
            "irregular inventory")
    require(same(read(out / "inventory.json"), files(out, "inventory.json")), "changed evidence")
    require(same(read(out / "exit.json"), dict(collection=True, validation=True, sealed=True, success=True)),
            "failed run")
    return validate(root, out, pins, plan, corpus, replay=True)


def loopback(url):
    return re.fullmatch(r"http://127\.0\.0\.1:[1-9]\d{0,4}", url or "") and int(url.split(":")[-1]) <= 65535


def valid_model(name):
    return re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*(?:/[a-zA-Z0-9_.-]+)*", name or "")


def emit(out, report):
    print(json.dumps(dict(status="evidence_checked", rankable=False,
                          source=read(out / "metadata.json")["source"],
                          inventory_sha256=checksum(out / "inventory.json"), **report), allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=["check", "smoke", "full", "verify"])
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--execute", action="store_true", help="send requests to an existing local server")
    args = parser.parse_args()
    root = args.suite.resolve()
    pins = manifest()
    plan, corpus = checkout(root, pins)
    if args.mode == "check":
        print(json.dumps(pins))
        return
    require(args.out is not None, "missing --out")
    out = args.out.resolve()
    for path in (out, args.metadata):
        if path:
            require(not any(path.resolve().is_relative_to(tree) for tree in (root, HERE.parents[1])),
                    "keep evidence and metadata outside both checkouts")
    if args.mode != "verify":
        require(args.execute and loopback(args.base_url), "explicit --execute and loopback URL required")
        require(valid_model(args.model) and args.metadata, "model and metadata required")
        meta = read(args.metadata)
        metadata(meta, args.mode == "full", pins)
        if args.mode == "full":
            image = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}",
                                             "rigmark-quality-runtime:0.4"], text=True).strip()
            require(image == meta["quality_image"], "wrong local quality image")
        os.umask(0o077)
        out.mkdir(parents=True, exist_ok=False)
        save(out / "metadata.json", meta)
        run = dict(mode=args.mode, base=args.base_url, model=args.model, trial=secrets.token_hex(12),
                   pins=DIGEST, components=components())
        save(out / "run.json", run)
        status = dict(collection=False, validation=False, success=False)
        stage = "collection"
        try:
            collect(root, out, run, pins)
            status["collection"] = True
            stage = "validation"
            checkout(root, pins)
            report = validate(root, out, pins, plan, corpus)
            status["validation"] = True
        except BaseException as error:
            status.update(stage=stage, error=type(error).__name__, reason=str(error))
            raise
        finally:
            seal(out, status)
    else:
        report = verify(root, out, pins, plan, corpus)
    emit(out, report)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, subprocess.SubprocessError) as e:
        sys.exit(f"Protocol 5 HOLD: {e}")
