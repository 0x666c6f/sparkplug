"""Evidence checks for the fixed local GB10 protocol."""

import math
import re

from contract import DIGEST, canonical, integer, matches, need, positive, sha256

DEVICE = "NVIDIA GB10"
SEEDS = [42, 43, 44, 45, 46]
ARCH = "nemochonk_nano"
# First eight BLAKE3 bytes of exactness.rs PROMPTS, in the native index order.
GX1_PROMPTS = ("""
    313e198cb491baa8 117b4c448363cd00 93142f5bd3b75b17 b49ef04bffa3dd1a
    5c2a8d0a77964b31 6e9d0d980695da09 5672f40223b13213 be9765309ce05ede
    f14eed9c16e2e19e 6666065ed4c5745c f0af8cd06fd4af5c 82a115638ca09051
    c0353aad523488bc b2e2c7420736cac4 abdb97f16ae56d73 d602bb4cde5092e0
    1e69394b01c69b08 aaeaeffb740377f5 6717d4d29c691e23 fb445da34fc35233
    7309216d1f11b260 66cda260c83d4439 3d71cbada9e60dd2 93731d483d25ba9e
    1db3b2293c736a42 811f5caad0e59482 9053f67097f407b6 a3a4a64fe5baafd2
    cdc3dce38ab8d251 33cdf496fc3729ed eec14550c5f9468e 322ad3b6e1629c9e
""").split()
PROMPT = GX1_PROMPTS[0]
# Native exactness/drift.rs requires these keys even when a value is null.
ENGINE_FIELDS = set("""
    backend profile max_context mtp_k residency mlock expert_ring serial_start router_min_k router_cum_mass
    router_unpruned_blocks no_router_pruning no_head_screen no_draft_screen no_dual_stream mtp_reuse_selection
    step_batch mtp_full_batch drafts head_audit no_telemetry precapture packed_scales cpu_affinity ram_tier ssd_cache
    ssd_cache_budget on_demand_kv vision vision_cache_next_use vision_repetition_penalty no_w2_columns prefill_fp8
""".split())
NANOSECONDS = 1_000_000_000
CLOCK_SLOP_NS = 50_000_000
MIB = 1 << 20
MEMORY_PROTOCOL = "warm-decode-nvidia-smi-v1"


def digest(value):
    return sha256(canonical(value))[7:]


def report_header(report, suite, head, artifact_path):
    target = report["target"]
    artifact = report["artifact"]
    host = report["host"]
    need(report["schema"] == "sparkplug.bench/1" and report["suite"] == suite and "incomplete" not in report and "suites" not in report and
         report["sparkplug"]["git_sha"] == head[:12] and report["sparkplug"]["features"] == "cuda=on" and report["sparkplug"]["abi"] == "2" and
         report["backend"] == target["backend"] == DEVICE and target["kind"] == "local" and
         target["judged"] is True and target["url"] is None and target["model"] is None and target["git_sha"] is None and
         artifact["recipe"] == "mxfp4" and artifact["path"] == artifact_path and
         matches(re.compile("[0-9a-f]{32}"), artifact["uuid"]) and artifact["arch"] == ARCH and
         integer(host["cpus"], 1, (1 << 64) - 1) and integer(host["mem_total_bytes"], 1, (1 << 64) - 1),
         "unmatched or incomplete GB10 report")
    identity = {key: target[key] for key in ("backend", "residency", "runtime_profile", "runtime_profile_requested")}
    need(all(type(value) is str and value and report[key] == value for key, value in identity.items()),
         "unmatched GB10 execution identity")
    return {**identity, **{key: artifact[key] for key in ("uuid", "arch", "recipe")},
            "host": {key: host[key] for key in ("cpus", "mem_total_bytes")}}


def engine_config(report, suite):
    config = report["config"]
    engine = config["engine"]
    need(config["suite"] == suite and integer(config["max_tokens"], 256, 256) and config["prompt"] == "builtin" and
         config["url"] is None and config["model"] is None and config["gate"] is (suite == "exactness") and
         type(config["temperature"]) in (int, float) and config["temperature"] == 0 and type(engine) is dict and ENGINE_FIELDS <= engine.keys() and
         engine["backend"] in ("auto", "cuda") and engine["profile"] == report["runtime_profile_requested"] and
         type(engine["drafts"]) is list and integer(engine["max_context"], 1, (1 << 32) - 1) and
         integer(engine["mtp_k"], 2, 2) and engine["no_head_screen"] is False and engine["no_draft_screen"] is False,
         "incomplete or mismatched native engine settings")
    return config


def native_criterion(report, section, gate_id, verdict):
    gates = report["gates"]
    need(type(gates) is list and len(gates) == 1, "expected one native gate")
    gate = gates[0]
    need(gate["id"] == gate_id and gate["suite"] == section and gate["verdict"] == report["verdict"] == verdict and
         type(gate["criteria"]) is list and len(gate["criteria"]) == 1, f"unmatched native {gate_id} gate")
    criterion = gate["criteria"][0]
    need(gate["why"] == criterion["why"], f"contradictory {gate_id} reason")
    return criterion


def greedy_report(report, head, artifact_path, payload):
    identity = report_header(report, "exactness", head, artifact_path)
    config = engine_config(report, "exactness")
    d = report["exactness_digests"]
    criterion = native_criterion(report, "exactness", "G-X1", "pass")
    metrics = report.get("metrics")
    need(type(metrics) is dict and all(key.startswith("exactness.") for key in metrics) and
         criterion["held"] is True and criterion["why"] is None and criterion["cmp"] == "<=" and
         all(type(value) in (int, float) and value == 0 for value in
             (criterion["value"], criterion["limit"], metrics.get("exactness.differing_prompts"))),
         "contradictory G-X1 result")
    need(config["k"] is None and "unavailable" not in d and integer(d["schema"], 1, 1) and d["suite_blake3_16"] == "200b51c892e94487" and
         report["prompt_source"] == "builtin" and report["full_head"] is True and
         type(report["screens"]) is dict and report["screens"].keys() == {"lm_head", "draft_head"} and
         report["screens"]["lm_head"] is False and report["screens"]["draft_head"] is True and
         integer(report["differing_prompts"], 0, 0) and
         report["mode"] == "speculative" and integer(report["k"], 2, 2) and integer(report["max_tokens"], 256, 256) and
         integer(report["tokens_compared"], 8192, 8192), "unestablished G-X1 acceptance")
    execution, artifact = d["execution"], d["artifact"]
    need(all(execution[key] == identity[key] for key in ("backend", "residency", "runtime_profile", "runtime_profile_requested")) and
         all(artifact[key] == identity[key] for key in ("uuid", "arch", "recipe")) and
         integer(execution["max_k"], 2, 255) and integer(execution["max_context"], 1, config["engine"]["max_context"]) and
         matches(DIGEST, artifact["index_blake3"]) and matches(DIGEST, payload) and artifact["payload_blake3"] == payload and
         integer(artifact["header_crc32c"], 0, (1 << 32) - 1), "unmatched G-X1 execution identity")
    rows = report["prompts"]
    need(type(rows) is list and len(rows) == 32, "missing greedy rows")
    ordered = {}
    for row in rows:
        index = row["prompt"]
        digests = [row["input_ids_blake3"], row["greedy_ids_blake3"]]
        need(integer(index, 0, 31) and index not in ordered and all(matches(DIGEST, value) for value in digests) and
             row["identical"] is True and integer(row["tokens"], 256, 256) and row["first_difference"] is None and
             row["prompt_blake3_16"] == GX1_PROMPTS[index] and integer(row["prompt_tokens"], 1, execution["max_context"]),
             "invalid greedy row")
        ordered[index] = [row["prompt_tokens"], *digests]
    return {"greedy_sha256": digest([ordered[i] for i in range(32)]), "differing_prompts": 0, "identity": identity,
            "gx1_settings_sha256": digest([artifact, execution, config["engine"], identity["host"]])}


def check_device(output, uuid):
    fields = [part.strip() for part in output.strip().split(b",")]
    need(fields == [b"0", uuid.encode("ascii"), DEVICE.encode("ascii")], "unknown or mismatched GB10 device")


def memory_sample(output, start_ns, end_ns, uuid):
    fields = [part.strip() for part in output.strip().split(b",")]
    need(len(fields) == 4 and fields[0] == b"0" and fields[1] == uuid.encode("ascii") and
         fields[2] == DEVICE.encode("ascii") and matches(re.compile("[0-9]+"), fields[3].decode("ascii")) and
         integer(start_ns, 1, (1 << 63) - 1) and integer(end_ns, start_ns + 1, start_ns + NANOSECONDS),
         "unknown or mismatched GB10 memory telemetry")
    used_bytes = int(fields[3]) * MIB
    need(integer(used_bytes, 1, 1 << 50), "GB10 memory observation must be positive")
    return {"start_ns": start_ns, "end_ns": end_ns, "bytes": used_bytes, "device_uuid": uuid}


def memory_coverage(windows, samples, uuid):
    need(5 <= len(samples) <= 7200, "insufficient warm decode memory observations")
    seen = []
    previous_end = 0
    for sample in samples:
        start, end = sample["start_ns"], sample["end_ns"]
        need(integer(start, previous_end + 1, (1 << 63) - 1) and integer(end, start + 1, min(start + NANOSECONDS, (1 << 63) - 1)) and
             integer(sample["bytes"], 1, 1 << 50) and sample["bytes"] % MIB == 0 and sample["device_uuid"] == uuid,
             "invalid or overlapping memory observations")
        previous_end = end
    for start, end in windows:
        inside = [sample for sample in samples if start <= sample["start_ns"] < sample["end_ns"] <= end]
        need(inside, "missing warm decode memory coverage")
        left = [start, *(sample["start_ns"] for sample in inside)]
        right = [*(sample["end_ns"] for sample in inside), end]
        need(all(b - a <= 2 * NANOSECONDS for a, b in zip(left, right)), "gap in warm decode memory coverage")
        seen.extend(inside)
    return {"protocol": MEMORY_PROTOCOL, "sampled_vram_bytes": max(sample["bytes"] for sample in seen), "samples": seen}


def agrees(expected, value):
    return type(value) in (float, int) and 0 <= value <= 1e15 and math.isclose(value, expected, rel_tol=1e-8, abs_tol=1e-9)


def decode_report(report, head, artifact_path, exactness_identity, samples, uuid):
    identity = report_header(report, "decode", head, artifact_path)
    config = engine_config(report, "decode")
    criterion = native_criterion(report, "decode-k2", "G-D1", "not_judged")
    need(criterion["held"] is None and type(criterion["why"]) is str and criterion["why"].strip() and
         criterion["cmp"] == ">=" and criterion["limit"] == 110, "unexpected G-D1 criterion")
    for source in (report, config):
        need(source["seeds"] == SEEDS and all(type(seed) is int for seed in source["seeds"]) and
             integer(source["warm_passes"], 5, 5), "unexpected decode pass configuration")
    need(identity == exactness_identity and integer(report["k"], 2, 2) and
         type(report["temperature"]) in (float, int) and report["temperature"] == 0 and
         report["mode"] == "speculative" and report["lossless_k0"] is False and integer(report["concurrency"], 1, 1) and
         integer(report["max_tokens"], 256, 256) and report["prompt_source"] == "builtin" and report["prompt_blake3_16"] == PROMPT and
         config["record_decode_evidence"] is True and config["k"] == [2] and type(config["k"][0]) is int,
         "unexpected decode protocol")
    passes = report["passes"]
    need([row["kind"] for row in passes] == ["cold", *(["warm"] * 5)], "missing or extra decode pass")
    prompt = report["timed_input_ids"]
    need(type(prompt) is list and integer(len(prompt), 1, 1024) and all(integer(token, 0, (1 << 32) - 1) for token in prompt) and
         integer(report["prompt_tokens"], len(prompt), len(prompt)), "missing timed prompt identity")

    started, elapsed = report["started_unix"], report["elapsed_s"]
    need(integer(started, 1, ((1 << 63) - 1) // NANOSECONDS - 1802) and positive(elapsed) and elapsed <= 1800, "missing or invalid stamped run duration")
    # Started::stamp floors the Unix start. Passes use an elapsed monotonic
    # timer plus wall-clock endpoints. Allow 50 ms for their boundary reads.
    earliest_start = started * NANOSECONDS
    latest_start = earliest_start + NANOSECONDS - 1
    elapsed_ns = round(elapsed * NANOSECONDS)
    total_serial = 0
    warm, generated, windows = [], [], []
    previous_end = 0
    for index, (row, seed) in enumerate(zip(passes, [SEEDS[0], *SEEDS])):
        need(integer(row["pass"], index, index) and integer(row["seed"], seed, seed) and
             row["mode"] == "speculative" and integer(row["k"], 2, 2) and row["runtime_profile"] == identity["runtime_profile"] and
             integer(row["completion_tokens"], 256, 256) and integer(row["prompt_tokens"], len(prompt), len(prompt)) and
             row["tokens_counted"] is True and row["finish"] == "length" and
             integer(row["cached_tokens"], 0, len(prompt) if index else min(63, len(prompt))), "incomplete or mismatched timed pass")
        ids = row["timed_ids"]
        need(type(ids) is list and len(ids) == 256 and all(integer(token, 0, (1 << 32) - 1) for token in ids),
             "missing exact timed token IDs")
        generated.append(ids)
        total, ttft = row["total_s"], row["ttft_ms"]
        need(positive(total) and total <= 1800 and type(ttft) in (float, int) and 0 <= ttft < total * 1000 and ttft / 1000 < total,
             "invalid raw decode timings")
        decode_s = total - ttft / 1000
        rate, inclusive = 255 / decode_s, 256 / total
        need(agrees(rate, row["decode_tok_s"]) and agrees(inclusive, row["tok_s_incl_ttft"]), "contradictory raw decode rate")
        start, end = row["decode_window_unix_ns"]
        need(integer(start, previous_end + 1, (1 << 63) - 1) and integer(end, start + 1, (1 << 63) - 1) and
             abs(end - start - decode_s * NANOSECONDS) <= CLOCK_SLOP_NS, "unmatched warm decode clock")
        pass_start = start - round(ttft * 1_000_000)
        need(pass_start >= previous_end - CLOCK_SLOP_NS, "overlapping decode passes")
        # All six passes must fit the same fractional start within the stamped second.
        earliest_start = max(earliest_start, end - elapsed_ns - CLOCK_SLOP_NS)
        latest_start = min(latest_start, pass_start + CLOCK_SLOP_NS)
        previous_end = end
        total_serial += total
        if index:
            warm.append((rate, inclusive, ttft))
            windows.append((start, end))
        else:
            cold = {"ttft_ms": ttft, "tok_s_incl_ttft": inclusive}
    need(total_serial * NANOSECONDS <= elapsed * NANOSECONDS + CLOCK_SLOP_NS, "serial passes exceed reported run duration")
    need(earliest_start <= latest_start, "decode windows have no common run start")
    names = ("decode_tok_s", "tok_s_incl_ttft", "ttft_ms")
    means = {name: sum(column) / len(warm) for name, column in zip(names, zip(*warm))}
    need(all(agrees(value, report["warm_mean"][key]) for key, value in means.items()) and
         agrees(means["tok_s_incl_ttft"], criterion["value"]),
         "contradictory warm throughput")
    metrics = report.get("metrics")
    need(type(metrics) is dict and all(key.startswith("decode-k2.") for key in metrics), "unexpected decode metrics section")
    for phase, values in (("cold", cold), ("warm", means)):
        for key, value in values.items():
            need(agrees(value, metrics.get(f"decode-k2.{phase}.{key}")), f"contradictory {phase} {key}")
    return {"decode_tok_s": means["decode_tok_s"], "timed_sha256": digest([prompt, generated]), "execution_sha256": digest([identity, config]),
            "memory": memory_coverage(windows, samples, uuid)}


def check_timed_baseline(perf, baseline):
    need(perf["timed_sha256"] == baseline["timed_sha256"], "timed decode tokens differ from frozen baseline")
    need(perf["execution_sha256"] == baseline["execution_sha256"] and perf["memory"]["protocol"] == baseline["memory"]["protocol"],
         "timed execution or sampler differs from baseline")


def baseline_reports(gpu):
    baseline = gpu["baseline"]
    exact = greedy_report(baseline["exactness"], baseline["sha"], gpu["artifact"], gpu["payload_blake3"])
    perf = decode_report(baseline["decode"], baseline["sha"], gpu["artifact"], exact["identity"], baseline["samples"], gpu["device_uuid"])
    return {**perf, "greedy_sha256": exact["greedy_sha256"], "gx1_settings_sha256": exact["gx1_settings_sha256"], "sampled_vram_bytes": perf["memory"]["sampled_vram_bytes"]}
