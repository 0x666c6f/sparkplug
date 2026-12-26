"""Deterministic subprocesses for fixture evidence only."""
import json
import sys
import time

scenario, stage = sys.argv[1:]
if scenario == stage and stage in ("hygiene", "build", "test"):
    sys.exit(7)
if scenario == "timeout" and stage == "build":
    time.sleep(20)
if stage == "test":
    print("test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out")
if stage == "accuracy":
    print(json.dumps({"greedy_sha256": "a" * 64, "differing_prompts": 0}))
if stage == "perf":
    if scenario == "metric":
        print('{}')
    else:
        value = 110.0 if scenario != "contradictory" else float("nan")
        print(json.dumps({"decode_tok_s": value, "sampled_vram_bytes": 1000, "samples": 5}))
