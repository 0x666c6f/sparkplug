"""Subprocess entry points for the separate checkout. No network during replay."""
import ast
import difflib
import hashlib
import inspect
import io
import json
import os
from pathlib import Path, PurePosixPath
import sys
from types import SimpleNamespace
from unittest.mock import patch
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocol5_quality as evidence  # noqa: E402
sys.path.pop(0)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def same(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def count(n, low, high=2**32-1):
    return type(n) is int and low <= n <= high


def cache(usage):
    n, m = usage["prompt_tokens"], usage["completion_tokens"]
    require(count(n, 1) and count(m, 1) and count(usage["total_tokens"], n+m, n+m)
            and count(usage["prompt_tokens_details"]["cached_tokens"], 0, n-1), "cache")


class EditableFiles:
    """Path operations used by the pinned editor and governor, with no disk access."""
    def __init__(self, spec):
        self.data = {name: spec["files"][name].encode() for name in spec["editable"]}

    def resolve(self):
        return PurePosixPath("/in-memory")

    def __truediv__(self, name):
        def write(text):
            require(name in self.data, "unlisted edit")
            self.data[name] = text.encode()
            return len(text)

        return SimpleNamespace(
            exists=lambda: name in self.data, is_symlink=lambda: False,
            resolve=lambda: self.resolve() / name,
            stat=lambda: SimpleNamespace(st_size=len(self.data[name])),
            read_bytes=lambda: self.data[name],
            read_text=lambda: io.StringIO(self.data[name].decode(), newline=None).read(),
            parent=SimpleNamespace(mkdir=lambda **_kwargs: None), write_text=write)

    def verify(self, row, spec):
        require(isinstance(row["changes"], dict) and set(row["changes"]) == set(spec["editable"]),
                "editable file roster")
        tests = {"python-expiry": "test_expiry.py", "node-idempotency": "store.test.js",
                 "go-worker-pool": "pool_test.go", "go-transfer-ledger": "transfer_test.go"}
        for name in spec["editable"]:
            before, after = spec["files"][name], (self / name).read_text()
            diff = difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                        "original/"+name, "candidate/"+name)
            require(same(row["changes"][name], dict(sha256=sha(after.encode()), diff="".join(diff))),
                    "unexplained file change or digest: "+name)
            if name == tests.get(row["task"]):
                require(row["checks"]["regression_test_added"] is (len(after) > len(before)+20),
                        "recorded regression test")


def replay_turns(row, requests, editor, governor):
    """Check turn boundaries against the pinned governor using the replayed editable bytes."""
    initial = governor.digest()
    offset = 0
    require(len(requests) == len(row["events"]), "quality turn count")
    for step, event in enumerate(row["events"], 1):
        tools = event["message"].get("tool_calls") or []
        if not tools:
            require(step == len(requests), "turn after final answer")
            break
        require(step < len(requests), "missing final turn")
        notice = None
        for tool in tools:
            call = row["calls"][offset]
            offset += 1
            function = tool.get("function", {})
            require(call["name"] == function.get("name", "")
                    and call["arguments"] == function.get("arguments", "{}"), "quality edit identity")
            if call["name"] in ("write_file", "apply_patch"):
                # Only these two pinned in-memory operations are allowed. Never
                # invoke submitted code, run_tests, format_go or a shell.
                result = editor.call(call["name"], call["arguments"])
                require(same(result, call["result"]), "edit result")
            reminder, stop = governor.observe(call)
            require(not stop, "mandatory governor stop")
            notice = reminder or notice
        reminder, stop = governor.exploration(step, governor.digest() != initial)
        require(not stop, "mandatory exploration stop")
        notice = reminder or notice
        # The parent binds every assistant and tool result to the raw exchanges.
        boundary = len(requests[step-1]["messages"]) + 1 + len(tools)
        expected = [dict(role="user", content=notice)] if notice else []
        following = requests[step]["messages"]
        require(len(following) >= boundary and same(following[boundary:], expected), "governor reminder turn")
    require(offset == len(row["calls"]) and same(governor.notices, row["governor_notices"]),
            "governor notice record")


parse = json.loads


def replay_inputs(bench, prompts, wire, model, depths, pairs, comparison):
    """Recreate each ID list offline with RigMark and the original tokenizer replies."""
    events = [(path, parse(data), body) for path, data, body in wire
              if path == "/tokenize" or (path == "/v1/completions" and not parse(data).get("echo"))]
    require(len(events) == 4*len(depths)*pairs, "tokenizer coverage")

    class Recorded:
        def json(self, path, payload):
            route, request, body = events.pop(0)
            require(route == path == "/tokenize" and same(request, payload), "tokenizer input")
            response = parse(body)
            require(not response.get("error") and isinstance(response["tokens"], list)
                    and all(count(v, 0) for v in response["tokens"]), "tokenizer reply")
            return response

    for depth in depths:
        for i in range(1, pairs+1):
            nonce = bench.nonce(comparison, "prefill", depth, i)
            ids = bench.exact_token_ids(Recorded(), model, depth, prompts["prefill_unit"], nonce)
            for _ in range(2):
                route, q, _body = events.pop(0)
                require(route == "/v1/completions" and ids == q["prompt"], "prefill token IDs")
    require(not events, "extra tokenizer data")


def replay_chat(out, bench, plan, pins, run, prompts, wire):
    """Only during offline validation. Never redirect any measured workload."""
    import field_guide
    import needles as lookup
    from quality_suite import cli

    model, base = run["model"], run["base"]
    official = out / "official"
    chats = [(parse(data), body) for path, data, body in wire if path == "/v1/chat/completions"]
    sweep = plan["concurrency"]
    expected = []
    for c in sweep["levels"]:
        for i in range(1, sweep["rounds"]+1):
            for j in range(c):
                nonce = bench.nonce(pins["comparison_id"], "concurrency", sweep["workload"], c, i, j+1)
                text = prompts["workloads"][sweep["workload"]]
                expected.append(bench.build_chat_payload(model, prompts["system"],
                                f"Request nonce: {nonce}\n\n{text}", sweep["output"], sweep["seed"]+j,
                                {"reasoning_effort": pins["effort"]}))
    # Replies can arrive out of order within a round, never across a barrier.
    actual = [q for q, _ in chats if q["max_tokens"] == sweep["output"]]

    def ordered(rows):
        return sorted(json.dumps(r, sort_keys=True) for r in rows)

    start = 0
    for c in sweep["levels"]:
        for _ in range(sweep["rounds"]):
            require(ordered(expected[start:start+c]) == ordered(actual[start:start+c]), "sweep requests")
            start += c

    c4 = [q for q, _ in chats if q["max_tokens"] == plan["c4"]["output"]]
    for i in range(4):
        captured = []

        def capture(req, **kwargs):
            captured.append(parse(req.data))
            return io.BytesIO()

        # Ask the pinned generator for the roster without network or timed waits.
        clock = SimpleNamespace(monotonic=lambda: 0., sleep=lambda _: None)
        with patch.object(field_guide, "time", clock), patch.object(urllib.request, "urlopen", capture):
            roster = field_guide.capture(base, model, "", f'{run["trial"]}-{i}', plan["c4"], False)
        recorded = read(official / f"c4-{i}.json")["requests"]
        require(ordered(captured) == ordered(c4[4*i:4*i+4]) and
                [r["prompt_sha256"] for r in roster["requests"]] == [r["prompt_sha256"] for r in recorded],
                "C4 request roster")

    # Use original answers, including thinking and all digits before the saved tail.
    replies = [(q, body) for q, body in chats if q["max_tokens"] == plan["needles"]["max_tokens"]]
    saved = read(official / "needles.json")
    ticks = iter(t for case in saved["cases"] for t in (0., 0., case["wall_s"]))

    def recorded_answer(req, **kwargs):
        request, response = replies.pop(0)
        require(same(parse(req.data), request), "needle request")
        data = parse(response)
        require(data["model"] == model and len(data["choices"]) == 1, "needle model")
        require(lookup.strip_thinking(data["choices"][0]["message"]["content"]), "missing needle answer")
        cache(data["usage"])
        return io.BytesIO(response.encode())

    with patch.object(lookup, "time", SimpleNamespace(monotonic=lambda: next(ticks))), \
            patch.object(urllib.request, "urlopen", recorded_answer):
        _, replayed = lookup.run_needles(base, model, "", read(out / "metadata.json")["context_limit"],
                                        pins["effort"], plan["needles"])
    require(not replies and same(replayed, saved), "needle evidence or grade")
    suite_id = cli.suite_hash()
    # Read the fixed system message as data from the pinned function. Do not
    # instantiate a workspace, execute submissions or embed the suite's prompt.
    tree = ast.parse(inspect.getsource(cli.run_task))
    initial, = [node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "messages" for t in node.targets)]
    system = ast.literal_eval(initial.elts[0])
    questions = [q for q, _ in chats if q["max_tokens"] == plan["task_output_cap"]]
    previous_finish = None
    for task in plan["quality_tasks"]:
        row = read(official / "quality" / f"{model.replace('/', '-')}-{task}.json")
        require(row["task"] == task, "quality record identity")
        previous_finish = evidence.check_window(row, previous_finish)
        first = [system, dict(role="user", content=cli.tasks.TASKS[task]["prompt"])]
        require(same(questions[0]["messages"], first), "quality task input")
        spec = cli.tasks.TASKS[task]
        workspace = EditableFiles(spec)
        box = cli.tools.ToolBox(task, workspace, None)
        governor = cli.governor.Governor(task, workspace, spec["editable"])
        replay_turns(row, questions[:len(row["events"])], box, governor)
        workspace.verify(row, spec)
        evidence.check_originals(task, spec)
        evidence.grade_evidence(row)
        definitions = box.definitions
        for event in row["events"]:
            q = questions.pop(0)

            def capture_quality(req, **kwargs):
                require(same(parse(req.data), q), "quality request controls")
                return io.BytesIO(b"{}")

            with patch.object(urllib.request, "urlopen", capture_quality):
                cli.completion(base + "/v1", model, q["messages"], definitions, "none", 1,
                               pins["effort"], "default", plan["task_output_cap"])
        task_id = sha(json.dumps(cli.tasks.TASKS[task], sort_keys=True).encode())
        require(row["suite_sha256"] == suite_id and row["task_sha256"] == task_id, "quality identity")
        if row["acceptance"] is None:
            if task in ("stock-transfer", "payment-recovery", "ticket-routing"):
                # Only the three pinned in-memory state machines. No file, shell or runtime tools.
                allowed = {"stock_read", "stock_transfer", "payment_submit", "payment_lookup",
                           "ticket_search", "ticket_update"}
                require(all(d["function"]["name"] in allowed for d in definitions), "unexpected simulator tools")
                box.calls = []
                for call in row["calls"]:
                    box.call(call["name"], call["arguments"])
                require(same(box.calls, row["calls"]), "simulator call evidence")
            else:
                # The remaining pure graders inspect the saved transcript and final text.
                box.calls = row["calls"]
            require(same(box.grade(row["answer"]), row["checks"]), "quality check roster or outcome")
    require(not questions, "quality requests")


def main():
    _, mode, checkout, folder = sys.argv
    root, out = Path(checkout), Path(folder)
    run = read(out / "run.json")
    pins = read(Path(__file__).with_name("protocol5.json"))
    plan = read(root / "protocol.json")
    perf = root / "upstream/rigmark"
    sys.path[:0] = [str(perf), str(root), str(root / "upstream/rigmark-quality")]
    import bench
    prompts, _ = bench.load_prompts(perf / "prompts.json")
    if mode == "smoke":
        require(run["mode"] == "smoke" and os.environ.get("SPARKPLUG_ENDPOINT") == run["base"]
                and os.environ.get("SPARKPLUG_CAPTURE") == str(out / "transport")
                and type(urllib.request._opener).__name__ == "OpenerDirector"
                and (out / "client.ready").read_text() == str(Path(__file__)),
                "only use the adapter with --execute")
        import fidelity
        settings = plan["fidelity"]
        text = read(root / settings["corpus"])["short"][0]["text"]
        base, model = run["base"], run["model"]
        score = fidelity._score_chunk(base, model, "", text, settings["skip_tokens"],
                                      api_mode="echo", timeout=settings["timeout_s"])
        with (out / "short.json").open("x") as f:
            json.dump(score, f, allow_nan=False)
        pair = bench.run_prefill(bench.Client(base, "", 1800), model, prompts, [8192], 1, pins["comparison_id"])
        with (out / "pair.json").open("x") as f:
            json.dump(pair["8192"], f, allow_nan=False)
        return
    require(mode == "replay", "unknown action")

    def reject_network(*args, **kwargs):
        raise ValueError("unexpected network call during offline validation")

    urllib.request.urlopen = reject_network
    wire = json.load(sys.stdin)
    full = run["mode"] == "full"
    replay_inputs(bench, prompts, wire, run["model"], plan["prefill_depths"] if full else [8192],
                  plan["prefill_pairs"] if full else 1, pins["comparison_id"])
    if full:
        from leaderboard import decode5
        decode5.validate(out / "official", read(out / "official/result.json"))
        replay_chat(out, bench, plan, pins, run, prompts, wire)


if __name__ == "__main__":
    main()
