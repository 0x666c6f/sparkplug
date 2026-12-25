"""A stand-in for a Sparkplug server, for the tests of this directory (standard library only).

It serves GET /v1/models, GET /metrics and POST /v1/chat/completions (SSE or one JSON answer), and "decodes" in
steps like the engine: every step verifies K drafts, accepts some of them by a fixed pattern, and counts both in
the series that /metrics prints. What it says depends only on the request, so two engines with different K
give the same answers, as the real ones do.

    with FakeSparkplug(k=2, pattern=(2, 1, 0)) as fake:
        ... fake.url, fake.requests, fake.steps_of(prompt) ...

Words in a prompt that change what happens: `LONG` (an answer of 1,000 tokens), `FAIL` (HTTP 500), `DROP` (a
stream that ends without [DONE]).
"""
import hashlib
import http.server
import json
import threading


def answer_tokens(messages, temperature, seed):
    """The tokens of the answer to a conversation: a function of all of it, and of the seed if it is sampled."""
    text = json.dumps(messages, sort_keys=True) + (f"|{seed}|{temperature}" if temperature else "")
    digest = hashlib.sha256(text.encode()).hexdigest()
    last = messages[-1]["content"]
    n = 1000 if "LONG" in last else 5 + int(digest[:4], 16) % 20
    return [f"{digest[:6]}-{i} " for i in range(n)]


class FakeSparkplug:
    def __init__(self, k=2, pattern=(2, 1, 0), source="mtp", k_of_step=None, by_shape=True, totals=True, usage=True, mtp_k=None,
                 one_token_chunks=False, step_delay=0.0):
        self.k, self.pattern, self.source, self.k_of_step = k, pattern, source, k_of_step
        self.by_shape, self.totals, self.usage, self.one_token_chunks, self.step_delay = by_shape, totals, usage, one_token_chunks, step_delay
        self.mtp_k = k if mtp_k is None else mtp_k
        self.lock = threading.Lock()
        self.requests = []  # the bodies of POST /v1/chat/completions, in the order they came
        self.steps = {}  # (k, source) -> [steps, drafted by position, accepted by position]
        self.log = []  # (key of the request, k, accepted) of every step
        self.decode_tokens = 0
        self.scrapes = 0
        self.active = self.peak = 0
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def do_GET(self):
                fake.get(self)

            def do_POST(self):
                fake.post(self)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.httpd.shutdown()
        self.httpd.server_close()

    # ---- what a test asks afterwards

    def steps_of(self, text):
        """(k, accepted) of every step of the requests whose last user message holds `text`."""
        with self.lock:
            return [(k, acc) for key, k, acc in self.log if text in key]

    def prompts(self):
        with self.lock:
            return [r["messages"][-1]["content"] for r in self.requests]

    # ---- the engine

    def decode(self, key, tokens):
        """The chunks of an answer, one a step, and their counts in the series."""
        chunks, at, step = [], 0, 0
        while at < len(tokens):
            k = self.k_of_step(step) if self.k_of_step else self.k
            accepted = min(self.pattern[step % len(self.pattern)], k, len(tokens) - at - 1)
            chunks.append(tokens[at:at + 1 + accepted])
            at += 1 + accepted
            with self.lock:
                cell = self.steps.setdefault((k, self.source if k else "none"), [0, [0] * 7, [0] * 7])
                cell[0] += 1
                for p in range(k):
                    cell[1][p] += 1
                    cell[2][p] += p < accepted
                self.decode_tokens += 1 + accepted
                self.log.append((key, k, accepted))
            step += 1
        return chunks

    def metrics(self):
        with self.lock:
            self.scrapes += 1
            out = ["# HELP sparkplug_telemetry_enabled Whether telemetry is on.", "# TYPE sparkplug_telemetry_enabled gauge", "sparkplug_telemetry_enabled 1"]
            steps = sum(c[0] for c in self.steps.values())
            if self.by_shape:
                out += ["# HELP sparkplug_decode_step_by_shape_seconds One decode step of one slot.", "# TYPE sparkplug_decode_step_by_shape_seconds histogram"]
                for (k, source), (n, _, _) in sorted(self.steps.items()):
                    labels = f'streams="1",k="{k}",source="{source}"'
                    out += [f'sparkplug_decode_step_by_shape_seconds_bucket{{{labels},le="+Inf"}} {n}',
                            f"sparkplug_decode_step_by_shape_seconds_sum{{{labels}}} {n * 0.017}",
                            f"sparkplug_decode_step_by_shape_seconds_count{{{labels}}} {n}"]
                for name, which in (("draft_tokens_total", 1), ("draft_tokens_accepted_total", 2)):
                    out.append(f"# TYPE sparkplug_{name} counter")
                    for (k, source), cell in sorted(self.steps.items()):
                        out += [f'sparkplug_{name}{{streams="1",k="{k}",source="{source}",position="{p}"}} {cell[which][p]}' for p in range(k)]
            if self.totals:
                for name, which in (("mtp_drafted_total", 1), ("mtp_accepted_total", 2)):
                    out.append(f"# TYPE sparkplug_{name} counter")
                    out += [f'sparkplug_{name}{{position="{p}"}} {sum(c[which][p] for (_, s), c in self.steps.items() if s == "mtp")}' for p in range(7)]
                out.append(f"sparkplug_decode_step_seconds_count {steps}")
            out += [f"sparkplug_decode_tokens_total {self.decode_tokens}", f"sparkplug_mean_accepted_tokens {self.decode_tokens / steps if steps else 0}",
                    "sparkplug_decode_tokens_per_second 100", ""]
            return "\n".join(out)

    # ---- HTTP

    def send(self, h, status, body, kind="application/json"):
        data = body if isinstance(body, bytes) else body.encode()
        h.send_response(status)
        h.send_header("Content-Type", kind)
        h.send_header("Content-Length", str(len(data)))
        h.end_headers()
        h.wfile.write(data)

    def get(self, h):
        if h.path == "/v1/models":
            x = {"arch": "fake", "recipe": "none", "artifact_uuid": "00000000-0000-0000-0000-000000000000", "mtp_k": self.mtp_k, "max_concurrency": 8}
            self.send(h, 200, json.dumps({"object": "list", "data": [{"id": "fake-model", "object": "model", "x_sparkplug": x}]}))
        elif h.path == "/metrics":
            self.send(h, 200, self.metrics(), "text/plain; version=0.0.4")
        else:
            self.send(h, 404, json.dumps({"error": {"message": "not found"}}))

    def post(self, h):
        body = json.loads(h.rfile.read(int(h.headers.get("Content-Length", 0))))
        if h.path != "/v1/chat/completions":
            self.send(h, 404, json.dumps({"error": {"message": "not found"}}))
            return
        with self.lock:
            self.requests.append(body)
            self.active += 1
            self.peak = max(self.peak, self.active)
        left = []

        def leave():
            """The request is no longer active. Called before its last bytes are sent: a client that has read them may
            send its next request before this thread runs again, and the two would count as side by side."""
            if not left:
                left.append(True)
                with self.lock:
                    self.active -= 1

        try:
            self.complete(h, body, leave)
        finally:
            leave()

    def complete(self, h, body, leave):
        last = body["messages"][-1]["content"]
        if "FAIL" in last:
            leave()
            self.send(h, 500, json.dumps({"error": {"message": "the engine failed", "type": "server_error"}}))
            return
        tokens = answer_tokens(body["messages"], body.get("temperature", 0), body.get("seed"))
        budget = body.get("max_tokens") or len(tokens)
        finish = "length" if len(tokens) > budget else "stop"
        tokens = tokens[:budget]
        chunks = self.decode(last, tokens)
        usage = {"prompt_tokens": sum(len(m["content"].split()) for m in body["messages"]), "completion_tokens": len(tokens),
                 "total_tokens": 0, "prompt_tokens_details": {"cached_tokens": 0}}
        if not body.get("stream"):
            answer = {"object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(tokens)}, "finish_reason": finish}]}
            if self.usage:
                answer["usage"] = usage
            leave()
            self.send(h, 200, json.dumps(answer))
            return
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream")
        h.send_header("Connection", "close")
        h.end_headers()
        h.close_connection = True

        def event(obj):
            h.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            h.wfile.flush()

        event({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
        if self.one_token_chunks:
            chunks = [[t] for c in chunks for t in c]
        for n, chunk in enumerate(chunks):
            if "DROP" in last and n == 2:
                return
            if self.step_delay:
                threading.Event().wait(self.step_delay)
            event({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "".join(chunk)}, "finish_reason": None}]})
        event({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        if self.usage and (body.get("stream_options") or {}).get("include_usage"):
            event({"object": "chat.completion.chunk", "choices": [], "usage": usage})
        leave()
        h.wfile.write(b"data: [DONE]\n\n")
