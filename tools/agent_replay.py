#!/usr/bin/env python3
"""Replays recorded agent sessions against two servers by turns, and compares what the prefix cache kept.

The sessions are those of TraceBench Agentic 1.0.0 (https://github.com/ParticleAI/tracebench, Apache-2.0): how long each
call of a coding agent was, what it shared with the call before, how much it wrote and how long the agent then waited for
its tools. They are downloaded at a pinned commit, checked, and kept outside the repository. Their prompts are random
token ids, made here by the rule of docs/FORMAT.md there. So **nothing here says how good the answers are, how many drafts
are accepted or how fast the server writes a real answer**, and a part of the sessions, played by this script, is **not a
TraceBench score**.

Each arm is a command that starts a server which says `listening on HOST:PORT` on stderr, as `sparkplug serve` does. Every
leg has a server of its own, so each starts with an empty cache, and the arms take turns: A, B, A, B.

    python3 tools/agent_replay.py --out results/replay --clients 1,4,8 --seconds 600 \\
        --arm before "old/sparkplug serve nano.splug --port 0" \\
        --arm after "new/sparkplug serve nano.splug --port 0" \\
        --hint after '{"prompt_cache_key": "{session}", "prompt_cache_retention": "1h"}'

`--hint` adds fields to the calls of an arm's main conversations. What a server does with requests that ask to be kept
shows only if somebody asks; TraceBench's own requests do not. Sub-agents never get them.

`--workload sessions` has one conversation per client. `--workload forks` has main conversations that wait while two to
five sub-agents work (three such cases fit into 128,000 tokens; clients that play the same one have other ids). A cache
loses something only where there are more conversations than slots: with `--episodes 1` four clients have twelve in all, so
let them go on to a next case, or serve with fewer slots.

`--tails`: TraceBench ends each prompt with up to 63 ids that the next one does not repeat. The next prompt of a real agent
repeats the whole of the last one, and Sparkplug tells by that whether a conversation goes on: with `private` tails, to the
letter TraceBench's ids, each turn counts as a new conversation and takes another slot. `carried`, the default, lets the next
prompt repeat them. Lengths and shared blocks of 64 are the same either way.

While a leg runs, `/metrics` is asked for every `--scrape` seconds, since a server only remembers for about a minute why its
streams paused. The page before a leg and the one after it are kept beside its log, as `NAME.before.prom` and `.after.prom`.

`--dry-run` says what would be sent and starts nothing. Exit status: 0 if every leg ran, no call failed and
there was something to compare, 1 if not, 2 if the options or the data are wrong.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import http.client
import io
import json
import math
import os
import random
import re
import shlex
import signal
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path

COMMIT = "14cecc7c0c2f8a08d013eb9d9850755b3d011932"
SOURCE = f"https://raw.githubusercontent.com/ParticleAI/tracebench/{COMMIT}/"
MANIFEST_SHA256 = "d848fc632a68d7b41655b035c60a395ef6b85dcda30271cbff31967cc30686d3"  # it has those of the windows
FORKS_SHA256 = "e33a2d9920edba1d453fd4f10865cd85ba28e10fe58943f971d2036845dee88f"
MOST_BYTES = 16 << 20
"""No file is larger, unpacked or not."""

SEED = 20261217
BLOCK = 64
FIRST_ID, IDS = 1000, 29_000
"""The ids of the prompts: from 1,000 on, behind the control tokens, up to 29,999."""

NOT_A_SCORE = "A part of TraceBench Agentic 1.0.0, played by agent_replay.py: not a TraceBench score."
SAYS_NOTHING = "The prompts are random ids: draft acceptance, decode speed and answers are not those of real work."
LATE_MS = 100
"""A call that this script sends later than this says something about the script."""


class Stop(Exception):
    """Why nothing can be measured."""


# --- The sessions --------------------------------------------------------------------------------


def fetch(name: str, sha256: str, cache: Path) -> bytes:
    """A file of the data set, from the cache or the network; only with the checksum it had when this was written."""
    kept = cache / COMMIT / name
    for data in (kept.read_bytes() if kept.exists() else None, "network"):
        if data == "network":
            try:
                with urllib.request.urlopen(SOURCE + name, timeout=60) as answer:
                    data = answer.read(MOST_BYTES + 1)
            except OSError as e:
                raise Stop(f"cannot download {SOURCE + name}: {e}") from e
        if data is not None and hashlib.sha256(data).hexdigest() == sha256:
            if not kept.exists() or kept.read_bytes() != data:
                kept.parent.mkdir(parents=True, exist_ok=True)
                part = kept.with_name(f"{kept.name}.{os.getpid()}")
                part.write_bytes(data)
                part.replace(kept)
            return data
    raise Stop(f"{name} is not the file of commit {COMMIT[:12]}: its checksum is another one")


class Window:
    """Conversations whose prompts share beginnings: a tree of segments, and for each call where in it its prompt ends.

    A call is `[gap_ms, tokens in, tokens out, node]`. A prompt is the segments from the root to the node, whole blocks of
    64, and a tail of up to 63 tokens."""

    def __init__(self, number: int, first: int, nodes: list, episodes: list):
        self.number, self.first, self.nodes, self.episodes = number, first, nodes, episodes
        self.lengths: list[int] = []
        for parent, size in nodes:
            self.lengths.append(size + (self.lengths[parent] if parent >= 0 else 0))
        self._carried: dict[int, tuple[int, int]] | None = None

    def path(self, node: int) -> list[int]:
        """The segments from the root to `node`."""
        path = []
        while node >= 0:
            path.append(node)
            node = self.nodes[node][0]
        return path[::-1]

    def shared(self, a: int, b: int) -> int:
        """How many tokens two prompts share that end at these nodes, in whole blocks."""
        common = [x for x, y in zip(self.path(a), self.path(b)) if x == y]
        return self.lengths[common[-1]] if common else 0

    def tail(self, episode: int, turn: int) -> int:
        _, tokens, _, node = self.episodes[episode][1][turn]
        return tokens - (self.lengths[node] if node >= 0 else 0)

    def carried(self) -> dict[int, tuple[int, int]]:
        """The segments that begin with the tail of a call, and which: the first call after which one goes on there."""
        if self._carried is None:
            self._carried = {}
            for episode, (_, turns) in enumerate(self.episodes):
                for turn, (before, after) in enumerate(zip(turns, turns[1:])):
                    path = self.path(after[3])
                    at = path.index(before[3]) + 1 if before[3] in path else 0 if before[3] < 0 else len(path)
                    if at < len(path):
                        self._carried.setdefault(path[at], (episode, turn))
        return self._carried


class Prompts:
    """Writes the prompts of a window as JSON lists. Segments are kept for the next call."""

    def __init__(self, window: Window, carry: bool):
        self.window, self.carry = window, carry
        self.key = f"{SEED}:agentic-v1-p{BLOCK}-window-{window.number:03d}:"
        self.kept: dict[int, bytes] = {}

    def ids(self, label: str, count: int) -> list[int]:
        base, ids = hashlib.sha256(f"{self.key}{label}:".encode()), []
        for counter in range((count + 7) // 8):
            block = base.copy()
            block.update(b"%d" % counter)
            ids += [FIRST_ID + word % IDS for word in struct.unpack("<8I", block.digest())]
        return ids[:count]

    def tail(self, episode: int, turn: int) -> list[int]:
        """What a prompt has behind its last whole block. With `carry` it begins with the tail before it, if both are behind
        the same block."""
        window = self.window
        ids = self.ids(f"tail:s{window.first + episode:05d}-t{turn:04d}", window.tail(episode, turn))
        turns = window.episodes[episode][1]
        if self.carry and turn and turns[turn - 1][3] == turns[turn][3]:
            before = self.tail(episode, turn - 1)
            ids[: len(before)] = before[: len(ids)]
        return ids

    def segment(self, node: int) -> bytes:
        if node not in self.kept:
            ids = self.ids(f"node:tb_input_verified_{node}", self.window.nodes[node][1])
            if self.carry and node in self.window.carried():
                before = self.tail(*self.window.carried()[node])
                ids[: len(before)] = before
            self.kept[node] = ",".join(map(str, ids)).encode()
        return self.kept[node]

    def prompt(self, episode: int, turn: int, cycle: int = 0) -> bytes:
        """The prompt of a call. In another `cycle` its first two ids are others, so that it finds nothing in the cache of
        the one before."""
        parts = [self.segment(node) for node in self.window.path(self.window.episodes[episode][1][turn][3])]
        if tail := self.tail(episode, turn):
            parts.append(",".join(map(str, tail)).encode())
        text = b",".join(parts)
        if cycle:
            a, b, rest = text.split(b",", 2)
            a, b = (FIRST_ID + (int(x) - FIRST_ID + n) % IDS for x, n in ((a, cycle % IDS), (b, cycle // IDS)))
            text = b"%d,%d,%s" % (a, b, rest)
        return b"[" + text + b"]"


def fits(turns: list, limit: int) -> bool:
    return all(tokens + budget <= limit for _, tokens, budget, _ in turns)


def sessions(cache: Path, limit: int) -> list[tuple[Window, int]]:
    """Every session whose longest call, with its answer, has at most `limit` tokens. None is cut."""
    jobs = []
    for entry in json.loads(fetch("manifest.json", MANIFEST_SHA256, cache))["windows"]:
        packed = fetch(f"data/window-{entry['window']:03d}.json.gz", entry["sha256"], cache)
        with gzip.GzipFile(fileobj=io.BytesIO(packed)) as file:
            nodes, episodes = json.loads(file.read(MOST_BYTES))
        window = Window(entry["window"], entry["first_episode"], nodes, episodes)
        jobs += [(window, episode) for episode, (_, turns) in enumerate(episodes) if fits(turns, limit)]
    return jobs


def forks(cache: Path, limit: int) -> list[tuple[Window, None]]:
    """Every case of a conversation that waits for sub-agents. Episode 0 is the conversation, one call before and one after;
    the others are the sub-agents, whose start is counted from the end of the first call."""
    jobs = []
    for number, (nodes, fork, children, join) in enumerate(json.loads(fetch("parallel/graphs.json", FORKS_SHA256, cache)), 1):
        episodes = [[0, [fork, join]]] + [[calls[0][0], [[0, *calls[0][1:]], *calls[1:]]] for calls in children]
        if all(fits(turns, limit) for _, turns in episodes):
            jobs.append((Window(1000 + number, 1, nodes, episodes), None))
    return jobs


# --- One call ------------------------------------------------------------------------------------


class Broken(Exception):
    """The label of a call that did not end as it should."""


def read_stream(lines, tokens: int, budget: int, until: float) -> tuple[float | None, int | None]:
    """When the first text came, and how many tokens the server says were in its cache. As strict as TraceBench's client:
    the whole budget is written, and the usage says so."""
    first = finish = usage = None
    for line in lines:
        now = time.perf_counter()
        if now > until:
            raise Broken("cut")
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if event.get("error"):
            raise Broken("server_error")
        for choice in event.get("choices") or []:
            if choice.get("text") and first is None:
                first = now
            finish = choice.get("finish_reason") or finish
        usage = event.get("usage") or usage
    else:
        raise Broken("no_end")
    if finish != "length" or not usage or (usage.get("prompt_tokens"), usage.get("completion_tokens")) != (tokens, budget):
        raise Broken("wrong_length")
    if first is None:
        raise Broken("no_text")
    return first, (usage.get("prompt_tokens_details") or {}).get("cached_tokens")


def post(address: tuple[str, int], body: bytes, tokens: int, budget: int, timeout: float, stop: float) -> dict:
    """Sends a call and reads its answer. `stop`: when to hang up, whatever is still to come."""
    sent = time.perf_counter()
    row = {"sent": sent, "status": "ok", "ttft_ms": None, "cached": None}
    until = min(sent + timeout, stop)
    connection = http.client.HTTPConnection(*address, timeout=max(0.001, until - sent))
    try:
        connection.request("POST", "/v1/completions", body, {"Content-Type": "application/json", "Accept": "text/event-stream"})
        with connection.getresponse() as answer:
            if answer.status != 200:
                raise Broken(f"http_{answer.status}")
            first, row["cached"] = read_stream(answer, tokens, budget, until)
            row["ttft_ms"] = (first - sent) * 1000
    except Broken as e:
        row["status"] = str(e)
    except TimeoutError:
        row["status"] = "cut"
    except (OSError, http.client.HTTPException, ValueError):
        row["status"] = "broken"
    finally:
        connection.close()
    row["end"] = time.perf_counter()
    if row["status"] == "cut" and until < stop:
        row["status"] = "timeout"
    return row


# --- A server ------------------------------------------------------------------------------------


class Server:
    """One server of an arm, from its start to its end."""

    def __init__(self, command: str, log: Path, start_timeout: float):
        self.address: tuple[str, int] | None = None
        self.listening = threading.Event()
        began = time.monotonic()
        try:
            self.process = subprocess.Popen(shlex.split(command), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        except OSError as e:
            raise Stop(f"cannot start `{command}`: {e}") from e
        self.reader = threading.Thread(target=self._read, args=(log,), daemon=True)
        self.reader.start()
        if not self.listening.wait(start_timeout) or not self.address:
            self.end()
            raise Stop(f"the server does not listen, see {log}")
        self.start_s = time.monotonic() - began

    def _read(self, log: Path) -> None:
        with open(log, "wb") as file:
            for line in self.process.stderr:
                file.write(line)
                file.flush()
                if found := re.match(rb"listening on (\S+):(\d+)\s*$", line):
                    host = found[1].decode().strip("[]")
                    self.address = ("127.0.0.1" if host == "0.0.0.0" else host, int(found[2]))
                    self.listening.set()
        self.listening.set()

    def get(self, path: str) -> bytes | None:
        connection = http.client.HTTPConnection(*self.address, timeout=30)
        try:
            connection.request("GET", path)
            with connection.getresponse() as answer:
                return answer.read() if answer.status == 200 else None
        except (OSError, http.client.HTTPException):
            return None
        finally:
            connection.close()

    def model(self) -> tuple[str, int]:
        """Its name, and the most tokens a prompt and its answer can have."""
        try:
            model = json.loads(self.get("/v1/models") or b"")["data"][0]
            return model["id"], model["max_model_len"]
        except (ValueError, LookupError, TypeError) as e:
            raise Stop("the server does not say on /v1/models which model it has and how long a prompt can be") from e

    def pages(self, every: float, over: threading.Event) -> None:
        """Asks for /metrics again and again, until it is `over`. A server works out the pauses of its streams from its last
        steps when it is asked, and forgets those steps after about a minute."""
        while not over.wait(every):
            self.get("/metrics")

    def end(self) -> None:
        """SIGTERM, and SIGKILL for one that does not heed it."""
        self.process.terminate()
        try:
            self.process.wait(60)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.reader.join(10)


def parse_metrics(page: str) -> dict[str, float]:
    """The series of a Prometheus page, by name and labels."""
    series = {}
    for line in page.splitlines():
        name, _, value = line.rpartition(" ")
        if name and not line.startswith("#"):
            try:
                series[name] = float(value)
            except ValueError:
                continue
    return series


def said(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    """What the server's own counters say about the cache, about memory and about pauses: how much they grew. An older server
    has fewer of them."""
    about = re.compile(
        r"sparkplug_(prefix_cache_(lookups|read_tokens|losses)_total|(ram_tier|ssd_prefix_cache)_\w+_total|kv_out_of_memory_total|memory_refused_total"
        r"|stream_pauses_total|stream_pause_lost_seconds_total|stream_pause_spans_missed_total)"
    )
    grown = {name.removeprefix("sparkplug_"): value - before.get(name, 0) for name, value in after.items() if about.match(name)}
    grown |= {name.removeprefix("sparkplug_"): value for name, value in after.items() if name.startswith("sparkplug_kv_on_demand_")}
    return {name: value for name, value in grown.items() if value}


# --- One leg -------------------------------------------------------------------------------------


class Leg:
    """Some clients at work on one server. Client `c` plays the jobs c, c + clients, c + 2·clients and so on, one after the
    other. A call is due when the one before has ended and its recorded pause is over; after a failure the rest of the
    conversation is left out."""

    def __init__(self, a: argparse.Namespace, jobs: list, clients: int, address: tuple[str, int], model: str, hint: dict):
        self.a, self.jobs, self.clients, self.address, self.model, self.hint = a, jobs, clients, address, model, hint
        self.rows: list[dict] = []
        self.played: list[dict] = []
        self.errors: list[BaseException] = []
        self.lock = threading.Lock()
        self.over = threading.Event()

    def run(self) -> None:
        self.origin = time.perf_counter()
        self.stop = self.origin + self.a.seconds
        self.side_by_side([lambda c=c: self.client(c) for c in range(self.clients)])
        if self.errors:
            raise self.errors[0]

    def side_by_side(self, tasks: list) -> None:
        def guarded(task):
            try:
                task()
            except BaseException as e:  # noqa: BLE001 — whatever it was, it ends the leg
                self.errors.append(e)
                self.over.set()

        threads = [threading.Thread(target=guarded, args=(task,), daemon=True) for task in tasks]
        for thread in threads:
            thread.start()
        for thread in threads:
            while thread.is_alive():
                thread.join(0.5)  # a signal is heeded between two of them

    def client(self, client: int) -> None:
        play = 0
        while time.perf_counter() < self.stop and not self.over.is_set():
            number = client + play * self.clients
            if self.a.episodes and play >= self.a.episodes:
                return
            window, episode = self.jobs[number % len(self.jobs)]
            this = _Play(self, window, client, play, number // len(self.jobs))
            done = this.fork() if episode is None else this.conversation(episode, time.perf_counter(), main=True) is not None
            with self.lock:
                self.played.append({"client": client, "play": play, "window": window.number, "episode": episode, "finished": done})
            play += 1

    def pause(self, milliseconds: float) -> float:
        return min(milliseconds / 1000 / self.a.rate, self.a.max_gap)


class _Play:
    """A client's work on one job."""

    def __init__(self, leg: Leg, window: Window, client: int, play: int, cycle: int):
        self.leg, self.window, self.client, self.play, self.cycle = leg, window, client, play, cycle
        self.prompts = Prompts(window, leg.a.tails == "carried")
        name = json.dumps(f"replay-{client}-{play}")[1:-1]
        self.hint = json.loads(json.dumps(leg.hint).replace("{session}", name))

    def conversation(self, episode: int, due: float, main: bool) -> float | None:
        """Plays its calls in turn. When the last one ended; None if one failed or the time was up."""
        previous = None
        for turn, (gap, *_) in enumerate(self.window.episodes[episode][1]):
            row = self.call(episode, turn, due if previous is None else previous["end"] + self.leg.pause(gap), previous, main)
            if row is None or row["status"] != "ok":
                return None
            previous = row
        return previous["end"]

    def fork(self) -> bool:
        """The call that starts the sub-agents, they, and the call that has their results."""
        (_, (_, join)), *children = self.window.episodes
        first = self.call(0, 0, time.perf_counter(), None, main=True)
        if first is None or first["status"] != "ok":
            return False
        ends: list[float | None] = []
        tasks = [(e, first["end"] + self.leg.pause(offset)) for e, (offset, _) in enumerate(children, 1)]
        self.leg.side_by_side([lambda e=e, due=due: ends.append(self.conversation(e, due, main=False)) for e, due in tasks])
        if len(ends) < len(children) or None in ends:
            return False
        last = self.call(0, 1, max(ends) + self.leg.pause(join[0]), first, main=True)
        return last is not None and last["status"] == "ok"

    def call(self, episode: int, turn: int, due: float, previous: dict | None, main: bool) -> dict | None:
        """One call, at its time; None if that comes after the end."""
        leg, turns = self.leg, self.window.episodes[episode][1]
        if due >= leg.stop:
            return None
        _, tokens, budget, node = turns[turn]
        fields = {"model": leg.model, "max_tokens": budget, "temperature": 0, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
        fields |= self.hint if main else {}
        # Written while the agent waits, not while the clock runs.
        body = json.dumps(fields).encode()[:-1] + b',"prompt":' + self.prompts.prompt(episode, turn, self.cycle) + b"}"
        if leg.over.wait(max(0, due - time.perf_counter())):
            return None
        row = post(leg.address, body, tokens, budget, leg.a.timeout, leg.stop + leg.a.drain)
        row |= {
            "client": self.client, "play": self.play, "episode": episode, "turn": turn, "main": main, "tokens": tokens, "budget": budget,
            "late_ms": (row["sent"] - due) * 1000,
            "shared": None if previous is None else self.window.shared(turns[turn - 1][3], node),
            "waited_s": None if previous is None else row["sent"] - previous["end"],
        }
        with leg.lock:
            leg.rows.append(row)
        return row


def between(rows: list[dict]) -> None:
    """How many calls of others began while each conversation waited: what may have taken its slot."""
    sent = sorted(row["sent"] for row in rows)
    for row in rows:
        if row["waited_s"] is not None:
            ended = row["sent"] - row["waited_s"]
            row["between"] = sum(ended <= other < row["sent"] for other in sent)


# --- The table -----------------------------------------------------------------------------------


def quantile(values, percent: float) -> float | None:
    """Nearest rank."""
    values = sorted(values)
    return values[max(0, math.ceil(len(values) * percent / 100) - 1)] if values else None


def key(row: dict) -> tuple:
    return row["client"], row["play"], row["episode"], row["turn"]


def losses(rows: list[dict]) -> dict:
    """What became of the shared beginnings. The server says how much it had, not why it had no more; the calls of others
    in between are the closest to a reason that a client can see. One block less still counts as kept: where a prompt leaves
    the one before, the server resumes from the block in front of that."""
    again = [r for r in rows if r["shared"] and r["cached"] is not None]
    lost = [r for r in again if r["cached"] + BLOCK < r["shared"]]
    gone = [r for r in lost if not r["cached"]]
    return {
        "again": len(again), "kept": len(again) - len(lost), "part": len(lost) - len(gone), "gone": len(gone),
        "tokens": sum(r["shared"] - r["cached"] for r in lost),
        "waited_s": quantile([r["waited_s"] for r in gone], 50), "between": quantile([r["between"] for r in gone], 50),
    }


def summary(legs: list[dict]) -> list[dict]:
    """A line for each number of clients and arm. The times and shares are over the calls that ended well in every leg of
    that number of clients, so that both arms are judged by the same ones; the counts are over all."""
    lines = []
    for clients in dict.fromkeys(leg["clients"] for leg in legs):
        level = [leg for leg in legs if leg["clients"] == clients]
        common = set.intersection(*({key(r) for r in leg["rows"] if r["status"] == "ok"} for leg in level))
        for arm in dict.fromkeys(leg["arm"] for leg in level):
            mine = [leg for leg in level if leg["arm"] == arm]
            picked = [[r for r in leg["rows"] if key(r) in common] for leg in mine]
            rows = [r for leg in picked for r in leg]
            counted = [r for r in rows if r["cached"] is not None]
            tokens = sum(r["tokens"] for r in counted)
            server = Counter()
            for leg in mine:
                server.update(leg["server"])
            lines.append({
                "clients": clients, "arm": arm, "legs": len(mine), "calls": len(common), "sent": sum(len(leg["rows"]) for leg in mine),
                "ttft_ms": [quantile([r["ttft_ms"] for r in rows], p) for p in (50, 90, 99)],
                "ttft_main_ms": [quantile([r["ttft_ms"] for r in rows if r["main"] and r["shared"]], p) for p in (50, 90, 99)],
                "ttft_p50_by_leg_ms": [quantile([r["ttft_ms"] for r in leg], 50) for leg in picked],
                "call_ms": [quantile([(r["end"] - r["sent"]) * 1000 for r in rows], p) for p in (50, 90)],
                "episodes": [sum(p["finished"] for leg in mine for p in leg["played"]), sum(len(leg["played"]) for leg in mine)],
                "cached": sum(r["cached"] for r in counted) / tokens if tokens else None,
                "shared": sum(r["shared"] or 0 for r in counted) / tokens if tokens else None,
                "losses": losses(rows), "main": losses([r for r in rows if r["main"]]), "server": dict(server),
                "status": dict(Counter(r["status"] for leg in mine for r in leg["rows"])),
                "late": sum(r["late_ms"] > LATE_MS for leg in mine for r in leg["rows"]),
            })
    return lines


def seconds(values: list) -> list[str]:
    return ["–" if v is None else f"{v / 1000:.2f}" for v in values]


def share(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.1f} %"


def table(meta: dict, lines: list[dict]) -> str:
    head = (
        "clients", "arm", "legs", "calls", "TTFT p50", "p90", "p99", "p50 by leg", "main, coming back: TTFT p50", "p90", "kept", "call p50", "p90", "episodes finished",
        "read from the cache", "of a possible", "beginnings kept / in part / gone", "tokens read again", "failed / cut",
    )
    out = [f"**{NOT_A_SCORE}** {SAYS_NOTHING}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for x in lines:
        lost, status = x["losses"], Counter(x["status"])
        failed = status.total() - status["ok"] - status["cut"]
        out.append("| " + " | ".join(map(str, (
            x["clients"], x["arm"], x["legs"], x["calls"], *seconds(x["ttft_ms"]), " ".join(seconds(x["ttft_p50_by_leg_ms"])), *seconds(x["ttft_main_ms"][:2]),
            f"{x['main']['kept']} of {x['main']['again']}", *seconds(x["call_ms"]), f"{x['episodes'][0]} of {x['episodes'][1]}", share(x["cached"]), share(x["shared"]),
            f"{lost['kept']} / {lost['part']} / {lost['gone']}", lost["tokens"], f"{failed} / {status['cut']}",
        ))) + " |")
    out += [
        "", "Times are in seconds, over the calls that ended well in every leg with that many clients, as are the shares. \"Main, coming",
        "back\": calls of main conversations after their first. \"A possible\": what a prompt shares with the one before it in its conversation, in whole",
        "blocks of 64; a server can read more, where conversations share a beginning. \"In part\": less than that was found, as after the loss of a slot whose",
        "beginning another conversation has too. Nearest rank; with fewer than 100 calls the p99 is the slowest.", "",
        "Why beginnings were gone: what a client can see, and what the server counted. An older server does not say why it read a", "token, nor why a stream paused.", "",
    ]
    for x in lines:
        lost, counted = x["losses"], ", ".join(f"{name} {value:g}" for name, value in sorted(x["server"].items())) or "nothing on /metrics"
        why = f"gone after {lost['waited_s']:.1f} s and {lost['between']} calls of others (medians)" if lost["gone"] else "none gone"
        bad = {name: n for name, n in x["status"].items() if name != "ok"}
        out.append(f"- {x['clients']} clients, {x['arm']}: {why}; {counted}" + (f"; not ok: {bad}" if bad else "") + (f"; {x['late']} calls sent late" if x["late"] else ""))
    out += ["", f"- {meta['what']}"] + [f"- {name}: `{arm['command']}`, hint {json.dumps(arm['hint'])}" for name, arm in meta["arms"].items()]
    out += [f"- left out: {what}" for what in meta["left_out"]]
    return "\n".join(out) + "\n"


# --- The run -------------------------------------------------------------------------------------


def play(a: argparse.Namespace, jobs: list, arm: str, clients: int, turn: int) -> dict:
    """One leg, with a server of its own."""
    name = f"{clients}-{turn}-{arm}"
    server = Server(a.arms[arm]["command"], a.out / f"{name}.log", a.start_timeout)
    try:
        model, room = server.model()
        if room < a.max_context:
            raise Stop(f"the server of `{arm}` has {room} tokens for a prompt and its answer, and the calls have up to {a.max_context}")
        # The first step of a server is slower than any other: it is nobody's.
        first = {"model": model, "prompt": [FIRST_ID] * 8, "max_tokens": 8, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
        warm = post(server.address, json.dumps(first).encode(), 8, 8, a.timeout, math.inf)
        if warm["status"] not in ("ok", "no_text"):
            raise Stop(f"the server of `{arm}` does not answer a prompt of token ids as it should: {warm['status']}")
        leg, before, over = Leg(a, jobs, clients, server.address, model, a.arms[arm]["hint"]), server.get("/metrics") or b"", threading.Event()
        scraper = threading.Thread(target=server.pages, args=(a.scrape, over), daemon=True)
        scraper.start()
        try:
            leg.run()
        finally:
            over.set()
            scraper.join(30)
        after = server.get("/metrics") or b""
        for when, page in (("before", before), ("after", after)):
            (a.out / f"{name}.{when}.prom").write_bytes(page)
        if server.process.poll() is not None:
            raise Stop(f"the server of `{arm}` ended by itself, see {a.out / name}.log")
    finally:
        server.end()
    between(leg.rows)
    for row in leg.rows:
        row["sent"], row["end"] = row["sent"] - leg.origin, row["end"] - leg.origin
    return {"arm": arm, "clients": clients, "round": turn, "start_s": server.start_s, "server": said(*(parse_metrics(page.decode("utf-8", "replace")) for page in (before, after))), "played": leg.played, "rows": leg.rows}


def plan(jobs: list, clients: int) -> str:
    """What the first job of each client asks for."""
    picked = [jobs[c % len(jobs)] for c in range(clients)]
    calls = [turns for window, episode in picked for turns in ([window.episodes[episode][1]] if episode is not None else [t for _, t in window.episodes])]
    flat = [call for turns in calls for call in turns]
    return (
        f"{clients} clients: their first {len(picked)} conversations have {len(flat)} calls, {sum(c[1] for c in flat):,} tokens in, the longest {max(c[1] for c in flat):,}, "
        f"{sum(c[2] for c in flat):,} out, and pauses of {sum(c[0] for turns in calls for c in turns[1:]) / 1000:,.0f} s"
    )


def parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", nargs=2, action="append", default=[], metavar=("NAME", "COMMAND"), help="a server, in the order of their turns")
    p.add_argument("--hint", nargs=2, action="append", default=[], metavar=("NAME", "JSON"), help="fields for the calls of an arm's main conversations; {session} is its name")
    p.add_argument("--out", type=Path, help="a new or empty directory for the table, the calls and the logs")
    p.add_argument("--workload", choices=("sessions", "forks"), default="sessions")
    p.add_argument("--tails", choices=("carried", "private"), default="carried")
    p.add_argument("--max-context", type=int, default=128_000, help="only sessions whose calls, with their answers, are no longer (default %(default)s, TraceBench's 128k edition)")
    p.add_argument("--clients", default="1,4,8", help="numbers of clients, one after the other (default %(default)s)")
    p.add_argument("--rounds", type=int, default=2, help="how often each arm has its turn (default %(default)s)")
    p.add_argument("--seconds", type=float, default=600, help="no call of a leg begins later (default %(default)s)")
    p.add_argument("--episodes", type=int, default=0, help="at most so many conversations per client; 0: as many as there is time for")
    p.add_argument("--seed", type=int, default=1, help="of the order of the sessions, the same for every leg (default %(default)s)")
    p.add_argument("--rate", type=float, default=1, help="how much shorter the recorded pauses are (default %(default)s)")
    p.add_argument("--max-gap", type=float, default=math.inf, metavar="SECONDS", help="the longest pause; longer ones are cut to it")
    p.add_argument("--timeout", type=float, default=900, help="seconds a call may take (default %(default)s)")
    p.add_argument("--drain", type=float, default=60, help="seconds the last calls of a leg have to end in; then they are cut (default %(default)s)")
    p.add_argument("--scrape", type=float, default=15, metavar="SECONDS", help="how often a leg asks for /metrics, for the pauses of its streams (default %(default)s)")
    p.add_argument("--start-timeout", type=float, default=600, help="seconds a server has to start in (default %(default)s)")
    p.add_argument("--budget", type=float, default=math.inf, metavar="SECONDS", help="no round begins that may not end in this time")
    p.add_argument("--cache", type=Path, default=Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "sparkplug-agent-replay", help="where the downloaded sessions are kept")
    p.add_argument("--dry-run", action="store_true", help="say what would be sent, and start nothing")
    a = p.parse_args(argv)
    try:
        a.levels = [int(n) for n in a.clients.split(",")]
        a.arms = {name: {"command": command, "hint": {}} for name, command in a.arm}
        for name, fields in a.hint:
            a.arms[name]["hint"] = dict(json.loads(fields))
    except KeyError as e:
        p.error(f"--hint for {e}, which is no --arm")
    except (ValueError, TypeError):
        p.error("--clients takes numbers with commas, and --hint a JSON object")
    if min(a.levels) < 1 or min(a.rounds, a.seconds, a.rate, a.timeout, a.start_timeout, a.scrape) <= 0 or min(a.drain, a.max_gap, a.episodes) < 0:
        p.error("numbers of clients, --rounds, --seconds, --rate, --scrape and the timeouts have to be above 0")
    if len(a.arms) != len(a.arm):
        p.error("two arms have the same name")
    if not a.dry_run and not (a.arms and a.out):
        p.error("--arm and --out are needed, or --dry-run")
    return a


def interrupted(signum, _frame):
    raise KeyboardInterrupt(signal.Signals(signum).name)


def main(argv: list[str] | None = None) -> int:
    a = parse(argv)
    began, legs, left_out = time.monotonic(), [], []
    try:
        jobs = (sessions if a.workload == "sessions" else forks)(a.cache, a.max_context)
        if not jobs:
            raise Stop(f"no {a.workload} fit into {a.max_context} tokens")
        random.Random(a.seed).shuffle(jobs)
        what = f"{a.workload}: {len(jobs)} with at most {a.max_context:,} tokens, seed {a.seed}, {a.tails} tails, pauses ÷ {a.rate:g}, at most {a.max_gap:g} s; {a.seconds:g} s a leg"
        print(f"{NOT_A_SCORE}\n{SAYS_NOTHING}\n{what}", file=sys.stderr)
        for clients in a.levels:
            print(plan(jobs, clients), file=sys.stderr)
        if a.dry_run:
            return 0
        a.out.mkdir(parents=True, exist_ok=True)
        if any(a.out.iterdir()):
            raise Stop(f"{a.out} is not empty")
    except Stop as e:
        print(f"agent_replay: {e}", file=sys.stderr)
        return 2
    signal.signal(signal.SIGTERM, interrupted)
    longest = 0.0
    try:
        for clients in a.levels:
            for turn in range(1, a.rounds + 1):
                # As long as the slowest leg so far, and no less than a leg can take.
                need = len(a.arms) * max(longest, a.seconds + a.drain)
                if time.monotonic() - began + need > a.budget:
                    left_out.append(f"{clients} clients, round {turn}: no time left in --budget {a.budget:g}")
                    continue
                for arm in a.arms:
                    since = time.monotonic()
                    legs.append(leg := play(a, jobs, arm, clients, turn))
                    longest = max(longest, time.monotonic() - since)
                    with open(a.out / "legs.jsonl", "a", encoding="utf-8") as file:
                        file.write(json.dumps(leg) + "\n")
                    print(f"{clients} clients, round {turn}, {arm}: {len(leg['rows'])} calls, {dict(Counter(r['status'] for r in leg['rows']))}", file=sys.stderr)
    except Stop as e:
        left_out.append(f"everything after this: {e}")
    except KeyboardInterrupt as e:
        left_out.append(f"everything after {e.args[0] if e.args else 'an interrupt'}")
    if legs:
        meta, lines = {"what": what, "arms": a.arms, "left_out": left_out}, summary(legs)
        # Nothing to compare is no good result, also where every call was only cut.
        left_out += [f"{clients} clients: no call ended well in every leg" for clients in dict.fromkeys(x["clients"] for x in lines if not x["calls"])]
        (a.out / "summary.json").write_text(json.dumps({"note": f"{NOT_A_SCORE} {SAYS_NOTHING}", "commit": COMMIT, **meta, "lines": lines}, indent=1) + "\n", encoding="utf-8")
        (a.out / "table.md").write_text(table(meta, lines), encoding="utf-8")
        print(table(meta, lines), end="")
    for why in left_out:
        print(f"agent_replay: left out: {why}", file=sys.stderr)
    failed = any(row["status"] not in ("ok", "cut") for leg in legs for row in leg["rows"])
    return 1 if left_out or failed else 0


if __name__ == "__main__":
    sys.exit(main())
