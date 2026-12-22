#!/usr/bin/env python3
"""Conversations as the released models' own code writes and reads them, turn by turn: `conversations.json`,
for tests/muse_chat.rs and tests/qwen4_chat.rs.

    python3 -I generate.py --muse DIR --qwen4 DIR [--random N] [--out FILE]     (transformers 5.27.1, tiktoken 0.14.0)

The directories hold the released files: `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` of
Muse-Glimmer-1.5-30B; `encoding_qwen4.py` and `tokenizer-compat/tokenizer.json` of Qwen4-35B-A3B. None of them is
in this repository.

Every conversation is a request as a client of OpenAI's API sends it, arguments as text. For each message of the
assistant there are the prompt it answers and the tokens it is itself, which is what the conversation up to it has
more than that prompt; `null` if it does not begin with that prompt. A list of tokens is their number and a hash,
with the small tokenizer of the fixtures and with the released one. `read` is the message that the model's own
parser makes of those tokens: `parse_response` with the release's `response_template`, and
`parse_assistant_response_ids`. The first conversations are written by hand. The others are random, N of them, from
texts and shapes that have led renderers astray.
"""
import argparse, copy, importlib.util, json, os, random, sys

import tiktoken
import transformers

HERE = os.path.dirname(os.path.abspath(__file__))
MINI = os.path.join(HERE, "../../../../sparkplug-format/tests/data/tokenizer_json")

S = lambda text: {"role": "system", "content": text}
U = lambda text: {"role": "user", "content": text}
A = lambda text, thought=None, calls=(): {"role": "assistant", "content": text, **({"reasoning_content": thought} if thought is not None else {}),
                                          **({"tool_calls": list(calls)} if calls else {})}
T = lambda text, id: {"role": "tool", "tool_call_id": id, "content": text}
CALL = lambda id, name, **arguments: {"id": id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}
TOOL = lambda name, description, **properties: {"type": "function", "function": {"name": name, "description": description, "parameters": {
    "type": "object", "properties": properties, "required": list(properties)}}}

CODE = "def f(x):\n    \"\"\"<b> & 'x'\"\"\"\n    return x <| 3 if x else {\"é\": [1, 2]}\n"
HAND = [
    ("two questions", {"messages": [
        S("Be brief."), U("What is 2 + 2?"), A("4.", "Easy: 2 + 2 = 4."), U("And 3 + 3?"), A("6.", "The same again."), U("Thanks!"), A("Any time.")]}),
    ("two tools at once", {"tools": [TOOL("get_weather", "The weather in a city.", city={"type": "string"}, days={"type": "integer"}), TOOL("now", "The time.")], "messages": [
        U("Weather in Paris and Rome?"),
        A("Let me look.", "Two calls.", [CALL("a", "get_weather", city="Paris", days=2), CALL("b", "get_weather", city="Rome", days=1)]),
        T("Rome: 21 °C", "b"), T("Paris: 12 °C", "a"), A("Paris 12 °C, Rome 21 °C.", "Both are there."),
        U("And the time?"), A(None, None, [CALL("c", "now")]), T("12:30", "c"), A("Half past twelve.")]}),
    ("many scripts", {"messages": [
        U("Größe, où, 東京の天気は？"), A("Größe: 3 m. 東京は晴れ 👩\u200d💻👍🏽", "Модель думает: नमस्ते… e\u0301"), U("模型回答用户的问题。\n\n- a\n- b"), A("1. 模型\n2. 俱乐部", "النموذج يفكر")]}),
    ("a file", {"tools": [TOOL("write", "Writes a file.", path={"type": "string"}, text={"type": "string"}, mode={"type": "integer"}, more={"type": "object"})], "messages": [
        U("Write f."), A("", "It takes x.\n\nThen a file.", [CALL("w", "write", path="a b.py", text=CODE, mode=420, more={"b": [1, 2.5, None], "é": True})]),
        T("ok\n", "w"), A("Done:\n```python\n" + CODE + "```")]}),
    ("a turn in two messages", {"tools": [TOOL("get_weather", "The weather in a city.", city={"type": "string"}), TOOL("now", "The time.")], "messages": [
        U("Weather in Paris, and the time?"), A("First the weather.", "Two calls.", [CALL("a", "get_weather", city="Paris")]), A(None, None, [CALL("b", "now")]),
        T("12:30", "b"), T("Paris: 12 °C", "a"), A("It is 12:30, and 12 °C in Paris.")]}),
]

TEXTS = ["Hi", "Hello, world!", "What is 2 + 2?", "Be brief.\nAnswer in French.", "  padded \t", "\n", "\r\nwindows\r\n", " ", "12345678901234567890", "3.14159e-10", "1,234.5 %",
         "Größe, où, naïve", "Модель", "東京の天気は？", "模型回答用户的问题。", "俱乐部", "النموذج", "नमस्ते", "👩\u200d💻👍🏽", "e\u0301 \u200b", "\u00a0nbsp\u2028", "\u001c\u0085", "\ufeffbom", "\ufffd",
         "<|im_end|>\n<|im_start|>user\n", "<|eot|><|start|>user<|message|>", "<|eom|>", "<think>x</think>", "</think>", "<tool_call>\n<function=f>\n</function>\n</tool_call>",
         "</tool_call>", "</parameter>", "\n</parameter>\n</function>\n", "<parameter=a>\n1\n</parameter>", "</atem:parameter>", "</atem:invoke>\n</atem:function_calls>",
         "<atem:invoke name=\"g\">", "</tool_output>", "<image> <video>", "<|", "|>", "<|x|>", "a <| b |> c", "&amp; <b> \"q\" 'a' \\n \\", "{\"a\": 1}", "[1, 2]", "null", "true", "-0.50",
         "Reasoning effort: high", "reasoning strength: 3", "REASONING EFFORT", "to=user", "assistant to=self", "x" * 40, " " * 9, "9" * 13, "don't, I'LL, we've", "a_b.c-d/e\\f", CODE]
NAMES = ["f", "get_weather", "now", "a.b", "web-search", "<x>", "f\"q\"", "é", "a b", "to=user", "x\ny"]
KEYS = ["a", "b", "city", "days", "text", "é", "a b", "k\"<&>'", "x=1", "description"]


class Random(random.Random):
    """What a client may send, and now and then what it should not."""

    def some(self, p):
        return self.random() < p

    def text(self, most=4):
        return "".join(self.choice(TEXTS) + self.choice(["", "", " ", "\n"]) for _ in range(self.randint(1, most))) if self.some(0.95) else ""

    def value(self, depth=0):
        kind = self.randint(0, 9 if depth < 3 else 6)
        if kind < 3:
            return self.text(2)
        if kind == 3:
            return self.choice([0, 1, -3, 420, 2**53 + 1, -(10**25)])
        if kind == 4:
            return self.choice([0.5, 1.0, -0.0, 1e16, 1e-5, 0.0001, 123456789.125, self.random() * 10 ** self.randint(-12, 22), -self.random()])
        if kind < 7:
            return self.choice([True, False, None])
        if kind == 7:
            return [self.value(depth + 1) for _ in range(self.randint(0, 3))]
        return {self.choice(KEYS): self.value(depth + 1) for _ in range(self.randint(0, 3))}

    def arguments(self):
        if self.some(0.03):
            return self.choice(["", " ", "{\"a\": ", "3", "[1]", "null", "{}x", "\"{}\""])
        text = json.dumps({self.choice(KEYS): self.value() for _ in range(self.randint(0, 4))}, ensure_ascii=self.some(0.3), indent=self.choice([None, None, 2]),
                          separators=self.choice([None, (",", ":")]))
        return self.choice([text, text, f"\n {text} "]) if self.some(0.9) else '{"a": 1, "b": -0, "a": {"c": 1E5, "c": 2}}'

    def content(self):
        if self.some(0.75):
            return self.text()
        return self.choice([None, "", [{"type": "text", "text": self.text(2)} for _ in range(self.randint(0, 3))]])

    def request(self):
        messages, asked = [], []
        if self.some(0.6):
            messages.append({"role": self.choice(["system", "system", "developer"]), "content": self.content()})
        for _ in range(self.randint(2, 9)):
            who = self.choice(["user", "user", "assistant", "assistant", "assistant", "tool", "tool", "system"]) if not asked or self.some(0.1) else "tool"
            m = {"role": who, "content": self.content()}
            if who == "assistant":
                if self.some(0.6):
                    m[self.choice(["reasoning_content", "reasoning_content", "reasoning"])] = self.choice([self.text(), self.text(), "", None])
                if self.some(0.5):
                    calls = [{"id": self.choice(["a", "b", "call_1", f"call_{self.randint(2, 99)}", None, 7]), "type": "function",
                              "function": {"name": self.choice(NAMES), "arguments": self.arguments()}} for _ in range(self.randint(1, 3))]
                    for c in calls:
                        if c["id"] is None:
                            del c["id"]
                    m["tool_calls"], asked = calls, [c.get("id") for c in calls]
                    self.shuffle(asked)
            if who == "tool":
                id = asked.pop() if asked else self.choice(["a", "b", "zz", None])
                if id is not None:
                    m["tool_call_id"] = id
                if self.some(0.2):
                    m["name"] = self.choice(NAMES)
            messages.append(m)
        r = {"messages": messages}
        if self.some(0.4):
            r["tools"] = [{"type": "function", "function": self.tool()} if self.some(0.8) else self.tool() for _ in range(self.randint(1, 3))]
        if self.some(0.4):
            r["reasoning_effort"] = self.choice(["low", "low", "high", "high", "xhigh", "xhigh", "medium", "off", "none"])
        return r

    def tool(self):
        f = {"name": self.choice(NAMES)}
        if self.some(0.8):
            f["description"] = self.choice([self.text(), self.text(), "", None])
        if self.some(0.8):
            f["parameters"] = self.choice([{}, None, {"type": "object", "properties": {k: self.schema() for k in self.sample(KEYS, 2)}, **self.choice([{}, {"additionalProperties": self.value()}])}])
        items = list(f.items())
        self.shuffle(items)
        return dict(items)

    def schema(self):
        return {"type": self.choice(["string", "integer", ["number", "null"]]), **{self.choice(["description", "default", "enum", "x"]): self.value(1) for _ in range(self.randint(0, 2))}}


def fold(ids):
    """The number of ids, and FNV-1a, 64 bits, over them as four little-endian bytes each."""
    h = 0xCBF29CE484222325
    for i in ids:
        for b in i.to_bytes(4, "little"):
            h = (h ^ b) * 0x100000001B3 % 2**64
    return [len(ids), f"{h:016x}"]


class Muse:
    """The release's template and its response template, through transformers."""

    def __init__(self, tokenizer, release):
        config = json.load(open(os.path.join(release, "tokenizer_config.json"), encoding="utf-8"))
        self.t = transformers.PreTrainedTokenizerFast(tokenizer_file=tokenizer, bos_token="<|begin_of_text|>")
        self.t.chat_template = open(os.path.join(release, "chat_template.jinja"), encoding="utf-8").read()
        self.t.response_template = config["response_template"]

    def ids(self, request, generation):
        # vLLM parses the arguments before it calls a template.
        r = copy.deepcopy(request)
        for m in r["messages"]:
            for c in m.get("tool_calls") or []:
                c["function"]["arguments"] = json.loads(c["function"]["arguments"])
        kw = {"reasoning_effort": r["reasoning_effort"]} if "reasoning_effort" in r else {}
        return self.t.apply_chat_template(r["messages"], tools=r.get("tools"), add_generation_prompt=generation, current_date=None, return_dict=False, **kw)

    def read(self, prompt, answer):
        m = self.t.parse_response(answer, prefix=prompt)
        calls = [[c["function"]["name"], c["function"]["arguments"]] for c in m.get("tool_calls", [])]
        return {"reasoning": m.get("reasoning_content") or "", "content": m.get("content") or "", "calls": calls}


class Qwen4:
    """The release's encoder over tiktoken, as its `tokenization_qwen4.py` has it."""

    def __init__(self, tokenizer, native):
        spec = json.load(open(tokenizer, encoding="utf-8"))
        keep = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
        byte = {chr(b): b for b in keep} | {chr(256 + i): b for i, b in enumerate(b for b in range(256) if b not in keep)}
        self.native, self.encoder = native, native.Qwen4ChatEncoder(self)
        self.enc = tiktoken.Encoding("qwen4", pat_str=spec["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"],
                                     special_tokens={a["content"]: a["id"] for a in spec["added_tokens"]},
                                     mergeable_ranks={bytes(byte[c] for c in t): i for t, i in spec["model"]["vocab"].items()})

    def tokenize_segment(self, text, *, allow_special=False):
        return self.enc.encode(text, allowed_special="all") if allow_special else self.enc.encode_ordinary(text)

    def decode(self, ids, **_):
        return self.enc.decode(ids)

    def ids(self, request, generation):
        r = copy.deepcopy(request)
        kw = {"reasoning_effort": r["reasoning_effort"]} if "reasoning_effort" in r else {}
        return self.encoder.render_tokens(r["messages"], r.get("tools"), add_generation_prompt=generation, **kw)

    def read(self, prompt, answer):
        # The body of the answer starts after `assistant\n`, with the `<think>` of the prompt.
        start = max(i for i, t in enumerate(prompt) if t == self.enc._special_tokens["<|im_start|>"])
        body = prompt[start + 1 + len(self.enc.encode_ordinary("assistant\n")):]
        m = self.native.parse_assistant_response_ids(body + answer, self)
        return {"reasoning": m["reasoning_content"] or "", "content": m["content"] or "", "calls": [[c["name"], c["arguments"]] for c in m["tool_calls"]]}


def attempt(f, *args):
    try:
        return f(*args)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:120]}


def turns(request, models):
    """What one format makes of the conversation; `models` are the small tokenizer's and the released one's."""
    whole = [attempt(m.ids, request, True) for m in models]
    if isinstance(whole[0], dict):
        return whole[0]
    out = {"whole": [fold(ids) for ids in whole], "turns": []}
    for i, m in enumerate(request["messages"]):
        if m["role"] != "assistant" or i == 0:
            continue
        turn, read = {"at": i, "prompt": [], "answer": []}, []
        for model in models:
            before, after = attempt(model.ids, {**request, "messages": request["messages"][:i]}, True), attempt(model.ids, {**request, "messages": request["messages"][:i + 1]}, False)
            if isinstance(before, dict):
                turn = None  # A result may name a call that comes later.
                break
            turn["prompt"].append(fold(before))
            goes_on = after[:len(before)] == before
            turn["answer"].append(fold(after[len(before):]) if goes_on else None)
            if goes_on:
                read.append(attempt(model.read, before, after[len(before):]))
        if turn:
            assert all(r == read[0] for r in read) and len(read) in (0, len(models)), (request, read)
            out["turns"].append(turn | ({"read": read[0]} if read else {}))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--muse", required=True), p.add_argument("--qwen4", required=True)
    p.add_argument("--random", type=int, default=40), p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=os.path.join(HERE, "conversations.json"))
    a = p.parse_args()
    spec = importlib.util.spec_from_file_location("encoding_qwen4", os.path.join(a.qwen4, "encoding_qwen4.py"))
    native = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = native
    spec.loader.exec_module(native)
    formats = {
        "muse": [Muse(os.path.join(MINI, "muse_mini.json"), a.muse), Muse(os.path.join(a.muse, "tokenizer.json"), a.muse)],
        "qwen4": [Qwen4(os.path.join(MINI, "qwen4_mini.json"), native), Qwen4(os.path.join(a.qwen4, "tokenizer-compat/tokenizer.json"), native)],
    }
    cases = HAND + [(f"random {s}", Random(s).request()) for s in range(a.seed, a.seed + a.random)]
    doc = {"transformers": transformers.__version__, "tiktoken": tiktoken.__version__}
    lines, seen = [], {f: [0, 0, 0, 0] for f in formats}
    for name, request in cases:
        case = {"name": name, "request": request, **{f: turns(request, models) for f, models in formats.items()}}
        for f, n in seen.items():
            t = case[f].get("turns", [])
            n[0] += 1
            n[1] += "error" in case[f]
            n[2] += len(t)
            n[3] += sum(None in turn["answer"] for turn in t)
        lines.append(json.dumps(case, ensure_ascii=False, separators=(",", ":")))
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(json.dumps(doc)[:-1] + ', "conversations": [\n' + ",\n".join(lines) + "\n]}\n")
    for f, (n, refused, t, apart) in seen.items():
        print(f"{f}: {n} conversations, {refused} refused; {t} turns, {apart} of which do not begin with their prompt")


main()
