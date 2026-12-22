"""Writes answers.json: answers of Qwen4 and Muse-Glimmer, and what the references read in them.

    python3 -I generate.py QWEN4 MUSE > answers.json

QWEN4 and MUSE are the directories of the released models' files. The references are

- `encoding_qwen4`: `parse_assistant_response_ids` of QWEN4/encoding_qwen4.py, the model's own;
- `sglang`: QWEN4/qwen4_detector.py, the vendor's parser for its server (`--tool-call-parser qwen4`);
- `transformers`: `parse_response` of transformers 5.27.1 with the `response_template` of either model.

Nothing is downloaded and no model is run: the answers are written here. `format.rs` compares the
server's readers with every one of them and lists each difference there is.
"""
import importlib.util
import json
import sys
import types

QWEN4, MUSE = sys.argv[1:3]
CONTROLS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<think>", "</think>"]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# --- the references -----------------------------------------------------------------------------


class Bytes:
    """A tokenizer whose tokens are the control tokens and the bytes."""

    def tokenize_segment(self, text, allow_special=False):
        if allow_special and text in CONTROLS:
            return [CONTROLS.index(text)]
        return [100 + b for b in text.encode()]

    def decode(self, ids, **_):
        return b"".join(CONTROLS[i].encode() if i < 100 else bytes([i - 100]) for i in ids).decode("utf-8", "replace")


def calls(message):
    """Tool calls as [name, arguments], whatever the reference wraps them in."""
    functions = [call.get("function", call) for call in message.get("tool_calls") or []]
    return [[f["name"], f["arguments"]] for f in functions]


def result(reasoning, content, tool_calls):
    return {"reasoning": reasoning or "", "content": content or "", "calls": tool_calls}


def encoding_qwen4(answer, thinks, tools):
    t = Bytes()
    ids = t.tokenize_segment("<think>", True) if thinks else []
    for segment in answer:
        ids += t.tokenize_segment(segment, False) if isinstance(segment, str) else t.tokenize_segment(segment[0], True)
    m = QWEN4_ENCODING.parse_assistant_response_ids(ids, t)
    return result(m["reasoning_content"], m["content"], calls(m))


def sglang(answer, thinks, tools):
    """The detector gets what follows the reasoning, without the end of the turn."""
    text = joined(answer).split("<|im_end|>")[0]
    reasoning = ""
    if thinks:
        reasoning, _, text = text.partition("</think>")
    r = QWEN4_DETECTOR.Qwen4Detector().detect_and_parse(text, tools)
    return result(reasoning, r.normal_text, [[c.name, json.loads(c.parameters)] for c in r.calls])


def transformers(template, prefix):
    def read(answer, thinks, tools):
        from transformers.utils.chat_parsing import parse_response

        m = parse_response(joined(answer), template, prefix=prefix + ("<think>" if thinks else ""), tools=tools)
        return result(m.get("reasoning_content"), m.get("content"), calls(m))

    return read


def joined(answer):
    return "".join(s if isinstance(s, str) else s[0] for s in answer)


def references():
    base = types.ModuleType("sglang.srt.function_call.base_format_detector")
    core = types.ModuleType("sglang.srt.function_call.core_types")

    class BaseFormatDetector:
        def __init__(self):
            self._buffer, self.current_tool_id, self.prev_tool_call_arr, self.streamed_args_for_tool = "", -1, [], []

    class Record:
        def __init__(self, normal_text="", calls=(), **fields):
            self.normal_text, self.calls = normal_text, list(calls)
            self.__dict__.update(fields)

    base.BaseFormatDetector, core.StreamingParseResult, core.ToolCallItem = BaseFormatDetector, Record, Record
    for name in ("sglang", "sglang.srt", "sglang.srt.function_call"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules[base.__name__], sys.modules[core.__name__] = base, core
    global QWEN4_ENCODING, QWEN4_DETECTOR
    QWEN4_ENCODING = load(f"{QWEN4}/encoding_qwen4.py", "encoding_qwen4")
    QWEN4_DETECTOR = load(f"{QWEN4}/qwen4_detector.py", "qwen4_detector")
    template = lambda path: json.load(open(f"{path}/tokenizer_config.json"))["response_template"]
    return {
        "qwen4": {
            "encoding_qwen4": encoding_qwen4,
            "sglang": sglang,
            "transformers": transformers(template(f"{QWEN4}/tokenizer-compat"), "<|im_start|>assistant\n"),
        },
        "muse": {"transformers": transformers(template(MUSE), "<|start|>assistant")},
    }


# --- the answers --------------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "edit",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "line": {"type": "integer"},
                    "ratio": {"type": "number"},
                    "force": {"type": "boolean"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "options": {"type": "object"},
                    "note": {"type": ["string", "null"]},
                    "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                    "id": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
                    "code": {"type": ["string", "integer"]},
                    "mode": {"enum": ["a", "1"]},
                    "place": {"$ref": "#/$defs/Place"},
                    "free": {"description": "anything"},
                },
                "$defs": {"Place": {"type": "string"}},
            },
        },
    },
    {"type": "function", "function": {"name": "now", "parameters": {"type": "object", "properties": {}}}},
]

VALUES = {
    "a string": ("path", "src/main.rs"),
    "a string of digits": ("path", "75001"),
    "a string that says null": ("path", "null"),
    "a string that says true": ("path", "true"),
    "a string that is JSON": ("path", '{"a": [1, 2]}'),
    "a string in quotes": ("path", '"quoted"'),
    "a string of several lines": ("path", "fn main() {\n    println!(\"hé\");\n}"),
    "a string with blank lines around": ("path", "\n\n  indented\n\n"),
    "a string with spaces around": ("path", "  two words  "),
    "an empty string": ("path", ""),
    "a string with tags": ("path", "<b>bold</b> <parameter=x> </function> &lt;&amp; <atem:x>"),
    "a string with emoji": ("path", "😀 naïve 日本"),
    "an integer": ("line", "42"),
    "a negative integer": ("line", "-7"),
    "an integer with a fraction of nothing": ("line", "3.0"),
    "an integer that is none": ("line", "3.5"),
    "an integer in words": ("line", "forty"),
    "a number": ("ratio", "0.25"),
    "a number with an exponent": ("ratio", "1e-3"),
    "a whole number": ("ratio", "2"),
    "a number that is none": ("ratio", "half"),
    "true": ("force", "true"),
    "false": ("force", "false"),
    "true as in Python": ("force", "True"),
    "yes": ("force", "yes"),
    "a list": ("tags", '["a", "b"]'),
    "a list over several lines": ("tags", '[\n  "a",\n  "b"\n]'),
    "a list that is broken": ("tags", '["a", "b"'),
    "an object": ("options", '{"deep": {"er": [1, null, true]}}'),
    "an object where a list belongs": ("tags", '{"a": 1}'),
    "null or a string: null": ("note", "null"),
    "null or a string: a string": ("note", "nullable"),
    "an integer or null: null": ("limit", "null"),
    "an integer or null: None": ("limit", "None"),
    "an integer or null: 5": ("limit", "5"),
    "an integer or a string: 5": ("id", "5"),
    "an integer or a string: five": ("id", "five"),
    "a string or an integer: 5": ("code", "5"),
    "one of some strings: 1": ("mode", "1"),
    "a string by reference: 5": ("place", "5"),
    "of no type: 5": ("free", "5"),
    "of no type: a text": ("free", "some text"),
    "of no type: a list": ("free", "[1, 2]"),
    "not declared: 5": ("surprise", "5"),
    "not declared: a text": ("surprise", "some text"),
}


def qwen4_call(name, *parameters):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in parameters)
    return [["<tool_call>"], f"\n<function={name}>\n{body}</function>\n", ["</tool_call>"]]


def muse_call(name, *parameters):
    body = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in parameters)
    return [f" to={name}", ["<|message|>"], f'<atem:function_calls>\n<atem:invoke name="{name}">\n{body}</atem:invoke>\n</atem:function_calls>']


def muse(*messages):
    """The messages of a turn, without its first `<|start|>assistant`."""
    out = []
    for i, message in enumerate(messages):
        out += ([["<|eom|>"], ["<|start|>"], "assistant"] if i else []) + message
    return out + [["<|eot|>"]]


def to(whom, text):
    return [f" to={whom}", ["<|message|>"], text]


END = [["<|im_end|>"]]
A, B = ("path", "a.rs"), ("line", "3")

CASES = {
    "qwen4": [
        # name, whether the prompt ends in an open <think>, answer
        ("reasoning and content", True, ["Let me see.", ["</think>"], "It is 4.", *END]),
        ("reasoning with line ends around", True, ["\nLet me see.\n", ["</think>"], "\n\nIt is 4.\n", *END]),
        ("no reasoning", True, [["</think>"], "It is 4.", *END]),
        ("thinking is off", False, ["It is 4.", *END]),
        ("content without an end", False, ["It is"]),
        ("tags in the text", False, ["Write <b>, <function=x> and <parameter=y>.", *END]),
        ("a call", True, ["Look it up.", ["</think>"], *qwen4_call("edit", A, B), *END]),
        ("content and a call", True, ["Look it up.", ["</think>"], "I look it up.", *qwen4_call("edit", A), *END]),
        ("content, a line end and a call", False, ["I look it up.\n", *qwen4_call("edit", A), *END]),
        ("two calls", False, [*qwen4_call("edit", A), "\n", *qwen4_call("edit", B), *END]),
        ("text between calls and after them", False, [*qwen4_call("edit", A), " and ", *qwen4_call("now"), " done", *END]),
        ("a call without parameters", False, [*qwen4_call("now"), *END]),
        ("a call of an unknown function", False, [*qwen4_call("other", ("x", "1"), ("y", "z")), *END]),
        ("a parameter twice", False, [*qwen4_call("edit", ("path", "a"), ("path", "b")), *END]),
        ("Windows line ends", False, [["<tool_call>"], "\r\n<function=edit>\r\n<parameter=path>\r\na\r\nb\r\n</parameter>\r\n</function>\r\n", ["</tool_call>"], *END]),
        ("a call that is broken off", False, [["<tool_call>"], "\n<function=edit>\n<parameter=path>\nsrc/ma"]),
    ],
    "muse": [
        ("reasoning and content", False, muse(to("self", "Let me see."), to("user", "It is 4."))),
        ("reasoning with line ends around", False, muse(to("self", "\nLet me see.\n"), to("user", "\nIt is 4.\n"))),
        ("content alone", False, muse(to("user", "It is 4."))),
        ("two thoughts", False, muse(to("self", "One."), to("self", "Two."), to("user", "It is 4."))),
        ("two messages to the user", False, muse(to("user", "One."), to("user", "Two."))),
        ("a message to nobody", False, muse(["", ["<|message|>"], "It is 4."])),
        ("content without an end", False, to("user", "It is")),
        ("tags in the text", False, muse(to("user", 'Write <b> and <atem:parameter name="x">.'))),
        ("a call", False, muse(to("self", "Look it up."), muse_call("edit", A, B))),
        ("commentary and a call", False, muse(to("commentary", "I look it up."), muse_call("edit", A))),
        ("two calls", False, muse(muse_call("edit", A), muse_call("edit", B))),
        ("a call without parameters", False, muse(muse_call("now"))),
        ("a call of an unknown function", False, muse(muse_call("other", ("x", "1"), ("y", "z")))),
        ("a parameter twice", False, muse(muse_call("edit", ("path", "a"), ("path", "b")))),
        ("a call that is broken off", False, [" to=edit", ["<|message|>"], '<atem:function_calls>\n<atem:invoke name="edit">\n<atem:parameter name="path">src/ma']),
    ],
}


def main():
    readers = references()
    for name, value in VALUES.items():
        CASES["qwen4"].append((name, False, [*qwen4_call("edit", value), *END]))
        CASES["muse"].append((name, False, muse(muse_call("edit", value))))
    cases = []
    for model, listed in CASES.items():
        for name, thinks, answer in listed:
            read = {}
            for reference, reader in readers[model].items():
                try:
                    read[reference] = reader(answer, thinks, TOOLS)
                except Exception as e:
                    read[reference] = {"error": f"{type(e).__name__}: {e}"}
            cases.append({"model": model, "name": name, "thinks": thinks, "answer": answer, "read": read})
    lines = ",\n".join(json.dumps(case, ensure_ascii=False) for case in cases)
    print(f'{{"tools": {json.dumps(TOOLS)},\n"cases": [\n{lines}\n]}}')


if __name__ == "__main__":
    main()
