#!/usr/bin/env python3
"""Golden prompt-rendering corpus (T-TOK, the subset without tools) from `mistral_common`.

Usage:
    python3 -I tools/tok_golden.py <tekken.json> <out.json>

Needs `mistral_common==2.0.0rc1` (API_AND_CLI.md §6.4) in the interpreter that runs it, for example a
virtual environment under /tmp. CPU only; reads nothing but `tekken.json`.

Every case is an OpenAI-style request — `messages` (roles `system`, `user`, `assistant`; `content` a
string or a list of `{"type": "text"}` parts; an assistant's `reasoning`; `prefix`) and an optional
`reasoning_effort` — rendered with `MistralTokenizer.encode_chat_completion`, the path that normalizes
(merges consecutive messages of one role), validates and tokenizes. The output records the ids, or the
exception a rejected request raises. `ChatDialect::render` must reproduce every case
(crates/sparkplug-format/tests/tok_golden.rs).

A case is rejected exactly if its name ends in `_refused`. Where that is not so, or anything but a rejection
goes wrong, nothing is written: the corpus would hold a defect of this script against `ChatDialect`.
"""
import argparse
import json
import sys
from pathlib import Path

import mistral_common
from mistral_common.protocol.instruct.messages import AssistantMessage, SystemMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ckpt_inventory import write_whole  # noqa: E402

VERSION = "2.0.0rc1"
TOKENIZER = "v15"  # which tests/tok_golden.rs asks of the corpus


def s(text):
    return {"role": "system", "content": text}


def u(text):
    return {"role": "user", "content": text}


def a(text, **kw):
    return {"role": "assistant", "content": text, **kw}


def parts(*texts):
    return [{"type": "text", "text": t} for t in texts]


UNICODE = "Ünïcödé — 日本語のテキスト, emoji 🚀👩‍👩‍👧, e\u0301 combining, \u200b zero width, RTL שלום"

CASES = [
    # Settings: absent (the tokenizer's default applies), each allowed value, refused values.
    ("one_user", [u("Hello!")], None),
    ("one_user_low", [u("Hello!")], "low"),
    ("one_user_high", [u("Hello!")], "high"),
    ("one_user_max", [u("Hello!")], "max"),
    ("effort_none_refused", [u("Hello!")], "none"),
    ("effort_medium_refused", [u("Hello!")], "medium"),
    # System messages.
    ("system_user", [s("You are terse."), u("Hi")], None),
    ("system_user_low", [s("You are terse."), u("Hi")], "low"),
    ("two_systems", [s("First."), s("Second."), u("Hi")], None),
    ("system_between_users", [u("A"), s("Mid-conversation system."), u("B")], None),
    ("system_only", [s("Only a system prompt.")], None),
    ("system_empty", [s(""), u("Hi")], None),
    ("system_parts", [{"role": "system", "content": parts("Part one. ", "Part two.")}, u("Hi")], None),
    # Multi-turn.
    ("two_turns", [u("What is 2+2?"), a("4."), u("And 3+3?")], None),
    ("three_turns_system", [s("Math tutor."), u("1+1?"), a("2"), u("2+2?"), a("4"), u("3+3?")], "max"),
    # Consecutive messages of one role are merged with "\n\n".
    ("merged_users", [u("First line."), u("Second line.")], None),
    ("merged_users_empty_middle", [u("A"), u(""), u("B")], None),
    ("merged_assistants", [u("Q"), a("Part 1."), a("Part 2."), u("Q2")], None),
    # Content as text parts: concatenated with nothing between them.
    ("user_parts", [{"role": "user", "content": parts("Hello", " ", "world")}], None),
    ("user_parts_merge", [{"role": "user", "content": parts("x", "y")}, u("z")], None),
    ("user_parts_empty", [{"role": "user", "content": parts("", "a", "")}], None),
    # Reasoning of earlier assistant turns.
    ("reasoning_turn", [u("Q"), a("Answer.", reasoning="Let me think."), u("Next")], None),
    ("reasoning_only", [u("Q"), a("", reasoning="Only thoughts."), u("Next")], None),
    ("reasoning_empty_is_absent", [u("Q"), a("Answer.", reasoning=""), u("Next")], None),
    ("reasoning_merged", [u("Q"), a("A1", reasoning="r1"), a("A2", reasoning="r2"), u("N")], None),
    ("reasoning_after_text", [u("Q"), a("A1"), a("A2", reasoning="r2"), u("N")], None),
    ("reasoning_then_text", [u("Q"), a("", reasoning="r1"), a("A2"), u("N")], None),
    # Prefix: the last assistant message, continued; only its trailing spaces are removed.
    ("prefix", [u("Write a haiku."), a("Autumn wind,   ", prefix=True)], None),
    ("prefix_newline_kept", [u("Q"), a("Line one\n", prefix=True)], None),
    ("prefix_tab_kept", [u("Q"), a("x \t ", prefix=True)], None),
    ("prefix_with_reasoning", [u("Q"), a("Partial  ", reasoning="Thinking", prefix=True)], None),
    ("prefix_merged", [u("Q"), a("One. "), a("Two  ", prefix=True)], None),
    ("prefix_not_last_refused", [u("Q"), a("x", prefix=True), u("y")], None),
    # Structure.
    ("assistant_last_refused", [u("Q"), a("A")], None),
    ("assistant_first", [a("Hello, I am here."), u("Hi")], None),
    ("assistant_only_refused", [a("Alone.")], None),
    ("two_assistants_only_refused", [a("One."), a("Two.")], None),
    ("system_after_assistant_refused", [u("Q"), a("A"), s("S"), u("N")], None),
    ("system_last", [u("Q"), s("S")], None),
    ("assistant_empty_refused", [u("Q"), a(""), u("N")], None),
    ("empty_conversation_refused", [], None),
    ("user_empty", [u("")], None),
    # Text that looks like markup is ordinary text.
    ("markers_as_text", [u("[INST] not a marker [/INST] </s> <s> [THINK]x[/THINK] [MODEL_SETTINGS]")], None),
    # Whitespace and Unicode.
    ("whitespace", [u("  leading and trailing  "), a("\n\nnewlines\r\n"), u("\ttab\t")], None),
    ("unicode", [s(UNICODE), u(UNICODE), a(UNICODE), u(UNICODE + "?")], "low"),
    ("numbers_code", [u("x = f(3.14159) // 42; 1234567890 12345\nfor i in range(10):\n    print(i)")], None),
    ("long_user", [u(" ".join(f"word{i}" for i in range(400)))], None),
]


def message(m):
    role = m["role"]
    if role == "system":
        return SystemMessage.from_openai(m)
    if role == "user":
        return UserMessage.from_openai(m)
    # `from_openai` does not read `prefix` (OpenAI has no such field): it is set on the message.
    msg = AssistantMessage.from_openai({k: v for k, v in m.items() if k != "prefix"})
    return msg.model_copy(update={"prefix": m.get("prefix", False)})


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tekken", help="the tekken.json of the model")
    ap.add_argument("out", help="the corpus to write")
    args = ap.parse_args()
    if mistral_common.__version__ != VERSION:
        sys.exit(f"mistral_common {mistral_common.__version__}, expected {VERSION}")
    from mistral_common.exceptions import MistralCommonException  # the base of what the library raises on purpose
    try:
        tok = MistralTokenizer.from_file(args.tekken)
    except (OSError, ValueError, MistralCommonException) as e:
        sys.exit(f"{args.tekken}: {type(e).__name__}: {e}")
    tokenizer = tok.instruct_tokenizer.tokenizer.version.value
    if tokenizer != TOKENIZER:
        sys.exit(f"{args.tekken}: a tokenizer of {tokenizer}, the corpus is of {TOKENIZER}")
    cases = []
    for name, messages, effort in CASES:
        request = {"messages": messages}
        if effort is not None:
            request["reasoning_effort"] = effort
        case = {"name": name, "request": request}
        try:
            r = ChatCompletionRequest(messages=[message(m) for m in messages], reasoning_effort=effort)
            case["tokens"] = tok.encode_chat_completion(r).tokens
        except MistralCommonException as e:  # a rejection is a result; an AttributeError is not
            case["error"] = f"{type(e).__name__}: {e}"
        cases.append(case)
    wrong = [f"{c['name']}: {c.get('error', 'accepted')}" for c in cases if ("error" in c) != c["name"].endswith("_refused")]
    if wrong:
        sys.exit("\n".join([f"{len(wrong)} of {len(cases)} cases went against their name, nothing was written:", *wrong]))
    doc = {
        "generator": f"tools/tok_golden.py, mistral_common {VERSION}, MistralTokenizer.encode_chat_completion",
        "tokenizer": tokenizer,
        "cases": cases,
    }
    try:
        write_whole(args.out, json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=1) + "\n")
    except OSError as e:
        sys.exit(f"{args.out}: {e.strerror}")
    rejected = sum("error" in c for c in cases)
    print(f"{len(cases)} cases, {rejected} rejected -> {args.out}")


if __name__ == "__main__":
    main()
