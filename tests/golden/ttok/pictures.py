#!/usr/bin/env python3
"""Goldens of prompts with pictures: writes `pictures.jsonl` next to this file, with `mistral_common` on the CPU.

  PY=/path/to/venv/bin/python     # a Python that has mistral_common with its `image` extra
  $PY -I -B pictures.py           # rewrite the file
  $PY -I -B pictures.py --check   # exit with 1 if it is not reproduced

A line has the messages of a chat request, with each picture as `{"type": "picture", "size": [width, height]}`, and the
token ids that the reference lays them out to with `tekken_mini.json`, or that it refuses them. What is in a picture
does not matter for the layout, so the reader of the file makes one of that size. The encoder is the one of sparkplug's
tiny fixture: patches of 4 pixels, merged 2 by 2, and no side longer than 64 pixels.
"""
import argparse
import base64
import io
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENCODER = {"image_patch_size": 4, "max_image_size": 64, "spatial_merge_size": 2}


def user(*parts):
    return {"role": "user", "content": [part if isinstance(part, dict) else {"type": "text", "text": part} for part in parts]}


def picture(width, height):
    return {"type": "picture", "size": [width, height]}


def called(*ids):
    """The assistant calls a tool, once for each id."""
    function = {"name": "look", "arguments": "{}"}
    return {"role": "assistant", "tool_calls": [{"id": id, "type": "function", "function": function} for id in ids]}


def result(id, *parts):
    return {**user(*parts), "role": "tool", "tool_call_id": id}


SMALL, WIDE, TALL = picture(8, 8), picture(40, 16), picture(16, 24)
ANSWER = {"role": "assistant", "content": "A cat."}
ASK = {"role": "user", "content": "Look at the chart."}
CASES = [
    ("picture-text", [user(WIDE, "What is this?")]),
    ("text-picture", [user("What is this?", WIDE)]),
    ("picture-alone", [user(WIDE)]),
    ("text-text-picture", [user("Look.", " What is this?", WIDE)]),
    ("text-picture-text", [user("Look:", WIDE, "What is this?")]),
    ("picture-picture-text", [user(WIDE, SMALL, "Which is wider?")]),
    ("text-picture-picture", [user("Which is wider?", WIDE, SMALL)]),
    ("text-picture-text-picture", [user("One:", WIDE, "Two:", SMALL)]),
    ("picture-text-picture", [user(WIDE, "and", SMALL)]),
    ("empty-text-picture", [user("", WIDE)]),
    ("system", [{"role": "system", "content": "Be brief."}, user("What is this?", TALL)]),
    ("two-turns", [user("What is this?", WIDE), ANSWER, user("And this?", TALL)]),
    ("a-text-after-a-picture", [user(WIDE, "What is this?"), ANSWER, {"role": "user", "content": "Are you sure?"}]),
    ("two-messages-of-the-user", [{"role": "user", "content": "Look."}, user("What is this?", WIDE)]),
    ("a-picture-then-a-text-message", [user(WIDE), {"role": "user", "content": "What is this?"}]),
    ("two-messages-with-pictures", [user("One.", WIDE), user("Two.", SMALL)]),
    ("a-text-that-looks-like-a-picture", [user("[IMG][IMG_END]", SMALL)]),
    ("scaled-to-the-longest-side", [user(picture(300, 100), "?")]),
    ("scaled-from-a-square", [user(picture(500, 500), "?")]),
    ("rounded-up-to-whole-tokens", [user(picture(9, 17), "?")]),
    ("one-pixel", [user(picture(1, 1), "?")]),
    ("very-long", [user(picture(1000, 3), "?")]),
    ("tool-picture", [ASK, called("call00001"), result("call00001", WIDE)]),
    ("tool-text-picture", [ASK, called("call00001"), result("call00001", "chart.png", WIDE)]),
    ("tool-picture-text", [ASK, called("call00001"), result("call00001", WIDE, "chart.png")]),
    ("tool-text-text-picture", [ASK, called("call00001"), result("call00001", "One ", "file:", WIDE)]),
    ("tool-text-picture-text", [ASK, called("call00001"), result("call00001", "One:", WIDE, "and no other")]),
    ("tool-text-picture-picture", [ASK, called("call00001"), result("call00001", "Two:", WIDE, SMALL)]),
    ("tool-empty-text-picture", [ASK, called("call00001"), result("call00001", "", WIDE)]),
    ("two-tools-with-pictures", [ASK, called("call00001", "call00002"), result("call00002", "b", TALL), result("call00001", "a", WIDE)]),
    ("tool-picture-then-the-user", [ASK, called("call00001"), result("call00001", WIDE), user("Like this?", SMALL)]),
    ("tool-picture-then-an-answer", [user(SMALL, "Another?"), called("call00001"), result("call00001", TALL), ANSWER, ASK]),
    ("picture-in-the-system-prompt-refused", [{"role": "system", "content": [WIDE]}, user("hi")]),
    ("picture-of-the-assistant-refused", [user("hi"), {"role": "assistant", "content": [WIDE]}, user("hi")]),
]


def sent(content):
    """The content as a client sends it."""
    from PIL import Image

    if content is None or isinstance(content, str):
        return content
    parts = []
    for part in content:
        if part["type"] == "picture":
            file = io.BytesIO()
            Image.new("RGB", tuple(part["size"]), (200, 30, 30)).save(file, "PNG")
            url = "data:image/png;base64," + base64.b64encode(file.getvalue()).decode()
            part = {"type": "image_url", "image_url": {"url": url}}
        parts.append(part)
    return parts


def rendered():
    from mistral_common.exceptions import MistralCommonException
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.base import MediaEncodingPolicy
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from pydantic import ValidationError

    config = json.loads((HERE / "tekken_mini.json").read_text())
    config["image"] = ENCODER
    with tempfile.TemporaryDirectory() as directory:
        file = Path(directory) / "tekken.json"
        file.write_text(json.dumps(config))
        tokenizer = MistralTokenizer.from_file(str(file))
    lines = []
    for name, messages in CASES:
        line = {"id": name, "messages": messages}
        request = {"messages": [{**message, "content": sent(message.get("content"))} for message in messages]}
        try:
            line["tokens"] = tokenizer.encode_chat_completion(
                ChatCompletionRequest.from_openai(**request), media_encoding_policy=MediaEncodingPolicy.TOKENIZED
            ).tokens
        except (MistralCommonException, ValidationError, ValueError) as error:
            line["error"] = type(error).__name__
        if ("error" in line) != name.endswith("-refused"):
            raise SystemExit(f"{name}: {line}")
        lines.append(json.dumps(line, ensure_ascii=False, separators=(", ", ": ")))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    check, file, text = parser.parse_args().check, HERE / "pictures.jsonl", rendered()
    if check and file.read_text() != text:
        sys.exit(f"{file.name} is not reproduced")
    if not check:
        file.write_text(text)
    print(f"{file.name}: {len(CASES)} cases {'reproduced' if check else 'written'}")


if __name__ == "__main__":
    main()
