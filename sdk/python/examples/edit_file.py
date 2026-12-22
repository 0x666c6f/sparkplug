"""Has the model change a file, and shows the difference.

    python3 edit_file.py settings.py "Double every timeout"
    python3 edit_file.py settings.py "Double every timeout" --write

The model writes the whole file anew, although most of it stays as it is. `prediction` tells the server
what the answer will be for the most part, which it can use to write it faster. It never changes the answer.
"""
import argparse
import difflib
import re
import sys
from pathlib import Path

from sparkplug_client import Client

parser = argparse.ArgumentParser()
parser.add_argument("file", type=Path)
parser.add_argument("change", help="what to do, in words")
parser.add_argument("--write", action="store_true", help="write the file, and not only show the difference")
args = parser.parse_args()

before = args.file.read_bytes().decode()  # With its line ends as they are.
answer = Client().chat(
    [
        {"role": "system", "content": "You edit files. Answer with the whole file as it is after the change, and with nothing else."},
        {"role": "user", "content": f"{args.change}\n\n{before}"},
    ],
    prediction=before,
    temperature=0,
)
if answer.finish_reason != "stop":
    sys.exit(f"The answer is not complete: {answer.finish_reason}")
# Models like to put a file between ``` lines, whatever they are told. Some files have such lines of their own.
fence = r"(?s)\s*```[^\n]*\n(.*)```\s*"
fenced = None if re.fullmatch(fence, before) else re.fullmatch(fence, answer.text)
after = fenced[1] if fenced else answer.text
if before.endswith("\n") and not after.endswith("\n"):
    after += "\n"

name = str(args.file)
sys.stdout.writelines(difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True), name, name))
if args.write:
    args.file.write_bytes(after.encode())
