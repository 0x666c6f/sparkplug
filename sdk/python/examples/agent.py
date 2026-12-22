"""An agent that answers a question about the files in a folder. The model decides which ones to read.

    python3 agent.py ~/notes "When does the train to Lyon leave?"
"""
import sys
from pathlib import Path
from typing import Annotated

from sparkplug_client import Client

if len(sys.argv) != 3:
    sys.exit(__doc__)
folder, question = Path(sys.argv[1]), sys.argv[2]


def list_files() -> list[str]:
    """The names of the files there are."""
    return sorted(path.name for path in folder.iterdir() if path.is_file())


def read_file(name: Annotated[str, "one of the names from list_files"]) -> str:
    """The text of a file."""
    if name not in list_files():
        raise ValueError(f"there is no file {name!r}")  # The model reads this, and can try again.
    return (folder / name).read_text("utf-8")


client = Client()
tools = [list_files, read_file]
messages = [{"role": "user", "content": question}]
for _ in range(20):
    answer = client.chat(messages, tools=tools)
    messages.append(answer.message)
    if not answer.tool_calls:
        print(answer.text)
        break
    for call in answer.tool_calls:
        print(f"[{call.name} {call.arguments}]", file=sys.stderr)
    messages += answer.run_tools(tools)
else:
    sys.exit("The model has no answer after 20 rounds.")
