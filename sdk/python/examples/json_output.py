"""Has the model take facts out of a text, as JSON that fits a schema.

    python3 json_output.py "Ada Lovelace was born in London in 1815."
"""
import json
import sys

from sparkplug_client import Client

PERSON = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "born": {"type": "integer"}},
    "required": ["name", "born"],
    "additionalProperties": False,
}

if len(sys.argv) != 2:
    sys.exit(__doc__)
answer = Client().chat(
    f"Who is this about, and when were they born?\n\n{sys.argv[1]}",
    response_format={"type": "json_schema", "json_schema": {"name": "person", "schema": PERSON, "strict": True}},
)
if answer.finish_reason != "stop":
    sys.exit(f"The answer is not complete ({answer.finish_reason}): {answer.text}")
person = json.loads(answer.text)
print(f"{person['name']}, born in {person['born']}")
