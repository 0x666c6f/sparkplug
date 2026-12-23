"""The examples, run as anybody would run them, against the real server.

The models are scripted (see `scripted`): they show that the programs work, and nothing about what a model
can do. A stub between the two notes the requests, which have to be as `sdk/openapi.json` describes them.
"""
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any, List

from support import DESCRIPTION, PYTHON, Received, Server, Stub, forward, new_directory, reply, scripted_model

from schema import Schemas
from test_openapi import body_of

SCHEMAS = Schemas(json.loads(DESCRIPTION.read_text()))


class Examples(unittest.TestCase):
    def run_example(self, name: str, *arguments: Any, model: Path) -> "tuple[subprocess.CompletedProcess[str], List[Received]]":
        env = {name: value for name, value in os.environ.items() if not name.startswith("SPARKPLUG_")}
        with Server(model) as server, Stub(forward(server)) as stub:
            env.update(SPARKPLUG_BASE_URL=stub.url, PYTHONPATH=str(PYTHON), PYTHONDONTWRITEBYTECODE="1")
            command = [sys.executable, "-W", "error", str(PYTHON / "examples" / name), *map(str, arguments)]
            done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=100)
        posts = [request for request in stub.received if request.body]
        wrong = [error for request in posts for error in SCHEMAS.check(request.json, body_of(request.path), closed=True).errors]
        self.assertEqual(wrong != [], done.returncode != 0, f"the file: {wrong}, the server: {done.stderr}")
        return done, posts

    def test_without_arguments_they_say_how_they_are_used(self):
        for example in (PYTHON / "examples").glob("*.py"):
            env = {**os.environ, "PYTHONPATH": str(PYTHON), "PYTHONDONTWRITEBYTECODE": "1"}
            done = subprocess.run([sys.executable, example], env=env, capture_output=True, text=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertRegex(done.stderr, rf"(?m)^(usage:| *python3) {example.name} ")

    def test_agent(self):
        folder = new_directory()
        (folder / "trains.txt").write_text("Lyon 9:15\nParis 10:40\n")
        (folder / "shopping.txt").write_text("bread\n")
        model = scripted_model(
            user=["[THINK]", "The file trains.txt", " may say so.", "[/THINK]", "[TOOL_CALLS]", "read_file", "[ARGS]", '{"name": ', '"trains.txt"}'],
            tool=["The train", " to Lyon", " leaves at 9:15."],
        )
        done, asked = self.run_example("agent.py", folder, "When does the train to Lyon leave?", model=model)
        self.assertEqual((done.returncode, done.stdout), (0, "The train to Lyon leaves at 9:15.\n"), done.stderr)
        self.assertEqual(done.stderr, '[read_file {"name": "trains.txt"}]\n')
        self.assertEqual([tool["function"]["name"] for tool in asked[0].json["tools"]], ["list_files", "read_file"])
        question, call, result = asked[1].json["messages"]
        self.assertEqual(call["reasoning"], "The file trains.txt may say so.")
        self.assertEqual(result["content"], "Lyon 9:15\nParis 10:40\n", "the model gets the file to read")

    def test_edit_file(self):
        file = new_directory() / "settings.py"
        before, after = "# Seconds.\ntimeout = 5\n\nretries = 3\n", "# Seconds.\ntimeout = 10\n\nretries = 3\n"
        file.write_text(before)
        whole = ["# Seconds.\n", "timeout", " = 10\n\n", "retries", " = 3\n"]
        # Between ``` lines, as many models have it, and without them.
        for script in (["```python\n", *whole, "```"], whole):
            done, asked = self.run_example("edit_file.py", file, "Double every timeout", model=scripted_model(script))
            changes = [line for line in done.stdout.splitlines() if line[0] in "+-"]
            self.assertEqual((done.returncode, changes), (0, [f"--- {file}", f"+++ {file}", "-timeout = 5", "+timeout = 10"]), done.stderr)
            self.assertEqual(asked[0].json["prediction"], {"type": "content", "content": before})
            self.assertEqual(file.read_text(), before, "it is only written if that is wanted")
        self.run_example("edit_file.py", file, "Double every timeout", "--write", model=scripted_model(whole))
        self.assertEqual(file.read_text(), after)

        # Line ends stay as they are, and all that the program writes is in the difference it shows.
        file.write_bytes(b"a = 1\r\nb = 2\r\n")
        done, asked = self.run_example("edit_file.py", file, "Set b to 3", "--write", model=scripted_model(["a = 1\r\n", "b = 3\r\n"]))
        self.assertEqual((asked[0].json["prediction"]["content"], file.read_bytes()), ("a = 1\r\nb = 2\r\n", b"a = 1\r\nb = 3\r\n"))
        self.assertEqual(done.stdout.splitlines()[-3:], [" a = 1", "-b = 2", "+b = 3"])

        # A file that is between ``` lines itself keeps them.
        file.write_text("```sh\nsleep 5\n```\n")
        self.run_example("edit_file.py", file, "Double it", "--write", model=scripted_model(["```sh\n", "sleep 10\n", "```"]))
        self.assertEqual(file.read_text(), "```sh\nsleep 10\n```\n")

    def test_the_last_line_of_a_file(self):
        """It ends as it did, and the difference that is shown is the one that is written, line by line."""
        no_end = "\\ No newline at end of file"
        for before, answer, after, shown in [
            (b"a\r\nb\r\n", "a\r\nc", b"a\r\nc\r\n", [" a\r", "-b\r", "+c\r"]),
            (b"a\r\nb\r\n", "```\r\na\r\nc\r\n```", b"a\r\nc\r\n", [" a\r", "-b\r", "+c\r"]),
            (b"a\nb\n", "a\nc", b"a\nc\n", [" a", "-b", "+c"]),
            # Between ``` lines there is a line end in any case.
            (b"a\nb", "```\na\nc\n```\n", b"a\nc", [" a", "-b", no_end, "+c", no_end]),
            (b"a\r\nb", "```\r\na\r\nc\r\n```", b"a\r\nc", [" a\r", "-b", no_end, "+c", no_end]),
            (b"a\nb", "a\nc", b"a\nc", [" a", "-b", no_end, "+c", no_end]),
            (b"a\nb", "a\nb\n", b"a\nb\n", [" a", "-b", no_end, "+b"]),
            # A form feed is no line end.
            (b"a\n\x0cb\n", "a\n\x0cc\n", b"a\n\x0cc\n", [" a", "-\x0cb", "+\x0cc"]),
        ]:
            file = new_directory() / "file"
            file.write_bytes(before)
            models = reply(200, {"data": [{"id": "m", "max_model_len": 1}]})
            with self.subTest(before=before, answer=answer), Stub(models, reply(200, {"choices": [{"message": {"content": answer}, "finish_reason": "stop"}]})) as stub:
                env = {**os.environ, "SPARKPLUG_BASE_URL": stub.url, "PYTHONPATH": str(PYTHON), "PYTHONDONTWRITEBYTECODE": "1"}
                done = subprocess.run([sys.executable, str(PYTHON / "examples/edit_file.py"), str(file), "Change it", "--write"], env=env, capture_output=True)
                self.assertEqual((done.returncode, done.stderr, file.read_bytes()), (0, b"", after))
                self.assertEqual(done.stdout.decode().split("\n")[3:], [*shown, ""])

    def test_twenty_questions(self):
        document = new_directory() / "report.txt"
        document.write_text("".join(f"{n}: the tank holds {n * 7 % 90} litres.\n" for n in range(40)))
        done, asked = self.run_example("twenty_questions.py", document, model=scripted_model(["It says", " so."]))
        self.assertEqual((done.returncode, len(asked)), (0, 20), done.stderr)
        lines = done.stdout.splitlines()
        self.assertEqual(lines[1::2], ["It says so."] * 20)
        counts = [tuple(map(int, re.search(r"\((\d+) of (\d+) tokens cached\)$", line).groups())) for line in lines[:-1:2]]
        self.assertEqual(counts[0][0], 0)
        for cached, prompt in counts[1:]:
            self.assertGreater(cached / prompt, 0.9)
        read = sum(prompt - cached for cached, prompt in counts)
        self.assertEqual(lines[-1], f"The prompts had {sum(prompt for _, prompt in counts)} tokens, and the server read {read} of them.")

    def test_json_output(self):
        for says in [
            ['{"name": "Ada', ' Lovelace"', ', "born": ', "1815}"],
            # What does not fit the schema is not said: here a word before the object, and one before the number.
            ["Sure: ", '{"name": "Ada', ' Lovelace"', ', "born": ', "in ", "1815}"],
        ]:
            done, _ = self.run_example("json_output.py", "Ada Lovelace was born in London in 1815.", model=scripted_model(says))
            self.assertEqual((done.returncode, done.stdout), (0, "Ada Lovelace, born in 1815\n"), done.stderr)


if __name__ == "__main__":
    unittest.main()
