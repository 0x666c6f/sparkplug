"""docs/SDK.md: its code runs as it stands there, and what it refers to exists. The code runs against `sparkplug serve`
of this checkout, which `support.built` makes first with `cargo build`."""
import contextlib
import io
import json
import re
import unittest

from support import DESCRIPTION, REPOSITORY, Server, scripted_model

import sparkplug_client
from test_openapi import WEATHER

GUIDE = (REPOSITORY / "docs/SDK.md").read_text()
BLOCKS = [code for label, code in re.findall(r"^```python(.*)\n((?:.*\n)*?)```$", GUIDE, re.MULTILINE) if label != " untested"]


class TheGuide(unittest.TestCase):
    def test_the_code_runs(self):
        names, printed = {}, []
        with Server(scripted_model(**WEATHER)) as server:
            for code in BLOCKS:
                with self.subTest(code), contextlib.redirect_stdout(io.StringIO()) as out:
                    exec(compile(code.replace("http://127.0.0.1:8000", server.url), "docs/SDK.md", "exec"), names)
                printed.append(out.getvalue())
        for beginning, output in [
            ("with client.chat_stream", r"I need the weather\.Usage\("),
            ("def get_weather", r"It is 18 °C and clear in Paris\.\n"),
            ("document =", r"\d\d? of 1\d{3} tokens were in the cache\n1\d{3} of 1\d{3} tokens were in the cache\n"),
            ("import json", r"-?\d+\n"),
            ("from sparkplug_client import MISTRAL", r"<s>\[AVAILABLE_TOOLS\].*\[INST\]How is the weather in Paris\?\[/INST\]\nI need the weather\. \[ToolCall\("),
            ("from sparkplug_client import ApiError", "400 invalid_value temperature .*\n"),
        ]:
            (at,) = [i for i, code in enumerate(BLOCKS) if code.startswith(beginning)]
            self.assertRegex(printed[at], f"^{output}")

    def test_ten_lines_do(self):
        self.assertGreater(len(BLOCKS), 9)
        for code in BLOCKS:
            self.assertLessEqual(len([line for line in code.splitlines() if line.strip()]), 10, code)

    def test_what_it_refers_to_is_there(self):
        for text in (GUIDE, (REPOSITORY / "sdk/README.md").read_text()):
            directory = REPOSITORY / ("docs" if text is GUIDE else "sdk")
            for target in re.findall(r"\]\(([^)#]+)\)", text):
                self.assertTrue((directory / target).exists(), target)
        for example in (REPOSITORY / "sdk/python/examples").glob("*.py"):
            self.assertIn(f"(../sdk/python/examples/{example.name})", GUIDE)

    def test_it_has_every_endpoint_and_every_method(self):
        for path, operations in json.loads(DESCRIPTION.read_text())["paths"].items():
            for verb in operations:
                self.assertIn(f"`{verb.upper()} {path}`", GUIDE)
        table = {name for line in re.findall(r"^\| (.*?) \| `(?:GET|POST) ", GUIDE, re.MULTILINE) for name in re.findall(r"`(\w+)`", line)}
        for kind in (sparkplug_client.Client, sparkplug_client.AsyncClient):
            self.assertEqual({name for name in dir(kind) if not name.startswith("_")}, table | {"close"})
        self.assertIn("`close()`", GUIDE)  # the one method that asks the server nothing

    def test_it_has_every_chat_format(self):
        formats = {name: value for name, value in vars(sparkplug_client).items() if isinstance(value, sparkplug_client.ChatFormat)}
        table = re.findall(r"^\| ([\w-]+) \| `([A-Z\d_]+)` \| (.*?) \| (.*) \|$", GUIDE, re.MULTILINE)
        self.assertEqual({name: value.name for name, value in formats.items()}, {constant: model for model, constant, _, _ in table})

        def knows(format, effort):
            try:
                return bool(format.render("Hi", reasoning_effort=effort))
            except ValueError:
                return False

        efforts = {effort for row in table for effort in re.findall(r"`(\w+)`", row[2])}
        for _, constant, listed, ends in table:
            format = formats[constant]
            self.assertEqual(set(re.findall(r"`(\w+)`", listed)), {effort for effort in efforts if knows(format, effort)}, constant)
            (default,) = re.findall(r"\*\*`(\w+)`\*\*", listed)
            self.assertEqual(str(format.render("Hi")), str(format.render("Hi", reasoning_effort=default)))
            ends = [(name.replace("\\|", "|"), int(id)) for name, id in re.findall(r"`(\S+)` \((\d+)\)", ends)]
            self.assertEqual(ends, [(name, format.control_tokens[name]) for name in format.end_tokens])

    def test_it_names_every_exception(self):
        errors = {name for name in sparkplug_client.__all__ if isinstance(getattr(sparkplug_client, name), type) and issubclass(getattr(sparkplug_client, name), Exception)}
        self.assertEqual({name for name in errors if f"`{name}`" not in GUIDE}, set())
        table = set(re.findall(r"^\| `([A-Z]\w+)` \|", GUIDE, re.MULTILINE))
        self.assertEqual(table, errors - {"ApiError", "SparkplugError"})


if __name__ == "__main__":
    unittest.main()
