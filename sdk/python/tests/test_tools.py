"""Functions as tools: how they are described to the model, and how its calls are run."""
import asyncio
import functools
import time
import unittest
import warnings
from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from support import CLIENTS, Stub, call, for_each_client, reply, stream

from sparkplug_client import Response, ToolCall, function_tool
from sparkplug_client._answers import ChatAnswer
from sparkplug_client._tools import tool_for_chat, tool_for_response


def chat_answer(*calls: "tuple[str, str]") -> ChatAnswer:
    """An answer that calls functions: the name and the arguments of each."""
    made = [{"id": f"id{i}", "type": "function", "function": {"name": name, "arguments": arguments}} for i, (name, arguments) in enumerate(calls)]
    message = {"role": "assistant", "content": None, "tool_calls": made}
    return ChatAnswer.of({"choices": [{"index": 0, "message": message, "logprobs": None, "finish_reason": "tool_calls"}]})


class Described(unittest.TestCase):
    def test_a_function(self):
        def search(
            query: str,
            kind: Literal["book", "film"],
            limit: Annotated[int, "how many at most"] = 10,
            score: Optional[float] = None,
            tags: "list[str]" = (),
            filters: Dict[str, Union[int, bool]] = {},
            anything: Any = None,
            untyped=None,
        ) -> str:
            """Searches the library.

            By title and author.
            """

        self.assertEqual(function_tool(search), {"type": "function", "function": {
            "name": "search",
            "description": "Searches the library.\n\nBy title and author.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "kind": {"enum": ["book", "film"]},
                    "limit": {"type": "integer", "description": "how many at most"},
                    "score": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "filters": {"type": "object", "additionalProperties": {"anyOf": [{"type": "integer"}, {"type": "boolean"}]}},
                    "anything": {},
                    "untyped": {},
                },
                "required": ["query", "kind"],
            },
        }})

    def test_a_function_without_parameters(self):
        def now():
            pass

        self.assertEqual(function_tool(now)["function"], {"name": "now", "description": "", "parameters": {"type": "object", "properties": {}}})

    def test_methods_and_newer_unions(self):
        class Shop:
            def price(self, item: "str | None") -> float:
                """The price of an item."""

        self.assertEqual(function_tool(Shop().price)["function"]["parameters"]["properties"], {"item": {"anyOf": [{"type": "string"}, {"type": "null"}]}})

    def test_what_a_model_cannot_call(self):
        def star(*names: str): ...
        def positional(name: str, /): ...
        def odd(when: time.struct_time): ...
        def nested(whens: List[time.struct_time]): ...

        for function, message in [(star, "gives its arguments by name"), (positional, "gives its arguments by name"),
                                  (odd, "`when` is of the type .*struct_time.*describe the tool with a dict"), (nested, "`whens` is of the type")]:
            with self.assertRaisesRegex(TypeError, message):
                function_tool(function)

    def test_either_form_does_for_either_endpoint(self):
        nested = {"type": "function", "function": {"name": "f", "parameters": {}}}
        flat = {"type": "function", "name": "f", "parameters": {}}
        for tool in (nested, flat):
            self.assertEqual((tool_for_chat(tool), tool_for_response(tool)), (nested, flat))


class Run(unittest.TestCase):
    def test_results_go_back_as_text(self):
        def add(a: int, b: int = 1) -> int:
            return a + b

        def tell() -> str:
            return "a text"

        def look() -> dict:
            return {"é": [1, None]}

        answer = chat_answer(("add", '{"a": 2}'), ("tell", "{}"), ("look", "{}"))
        self.assertEqual(answer.run_tools([add, tell, look]), [
            {"role": "tool", "tool_call_id": "id0", "name": "add", "content": "3"},
            {"role": "tool", "tool_call_id": "id1", "name": "tell", "content": "a text"},
            {"role": "tool", "tool_call_id": "id2", "name": "look", "content": '{"é": [1, null]}'},
        ])
        item = {"type": "function_call", "id": "fc_1", "call_id": "id0", "name": "add", "arguments": '{"a": 2}', "status": "completed"}
        response = Response.of({"output": [item], "status": "completed", "usage": None})
        self.assertEqual(response.run_tools([add]), [{"type": "function_call_output", "call_id": "id0", "output": "3"}])

    def test_what_goes_wrong_is_told_to_the_model(self):
        def divide(a: int, b: int) -> float:
            return a / b

        def table() -> dict:
            return {(1, 2): 3}

        for name, arguments, told in [
            ("divide", '{"a": 1, "b": 0}', "Error: ZeroDivisionError: division by zero"),
            ("divide", '{"a": 1}', "Error: TypeError: .*missing 1 required positional argument: 'b'"),
            ("divide", '{"a": 1, "c": 2}', "Error: TypeError: .*unexpected keyword argument 'c'"),
            ("divide", '{"a": 1, "b"', "Error: JSONDecodeError: "),
            ("divide", "[1, 2]", r"Error: ValueError: the arguments are not a JSON object: \[1, 2\]"),
            ("divide", "[" * 100_000, "Error: ValueError: the arguments are nested too deeply"),
            ("table", "{}", "Error: TypeError: keys must be str"),
            ("multiply", "{}", "Error: there is no function 'multiply'; there are: divide, table"),
        ]:
            answer = chat_answer((name, arguments))
            with self.assertLogs("sparkplug_client", "WARNING"):
                results = [answer.run_tools([divide, table]), asyncio.run(answer.arun_tools([divide, table]))]
            for (result,) in results:
                self.assertRegex(result["content"], f"^{told}")

    def test_an_interrupt_is_not_told_to_the_model(self):
        def interrupted() -> None:
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            chat_answer(("interrupted", "{}")).run_tools([interrupted])

    def test_coroutine_functions_run_side_by_side(self):
        together = []

        async def slow(n: int) -> int:
            together.append(n)
            while len(together) < 3:
                await asyncio.sleep(0)
            return n

        def quick(n: int) -> int:
            together.append(n)
            return n

        answer = chat_answer(("slow", '{"n": 1}'), ("slow", '{"n": 2}'), ("quick", '{"n": 3}'))
        results = asyncio.run(asyncio.wait_for(answer.arun_tools([slow, quick]), 5))
        self.assertEqual([result["content"] for result in results], ["1", "2", "3"])
        with self.assertRaisesRegex(TypeError, "slow is a coroutine function.*arun_tools"):
            answer.run_tools([slow, quick])

    def test_a_coroutine_function_that_does_not_look_like_one(self):
        """With a decorator around it that shows only when it is called. The model is not to read that there is `<coroutine object>`."""

        def decorated(function: Any) -> Any:
            @functools.wraps(function)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                return function(*args, **kwargs)

            return wrapper

        @decorated
        async def slow(n: int) -> int:
            return n

        answer = chat_answer(("slow", '{"n": 1}'))
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter("always")
            with self.assertRaisesRegex(TypeError, "^slow is a coroutine function: .*arun_tools"):
                answer.run_tools([slow])
        self.assertEqual(warned, [], "none was left that nobody waits for")
        self.assertEqual(asyncio.run(answer.arun_tools([slow]))[0]["content"], "1")

    def test_the_arguments(self):
        for arguments, message in [("[" * 100_000, "^the arguments are nested too deeply$"), ('"x"', "^the arguments are not a JSON object: "), ("", "Expecting value")]:
            with self.assertRaisesRegex(ValueError, message):
                ToolCall("id0", "f", arguments).kwargs()


class CompleteBatch(unittest.TestCase):
    def test_only_a_bool_can_enable_the_policy(self):
        for kind in CLIENTS:
            with self.assertRaises(TypeError):
                kind(require_complete_batch="false")

    def test_no_tools_from_a_chat_so_far(self):
        choice = {"index": 0, "delta": {"tool_calls": [
            {"index": 0, "id": "abc", "function": {"name": "save", "arguments": "{}"}}
        ]}}
        with Stub(stream({"choices": [choice]}, "[DONE]")) as stub:
            with CLIENTS[0](stub.url, model="m", require_complete_batch=True).chat_stream("Hi") as pieces:
                next(pieces)
                self.blocked(pieces.answer)

    @for_each_client
    def test_chat_checks_each_choice_before_any_callback(self, kind):
        first = {"id": "abc123def", "type": "function", "function": {"name": "save", "arguments": "{} "}}
        message = {"role": "assistant", "tool_calls": [first]}
        choices = [{"index": i, "message": message, "finish_reason": end} for i, end in enumerate(("length", "tool_calls"))]
        chunks = [{"choices": [{"index": c["index"], "finish_reason": c["finish_reason"],
                                "delta": {"tool_calls": [{"index": 0, **first}]}}]} for c in choices]
        with Stub(reply(200, {"choices": choices}), stream(*chunks, "[DONE]"), reply(200, {"choices": choices})) as stub:
            client = kind(stub.url, model="m", require_complete_batch=True)
            plain = kind(stub.url, model="m")
            for answer in [call(client, "chat", "Hi"), call(client, "chat_stream", "Hi")[1]]:
                self.assertEqual(answer.tool_calls[0].arguments, "{} ")
                self.blocked(answer)
                self.blocked(answer.choices[0])
                self.allowed(answer.choices[1])
            self.allowed(call(plain, "chat", "Hi"))
        for request, count in zip(stub.received, (1, 1, 0), strict=True):
            self.assertEqual(request.head.lower().count("x-sparkplug-require-complete-batch: true"), count)
            self.assertNotIn("require_complete_batch", request.json)

    @for_each_client
    def test_responses_checks_terminal_and_item_status(self, kind):
        first = {"type": "function_call", "name": "save", "arguments": "{}", "call_id": "abc", "status": "completed"}
        last = dict(first, status="incomplete", call_id="def", arguments="{")
        for status, items in [("incomplete", [first]), ("incomplete", [first, last]), ("completed", [first, last]),
                              ("completed", [first]), ("completed", [first, dict(first, call_id="def")])]:
            body = {"status": status, "output": items}
            with Stub(reply(200, body), stream({"type": "response." + status, "response": body})) as stub:
                client = kind(stub.url, model="m", require_complete_batch=True)
                for answer in [call(client, "respond", "Hi"), call(client, "respond_stream", "Hi")[1]]:
                    self.assertEqual(answer.output, items)
                    if status == "completed" and last not in items:
                        self.allowed(answer)
                    else:
                        self.blocked(answer)
            for request in stub.received:
                self.assertNotIn("x-sparkplug-require-complete-batch", request.head.lower())

    def blocked(self, answer):
        calls = []

        def save():
            calls.append("saved")

        with self.assertRaisesRegex(ValueError, "incomplete"):
            answer.run_tools([save])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            asyncio.run(answer.arun_tools([save]))
        self.assertEqual(calls, [])

    def allowed(self, answer):
        calls = []

        def save():
            calls.append("saved")
            return "ok"

        answer.run_tools([save])
        asyncio.run(answer.arun_tools([save]))
        self.assertEqual(calls, ["saved"] * (2 * len(answer.tool_calls)))


if __name__ == "__main__":
    unittest.main()
