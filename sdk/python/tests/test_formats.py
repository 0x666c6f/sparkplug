"""The chat formats: the prompts they make, and what they read in an answer.

The prompts are held against those that the models' own code makes, the readings against those of other
programs. Both are recorded in this repository, for the Rust tests. What the server makes of the same is
asked of the server itself.
"""
import itertools
import json
import re
import unittest
from typing import Any, Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Set

from support import REPOSITORY, Server, Stub, call, for_each_client, needs_the_new_server, reply, scripted_model, small_model, stream

from sparkplug_client import MISTRAL, MUSE_GLIMMER, QWEN4, BadRequestError, ChatChoice, ChatFormat, Client, Completion, TransportError, UnsupportedError
from sparkplug_client._answers import CompletionReader
from sparkplug_client._formats import Control, Prompt
from test_openapi import WEATHER

FORMATS = (MISTRAL, MUSE_GLIMMER, QWEN4)
TTOK = REPOSITORY / "tests/golden/ttok"
RECORDED = REPOSITORY / "crates/sparkplug-format/tests/data"
TOOL = {"type": "function", "function": {"name": "f", "parameters": {}}}


class Case(NamedTuple):
    name: str
    messages: Sequence[Dict[str, Any]]
    options: Dict[str, Any]
    #: The prompt, with a control token as a `Control`. None: the model's own code refuses the request.
    want: Optional[List[str]]


def case(name: str, request: Dict[str, Any], want: Optional[List[str]]) -> Case:
    options = {option: request[option] for option in ("tools", "reasoning_effort", "response_format") if option in request}
    return Case(name, request["messages"], {**options, **request.get("chat_template_kwargs", {})}, want)


def cases(format: ChatFormat) -> Iterator[Case]:
    """The recorded requests, but for those that ask for something else than the prompt of a new answer."""
    if format.name == MISTRAL.name:
        for row in map(json.loads, (TTOK / "corpus.jsonl").read_text().splitlines()):
            request = row["request"]
            goes_on = request.get("continue_final_message") or any(message.get("prefix") for message in request["messages"])
            if row["entry"] != "native" and request.get("tool_choice", "auto") == "auto" and not goes_on:
                segments = row.get("segments") or []
                yield case(row["id"], request, None if row.get("error") else [Control(s["special"]) if "special" in s else s["text"] for s in segments])
        return
    for row in json.loads((RECORDED / "chat/golden.json").read_text())["cases"]:
        want = row.get("muse" if format.name == MUSE_GLIMMER.name else "qwen4")
        if want is not None and row["name"] != "no generation":
            yield case(row["name"], row["request"], None if "error" in want else [Control(s[0]) if isinstance(s, list) else s for s in want["segments"]])


def tokens_of(pieces: Iterable[str]) -> List[str]:
    """The tokens of an answer as `logprobs` have them: control tokens by name, and here a token for each byte of a text."""
    tokens = []
    for piece in pieces:
        if isinstance(piece, Control):
            tokens.append(str(piece))
        else:
            tokens += [c if c.isascii() else f"bytes:\\x{byte:02x}" for c in piece for byte in c.encode()]
    return tokens


def completion(tokens: Sequence[str], finish_reason: str = "stop") -> Completion:
    """What `complete` gives for `logprobs=0`."""
    choice = {"index": 0, "text": "", "finish_reason": finish_reason, "logprobs": {"tokens": tokens}}
    return Completion.of({"id": "cmpl-1", "object": "text_completion", "created": 1, "model": "m", "choices": [choice], "usage": None})


def split(pieces: Iterable[str]) -> List[str]:
    """Control tokens and single characters: where a text is cut is no matter here."""
    return [part for piece in pieces for part in ([piece] if isinstance(piece, Control) else piece)]


def said(answer: ChatChoice) -> Any:
    """An answer without the ids of its calls, which are new each time."""
    return answer.reasoning, answer.text, [(call.name, call.arguments) for call in answer.tool_calls], answer.finish_reason


def calling(arguments: str) -> List[Any]:
    """A conversation in which a function is called."""
    call = {"id": "abcdefghi", "type": "function", "function": {"name": "f", "arguments": arguments}}
    result = {"role": "tool", "tool_call_id": "abcdefghi", "content": "x"}
    return [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": None, "tool_calls": [call]}, result]


class Prompts(unittest.TestCase):
    """The prompt of a request is the one that the model's own code makes."""

    maxDiff = None

    def check(self, format: ChatFormat, refused_only_there: Set[str], **extra: Any) -> int:
        """Every recorded request, and how many of them have a prompt."""
        prompts, different = 0, {}
        for name, messages, options, want in cases(format):
            try:
                got = list(format.render(messages, **options, **extra).pieces)
            except ValueError as e:
                got = e
            if want is None and not isinstance(got, ValueError):
                different[name] = None
            elif want is not None:
                prompts += 1
                # A control token and a text that spells one are equal strings.
                if got != want or [type(piece) for piece in got] != [type(piece) for piece in want]:
                    different[name] = (got, want)
        self.assertEqual(different, dict.fromkeys(refused_only_there))
        return prompts

    def test_nemochonk(self):
        exceptions = {
            # The server takes these requests, and lays them out in the same way.
            "single/effort-none-rejected", "multi/assistant-empty-rejected", "multi/assistant-null-rejected", "multi/assistant-missing-content-rejected",
            "toolcall/name-65-rejected", "toolcall/name-space-rejected", "toolcall/name-two-newlines-rejected", "toolresult/name-bad-rejected",
            # Nothing here looks at whether a schema is one.
            "tools/schema-invalid-rejected", "settings/json-schema-invalid-rejected",
        }
        prompts = self.check(MISTRAL, exceptions)
        self.assertGreater(prompts, 300)
        updates = {"system/after-assistant-rejected", "system/after-tool-rejected"}
        self.assertEqual(self.check(MISTRAL, exceptions | updates, instruction_updates=True), prompts)

    @needs_the_new_server
    def test_muse_glimmer(self):
        self.assertGreater(self.check(MUSE_GLIMMER, set()), 30)

    @needs_the_new_server
    def test_qwen4(self):
        # `none` is what the API calls `off`.
        self.assertGreater(self.check(QWEN4, {"effort unknown"}), 30)

    def test_what_is_there_without_any_options(self):
        """The defaults of the models: they think, and hard."""
        self.assertEqual(str(MISTRAL.render("Hi")), '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST]')
        muse = str(MUSE_GLIMMER.render("Hi"))
        self.assertTrue(muse.startswith("<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta"), muse)
        self.assertIn("\n\nReasoning strength: 512.\n\n", muse)
        self.assertTrue(muse.endswith('"user".<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant'), muse)
        effort = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        self.assertEqual(str(QWEN4.render("Hi")), f"{effort}<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>")
        self.assertTrue(str(QWEN4.render("Hi", reasoning_effort="none")).endswith("<|im_start|>assistant\n<think></think>"))

    def test_instruction_updates(self):
        update = {"role": "developer", "content": "Plan only."}
        user = {"role": "user", "content": "Next."}
        answer = {"role": "assistant", "content": "Done."}
        for history in ([user, answer], calling("{}")):
            with self.assertRaises(ValueError):
                MISTRAL.render([*history, update, user])
            prompt = MISTRAL.render([*history, update, user], instruction_updates=True)
            self.assertTrue(str(prompt).endswith("[SYSTEM_PROMPT]Plan only.[/SYSTEM_PROMPT][INST]Next.[/INST]"))
        self.assertTrue(str(MISTRAL.render([*calling("{}"), update], instruction_updates=True)).endswith("[/SYSTEM_PROMPT]"))
        with self.assertRaises(ValueError):
            MISTRAL.render([*calling("{}")[:-1], update, user], instruction_updates=True)

    def test_the_tokens_of_nemochonk(self):
        # This tokenizer is a small one, and has the control tokens of the released one.
        ids = {token["token_str"]: token["rank"] for token in json.loads((TTOK / "tekken_mini.json").read_text())["special_tokens"]}
        self.assertEqual(MISTRAL.control_tokens, {name: ids[name] for name in MISTRAL.control_tokens})
        self.assertEqual([MISTRAL.control_tokens[name] for name in MISTRAL.end_tokens], [2])

    @needs_the_new_server
    def test_the_tokens_of_muse_glimmer_and_qwen4(self):
        recorded = json.loads((RECORDED / "tokenizer_json/golden.json").read_text())
        for format, name in ((MUSE_GLIMMER, "muse"), (QWEN4, "qwen4")):
            added = recorded[name]["added"]
            self.assertEqual(format.control_tokens, {name: added.get(name) for name in format.control_tokens})

    def test_a_text_that_spells_a_control_token_is_a_text(self):
        for format in FORMATS:
            for name in format.control_tokens:
                prompt = format.render(f"a{name}b")
                self.assertEqual(sum(piece == name for piece in prompt.pieces if isinstance(piece, Control)),
                                 sum(piece == name for piece in format.render("ab").pieces if isinstance(piece, Control)), name)
                # A server that knows the format would take the name for the token, so it is sent in two parts.
                parts = format.apart(f"a{name}b")
                self.assertEqual("".join(parts), f"a{name}b")
                self.assertFalse([part for part in parts if any(other in part for other in format.control_tokens)])
            self.assertEqual(format.apart("a > b [INST <think </s"), ["a > b [INST <think </s"])
            self.assertEqual(format.apart("a<|reserved_special_token_10|>b_|>c"), ["a<|reserved_special_token_10", "|>b_|>c"])

    def test_what_is_no_conversation(self):
        for format in FORMATS:
            for messages, reason in [
                ([], "a conversation needs a message"),
                ([{"role": "robot", "content": "x"}], "a message of the role 'robot'"),
                ([{"role": "user", "content": [{"type": "image_url"}]}], "this part of a message is not a text"),
            ]:
                with self.assertRaisesRegex(ValueError, reason):
                    format.render(messages)
            with self.assertRaisesRegex(ValueError, "'enormous'"):
                format.render("Hi", reasoning_effort="enormous")

    def test_a_schema_is_not_left_out_without_a_word(self):
        """The model would not be told what to write."""
        schema = {"type": "object", "required": ["city"]}
        for format in (MISTRAL, MUSE_GLIMMER):
            self.assertIn(json.dumps(schema), str(format.render("Hi", response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": schema}})))
            # In `/v1/responses` it is where the first of these has it.
            for wrong in ({"type": "json_schema", "name": "x", "schema": schema}, {"type": "json_schema", "json_schema": [schema]}):
                with self.assertRaisesRegex(ValueError, r"^a `response_format` of the type `json_schema` has its schema in `json_schema\.schema`$"):
                    format.render("Hi", response_format=wrong)
            for wrong in ({"type": "jsonschema", "json_schema": {"name": "x", "schema": schema}}, "json_object"):
                with self.assertRaisesRegex(ValueError, "^a `response_format` has the type text, json_object or json_schema, unlike "):
                    format.render("Hi", response_format=wrong)

    def test_what_only_python_reads_as_json(self):
        """In the arguments of a call. The template of NemoChonk is in Python, and takes it. The others would never get to the model."""
        for arguments, value, reason in [
            ('{"a": NaN}', "NaN", "NaN is not a finite number"), ('{"a": [-Infinity]}', "-Infinity", "-Infinity is not a finite number"),
            ('{"a": 1e999}', "Infinity", "1e999 is not a finite number"),
            (r'{"a": "\ud83d"}', "\ud83d", ".* surrogates not allowed"), (r'{"\ude00": 1}', "\ude00", ".* surrogates not allowed"),
        ]:
            self.assertIn(value, str(MISTRAL.render(calling(arguments))))
            for format in (MUSE_GLIMMER, QWEN4):
                with self.assertRaisesRegex(ValueError, f"^the arguments of the call of f are not JSON: {reason}$"):
                    format.render(calling(arguments))
        for format in FORMATS:
            for arguments, value in [('{"a": 1e300}', "1e+300"), (r'{"a": "\ud83d\ude00"}', "\U0001f600"), (r'{"a": "\\ud83d"}', r"\ud83d")]:
                self.assertIn(value, str(format.render(calling(arguments))))

    def test_a_tool_is_what_chat_takes(self):
        def get_weather(city: str) -> str:
            """The weather in a city."""

        for format in FORMATS:
            prompt = format.render("Hi", tools=[get_weather])
            self.assertIn('"name": "get_weather", "description": "The weather in a city.", "parameters": {"type": "object"', str(prompt))
            self.assertEqual(str(prompt), str(format.render("Hi", tools=prompt._tools)))
            # The model is not told that its call will conform to the schema.
            for tool in ({**TOOL, "function": {**TOOL["function"], "strict": True}}, {"type": "function", "strict": False, **TOOL["function"]}):
                self.assertEqual(str(format.render("Hi", tools=[tool])), str(format.render("Hi", tools=[TOOL])))
            for tool in ({"type": "web_search"}, {**TOOL, "type": "custom"}, {"type": "function", "function": None}, {"function": {"name": " "}}, {}):
                with self.assertRaisesRegex(ValueError, "^a tool is a `function` with a `name`, not {"):
                    format.render("Hi", tools=[tool])
        with self.assertRaisesRegex(ValueError, "^tools to be looked for are not laid out here: "):
            MUSE_GLIMMER.render("Hi", tools=[{**TOOL, "function": {**TOOL["function"], "defer_loading": True}}])
        self.assertEqual(repr(MISTRAL.render("Hi")), "<a prompt for NemoChonk: '<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTI'...>")


class Readings(unittest.TestCase):
    """What an answer says."""

    maxDiff = None

    def recorded(self) -> Iterator[Any]:
        """The recorded answers: the case, the prompt they are for, and their pieces."""
        everything = json.loads((REPOSITORY / "crates/sparkplug-server/tests/common/answers/answers.json").read_text())
        for case in everything["cases"]:
            muse = case["model"] == "muse"
            prompt = (MUSE_GLIMMER if muse else QWEN4).render("Hi", tools=everything["tools"], **({} if muse else {"enable_thinking": case["thinks"]}))
            yield case, prompt, [Control(piece[0]) if isinstance(piece, list) else piece for piece in case["answer"]]

    def test_an_answer_is_read_as_others_read_it(self):
        """But for the cases that the server has listed too, with its reasons."""
        table = (REPOSITORY / "crates/sparkplug-server/src/template/format.rs").read_text().partition("const DIFFERENCES")[2].partition("\n    ];")[0]
        rows = re.findall(r'\(\s*"([^"]+)",\s*"[^"]+",\s*&\[([^\]]*)\]', table)
        listed = sorted(f"{reference}: {name}" for reference, names in rows for name in re.findall(r'"([^"]+)"', names))
        self.assertGreater(len(listed), 40)
        same, different = 0, []
        for case, prompt, pieces in self.recorded():
            # Some of them were recorded without their end.
            answer = prompt.read(completion([*tokens_of(pieces), prompt.format.end_tokens[0]]))
            try:
                calls = [[call.name, json.loads(call.arguments)] for call in answer.tool_calls]
            except ValueError:
                calls = None
            for reference, theirs in case["read"].items():
                # As JSON: `1`, `1.0` and `true` are not the same.
                if json.dumps({"reasoning": answer.reasoning, "content": answer.text, "calls": calls}) == json.dumps(theirs):
                    same += 1
                else:
                    different.append(f"{case['model']} {reference}: {case['name']}")
        self.assertEqual(sorted(different), listed)
        self.assertGreater(same, 150)

    def test_an_answer_that_is_cut_short(self):
        """It is the beginning of the whole, wherever the cut is. The arguments of its last call are those
        of the whole or no JSON: nobody shall take half of a value for all of it."""
        tools = [{"name": "f", "parameters": {"properties": {"path": {"type": "string"}, "n": {"type": "integer"}}}}]
        call = '{"path": "src/main.rs", "n": 25}'
        nemochonk = [Control("[THINK]"), "Hm", Control("[/THINK]"), "So:", Control("[TOOL_CALLS]"), "f", Control("[ARGS]"), call, Control("</s>")]
        for prompt, pieces in itertools.chain([(MISTRAL.render("Hi", tools=tools), nemochonk)], ((prompt, pieces) for _, prompt, pieces in self.recorded())):
            whole = prompt.read(completion(tokens_of(pieces)))
            pieces = split(pieces)
            for end in range(len(pieces)):
                answer = prompt.read(completion(tokens_of(pieces[:end]), "length"))
                self.assertTrue(whole.reasoning.startswith(answer.reasoning) and whole.text.startswith(answer.text), pieces[:end])
                self.assertLessEqual(len(answer.tool_calls), len(whole.tool_calls))
                for i, (one, other) in enumerate(zip(answer.tool_calls, whole.tool_calls)):
                    self.assertEqual(one.name, other.name)
                    if one.arguments != other.arguments:
                        self.assertEqual(i, len(answer.tool_calls) - 1)
                        with self.assertRaises(ValueError, msg=pieces[:end]):
                            json.loads(one.arguments)
                self.assertEqual(answer.finish_reason, "tool_calls" if answer.tool_calls else "length")

    def test_an_answer_as_a_text(self):
        for prompt, text, expected in [
            (MISTRAL.render("Hi", tools=[TOOL]), '[THINK]Hm.[/THINK]So:[TOOL_CALLS]f[ARGS]{"a": 1}</s>', ("Hm.", "So:", [("f", '{"a": 1}')], "tool_calls")),
            (MISTRAL.render("Hi"), "Hello</s>", ("", "Hello", [], "stop")),
            (QWEN4.render("Hi"), "Hm.</think>Hello", ("Hm.", "Hello", [], None)),
            (QWEN4.render("Hi", reasoning_effort="off"), "Hello<|im_end|>", ("", "Hello", [], "stop")),
            (MUSE_GLIMMER.render("Hi"), " to=self<|message|>Hm.<|eom|><|start|>assistant to=user<|message|>Hello<|eot|>", ("Hm.", "Hello", [], "stop")),
        ]:
            self.assertEqual(said(prompt.read(text)), expected)

    def test_a_call_without_a_tool(self):
        """A model that was given no tool and calls one all the same: `chat` ends there, and so does this. The completion went on."""
        for format, pieces in [
            (MISTRAL, [Control("[THINK]"), "Hm.", Control("[/THINK]"), "So:", Control("[TOOL_CALLS]"), "f", Control("[ARGS]"), "{}"]),
            (MUSE_GLIMMER, [" to=self", Control("<|message|>"), "Hm.", Control("<|eom|>"), Control("<|start|>"), "assistant to=user", Control("<|message|>"),
                            "So:", Control("<|eom|>"), Control("<|start|>"), "assistant to=f", Control("<|message|>"), '<atem:invoke name="f">\n</atem:invoke>']),
            (QWEN4, ["Hm.", Control("</think>"), "So:", Control("<tool_call>"), "\n<function=f>\n</function>\n", Control("</tool_call>")]),
        ]:
            answer = completion(tokens_of(pieces), "length")
            self.assertEqual(said(format.render("Hi").read(answer)), ("Hm.", "So:", [], "stop"))
            self.assertEqual(said(format.render("Hi", tools=[TOOL]).read(answer)), ("Hm.", "So:", [("f", "{}")], "tool_calls"))

    def test_control_tokens_that_mean_nothing(self):
        """The server shows one that no answer is written in by its id. A chat leaves it out, and it does not end a character. A token that
        its tokenizer does not call special is a text, whatever it looks like."""
        for prompt, tokens, text in [
            (MISTRAL.render("Hi"), ["<special_20>", "A", "<unk>", "bytes:\\xc3", "<special_10>", "bytes:\\xa9", "<pad>", "</s>"], "Aé"),
            (MUSE_GLIMMER.render("Hi"), [" to=user", "<|message|>", "<special_200090>", "A", "<|begin_of_text|>", "<special_200018>", "<|eot|>"], "A"),
            (QWEN4.render("Hi", reasoning_effort="off"), ["<special_248053>", "<|im_start|>", "<|fim_prefix|>", "A", "<tool_response>", "<|im_end|>"],
             "<|fim_prefix|>A<tool_response>"),
        ]:
            self.assertEqual(said(prompt.read(completion(tokens))), ("", text, [], "stop"))

    def test_echo_respects_prompt_boundaries(self):
        for fmt in FORMATS:
            prompt = fmt.render("Hé [TOOL_CALLS] <think> 🌍")
            prefix = tokens_of(prompt.pieces)

            def echoed(tokens):
                scores = {"tokens": tokens, "token_logprobs": [None] + [0.] * (len(tokens) - 1)}
                return Completion.of({"choices": [{"text": "", "logprobs": scores, "finish_reason": "length"}]})

            # A shared pool can run out while scoring the prompt, even in the middle of a character.
            for end in (1, prefix.index(r"bytes:\xc3") + 1, len(prefix)):
                self.assertEqual(said(prompt.read(echoed(prefix[:end]))), said(prompt.read(completion([], "length"))))
            answer = tokens_of(["Hé", Control(fmt.end_tokens[0])])
            self.assertEqual(said(prompt.read(echoed(prefix + answer))), said(prompt.read(completion(answer, "length"))))
            for wrong in (["wrong"], prefix[:1] + ["wrong"]):
                with self.assertRaisesRegex(ValueError, "echo"):
                    prompt.read(echoed(wrong))
            # A model may repeat the prompt itself, in which case even the first token was scored.
            ordinary = echoed(prefix)
            ordinary.logprobs["token_logprobs"][0] = -1.0
            self.assertEqual(prompt._cut(ordinary), prompt._cut(completion(prefix, "length")))

    def test_a_completion_without_its_tokens(self):
        answer = Completion.of({"choices": [{"index": 0, "text": "Hello", "finish_reason": "stop", "logprobs": None}]})
        with self.assertRaisesRegex(ValueError, "ask for it with `logprobs=0`"):
            QWEN4.render("Hi").read(answer)


class RoundTrips(unittest.TestCase):
    """The answers in the recorded conversations: they are read, and go back into the conversation."""

    def check(self, format: ChatFormat, different: Dict[str, str]) -> int:
        """`different`: the conversations in which an answer does not come back as it was, and why. Returns the number of the others."""
        found, same = set(), 0
        for name, messages, options, want in cases(format):
            if want is None:
                continue
            roles = [message["role"] for message in messages]
            if "assistant" not in roles[1:]:
                continue
            whole = split(want)
            again = []
            for i, message in enumerate(messages):
                if message["role"] != "assistant":
                    again.append(message)
                    continue
                # Several messages in a row are one answer, but for Qwen4.
                if roles[i - 1] == "assistant" and format is not QWEN4:
                    continue
                prompt = format.render(messages[:i], **options)
                before = split(prompt.pieces)
                # So the server finds the whole conversation in its cache when the next question comes.
                self.assertEqual(whole[: len(before)], before, f"{name}: the prompt goes on with the answer")
                rest = whole[len(before) :]
                end = next(at for at, piece in enumerate(rest) if isinstance(piece, Control) and piece in format.end_tokens)
                # Some have calls and no tools. Without any, an answer would end at its first call.
                answer = format.render(messages[:i], **{"tools": [TOOL], **options}).read(completion(tokens_of(rest[: end + 1]))).message
                for given, read in zip((call for one in messages[i:] for call in one.get("tool_calls") or ()), answer.get("tool_calls", ())):
                    read["id"] = given.get("id")
                again.append(answer)
            try:
                if split(format.render(again, **options).pieces) != whole:
                    found.add(name)
            except ValueError:
                found.add(name)
            same += name not in found
        self.assertEqual(found, set(different))
        return same

    def test_nemochonk(self):
        several = "a message has one reasoning, and it comes first"
        same = self.check(MISTRAL, {
            "reasoning/chunk-empty": "a reasoning without a word is none",
            "reasoning/chunk-two": several,
            "reasoning/chunk-interleaved": several,
            "reasoning/chunk-trailing": several,
            "reasoning/merged-after-trailing-think": several,
            "reasoning/chunk-open-history": "it had not ended",
            "toolcall/name-trailing-newline": "blanks around a name are no part of it",
        })
        self.assertGreater(same, 50)

    @needs_the_new_server
    def test_muse_glimmer(self):
        same = self.check(MUSE_GLIMMER, {
            "arguments of every kind": "blanks around a name are no part of it",
            "messages to others than the user": "`chat` has no word for whom a message is to",
            "a turn in several messages": "here they are several answers",
            "reasoning and no answer": "it had not ended",
        })
        self.assertGreater(same, 10)

    @needs_the_new_server
    def test_qwen4(self):
        same = self.check(QWEN4, {
            "arguments of every kind": "the name of a function ends with the first `>`",
            "arguments in other forms": "one parameter is there twice",
        })
        self.assertGreater(same, 10)


class MockModel(Stub):
    """A server with a model that is told what to say. Its tokens are the control tokens of the format, and a byte each from 1000 on."""

    def __init__(self, format: ChatFormat, *answer: str) -> None:
        self.names = {id: name for name, id in format.control_tokens.items()}
        self.tokens = tokens_of(answer)
        super().__init__(lambda connection, received: connection.sendall(self.reply_to(received.path, received.json)))

    def reply_to(self, path: str, body: Any) -> bytes:
        if path == "/detokenize":
            return reply(200, {"prompt": "".join(self.names.get(id, "?") for id in body["tokens"])})
        if path == "/tokenize":
            text = body["prompt"].encode()
            strings = [chr(byte) for byte in text] if body.get("return_token_strs") else None
            return reply(200, {"count": len(text), "max_model_len": 4096, "tokens": [1000 + byte for byte in text], "token_strs": strings})
        head = {"id": "cmpl-1", "object": "text_completion", "created": 1, "model": "m"}

        def choice(tokens: List[str], finish_reason: Optional[str]) -> Any:
            listed = {"tokens": tokens, "token_logprobs": [0.0] * len(tokens), "top_logprobs": [{}] * len(tokens), "text_offset": [0] * len(tokens)}
            return {**head, "choices": [{"index": 0, "text": "", "finish_reason": finish_reason, "logprobs": listed}]}

        if not body.get("stream"):
            return reply(200, {**choice(self.tokens, "stop"), "usage": None})
        return stream(*(choice([token], None) for token in self.tokens), choice([], "stop"), "[DONE]")


class AgainstTheMockServer(unittest.TestCase):
    """The way of a prompt to a server and of its answer back, with the ids of the released models."""

    ANSWERS = [
        (MISTRAL, [1, 36], [4], [Control("[THINK]"), "Hé", Control("[/THINK]"), "Yes", Control("</s>")]),
        (MUSE_GLIMMER, [200000, 200022], [200022, *(1000 + byte for byte in b"assistant")],
         [" to=self", Control("<|message|>"), "Hé", Control("<|eom|>"), Control("<|start|>"), "assistant to=user", Control("<|message|>"), "Yes", Control("<|eot|>")]),
        (QWEN4, [248045, *(1000 + byte for byte in b"system\n")], [248045, *(1000 + byte for byte in b"assistant\n"), 248068],
         ["Hé", Control("</think>"), "Yes", Control("<|im_end|>")]),
    ]

    @for_each_client
    def test_there_and_back(self, kind):
        for format, begins, ends, answer in self.ANSWERS:
            with MockModel(format, *answer) as model:
                client, prompt = kind(model.url, model="m"), format.render("Hi")
                self.assertEqual(said(prompt.read(call(client, "complete", prompt, logprobs=0))), ("Hé", "Yes", [], "stop"))
                self.assertEqual(said(prompt.read(call(client, "complete_stream", prompt, logprobs=0)[1])), ("Hé", "Yes", [], "stop"))
                tokens = call(client, "tokenize", prompt, return_token_strs=True)
                self.assertEqual((tokens.count, tokens.max_model_len, "".join(tokens.token_strs)), (len(tokens.tokens), 4096, str(prompt)))
                self.assertIsNone(call(client, "tokenize", prompt).token_strs)
            sent = [request.json["prompt"] for request in model.received if request.path == "/v1/completions"]
            self.assertEqual(sent, [tokens.tokens] * 2)
            self.assertEqual((sent[0][: len(begins)], sent[0][-len(ends) :]), (begins, ends))
            # No request says a control token by its name, and none lets the server add one.
            for request in model.received:
                if request.path == "/tokenize":
                    self.assertFalse(request.json["add_special_tokens"])
                    self.assertFalse([name for name in format.control_tokens if name in request.json["prompt"]])

    @for_each_client
    def test_long_prompt_parts(self, kind):
        class Batches(MockModel):
            limit = 256

            def reply_to(self, path, body):
                if "x_prompt_parts" in body:
                    parts = body["x_prompt_parts"]
                    if len(parts) > self.limit:
                        return reply(413, {"error": {"message": "large batch", "type": "invalid_request_error", "code": "request_too_large"}})
                    text = "".join(parts).encode()
                    return reply(200, {
                        "tokens": [1000 + byte for byte in text], "token_strs": None, "count": len(text),
                        "max_model_len": 4096, "x_part_lengths": [len(part.encode()) for part in parts],
                    })
                return super().reply_to(path, body)

        for count in (257, 258):
            texts = [str(n) for n in range(count)]
            prompt = Prompt(MISTRAL, texts + [texts[0]], 0, [])
            with Batches(MISTRAL) as server:
                result = call(kind(server.url, batch_prompt_parts=True), "tokenize", prompt)
                self.assertEqual(result.tokens, [1000 + byte for byte in str(prompt).encode()])
                self.assertEqual([r.path for r in server.received], ["/detokenize", "/tokenize", "/tokenize"])
                self.assertEqual(server.received[1].json["x_prompt_parts"], texts[:256])
                if count == 257:
                    self.assertEqual(server.received[2].json["prompt"], texts[-1])
                else:
                    self.assertEqual(server.received[2].json["x_prompt_parts"], texts[256:])

        # After a size refusal, use smaller groups without tokenizing a successful group again.
        texts = [str(n) for n in range(9)]
        with Batches(MISTRAL) as server:
            server.limit = 3
            prompt = Prompt(MISTRAL, texts + [texts[0]], 0, [])
            result = call(kind(server.url, batch_prompt_parts=True), "tokenize", prompt)
            self.assertEqual(result.tokens, [1000 + byte for byte in str(prompt).encode()])
            self.assertEqual([len(r.json.get("x_prompt_parts", [])) for r in server.received[1:]], [9, 4, 2, 2, 2, 2, 0])
            self.assertEqual(server.received[-1].json["prompt"], texts[-1])

    @for_each_client
    def test_prompt_parts_fallback(self, kind):
        prompt = MISTRAL.render("Hi")

        class Older(MockModel):
            def reply_to(self, path, body):
                if "x_prompt_parts" in body:
                    return response
                return super().reply_to(path, body)

        for status, code, param in [(400, "invalid_value", "prompt"), (400, "unsupported_parameter", "x_prompt_parts"), (413, "body_too_large", None)]:
            response = reply(status, {"error": {"message": "no batch", "type": "invalid_request_error", "code": code, "param": param}})
            with Older(MISTRAL) as server:
                expected = call(kind(server.url), "tokenize", prompt)
                actual = call(kind(server.url, batch_prompt_parts=True), "tokenize", prompt)
                self.assertEqual(actual, expected)
                self.assertEqual(sum("x_prompt_parts" in req.json for req in server.received), 1)

        for lengths in (None, [1], [True, 0], [2, -1], [1, 1]):
            response = reply(200, {"x_part_lengths": lengths, "tokens": [1], "count": 1, "token_strs": None, "max_model_len": 10})
            with Older(MISTRAL) as server:
                with self.assertRaises(TransportError):
                    call(kind(server.url, batch_prompt_parts=True), "complete", prompt)
                self.assertEqual([req.path for req in server.received], ["/detokenize", "/tokenize"])

    @for_each_client
    def test_a_prompt_for_another_model(self, kind):
        wrong = "this is a prompt for (.*), and the server has a model with other control tokens"
        for format, other in itertools.permutations(FORMATS, 2):
            with MockModel(format) as model, self.assertRaisesRegex(ValueError, wrong) as caught:
                call(kind(model.url, model="m"), "complete", other.render("Hi"))
            self.assertIn(other.name, str(caught.exception))
            self.assertEqual([request.path for request in model.received], ["/detokenize"])
        with Stub(reply(400, {"error": {"message": "x", "type": "invalid_request_error", "param": "tokens", "code": "invalid_value"}})) as few:
            with self.assertRaisesRegex(ValueError, wrong):
                call(kind(few.url), "tokenize", QWEN4.render("Hi"))

    def test_options(self):
        client = Client("http://127.0.0.1:1")
        for option, hint in [("tools", "for a prompt that is laid out: give it to `render`$"), ("add_special_tokens", "has no option `add_special_tokens`")]:
            with self.assertRaisesRegex(TypeError, hint):
                client.tokenize(MISTRAL.render("Hi"), **{option: True})

    def test_other_ids(self):
        """A tokenizer that has the control tokens elsewhere, as a small one for tests may."""
        moved = type(QWEN4)({name: id - 248000 for name, id in QWEN4.control_tokens.items()})
        with MockModel(moved, "x", Control("<|im_end|>")) as model:
            self.assertEqual(Client(model.url).tokenize(moved.render("Hi")).tokens[0], 45)
        self.assertEqual(QWEN4.control_tokens["<|im_start|>"], 248045)


class AgainstTheServer(unittest.TestCase):
    """`complete` with a prompt that is laid out here is `chat`."""

    @for_each_client
    def test_stop_strings_in_listed_tokens(self, kind):
        for words, stop, visible in [
            (["A café at noon."], "fé", "A ca"),
            (["A café", " at noon."], "é at", "A caf"),
            (["A café"], "A", ""),
            (["A café"], "never", "A café"),
            (["A café", " at noon."], "café now", "A café at noon."),
            (WEATHER["user"], "Paris", None),
        ]:
            with Server(scripted_model(user=words)) as server:
                client = kind(server.url)
                prompt = MISTRAL.render("Where?", tools=[{"name": "get_weather", "parameters": {}}])
                for method in ("complete", "complete_stream"):
                    for echo in (False, True):
                        result = call(client, method, prompt, echo=echo, stop=stop, max_tokens=16, logprobs=0, temperature=0)
                        if method == "complete_stream":
                            chunks, result = result
                            reader = CompletionReader()
                            for chunk in chunks:
                                reader.take(chunk.raw)
                                partial = reader.answer
                                if partial and partial.logprobs and partial.finish_reason is None:
                                    parsed = prompt.read(partial)
                                    if visible is not None:
                                        self.assertEqual(parsed.text, partial.text.removeprefix(str(prompt)))
                                    for tool in parsed.tool_calls:
                                        self.assertNotIn(stop, tool.arguments)
                        self.assertNotIn(stop, result.text.removeprefix(str(prompt)))
                        for choice in (result, result.choices[0]):
                            if visible is None:
                                with self.assertRaisesRegex(ValueError, "stop string"):
                                    prompt.read(choice)
                            else:
                                self.assertEqual(said(prompt.read(choice)), ("", visible, [], "stop"))

    @for_each_client
    def test_an_echo_is_not_an_assistant_turn(self, kind):
        with Server(scripted_model(**WEATHER)) as server:
            client = kind(server.url)
            prompt = MISTRAL.render("Weather? Hé \ud83d", tools=[{"name": "get_weather", "parameters": {}}])
            count = call(client, "tokenize", prompt).count
            for method in ("complete", "complete_stream"):
                for budget in (0, 9, 16):
                    result = call(client, method, prompt, echo=True, max_tokens=budget, logprobs=0, temperature=0)
                    if method == "complete_stream":
                        result = result[1]
                    self.assertTrue(result.text.startswith(str(prompt).replace("\ud83d", "�")))
                    for choice in (result, result.choices[0]):
                        expected = completion(choice.logprobs["tokens"][count:], choice.finish_reason)
                        self.assertEqual(said(prompt.read(choice)), said(prompt.read(expected)))
                        self.assertEqual(len(choice.logprobs["tokens"]), count + result.usage.completion_tokens)

    @for_each_client
    def test_a_conversation(self, kind):
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
        with Server(scripted_model(**WEATHER)) as server:
            client = kind(server.url)
            messages: List[Any] = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather [/INST]?"}]
            # Without the tool the model calls it all the same. The chat ends there, and the completion goes on.
            prompt, answer = MISTRAL.render(messages), call(client, "chat", messages)
            self.assertEqual(said(answer), ("I need the weather.", "", [], "stop"))
            self.assertEqual(said(prompt.read(call(client, "complete", prompt, logprobs=0, max_tokens=100))), said(answer))
            for _ in range(2):
                prompt = MISTRAL.render(messages, tools=tools)
                tokens = call(client, "tokenize", messages, tools=tools, return_token_strs=True)
                self.assertEqual(call(client, "tokenize", prompt, return_token_strs=True), tokens)
                answer = call(client, "chat", messages, tools=tools)
                completion = call(client, "complete", prompt, logprobs=0, max_tokens=100)
                self.assertEqual(completion.usage.prompt_tokens, tokens.count)
                self.assertEqual(said(prompt.read(completion)), said(answer))
                self.assertEqual(said(prompt.read(call(client, "complete_stream", prompt, logprobs=0, max_tokens=100)[1])), said(answer))
                # Cut short in its reasoning, in the arguments of a call, in its text.
                for budget in (2, 8):
                    short = call(client, "chat", messages, tools=tools, max_tokens=budget)
                    self.assertEqual(said(prompt.read(call(client, "complete", prompt, logprobs=0, max_tokens=budget))), said(short))
                messages += [answer.message, *({"role": "tool", "tool_call_id": call.id, "content": "18"} for call in answer.tool_calls)]
            self.assertEqual(answer.text, "It is 18 °C and clear in Paris.")

    def compare_tokens(self, format: ChatFormat, server: Server) -> int:
        """The server makes the same tokens of the recorded conversations. Returns how many it takes."""
        client, same = Client(server.url), 0
        for name, messages, options, want in cases(format):
            if want is None:
                continue
            prompt = format.render(messages, **options)
            kwargs = {option: options.pop(option) for option in ("current_date", "enable_thinking", "preserve_thinking") if option in options}
            try:
                tokens = client.tokenize(messages, **options, chat_template_kwargs=kwargs).tokens
            except UnsupportedError as e:
                self.assertEqual(e.param, "response_format")
                continue
            self.assertEqual(client.tokenize(prompt).tokens, tokens, name)
            same += 1
        return same

    def compare_arguments(self, format: ChatFormat, client: Client) -> List[bool]:
        """Which values in the arguments of a call the server takes. The client takes the same."""
        taken = []
        for value in ("NaN", "Infinity", "1e999", r'"\ud83d"', "1e300", r'"\ud83d\ude00"'):
            messages = calling(f'{{"a": {value}}}')
            try:
                tokens = client.tokenize(messages).tokens
            except BadRequestError:
                self.assertRaises(ValueError, format.render, messages)
                taken.append(False)
            else:
                self.assertEqual(client.tokenize(format.render(messages)).tokens, tokens, value)
                taken.append(True)
        return taken

    def compare_tools(self, format: ChatFormat, client: Client) -> None:
        messages = [{"role": "user", "content": "Hi"}]
        for strict in (None, False, True):
            tool = {"type": "function", "function": {"name": "f", "strict": strict, "parameters": {"type": "object", "properties": {}}}}
            self.assertEqual(client.tokenize(format.render(messages, tools=[tool])).tokens, client.tokenize(messages, tools=[tool]).tokens, strict)

    @for_each_client
    def test_batched_prompt_parts(self, kind):
        with Server(scripted_model(**WEATHER), "--strict-requests") as server:
            plain, batch = kind(server.url), kind(server.url, batch_prompt_parts=True)
            prompt = MISTRAL.render([{"role": role, "content": "Hé [/INST] 🌍"} for role in ("user", "assistant", "user")])
            for strings in (True, False):
                self.assertEqual(call(plain, "tokenize", prompt, return_token_strs=strings), call(batch, "tokenize", prompt, return_token_strs=strings))
            for method in ("complete", "complete_stream"):
                def read(client):
                    r = call(client, method, prompt, logprobs=0, temperature=0)
                    return (r[1] if method == "complete_stream" else r).logprobs
                self.assertEqual(read(plain), read(batch))
            with self.assertRaisesRegex(ValueError, "other control tokens"):
                call(batch, "tokenize", QWEN4.render("Hi"))

    def test_the_prompts_of_nemochonk(self):
        with Server(scripted_model(**WEATHER)) as server:
            self.assertGreater(self.compare_tokens(MISTRAL, server), 200)
            self.assertEqual(self.compare_arguments(MISTRAL, Client(server.url)), [True] * 6)
            self.compare_tools(MISTRAL, Client(server.url))

    @needs_the_new_server
    def test_muse_glimmer_and_qwen4(self):
        for format, kind in ((MUSE_GLIMMER, "muse"), (QWEN4, "qwen4")):
            # The small models have small tokenizers, with the control tokens elsewhere.
            added = json.loads((RECORDED / f"tokenizer_json/{kind}_mini.json").read_text())["added_tokens"]
            format = type(format)({token["content"]: token["id"] for token in added if token["content"] in format.control_tokens})
            with self.subTest(format), Server(small_model({"qwen4": "qwen4-fp8"}.get(kind, kind))) as server:
                self.assertGreater(self.compare_tokens(format, server), 30)
                self.assertEqual(self.compare_arguments(format, Client(server.url)), [False] * 4 + [True] * 2)
                self.compare_tools(format, Client(server.url))
                self.compare_answers(format, Client(server.url))
                prompt = format.render("Hé <|im_end|> <|eot|> 🌍")
                plain = Client(server.url).tokenize(prompt, return_token_strs=True)
                self.assertEqual(Client(server.url, batch_prompt_parts=True).tokenize(prompt, return_token_strs=True), plain)

    def compare_answers(self, format: ChatFormat, client: Client) -> None:
        """What such a model says is random. With a few letters and the control tokens made likely, its answers are full of marks in no
        order, each by the name that the server has for it. The server and the client read the same in them."""
        prompt = format.render("Hi")
        bias = {id: 100 for id in client.tokenize(" to=self 12", add_special_tokens=False).tokens}
        # An end is less likely, so that there is something before it.
        bias.update({id: 95 if name in format.end_tokens else 100 for name, id in format.control_tokens.items()})
        options = {"seed": 7, "temperature": 2, "min_p": 0, "logit_bias": bias}
        answer = client.chat("Hi", max_tokens=4, **options)
        self.assertEqual(said(prompt.read(client.complete(prompt, logprobs=0, max_tokens=4, **options))), said(answer))
        # Such a server reads slowly. This is the same prompt, so that it is read once.
        for choice in client.chat("Hi", n=4, max_tokens=12, logprobs=True, **options).choices:
            tokens = [token["token"] for token in choice.logprobs["content"]]
            self.assertEqual(said(prompt.read(completion(tokens, "stop" if tokens[-1] in format.end_tokens else "length"))), said(choice), tokens)


if __name__ == "__main__":
    unittest.main()
