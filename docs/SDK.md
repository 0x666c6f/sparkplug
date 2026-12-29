# Using sparkplug from Python

Start a server, and say where the client is. There is nothing to install: it needs Python 3.10 or later and
its standard library.

```
sparkplug serve MODEL.splug
export PYTHONPATH=$PWD/sdk/python        # or: pip install ./sdk/python
```

Everything below fits into ten lines at a time. The longer programs that it points to are in
[`sdk/python/examples`](../sdk/python/examples).

```python
from sparkplug_client import Client

client = Client("http://127.0.0.1:8000")
answer = client.chat("Why is the sky blue?")
print(answer.text)
```

`Client()` alone takes the address from `SPARKPLUG_BASE_URL` and the key from `SPARKPLUG_API_KEY`, if they are set.
Without a model at hand, `cargo run -p sparkplug-format --example loadprobe -- make tiny.splug --index-mib 1
--sections 0` writes one of a few megabytes. It answers with noise, but it answers everything below.

An answer has its `text`, its `reasoning`, its `tool_calls`, a `finish_reason`, and its `usage` in tokens. `raw` is the
reply of the server as it came. If several were asked for, as with `n=3`, the answer is the first of them, and `choices`
has them all.

## Conversations

The server remembers nothing. Each request has the whole conversation in it, and `answer.message` is the
answer in the form in which it goes there:

```python
messages = [{"role": "user", "content": "Name a river in France."}]
answer = client.chat(messages)
messages += [answer.message, {"role": "user", "content": "How long is it?"}]
print(client.chat(messages, temperature=0, max_completion_tokens=2000).text)
```

The options have the names that OpenAI's API gives them. A name that does not exist is an error, not ignored.

## Streams

```python
with client.chat_stream("Tell me a story.") as story:
    for piece in story:
        print(piece.reasoning or piece.text, end="", flush=True)
print(story.answer.usage)
```

Afterwards `story.answer` is what `chat` would have returned, and until then it is what has arrived. Leaving the
`with` block closes the stream, and so does `story.close()`, from another thread too. That cancels the request: the
server stops generating, and the place is free for the next one. Only one thread at a time can read a stream; a second
one gets a `RuntimeError`.

## Tools

A tool is a function of yours. Its annotations and its docstring tell the model what it is for:

```python
def get_weather(city: str) -> str:
    """The weather in a city."""
    return f"18 °C and clear in {city}"

messages = [{"role": "user", "content": "How is the weather in Paris?"}]
while (answer := client.chat(messages, tools=[get_weather])).tool_calls:
    messages += [answer.message, *answer.run_tools([get_weather])]
print(answer.text)
```

`run_tools` calls what the model asks for and returns the results as messages. If a call fails, the model gets to
read why, and the failure is logged as a warning. To look at a call before it is run, go through
`answer.tool_calls`: each has a `name`, `kwargs()`, and `result(value)`, which makes the message.

If repeating the first call would have side effects, use `Client(require_complete_batch=True)` or
`AsyncClient(require_complete_batch=True)`. On Chat requests this sends the
`x-sparkplug-require-complete-batch: true` header. Read the stream to the end before running tools.
With calls present, `run_tools` and `arun_tools` raise `ValueError` before the first callback unless the chosen
Chat answer ended with `tool_calls`, or the Response and every function call have status `completed`.
For `prompt.read(completion)`, the selected completion must have finished with `stop`. A length limit or
missing finish reason still blocks dispatch even if the first call has valid JSON. Pass the completion object
to `read` to keep this check. Plain strings carry no client policy or server finish reason.
You can still inspect the calls and usage. Other choices are independent.

This option checks the server's completion signal. It cannot detect a cut hidden by a server that ignores
the header, validate all arguments in advance or roll back a tool that already ran. The default stays off.

[`agent.py`](../sdk/python/examples/agent.py) answers questions about the files in a folder that way:

```
python3 agent.py ~/notes "When does the train to Lyon leave?"
```

## Editing a file

A model that edits a file writes all of it again, although most of it stays as it was. `prediction` is the place for
what is known of the answer beforehand:

```python
code = "timeout = 5\nretries = 3\n"
change = "Double the timeout. Answer with the whole file, and with nothing else."
print(client.chat(f"{change}\n\n{code}", prediction=code, temperature=0).text)
```

The prediction never changes the answer. It makes it faster on a server that runs with `--drafter hybrid`: that
drafter copies from it, so a step can emit several tokens where the answer goes as predicted. Without that option, the
default, the server reads and checks a prediction and does nothing with it. How many of its tokens the answer had is
`accepted_prediction_tokens`, in `answer.raw["usage"]["completion_tokens_details"]`.

[`edit_file.py`](../sdk/python/examples/edit_file.py) shows the difference, and writes the file with `--write`:

```
python3 edit_file.py settings.py "Double every timeout"
```

## Many questions about one document

What a prompt has in common with an earlier one, from its beginning on, the server does not read again. So the
long part goes first, and what changes goes last:

```python
document = "The tank holds 90 litres. " * 50
for question in ("How much does the tank hold?", "Is that a lot?"):
    usage = client.chat(f"{document}\n\n{question}").usage
    print(f"{usage.cached_tokens} of {usage.prompt_tokens} tokens were in the cache")
```

[`twenty_questions.py`](../sdk/python/examples/twenty_questions.py) asks twenty, and adds up what that saved:

```
python3 twenty_questions.py report.txt
```

## JSON output

With `response_format` the server enforces the schema as the model writes. Check that the answer finished before
parsing its JSON.

```python
import json

fields = {"name": {"type": "string", "maxLength": 80}, "length_km": {"type": "integer"}}
river = {"type": "object", "properties": fields, "required": ["name", "length_km"], "additionalProperties": False}
schema = {"name": "river", "schema": river}
answer = client.chat("Name a river in France.", response_format={"type": "json_schema", "json_schema": schema})
if answer.finish_reason == "stop":
    print(json.loads(answer.text)["length_km"])
else:
    print("Incomplete answer", answer.finish_reason)
```

- **Look at `finish_reason` first.** With `length` the answer has used up its budget and is cut, and so is its JSON.
- **A schema is JSON Schema, draft 7.** [V2_GRAMMAR_CONSTRAINED.md](V2_GRAMMAR_CONSTRAINED.md) says in §4 which keywords
  there are, and [API_AND_CLI.md](API_AND_CLI.md) in §6.5 what else goes with a format. A keyword that the server cannot
  enforce is refused with an `UnsupportedError` that names it, before anything is generated.
- `{"type": "json_object"}` asks for an object of any form. Say in the prompt what is to be in it.
- For `respond` it is `text={"format": {"type": "json_schema", **schema}}`.
- The model may think before it answers, and call a tool instead if it has some. To hold the arguments of a call to the
  `parameters` of the tool, give the tool as a `dict` with `"strict": True`.

[`json_output.py`](../sdk/python/examples/json_output.py) takes facts out of a text this way:

```
python3 json_output.py "Ada Lovelace was born in London in 1815."
```

## Every endpoint

| Method | Endpoint | What it is for |
|---|---|---|
| `chat`, `chat_stream` | `POST /v1/chat/completions` | answers a conversation |
| `respond`, `respond_stream` | `POST /v1/responses` | the same by OpenAI's newer endpoint |
| `complete`, `complete_stream` | `POST /v1/completions` | goes on with a text that has no conversation around it |
| `tokenize`, `detokenize` | `POST /tokenize`, `POST /detokenize` | what a text or a conversation is in tokens, and the way back |
| `models`, `model` | `GET /v1/models`, `GET /v1/models/{id}` | the names of the model. `raw["x_sparkplug"]` says which artifact it is and how it runs |
| `health` | `GET /healthz`, also as `GET /health` | whether the server is ready, and how many requests are running and waiting |
| `metrics` | `GET /metrics` | counters and measurements, as Prometheus reads them |
| no method | `POST /v1/messages`, `POST /v1/messages/count_tokens` | the same by Anthropic's endpoint, for clients that speak it |
| no method | `POST /selfcheck` | whether the server still computes the right tokens: for whoever runs it |

```python
print(client.respond("Why is the sky blue?", instructions="Answer in one sentence.").text)
print(client.complete("Once upon a time", max_tokens=50).text)
print(client.tokenize(messages).count, client.tokenize("Once upon a time").tokens)
print([(model.id, model.max_model_len) for model in client.models()])
print(client.health()["status"])
```

For `respond` a conversation is a list of items, and `response.output` is what goes into it, followed by
`response.run_tools(...)`. `tokenize` takes the options of `chat`, and its `count` is then the length of the prompt that
`chat` would send to the model.

## Prompts as the model reads them

A server lays a conversation out in the form that its model was trained on, and reads the answer in that form. The
client can do both too: to see what the model is given, and to go on from there with `complete`.

```python
from sparkplug_client import MISTRAL

prompt = MISTRAL.render("How is the weather in Paris?", tools=[get_weather])
print(prompt)
answer = prompt.read(client.complete(prompt, logprobs=0, max_tokens=500))
print(answer.reasoning, answer.tool_calls)
```

| Model | Its format | Efforts, the default in bold | What ends an answer |
|---|---|---|---|
| NemoChonk | `MISTRAL` | `none`, `low`, **`high`**, `max` | `</s>` (2) |
| Muse-Glimmer | `MUSE_GLIMMER` | `low`, `medium`, `high`, **`xhigh`** | `<\|eot\|>` (200008), `<\|end_of_text\|>` (200001) |
| Qwen4 | `QWEN4` | `none` or `off`, `low`, **`high`**, `xhigh` | `<\|im_end\|>` (248046), `<\|endoftext\|>` (248044) |

`render` takes the options of `chat` that a prompt depends on, and makes the prompt that `chat` would send to the model
with them. Muse-Glimmer has `current_date` besides, and Qwen4 `enable_thinking` and `preserve_thinking`; for `chat` those
go into `chat_template_kwargs`. `read` makes of a completion what `chat` would have answered, `message` included.

- **Give `complete` the prompt itself, not `str(prompt)`.** It goes to the server as tokens. In a text nobody could tell a
  control token from a user who writes `[/INST]`. If the server has another model, there is a `ValueError`.
- **`read` needs `logprobs=0`.** The text of a completion has no control tokens, and so does not say what is reasoning and
  what is a call. The server draws the tokens of such a request more slowly: where `chat` will do, use `chat`.
- With `echo=True`, the raw completion includes the prompt. `prompt.read` checks the echoed tokens against the
  prompt and reads only what follows. A listing cut short while scoring the prompt has no generated answer.
  A mismatched echo raises `ValueError`. Pass the completion or one of its choices to keep the token scores.
- A stop string can end the text partway through a token. The scores still list the whole token.
  `prompt.read` keeps only the returned text and raises `ValueError` if it finds tool calls in a reply
  cut this way. Omit stop strings when asking for calls.
- `tokenize` takes such a prompt too.

## asyncio

`AsyncClient` has the same methods. Those that stream need no `await`:

```python
import asyncio
from sparkplug_client import AsyncClient

async def main():
    client = AsyncClient("http://127.0.0.1:8000")
    answers = await asyncio.gather(*(client.chat(f"What is {n} squared?") for n in range(3)))
    async with client.chat_stream("Tell me a story.") as story:
        async for piece in story:
            print(piece.text, end="")

asyncio.run(main())
```

A task that is cancelled while it waits for an answer cancels the request with it. `close()` of a stream needs no
`await`, and gives up a request that has no answer yet as well. Tools that are coroutine functions
run side by side with `await answer.arun_tools([...])`.

## When something goes wrong

```python
from sparkplug_client import ApiError, TransportError

try:
    client.chat("Hello", temperature=7)
except ApiError as e:
    print(e.status, e.code, e.param, e.message)
except TransportError as e:
    print("no server, or no answer:", e)
```

| Exception | When |
|---|---|
| `BadRequestError` | 400. `param` names the field |
| `UnsupportedError` | 400: something this server does not have, such as an image or a keyword of a schema that it cannot enforce |
| `ContextLengthError` | 400: the prompt leaves no room for an answer |
| `AuthenticationError` | 401: `api_key` is not the one of `--api-key` |
| `NotFoundError` | 404: there is no such model |
| `RequestTooLargeError` | 413: the request is larger than `--max-body-bytes` |
| `QueueFullError` | 429, after all repeats |
| `ServerError` | 500: the model's numbers for this request were none (`numeric_fault`; the server goes on), the device failed (it then exits), or the server has a bug |
| `UnavailableError` | 503, after all repeats: the server is shutting down, or the request waited longer for its turn than `--queue-timeout` allows |
| `TimedOut` | nothing came for `timeout` seconds (600 unless set), or there was no connection within `connect_timeout` (10). It is a `TimeoutError` too |
| `DeadlineExceeded` | the whole request took longer than `deadline`. It is a `TimedOut` too |
| `TransportError` | the server was not reached, or the connection broke |

All of them are a `SparkplugError`, those with a status an `ApiError`. A status that is not in the table is just that,
such as 408 when the client got stuck in the middle of its request (`--client-timeout`). An error that ends a stream has
in `answer` what had arrived until then.

**What is sent again.** A request that the server refuses with 429 or 503 is sent again, up to `retries` times (5
unless set). The pauses before that are 0.5 s, 1 s, 2 s and so on up to 8 s, or as long as the server asks for in
`Retry-After` if that is longer, and up to a quarter more, so that not all clients come back at once. If it asks for
more than a minute, the error comes at once. Nothing else is ever sent again: not after an error of another kind, not
when the connection breaks, and no stream once it has begun. It begins as soon as the server has taken the request, so
one that waits longer than `--queue-timeout` ends with the error. While a server starts there is no 503 but no
connection at all: `sparkplug serve` listens when the model is loaded, and until then a request fails with
`TransportError`. A connection that was kept is an exception, as said below.

**Waiting.** An answer that is no stream comes in one piece at its end, so `timeout` has to be longer than the longest
answer takes. For a stream it is the time between two signs of life: until the first piece is there, the server sends one
every 15 s, however long the queue or the prompt is.

## Connections and deadlines

A client opens a connection for each request, and a request may take as long as it needs. Both can be changed:
`Client("http://127.0.0.1:8000", keep_alive=4, deadline=120)`, and `AsyncClient` alike.

- `keep_alive` is how many connections are kept for the next requests (0 unless set). One is kept only when its answer
  was read to the end. If the server has closed it meanwhile, the request goes over a new one. A request that generates
  is never sent a second time once the server may have it: it ends with a `TransportError`. `close()` closes what is
  kept, and so does leaving a `with` (`async with` for `AsyncClient`).
- `deadline` is how many seconds a whole request may take (no limit unless set): connecting, all repeats and the pauses
  between them, and reading, for a stream up to its last piece. Then it ends with `DeadlineExceeded`. `timeout` is still
  the wait for the next bytes.
- A stream that you leave before its end closes its connection, kept or not. That is how the server learns of it, and it
  stops generating.
- A redirect is not followed, since the key is for this server alone. Say the new address in `base_url`.

`timeout` and `connect_timeout` are seconds above 0, or `None` to wait for ever. Anything else, such as 0, is a
`ValueError` when the client is made. If the host has several addresses, each of them gets `connect_timeout`, with
`AsyncClient` as with `Client`.

## What differs from OpenAI

[`sdk/openapi.json`](../sdk/openapi.json) has every field. What matters most to who comes from there:

- **Nothing is kept.** `store` has no effect. `previous_response_id`, `conversation`, `prompt` and `background` of
  `/v1/responses` are refused: the whole conversation goes into each request.
- **No audio and no files.** Pictures, PNG or JPEG in base64, are for a server that runs with `--vision`; any other refuses them.
- **Tools are functions of yours.** There is no web search and no code interpreter. The arguments of a call may not fit
  the schema unless the tool says `strict`; `/v1/responses` does not assume it, as OpenAI does.
- **The reasoning is there to read**, in `reasoning` of a message and as an item of a response. Send it back with the
  conversation, as `answer.message` and `response.output` do, or the cache does not find the prompt again. Which
  `reasoning_effort` there is depends on [the model](#prompts-as-the-model-reads-them). There are no summaries.
- **The same `seed` gives the same tokens** for the same request with the default greedy draft rule.
  For requests using residual sampling, changes in batch composition can change draft depth and the tokens drawn.
- **Fields the server does not know are ignored**, unless it runs with `--strict-requests`. The client checks the names
  of its options for that reason. `extra={...}` sends a field that it does not know.
- **There is more**: `top_k`, `min_p`, `repetition_penalty`, `continue_final_message`, the prefix cache (`x_cache`,
  `x_cache_priority`, `x_cache_ttl_s`), the number of drafted tokens (`x_mtp_k`), `/tokenize` and `/detokenize`.
- **Every model answers with NemoChonk's settings**: `top_p` is 1 and `min_p` 0.005 unless a request, `--default-top-p` or
  `--default-min-p` says otherwise. Qwen4 comes with `top_p=0.95, top_k=20`; for that, send both with each request.

## The official `openai` package

For `client.chat.completions.stream()` with several choices, start the server with `--ordered-choice-roles`.
The Python helper builds a list of choices by index. Without the option, a later choice can arrive first
and the helper can raise `IndexError`. The option orders the empty roles while allowing each answer to
stream as soon as its tokens are ready.

The example below uses `create` and is untested.

```python untested
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="none")
answer = client.chat.completions.create(
    model="nemochonk-nano",
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
    extra_body={"top_k": 20},
)
print(answer.choices[0].message.content)
```

- The address needs its `/v1`. A program that leaves it to the package takes it from `OPENAI_BASE_URL`, and the key from
  `OPENAI_API_KEY`. A server without `--api-key` does not look at the key.
- `model` has to be a name the server knows. `--served-model-name` gives it others, such as the one that a program has
  built in.
- Fields that OpenAI's API does not have go into `extra_body`. Those of a reply are there under their names, as in
  `answer.choices[0].message.reasoning`, or in `model_extra`.
- The package sends a request again by itself, twice unless `max_retries` says otherwise, and in more cases than the
  client here: also when the connection breaks and after any status from 500 on.

## The description, and its test

[`sdk/openapi.json`](../sdk/openapi.json) is OpenAPI 3.1. A server has it too, at `GET /openapi.json`.
`x-sparkplug-extension` marks the fields and endpoints that OpenAI's API does not have, and `x-sparkplug-stream` says
how a stream ends. The tests hold it against the real server in both directions: for every field, values around its
limits have to be accepted or refused as the file says, and every reply has to be as the file describes it, with nothing
in it that is not described.

```
python3 -m unittest discover -s sdk/python/tests -v
```
