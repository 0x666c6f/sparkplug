# Claude Code and Codex CLI with Sparkplug

Both clients work with a Sparkplug server as their only model. Claude Code speaks `/v1/messages`
([API_AND_CLI.md](API_AND_CLI.md) §6.14), Codex CLI speaks `/v1/responses` (§6.11).

What this page says was run with Claude Code 2.1.354 and codex-cli 0.178.0 in their non-interactive modes (`claude -p`,
`codex exec`), against the real server code with scripted answers in the place of the model (see the end of this page). Both
read two files, repaired one, ran a check and said what it printed. All numbers here are `[MEASURED-CPU]` from these runs,
but for those of [the runs with the model](#with-the-model). The tokens were counted with another vocabulary of the same
kind (`tekken`), so the model's own counts differ somewhat.

## The server

```bash
sparkplug serve /models/nemochonk-nano.splug --port 18001 --api-key local-key
```

The context is 131,072 tokens unless `--max-context` says otherwise. The settings below tell each client the same number.

With sub-agents, or with several clients at a time, there are soon more conversations than the server's eight slots. Add
`--kv-pool 1048576` then: it takes no more memory, and a conversation that waits stays, whoever gets its slot
([API_AND_CLI.md](API_AND_CLI.md) §6.1).

## Claude Code

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:18001 ANTHROPIC_AUTH_TOKEN=local-key
export ANTHROPIC_MODEL=nemochonk-nano ANTHROPIC_DEFAULT_HAIKU_MODEL=nemochonk-nano
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072
export CLAUDE_CODE_ATTRIBUTION_HEADER=0
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
claude
```

| Variable | What it changes |
|---|---|
| `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN` | where the server is, and its `--api-key`; any word if it has none |
| `ANTHROPIC_MODEL`, `ANTHROPIC_DEFAULT_HAIKU_MODEL` | the served name, for the conversation and for small tasks beside it |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | the context of the server. Without it Claude Code takes 1,000,000 tokens for granted; it then sums the conversation up only after the server has refused a prompt as too long. Both ways went well with a server whose context was 40,000 tokens |
| `CLAUDE_CODE_ATTRIBUTION_HEADER=0` | leaves out a line at the head of the system prompt that differs from one conversation to the next. Without it two conversations had 21 of 11,605 prompt tokens in common, with it 9,327 of 11,575 |
| `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` | no connections to other hosts. Without it the client tried `api.anthropic.com` |
| `ENABLE_PROMPT_CACHING_1H=1` | optional: asks the server to keep the conversation's state for an hour and not for five minutes, for tools and sub-agents that take long (§6.14) |

`claude -p` says `[claude-code:unrecognized_model]` on stderr. That is only about the name.

Tool search may stay on. Claude Code then begins with 11,679 tokens of prompt and not with 19,431, and what it finds later
is added behind them. `ENABLE_TOOL_SEARCH=false` puts all tools at the top.

On Messages, Claude Code can request a thinking token count through `anthropic-beta`. For Pi, add
`thinking-token-count-2026-05-13` to the provider's `anthropic-beta` header. Include any other betas the profile
needs in the same comma-separated list because an explicit header replaces the list Pi would send. Pi reads the
count as `usage.reasoning`. It is already part of the output total.

## Pi on Messages

If a Pi profile uses `anthropic-messages` with `supportsMidConvoEffort`, Pi can send `low` at the top of
the request and put the selected level in the conversation. To use that level with NemoChonk-Nano, add
these entries to the model in `models.json`, keeping any other settings.

```json
{
  "compat": {"forceAdaptiveThinking": true, "supportsMidConvoEffort": true},
  "headers": {"x-sparkplug-turn-effort": "true"}
}
```

Pi supplies the beta. If the profile sets `anthropic-beta` itself, include
`mid-conversation-output-config-2026-07-01` in that list. A change after only a tool result waits for fresh
user input. The option is off by default. It can change the answer and how much of the prompt the cache
can reuse ([API_AND_CLI.md](API_AND_CLI.md) §6.14).

## Codex CLI

`~/.codex/config.toml`, or `config.toml` in the directory that `CODEX_HOME` names:

```toml
model = "nemochonk-nano"
model_provider = "sparkplug"
model_context_window = 131072
model_auto_compact_token_limit = 100000
web_search = "disabled"

[model_providers.sparkplug]
name = "Sparkplug"
base_url = "http://127.0.0.1:18001/v1"
env_key = "SPARKPLUG_API_KEY"
wire_api = "responses"
stream_max_retries = 100
```

```bash
export SPARKPLUG_API_KEY=local-key
codex
```

| Setting | What it changes |
|---|---|
| `web_search = "disabled"` | needed. Otherwise Codex sends OpenAI's own search tool with every request, and the server, which cannot search, refuses it |
| `model_context_window` | needed for long work: the context of the server. With it Codex sums the conversation up in time; without it the turn ended with "Codex ran out of room in the model's context window" (at 40,000 tokens too) |
| `model_auto_compact_token_limit` | when Codex sums up. Without it that is at 90 % of the context, and an answer longer than the rest leaves a conversation that Codex cannot sum up by itself any more (see below) |
| `stream_max_retries` | how often Codex asks again. Without it a full queue ended the turn after 6 requests in 5 s; with 100 it was still asking after 30 s, once a second, and then had its answer |
| `wire_api = "responses"` | the only one that Codex has |

Changing mode after an answer or saving an approved command prefix can put new developer instructions right
after an assistant message or a tool result. Use `serve --instruction-updates` for those histories. The option
is off by default. For Plan mode also put `plan_mode_reasoning_effort = "high"` above the provider table to
request a supported effort.

Codex tries `chatgpt.com`, `ab.chatgpt.com`, `github.com` and `api.github.com` beside the server. With these lines it did not:

```toml
[analytics]
enabled = false

[features]
plugins = false
```

For a text-only server (without `serve --vision`), add `view_image = false` to the same `[features]`
table in a fresh Codex thread. A successful `view_image` call puts an image in the next request, which a
text-only server refuses. Disabling the tool does not prevent the user from attaching a picture, or remove
pictures already in the thread. Keep it enabled if the server accepts images.

For a one-off edit and test that does not need a persistent goal, add `goals = false` separately. That keeps
`create_goal`, `get_goal` and `update_goal` out of the tools. Leave goals enabled for persistent work.

Both settings were checked independently and together with Codex CLI 0.178.0, using disposable profiles and
scripted Responses over loopback (17 cases, 32 fresh/resumed invocations, 72 requests). The tool lists stayed
fixed across requests and resume; 15 model-issued file reads succeeded. With the image tool enabled, the
text-only stand-in refused the next request with HTTP 400; with it disabled, the tool call was refused within
the client and the text read went on. A vision-accepting stand-in accepted the image. With goals enabled,
two scripted goals went from creation to completion; disabled goal calls were refused while text tools
still worked. This checks client behavior, not model quality or vision inference. Deferred tool discovery
was not exercised because this profile did not offer `tool_search`. [MEASURED-CPU]

The Plan preset requests `medium`, which the default server refuses. To keep the default effort in Plan, set
`plan_mode_reasoning_effort = "high"` above the provider table. A server started with `--openai-effort-aliases`
also takes `medium` as `high`. This translates the effort only. The history must still have a supported order
of messages ([API and CLI](API_AND_CLI.md) §6.4).

It warns that it has no "model metadata" for the name and takes its defaults. The runs were not hurt by that.

## With the model

Both clients repaired the same two small Python programs with the experts at 4 bits (recipe `mxfp4`, the default), one client at a
time, with the settings above: in the first one line was wrong, the second was a package with four faults, and a file with
notes was to be written. Both solved both, at the first try. Every tool call was well formed, none was repeated for nothing,
and each client said at the end what the check had printed. That is four sessions, too few to say how often it goes well.
`[MEASURED]`

| | Claude Code, one line | Claude Code, package | Codex CLI, one line | Codex CLI, package |
|---|---|---|---|---|
| requests | 4 | 8 | 5 | 5 |
| the whole session | 16.4 s | 31.8 s | 10.0 s | 25.5 s |
| tokens of the first prompt | 11,510 | 11,551 | 8,595 | 8,636 |
| time to its first token | 11.8 s | 3.3 s | 2.5 s | 2.3 s |
| the same of later requests, median | 0.12 s | 0.17 s | 0.18 s | 0.26 s |
| prompt tokens of later requests that were in the cache | 99.4 % | 97.0 % | 98.8 % | 96.5 % |
| tokens a second within an answer | 118 | 106 | 115 | 101 |

The 11.8 s were the first prompt after the server had started, and one step of 8,192 tokens in it took more than 10 s where
the same step otherwise takes about 2.5 s. It happened once, and I do not know why.

## When a conversation gets long, or breaks off

Tried with both clients against the server with scripted answers, or against a stand-in that sends one error again and again:

| What happens | Claude Code | Codex CLI |
|---|---|---|
| The prompt is longer than the context | sums the conversation up and goes on, in the same turn | the turn ends with "Codex ran out of room in the model's context window", and so does every later one. `/compact` in its terminal interface sums up, and the conversation goes on; `codex exec` has no such command |
| The context ends before the answer does | asks for the rest, is told that the prompt is too long, sums up and goes on | the turn ends with "Incomplete response returned", and the next one as in the row above |
| The connection breaks off within an answer | asks again | asks again. What it has whole of the answer is at the end of its request, and the server goes on from there |
| The turn is interrupted, or the client is killed, while a tool runs | goes on with the next message | goes on with the next message |
| The server is restarted | asks again for about 3 minutes | asks again; it had not given up after 6 minutes |
| The queue is full | asks again for about 3 minutes, 11 times | asks again as often as `stream_max_retries` says |

Codex gets out of the first two by itself only in a short conversation. After such a refusal it takes the context, less all
the tokens of all requests so far, for the length of the conversation: soon that is nothing, and it sees no reason to sum
up. So it has to do that in time, and the two settings above are for that.

A server that was restarted has no conversation in its memory, so the first prompt of each is read anew. With
`--ssd-cache` it is not.

The request for the summary: Claude Code sends the conversation as it was, with other words at the end. 27,397 of its 28,557
prompt tokens had been in the prompt before. Codex leaves the tools out, and they stand before the conversation: 4,623 of
15,222. So the server reads the whole conversation once more, and that cannot be changed on its side.

## Known limits

- Text, and with `serve --vision` pictures as PNG or JPEG files ([API_AND_CLI.md](API_AND_CLI.md) §6.16): those that a
  client attaches, those that Claude Code reads with its `Read` tool, and those that Codex looks at with `view_image`.
  A session may have as many as the context has room for: one takes up to 1,406 tokens. Its files are sent again with every
  turn, so `--max-body-bytes` is the other limit: 32 MiB are 24 MiB of files. Without `--vision` every picture is refused,
  and the tools that Anthropic's or OpenAI's servers run always are.
- Codex runs commands in a sandbox that needs unprivileged user namespaces. Where Ubuntu forbids them
  (`kernel.apparmor_restrict_unprivileged_userns = 1`) every command fails with `bwrap: loopback: Failed RTM_NEWADDR`. That
  has nothing to do with the server. `--sandbox danger-full-access` runs the commands without any protection: only where
  nothing can be lost.
- An answer that `max_tokens` cuts short: Claude Code asks for the rest by itself, Codex ends the turn with "Incomplete
  response returned, reason: max_output_tokens".
- A request larger than `--max-body-bytes` (32 MiB) is refused with 413. Codex sends it 6 times and ends the turn, and so for
  every later one. Claude Code sums the conversation up.
- Within a conversation a prompt begins with what the turn before it had. In the runs of the task above only its last 8 to 118
  tokens were new with Claude Code, and its last 46 to 133 with Codex. Claude Code writes its own `Edit` calls anew in the
  history, so the rest of such a call is among them.
- Once the model has called Codex's `create_goal`, Codex asks again and again until it calls `update_goal`. A model that
  forgets this fills its context.

## Pi with Responses

For a reasoning-enabled model in Pi, merge this provider into `models.json` in Pi's agent directory. Set `SPARKPLUG_API_KEY` to
the server key and adjust `baseUrl` and `contextWindow` to match the server. Select it with
`pi --provider sparkplug --model nemochonk-nano`. This example leaves other models' thinking levels alone.

```json
{
  "providers": {
    "sparkplug": {
      "baseUrl": "http://localhost:18001/v1",
      "api": "openai-responses",
      "apiKey": "$SPARKPLUG_API_KEY",
      "models": [{
        "id": "nemochonk-nano",
        "reasoning": true,
        "input": ["text"],
        "contextWindow": 131072,
        "maxTokens": 16384,
        "thinkingLevelMap": {
          "off": "none", "minimal": null, "low": "low", "medium": null,
          "high": "high", "xhigh": null, "max": "max"
        }
      }]
    }
  }
}
```

[MEASURED-CPU] Pi 1.11.0 sent `medium` on a fresh session without the map, which the default server refuses.
A `null` entry hides a level. With this map both a fresh session and a session restored from `medium` sent `high`.
The other choices send `low`, `max` or, for off, `none`. On the default server `none` leaves the effort out of the
prompt and the model may still reason. Keep the same level through tool calls so the settings at the start of
the prompt stay the same.
## Pi and batches of tool calls

For Pi's `openai-completions` API, add `"headers": {"x-sparkplug-require-complete-batch": "true"}` to the Sparkplug
model in `models.json` if the calls should be retried together. Merge it with any headers already there.
When the token limit cuts off a batch of automatic calls, Pi gets `length` and asks the model to reissue every call
before running any of them. This can repeat a call whose arguments were already complete. Without the header Pi can
run that call even if the next one has incomplete arguments ([API_AND_CLI.md](API_AND_CLI.md) §6.5).

## Vibe and the request body limit

To let Vibe try a shorter history when a conversation exceeds `--max-body-bytes`, add this setting to the
Sparkplug `[[providers]]` entry in `config.toml` for the generic backend. Merge it with any existing headers.

```toml
extra_headers = { "x-sparkplug-size-errors" = "compact" }
```

This is off by default. The server still refuses the oversized request. Vibe can then recognize the error and ask
for a summary before it retries the current turn. Summarizing can change the answer and may fail if the summary
or the current attachment is itself too large ([API_AND_CLI.md](API_AND_CLI.md) §6.9).

## Pi with changing tools

For a Pi `anthropic-messages` provider serving NemoChonk-Nano, merge these fields into the model entry in
`models.json` before starting a session. Keep any other headers and compatibility settings you need.

```json
{
  "headers": {"x-sparkplug-tool-changes": "true"},
  "compat": {
    "supportsMidConvoSystemMessages": true,
    "supportsMidConvoToolChanges": true
  }
}
```

Start with a tool such as `read` active. When a Pi extension enables `edit` later, Pi can send the definition
after the file contents and keep the original prompt prefix. The option is off by default and can change the answer.
Report calls to unavailable tools as errors with plain text results. See
[the Messages rules](API_AND_CLI.md#614-post-v1messages-post-v1messagescount_tokens).

## Trying a client without a model

`scripted` is a server whose answers come from a file. The HTTP, the chat template, the tool parser and the streaming are
the real ones:

```bash
cargo run -p sparkplug-server --example scripted -- play.json --port 18001 --log prompts.jsonl
```

The first lines of [`examples/scripted.rs`](../crates/sparkplug-server/examples/scripted.rs) say what `play.json` looks like.
`prompts.jsonl` has every prompt, and how much of it an earlier one had already. With `--vision` it takes pictures too.
