# T-TOK golden corpus

The binding definition of sparkplug's prompt rendering (SPEC §9.3, API_AND_CLI.md §6.4): what
`mistral_common` renders, case by case. `crates/sparkplug-server/tests/ttok.rs` holds the Rust
renderer (`sparkplug_server::template`) and tokenizer (`sparkplug_format::tekken`) to it.

## Files

| File | Content |
|---|---|
| `cases.py` | The cases: chat requests by category, and raw strings for the tokenizer. Edit this to add a case. |
| `generate.py` | Renders every case with `mistral_common` on the CPU and writes the files below. |
| `corpus.jsonl` | One chat case per line. |
| `tokenizer.jsonl` | One raw string per line with its token ids. |
| `numbers.jsonl` | JSON number literals and `json.dumps(json.loads(literal))`: tool-call arguments go through that. |
| `long.jsonl` | Long texts (up to 3 MB) as `(string, repetitions)` parts with, per tokenizer, the number of ids, their CRC-32 (ids as little-endian `u32`) and both ends. Two texts the reference cannot encode carry its error instead. |
| `tekken_mini.json` | A small Tekken v15 tokenizer: 765 regular tokens (the 256 bytes, and 509 merges trained on the case texts), with the model's split pattern, 1,000 special tokens and settings builder. It makes the id checks hermetic. |
| `pictures.py` | The conversations with pictures. Renders them and writes the file below. |
| `pictures.jsonl` | One of them per line, each picture as its size, with the ids of `tekken_mini.json` or the exception. The encoder has the shape of the tiny fixture's. |
| `manifest.json` | Versions of the reference, hash and size of the model's `tekken.json`, counts, hashes of the fixtures. |

A line of `corpus.jsonl`:

```json
{"id": "single/hello", "category": "single", "note": "…", "entry": "openai",
 "request": {"messages": [{"role": "user", "content": "Hello"}]},
 "source": "mistral_common",
 "segments": [{"special": "<s>"}, {"special": "[MODEL_SETTINGS]"}, {"text": "{\"reasoning_effort\": \"high\"}"}, …],
 "tokens": {"real": [1, 36, …], "mini": [1, 36, …]}}
```

- `entry`: `openai` requests go through `ChatCompletionRequest.from_openai(**request)`, `native` ones
  through `ChatCompletionRequest.model_validate(request)` (the only way to set a message-level `prefix`).
- `segments`: the prompt as control tokens and texts. Each text is one call to the tokenizer, recorded
  while `mistral_common` encodes; a merge never crosses a segment boundary. Encodes of the empty
  string leave no segment.
- `tokens.real`: ids with the model's `tekken.json`; `tokens.mini`: ids with `tekken_mini.json`.
- A rejected request has `error: {"type", "message"}` (the exception class and the first line of its
  message) instead of `segments` and `tokens`, and an id that ends with `-rejected`.
- `source`: `mistral_common` ignores `tool_choice` when it renders. The cases with `tool_choice`
  `none`, `required`/`any` or a named function apply sparkplug's rule (API_AND_CLI.md §6.5) on top of
  the reference and say so: `none` renders the request without its tools (which are still validated);
  `required` appends `[TOOL_CALLS]`; a named function appends `[TOOL_CALLS] name [ARGS]`. The
  generator checks each forced prefix against `mistral_common`'s rendering of the same conversation
  with that call written out.

## Regenerating

The generator needs Python with `mistral_common` (2.0.0rc1 was used; the versions are in the manifest)
and, except with `--mini-only`, the model's `tekken.json`. It writes only into this directory and a
temporary one, and never into the Python environment (`-B`, no `.pyc`).

```sh
PY=/path/to/venv/bin/python   # a Python that has mistral_common
$PY -I -B tests/golden/ttok/generate.py                      # rewrite the fixtures
$PY -I -B tests/golden/ttok/generate.py --check              # verify they are reproduced byte for byte
$PY -I -B tests/golden/ttok/generate.py --check --mini-only  # the same without the model's tekken.json
$PY -I -B tests/golden/ttok/pictures.py [--check]            # the prompts with pictures; needs mistral_common's `image` extra
```

`--mini-only` compares everything but the ids that the model's tokenizer gives. For these it looks only whether
the files are still the ones whose hashes the manifest has.

A run takes about ten seconds. The two texts of `long.jsonl` that the reference refuses make
tiktoken print a Rust panic ("RuntimeError(StackOverflow)") on stderr: that is the expected outcome,
recorded as their `error`.

`--tekken PATH` or `SPARKPLUG_TEKKEN_JSON` points at the model's `tekken.json`. The generator refuses to
run if that file's split pattern, special tokens or settings builder differ from the ones the mini
tokenizer copies. Output is deterministic: no timestamps, fixed seeds, `ensure_ascii` JSON.

## Checking sparkplug against it

```sh
cargo test -p sparkplug-server --test ttok -- --nocapture
SPARKPLUG_TTOK_REQUIRE_MODEL=1 cargo test -p sparkplug-server --test ttok   # fail if tekken.json is absent
python3 -B -m unittest discover -s tests -p 'test_ttok*.py'                 # are these files as they were written?
```

The layout, rejection and mini-tokenizer tests need nothing but this directory. The two tests with the
model's tokenizer read the file that `SPARKPLUG_TEKKEN_JSON` names and are skipped, with a message, when
it is not there. The Python tests need neither `mistral_common` nor the model: they hold the files to the
manifest, to `cases.py`, and to each other.

Findings and the deliberate differences from the reference: `docs/M3_SERVER_NOTES.md` §3.3.
