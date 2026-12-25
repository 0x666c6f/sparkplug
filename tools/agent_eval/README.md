# Coding agent checks

Compare contributor instructions on small Sparkplug tasks. Each task gets a fresh CLI process and a
detached Git worktree at the public commit pinned in [run.py](run.py). At that revision the only guide
is `docs/CODING_AGENTS.md`, about using a client with the server. The grader and tasks stay outside
the checkout.

## Run a comparison

Use a trusted clone with the pinned commit in its history, Python, Git, GNU nice and a configured
Codex CLI or Claude Code. A real run sends the task and any files the agent reads to its provider
and can cost money. A worktree shares Git metadata and is **not a sandbox**. Use an isolated machine
or container with no unrelated data. Keep the output private, including the tool logs.

From the repository root, try one task, then compare the development cases. The last command assumes
the candidate guides are in this checkout. Substitute a different directory as needed.

```sh
out=$(mktemp -d)
python3 -IB tools/agent_eval/run.py --out "$out" --prefix trial- lint
python3 -IB tools/agent_eval/run.py --out "$out" --prefix base-
python3 -IB tools/agent_eval/run.py --out "$out" --prefix candidate- --instructions .
```

`--instructions DIR` replaces **all** of `AGENTS.md`, `CLAUDE.md` and `docs/CODING_AGENTS.md` from the
same relative paths in DIR. An absent file is removed. To compare a single edit, copy the other
guides unchanged. Omit the option for the original guides. Other changes from the
current branch stay out of the task. The CLI loads its usual instructions. The runner does not inject documentation into a prompt.

- Use the same CLI version, model (`--model`), account settings and concurrency for both runs.
  Codex uses workspace-write and medium reasoning. `--fast` requests its fast tier.
  `--unsafe` disables Codex approvals and sandboxing. Use it only inside a disposable environment.
  `--agent claude` uses Claude Code in print mode with edit permission and session persistence off.
- Tasks run serially by default. `--jobs` sets concurrency and `--timeout` limits each agent in seconds.
  Pick a new prefix for each run. Each completed case writes a row to `<prefix>results.jsonl`, even if
  another case fails. The agent's final message and log have suffixes `.last` and `.log`.
- Freeze the candidate before repeating both runs with `--split held`. Report passes over all attempts
  per split, with errors separately. Repeat with new prefixes to see variation. A handful of cases
  measures adherence to these conventions. It says little about general coding ability or model speed.

## What counts

The prompts are synthetic. I selected recurring diagnostics and costly maintenance mistakes from
development sessions. A failed test in a log can be intentional or repeated. I used these signals
to choose tasks. These counts cannot establish how often bugs occur.

| Tasks | Failure the check looks for |
|---|---|
| background, lint, filter, build | Inherited ignored signals, wrong stages, a Cargo filter that runs nothing, a CPU-only build |
| budget, python, waiver | An unaccounted kernel, a suite CI never runs, an ignored test missing from either list |
| ring, runtime, changelog | A stale reverse patch, a field or release note in the wrong place |
| decode, projection, ledger | A different recipe or protocol, a projected rate presented as measured, an unmerged result in the ledger |
| Held out — device, nested, header, prefill, contract | Device-only test flags, a qualified test name, another patch, cold latency, required API documents |

[The checks](cases.py) inspect file edits, parse commands as arguments and compare structured answers
with the pin. They never execute agent-written commands or code. Some tasks constrain the exact text
or command form. Review failures for equivalent solutions before drawing conclusions. A pass requires
all expected changes, unchanged instructions and no extra tracked or non-ignored files. Exit status
is zero for all passes, one for task failures and two for runner or agent errors.

`python3 -IB tools/agent_eval/test_eval.py` tests the graders and a stand-in agent offline. This is the
only part in CI. It needs no provider account.
