# Security policy

## Supported versions

| Version | Supported |
|---|---|
| `0.1.x` | yes, in its latest release |

Fixes are made on `main` and go into the next `0.1.x` release.

## Reporting a vulnerability

Please report it privately through
[GitHub Security Advisories](https://github.com/0x666c6f/sparkplug/security/advisories/new), and not in a public issue
or pull request. A useful report has:

- the version or commit (`sparkplug --version`) and the hardware;
- the command line and configuration, without API keys;
- the steps, the request or the file that shows the problem;
- what an attacker could gain from it.

If that form is not available to you, open an [issue](https://github.com/0x666c6f/sparkplug/issues) that only asks for a
private contact and gives no details.

## What to expect

I maintain sparkplug by myself and handle reports on a best-effort basis, so I cannot promise a response time. When I
work on a report, I will:

- say in the advisory whether I can reproduce the problem;
- discuss the fix there, and agree with you on when the details are published;
- credit you in the advisory, if you want that.

There is no bug bounty.

## Scope

In scope are the `sparkplug` binary and its HTTP server, the readers of checkpoints, `.splug` artifacts and cache files,
and the Python client. Examples are memory corruption, a crash or code execution through a crafted request or file, a way
around `--api-key`, and text of one client that reaches another.

Out of scope are:

- what a model writes: please report that to the publisher of the model;
- a problem of a dependency that does not affect sparkplug: please report that to the dependency's project;
- a server that is exposed against the advice below.

## Running the server safely

- `sparkplug serve` listens on `127.0.0.1` by default and has no TLS. Put a reverse proxy with TLS in front of it before
  other machines can reach it.
- Without `--api-key`, whoever reaches the port can use the server. With it, `/healthz`, `/health` and `/metrics` stay
  open.
- All clients share one key and one prefix cache. The number of cached tokens and the response time can tell a client
  that the beginning of its prompt was seen before.
- Use checkpoints and artifacts from sources you trust. `sparkplug convert --verify` finds a damaged artifact, not a
  malicious one.
