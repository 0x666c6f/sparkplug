# Using a sparkplug server from a program

- [`openapi.json`](openapi.json) describes the HTTP interface of `sparkplug serve` (OpenAPI 3.1): every endpoint, its
  streams and its errors. What OpenAI's API does not have is marked with `x-sparkplug-extension`.
- [`python/`](python) has a client for Python 3.10 or later that needs nothing but the standard library, and
  [examples](python/examples) that use it.

[docs/SDK.md](../docs/SDK.md) shows how all of it is used.

## Closing a stream of the Python client

`close()` cancels the request of a stream at any moment: from any thread with `Client`, and from any task with
`AsyncClient`, where it needs no `await`. Whoever reads the stream is then at its end, and gets no error. Under asyncio
that also goes for a stream that has no answer yet, because the client is connecting, is waiting for the server, or is in
the pause before it asks a full one again. Nothing more is sent then. A task that is cancelled while it waits for a
stream closes it.

With `Client`, `close()` does not wait for a thread that is reading. That one wakes up, and closes the socket itself on
its way out.

A stream is one request, however many tasks begin it, and it has one reader at a time. A second thread or task that asks
for the next piece meanwhile gets a `RuntimeError`.

## Where the Python client connects to

`timeout` and `connect_timeout` are seconds above 0, or `None` to wait for ever. Anything else is a `ValueError` when
the client is made. If the host has several addresses, each gets `connect_timeout`, with `AsyncClient` as with `Client`.

The client talks to the server at `base_url` alone, since the key is for that one. A redirect is an `ApiError` that says
where it leads. A reply that no sparkplug server gives is a `TransportError` with the beginning of what came, and so is
one whose length is wrong or which breaks off: nothing that is incomplete passes for the whole.

## Tests

The tests start real servers with tiny models on the CPU. They build `sparkplug` with cargo if it is not built yet:

```
python3 -m unittest discover -s sdk/python/tests -v
```
