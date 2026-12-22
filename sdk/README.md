# Using a sparkplug server from a program

- [`openapi.json`](openapi.json) describes the HTTP interface of `sparkplug serve` (OpenAPI 3.1): every endpoint, its
  streams and its errors. What OpenAI's API does not have is marked with `x-sparkplug-extension`.
- [`python/`](python) has a client for Python 3.10 or later that needs nothing but the standard library, and
  [examples](python/examples) that use it.

[docs/SDK.md](../docs/SDK.md) shows how all of it is used.

The tests start real servers with tiny models on the CPU. They build `sparkplug` with cargo if it is not built yet:

```
python3 -m unittest discover -s sdk/python/tests -v
```
