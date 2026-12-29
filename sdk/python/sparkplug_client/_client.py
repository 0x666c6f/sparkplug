"""`Client` and `AsyncClient`: one method per thing the server does."""
from __future__ import annotations

import asyncio
import os
import ssl
import threading
from functools import partial
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Dict, Generic, List, Optional, Sequence, TypeVar, Union
from urllib.parse import quote

from ._answers import ChatAnswer, ChatReader, Chunk, Completion, CompletionReader, Model, Response, ResponseEvent, ResponseReader, Tokens
from ._core import CHAT, Core, next_item, understood
from ._errors import TransportError
from ._formats import Prompt
from ._http import Reply
from ._net import AsyncConnection, BlockingConnection, run
from ._options import Messages, Text, chat_body, completion_body, response_body, tokenize_body

if TYPE_CHECKING:
    from typing_extensions import Unpack

    from ._options import ChatOptions, CompletionOptions, ResponseOptions, TokenizeOptions

Piece = TypeVar("Piece")
Answer = TypeVar("Answer")

COMPLETIONS, RESPONSES = "/v1/completions", "/v1/responses"
# The last chunk then says what the request took. A response always does.
WITH_USAGE = {"stream_options": {"include_usage": True}}


def _all_models(raw: Dict[str, Any]) -> List[Model]:
    return [Model.of(model) for model in raw["data"]]


class Stream(Generic[Piece, Answer]):
    """An answer as it is written: iterate over its pieces.

    Closing it cancels the request, and its place on the server is free for the next one. A `with`
    statement closes it, and so does the end of the last reference to it, as when a loop is left.
    Any thread can close it at any moment, but only one at a time can read it.
    """

    def __init__(self, reply: Reply, reader: Any) -> None:
        self._reply = reply
        self._reader = reader
        self._closed = False
        # The thread that waits for the next piece has it.
        self._waiting = threading.Lock()

    @property
    def answer(self) -> Answer:
        """All that has arrived until now; at the end, what the request gives without a stream. None
        before the first piece."""
        return self._reader.answer

    def read(self) -> Answer:
        """Reads on to the end, and returns the whole answer."""
        for _ in self:
            pass
        return self.answer

    def close(self) -> None:
        self._closed = True
        self._reply.close()

    def __iter__(self) -> Stream[Piece, Answer]:
        return self

    def __next__(self) -> Piece:
        if not self._waiting.acquire(blocking=False):
            raise RuntimeError("another thread waits for the next piece of this stream")
        try:
            return self._next()
        finally:
            self._waiting.release()

    def _next(self) -> Piece:
        if not self._closed:
            try:
                piece = run(next_item(self._reply, self._reader))
            except BaseException as e:
                # If another thread has closed it meanwhile, this is the end and not an error.
                was_closed = self._closed and isinstance(e, TransportError)
                self.close()
                if not was_closed:
                    raise
                piece = None
            if piece is not None:
                return piece
            self.close()
        raise StopIteration

    def __enter__(self) -> Stream[Piece, Answer]:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class AsyncStream(Generic[Piece, Answer]):
    """`Stream` under asyncio, for `async for` and `async with`. The request is sent when either begins, and
    a task that begins the other meanwhile waits for the same reply."""

    def __init__(self, ask: Callable[[], Awaitable[Reply]], reader: Any) -> None:
        self._ask = ask
        # The task that asks, for as long as there is no reply.
        self._asking: Optional[asyncio.Task[Optional[Exception]]] = None
        self._reply: Optional[Reply] = None
        self._reader = reader
        self._closed = False
        self._waiting = False

    @property
    def answer(self) -> Answer:
        """All that has arrived until now; at the end, what the request gives without a stream. None
        before the first piece."""
        return self._reader.answer

    async def read(self) -> Answer:
        """Reads on to the end, and returns the whole answer."""
        async for _ in self:
            pass
        return self.answer

    def close(self) -> None:
        """Not a coroutine: there is nothing to wait for. Before there is a reply it gives up the request, also
        one that waits to be sent again."""
        self._closed = True
        if self._asking and not self._asking.get_loop().is_closed():
            self._asking.cancel()
        if self._reply:
            self._reply.close()

    def __aiter__(self) -> AsyncStream[Piece, Answer]:
        return self

    async def __anext__(self) -> Piece:
        if self._waiting:
            raise RuntimeError("another task waits for the next piece of this stream")
        self._waiting = True
        try:
            return await self._next()
        finally:
            self._waiting = False

    async def _next(self) -> Piece:
        await self.__aenter__()
        if not self._closed:
            try:
                piece = await next_item(self._reply, self._reader)
            except BaseException as e:
                # As in `Stream`, if it was another task.
                was_closed = self._closed and isinstance(e, TransportError)
                self.close()
                if not was_closed:
                    raise
                piece = None
            if piece is not None:
                return piece
            self.close()
        raise StopAsyncIteration

    async def __aenter__(self) -> AsyncStream[Piece, Answer]:
        if self._reply is None and not self._closed:
            # A task of its own is what `close` can cancel, whatever that waits for. If it is this one that is
            # cancelled, `wait` says so, and the two are not mistaken for each other.
            asking = self._asking = self._asking or asyncio.create_task(self._begin())
            try:
                await asyncio.wait([asking])
            except asyncio.CancelledError:
                self.close()
                await asyncio.wait([asking])  # It closes what it has begun.
                raise
            # If another task has closed the stream meanwhile, this is the end and not an error.
            if not self._closed and (error := asking.result()):
                raise error
        return self

    async def _begin(self) -> Optional[Exception]:
        """Sends the request. An error is returned, as there may be nobody left to raise it to."""
        try:
            self._reply = await self._ask()
            del self._ask  # The reply is shared from here on. Let go of the request body.
        except Exception as e:
            return e
        finally:
            self._asking = None
        return None

    async def __aexit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class _Settings:
    """How to reach the server.

    base_url         its address, with or without `/v1`. Default: `SPARKPLUG_BASE_URL`, else
                     http://127.0.0.1:8000
    api_key          for a server that runs with `--api-key`. Default: `SPARKPLUG_API_KEY`
    model            the model of requests that name none. Default: the first one the server lists
    timeout          seconds to wait for the next bytes of an answer; None waits for ever. An answer that
                     is no stream comes in one piece, when all of it is generated
    connect_timeout  seconds to wait for a connection; if the host has several addresses, for one to each
    retries          how often a request is sent again that the server has no room for (429) or is not
                     there for yet (503). It waits as long as the server asks for, and longer each time.
                     Nothing else is sent again, and nothing at all of which a part has arrived
    ssl_context      for https with certificates of your own
    keep_alive       how many connections are kept open for the next requests; 0, the default, keeps none: every
                     request then has a connection of its own. A request that finds a kept one closed by the
                     server goes over a new one; one that generates is never sent a second time once the
                     server may have it
    deadline         seconds that a whole request may take: connecting, every time it is sent again and the
                     waiting in between, and reading the answer, of a stream up to its last piece. Then it ends
                     with a `DeadlineExceeded`. None, the default, sets no limit

    require_complete_batch
                     request the complete-batch signal for Chat and refuse to run tools on an unfinished
                     Chat choice, Response or completion read with a prompt. Off by default.

    Without `keep_alive` a client holds no connection and nothing to close. With it, `close` closes those it keeps,
    and so does a `with` statement. Threads and tasks can share one.
    """

    _connection: Any

    def __init__(
        self,
        base_url: Optional[str] = None,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: Optional[float] = 600.0,
        connect_timeout: Optional[float] = 10.0,
        retries: int = 5,
        ssl_context: Optional[ssl.SSLContext] = None,
        keep_alive: int = 0,
        deadline: Optional[float] = None,
        require_complete_batch: bool = False,
    ) -> None:
        base_url = base_url or os.environ.get("SPARKPLUG_BASE_URL") or "http://127.0.0.1:8000"
        api_key = api_key or os.environ.get("SPARKPLUG_API_KEY") or None
        self._core = Core(
            self._connection, base_url, api_key, model, timeout, connect_timeout, retries, ssl_context, keep_alive, deadline, require_complete_batch
        )
        self._read_chat = partial(ChatAnswer.of, require_complete_batch=require_complete_batch)
        self._read_completion = partial(Completion.of, require_complete_batch=require_complete_batch)
        self._read_response = partial(Response.of, require_complete_batch=require_complete_batch)

    def close(self) -> None:
        """Closes the connections that are kept, and keeps none from now on: what is asked afterwards is answered over
        a connection of its own. A stream that is still read keeps its connection until it ends or is closed."""
        self._core.close()

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._core.base_url!r})"


class Client(_Settings):
    __doc__ = f"A sparkplug server, for programs without asyncio. {_Settings.__doc__}"
    _connection = BlockingConnection

    def __enter__(self) -> Client:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def chat(self, messages: Messages, **options: Unpack[ChatOptions]) -> ChatAnswer:
        """Answers a conversation: a list of messages, or a string that is all the user says.

        The options are those of `POST /v1/chat/completions` by their names there. Three of them take
        more than the API does: `tools` takes functions, `tool_choice` one of these functions, and
        `prediction` a string. `extra` has fields for the request that this client does not know.
        """
        return run(self._core.generate(CHAT, self._read_chat, chat_body(messages, options)))

    def chat_stream(self, messages: Messages, **options: Unpack[ChatOptions]) -> Stream[Chunk, ChatAnswer]:
        """`chat`, piece by piece as the model writes."""
        return Stream(run(self._core.stream(CHAT, chat_body(messages, options), WITH_USAGE)), ChatReader(self._core.require_complete_batch))

    def complete(self, prompt: Text, **options: Unpack[CompletionOptions]) -> Completion:
        """Goes on with a text, with no conversation around it. The options are those of
        `POST /v1/completions`; without `max_tokens` it ends after 16 tokens.

        The prompt may also be tokens, a list of either, or one that a `ChatFormat` has laid out."""
        return run(self._core.generate(COMPLETIONS, self._read_completion, completion_body(prompt, options)))

    def complete_stream(self, prompt: Text, **options: Unpack[CompletionOptions]) -> Stream[Chunk, Completion]:
        """`complete`, piece by piece as the model writes."""
        data = run(self._core.stream(COMPLETIONS, completion_body(prompt, options), WITH_USAGE))
        return Stream(data, CompletionReader(self._core.require_complete_batch))

    def respond(self, input: Messages, **options: Unpack[ResponseOptions]) -> Response:
        """`chat` by OpenAI's newer endpoint, `POST /v1/responses`: the conversation is a list of items."""
        return run(self._core.generate(RESPONSES, self._read_response, response_body(input, options)))

    def respond_stream(self, input: Messages, **options: Unpack[ResponseOptions]) -> Stream[ResponseEvent, Response]:
        """`respond`, event by event as the model writes."""
        return Stream(run(self._core.stream(RESPONSES, response_body(input, options), {})), ResponseReader(self._core.require_complete_batch))

    def tokenize(self, text: Union[Messages, Prompt], **options: Unpack[TokenizeOptions]) -> Tokens:
        """The tokens of a text, or of a conversation as `chat` would send it to the model: with the same
        options, its `count` is the length of that prompt. Also those of a prompt that is laid out already."""
        return run(self._core.tokenize(tokenize_body(text, options)))

    def detokenize(self, tokens: Sequence[int]) -> str:
        """The text of some tokens."""
        return run(self._core.ask("POST", "/detokenize", lambda raw: raw["prompt"], {"tokens": list(tokens)}))

    def models(self) -> List[Model]:
        """The names the server knows its model by."""
        return run(self._core.ask("GET", "/v1/models", _all_models))

    def model(self, id: str) -> Model:
        """One of the names of `models`; a `NotFoundError` if it is none."""
        return run(self._core.ask("GET", f"/v1/models/{quote(id)}", Model.of))

    def health(self) -> Dict[str, Any]:
        """How the server is. Its `status` is `ready` if it takes requests; then `active` and
        `queue_depth` say how many are running and waiting."""
        return run(self._core.ask("GET", "/healthz", lambda raw: {**raw}, expected=(200, 503)))

    def metrics(self) -> str:
        """The counters and measurements of the server, as Prometheus reads them."""
        return understood(run(self._core.fetch("GET", "/metrics")), bytes.decode)


class AsyncClient(_Settings):
    __doc__ = f"""A sparkplug server, for programs with asyncio.

    The methods are those of `Client`. The ones that stream return at once and need no `await`:
    `async for chunk in client.chat_stream(...)`. {_Settings.__doc__}"""
    _connection = AsyncConnection

    async def __aenter__(self) -> AsyncClient:
        return self

    async def __aexit__(self, *_: Any) -> None:
        self.close()

    async def chat(self, messages: Messages, **options: Unpack[ChatOptions]) -> ChatAnswer:
        return await self._core.generate(CHAT, self._read_chat, chat_body(messages, options))

    def chat_stream(self, messages: Messages, **options: Unpack[ChatOptions]) -> AsyncStream[Chunk, ChatAnswer]:
        body = chat_body(messages, options)
        return AsyncStream(lambda: self._core.stream(CHAT, body, WITH_USAGE), ChatReader(self._core.require_complete_batch))

    async def complete(self, prompt: Text, **options: Unpack[CompletionOptions]) -> Completion:
        return await self._core.generate(COMPLETIONS, self._read_completion, completion_body(prompt, options))

    def complete_stream(self, prompt: Text, **options: Unpack[CompletionOptions]) -> AsyncStream[Chunk, Completion]:
        body = completion_body(prompt, options)
        return AsyncStream(lambda: self._core.stream(COMPLETIONS, body, WITH_USAGE), CompletionReader(self._core.require_complete_batch))

    async def respond(self, input: Messages, **options: Unpack[ResponseOptions]) -> Response:
        return await self._core.generate(RESPONSES, self._read_response, response_body(input, options))

    def respond_stream(self, input: Messages, **options: Unpack[ResponseOptions]) -> AsyncStream[ResponseEvent, Response]:
        body = response_body(input, options)
        return AsyncStream(lambda: self._core.stream(RESPONSES, body, {}), ResponseReader(self._core.require_complete_batch))

    async def tokenize(self, text: Union[Messages, Prompt], **options: Unpack[TokenizeOptions]) -> Tokens:
        return await self._core.tokenize(tokenize_body(text, options))

    async def detokenize(self, tokens: Sequence[int]) -> str:
        return await self._core.ask("POST", "/detokenize", lambda raw: raw["prompt"], {"tokens": list(tokens)})

    async def models(self) -> List[Model]:
        return await self._core.ask("GET", "/v1/models", _all_models)

    async def model(self, id: str) -> Model:
        return await self._core.ask("GET", f"/v1/models/{quote(id)}", Model.of)

    async def health(self) -> Dict[str, Any]:
        return await self._core.ask("GET", "/healthz", lambda raw: {**raw}, expected=(200, 503))

    async def metrics(self) -> str:
        return understood(await self._core.fetch("GET", "/metrics"), bytes.decode)


for _name, _method in vars(AsyncClient).items():
    if not _name.startswith("_"):
        _method.__doc__ = getattr(Client, _name).__doc__
