"""What both clients do: where a request goes, when it is sent again, and how a stream is read."""
from __future__ import annotations

import json
import logging
import random
import ssl
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Type, TypeVar, Union
from urllib.parse import quote, urlsplit

from ._answers import Tokens
from ._errors import BadRequestError, DeadlineExceeded, NotFoundError, RequestTooLargeError, SparkplugError, TimedOut, TransportError, error_of_reply
from ._formats import Control, Prompt, _utf8
from ._http import Reply, request_bytes, seconds_of
from ._net import Address, AsyncConnection, BlockingConnection, Pool

VERSION = "0.1.0"

log = logging.getLogger("sparkplug_client")

T = TypeVar("T")

#: The server has no room for a request now, or is starting or shutting down.
TRY_AGAIN = (429, 503)
#: What does the same when the server gets it twice, besides every GET. A request that generates does not: the
#: server may be at work on it, and a second one would take a second place there and cost as much again.
SAME_TWICE = ("/tokenize", "/detokenize")
#: Seconds. A server that wants more patience than this gets its error through to the caller.
LONGEST_PAUSE = 60.0


def pause(attempt: int, retry_after: Optional[float]) -> Optional[float]:
    """Seconds until a request is sent again that failed for the `attempt`th time (from 0).

    Never less than the server asks for, and more each time, up to a point: a queue that stays full is not
    to be asked every second by everybody. None: the server wants longer than `LONGEST_PAUSE`.
    """
    wanted = max(retry_after or 0.0, 0.5 * 2 ** min(attempt, 4))
    return wanted * random.uniform(1.0, 1.25) if wanted <= LONGEST_PAUSE else None


def limit(name: str, seconds: Optional[float]) -> Optional[float]:
    """A timeout as the sockets take it. They count milliseconds in 31 bits: what is longer has no limit."""
    if seconds is not None and not seconds > 0:
        raise ValueError(f"{name} is a number of seconds above 0, or None to wait for ever, not {seconds!r}")
    return None if seconds is None or seconds >= 2**31 / 1000 else seconds


def kept(keep_alive: int) -> int:
    """How many connections a client keeps."""
    if isinstance(keep_alive, bool) or not isinstance(keep_alive, int) or keep_alive < 0:
        raise ValueError(f"keep_alive is a number of connections, 0 or more, not {keep_alive!r}")
    return keep_alive


class Core:
    def __init__(
        self,
        connection: "Union[Type[BlockingConnection], Type[AsyncConnection]]",
        base_url: str,
        api_key: Optional[str],
        model: Optional[str],
        timeout: Optional[float],
        connect_timeout: Optional[float],
        retries: int,
        tls: Optional[ssl.SSLContext],
        keep_alive: int = 0,
        deadline: Optional[float] = None,
        batch_prompt_parts: bool = False,
    ) -> None:
        if not isinstance(batch_prompt_parts, bool):
            raise ValueError("batch_prompt_parts must be a boolean")
        self._batch_prompt_parts = batch_prompt_parts
        url = urlsplit(base_url)
        if "@" in url.netloc:
            raise ValueError("base_url has a user in it, and sparkplug has none; the key goes into api_key")
        try:
            host = (url.hostname or "").encode("idna").decode()
        except UnicodeError:
            host = ""  # A part of the name is empty or too long.
        if url.scheme not in ("http", "https") or not host or url.query or url.fragment:
            raise ValueError(f"base_url is to look like http://127.0.0.1:8000, not {base_url!r}")
        if url.scheme == "http":
            tls = None
        elif tls is None:
            tls = ssl.create_default_context()
        port = url.port if url.port is not None else 443 if tls else 80
        self._connection = connection
        self._address = Address(host, port, tls, limit("connect_timeout", connect_timeout), limit("timeout", timeout), limit("deadline", deadline))
        # None: every request has a connection of its own, and the server closes it after the answer.
        self._pool = Pool(keep_alive) if kept(keep_alive) else None
        # OpenAI's clients want the address with `/v1`; here the paths have it.
        self._path = quote(url.path.rstrip("/").removesuffix("/v1").rstrip("/"), safe="/%:@!$&'()*+,;=")
        self.base_url = f"{url.scheme}://{url.netloc}{self._path}"
        netloc = url.netloc if url.netloc.isascii() else f"{host}:{port}"
        self._headers = {"Host": netloc, "User-Agent": f"sparkplug-client/{VERSION}", "Connection": "keep-alive" if self._pool is not None else "close"}
        if api_key is not None:
            if not api_key.isascii() or not api_key.isprintable():
                raise ValueError("api_key has characters that no HTTP header can have")
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._model = model
        self._found_model: Optional[str] = None
        self._retries = retries

    # -- Requests -------------------------------------------------------------------------------------

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()

    def begin(self) -> Optional[float]:
        """When a request that begins now is to be over, on the monotonic clock. None: whenever."""
        return None if self._address.deadline is None else time.monotonic() + self._address.deadline

    async def _connect(self, until: Optional[float]) -> "tuple[Any, bool]":
        """A connection for the next request, and whether it is one that was kept."""
        while self._pool is not None and (connection := self._pool.take()):
            # The server may have closed it meanwhile. Then it has seen nothing of this request, which goes over a new one.
            if await connection.alive():
                connection.until = until
                return connection, True
            connection.close()
        return await self._connection.open(self._address, until), False

    async def _attempt(self, request: bytes, same_twice: bool, until: Optional[float]) -> Reply:
        """Sends a request and reads the head of the reply.

        Over a connection that was kept, the request can meet a server that has just closed it. It is sent again over
        a new one, once and without a word, if nothing of an answer has come and the server cannot have begun with it:
        not all of it was written, or it is one that does the same twice (`same_twice`). A request that generates is
        neither once it is written: the server may have it, and then the error goes to the caller."""
        while True:
            connection, reused = await self._connect(until)
            reply = Reply(connection)
            try:
                unsent = None
                try:
                    await connection.send(request)
                except TransportError as e:
                    # A server that will not have the request may answer before it has read all of it.
                    unsent = e
                try:
                    await reply.head()
                except TransportError as e:
                    error = unsent or e
                    if reused and not reply.begun and not isinstance(error, TimedOut) and (same_twice or connection.unsent):
                        log.debug("%s: the connection was closed meanwhile, trying a new one", error)
                        reply.close()
                        continue
                    raise error
                if unsent is None:
                    reply.pool = self._pool
                return reply
            except BaseException:
                reply.close()
                raise

    async def open(
        self, method: str, path: str, body: Optional[Mapping[str, Any]] = None, expected: "tuple[int, ...]" = (200,), until: Optional[float] = None
    ) -> Reply:
        """The reply to a request, of which only the head is read yet. The caller closes it. `until`: the deadline of
        the call this is a part of, if it is not the first part."""
        until = until or self.begin()
        headers, content = dict(self._headers), b""
        if body is not None:
            content = _utf8(json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
            headers["Content-Type"] = "application/json"
        if method == "POST":
            headers["Content-Length"] = str(len(content))
        request = request_bytes(method, self._path + path, headers, content)
        del content  # The request holds the body for this attempt and any retries.
        attempt = 0
        while True:
            reply = await self._attempt(request, method == "GET" or path in SAME_TWICE, until)
            if reply.status in expected:
                return reply
            try:
                wait, location = seconds_of(reply.headers.get("retry-after")), reply.headers.get("location")
                error = error_of_reply(reply.status, await reply.explanation(), wait, location)
            finally:
                reply.close()
            seconds = pause(attempt, error.retry_after)
            if error.status not in TRY_AGAIN or attempt >= self._retries or seconds is None:
                raise error
            attempt += 1
            if until is not None and time.monotonic() + seconds >= until:
                # The next try would begin after the end. Nobody waits for that.
                message = f"the request cannot be sent again within its deadline of {self._address.deadline:g} s: {error}"
                raise DeadlineExceeded(message) from error
            log.info("%s: trying again in %.1f s (%d of %d)", error, seconds, attempt, self._retries)
            await self._connection.sleep(seconds)

    async def fetch(
        self, method: str, path: str, body: Optional[Mapping[str, Any]] = None, expected: "tuple[int, ...]" = (200,), until: Optional[float] = None
    ) -> bytes:
        reply = await self.open(method, path, body, expected, until)
        try:
            return await reply.body()
        finally:
            reply.close()

    async def ask(
        self,
        method: str,
        path: str,
        read: "Callable[[Any], T]",
        body: Optional[Mapping[str, Any]] = None,
        expected: "tuple[int, ...]" = (200,),
        until: Optional[float] = None,
    ) -> T:
        """What `read` makes of the JSON that a request is answered with."""
        return understood(await self.fetch(method, path, body, expected, until), lambda reply: read(json.loads(reply)))

    async def generate(self, path: str, read: "Callable[[Any], T]", body: Dict[str, Any]) -> T:
        """Asks for an answer in one piece."""
        until = self.begin()
        try:
            return await self.ask("POST", path, read, await self._ready(body, until), until=until)
        except NotFoundError:
            self._found_model = None  # The server may have been started again with another one.
            raise

    async def _ready(self, body: Dict[str, Any], until: Optional[float] = None) -> Dict[str, Any]:
        """Names the model of a request that names none: the client's, else the one the server has. A prompt
        that is laid out goes there as tokens: a text could not say which of its words are control tokens."""
        if isinstance(body.get("prompt"), Prompt):
            body = {**body, "prompt": (await self.tokenize({"prompt": body["prompt"]}, until)).tokens}
        if "model" in body:
            return body
        model = self._model or self._found_model
        if model is None:
            # `_found_model` may be gone again before the next line: another thread has just been told that there is no such model.
            model = self._found_model = await self.ask("GET", "/v1/models", lambda raw: raw["data"][0]["id"], until=until)
        return {"model": model, **body}

    # -- Tokens ---------------------------------------------------------------------------------------

    async def tokenize(self, body: Dict[str, Any], until: Optional[float] = None) -> Tokens:
        """What `/tokenize` says of a text or a conversation. Of a prompt that is laid out it is asked for
        each text, since no token goes across the ends of one. The control tokens have to be where the
        format says: else the server has another model, and would read something else in the prompt."""
        prompt = body.get("prompt")
        until = until or self.begin()
        if not isinstance(prompt, Prompt):
            return await self.ask("POST", "/tokenize", Tokens.of, body, until=until)
        ids = prompt.format.control_tokens
        parts = [part for piece in prompt.pieces for part in ([piece] if isinstance(piece, Control) else prompt.format.apart(piece))]
        controls = list(dict.fromkeys(part for part in parts if isinstance(part, Control)))
        try:
            names = await self.ask("POST", "/detokenize", lambda raw: raw["prompt"], {"tokens": [ids[name] for name in controls]}, until=until)
        except BadRequestError:
            names = None  # It has fewer tokens than that.
        if names != "".join(controls):
            raise ValueError(f"this is a prompt for {prompt.format.name}, and the server has a model with other control tokens")
        # A prompt without any text is asked for as well: the reply says how long one can be.
        texts = list(dict.fromkeys(part for part in parts if not isinstance(part, Control))) or [""]
        replies = await self._parts(texts, body, until)
        tokens: List[int] = []
        strings: List[str] = []
        for part in parts:
            control = isinstance(part, Control)
            tokens += [ids[part]] if control else replies[part].tokens
            strings += [str(part)] if control else replies[part].token_strs or []
        return Tokens(len(tokens), tokens, strings if body.get("return_token_strs") else None, replies[texts[0]].max_model_len)

    async def _parts(self, texts: List[str], body: Dict[str, Any], until: Optional[float]) -> Dict[str, Tokens]:
        """Keep the deadline and the model check of the individual requests, even on an older server."""
        replies: Dict[str, Tokens] = {}
        if self._batch_prompt_parts and body.keys() <= {"prompt", "model", "return_token_strs"}:
            batch = {key: value for key, value in body.items() if key != "prompt"}
            limit = 256
            while len(texts) - len(replies) > 1 and limit > 1:
                start = len(replies)
                group = texts[start:start + limit]
                batch["x_prompt_parts"] = group
                try:
                    parts = await self.ask("POST", "/tokenize", lambda raw: split_parts(raw, group, bool(body.get("return_token_strs"))), batch, until=until)
                except RequestTooLargeError:
                    # Keep the successful groups. Only shrink the remaining tokenization requests.
                    limit = len(group) // 2
                    continue
                except BadRequestError as e:
                    # Earlier servers reject the new field in strict mode or ignore it and ask for a prompt.
                    if (e.code, e.param) not in (("unsupported_parameter", "x_prompt_parts"), ("invalid_value", "prompt")):
                        raise
                    break
                replies.update(parts)
        for text in texts[len(replies):]:
            replies[text] = await self.ask("POST", "/tokenize", Tokens.of, {**body, "prompt": text, "add_special_tokens": False}, until=until)
        return replies

    # -- Streams --------------------------------------------------------------------------------------

    async def stream(self, path: str, body: Dict[str, Any], options: Mapping[str, Any]) -> Reply:
        """Asks for an answer as it is written. The deadline of the request is that of the stream, to its last piece."""
        until = self.begin()
        try:
            return await self.open("POST", path, {**await self._ready(body, until), "stream": True, **options}, until=until)
        except NotFoundError:
            self._found_model = None
            raise


async def next_item(reply: Reply, reader: Any) -> Any:
    """The next piece of a stream, or None at its end. An error has what had arrived before it."""
    try:
        data = None if reader.over else await reply.event()
        if data is None and not reader.over:
            raise TransportError("the server closed the connection in the middle of its answer")
        if data is None or data == "[DONE]":
            reader.over = True
            # After the last event the body ends, and a connection is kept only when that is read too.
            await reply.end()
            return None
        return understood(data, lambda event: reader.take(json.loads(event)))
    except SparkplugError as e:
        e.answer = reader.answer
        raise


def split_parts(raw: Any, texts: List[str], with_strings: bool) -> Dict[str, Tokens]:
    """Only reconstruct a prompt if every token belongs to exactly one of the requested parts."""
    lengths, ids, strings = raw["x_part_lengths"], raw["tokens"], raw["token_strs"]
    if not isinstance(lengths, list) or len(lengths) != len(texts) or any(type(n) is not int or n < 0 for n in lengths):
        raise ValueError("invalid prompt part lengths")
    if not isinstance(ids, list) or sum(lengths) != len(ids) or raw["count"] != len(ids):
        raise ValueError("invalid prompt part tokens")
    if with_strings and (not isinstance(strings, list) or len(strings) != len(ids)):
        raise ValueError("invalid prompt part strings")
    result, start = {}, 0
    for text, n in zip(texts, lengths):
        end = start + n
        result[text] = Tokens(n, ids[start:end], strings[start:end] if with_strings else None, raw["max_model_len"])
        start = end
    return result


def understood(said: Any, read: "Callable[[Any], T]") -> T:
    """What `read` makes of something the server has said. If it makes nothing of it, that is from another one."""
    try:
        return read(said)
    except (ValueError, LookupError, TypeError, AttributeError, RecursionError) as e:
        raise TransportError(f"this is not a sparkplug server: it answers {said[:80]!r}") from e
