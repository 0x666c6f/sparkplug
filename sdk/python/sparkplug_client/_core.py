"""What both clients do: where a request goes, when it is sent again, and how a stream is read."""
from __future__ import annotations

import json
import logging
import random
import ssl
from typing import Any, Callable, Dict, List, Mapping, Optional, Type, TypeVar, Union
from urllib.parse import quote, urlsplit

from ._answers import Tokens
from ._errors import BadRequestError, NotFoundError, SparkplugError, TransportError, error_of_reply
from ._formats import Control, Prompt
from ._http import Reply, request_bytes, seconds_of
from ._net import Address, AsyncConnection, BlockingConnection

VERSION = "0.1.0"

log = logging.getLogger("sparkplug_client")

T = TypeVar("T")

#: The server has no room for a request now, or is starting or shutting down.
TRY_AGAIN = (429, 503)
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
    ) -> None:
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
        self._address = Address(host, port, tls, limit("connect_timeout", connect_timeout), limit("timeout", timeout))
        # OpenAI's clients want the address with `/v1`; here the paths have it.
        self._path = quote(url.path.rstrip("/").removesuffix("/v1").rstrip("/"), safe="/%:@!$&'()*+,;=")
        self.base_url = f"{url.scheme}://{url.netloc}{self._path}"
        netloc = url.netloc if url.netloc.isascii() else f"{host}:{port}"
        self._headers = {"Host": netloc, "User-Agent": f"sparkplug-client/{VERSION}", "Connection": "close"}
        if api_key is not None:
            if not api_key.isascii() or not api_key.isprintable():
                raise ValueError("api_key has characters that no HTTP header can have")
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._model = model
        self._found_model: Optional[str] = None
        self._retries = retries

    # -- Requests -------------------------------------------------------------------------------------

    async def _attempt(self, request: bytes) -> Reply:
        """Sends a request and reads the head of the reply."""
        connection = await self._connection.open(self._address)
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
                raise unsent or e
            return reply
        except BaseException:
            reply.close()
            raise

    async def open(self, method: str, path: str, body: Optional[Mapping[str, Any]] = None, expected: "tuple[int, ...]" = (200,)) -> Reply:
        """The reply to a request, of which only the head is read yet. The caller closes it."""
        headers, content = dict(self._headers), b""
        if body is not None:
            content = _utf8(json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
            headers["Content-Type"] = "application/json"
        if method == "POST":
            headers["Content-Length"] = str(len(content))
        request = request_bytes(method, self._path + path, headers, content)
        attempt = 0
        while True:
            reply = await self._attempt(request)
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
            log.info("%s: trying again in %.1f s (%d of %d)", error, seconds, attempt, self._retries)
            await self._connection.sleep(seconds)

    async def fetch(self, method: str, path: str, body: Optional[Mapping[str, Any]] = None, expected: "tuple[int, ...]" = (200,)) -> bytes:
        reply = await self.open(method, path, body, expected)
        try:
            return await reply.body()
        finally:
            reply.close()

    async def ask(
        self, method: str, path: str, read: "Callable[[Any], T]", body: Optional[Mapping[str, Any]] = None, expected: "tuple[int, ...]" = (200,)
    ) -> T:
        """What `read` makes of the JSON that a request is answered with."""
        return understood(await self.fetch(method, path, body, expected), lambda reply: read(json.loads(reply)))

    async def generate(self, path: str, read: "Callable[[Any], T]", body: Dict[str, Any]) -> T:
        """Asks for an answer in one piece."""
        try:
            return await self.ask("POST", path, read, await self._ready(body))
        except NotFoundError:
            self._found_model = None  # The server may have been started again with another one.
            raise

    async def _ready(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Names the model of a request that names none: the client's, else the one the server has. A prompt
        that is laid out goes there as tokens: a text could not say which of its words are control tokens."""
        if isinstance(body.get("prompt"), Prompt):
            body = {**body, "prompt": (await self.tokenize({"prompt": body["prompt"]})).tokens}
        if "model" in body:
            return body
        model = self._model or self._found_model
        if model is None:
            # `_found_model` may be gone again before the next line: another thread has just been told that there is no such model.
            model = self._found_model = await self.ask("GET", "/v1/models", lambda raw: raw["data"][0]["id"])
        return {"model": model, **body}

    # -- Tokens ---------------------------------------------------------------------------------------

    async def tokenize(self, body: Dict[str, Any]) -> Tokens:
        """What `/tokenize` says of a text or a conversation. Of a prompt that is laid out it is asked for
        each text, since no token goes across the ends of one. The control tokens have to be where the
        format says: else the server has another model, and would read something else in the prompt."""
        prompt = body.get("prompt")
        if not isinstance(prompt, Prompt):
            return await self.ask("POST", "/tokenize", Tokens.of, body)
        ids = prompt.format.control_tokens
        parts = [part for piece in prompt.pieces for part in ([piece] if isinstance(piece, Control) else prompt.format.apart(piece))]
        controls = list(dict.fromkeys(part for part in parts if isinstance(part, Control)))
        try:
            names = await self.ask("POST", "/detokenize", lambda raw: raw["prompt"], {"tokens": [ids[name] for name in controls]})
        except BadRequestError:
            names = None  # It has fewer tokens than that.
        if names != "".join(controls):
            raise ValueError(f"this is a prompt for {prompt.format.name}, and the server has a model with other control tokens")
        # A prompt without any text is asked for as well: the reply says how long one can be.
        texts = list(dict.fromkeys(part for part in parts if not isinstance(part, Control))) or [""]
        replies = {text: await self.ask("POST", "/tokenize", Tokens.of, {**body, "prompt": text, "add_special_tokens": False}) for text in texts}
        tokens: List[int] = []
        strings: List[str] = []
        for part in parts:
            control = isinstance(part, Control)
            tokens += [ids[part]] if control else replies[part].tokens
            strings += [str(part)] if control else replies[part].token_strs or []
        return Tokens(len(tokens), tokens, strings if body.get("return_token_strs") else None, replies[texts[0]].max_model_len)

    # -- Streams --------------------------------------------------------------------------------------

    async def stream(self, path: str, body: Dict[str, Any], options: Mapping[str, Any]) -> Reply:
        """Asks for an answer as it is written."""
        try:
            return await self.open("POST", path, {**await self._ready(body), "stream": True, **options})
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
            return None
        return understood(data, lambda event: reader.take(json.loads(event)))
    except SparkplugError as e:
        e.answer = reader.answer
        raise


def understood(said: Any, read: "Callable[[Any], T]") -> T:
    """What `read` makes of something the server has said. If it makes nothing of it, that is from another one."""
    try:
        return read(said)
    except (ValueError, LookupError, TypeError, AttributeError, RecursionError) as e:
        raise TransportError(f"this is not a sparkplug server: it answers {said[:80]!r}") from e


def _utf8(text: str) -> bytes:
    """Half of a surrogate pair is no character, and no JSON may have one. A model can write it into the arguments of a call
    all the same, and what a tool makes of them goes into the next request. The server reads one as U+FFFD, and so it is sent."""
    try:
        return text.encode()
    except UnicodeEncodeError:
        return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace").encode()
