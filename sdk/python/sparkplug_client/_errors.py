"""What can go wrong, as exceptions."""
from __future__ import annotations

import json
import re
from typing import Any, Mapping, Optional


class SparkplugError(Exception):
    """Something went wrong between this client and the server.

    `answer` is what had arrived of the answer until then. Only a stream has it, once it has begun.
    """

    answer: Any = None


class TransportError(SparkplugError):
    """The server was not reached, the connection broke before the answer was complete, or it is no sparkplug server that
    answers there."""


class TimedOut(TransportError, TimeoutError):
    """Nothing came from the server for as long as the client waits."""


class DeadlineExceeded(TimedOut):
    """The request took longer in all than the `deadline` of the client: with its connection, every time it
    was sent again and the waiting in between, and the reading of its answer, of a stream up to its end."""


class ApiError(SparkplugError):
    """The server answered with an error.

    status       the HTTP status; for an error inside a stream, the one it would have had
    type, code   what kind of error it is, e.g. `invalid_request_error` and `invalid_value`
    param        the field of the request it is about, if it is about one
    message      the explanation of the server
    retry_after  seconds the server asks to wait before the next try, if it says so
    """

    def __init__(
        self,
        message: str,
        status: int = 0,
        type: str = "",
        code: str = "",
        param: Optional[str] = None,
        retry_after: Optional[float] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.type = type
        self.code = code
        self.param = param
        self.retry_after = retry_after

    def __str__(self) -> str:
        return f"{self.message} ({' '.join(filter(None, [str(self.status), self.code]))})"


class BadRequestError(ApiError):
    """400: the request is not valid; `param` names the field."""


class UnsupportedError(BadRequestError):
    """400: the request asks for something this server does not have."""


class ContextLengthError(BadRequestError):
    """400: the prompt leaves no room for an answer."""


class AuthenticationError(ApiError):
    """401: the server wants an API key, and this is not it."""


class NotFoundError(ApiError):
    """404: no such model, or no such path."""


class RequestTooLargeError(ApiError):
    """413: the body of the request is larger than the server takes."""


class QueueFullError(ApiError):
    """429: as many requests as the server lets wait are waiting, or it has no memory for this one."""


class ServerError(ApiError):
    """500 and above: the server failed."""


class UnavailableError(ServerError):
    """503: the server is starting or shutting down, or the request waited too long for its turn."""


_BY_CODE = {
    "unsupported_parameter": UnsupportedError,
    "unsupported_content": UnsupportedError,
    "context_length_exceeded": ContextLengthError,
}
_BY_STATUS = {
    400: BadRequestError,
    401: AuthenticationError,
    404: NotFoundError,
    413: RequestTooLargeError,
    429: QueueFullError,
    503: UnavailableError,
}
# An error inside a stream has no status of its own: the stream began with a 200.
_STATUS_IN_A_STREAM = {
    **dict.fromkeys(["invalid_value", *_BY_CODE], 400),
    "queue_full": 429, "memory_full": 429, "queue_timeout": 503, "shutting_down": 503, "not_ready": 503,
}


def error_of_reply(status: int, body: bytes, retry_after: Optional[float], location: Optional[str] = None) -> ApiError:
    """The error in a reply that is not a 200. `location`: where it sends the client, which does not go there by itself: the key
    is for this server alone."""
    if location and 300 <= status < 400:
        return _make(status, f"this has moved to {location}, and base_url has to say so", "", None)
    try:
        error = json.loads(body)["error"]
    except (ValueError, LookupError, TypeError, RecursionError):
        error = None  # Not from sparkplug: a proxy in front of it, or another server altogether.
    text = " ".join(body.decode("utf-8", "replace").split())[:200]
    return _make(status, error, text or "an error without an explanation", retry_after)


def error_of_event(error: Any) -> ApiError:
    """The error that ends a stream."""
    return _make(None, error, "the answer failed", None)


def _make(status: Optional[int], error: Any, otherwise: str, retry_after: Optional[float]) -> ApiError:
    """`error` is what the server says of it. sparkplug says everything, others leave something out, have a number for the `code`, or
    have only a text. `otherwise` is the message if there is none."""
    fields = error if isinstance(error, Mapping) else {"message": error if isinstance(error, str) else None}
    message, type, code, param = (None if fields.get(name) is None else str(fields[name]) for name in ("message", "type", "code", "param"))
    if status is None:
        status = _STATUS_IN_A_STREAM.get(code) or (int(code) if code and re.fullmatch("[45][0-9]{2}", code) else 500)
    kind = _BY_CODE.get(code) or _BY_STATUS.get(status) or (ServerError if status >= 500 else ApiError)
    return kind(message or otherwise, status, type or "", code or "", param, retry_after)
