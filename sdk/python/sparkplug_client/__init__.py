"""A client for a sparkplug server, with nothing but the standard library.

    from sparkplug_client import Client

    client = Client("http://127.0.0.1:8000")
    print(client.chat("Why is the sky blue?").text)

docs/SDK.md shows the rest.
"""
from ._answers import ChatAnswer, ChatChoice, Chunk, Completion, CompletionChoice, Response, ResponseEvent, Usage
from ._client import AsyncClient, AsyncStream, Client, Model, Stream, Tokens
from ._core import VERSION as __version__
from ._errors import (
    ApiError,
    AuthenticationError,
    BadRequestError,
    ContextLengthError,
    DeadlineExceeded,
    NotFoundError,
    QueueFullError,
    RequestTooLargeError,
    ServerError,
    SparkplugError,
    TimedOut,
    TransportError,
    UnavailableError,
    UnsupportedError,
)
from ._formats import ChatFormat, Prompt
from ._mistral import MISTRAL
from ._muse import MUSE_GLIMMER
from ._qwen4 import QWEN4
from ._tools import ToolCall, function_tool

__all__ = [
    "ApiError",
    "AsyncClient",
    "AsyncStream",
    "AuthenticationError",
    "BadRequestError",
    "ChatAnswer",
    "ChatChoice",
    "ChatFormat",
    "Chunk",
    "Client",
    "Completion",
    "CompletionChoice",
    "ContextLengthError",
    "DeadlineExceeded",
    "MISTRAL",
    "MUSE_GLIMMER",
    "Model",
    "NotFoundError",
    "Prompt",
    "QWEN4",
    "QueueFullError",
    "RequestTooLargeError",
    "Response",
    "ResponseEvent",
    "ServerError",
    "SparkplugError",
    "Stream",
    "TimedOut",
    "Tokens",
    "ToolCall",
    "TransportError",
    "UnavailableError",
    "UnsupportedError",
    "Usage",
    "function_tool",
]
