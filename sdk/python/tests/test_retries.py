"""When a request is sent again, and when it is not."""
import asyncio
import contextlib
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from typing import Any, List
from unittest import mock

from support import CLIENTS, Server, Stub, call, for_each_client, reply, stream, tiny_fixture, wait_until  # First: it says where the client is.

from sparkplug_client import (
    ApiError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    QueueFullError,
    RequestTooLargeError,
    ServerError,
    TransportError,
    UnavailableError,
)
from sparkplug_client._core import pause
from sparkplug_client._net import AsyncConnection, BlockingConnection

MODEL = "m"
CHUNK = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": MODEL, "system_fingerprint": "spk-1"}
USAGE = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0}}
WHOLE = {**CHUNK, "object": "chat.completion", "usage": USAGE,
         "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "logprobs": None, "finish_reason": "stop"}]}


def chunk(text: str, finish_reason: Any = None) -> Any:
    return {**CHUNK, "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": finish_reason}]}


def error(status: int, code: str, **headers: Any) -> bytes:
    return reply(status, {"error": {"message": "No.", "type": "x", "code": code, "param": None}}, **headers)


HELLO = reply(200, WHOLE)
STREAMED_HELLO = stream(chunk("Hel"), chunk("lo", "stop"), {**CHUNK, "choices": [], "usage": USAGE}, "[DONE]")
FULL = error(429, "queue_full", Retry_After=1)


class Repeats(unittest.TestCase):
    """The clients against a server that says no a few times. They note how long they would wait, and do not wait."""

    def setUp(self) -> None:
        self.pauses: List[float] = []

        async def sleep(seconds: float) -> None:
            self.pauses.append(seconds)

        for connection in (BlockingConnection, AsyncConnection):
            patch = mock.patch.object(connection, "sleep", staticmethod(sleep))
            patch.start()
            self.addCleanup(patch.stop)

    @contextlib.contextmanager
    def against(self, kind: Any, *answers: Any, **options: Any) -> Any:
        """A client, and the server of its own that answers like this."""
        self.pauses.clear()
        with Stub(*answers) as server:
            yield kind(server.url, model=MODEL, **options), server

    def assert_pauses(self, *wanted: float) -> None:
        """Each pause is what was wanted, or up to a quarter more: not all clients are to come back at once."""
        self.assertEqual(len(self.pauses), len(wanted), self.pauses)
        for seconds, least in zip(self.pauses, wanted):
            self.assertGreaterEqual(seconds, least)
            self.assertLessEqual(seconds, least * 1.25)

    @for_each_client
    def test_it_waits_as_long_as_the_server_asks(self, kind):
        with self.against(kind, error(429, "queue_full", Retry_After=3), error(503, "not_ready", Retry_After=7), HELLO) as (client, server):
            self.assertEqual(call(client, "chat", "Hi").text, "Hello")
            self.assert_pauses(3, 7)
            self.assertEqual(len({(r.head, r.body) for r in server.received}), 1, "the same request each time")

    @for_each_client
    def test_a_date_to_come_back_at(self, kind):
        at = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)
        with self.against(kind, error(503, "shutting_down", Retry_After=at), HELLO) as (client, _):
            call(client, "chat", "Hi")
            self.assertEqual(len(self.pauses), 1)
            self.assertTrue(25 < self.pauses[0] < 38, self.pauses)

    @for_each_client
    def test_a_time_that_nobody_can_read(self, kind):
        """It is as if there were none, and no reason to give up."""
        for value in ("soon", "", "nan", "Thu, 09 Jul 99999999999999999999 12:00:00 GMT", "Thu, 09 Jul 2026 12:00:00 +99999999999"):
            with self.against(kind, error(503, "not_ready", Retry_After=value), HELLO) as (client, _):
                self.assertEqual(call(client, "chat", "Hi").text, "Hello")
                self.assert_pauses(0.5)

    @for_each_client
    def test_a_time_without_an_end(self, kind):
        for value in ("inf", "1e999", "9" * 5000):
            with self.against(kind, error(503, "not_ready", Retry_After=value)) as (client, server):
                with self.assertRaises(UnavailableError) as caught:
                    call(client, "chat", "Hi")
                self.assertEqual((caught.exception.retry_after, len(server.received), self.pauses), (float("inf"), 1, []))

    @for_each_client
    def test_an_error_that_breaks_off(self, kind):
        """The status comes before the explanation, and says enough: the server has done nothing yet."""
        full = error(429, "queue_full", Retry_After=1)
        with self.against(kind, full[:-20], full[:full.index(b"\r\n\r\n") + 4], HELLO) as (client, server):
            self.assertEqual(call(client, "chat", "Hi").text, "Hello")
            self.assertEqual(len(server.received), 3)
            self.assert_pauses(1, 1)
        with self.against(kind, reply(502, b"<h1>Bad gateway</h1>")[:-5]) as (client, _), self.assertRaisesRegex(ServerError, r"^<h1>Bad gateway \(502\)$"):
            call(client, "chat", "Hi")

    @for_each_client
    def test_without_a_time_it_waits_longer_and_longer(self, kind):
        with self.against(kind, error(503, "shutting_down"), retries=6) as (client, server):
            with self.assertRaises(UnavailableError):
                call(client, "chat", "Hi")
            self.assert_pauses(0.5, 1, 2, 4, 8, 8)
            self.assertEqual(len(server.received), 7)

    @for_each_client
    def test_it_gives_up_with_the_error_of_the_server(self, kind):
        with self.against(kind, FULL, retries=2) as (client, server):
            with self.assertRaises(QueueFullError) as caught:
                call(client, "chat", "Hi")
            self.assertEqual((caught.exception.status, caught.exception.code, caught.exception.retry_after), (429, "queue_full", 1))
            self.assertEqual(len(server.received), 3)
        with self.against(kind, FULL, retries=0) as (client, server):
            with self.assertRaises(QueueFullError):
                call(client, "chat", "Hi")
            self.assertEqual((len(server.received), self.pauses), (1, []))

    @for_each_client
    def test_it_does_not_wait_for_minutes(self, kind):
        with self.against(kind, error(503, "not_ready", Retry_After=600)) as (client, server):
            with self.assertRaises(UnavailableError) as caught:
                call(client, "chat", "Hi")
            self.assertEqual((caught.exception.retry_after, len(server.received), self.pauses), (600, 1, []))

    @for_each_client
    def test_other_errors_are_final(self, kind):
        for status, expected in [
            (400, BadRequestError), (401, AuthenticationError), (404, NotFoundError), (413, RequestTooLargeError), (418, ApiError),
            (500, ServerError), (502, ServerError),
        ]:
            with self.against(kind, error(status, "x", Retry_After=1)) as (client, server):
                with self.assertRaises(ApiError) as caught:
                    call(client, "chat", "Hi")
                self.assertIs(type(caught.exception), expected)
                self.assertEqual((caught.exception.status, len(server.received), self.pauses), (status, 1, []))

    @for_each_client
    def test_a_connection_that_breaks_is_final(self, kind):
        # The server may have begun with the answer, and would do the work twice.
        with self.against(kind, b"") as (client, server):
            with self.assertRaisesRegex(TransportError, "closed the connection without an answer"):
                call(client, "chat", "Hi")
            self.assertEqual((len(server.received), self.pauses), (1, []))

    @for_each_client
    def test_a_stream_that_has_not_begun_is_asked_for_again(self, kind):
        with self.against(kind, FULL, error(503, "not_ready"), STREAMED_HELLO) as (client, server):
            pieces, answer = call(client, "chat_stream", "Hi")
            self.assertEqual(([piece.text for piece in pieces], answer.text), (["Hel", "lo", ""], "Hello"))
            self.assertEqual((len(server.received), len(self.pauses)), (3, 2))

    @for_each_client
    def test_a_stream_that_has_begun_is_not(self, kind):
        said = {"message": "No.", "type": "server_error", "param": None}
        for ending, expected, status in [
            ([], TransportError, None),
            ([{"error": {**said, "code": "queue_full"}}], QueueFullError, 429),
            ([{"error": {**said, "code": "shutting_down"}}], UnavailableError, 503),
            ([{"error": {**said, "code": "queue_timeout"}}], UnavailableError, 503),
            ([{"error": {**said, "code": "device_fault"}}], ServerError, 500),
        ]:
            with self.against(kind, stream(chunk("Hel"), *ending)) as (client, server):
                got = []
                with self.assertRaises(expected) as caught:
                    self.read_into(got, client)
                self.assertIs(type(caught.exception), expected)
                self.assertEqual(getattr(caught.exception, "status", None), status)
                self.assertEqual((got, caught.exception.answer.text), (["Hel"], "Hel"), "what had arrived")
                self.assertEqual((len(server.received), self.pauses), (1, []))

    @staticmethod
    def read_into(got: List[str], client: Any) -> None:
        """Reads a stream piece by piece."""
        if type(client) is CLIENTS[0]:
            for piece in client.chat_stream("Hi"):
                got.append(piece.text)
            return

        async def read() -> None:
            async for piece in client.chat_stream("Hi"):
                got.append(piece.text)

        asyncio.run(read())

    @for_each_client
    def test_everything_but_the_answers_is_repeated_as_well(self, kind):
        models = reply(200, {"object": "list", "data": [{"id": MODEL, "max_model_len": 1}]})
        with self.against(kind, FULL, models) as (client, server):
            self.assertEqual(call(client, "models")[0].id, MODEL)
            self.assertEqual(len(server.received), 2)

    @for_each_client
    def test_health_says_what_there_is_and_does_not_wait(self, kind):
        with self.against(kind, reply(503, {"status": "draining"})) as (client, server):
            self.assertEqual(call(client, "health"), {"status": "draining"})
            self.assertEqual((len(server.received), self.pauses), (1, []))


class Pauses(unittest.TestCase):
    def test_never_less_than_asked_and_never_the_same(self):
        for attempt, own in [(0, 0.5), (1, 1), (2, 2), (3, 4), (4, 8), (5, 8), (5000, 8)]:
            for asked in (None, 0.0, 1.0, 20.0):
                seconds = {pause(attempt, asked) for _ in range(100)}
                least = max(asked or 0, own)
                self.assertTrue(least <= min(seconds) and max(seconds) <= least * 1.25, (attempt, asked))
                self.assertGreater(len(seconds), 50)
        self.assertIsNone(pause(0, 61.0))


class AFullServer(unittest.TestCase):
    """The same with nothing made up: a real server whose queue is full, and real pauses."""

    @for_each_client
    def test_the_request_gets_its_turn(self, kind):
        with Server(tiny_fixture(), "--max-concurrency", "1", "--slots", "1", "--queue-capacity", "1") as server:
            client, watch = kind(server.url), CLIENTS[0](server.url, retries=0)
            # One request runs, and one waits for it.
            endless = {"temperature": 0, "logit_bias": {113: 100}}
            with watch.chat_stream("Hi", **endless) as first, watch.chat_stream("Hi", **endless) as second:
                wait_until(lambda: (watch.health()["active"], watch.health()["queue_depth"]) == (1, 1))
                with self.assertRaises(QueueFullError) as caught:
                    watch.chat("Hi")
                self.assertEqual(caught.exception.retry_after, 1)
                began = time.monotonic()
                with self.assertLogs("sparkplug_client", "INFO") as log:
                    timer = threading.Timer(0.5, lambda: (first.close(), second.close()))
                    timer.start()
                    answer = call(client, "chat", "Hi", max_tokens=1)
                    timer.join()
                self.assertGreaterEqual(time.monotonic() - began, 1)
            self.assertEqual(answer.usage.completion_tokens, 1)
            self.assertRegex(log.output[0], r"queue is full.*trying again in 1\.\d s \(1 of 5\)")


if __name__ == "__main__":
    unittest.main()
