"""The bytes of a response: they may be cut anywhere, and they may not be what they should be.

Both clients read them with the same code. Here it gets them from a list, without a socket.
"""
import re
import unittest
from datetime import datetime, timedelta, timezone
from typing import Any, List, Optional
from unittest import mock

from support import Stub, call, for_each_client, reply, stream  # First: it says where the client is.

from sparkplug_client import TransportError, _http
from sparkplug_client._http import Reply, seconds_of
from sparkplug_client._net import run


class Pieces:
    """A connection that hands out some bytes, at most `size` at a time, and then ends."""

    def __init__(self, data: bytes, size: int = 65536) -> None:
        self._parts = [data[at:at + size] for at in range(0, len(data), size)][::-1]

    async def receive(self) -> bytes:
        return self._parts.pop() if self._parts else b""


class Endless(Pieces):
    """One that does not: after its first bytes come others, again and again."""

    def __init__(self, data: bytes, more: bytes) -> None:
        super().__init__(data)
        self._more, self._left = more * 100, 5000

    async def receive(self) -> bytes:
        self._left -= 1
        if not self._left:
            raise AssertionError("it would go on for ever")
        return await super().receive() or self._more


def head(*headers: str, status: str = "200 OK") -> bytes:
    return "\r\n".join([f"HTTP/1.1 {status}", *headers, "", ""]).encode("latin-1")


CHUNKED = head("Transfer-Encoding: chunked")


def opened(connection: Any) -> Reply:
    """A reply whose head has been read."""
    if isinstance(connection, bytes):
        connection = Pieces(connection)
    response = Reply(connection)
    run(response.head())
    return response


def body_of(connection: Any) -> bytes:
    return run(opened(connection).body())


def events_of(connection: Any) -> List[str]:
    """The events of a stream, up to its end."""
    response, events = opened(connection), []
    while (event := run(response.event())) is not None:
        events.append(event)
    return events


def in_chunks(data: bytes, size: int) -> bytes:
    """A response in chunks of `size` bytes, with all that may be between them."""
    chunks = [data[at:at + size] for at in range(0, len(data), size)]
    return CHUNKED + b"".join(b"%X ;name=\"value\"\r\n%b\r\n" % (len(chunk), chunk) for chunk in chunks) + b"000\r\nTrailer: x\r\n\r\n"


class Heads(unittest.TestCase):
    def test_what_is_one(self):
        for size in (1, 2, 3, 65536):
            for line, status in [("HTTP/1.1 200 OK", 200), ("HTTP/1.1 503", 503), ("HTTP/1.0 404 ", 404), ("HTTP/1.1 599 Größe", 599)]:
                response = opened(Pieces(f"{line}\r\nX-One:  a b \r\nx-TWO:\r\nX-Folded: a\r\n \t b\r\n\r\n".encode("latin-1"), size))
                self.assertEqual((response.status, response.headers), (status, {"x-one": "a b", "x-two": "", "x-folded": "a b"}))

    def test_what_is_none(self):
        for line in ("", "SSH-2.0-OpenSSH", "HTTP/2 200 OK", "HTTP/1.1 OK", "HTTP/1.1 20 OK", "HTTP/1.1 2000 OK", "HTTP/1.1 099 OK", "HTTP/1.1 200OK", "HTTP/1.1 ²³¹ OK"):
            with self.subTest(line), self.assertRaisesRegex(TransportError, "^this is not an HTTP server: it answers "):
                opened(f"{line}\r\n\r\n".encode("latin-1"))

    def test_interim_responses_are_passed_over(self):
        response = opened(head("Content-Length: 5", status="100 Continue") + head(status="103 Early Hints") + head("X: y") + b"body")
        self.assertEqual((response.status, response.headers, run(response.body())), (200, {"x": "y"}, b"body"))

    def test_what_has_no_end_is_given_up(self):
        interim = head(status="100 Continue")
        for what, connection in [
            ("headers", Endless(b"HTTP/1.1 200 OK\r\n", b"X: y\r\n")), ("interim responses", Endless(interim, interim)),
            ("headers", Endless(CHUNKED + b"0\r\n", b"X: y\r\n")), ("a line", Endless(b"HTTP/1.1 200 ", b"OK ")),
        ]:
            with self.assertRaisesRegex(TransportError, f"^the answer is garbled: .*{what}.* end$"):
                body_of(connection)


class Bodies(unittest.TestCase):
    def test_where_they_end(self):
        data = b"\r\n\r\n5\r\nh\xc3\xa9llo\r\n0\r\n\r\n"
        for size in (1, 2, 3, 65536):
            for title, response in [
                ("with the connection", head() + data),
                ("after their length", head(f"Content-Length: {len(data)}") + data + b"HTTP/1.1 200 OK"),
                ("after one that is there twice", head(f"Content-Length: {len(data)}", f"content-length: {len(data)},{len(data)}") + data + b"more"),
                ("after the last chunk", in_chunks(data, 3) + b"more"),
                ("chunks count, and the length does not", in_chunks(data, 7).replace(b"\r\n", b"\r\nContent-Length: 2\r\n", 1)),
                ("with the connection, if the last coding is another one", head("Transfer-Encoding: chunked, x-chunked") + data),
            ]:
                with self.subTest(title, size=size):
                    self.assertEqual(body_of(Pieces(response, size)), data)
        for response in (head("Content-Length: 0") + b"more", head("Content-Length: 5", status="204 No Content"), head("Content-Length: 5", status="304 Not Modified")):
            self.assertEqual(body_of(response), b"")

    def test_half_of_one_is_never_a_whole_one(self):
        """Not even if the server says how long it is in a way that nobody can read."""
        whole = b"tokens_total 10\n"
        for response in (head(f"Content-Length: {len(whole)}") + whole[:-2], in_chunks(whole, 5)[:-3], CHUNKED + b"10\r\n" + whole[:-2], CHUNKED + b"10\r\n" + whole + b"\r\n"):
            with self.subTest(response[-20:]), self.assertRaisesRegex(TransportError, "^the server closed the connection in the middle of its answer$"):
                body_of(response)
        for length in ("1x", "-16", "+16", "1_6", "0x10", "16.0", "", "1 6", "²", "9" * 5000, "16, 14", "16,"):
            with self.subTest(length=length[:20]), self.assertRaisesRegex(TransportError, "^the answer is garbled: .* is not a length$"):
                body_of(head(f"Content-Length: {length}") + whole[:-2])
        with self.assertRaisesRegex(TransportError, "'16, 14' is not a length"):
            body_of(head("Content-Length: 16", "Content-Length: 14") + whole)

    def test_chunks_that_are_none(self):
        """`int` takes more for a number than HTTP does, and what follows would be read as a part of the answer."""
        for size in ("-5", "+5", "0x5", "1_0", "", "5 5", "５", "g"):
            with self.subTest(size), self.assertRaisesRegex(TransportError, "^the answer is garbled: .* is not the size of a chunk$"):
                body_of(CHUNKED + b"5\r\nhello\r\n" + size.encode() + b"\r\nhello\r\n0\r\n\r\n")
        for data in (b"5\r\nhello world\r\n0\r\n\r\n", b"5\r\nhelloa\r\n0123456789\r\n0\r\n\r\n", b"5\r\nhello5\r\nworld\r\n0\r\n\r\n"):
            with self.subTest(data), self.assertRaisesRegex(TransportError, "^the answer is garbled: .* is where a chunk should end$"):
                body_of(CHUNKED + data)

    @for_each_client
    def test_what_the_caller_gets(self, kind):
        """Each of these was a `ValueError` of Python, or half of the measurements as if that were all."""
        half = b"tokens_total 1"
        for answer in (head("Content-Length: 16x") + half, head("Content-Length: ²") + half, CHUNKED + b"e\r\n" + half + b"\r\n-1\r\n0", head(status="2²² OK") + half):
            with Stub(answer) as stub, self.assertRaises(TransportError):
                call(kind(stub.url), "metrics")


class Events(unittest.TestCase):
    # What a stream may have in it, and the events that it is. `|` stands for the end of a line.
    LINES = (
        "\ufeffdata: first||"  # A byte order mark is not a part of the first line.
        ": a comment||:|"
        "id: 1|event: message|retry: 10|data: {\"text\": \"é 日本 😀\"}||"
        "data:no blank||data:  two blanks||"
        "data: one|data: two|data||"
        "data||data:||data: ||"  # Events without data are signs of life, as comments are.
        "event: only a name||\ufeffdata: not of the first line||"
        "dataset: x|data: a: b\ufeff||"
        "data: [DONE]||"
        "data: it has no end|"
    )
    EVENTS = ["first", '{"text": "é 日本 😀"}', "no blank", " two blanks", "one\ntwo\n", "a: b\ufeff", "[DONE]"]

    def test_line_ends_and_cuts(self):
        for name, end in (("LF", "\n"), ("CR LF", "\r\n"), ("CR", "\r")):
            data = self.LINES.replace("|", end).encode()
            with self.subTest(name):
                for size in range(1, len(data) + 1):
                    self.assertEqual(events_of(Pieces(head() + data, size)), self.EVENTS, f"in pieces of {size}")
                for size in range(1, 40):
                    self.assertEqual(events_of(in_chunks(data, size)), self.EVENTS, f"in chunks of {size}")

    def test_line_ends_of_all_kinds(self):
        self.assertEqual(events_of(head() + b"data: a\r\n\ndata: b\n\r\ndata: c\r\rdata: d\n\ndata: e\r\n\r"), ["a", "b", "c", "d", "e"])
        self.assertEqual(events_of(head() + b"data: a\xe2\x80\xa8b\xc2\x85c\x0bd\x0ce\x1cf\n\n"), ["a\u2028b\x85c\x0bd\x0ce\x1cf"], "nothing else ends a line")

    def test_bytes_that_are_no_text(self):
        self.assertEqual(events_of(head() + b"data: \xff\xc3\n\ndata: x\n\n"), ["\ufffd\ufffd", "x"])

    def test_a_long_event_is_looked_through_once(self):
        """A response is one event at its end, and comes in as many parts as it has kilobytes."""
        looked_at = 0

        class Counted(bytearray):
            def find(self, what: bytes, start: int = 0) -> int:
                nonlocal looked_at
                looked_at += len(self) - start
                return super().find(what, start)

        text = "x" * 1_000_000
        response = opened(Pieces(head() + f"data: {text}\n\ndata: y\n\n".encode(), 1000))
        response._text = Counted()
        self.assertEqual([run(response.event()), run(response.event()), run(response.event())], [text, "y", None])
        self.assertLess(looked_at, 2 * len(text))

    @for_each_client
    def test_what_the_caller_gets(self, kind):
        chunks = [{"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": reason}]} for text, reason in [("Hel", None), ("lo", "stop")]]
        first, last = (stream(chunk).partition(b"\r\n\r\n")[2] for chunk in chunks)
        for title, answer in [
            ("a byte order mark", head() + b"\xef\xbb\xbf" + first + last + b"data: [DONE]\n\n"),
            ("carriage returns", head() + (first + last + b"data: [DONE]\n\n").replace(b"\n", b"\r")),
            ("an event without data", head() + first + b"data:\n\n" + last + b"data: [DONE]\n\n"),
        ]:
            with self.subTest(title), Stub(answer) as stub:
                pieces, whole = call(kind(stub.url, model="m"), "chat_stream", "Hi")
                self.assertEqual(([piece.text for piece in pieces], whole.text), (["Hel", "lo"], "Hello"))


class RetryAfter(unittest.TestCase):
    NOW = datetime(2026, 7, 9, 12, 0, 0, tzinfo=timezone.utc)

    def seconds(self, value: Optional[str]) -> Optional[float]:
        with mock.patch.object(_http, "datetime", mock.Mock(now=lambda zone: self.NOW.astimezone(zone))):
            return seconds_of(value)

    def test_numbers(self):
        for value, seconds in [("3", 3), (" 7 ", 7), ("0", 0), ("0.5", 0.5), ("-5", 0), ("1e400", float("inf")), ("1" + "0" * 5000, float("inf")), ("nan", None)]:
            self.assertEqual(self.seconds(value), seconds, value[:20])

    def test_dates(self):
        """A server may use any of three forms. One of them does not say that it is UTC, and is."""
        at = self.NOW + timedelta(seconds=30)
        for form in ("%a, %d %b %Y %H:%M:%S GMT", "%A, %d-%b-%y %H:%M:%S GMT", "%a %b %d %H:%M:%S %Y", "%a, %d %b %Y %H:%M:%S -0000", "%a, %d %b %Y %H:%M:%S +0000"):
            self.assertEqual(self.seconds(at.strftime(form)), 30, form)
        self.assertEqual(self.seconds("Thu, 09 Jul 2026 14:00:30 +0200"), 30)
        self.assertEqual(self.seconds("Thu, 09 Jul 2026 11:59:00 GMT"), 0, "it is over")

    def test_what_is_neither(self):
        """That is no reason to give up: the client then waits as long as it would without the header."""
        for value in (None, "", "soon", "1, 1", "Thu, 09 Jul", "Thu, 32 Jul 2026 12:00:00 GMT", "Thu, 09 Jul 99999999999999999999 12:00:00 GMT",
                      "Thu, 09 Jul 2026 12:00:00 +99999999999", "Mon, 01 Jan 0001 00:00:00 +2300"):
            self.assertIn(self.seconds(value), (None, 0), value)


if __name__ == "__main__":
    unittest.main()
