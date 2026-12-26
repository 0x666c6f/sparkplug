"""Connections that are kept for the next request, and the deadline of a whole request."""
import asyncio
import json
import socket
import threading
import time
import unittest
from typing import Any, Callable, List, Optional
from unittest import mock

from support import CLIENTS, Received, for_each_client, reply, stream, wait_until  # First: it says where the client is.

from sparkplug_client import AsyncClient, Client, DeadlineExceeded, QueueFullError, TimedOut, TransportError
from sparkplug_client import _core, _net
from sparkplug_client._http import Reply
from sparkplug_client._net import run

MODEL = "m"
MODELS = reply(200, {"data": [{"id": MODEL, "max_model_len": 4096, "owned_by": "sparkplug", "created": 0}]})
ANSWER = reply(200, {"id": "c", "model": MODEL, "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi."}, "finish_reason": "stop"}]})


def chunked(*events: Any) -> bytes:
    """A whole stream as the server sends it: in chunks, with an end, on a connection that goes on."""
    head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
    parts = [f"data: {event if isinstance(event, str) else json.dumps(event)}\n\n".encode() for event in events]
    return head + b"".join(b"%x\r\n%s\r\n" % (len(part), part) for part in parts) + b"0\r\n\r\n"


def piece(text: str) -> Any:
    return {"id": "c", "model": MODEL, "choices": [{"index": 0, "delta": {"content": text}}]}


class Seen(Received):
    """A request, and the number of the connection it came over."""

    connection: int = 0


class KeepingStub:
    """A server that keeps its connections, and answers every request with what `answer` makes of it: bytes, or
    None to close the connection without a word. `answer` may also write to the connection itself."""

    def __init__(self, answer: Callable[[socket.socket, Seen], Optional[bytes]]) -> None:
        self.received: List[Seen] = []
        self.connections = 0
        #: The connections that have ended, by their numbers.
        self.closed: List[int] = []
        self._answer = answer
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self._listener.getsockname()[1]}"
        self._threads = [threading.Thread(target=self._serve, daemon=True)]
        self._threads[0].start()

    def _serve(self) -> None:
        while True:
            try:
                connection, _ = self._listener.accept()
            except OSError:
                return
            self.connections += 1
            self._threads.append(threading.Thread(target=self._talk, args=(connection, self.connections), daemon=True))
            self._threads[-1].start()

    def _talk(self, connection: socket.socket, number: int) -> None:
        connection.settimeout(10)
        data = b""
        try:
            with connection:
                while True:
                    while b"\r\n\r\n" not in data:
                        more = connection.recv(65536)
                        if not more:
                            return
                        data += more
                    head, _, data = data.partition(b"\r\n\r\n")
                    length = int(dict(line.lower().split(": ") for line in head.decode().splitlines()[1:]).get("content-length", 0))
                    while len(data) < length:
                        more = connection.recv(65536)
                        if not more:
                            return
                        data += more
                    seen = Seen(time.monotonic(), head.decode(), data[:length])
                    seen.connection = number
                    data = data[length:]
                    self.received.append(seen)
                    answer = self._answer(connection, seen)
                    if answer is None:
                        return
                    connection.sendall(answer)
        except OSError:
            pass
        finally:
            self.closed.append(number)

    def paths(self, connection: Optional[int] = None) -> List[str]:
        return [seen.path for seen in self.received if connection in (None, seen.connection)]

    def __enter__(self) -> "KeepingStub":
        return self

    def __exit__(self, *_: Any) -> None:
        self._listener.close()


def simply(connection: socket.socket, seen: Seen) -> Optional[bytes]:
    if seen.path == "/v1/models":
        return MODELS
    if b'"stream":true' in seen.body:
        return chunked(piece("Hi"), piece("."), "[DONE]")
    return ANSWER


def both(test: Callable[..., Any]) -> Callable[[Any], None]:
    """Runs a test with either client. It is a coroutine: `do` calls a method of the client and gives what it
    returns, and all calls of an `AsyncClient` are in one event loop, as its connections are."""

    def twice(self: Any) -> None:
        for kind in CLIENTS:
            with self.subTest(kind.__name__):

                async def do(client: Any, method: str, *args: Any, **options: Any) -> Any:
                    result = getattr(client, method)(*args, **options)
                    return await result if asyncio.iscoroutine(result) else result

                if kind is Client:
                    run(test(self, kind, do))
                else:
                    asyncio.run(test(self, kind, do))

    return twice


async def read(a_stream: Any) -> List[Any]:
    if hasattr(a_stream, "__aiter__"):
        return [piece async for piece in a_stream]
    return list(a_stream)


async def pause(kind: Any, condition: Callable[[], Any]) -> None:
    """Waits for something the server does, with the event loop running if there is one."""
    end = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < end, "this did not come true within 10 s"
        if kind is AsyncClient:
            await asyncio.sleep(0.005)
        else:
            time.sleep(0.005)


class Keeping(unittest.TestCase):
    def test_a_short_request_ends_at_eof(self):
        with KeepingStub(simply) as stub, mock.MagicMock() as connection:
            connection.recv.side_effect = [b"POST / HTTP/1.1\r\nContent-Length: 2\r\n\r\nx", b""]
            stub._talk(connection, 1)
            self.assertEqual(stub.received, [])

    def test_only_a_complete_chunk_trailer_allows_reuse(self):
        for complete in (True, False):
            with self.subTest(complete=complete):
                connection = mock.Mock(intact=True, until=None)
                body = chunked("[DONE]")
                connection.receive = mock.AsyncMock(side_effect=[body if complete else body[:-2], TimedOut("late trailer")])
                response = Reply(connection)
                pool = response.pool = _net.Pool(1)
                run(response.head())
                self.assertEqual(run(response.event()), "[DONE]")
                run(response.end())
                response.close()
                self.assertEqual(len(pool), int(complete))
                self.assertEqual(connection.close.called, not complete)
                pool.close()

    @both
    async def test_requests_share_a_connection(self, kind, do):
        with KeepingStub(simply) as stub:
            client = kind(stub.url, model=MODEL, keep_alive=2)
            await do(client, "models")
            self.assertEqual((await do(client, "chat", "Hi")).text, "Hi.")
            self.assertEqual(len(await read(client.chat_stream("Hi"))), 2)  # Read to its end: the connection is kept.
            await do(client, "models")
            self.assertEqual((stub.connections, len(stub.received)), (1, 4))
            self.assertIn("\r\nConnection: keep-alive", stub.received[0].head)
            client.close()

    @for_each_client
    def test_without_the_option_every_request_has_its_own(self, kind):
        with KeepingStub(simply) as stub:
            client = kind(stub.url, model=MODEL)
            if kind is Client:
                client.models(), client.models()
            else:
                asyncio.run(client.models()), asyncio.run(client.models())
            self.assertEqual(stub.connections, 2)
            self.assertIn("\r\nConnection: close", stub.received[0].head)

    @both
    async def test_no_more_are_kept_than_it_says(self, kind, do):
        with KeepingStub(simply) as stub:
            client = kind(stub.url, model=MODEL, keep_alive=1)
            streams = [client.chat_stream("Hi") for _ in range(3)]  # Three at the same time: three connections.
            if kind is AsyncClient:
                for a_stream in streams:
                    await a_stream.__aenter__()  # It asks only now.
            for a_stream in streams:
                await read(a_stream)
            self.assertEqual((stub.connections, len(client._core._pool)), (3, 1))
            await pause(kind, lambda: len(stub.closed) == 2)
            client.close()
            await pause(kind, lambda: len(stub.closed) == 3)

    @both
    async def test_close_closes_them_and_so_does_with(self, kind, do):
        with KeepingStub(simply) as stub:
            client = kind(stub.url, model=MODEL, keep_alive=2)
            await do(client, "models")
            self.assertEqual(stub.closed, [])
            client.close()
            await pause(kind, lambda: stub.closed == [1])
            await do(client, "models")  # It still answers, and keeps nothing.
            await pause(kind, lambda: stub.closed == [1, 2])
            if kind is Client:
                with kind(stub.url, keep_alive=1) as client:
                    client.models()
            else:
                async with kind(stub.url, keep_alive=1) as client:
                    await client.models()
            await pause(kind, lambda: stub.closed == [1, 2, 3])

    @both
    async def test_a_reply_that_ends_the_connection_is_not_kept(self, kind, do):
        closing = MODELS.replace(b"\r\n\r\n", b"\r\nConnection: close\r\n\r\n", 1)
        with KeepingStub(lambda connection, seen: closing) as stub:
            client = kind(stub.url, keep_alive=2)
            await do(client, "models")
            self.assertEqual(len(client._core._pool), 0)
            await do(client, "models")
            self.assertEqual(stub.connections, 2)

    def test_threads_share_the_pool(self):
        with KeepingStub(simply) as stub:
            client, failed = Client(stub.url, model=MODEL, keep_alive=2), []

            def ask() -> None:
                try:
                    for _ in range(5):
                        assert client.chat("Hi").text == "Hi."
                except BaseException as e:
                    failed.append(e)

            threads = [threading.Thread(target=ask) for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual((failed, len(stub.received)), ([], 20))
            self.assertLessEqual(stub.connections, 20 - 2)  # Four at a time at most, and two of them are kept each time.
            self.assertLessEqual(len(client._core._pool), 2)
            client.close()


class Stale(unittest.TestCase):
    """The server closes a connection that the client keeps."""

    @both
    async def test_one_that_was_closed_meanwhile_is_not_used(self, kind, do):
        """Not even for a request that generates: it is found closed before anything is written to it."""
        first = [True]

        def answer(connection: socket.socket, seen: Seen) -> Optional[bytes]:
            if seen.connection == 1 and seen.path != "/v1/models":
                return None
            if first[0]:
                first[0] = False
                connection.sendall(MODELS)
                return None  # Answers, and closes.
            return simply(connection, seen)

        with KeepingStub(answer) as stub:
            client = kind(stub.url, model=MODEL, keep_alive=1)
            await do(client, "models")
            await pause(kind, lambda: stub.closed == [1])
            self.assertEqual(len(client._core._pool), 1)
            self.assertEqual((await do(client, "chat", "Hi")).text, "Hi.")
            self.assertEqual([(seen.connection, seen.path) for seen in stub.received], [(1, "/v1/models"), (2, "/v1/chat/completions")])
            client.close()

    def lost(self, stub_box: List[Any]) -> Callable[[socket.socket, Seen], Optional[bytes]]:
        """The second request over the first connection arrives, and the connection is closed without an answer: as if
        the server had closed it at the moment the request was on its way."""

        def answer(connection: socket.socket, seen: Seen) -> Optional[bytes]:
            if seen.connection == 1 and len(stub_box[0].paths(1)) > 1:
                return None
            return simply(connection, seen)

        return answer

    @both
    async def test_what_does_the_same_twice_is_sent_again(self, kind, do):
        for method, args, path in [("models", (), "/v1/models"), ("detokenize", ([1],), "/detokenize")]:
            box: List[Any] = []
            with KeepingStub(self.lost(box)) as stub:
                box.append(stub)
                client = kind(stub.url, model=MODEL, keep_alive=1)
                await do(client, "models")
                if method == "models":
                    self.assertEqual([model.id for model in await do(client, method, *args)], [MODEL])
                else:
                    with self.assertRaisesRegex(TransportError, "not a sparkplug server"):  # The stub has no answer to it, but it gives one.
                        await do(client, method, *args)
                self.assertEqual([(seen.connection, seen.path) for seen in stub.received], [(1, "/v1/models"), (1, path), (2, path)])
                client.close()

    @both
    async def test_a_request_that_generates_is_never_sent_twice(self, kind, do):
        for method in ("chat", "chat_stream"):
            box: List[Any] = []
            with KeepingStub(self.lost(box)) as stub:
                box.append(stub)
                client = kind(stub.url, model=MODEL, keep_alive=1)
                await do(client, "models")
                with self.assertRaisesRegex(TransportError, "closed the connection without an answer"):
                    result = await do(client, method, "Hi")
                    if method == "chat_stream":
                        await read(result)
                await pause(kind, lambda: stub.closed == [1])
                self.assertEqual(stub.paths(), ["/v1/models", "/v1/chat/completions"])  # Once: the server may be at work on it.
                self.assertEqual((await do(client, "chat", "Hi")).text, "Hi.")  # And the next one goes over a new connection.
                client.close()

    @both
    async def test_a_new_connection_that_breaks_is_an_error_as_before(self, kind, do):
        with KeepingStub(lambda connection, seen: None) as stub:
            client = kind(stub.url, keep_alive=1)
            with self.assertRaises(TransportError):
                await do(client, "models")
            self.assertEqual(len(stub.received), 1)


class Leaving(unittest.TestCase):
    @both
    async def test_a_stream_that_is_left_closes_its_connection(self, kind, do):
        """This is how the server learns that nobody wants the rest: `Conn::left` in crates/sparkplug-server/src/conn.rs
        resolves when the client has closed its connection, and `chat.rs` then cancels the request with `Gone::Left`.
        There is no other way to say so, and so the connection of such a stream is never kept."""
        gone = threading.Event()

        def answer(connection: socket.socket, seen: Seen) -> Optional[bytes]:
            if b'"stream":true' not in seen.body:
                return simply(connection, seen)
            connection.sendall(chunked(piece("Hi"))[:-5])  # A stream that goes on.
            if connection.recv(1) == b"":
                gone.set()
            return None

        with KeepingStub(answer) as stub:
            client = kind(stub.url, model=MODEL, keep_alive=2)
            a_stream = client.chat_stream("Hi")
            if kind is Client:
                self.assertEqual(next(a_stream).text, "Hi")
            else:
                self.assertEqual((await a_stream.__anext__()).text, "Hi")
            a_stream.close()
            await pause(kind, gone.is_set)
            self.assertEqual(len(client._core._pool), 0)
            self.assertEqual((await do(client, "chat", "Hi")).text, "Hi.")
            self.assertEqual(stub.connections, 2)
            client.close()


class Deadlines(unittest.TestCase):
    def test_expiry_during_reuse_prevents_the_write(self):
        async def request():
            client = AsyncClient("http://server.invalid", model=MODEL, keep_alive=1, deadline=1)
            self.addCleanup(client.close)
            connection = _net.AsyncConnection(client._core._address)
            connection._loop = asyncio.get_running_loop()
            transport = mock.Mock()
            transport.is_closing.return_value = False
            connection.connection_made(transport)
            client._core._pool.give(connection)
            clock = mock.Mock()
            clock.monotonic.return_value = 10
            connection._loop.call_soon(setattr, clock.monotonic, "return_value", 12)
            with mock.patch.object(_core, "time", clock), mock.patch.object(_net, "time", clock):
                with self.assertRaises(DeadlineExceeded):
                    await client.chat("Hi")
            transport.write.assert_not_called()

        asyncio.run(request())

    @for_each_client
    def test_it_covers_the_connection(self, kind):
        with socket.create_server(("127.0.0.1", 0), backlog=0) as listener, socket.create_connection(listener.getsockname()):
            client = kind(f"http://127.0.0.1:{listener.getsockname()[1]}", connect_timeout=30, deadline=0.3)
            began = time.monotonic()
            with self.assertRaisesRegex(DeadlineExceeded, "could not connect to .* deadline of 0.3 s"):
                client.models() if kind is Client else asyncio.run(client.models())
            self.assertLess(time.monotonic() - began, 2)

    @both
    async def test_it_covers_the_tries_and_the_waiting_between_them(self, kind, do):
        full = reply(429, {"error": {"message": "full", "code": "queue_full"}}, Retry_After=0)
        with KeepingStub(lambda connection, seen: full) as stub:
            client = kind(stub.url, model=MODEL, retries=5, deadline=0.9)
            began = time.monotonic()
            with self.assertRaisesRegex(DeadlineExceeded, "cannot be sent again within its deadline of 0.9 s: full") as raised:
                await do(client, "chat", "Hi")
            self.assertIsInstance(raised.exception.__cause__, QueueFullError)
            self.assertLess(time.monotonic() - began, 0.9)  # It does not wait for a try that would come too late.
            self.assertEqual(len(stub.received), 2)  # After 0.5 to 0.625 s the second; the third would be 1 s later.

    @both
    async def test_retry_deadline_is_one_cutoff_even_at_equality(self, kind, do):
        """The real retry loop and deadline check, without a socket or wall-clock sleep."""
        full = reply(429, {"error": {"message": "full", "code": "queue_full"}}, Retry_After=0)
        for deadline, jitter, oversleep, sends, sleeps, outcome in (
            (0.9, 1.0, 0.0, 2, [0.5], "retry"),
            (1.5, 1.0, 0.0, 2, [0.5], "retry"),
            (1.501, 1.0, 0.0, 3, [0.5, 1.0], "success"),
            (0.9, 1.0, 0.3, 2, [0.5], "retry"),
            (0.9, 1.25, 0.3, 1, [0.625], "connection"),
        ):
            with self.subTest(deadline=deadline, jitter=jitter, oversleep=oversleep):
                now = 10.0
                delays = []
                sent = []
                cutoffs = []
                answers = iter([full, full, ANSWER])
                clock = mock.Mock()
                clock.monotonic.side_effect = lambda: now
                client = kind("http://server.invalid", model=MODEL, retries=5, deadline=deadline, keep_alive=0)

                class Wire:
                    def __init__(self):
                        self.answer = next(answers)

                    async def send(self, request):
                        sent.append(request)

                    async def receive(self):
                        answer, self.answer = self.answer, b""
                        return answer

                    def close(self):
                        pass

                async def connect(address, until):
                    cutoffs.append(until)
                    _net.wait_of(address, "connect to", address.connect_timeout, until)
                    return Wire()

                async def sleep(seconds):
                    nonlocal now
                    delays.append(seconds)
                    now += seconds + oversleep

                try:
                    with (mock.patch.object(_core, "time", clock), mock.patch.object(_net, "time", clock),
                          mock.patch.object(_core.random, "uniform", return_value=jitter),
                          mock.patch.object(client._core._connection, "open", side_effect=connect),
                          mock.patch.object(client._core._connection, "sleep", side_effect=sleep)):
                        if outcome == "success":
                            self.assertEqual((await do(client, "chat", "Hi")).text, "Hi.")
                        else:
                            with self.assertRaises(DeadlineExceeded) as raised:
                                await do(client, "chat", "Hi")
                            if outcome == "retry":
                                self.assertIsInstance(raised.exception.__cause__, QueueFullError)
                                self.assertIn("cannot be sent again", str(raised.exception))
                            else:
                                self.assertIsNone(raised.exception.__cause__)
                                self.assertIn("could not connect to", str(raised.exception))
                    self.assertEqual(len(sent), sends)
                    self.assertEqual(delays, sleeps)
                    self.assertEqual(cutoffs, [10.0 + deadline] * (sends + (outcome == "connection")))
                    self.assertEqual(len(set(sent)), 1)
                finally:
                    client.close()

    @both
    async def test_it_covers_an_answer_that_does_not_come(self, kind, do):
        def answer(connection: socket.socket, seen: Seen) -> Optional[bytes]:
            connection.sendall(ANSWER[:-10])
            connection.recv(1)
            return None

        with KeepingStub(answer) as stub:
            client = kind(stub.url, model=MODEL, timeout=30, deadline=0.3)
            began = time.monotonic()
            with self.assertRaisesRegex(DeadlineExceeded, "could not read from .* deadline of 0.3 s") as raised:
                await do(client, "chat", "Hi")
            self.assertIsInstance(raised.exception, TimedOut)
            self.assertTrue(0.25 < time.monotonic() - began < 2)

    @both
    async def test_it_covers_a_stream_that_goes_on_and_on(self, kind, do):
        """`timeout` does not: something comes all the time."""

        def answer(connection: socket.socket, seen: Seen) -> Optional[bytes]:
            connection.sendall(stream(piece("a")))
            for _ in range(100):
                time.sleep(0.05)
                connection.sendall(stream(piece("a")).partition(b"\r\n\r\n")[2])
            return None

        with KeepingStub(answer) as stub:
            client = kind(stub.url, model=MODEL, timeout=30, deadline=0.5, keep_alive=1)
            began = time.monotonic()
            a_stream = client.chat_stream("Hi")
            with self.assertRaises(DeadlineExceeded) as raised:
                await read(a_stream)
            self.assertTrue(0.45 < time.monotonic() - began < 2)
            self.assertRegex(raised.exception.answer.text, "^a+$")  # What had come is not lost.
            self.assertEqual(len(client._core._pool), 0)

    @both
    async def test_without_one_nothing_ends_early(self, kind, do):
        def answer(connection: socket.socket, seen: Seen) -> Optional[bytes]:
            time.sleep(0.3)
            return simply(connection, seen)

        with KeepingStub(answer) as stub:
            self.assertEqual((await do(kind(stub.url, model=MODEL), "chat", "Hi")).text, "Hi.")
            self.assertEqual((await do(kind(stub.url, model=MODEL, deadline=5), "chat", "Hi")).text, "Hi.")


class Settings(unittest.TestCase):
    @for_each_client
    def test_the_options_are_checked(self, kind):
        for deadline in (0, -1, float("nan")):
            with self.assertRaisesRegex(ValueError, "deadline is a number of seconds above 0, or None"):
                kind("http://127.0.0.1:1", deadline=deadline)
        for keep_alive in (-1, 1.5, "2", None, True):
            with self.assertRaisesRegex(ValueError, "keep_alive is a number of connections, 0 or more"):
                kind("http://127.0.0.1:1", keep_alive=keep_alive)
        client = kind("http://127.0.0.1:1", keep_alive=0, deadline=None)
        self.assertIsNone(client._core._pool)
        client.close()  # Nothing to close, and no error.

    def test_the_error_is_there(self):
        import sparkplug_client

        self.assertIn("DeadlineExceeded", sparkplug_client.__all__)
        self.assertTrue(issubclass(DeadlineExceeded, TimedOut) and issubclass(DeadlineExceeded, TimeoutError))


if __name__ == "__main__":
    unittest.main()
