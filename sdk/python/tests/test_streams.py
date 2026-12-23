"""An `AsyncStream` until its answer begins: it is one request, and it can be closed at any moment."""
import asyncio
import contextlib
import gc
import itertools
import socket
import threading
import unittest
import warnings
from typing import Any, Awaitable, Callable
from unittest import mock

from support import Stub, stream  # First: it says where the client is.

from sparkplug_client import AsyncClient, AsyncStream, QueueFullError
from sparkplug_client._answers import ChatReader
from sparkplug_client._net import AsyncConnection
from test_retries import FULL, MODEL, STREAMED_HELLO, chunk, error

# Far more than anything here takes. What is not over by then is stuck.
SECONDS = 10


def run(test: Awaitable[Any]) -> Any:
    return asyncio.run(asyncio.wait_for(test, SECONDS))


async def until(condition: Callable[[], Any]) -> None:
    while not condition():
        await asyncio.sleep(0.002)


async def turns(count: int) -> None:
    """Lets the event loop go round so many times."""
    for _ in range(count):
        await asyncio.sleep(0)


class Silent:
    """An answer for a `Stub`: it begins with `head`, and then nothing comes until the client goes. `left` says that it has."""

    def __init__(self, head: bytes = b"") -> None:
        self.left = threading.Event()
        self._head = head

    def __call__(self, connection: socket.socket, received: Any) -> None:
        connection.sendall(self._head)
        with contextlib.suppress(ConnectionError):
            connection.recv(1)
        self.left.set()


class Closing(unittest.TestCase):
    """Before there is an answer, closing a stream gives up its request. Whoever reads it is at its end at once."""

    def close(self, client: AsyncClient, moment: Callable[[], Awaitable[Any]], prompt: str = "Hi") -> Any:
        """Closes a stream at a moment, while a task reads it. Returns what that has read."""

        async def test() -> Any:
            others = asyncio.all_tasks()
            pieces = client.chat_stream(prompt)
            reading = asyncio.create_task(pieces.read())
            await moment()
            pieces.close()
            answer = await reading
            self.assertEqual(asyncio.all_tasks(), others, "nothing goes on that could send something")
            self.assertEqual([piece async for piece in pieces], [])
            return answer

        return run(test())

    def test_while_it_connects(self):
        # There is room for one that nobody has accepted yet. The next one gets no answer at all.
        with socket.create_server(("127.0.0.1", 0), backlog=0) as listener, socket.create_connection(listener.getsockname()):
            client = AsyncClient(f"http://127.0.0.1:{listener.getsockname()[1]}", model=MODEL, connect_timeout=None)
            self.assertIsNone(self.close(client, lambda: asyncio.sleep(0.05)))

    def test_while_it_sends(self):
        size = 50_000_000  # More than the kernel takes for a server that does not read.
        with socket.create_server(("127.0.0.1", 0)) as listener:
            client = AsyncClient(f"http://127.0.0.1:{listener.getsockname()[1]}", model=MODEL)
            accepted = []

            async def begun() -> None:
                connection, _ = await asyncio.to_thread(listener.accept)
                accepted.append(connection)
                await asyncio.to_thread(connection.recv, 1)

            self.assertIsNone(self.close(client, begun, "x" * size))
            with accepted[0] as connection, contextlib.suppress(ConnectionError):
                connection.settimeout(SECONDS)
                while data := connection.recv(1 << 20):
                    size -= len(data)
            self.assertGreater(size, 0, "the rest was not sent")

    def test_while_the_server_says_nothing(self):
        silent = Silent()
        with Stub(silent) as stub:
            self.assertIsNone(self.close(AsyncClient(stub.url, model=MODEL), lambda: until(lambda: stub.received)))
            self.assertTrue(silent.left.wait(SECONDS), "the server sees that nobody waits any more")

    def test_while_it_asks_for_the_name_of_the_model(self):
        with Stub(Silent()) as stub:
            self.assertIsNone(self.close(AsyncClient(stub.url), lambda: until(lambda: stub.received)))
        self.assertEqual([request.path for request in stub.received], ["/v1/models"], "the question itself was not sent")

    def test_in_the_pause_before_it_asks_again(self):
        pauses = []

        async def sleep(seconds: float) -> None:
            pauses.append(seconds)
            await asyncio.sleep(seconds)

        with Stub(error(429, "queue_full", Retry_After=50)) as stub, mock.patch.object(AsyncConnection, "sleep", staticmethod(sleep)):
            self.assertIsNone(self.close(AsyncClient(stub.url, model=MODEL), lambda: until(lambda: pauses)))
        self.assertEqual((len(stub.received), len(pauses)), (1, 1))

    def test_at_any_moment(self):
        """After each turn of the event loop, and then later and later: when there is a connection, when the server is full,
        when the answer has begun. It is the end every time, and no error."""

        def now_and_then_full(connection: Any, received: Any) -> None:
            connection.sendall(FULL if len(stub.received) % 2 else STREAMED_HELLO)

        async def sleep(seconds: float) -> None:
            await asyncio.sleep(0.001)

        read = []
        with warnings.catch_warnings(record=True) as warned, self.assertNoLogs("asyncio"):
            warnings.simplefilter("always")
            with Stub(now_and_then_full) as stub, mock.patch.object(AsyncConnection, "sleep", staticmethod(sleep)):
                client = AsyncClient(stub.url, model=MODEL)
                for moment in [*(lambda n=n: turns(n) for n in range(40)), *(lambda n=n: asyncio.sleep(n / 5000) for n in range(40))]:
                    read.append(self.close(client, moment))
            gc.collect()
        self.assertEqual(warned, [], "no connection is left open")
        self.assertIsNone(read[0])
        self.assertLessEqual({answer.text for answer in read if answer}, {"", "Hel", "Hello"})

    def test_when_the_reply_comes_at_the_same_moment(self):
        """Or an error in its place. It comes some turns of the event loop before the stream is closed, its reader is
        cancelled or both happen, or some turns later. A reply is always closed, and no cancellation is ever lost."""

        class Nothing:
            """A reply of which nothing has arrived."""

            def __init__(self) -> None:
                self.closed = asyncio.Event()
                self.close = self.closed.set

            async def event(self) -> None:
                await self.closed.wait()

        async def test(fails: bool, before: int, stop: str, after: int) -> None:
            comes, replies = asyncio.Event(), []

            async def ask() -> Any:
                await comes.wait()
                if fails:
                    raise QueueFullError("No.", 429)
                replies.append(Nothing())
                return replies[0]

            others, pieces = asyncio.all_tasks(), AsyncStream(ask, ChatReader())
            reading = asyncio.create_task(pieces.read())
            await turns(5)  # It waits for the reply now.
            if before:
                comes.set()
                await turns(before - 1)
            cancelled = False
            for what in stop.split():
                if what == "close":
                    pieces.close()
                else:
                    cancelled = reading.cancel()
            await turns(after)
            comes.set()
            await asyncio.wait([reading])
            self.assertEqual(reading.cancelled(), cancelled)
            if not cancelled and (error := reading.exception()):
                self.assertTrue(fails and before, "an error only if it was there before the stream was closed")
                self.assertIsInstance(error, QueueFullError)
            self.assertTrue(all(reply.closed.is_set() for reply in replies))
            self.assertEqual(asyncio.all_tasks(), others)

        moments = itertools.product((False, True), range(8), ("close", "cancel", "close cancel", "cancel close"), range(4))
        with self.assertNoLogs("asyncio"):  # That would be an error which nobody has asked for.
            for fails, before, stop, after in moments:
                with self.subTest(fails=fails, before=before, stop=stop, after=after):
                    run(test(fails, before, stop, after))
            gc.collect()

    def test_after_the_event_loop(self):
        """Where nothing goes on any more there is nothing to cancel, and that is no error."""
        with Stub(Silent()) as stub, warnings.catch_warnings():
            warnings.simplefilter("ignore", ResourceWarning)  # The connection was the event loop's.
            pieces, loop = AsyncClient(stub.url, model=MODEL).chat_stream("Hi"), asyncio.new_event_loop()
            reading = loop.create_task(pieces.read())
            loop.run_until_complete(until(lambda: stub.received))
            loop.close()
            pieces.close()
            with self.assertLogs("asyncio", "ERROR") as log:  # It complains about whoever has left its tasks behind.
                del reading, pieces
                gc.collect()
        self.assertTrue(all("Task was destroyed but it is pending" in line for line in log.output), log.output)


class Beginning(unittest.TestCase):
    """Whoever begins a stream sends its request, and whoever comes while that is on its way waits for the same answer."""

    def test_one_task_reads_it_and_another_closes_it(self):
        async def test(client: AsyncClient) -> Any:
            pieces, got = client.chat_stream("Hi"), []

            async def read() -> None:
                async for piece in pieces:
                    got.append(piece.text)

            reading = asyncio.create_task(read())
            async with pieces:
                await until(lambda: got)
            await reading
            return got

        silent = Silent(stream(chunk("Hel")))
        with Stub(silent) as stub:
            self.assertEqual(run(test(AsyncClient(stub.url, model=MODEL))), ["Hel"])
            self.assertTrue(silent.left.wait(SECONDS))
        self.assertEqual(len(stub.received), 1)

    def test_an_error_is_for_all_of_them(self):
        async def test(client: AsyncClient) -> Any:
            pieces = client.chat_stream("Hi")
            return await asyncio.gather(pieces.read(), pieces.__aenter__(), return_exceptions=True)

        with Stub(FULL) as stub:
            self.assertEqual([type(e) for e in run(test(AsyncClient(stub.url, model=MODEL, retries=0)))], [QueueFullError] * 2)
        self.assertEqual(len(stub.received), 1)

    def test_after_an_error_it_can_begin_again(self):
        async def test(client: AsyncClient) -> Any:
            pieces = client.chat_stream("Hi")
            with self.assertRaises(QueueFullError):
                await pieces.read()
            return await pieces.read()

        with Stub(FULL, STREAMED_HELLO) as stub:
            self.assertEqual(run(test(AsyncClient(stub.url, model=MODEL, retries=0))).text, "Hello")

    def test_one_of_them_is_cancelled(self):
        """That closes the stream, as it does once the answer has begun. For the others it is the end, and they are not
        cancelled with it."""

        async def test(client: AsyncClient) -> Any:
            pieces = client.chat_stream("Hi")
            reading, entering = asyncio.create_task(pieces.read()), asyncio.create_task(pieces.__aenter__())
            await until(lambda: stub.received)
            entering.cancel()
            await asyncio.wait([entering])
            return entering.cancelled(), await reading

        silent = Silent()
        with Stub(silent) as stub:
            self.assertEqual(run(test(AsyncClient(stub.url, model=MODEL))), (True, None))
            self.assertTrue(silent.left.wait(SECONDS))
        self.assertEqual(len(stub.received), 1)


if __name__ == "__main__":
    unittest.main()
