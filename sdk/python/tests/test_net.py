"""How a connection comes about, and how long each of its steps may take."""
import asyncio
import errno
import select
import socket
import ssl
import subprocess
import unittest
from typing import Any
from unittest import mock
from urllib.parse import urlsplit

from support import Stub, call, for_each_client, new_directory, reply, wait_until  # First: it says where the client is.

from sparkplug_client import TimedOut, TransportError
from sparkplug_client._net import Address, AsyncConnection, BlockingConnection, _addresses_of, run
from test_streams import SECONDS

READY = {"status": "ready"}


def stands_for(*hosts: str, port: int) -> Any:
    """Any name is that of a host with these addresses."""
    found = [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (host, port)) for host in hosts]
    return mock.patch.object(socket, "getaddrinfo", return_value=found)


class Opening(unittest.TestCase):
    @for_each_client
    def test_a_host_with_several_addresses(self, kind):
        """If one says no, or nothing for as long as `connect_timeout`, it is the turn of the next."""
        with Stub(reply(200, READY)) as stub:
            port = urlsplit(stub.url).port
            client = kind(f"http://several.example:{port}", connect_timeout=0.2)
            with stands_for("127.0.0.2", "127.0.0.1", port=port):
                self.assertEqual(call(client, "health"), READY)
                # There is room for one that nobody has accepted yet. The next one gets no answer at all.
                with socket.create_server(("127.0.0.2", port), backlog=0) as silent, socket.create_connection(("127.0.0.2", port)):
                    self.assertEqual(call(client, "health"), READY)
                    with stands_for("127.0.0.3", "127.0.0.2", port=port), self.assertRaisesRegex(TimedOut, f"^could not connect to several.example:{port}: "):
                        call(client, "health")
            with stands_for("127.0.0.2", "127.0.0.3", port=port), self.assertRaisesRegex(TransportError, rf"^could not connect to several.example:{port}: \[Errno {errno.ECONNREFUSED}\]"):
                call(client, "health")
            self.assertEqual(len(stub.received), 2)

    @for_each_client
    def test_a_certificate_is_for_the_name(self, kind):
        directory = new_directory()
        key, certificate = directory / "key.pem", directory / "certificate.pem"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes", "-keyout", key, "-out", certificate,
                        "-days", "2", "-subj", "/CN=x", "-addext", "subjectAltName=DNS:several.example"], check=True, capture_output=True)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certificate, key)
        with Stub(reply(200, READY), tls=context) as stub:
            port, trusting = urlsplit(stub.url).port, ssl.create_default_context(cafile=str(certificate))
            with stands_for("127.0.0.2", "127.0.0.1", port=port):
                self.assertEqual(call(kind(f"https://several.example:{port}", ssl_context=trusting), "health"), READY)
            # With another name it is not the one that was asked for, and no other address is either.
            with stands_for("127.0.0.1", "127.0.0.2", port=port), self.assertRaisesRegex(TransportError, "certificate verify failed"):
                call(kind(f"https://other.example:{port}", ssl_context=trusting), "health")

    def test_an_address_of_the_local_network(self):
        """It is one together with the interface that it is at."""
        found = [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", where) for where in (("fe80::1", 80, 0, 3), ("2001:db8::1", 80, 0, 0))]
        with mock.patch.object(socket, "getaddrinfo", return_value=[*found, (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.1", 80))]):
            for host, addresses in [("a.example", ["fe80::1%3", "2001:db8::1", "192.0.2.1"]), ("fe80::1%3", ["fe80::1%3"]), ("::1", ["::1"]), ("127.0.0.1", ["127.0.0.1"])]:
                self.assertEqual(asyncio.run(_addresses_of(Address(host, 80, None, SECONDS, SECONDS))), addresses)

    def test_an_interrupt_in_the_handshake(self):
        """The server is not left with a connection that nobody has any more."""
        tls = mock.Mock(wrap_socket=mock.Mock(side_effect=KeyboardInterrupt))
        with socket.create_server(("127.0.0.1", 0)) as listener:
            try:
                run(BlockingConnection.open(Address(*listener.getsockname(), tls, SECONDS, SECONDS)))
            except KeyboardInterrupt as e:
                interrupt = e  # It has the socket still, as long as somebody looks into what has happened.
            connection, _ = listener.accept()
            with connection:
                connection.settimeout(1)
                self.assertEqual(connection.recv(1), b"")
            self.assertIsInstance(interrupt, KeyboardInterrupt)


class Sending(unittest.TestCase):
    def test_a_server_that_takes_nothing(self):
        """It has `timeout` for that, and not once more for an answer. One that it has given already can be read."""

        async def test(kind: Any) -> None:
            with socket.create_server(("127.0.0.1", 0)) as listener:
                connection = await kind.open(Address(*listener.getsockname(), None, SECONDS, 0.05))
                theirs, _ = listener.accept()
                with theirs:
                    with self.assertRaisesRegex(TimedOut, "^could not send to .*: nothing happened for 0.05 s$"):
                        await connection.send(b"x" * 50_000_000)
                    ours = connection._socket if kind is BlockingConnection else connection._transport.get_extra_info("socket")
                    self.assertEqual(connection._timeout if kind is AsyncConnection else ours.gettimeout(), 0)
                    with self.assertRaises(TransportError):
                        await connection.receive()
                    theirs.sendall(b"HTTP/1.1 413 No")
                    wait_until(lambda: select.select([ours.fileno()], [], [], 0)[0])
                    self.assertEqual(await connection.receive(), b"HTTP/1.1 413 No")
                    connection.close()

        run(test(BlockingConnection))
        asyncio.run(test(AsyncConnection))


if __name__ == "__main__":
    unittest.main()
