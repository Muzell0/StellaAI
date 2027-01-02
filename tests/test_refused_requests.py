"""A request her page turns down still gets its answer, also when it came with a lot of text."""

import socket
import threading
import time

import pytest

from tests.test_app_standard import server  # noqa: F401  (her page, started for a test)


def ask(port: int, head: str, body: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        s.sendall(f"POST /api/send HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{head}\r\n\r\n".encode())
        time.sleep(0.1)  # she has said no by now, and the text comes after that
        s.sendall(body)
        time.sleep(0.1)
        out = b""
        while chunk := s.recv(4096):
            out += chunk
        return out


@pytest.mark.parametrize("size", [20, 100_000])
def test_the_answer_arrives(server, size):  # noqa: F811
    for _ in range(5):
        out = ask(server[0].port, f"X-Stella: 0\r\nContent-Length: {size}", b"x" * size)
        assert out.startswith(b"HTTP/1.1 403") and b"forbidden" in out


def test_a_body_that_never_comes_doesnt_hold_her_up(server):  # noqa: F811
    start = time.monotonic()
    out = ask(server[0].port, "X-Stella: 0\r\nContent-Length: 5000000", b"x")
    assert out.startswith(b"HTTP/1.1 403") and time.monotonic() - start < 5
    assert threading.active_count() < 50
