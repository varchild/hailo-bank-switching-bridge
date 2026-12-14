import asyncio
from contextlib import asynccontextmanager
from unittest.mock import patch

import httpx
import pytest
from starlette.requests import ClientDisconnect

from backends.ollama import OllamaBackend


REAL_CLIENT = httpx.AsyncClient


class TrackedStream(httpx.AsyncByteStream):
    def __init__(self, blocking=False):
        self.blocking = blocking
        self.waiting = asyncio.Event()
        self.closed = False

    async def __aiter__(self):
        yield b"HONK!"

        if self.blocking:
            self.waiting.set()
            await asyncio.Event().wait()

    async def aclose(self):
        self.closed = True


def scope(version):
    return {
        "type": "http",
        "asgi": {
            "version": "3.0",
            "spec_version": version,
        },
        "method": "POST",
        "path": "/api/chat",
        "headers": [],
    }


async def idle_receive():
    await asyncio.Event().wait()


@asynccontextmanager
async def setup_response(blocking=False, locked=True):
    gate = asyncio.Lock()
    stream = TrackedStream(blocking)
    clients = []
    calls = 0

    backend = OllamaBackend(
        "http://mock:8000",
        httpx.Timeout(10),
        gate,
    )

    if not locked:
        await gate.acquire()

    def handler(request):
        nonlocal calls
        calls += 1

        if calls == 1:
            return httpx.Response(200, stream=stream)

        return httpx.Response(
            200,
            json={
                "message": {"content": "HONK!"},
                "done": True,
            },
        )

    transport = httpx.MockTransport(handler)

    def factory(**kwargs):
        client = REAL_CLIENT(transport=transport, **kwargs)
        clients.append(client)
        return client

    response = None

    try:
        with patch(
            "backends.ollama.httpx.AsyncClient",
            side_effect=factory,
        ):
            response = await backend.forward(
                "POST" if locked else "GET",
                "api/chat" if locked else "api/tags",
                b"{}" if locked else None,
                {},
                locked,
            )

            yield response, backend, gate, stream, clients

    finally:
        try:
            if response is not None:
                await response.body_iterator.aclose()
        finally:
            await stream.aclose()

            for client in clients:
                await client.aclose()

            if gate.locked():
                gate.release()


def assert_clean(gate, stream, clients):
    assert not gate.locked(), "ASGI response leaked inference gate"
    assert stream.closed, "ASGI response leaked upstream stream"
    assert all(c.is_closed for c in clients), "ASGI response leaked HTTP client"


@pytest.mark.asyncio
async def test_asgi_normal_response():
    async with setup_response() as state:
        response, backend, gate, stream, clients = state
        messages = []

        async def send(message):
            messages.append(message)

        await asyncio.wait_for(
            response(scope("2.4"), idle_receive, send),
            timeout=2,
        )

        body = b"".join(
            message.get("body", b"")
            for message in messages
        )

        assert body == b"HONK!"
        assert messages[-1]["more_body"] is False
        assert_clean(gate, stream, clients)


@pytest.mark.asyncio
async def test_asgi_disconnect_before_first_chunk():
    async with setup_response() as state:
        response, backend, gate, stream, clients = state

        async def send(message):
            assert message["type"] == "http.response.start"
            raise OSError("Client disconnected before streaming")

        with pytest.raises(ClientDisconnect):
            await asyncio.wait_for(
                response(scope("2.4"), idle_receive, send),
                timeout=2,
            )

        assert_clean(gate, stream, clients)


@pytest.mark.asyncio
async def test_asgi_disconnect_waiting_for_upstream():
    async with setup_response(blocking=True) as state:
        response, backend, gate, stream, clients = state

        async def send(message):
            pass

        async def receive():
            await stream.waiting.wait()
            return {"type": "http.disconnect"}

        await asyncio.wait_for(
            response(scope("2.3"), receive, send),
            timeout=2,
        )

        assert_clean(gate, stream, clients)


@pytest.mark.asyncio
async def test_asgi_disconnect_during_downstream_send():
    async with setup_response(blocking=True) as state:
        response, backend, gate, stream, clients = state
        sending = asyncio.Event()

        async def send(message):
            if message["type"] == "http.response.body":
                sending.set()
                await asyncio.Event().wait()

        async def receive():
            await sending.wait()
            return {"type": "http.disconnect"}

        await asyncio.wait_for(
            response(scope("2.3"), receive, send),
            timeout=2,
        )

        assert_clean(gate, stream, clients)


@pytest.mark.asyncio
async def test_asgi_downstream_send_failure():
    async with setup_response() as state:
        response, backend, gate, stream, clients = state

        async def send(message):
            if message["type"] == "http.response.body":
                raise OSError("Simulated downstream failure")

        with pytest.raises(ClientDisconnect):
            await asyncio.wait_for(
                response(scope("2.4"), idle_receive, send),
                timeout=2,
            )

        assert_clean(gate, stream, clients)


@pytest.mark.asyncio
async def test_asgi_recovery_after_disconnect():
    async with setup_response() as state:
        response, backend, gate, stream, clients = state

        async def send(message):
            if message["type"] == "http.response.body":
                raise OSError("Client disconnected")

        with pytest.raises(ClientDisconnect):
            await asyncio.wait_for(
                response(scope("2.4"), idle_receive, send),
                timeout=2,
            )

        result = await asyncio.wait_for(
            backend.chat({
                "model": "test",
                "stream": False,
            }),
            timeout=2,
        )

        assert result["message"]["content"] == "HONK!"
        assert_clean(gate, stream, clients)


@pytest.mark.asyncio
async def test_asgi_discovery_disconnect():
    async with setup_response(locked=False) as state:
        response, backend, gate, stream, clients = state

        async def send(message):
            raise OSError("Discovery client disconnected")

        with pytest.raises(ClientDisconnect):
            await asyncio.wait_for(
                response(scope("2.4"), idle_receive, send),
                timeout=2,
            )

        assert gate.locked(), "Discovery released another request lock"
        assert stream.closed, "Discovery leaked upstream stream"
        assert all(c.is_closed for c in clients), "Discovery leaked HTTP client"
