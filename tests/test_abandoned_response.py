import asyncio
import httpx
import pytest
from unittest.mock import patch
from backends.ollama import OllamaBackend

REAL_CLIENT = httpx.AsyncClient


class TrackedStream(httpx.AsyncByteStream):
    def __init__(self):
        self.closed = False
        self.started = False

    async def __aiter__(self):
        self.started = True
        yield b"first chunk\n"
        await asyncio.Event().wait()

    async def aclose(self):
        self.closed = True


@pytest.mark.asyncio
async def test_abandon_before_first_chunk():
    gate = asyncio.Lock()
    stream = TrackedStream()
    clients = []
    backend = OllamaBackend("http://mock:8000", httpx.Timeout(10), gate)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=stream))

    def factory(**kwargs):
        client = REAL_CLIENT(transport=transport, **kwargs)
        clients.append(client)
        return client

    try:
        with patch("backends.ollama.httpx.AsyncClient", side_effect=factory):
            response = await backend.forward("POST", "api/chat", b"{}", {}, True)
            assert gate.locked()
            assert not stream.started
            await response.body_iterator.aclose()
        assert not gate.locked(), "Abandoned response leaked inference gate"
        assert stream.closed, "Abandoned response leaked upstream stream"
        assert all(c.is_closed for c in clients), "Abandoned response leaked HTTP client"
    finally:
        if gate.locked():
            gate.release()
        await stream.aclose()
        for client in clients:
            await client.aclose()


@pytest.mark.asyncio
async def test_abandon_after_first_chunk():
    gate = asyncio.Lock()
    stream = TrackedStream()
    backend = OllamaBackend("http://mock:8000", httpx.Timeout(10), gate)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=stream))

    with patch("backends.ollama.httpx.AsyncClient", side_effect=lambda **kw: REAL_CLIENT(transport=transport, **kw)):
        response = await backend.forward("POST", "api/chat", b"{}", {}, True)
        assert await anext(response.body_iterator) == b"first chunk\n"
        assert stream.started
        assert gate.locked()
        await response.body_iterator.aclose()

    assert stream.closed
    assert not gate.locked()


@pytest.mark.asyncio
async def test_recovery_after_abandoned_response():
    gate = asyncio.Lock()
    stream = TrackedStream()
    clients = []
    calls = 0
    backend = OllamaBackend("http://mock:8000", httpx.Timeout(10), gate)

    def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, stream=stream)
        return httpx.Response(200, json={"message": {"content": "HONK!"}, "done": True})

    transport = httpx.MockTransport(handler)

    def factory(**kwargs):
        client = REAL_CLIENT(transport=transport, **kwargs)
        clients.append(client)
        return client

    try:
        with patch("backends.ollama.httpx.AsyncClient", side_effect=factory):
            response = await backend.forward("POST", "api/chat", b"{}", {}, True)
            await response.body_iterator.aclose()
            result = await asyncio.wait_for(backend.chat({"model": "test", "stream": False}), timeout=2)
            assert result["message"]["content"] == "HONK!"
        assert not gate.locked()
    finally:
        if gate.locked():
            gate.release()
        await stream.aclose()
        for client in clients:
            await client.aclose()


@pytest.mark.asyncio
async def test_abandon_unlocked_discovery_response():
    gate = asyncio.Lock()
    stream = TrackedStream()
    clients = []
    backend = OllamaBackend("http://mock:8000", httpx.Timeout(10), gate)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=stream))

    def factory(**kwargs):
        client = REAL_CLIENT(transport=transport, **kwargs)
        clients.append(client)
        return client

    await gate.acquire()
    try:
        with patch("backends.ollama.httpx.AsyncClient", side_effect=factory):
            response = await backend.forward("GET", "api/tags", None, {}, False)
            await response.body_iterator.aclose()
        assert gate.locked(), "Discovery released another request lock"
        assert stream.closed, "Discovery leaked upstream stream"
        assert all(c.is_closed for c in clients), "Discovery leaked HTTP client"
    finally:
        if gate.locked():
            gate.release()
        await stream.aclose()
        for client in clients:
            await client.aclose()
