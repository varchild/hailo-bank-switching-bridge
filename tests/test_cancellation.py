import asyncio
import httpx
import pytest
from unittest.mock import patch
from backends.ollama import OllamaBackend

REAL_CLIENT = httpx.AsyncClient


class BlockingStream(httpx.AsyncByteStream):
    def __init__(self, fail_close=False):
        self.started = asyncio.Event()
        self.closed = False
        self.fail_close = fail_close

    async def __aiter__(self):
        yield b"first chunk\n"
        self.started.set()
        await asyncio.Event().wait()

    async def aclose(self):
        self.closed = True
        if self.fail_close:
            raise RuntimeError("Simulated cleanup failure")


@pytest.mark.asyncio
async def test_foreground_cancel_waiting_for_gate():
    gate = asyncio.Lock()
    backend = OllamaBackend("http://mock:8000", httpx.Timeout(10), gate)
    clients = []
    transport = httpx.MockTransport(lambda request: httpx.Response(200))

    def factory(**kwargs):
        client = REAL_CLIENT(transport=transport, **kwargs)
        clients.append(client)
        return client

    await gate.acquire()
    try:
        with patch("backends.ollama.httpx.AsyncClient", side_effect=factory):
            task = asyncio.create_task(backend.forward("POST", "api/chat", b"{}", {}, True))
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert gate.locked(), "Cancelled waiter released another request lock"
        assert all(c.is_closed for c in clients), "HTTP client leaked while waiting for gate"
    finally:
        gate.release()
        for client in clients:
            await client.aclose()


@pytest.mark.asyncio
async def test_foreground_cancel_before_streaming():
    gate = asyncio.Lock()
    started = asyncio.Event()
    clients = []
    backend = OllamaBackend("http://mock:8000", httpx.Timeout(10), gate)

    async def handler(request):
        started.set()
        await asyncio.Event().wait()

    transport = httpx.MockTransport(handler)

    def factory(**kwargs):
        client = REAL_CLIENT(transport=transport, **kwargs)
        clients.append(client)
        return client

    try:
        with patch("backends.ollama.httpx.AsyncClient", side_effect=factory):
            task = asyncio.create_task(backend.forward("POST", "api/chat", b"{}", {}, True))
            await asyncio.wait_for(started.wait(), timeout=2)
            assert gate.locked()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert not gate.locked(), "Inference gate leaked before streaming"
        assert all(c.is_closed for c in clients), "HTTP client leaked before streaming"
    finally:
        if gate.locked():
            gate.release()
        for client in clients:
            await client.aclose()


@pytest.mark.asyncio
async def test_foreground_cancel_during_streaming():
    gate = asyncio.Lock()
    stream = BlockingStream()
    backend = OllamaBackend("http://mock:8000", httpx.Timeout(10), gate)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=stream))

    with patch("backends.ollama.httpx.AsyncClient", side_effect=lambda **kw: REAL_CLIENT(transport=transport, **kw)):
        response = await backend.forward("POST", "api/chat", b"{}", {}, True)
        iterator = response.body_iterator
        assert await anext(iterator) == b"first chunk\n"
        task = asyncio.create_task(anext(iterator))
        await asyncio.wait_for(stream.started.wait(), timeout=2)
        assert gate.locked()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert stream.closed, "Upstream stream leaked"
    assert not gate.locked(), "Inference gate leaked during streaming"


@pytest.mark.asyncio
async def test_foreground_cleanup_failure():
    gate = asyncio.Lock()
    stream = BlockingStream(fail_close=True)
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
            iterator = response.body_iterator
            assert await anext(iterator) == b"first chunk\n"
            try:
                await iterator.aclose()
            except RuntimeError as exc:
                assert str(exc) == "Simulated cleanup failure"
        assert not gate.locked(), "Cleanup exception leaked inference gate"
        assert all(c.is_closed for c in clients), "Cleanup exception leaked HTTP client"
    finally:
        if gate.locked():
            gate.release()
        for client in clients:
            await client.aclose()


@pytest.mark.asyncio
async def test_foreground_recovery_after_cancellation():
    gate = asyncio.Lock()
    started = asyncio.Event()
    calls = 0
    clients = []
    backend = OllamaBackend("http://mock:8000", httpx.Timeout(10), gate)

    async def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await asyncio.Event().wait()
        return httpx.Response(200, json={"message": {"content": "HONK!"}, "done": True})

    transport = httpx.MockTransport(handler)

    def factory(**kwargs):
        client = REAL_CLIENT(transport=transport, **kwargs)
        clients.append(client)
        return client

    try:
        with patch("backends.ollama.httpx.AsyncClient", side_effect=factory):
            task = asyncio.create_task(backend.forward("POST", "api/chat", b"{}", {}, True))
            await asyncio.wait_for(started.wait(), timeout=2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            result = await asyncio.wait_for(backend.chat({"model": "test", "stream": False}), timeout=2)
            assert result["message"]["content"] == "HONK!"
        assert not gate.locked()
    finally:
        if gate.locked():
            gate.release()
        for client in clients:
            await client.aclose()
