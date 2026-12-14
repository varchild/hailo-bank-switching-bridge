import asyncio
from unittest.mock import patch

import anyio
import httpx
import pytest

from backends.ollama import OllamaBackend, _ManagedStream


REAL_CLIENT = httpx.AsyncClient


class SlowClose:
    def __init__(self):
        self.started = asyncio.Event()
        self.proceed = asyncio.Event()
        self.finished = asyncio.Event()
        self.calls = 0

    async def close(self):
        self.calls += 1
        self.started.set()
        await self.proceed.wait()
        self.finished.set()


class TrackedStream(httpx.AsyncByteStream):
    def __init__(self, closer=None):
        self.closer = closer
        self.closed = False

    async def __aiter__(self):
        yield b"HONK!"

    async def aclose(self):
        if self.closer is not None:
            await self.closer.close()
        self.closed = True


class TrackedTransport(httpx.MockTransport):
    def __init__(self, handler, closer=None):
        super().__init__(handler)
        self.closer = closer
        self.closed = False

    async def aclose(self):
        if self.closer is not None:
            await self.closer.close()
        await super().aclose()
        self.closed = True


async def empty_iterator():
    if False:
        yield b""


async def exercise_backend_cleanup(target):
    gate = asyncio.Lock()
    closer = SlowClose()
    clients = []

    stream = TrackedStream(
        closer if target == "upstream" else None
    )

    transport = TrackedTransport(
        lambda request: httpx.Response(200, stream=stream),
        closer if target == "client" else None,
    )

    backend = OllamaBackend(
        "http://mock:8000",
        httpx.Timeout(10),
        gate,
    )

    def factory(**kwargs):
        client = REAL_CLIENT(transport=transport, **kwargs)
        clients.append(client)
        return client

    task = None
    response = None

    try:
        with patch(
            "backends.ollama.httpx.AsyncClient",
            side_effect=factory,
        ):
            response = await backend.forward(
                "POST", "api/chat", b"{}", {}, True
            )

            task = asyncio.create_task(
                response.body_iterator.aclose()
            )

            await asyncio.wait_for(
                closer.started.wait(),
                timeout=2,
            )

            assert gate.locked()

            task.cancel()

            await asyncio.sleep(0)

            closer.proceed.set()

            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=2)

            assert closer.finished.is_set(), (
                "Cancellation interrupted asynchronous cleanup"
            )

            assert stream.closed, "Upstream closure incomplete"
            assert transport.closed, "HTTP transport closure incomplete"
            assert all(c.is_closed for c in clients)
            assert not gate.locked(), "Inference gate leaked"

    finally:
        closer.proceed.set()

        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

        if response is not None:
            await response.body_iterator.aclose()

        if not stream.closed:
            await stream.aclose()

        if not transport.closed:
            await transport.aclose()

        for client in clients:
            await client.aclose()

        if gate.locked():
            gate.release()


@pytest.mark.asyncio
async def test_cancel_during_upstream_close():
    await exercise_backend_cleanup("upstream")


@pytest.mark.asyncio
async def test_cancel_during_client_close():
    await exercise_backend_cleanup("client")


@pytest.mark.asyncio
async def test_repeated_cancellation_during_cleanup():
    closer = SlowClose()

    managed = _ManagedStream(
        empty_iterator(),
        closer.close,
    )

    task = asyncio.create_task(managed.aclose())

    try:
        await asyncio.wait_for(
            closer.started.wait(),
            timeout=2,
        )

        task.cancel()
        await asyncio.sleep(0)

        task.cancel()
        await asyncio.sleep(0)

        closer.proceed.set()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2)

        assert closer.finished.is_set(), (
            "Repeated cancellation prevented cleanup completion"
        )

        assert closer.calls == 1

    finally:
        closer.proceed.set()
        await asyncio.gather(task, return_exceptions=True)
        await managed.aclose()


@pytest.mark.asyncio
async def test_anyio_cancel_scope_cleanup():
    completed = asyncio.Event()
    calls = 0

    async def cleanup():
        nonlocal calls
        calls += 1

        await anyio.sleep(0)

        completed.set()

    managed = _ManagedStream(
        empty_iterator(),
        cleanup,
    )

    with anyio.CancelScope() as cancel_scope:
        cancel_scope.cancel()
        await managed.aclose()

    assert completed.is_set(), (
        "AnyIO cancellation prevented cleanup completion"
    )

    assert calls == 1


@pytest.mark.asyncio
async def test_concurrent_close_waits_for_completion():
    closer = SlowClose()

    managed = _ManagedStream(
        empty_iterator(),
        closer.close,
    )

    first = asyncio.create_task(managed.aclose())
    second = None

    try:
        await asyncio.wait_for(
            closer.started.wait(),
            timeout=2,
        )

        second = asyncio.create_task(managed.aclose())

        await asyncio.sleep(0)

        assert not second.done(), (
            "Concurrent close returned before cleanup completed"
        )

        closer.proceed.set()

        await asyncio.wait_for(
            asyncio.gather(first, second),
            timeout=2,
        )

        assert closer.finished.is_set()
        assert closer.calls == 1

    finally:
        closer.proceed.set()

        tasks = [first]

        if second is not None:
            tasks.append(second)

        await asyncio.gather(
            *tasks,
            return_exceptions=True,
        )


@pytest.mark.asyncio
async def test_sequential_close_is_idempotent():
    closer = SlowClose()
    closer.proceed.set()

    managed = _ManagedStream(
        empty_iterator(),
        closer.close,
    )

    await managed.aclose()
    await managed.aclose()
    await managed.aclose()

    assert closer.finished.is_set()
    assert closer.calls == 1, "Cleanup executed multiple times"

    with pytest.raises(StopAsyncIteration):
        await anext(managed)
