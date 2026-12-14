import asyncio
from unittest.mock import patch

import httpx
import pytest

from backends.ollama import OllamaBackend, _await_cleanup


REAL_CLIENT = httpx.AsyncClient


class SlowCloseTransport(httpx.MockTransport):
    def __init__(self, handler):
        super().__init__(handler)
        self.close_started = asyncio.Event()
        self.close_allowed = asyncio.Event()
        self.close_finished = asyncio.Event()

    async def aclose(self):
        self.close_started.set()
        await self.close_allowed.wait()
        await super().aclose()
        self.close_finished.set()


@pytest.mark.asyncio
async def test_cleanup_exception_without_cancellation():
    async def cleanup():
        await asyncio.sleep(0)
        raise RuntimeError("Simulated cleanup failure")

    task = asyncio.create_task(cleanup())

    with pytest.raises(
        RuntimeError,
        match="Simulated cleanup failure",
    ):
        await _await_cleanup(task)

    assert task.done()


@pytest.mark.asyncio
async def test_cleanup_exception_preserves_cancellation():
    started = asyncio.Event()
    proceed = asyncio.Event()

    async def cleanup():
        started.set()
        await proceed.wait()
        raise RuntimeError("Simulated cleanup failure")

    protected = asyncio.create_task(cleanup())
    caller = asyncio.create_task(
        _await_cleanup(protected)
    )

    try:
        await asyncio.wait_for(
            started.wait(),
            timeout=2,
        )

        caller.cancel()
        await asyncio.sleep(0)

        proceed.set()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(
                caller,
                timeout=2,
            )

        assert protected.done()

    finally:
        proceed.set()

        await asyncio.gather(
            caller,
            protected,
            return_exceptions=True,
        )


@pytest.mark.asyncio
async def test_cancel_during_background_transport_close():
    gate = asyncio.Lock()

    transport = SlowCloseTransport(
        lambda request: httpx.Response(
            200,
            json={
                "message": {"content": "HONK!"},
                "done": True,
            },
        )
    )

    backend = OllamaBackend(
        "http://mock:8000",
        httpx.Timeout(10),
        gate,
    )

    clients = []

    def factory(**kwargs):
        client = REAL_CLIENT(
            transport=transport,
            **kwargs,
        )
        clients.append(client)
        return client

    task = None

    try:
        with patch(
            "backends.ollama.httpx.AsyncClient",
            side_effect=factory,
        ):
            task = asyncio.create_task(
                backend.chat({
                    "model": "test",
                    "stream": False,
                })
            )

            await asyncio.wait_for(
                transport.close_started.wait(),
                timeout=2,
            )

            assert gate.locked()

            task.cancel()
            await asyncio.sleep(0)

            transport.close_allowed.set()

            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(
                    task,
                    timeout=2,
                )

            assert transport.close_finished.is_set(), (
                "Background transport shutdown was interrupted"
            )

            assert not gate.locked()

    finally:
        transport.close_allowed.set()

        if task is not None:
            await asyncio.gather(
                task,
                return_exceptions=True,
            )

        for client in clients:
            await client.aclose()

        if not transport.close_finished.is_set():
            await transport.aclose()


@pytest.mark.asyncio
async def test_repeated_cancel_during_prestream_cleanup():
    gate = asyncio.Lock()
    request_started = asyncio.Event()

    async def handler(request):
        request_started.set()
        await asyncio.Event().wait()

    transport = SlowCloseTransport(handler)

    backend = OllamaBackend(
        "http://mock:8000",
        httpx.Timeout(10),
        gate,
    )

    clients = []

    def factory(**kwargs):
        client = REAL_CLIENT(
            transport=transport,
            **kwargs,
        )
        clients.append(client)
        return client

    task = None

    try:
        with patch(
            "backends.ollama.httpx.AsyncClient",
            side_effect=factory,
        ):
            task = asyncio.create_task(
                backend.forward(
                    "POST",
                    "api/chat",
                    b"{}",
                    {},
                    True,
                )
            )

            await asyncio.wait_for(
                request_started.wait(),
                timeout=2,
            )

            assert gate.locked()

            task.cancel()

            await asyncio.wait_for(
                transport.close_started.wait(),
                timeout=2,
            )

            task.cancel()
            await asyncio.sleep(0)

            task.cancel()
            await asyncio.sleep(0)

            assert gate.locked(), (
                "Inference gate released before cleanup completed"
            )

            transport.close_allowed.set()

            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(
                    task,
                    timeout=2,
                )

            assert transport.close_finished.is_set()
            assert all(c.is_closed for c in clients)
            assert not gate.locked()

    finally:
        transport.close_allowed.set()

        if task is not None:
            if not task.done():
                task.cancel()

            await asyncio.gather(
                task,
                return_exceptions=True,
            )

        for client in clients:
            await client.aclose()

        if not transport.close_finished.is_set():
            await transport.aclose()
