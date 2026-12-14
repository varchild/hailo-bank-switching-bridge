import asyncio
from contextlib import asynccontextmanager
from unittest.mock import patch

import httpx
import pytest

from backends.ollama import OllamaBackend


REAL_CLIENT = httpx.AsyncClient


class TrackedStream(httpx.AsyncByteStream):
    def __init__(self):
        self.close_started = asyncio.Event()
        self.close_allowed = asyncio.Event()
        self.closed = False
        self.close_allowed.set()

    async def __aiter__(self):
        yield b"HONK!"

    async def aclose(self):
        self.close_started.set()
        await self.close_allowed.wait()
        self.closed = True


class Harness:
    def __init__(self):
        self.gate = asyncio.Lock()
        self.stream = TrackedStream()
        self.background_started = asyncio.Event()
        self.background_allowed = asyncio.Event()
        self.background_allowed.set()
        self.foreground_started = asyncio.Event()
        self.calls = []
        self.tasks = []
        self.responses = []
        self.clients = []

        self.backend = OllamaBackend(
            "http://mock:8000",
            httpx.Timeout(10),
            self.gate,
        )

    async def handler(self, request):
        if request.url.path == "/api/tags":
            self.calls.append("discovery")
            return httpx.Response(
                200,
                stream=TrackedStream(),
            )

        assert self.gate.locked()

        import json
        payload = json.loads(request.content)

        if payload.get("stream") is True:
            self.calls.append("foreground")
            self.foreground_started.set()

            return httpx.Response(
                200,
                stream=self.stream,
            )

        self.calls.append("background")
        self.background_started.set()

        await self.background_allowed.wait()

        return httpx.Response(
            200,
            json={
                "message": {"content": "HONK!"},
                "done": True,
            },
        )

    def factory(self, **kwargs):
        client = REAL_CLIENT(
            transport=httpx.MockTransport(self.handler),
            **kwargs,
        )
        self.clients.append(client)
        return client

    async def foreground(self):
        response = await self.backend.forward(
            "POST",
            "api/chat",
            b"{\"stream\":true}",
            {},
            True,
        )
        self.responses.append(response)
        return response

    async def background(self):
        return await self.backend.chat({
            "model": "test",
            "stream": False,
        })

    def spawn(self, coroutine):
        task = asyncio.create_task(coroutine)
        self.tasks.append(task)
        return task

    async def cleanup(self):
        self.stream.close_allowed.set()
        self.background_allowed.set()

        for response in self.responses:
            await response.body_iterator.aclose()

        for task in self.tasks:
            if not task.done():
                task.cancel()

        await asyncio.gather(
            *self.tasks,
            return_exceptions=True,
        )

        for response in self.responses:
            await response.body_iterator.aclose()

        for client in self.clients:
            await client.aclose()


@asynccontextmanager
async def setup():
    harness = Harness()

    with patch(
        "backends.ollama.httpx.AsyncClient",
        side_effect=harness.factory,
    ):
        try:
            yield harness
        finally:
            await harness.cleanup()


@pytest.mark.asyncio
async def test_foreground_blocks_background():
    async with setup() as h:
        response = await h.foreground()

        assert h.gate.locked()
        assert await anext(response.body_iterator) == b"HONK!"

        background = h.spawn(h.background())

        await asyncio.sleep(0)

        assert not background.done()
        assert not h.background_started.is_set()

        await response.body_iterator.aclose()

        result = await asyncio.wait_for(
            background,
            timeout=2,
        )

        assert result["message"]["content"] == "HONK!"
        assert h.calls == ["foreground", "background"]
        assert not h.gate.locked()


@pytest.mark.asyncio
async def test_background_blocks_foreground():
    async with setup() as h:
        h.background_allowed.clear()

        background = h.spawn(h.background())

        await asyncio.wait_for(
            h.background_started.wait(),
            timeout=2,
        )

        foreground = h.spawn(h.foreground())

        await asyncio.sleep(0)

        assert h.gate.locked()
        assert not foreground.done()
        assert not h.foreground_started.is_set()

        h.background_allowed.set()

        await asyncio.wait_for(background, timeout=2)

        response = await asyncio.wait_for(
            foreground,
            timeout=2,
        )

        assert h.calls == ["background", "foreground"]

        await response.body_iterator.aclose()

        assert not h.gate.locked()


@pytest.mark.asyncio
async def test_cancel_waiting_background():
    async with setup() as h:
        response = await h.foreground()

        background = h.spawn(h.background())

        await asyncio.sleep(0)

        assert not h.background_started.is_set()

        background.cancel()

        with pytest.raises(asyncio.CancelledError):
            await background

        assert h.gate.locked()
        assert not h.stream.closed
        assert h.calls == ["foreground"]

        await response.body_iterator.aclose()

        assert not h.gate.locked()

        result = await asyncio.wait_for(
            h.background(),
            timeout=2,
        )

        assert result["message"]["content"] == "HONK!"


@pytest.mark.asyncio
async def test_cancel_waiting_foreground():
    async with setup() as h:
        h.background_allowed.clear()

        background = h.spawn(h.background())

        await asyncio.wait_for(
            h.background_started.wait(),
            timeout=2,
        )

        foreground = h.spawn(h.foreground())

        await asyncio.sleep(0)

        assert not h.foreground_started.is_set()

        foreground.cancel()

        with pytest.raises(asyncio.CancelledError):
            await foreground

        assert h.gate.locked()
        assert not background.done()
        assert h.calls == ["background"]

        h.background_allowed.set()

        await asyncio.wait_for(background, timeout=2)

        assert not h.gate.locked()

        response = await asyncio.wait_for(
            h.foreground(),
            timeout=2,
        )

        await response.body_iterator.aclose()

        assert not h.gate.locked()


@pytest.mark.asyncio
async def test_cleanup_retains_inference_gate():
    async with setup() as h:
        h.stream.close_allowed.clear()

        response = await h.foreground()

        closing = h.spawn(
            response.body_iterator.aclose()
        )

        await asyncio.wait_for(
            h.stream.close_started.wait(),
            timeout=2,
        )

        assert h.gate.locked()
        assert not h.stream.closed

        background = h.spawn(h.background())

        await asyncio.sleep(0)

        assert not h.background_started.is_set()
        assert not background.done()

        closing.cancel()

        await asyncio.sleep(0)

        assert h.gate.locked()
        assert not closing.done()
        assert not h.background_started.is_set()

        h.stream.close_allowed.set()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(closing, timeout=2)

        result = await asyncio.wait_for(
            background,
            timeout=2,
        )

        assert h.stream.closed
        assert result["message"]["content"] == "HONK!"
        assert h.calls == ["foreground", "background"]
        assert not h.gate.locked()


@pytest.mark.asyncio
async def test_discovery_bypasses_inference_gate():
    async with setup() as h:
        foreground = await h.foreground()

        assert h.gate.locked()

        discovery = await asyncio.wait_for(
            h.backend.forward(
                "GET",
                "api/tags",
                None,
                {},
                False,
            ),
            timeout=2,
        )

        h.responses.append(discovery)

        await discovery.body_iterator.aclose()

        assert h.gate.locked()
        assert not h.stream.closed
        assert h.calls == ["foreground", "discovery"]

        await foreground.body_iterator.aclose()

        assert not h.gate.locked()
        assert h.stream.closed
