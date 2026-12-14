import asyncio
import json
import httpx
import pytest
from unittest.mock import patch
from backends.ollama import OllamaBackend

REAL_CLIENT = httpx.AsyncClient

@pytest.mark.asyncio
async def test_consolidation():
    gate = asyncio.Lock()
    backend = OllamaBackend("http://mock:8000", httpx.Timeout(10), gate)
    def handler(request):
        assert request.url.path == "/api/chat"
        assert gate.locked()
        assert json.loads(request.content)["model"] == "test"
        return httpx.Response(200, json={"message":{"role":"assistant","content":"HONK!"},"done":True})
    transport = httpx.MockTransport(handler)
    with patch("backends.ollama.httpx.AsyncClient", side_effect=lambda **kw: REAL_CLIENT(transport=transport, **kw)):
        result = await backend.chat({"model":"test","messages":[],"stream":False})
    assert result["message"]["content"] == "HONK!"
    assert not gate.locked()

@pytest.mark.asyncio
async def test_streaming():
    gate = asyncio.Lock()
    backend = OllamaBackend("http://mock:8000", httpx.Timeout(10), gate)
    data = b"{\"message\":{\"content\":\"HONK!\"},\"done\":false}\n{\"done\":true}\n"
    class MockStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield data
    def handler(request):
        assert gate.locked()
        return httpx.Response(200, stream=MockStream(), headers={"content-type":"application/x-ndjson"})
    transport = httpx.MockTransport(handler)
    with patch("backends.ollama.httpx.AsyncClient", side_effect=lambda **kw: REAL_CLIENT(transport=transport, **kw)):
        response = await backend.forward("POST","api/chat",b"{}",{},True)
        assert response.status_code == 200
        assert gate.locked()
        result = b"".join([chunk async for chunk in response.body_iterator])
    assert result == data
    assert not gate.locked()

@pytest.mark.asyncio
async def test_connection_failure():
    gate = asyncio.Lock()
    backend = OllamaBackend("http://mock:8000", httpx.Timeout(10), gate)
    def handler(request):
        raise httpx.ConnectError("Simulated connection failure", request=request)
    transport = httpx.MockTransport(handler)
    with patch("backends.ollama.httpx.AsyncClient", side_effect=lambda **kw: REAL_CLIENT(transport=transport, **kw)):
        response = await backend.forward("POST","api/chat",b"{}",{},True)
    assert response.status_code == 502
    assert not gate.locked()

@pytest.mark.asyncio
async def test_consolidation_failure():
    gate = asyncio.Lock()
    backend = OllamaBackend("http://mock:8000", httpx.Timeout(10), gate)
    transport = httpx.MockTransport(lambda request: httpx.Response(503,json={"error":"Unavailable"}))
    with patch("backends.ollama.httpx.AsyncClient", side_effect=lambda **kw: REAL_CLIENT(transport=transport, **kw)):
        result = await backend.chat({"model":"test","messages":[],"stream":False})
    assert result is None
    assert not gate.locked()

@pytest.mark.asyncio
async def test_discovery():
    gate = asyncio.Lock()
    backend = OllamaBackend("http://mock:8000", httpx.Timeout(10), gate)
    data = b"{\"models\":[{\"name\":\"qwen2.5:1.5b\"}]}"
    class MockStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield data
    def handler(request):
        assert request.url.path == "/api/tags"
        assert not gate.locked()
        return httpx.Response(200,stream=MockStream(),headers={"content-type":"application/json"})
    transport = httpx.MockTransport(handler)
    with patch("backends.ollama.httpx.AsyncClient", side_effect=lambda **kw: REAL_CLIENT(transport=transport, **kw)):
        response = await backend.forward("GET","api/tags",None,{},False)
        result = b"".join([chunk async for chunk in response.body_iterator])
    assert json.loads(result)["models"][0]["name"] == "qwen2.5:1.5b"
    assert not gate.locked()

@pytest.mark.asyncio
async def test_serialization():
    gate = asyncio.Lock()
    backend = OllamaBackend("http://mock:8000", httpx.Timeout(10), gate)
    active = 0
    peak = 0
    async def handler(request):
        nonlocal active, peak
        assert gate.locked()
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.05)
        active -= 1
        return httpx.Response(200,json={"message":{"content":"HONK!"},"done":True})
    transport = httpx.MockTransport(handler)
    with patch("backends.ollama.httpx.AsyncClient", side_effect=lambda **kw: REAL_CLIENT(transport=transport, **kw)):
        results = await asyncio.wait_for(asyncio.gather(backend.chat({"model":"test","stream":False}),backend.chat({"model":"test","stream":False})),timeout=5)
    assert len(results) == 2
    assert peak == 1
    assert not gate.locked()

@pytest.mark.asyncio
async def test_consolidation_cancellation():
    gate = asyncio.Lock()
    started = asyncio.Event()
    backend = OllamaBackend("http://mock:8000", httpx.Timeout(10), gate)
    async def handler(request):
        started.set()
        await asyncio.sleep(60)
        return httpx.Response(200,json={})
    transport = httpx.MockTransport(handler)
    with patch("backends.ollama.httpx.AsyncClient", side_effect=lambda **kw: REAL_CLIENT(transport=transport, **kw)):
        task = asyncio.create_task(backend.chat({"model":"test","stream":False}))
        await asyncio.wait_for(started.wait(),timeout=2)
        assert gate.locked()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not gate.locked()
