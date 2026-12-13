import asyncio
import logging
import httpx
from fastapi.responses import JSONResponse, StreamingResponse

class OllamaBackend:
    def __init__(self, upstream, timeout, gate):
        self.upstream = upstream
        self.timeout = timeout
        self.gate = gate

    async def forward(self, method: str, path: str, content: bytes | None, headers: dict, locked: bool):
        client = httpx.AsyncClient(timeout=self.timeout)
        if locked:
            await self.gate.acquire()
        try:
            req = client.build_request(method, f"{self.upstream}/{path}", content=content, headers=headers)
            upstream = await client.send(req, stream=True)
        except Exception as exc:
            if locked:
                self.gate.release()
            await client.aclose()
            logging.error("Upstream error: %s", exc)
            return JSONResponse({"error": f"hailo-ollama unreachable: {exc}"}, status_code=502)

        async def body():
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                await upstream.aclose()
                await client.aclose()
                if locked:
                    self.gate.release()

        return StreamingResponse(
            body(),
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type"),
        )

    async def chat(self, payload: dict):
        """Internal NPU call for consolidation. Serialized by the same gate as user requests."""
        async with self.gate:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                r = await client.post(f"{self.upstream}/api/chat", json=payload,
                                      headers={"accept-encoding": "identity"})
        if r.status_code != 200:
            logging.error("consolidation upstream error %d: %s", r.status_code, r.text[:200])
            return None
        try:
            return r.json()
        except Exception:
            return None
