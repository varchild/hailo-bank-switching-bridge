import asyncio
import logging
import httpx
import anyio
from fastapi.responses import JSONResponse, StreamingResponse

async def _await_cleanup(task):
    # Protect cleanup against AnyIO cancellation scopes
    # and repeated ordinary asyncio cancellation.
    cancelled = None

    with anyio.CancelScope(shield=True):
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError as exc:
                cancelled = exc
            except Exception:
                # Retrieve the cleanup exception below so that
                # an earlier cancellation retains precedence.
                break

        try:
            task.result()
        except Exception:
            if cancelled is None:
                raise
            logging.exception("Cleanup failed during cancellation")

    if cancelled is not None:
        raise cancelled


class _ManagedStream:
    """Async iterator with shared protected resource cleanup."""

    def __init__(self, iterator, cleanup):
        self._iterator = iterator
        self._cleanup = cleanup
        self._closed = False
        self._close_task = None

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._closed:
            raise StopAsyncIteration

        try:
            return await anext(self._iterator)
        except BaseException:
            await self.aclose()
            raise

    async def _finish_close(self):
        try:
            close = getattr(self._iterator, "aclose", None)
            if close is not None:
                await close()
        finally:
            await self._cleanup()

    async def aclose(self):
        if self._close_task is None:
            self._closed = True
            self._close_task = asyncio.create_task(
                self._finish_close()
            )

        await _await_cleanup(self._close_task)


class _ManagedStreamingResponse(StreamingResponse):
    """Streaming response with explicit iterator lifecycle cleanup."""

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.body_iterator.aclose()


class OllamaBackend:
    def __init__(self, upstream, timeout, gate):
        self.upstream = upstream
        self.timeout = timeout
        self.gate = gate

    async def forward(self, method: str, path: str, content: bytes | None, headers: dict, locked: bool):
        client = None
        upstream = None
        owns_gate = False
        handed_off = False

        async def cleanup():
            nonlocal owns_gate

            try:
                if upstream is not None:
                    try:
                        await upstream.aclose()
                    except Exception:
                        logging.exception("Upstream response cleanup failed")
            finally:
                try:
                    if client is not None:
                        try:
                            await client.aclose()
                        except Exception:
                            logging.exception("HTTP client cleanup failed")
                finally:
                    if owns_gate:
                        self.gate.release()
                        owns_gate = False

        try:
            if locked:
                await self.gate.acquire()
                owns_gate = True

            client = httpx.AsyncClient(timeout=self.timeout)

            req = client.build_request(
                method,
                f"{self.upstream}/{path}",
                content=content,
                headers=headers,
            )

            upstream = await client.send(req, stream=True)

            response = _ManagedStreamingResponse(
                _ManagedStream(upstream.aiter_raw(), cleanup),
                status_code=upstream.status_code,
                media_type=upstream.headers.get("content-type"),
            )

            handed_off = True
            return response

        except asyncio.CancelledError:
            raise

        except Exception as exc:
            logging.error("Upstream error: %s", exc)
            return JSONResponse(
                {"error": f"hailo-ollama unreachable: {exc}"},
                status_code=502,
            )

        finally:
            if not handed_off:
                cleanup_task = asyncio.create_task(cleanup())
                await _await_cleanup(cleanup_task)

    async def chat(self, payload: dict):
        """Internal NPU call for consolidation. Serialized by the same gate as user requests."""
        async with self.gate:
            client = httpx.AsyncClient(timeout=self.timeout)
            cancelled = False

            try:
                r = await client.post(
                    f"{self.upstream}/api/chat",
                    json=payload,
                    headers={"accept-encoding": "identity"},
                )
            except asyncio.CancelledError:
                cancelled = True
                raise
            finally:
                cleanup_task = asyncio.create_task(client.aclose())

                try:
                    await _await_cleanup(cleanup_task)
                except Exception:
                    if not cancelled:
                        raise
                    logging.exception(
                        "Consolidation cleanup failed during cancellation"
                    )
        if r.status_code != 200:
            logging.error("consolidation upstream error %d: %s", r.status_code, r.text[:200])
            return None
        try:
            return r.json()
        except Exception:
            return None
