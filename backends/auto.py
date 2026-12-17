"""Automatic detection of the active Hailo inference service."""

import asyncio
import logging

import httpx


logger = logging.getLogger(__name__)


class BackendDetectionError(RuntimeError):
    """No unambiguous inference backend is available."""


async def _probe(client, url, backend, timeout):
    """Identify an inference service without generating tokens."""

    try:
        async with asyncio.timeout(timeout):
            response = await client.get(url)

        if not response.is_success:
            return False

        data = response.json()

        if not isinstance(data, dict):
            return False

        if backend == "ollama":
            return isinstance(data.get("models"), list)

        if backend == "genai":
            return (
                data.get("object") == "list"
                and isinstance(data.get("data"), list)
            )

        return False

    except (httpx.HTTPError, TimeoutError, ValueError):
        logger.debug(
            "Backend probe unsuccessful: %s",
            backend,
        )
        return False


async def detect_backend(
    ollama_upstream: str,
    genai_upstream: str,
    *,
    timeout: float = 1.0,
) -> str:
    """Return the sole available backend or raise a detection error."""

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(timeout),
        follow_redirects=False,
    ) as client:

        ollama, genai = await asyncio.gather(
            _probe(
                client,
                f"{ollama_upstream.rstrip('/')}/api/tags",
                "ollama",
                timeout,
            ),
            _probe(
                client,
                f"{genai_upstream.rstrip('/')}/v1/models",
                "genai",
                timeout,
            ),
        )

    if ollama and genai:
        raise BackendDetectionError(
            "Both inference services are available"
        )

    if ollama:
        return "ollama"

    if genai:
        return "genai"

    raise BackendDetectionError(
        "Neither inference service is available"
    )


from fastapi.responses import JSONResponse, StreamingResponse

from backends.ollama import OllamaBackend, _ManagedStream
from backends.genai import GenAIBackend


class AutoBackend:
    """Select the active inference service automatically."""

    def __init__(
        self,
        ollama_upstream,
        genai_upstream,
        timeout,
        gate,
        mode="auto",
        probe_timeout=1.0,
    ):
        if mode not in ("auto", "ollama", "genai"):
            raise ValueError(f"Invalid backend mode: {mode}")

        self.ollama_upstream = ollama_upstream
        self.genai_upstream = genai_upstream
        self.probe_timeout = probe_timeout
        self.gate = gate
        self.mode = mode
        self.active = None

        # AutoBackend owns the shared inference gate.
        # Ollama's internal lock remains independent.
        self.backends = {
            "ollama": OllamaBackend(
                ollama_upstream,
                timeout,
                asyncio.Lock(),
            ),
            "genai": GenAIBackend(
                genai_upstream,
                timeout,
            ),
        }

    async def _select(self):
        if self.mode == "auto":
            try:
                selected = await detect_backend(
                    self.ollama_upstream,
                    self.genai_upstream,
                    timeout=self.probe_timeout,
                )
            except BackendDetectionError:
                self.active = None
                raise
        else:
            selected = self.mode

        if selected != self.active:
            logger.info(
                "Active inference backend: %s -> %s",
                self.active,
                selected,
            )
            self.active = selected

        return self.backends[selected]

    async def forward(
        self, method, path, content, headers, locked
    ):
        owns_gate = False

        # Serialize inference and potentially state-changing
        # operations. Discovery requests can remain unlocked.
        requires_gate = locked or (
            method.upper() not in ("GET", "HEAD")
            and path.split("?", 1)[0].strip("/") != "api/show"
        )

        try:
            if requires_gate:
                await self.gate.acquire()
                owns_gate = True

            selected = await self._select()

            response = await selected.forward(
                method,
                path,
                content,
                headers,
                locked=False,
            )

            if owns_gate and isinstance(
                response, StreamingResponse
            ):
                async def release_gate():
                    self.gate.release()

                response.body_iterator = _ManagedStream(
                    response.body_iterator,
                    release_gate,
                )

                owns_gate = False

            return response

        except BackendDetectionError as exc:
            return JSONResponse(
                {"error": str(exc)},
                status_code=503,
            )

        finally:
            if owns_gate:
                self.gate.release()

    async def chat(self, payload):
        async with self.gate:
            try:
                selected = await self._select()
            except BackendDetectionError as exc:
                logger.warning(
                    "Consolidation deferred: %s", exc
                )
                return None

            return await selected.chat(payload)
