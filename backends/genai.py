"""Native GenAI protocol translation for Hailo Bridge."""

import logging


logger = logging.getLogger(__name__)

MAX_CONTEXT_TOKENS = 2048


class GenAIProtocolError(ValueError):
    """Unsupported or invalid GenAI request."""


def translate_chat_request(payload: dict) -> dict:
    """Translate an Ollama chat request into a GenAI request."""

    if not isinstance(payload, dict):
        raise GenAIProtocolError("Expected a JSON object")

    model = payload.get("model")

    if not isinstance(model, str) or not model.strip():
        raise GenAIProtocolError("A model identifier is required")

    messages = payload.get("messages")

    if not isinstance(messages, list) or not messages:
        raise GenAIProtocolError("Messages must be a nonempty list")

    for field in ("tools", "format", "raw", "think"):
        if payload.get(field):
            raise GenAIProtocolError(
                f"Unsupported request feature: {field}"
            )

    translated_messages = []

    for message in messages:
        if not isinstance(message, dict):
            raise GenAIProtocolError("Invalid message")

        role = message.get("role")
        content = message.get("content")

        if role not in ("system", "user", "assistant"):
            raise GenAIProtocolError(
                f"Unsupported message role: {role}"
            )

        if not isinstance(content, str):
            raise GenAIProtocolError(
                "Only text message content is supported"
            )

        if message.get("images") or message.get("tool_calls"):
            raise GenAIProtocolError(
                "Images and tool calls are not yet supported"
            )

        translated_messages.append({
            "role": role,
            "content": content,
        })

    stream = payload.get("stream", True)

    if type(stream) is not bool:
        raise GenAIProtocolError("stream must be a boolean")

    options = payload.get("options")

    if options is None:
        options = {}

    if not isinstance(options, dict):
        raise GenAIProtocolError("options must be an object")

    result = {
        "model": model,
        "messages": translated_messages,
        "stream": stream,
        "preserve_context": False,
    }

    if "num_predict" in options:
        value = options["num_predict"]

        if type(value) is not int or value <= 0:
            raise GenAIProtocolError(
                "num_predict must be a positive integer"
            )

        result["max_tokens"] = min(
            value,
            MAX_CONTEXT_TOKENS,
        )

    ranges = {
        "temperature": (0.0, 2.0),
        "top_p": (0.0, 1.0),
        "frequency_penalty": (-2.0, 2.0),
    }

    for name, (minimum, maximum) in ranges.items():
        if name not in options:
            continue

        value = options[name]

        if (
            type(value) not in (int, float)
            or not minimum <= value <= maximum
        ):
            raise GenAIProtocolError(
                f"Invalid value for {name}"
            )

        result[name] = value

    if "top_k" in options:
        value = options["top_k"]

        if type(value) is not int or value < 1:
            raise GenAIProtocolError(
                "top_k must be a positive integer"
            )

        result["top_k"] = value

    if "seed" in options:
        value = options["seed"]

        if type(value) is not int:
            raise GenAIProtocolError(
                "seed must be an integer"
            )

        result["seed"] = value

    supported = {
        "num_predict",
        "temperature",
        "top_p",
        "frequency_penalty",
        "top_k",
        "seed",
    }

    unsupported = set(options) - supported

    if unsupported:
        logger.warning(
            "GenAI does not translate Ollama options: %s",
            ", ".join(sorted(unsupported)),
        )

    return result


import asyncio
import json
from datetime import datetime, timezone

import httpx
from fastapi.responses import JSONResponse

from backends.ollama import (
    _await_cleanup,
    _ManagedStream,
    _ManagedStreamingResponse,
)


class GenAIUpstreamError(RuntimeError):
    def __init__(self, message, status=502):
        super().__init__(message)
        self.status = status


def _timestamp(value=None):
    try:
        if value is not None:
            return datetime.fromtimestamp(
                value, timezone.utc
            ).isoformat()
    except (ValueError, TypeError, OverflowError, OSError):
        pass

    return datetime.now(timezone.utc).isoformat()


def _error_response(exc):
    if isinstance(exc, GenAIProtocolError):
        status = 400
    elif isinstance(exc, GenAIUpstreamError):
        status = exc.status
    elif isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
    else:
        status = 502

    return JSONResponse(
        {"error": str(exc)},
        status_code=status,
    )


def _ndjson(value):
    return (
        json.dumps(value, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def _ollama_message(model, content, done, kind="chat"):
    result = {
        "model": model,
        "created_at": _timestamp(),
        "done": done,
    }

    if kind == "generate":
        result["response"] = content
    else:
        result["message"] = {
            "role": "assistant",
            "content": content,
        }

    return result


async def _sse_events(response):
    lines = []

    async for line in response.aiter_lines():
        if not line:
            if lines:
                yield "\n".join(lines)
                lines.clear()
        elif line.startswith("data:"):
            lines.append(line[5:].lstrip(" "))


class GenAIBackend:
    """GenAI HTTP adapter, serialized by AutoBackend."""

    def __init__(self, upstream, timeout):
        self.upstream = upstream.rstrip("/")
        self.timeout = timeout

    def _client(self):
        return httpx.AsyncClient(
            timeout=self.timeout,
            headers={"accept-encoding": "identity"},
            follow_redirects=False,
        )

    async def _models(self, client):
        response = await client.get(
            f"{self.upstream}/v1/models"
        )
        response.raise_for_status()

        data = response.json()

        if (
            not isinstance(data, dict)
            or data.get("object") != "list"
            or not isinstance(data.get("data"), list)
        ):
            raise GenAIUpstreamError(
                "Invalid GenAI model inventory"
            )

        return [
            item for item in data["data"]
            if isinstance(item, dict)
            and isinstance(item.get("id"), str)
        ]

    async def _resolve_model(self, client, requested):
        models = await self._models(client)
        identifiers = {item["id"] for item in models}

        if requested in identifiers:
            return requested

        if requested.endswith(":latest"):
            candidate = requested.removesuffix(":latest")

            if candidate in identifiers:
                return candidate

        raise GenAIUpstreamError(
            f"GenAI model not available: {requested}",
            status=404,
        )

    def _model_card(self, item):
        return {
            "name": item["id"],
            "model": item["id"],
            "modified_at": _timestamp(item.get("created")),
            "size": 0,
            "digest": "",
            "details": {
                "format": "hef",
                "family": "",
                "families": [],
                "parameter_size": "",
                "quantization_level": "",
            },
        }

    async def _discovery(self, path, payload):
        if path == "api/version":
            return JSONResponse({"version": "0.6.0"})

        async with self._client() as client:
            models = await self._models(client)

        if path == "api/tags":
            return JSONResponse({
                "models": [
                    self._model_card(item)
                    for item in models
                ]
            })

        if path == "api/ps":
            return JSONResponse({
                "models": [
                    {
                        **self._model_card(item),
                        "size_vram": 0,
                        "context_length": MAX_CONTEXT_TOKENS,
                    }
                    for item in models
                    if item.get("active")
                ]
            })

        if path == "api/show":
            name = payload.get("model") or payload.get("name")

            if isinstance(name, str):
                name = name.removesuffix(":latest")

            for item in models:
                if item["id"] == name:
                    return JSONResponse({
                        "details": self._model_card(item)["details"],
                        "capabilities": ["completion"],
                        "model_info": {
                            "hailo.context_length": MAX_CONTEXT_TOKENS,
                        },
                        "parameters": "",
                        "template": "",
                    })

            return JSONResponse(
                {"error": f"Model not found: {name}"},
                status_code=404,
            )

        return JSONResponse(
            {"error": f"Unsupported GenAI endpoint: {path}"},
            status_code=404,
        )

    async def _complete(self, translated, kind):
        public_model = translated["model"]

        try:
            async with self._client() as client:
                resolved = await self._resolve_model(
                    client, public_model
                )

                request = dict(translated, model=resolved)

                response = await client.post(
                    f"{self.upstream}/v1/chat/completions",
                    json=request,
                )

                response.raise_for_status()
                data = response.json()

            if data.get("model") != resolved:
                raise GenAIUpstreamError(
                    "GenAI returned an unexpected model"
                )

            choice = data["choices"][0]
            content = choice["message"]["content"]
            reason = choice.get("finish_reason")

            if (
                not isinstance(content, str)
                or reason not in ("stop", "length")
            ):
                raise GenAIUpstreamError(
                    "Invalid GenAI completion"
                )

            result = _ollama_message(
                public_model,
                content,
                True,
                kind,
            )

            result["done_reason"] = reason

            usage = data.get("usage") or {}

            if "prompt_tokens" in usage:
                result["prompt_eval_count"] = usage["prompt_tokens"]

            if "completion_tokens" in usage:
                result["eval_count"] = usage["completion_tokens"]

            return JSONResponse(result)

        except Exception as exc:
            logger.warning("GenAI completion failed: %s", exc)
            return _error_response(exc)

    async def _stream(self, translated, kind):
        public_model = translated["model"]
        queue = asyncio.Queue()
        ready = asyncio.get_running_loop().create_future()

        async def pump():
            finish_reason = None
            received_done = False
            fault = None

            try:
                async with self._client() as client:
                    resolved = await self._resolve_model(
                        client, public_model
                    )

                    request = dict(translated, model=resolved)

                    async with client.stream(
                        "POST",
                        f"{self.upstream}/v1/chat/completions",
                        json=request,
                    ) as response:

                        response.raise_for_status()

                        if "text/event-stream" not in response.headers.get(
                            "content-type", ""
                        ):
                            raise GenAIUpstreamError(
                                "Expected GenAI SSE response"
                            )

                        ready.set_result(None)

                        async for event in _sse_events(response):
                            if fault is not None:
                                continue

                            try:
                                if event == "[DONE]":
                                    received_done = True
                                    continue

                                chunk = json.loads(event)

                                if "error" in chunk:
                                    raise GenAIUpstreamError(
                                        str(chunk["error"])
                                    )

                                if chunk.get("model") != resolved:
                                    raise GenAIUpstreamError(
                                        "Unexpected GenAI model"
                                    )

                                choice = chunk["choices"][0]
                                delta = choice.get("delta") or {}
                                content = delta.get("content")

                                if content is not None:
                                    if not isinstance(content, str):
                                        raise GenAIUpstreamError(
                                            "Invalid stream content"
                                        )

                                    if content:
                                        queue.put_nowait(_ndjson(
                                            _ollama_message(
                                                public_model,
                                                content,
                                                False,
                                                kind,
                                            )
                                        ))

                                reason = choice.get("finish_reason")

                                if reason is not None:
                                    if reason not in ("stop", "length"):
                                        raise GenAIUpstreamError(
                                            "Unsupported finish reason"
                                        )

                                    finish_reason = reason

                            except Exception as exc:
                                fault = str(exc)

                if fault is not None:
                    raise GenAIUpstreamError(fault)

                if not received_done or finish_reason is None:
                    raise GenAIUpstreamError(
                        "GenAI stream ended without successful completion"
                    )

                final = _ollama_message(
                    public_model, "", True, kind
                )
                final["done_reason"] = finish_reason

                queue.put_nowait(_ndjson(final))

            except Exception as exc:
                logger.warning("GenAI streaming failed: %s", exc)

                if not ready.done():
                    ready.set_result(_error_response(exc))
                else:
                    queue.put_nowait(_ndjson({
                        "error": str(exc)
                    }))

            finally:
                if not ready.done():
                    ready.set_result(JSONResponse(
                        {"error": "GenAI stream interrupted"},
                        status_code=502,
                    ))

                queue.put_nowait(None)

        producer = asyncio.create_task(pump())
        handed_off = False

        async def consume():
            while True:
                chunk = await queue.get()

                if chunk is None:
                    return

                yield chunk

        async def cleanup():
            # Allow upstream inference to finish even if
            # the downstream client has disconnected.
            await _await_cleanup(producer)

        try:
            error = await asyncio.shield(ready)

            if error is not None:
                return error

            result = _ManagedStreamingResponse(
                _ManagedStream(consume(), cleanup),
                media_type="application/x-ndjson",
            )

            handed_off = True
            return result

        finally:
            if not handed_off:
                await _await_cleanup(producer)

    async def forward(
        self, method, path, content, headers, locked
    ):
        path = path.split("?", 1)[0].strip("/")
        method = method.upper()

        try:
            try:
                payload = json.loads(content) if content else {}
            except ValueError:
                raise GenAIProtocolError("Invalid request JSON")

            if not isinstance(payload, dict):
                raise GenAIProtocolError("Expected a JSON object")

            if (
                method == "GET"
                and path in ("api/tags", "api/version", "api/ps")
            ) or (
                method == "POST" and path == "api/show"
            ):
                return await self._discovery(path, payload)

            if method != "POST" or path not in (
                "api/chat", "api/generate"
            ):
                return JSONResponse(
                    {"error": f"Unsupported GenAI endpoint: {path}"},
                    status_code=404,
                )

            kind = "chat"

            if path == "api/generate":
                kind = "generate"

                for field in (
                    "raw", "template", "context",
                    "suffix", "images"
                ):
                    if payload.get(field):
                        raise GenAIProtocolError(
                            f"Unsupported generation feature: {field}"
                        )

                prompt = payload.get("prompt")

                if not isinstance(prompt, str) or not prompt:
                    raise GenAIProtocolError(
                        "A text prompt is required"
                    )

                messages = []

                if payload.get("system"):
                    messages.append({
                        "role": "system",
                        "content": payload["system"],
                    })

                messages.append({
                    "role": "user",
                    "content": prompt,
                })

                payload = dict(payload, messages=messages)

            translated = translate_chat_request(payload)

            if translated["stream"]:
                return await self._stream(translated, kind)

            task = asyncio.create_task(
                self._complete(translated, kind)
            )

            await _await_cleanup(task)
            return task.result()

        except Exception as exc:
            return _error_response(exc)

    async def chat(self, payload):
        request = dict(payload, stream=False)

        response = await self.forward(
            "POST",
            "api/chat",
            json.dumps(request).encode(),
            {"content-type": "application/json"},
            True,
        )

        if response.status_code != 200:
            logger.warning(
                "GenAI consolidation failed: HTTP %s",
                response.status_code,
            )
            return None

        return json.loads(response.body)
