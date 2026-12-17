"""Hailo Bridge v7.0 - incremental VCE streaming.

Intermediate inference stays private.
Final generation streams through the existing backend.
"""

import asyncio
import json
import logging

from datetime import datetime, timezone

from backends.ollama import (
    _ManagedStream,
    _ManagedStreamingResponse,
    _await_cleanup,
)

from vce_core import VCEError, utf8
from vce_limits import ResourceError
from vce_openai import source_records, close_source

logger = logging.getLogger(__name__)

QUEUE_SIZE = 16
KEEPALIVE_SECONDS = 10
MAX_GENERATION_BYTES = 8192


def encode_record(record):
    return (
        json.dumps(
            record,
            ensure_ascii=False,
            separators=(",", ":"),
        ) + "\n"
    ).encode("utf-8")


def message_record(model, text="", done=False):
    return {
        "model": model,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "message": {
            "role": "assistant",
            "content": text,
        },
        "done": done,
    }


async def stream_generation(
    backend_stream,
    payload,
    emit,
    guard,
):
    """Stream one physical inference and validate completion."""

    response = None
    fragments = []
    size = 0

    try:
        guard.check()

        response = await backend_stream(
            dict(payload, stream=True)
        )

        if response.status_code >= 400:
            raise VCEError(
                f"Streaming backend returned "
                f"HTTP {response.status_code}"
            )

        if not hasattr(response, "body_iterator"):
            raise VCEError(
                "Backend did not return a stream"
            )

        async for data in source_records(response):
            guard.check()

            if not isinstance(data, dict):
                raise VCEError(
                    "Invalid streaming record"
                )

            if data.get("error"):
                raise VCEError(str(data["error"]))

            message = data.get("message") or {}

            if not isinstance(message, dict):
                raise VCEError(
                    "Invalid streaming message"
                )

            if message.get("tool_calls"):
                raise VCEError(
                    "Unexpected tool call in VCE generation"
                )

            text = message.get("content", "")

            if not isinstance(text, str):
                raise VCEError(
                    "Invalid streaming content"
                )

            if text:
                size += utf8(text)

                if size > MAX_GENERATION_BYTES:
                    raise VCEError(
                        "Generation exceeds output limit"
                    )

                fragments.append(text)

                await emit(text)

            if data.get("done") is True:
                result = dict(data)

                result["message"] = {
                    "role": "assistant",
                    "content": "".join(fragments),
                }

                return result

        raise VCEError(
            "Backend stream ended without completion"
        )

    finally:
        if response is not None:
            await _await_cleanup(
                asyncio.create_task(
                    close_source(response)
                )
            )


def streaming_response(
    engine,
    backend_chat,
    backend_stream,
    args,
    job_lock,
):
    """Create a managed response owning one VCE admission slot.

    The caller has already acquired job_lock.
    Cleanup releases it even if streaming never begins.
    """

    model = args["model"]
    guard = args["guard"]

    queue = asyncio.Queue(maxsize=QUEUE_SIZE)

    worker = None
    released = False

    async def emit(text):
        guard.check()

        if text:
            await queue.put(
                message_record(model, text)
            )

    async def final_call(payload):
        return await stream_generation(
            backend_stream,
            payload,
            emit,
            guard,
        )

    async def process():
        try:
            result = await engine(
                backend_chat,
                **args,
                emit=emit,
                final_stream=final_call,
            )

            end = message_record(
                model,
                done=True,
            )

            end["done_reason"] = "stop"

            end["vce"] = {
                k: v
                for k, v in result.items()
                if k != "text"
            }

            await queue.put(end)

        except asyncio.CancelledError:
            raise

        except TimeoutError:
            await queue.put({
                "error": (
                    "Virtual context job timed out; "
                    "answer may be incomplete"
                ),
            })

        except (ResourceError, VCEError) as exc:
            await queue.put({
                "error": str(exc),
            })

        except Exception as exc:
            logger.exception(
                "VCE streaming job failed"
            )

            await queue.put({
                "error": (
                    "Virtual context generation failed: "
                    + type(exc).__name__
                ),
            })

    async def records():
        nonlocal worker

        worker = asyncio.create_task(process())

        # Empty content starts the response without
        # exposing intermediate inference as answer text.

        initial = message_record(model)

        initial["vce"] = {
            "phase": "processing"
        }

        yield encode_record(initial)

        while True:
            if worker.done() and queue.empty():
                worker.result()
                return

            try:
                record = await asyncio.wait_for(
                    queue.get(),
                    timeout=KEEPALIVE_SECONDS,
                )

            except TimeoutError:
                try:
                    guard.check()
                except ResourceError as exc:
                    yield encode_record({
                        "error": str(exc),
                    })
                    return

                heartbeat = message_record(model)

                heartbeat["vce"] = {
                    "phase": "processing"
                }

                yield encode_record(heartbeat)
                continue

            yield encode_record(record)

            if (
                record.get("done") is True
                or record.get("error")
            ):
                return

    async def cleanup():
        nonlocal released

        try:
            if worker is not None:
                if not worker.done():
                    worker.cancel()

                await asyncio.gather(
                    worker,
                    return_exceptions=True,
                )

        finally:
            if not released:
                released = True
                job_lock.release()

    return _ManagedStreamingResponse(
        _ManagedStream(
            records(),
            cleanup,
        ),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Hailo-VCE-Streaming": "incremental",
        },
    )
