"""Opt-in VCE adapter for Hailo Bridge /api/chat.

No independent server, archive, inference transport,
or backend inference gate.

Core adapted from Hailo Long-Context Hailo Lite
0.4.0 (MIT); see vce_core.py.
"""

import asyncio
import json
import re

from datetime import datetime, timezone

from fastapi.responses import (
    JSONResponse,
    StreamingResponse,
)

from backends.ollama import _await_cleanup

from vce_core import (
    Budget,
    VCEError,
    run,
    utf8,
)


# Job admission limit, NOT the backend inference gate.
# Ordinary inference can run between VCE calls.

_job = asyncio.Lock()

_PREFIX = re.compile(
    r"^/vce(?:\s|$)",
    re.I,
)

_COMMAND = re.compile(
    r"^/vce[ \t]+(map|reduce)[ \t]+"
    r"([^\r\n]+)\r?\n",
    re.I,
)

_ALLOWED_OPTIONS = {
    "temperature",
    "top_p",
    "top_k",
    "frequency_penalty",
    "presence_penalty",
    "seed",
}


def _parse(
    payload,
    physical_window,
    force_options,
    output_margin,
):
    ms = payload["messages"]

    if any(
        not isinstance(m, dict)
        for m in ms
    ):
        raise VCEError("Invalid message")

    if any(
        m.get("role") != "system"
        for m in ms[:-1]
    ):
        raise VCEError(
            "VCE stage 3 requires a new chat "
            "with one user message"
        )

    if any(
        not isinstance(m.get("content"), str)
        or set(m) - {"role", "content"}
        for m in ms
    ):
        raise VCEError(
            "VCE stage 3 supports plain text messages only"
        )

    if any(
        payload.get(k)
        for k in (
            "tools",
            "format",
            "think",
            "raw",
            "images",
            "tool_choice",
            "functions",
        )
    ):
        raise VCEError(
            "VCE stage 3 does not support tools, "
            "structured output, images or explicit thinking"
        )

    supported_fields = {
        "model",
        "messages",
        "stream",
        "options",
        "keep_alive",
        "tools",
        "format",
        "think",
        "raw",
        "images",
        "tool_choice",
        "functions",
    }

    if set(payload) - supported_fields:
        raise VCEError(
            "Unsupported VCE request field"
        )

    if payload.get("keep_alive") is not None:
        raise VCEError(
            "VCE stage 3 does not override backend keep_alive"
        )

    model = payload.get("model")

    if (
        not isinstance(model, str)
        or not model.strip()
        or utf8(model) > 256
    ):
        raise VCEError("Physical model ID required")

    stream = payload.get("stream", True)

    if type(stream) is not bool:
        raise VCEError("stream must be a boolean")

    text = ms[-1]["content"]
    cmd = _COMMAND.match(text)

    if cmd is None:
        raise VCEError(
            "Use /vce map TASK or /vce reduce TASK, "
            "newline, then source text"
        )

    task = cmd[2].strip().removesuffix(":").strip()
    source = text[cmd.end():]

    if (
        not task
        or utf8(task) > 512
        or not source.strip()
    ):
        raise VCEError(
            "A short task and nonempty source are required"
        )

    system = "\n\n".join(
        m["content"] for m in ms[:-1]
    )

    opts = payload.get("options")

    if opts is None:
        opts = {}

    if (
        not isinstance(opts, dict)
        or not isinstance(force_options, dict)
    ):
        raise VCEError("Invalid inference options")

    opts = {
        **opts,
        **force_options,
    }

    if (
        type(physical_window) is not int
        or not 512 <= physical_window <= 2048
    ):
        raise VCEError(
            "Invalid physical HEF context configuration"
        )

    num_ctx = opts.pop(
        "num_ctx",
        physical_window,
    )

    if (
        type(num_ctx) is not int
        or num_ctx != physical_window
    ):
        raise VCEError(
            "num_ctx must equal the physical HEF context, "
            "not virtual capacity"
        )

    requested = opts.pop("num_predict", 384)

    if type(requested) is not int:
        raise VCEError(
            "num_predict must be an integer"
        )

    if requested == -1:
        requested = 384

    if requested < 64:
        raise VCEError(
            "VCE requires at least 64 "
            "generation tokens per call"
        )

    if set(opts) - _ALLOWED_OPTIONS:
        raise VCEError(
            "Unsupported VCE inference options: "
            + ", ".join(
                sorted(set(opts) - _ALLOWED_OPTIONS)
            )
        )

    for k, value in opts.items():

        if k in ("top_k", "seed"):

            if (
                type(value) is not int
                or (k == "top_k" and value < 1)
            ):
                raise VCEError(f"Invalid {k}")

        else:

            lo, hi = {
                "temperature": (0, 2),
                "top_p": (0, 1),
                "frequency_penalty": (-2, 2),
                "presence_penalty": (-2, 2),
            }[k]

            if (
                type(value) not in (int, float)
                or not lo <= value <= hi
            ):
                raise VCEError(f"Invalid {k}")

    try:

        budget = Budget(
            window=physical_window,
            reserve=min(384, requested),
            margin=max(64, output_margin),
        )

    except (TypeError, ValueError) as exc:

        raise VCEError(
            "Invalid context budget"
        ) from exc

    from dataclasses import replace
    from vce_tokenizer import vce_counter

    budget = replace(
        budget,
        count_messages=vce_counter(model),
    )

    return stream, dict(
        model=model,
        source=source,
        task=task,
        system=system,
        budget=budget,
        merge=cmd[1].lower() == "reduce",
        options=opts,
    )


async def _process(
    request,
    backend_chat,
    args,
):
    # Both response modes buffer the result.
    # Watch for client disconnects before returning.
    #
    # Reuse existing Bridge cancellation protection.

    async def job():
        return await run(
            backend_chat,
            **args,
        )

    task = asyncio.create_task(job())

    try:

        while not task.done():
            args["guard"].check()

            if await request.is_disconnected():
                raise ConnectionAbortedError(
                    "Client disconnected"
                )

            await asyncio.wait(
                {task},
                timeout=0.25,
            )

        return task.result()

    finally:

        if not task.done():

            task.cancel()

            async def drain():
                await asyncio.gather(
                    task,
                    return_exceptions=True,
                )

            await _await_cleanup(
                asyncio.create_task(drain())
            )

        elif not task.cancelled():

            # Retrieve exceptions even if the
            # client disconnected simultaneously.

            task.exception()


def _reply(model, result, stream):

    obj = {
        "model": model,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "message": {
            "role": "assistant",
            "content": result["text"],
        },
        "done": True,
        "done_reason": "stop",
        "vce": {
            k: result[k]
            for k in (
                "parts",
                "calls",
                "merged",
            )
        },
    }

    obj["vce"].update({k: result[k] for k in (
        "processed_parts", "mode",
        "virtual_context_estimate", "source_bytes",
    )})
    if not stream:
        return JSONResponse(obj)

    # Ollama-compatible NDJSON.
    # Buffered for this development milestone.

    piece = dict(obj, done=False)

    piece.pop("done_reason")
    piece.pop("vce")

    end = dict(
        obj,
        message={
            "role": "assistant",
            "content": "",
        },
    )

    return StreamingResponse(
        iter((
            json.dumps(
                piece,
                ensure_ascii=False,
            ) + "\n",
            json.dumps(
                end,
                ensure_ascii=False,
            ) + "\n",
        )),
        media_type="application/x-ndjson",
    )


async def maybe_handle(
    request,
    payload,
    backend_chat,
    *,
    physical_window=2048,
    force_options=None,
    output_margin=64,
    backend_stream=None,
):
    """Return None for ordinary requests.

    Explicit VCE requests return an HTTP response
    and bypass the native context truncation path.
    """

    if not isinstance(payload, dict):
        return None

    ms = payload.get("messages")

    if (
        not isinstance(ms, list)
        or not ms
        or not isinstance(ms[-1], dict)
    ):
        return None

    last = ms[-1]
    text = last.get("content")

    if (
        last.get("role") != "user"
        or not isinstance(text, str)
        or not _PREFIX.match(text)
    ):
        return None

    try:

        stream, args = _parse(
            payload,
            physical_window,
            force_options
            if force_options is not None else {},
            output_margin,
        )

    except ResourceError as exc:
        return JSONResponse({"error": str(exc)}, status_code=exc.status)
    except (VCEError, UnicodeError) as exc:

        return JSONResponse(
            {"error": str(exc)},
            status_code=400,
        )

    return await _execute(
        request,
        backend_chat,
        args,
        stream,
        backend_stream=backend_stream,
    )


async def _execute(
    request,
    backend_chat,
    args,
    stream,
    backend_stream=None,
):
    """Shared VCE admission and cancellation handling."""

    if _job.locked():

        return JSONResponse(
            {
                "error":
                "Virtual context processor busy"
            },
            status_code=429,
        )

    if stream and backend_stream is not None:
        from vce_stream import streaming_response

        await _job.acquire()

        try:
            return streaming_response(
                run,
                backend_chat,
                backend_stream,
                args,
                _job,
            )
        except BaseException:
            _job.release()
            raise

    async with _job:

        try:

            result = await _process(
                request,
                backend_chat,
                args,
            )

        except ConnectionAbortedError:

            return JSONResponse(
                {"error": "Client disconnected"},
                status_code=499,
            )

        except TimeoutError:

            return JSONResponse(
                {
                    "error":
                    "VCE job timed out; no complete result"
                },
                status_code=504,
            )

        except ResourceError as exc:
            return JSONResponse({"error": str(exc)}, status_code=exc.status)
        except VCEError as exc:

            return JSONResponse(
                {"error": str(exc)},
                status_code=422,
            )

        except Exception as exc:

            return JSONResponse(
                {
                    "error":
                    "VCE inference failed: "
                    + type(exc).__name__
                },
                status_code=502,
            )

        return _reply(
            args["model"],
            result,
            stream,
        )


# Stage 4 orchestration overrides the Stage 3 engine.
# The original validation and API handling are retained.

from vce_engine import run

from vce_limits import (
    DEFAULT,
    MAX_CONTEXT,
    PROFILES,
    Guard,
    ResourceError,
)

_parse_stage3 = _parse

_PROFILE_COMMAND = re.compile(
    r"^/vce[ \t]+(map|reduce|retrieve)[ \t]+"
    r"(?:--ctx=([0-9]+[km])[ \t]+)?"
    r"([^\r\n]+)\r?\n",
    re.I,
)


def _parse(
    payload,
    physical_window,
    force_options,
    output_margin,
):

    original = payload["messages"][-1]["content"]

    match = _PROFILE_COMMAND.match(original)

    if (
        not match
        or match[3].lstrip().startswith("--ctx=")
    ):

        raise VCEError(
            "Use /vce map|reduce|retrieve "
            "[--ctx=64k] TASK, newline, source"
        )

    mode, label, task = match.groups()

    mode = mode.lower()

    profile = (
        DEFAULT
        if label is None
        else PROFILES.get(label.lower())
    )

    if profile is None or profile > MAX_CONTEXT:

        raise VCEError(
            "Unsupported or disabled virtual profile"
        )

    source = original[match.end():]

    if utf8(source) > profile * 4:

        raise VCEError(
            "Source exceeds virtual profile byte limit"
        )

    # Reuse the strict Stage 3 request validation.
    # Only the explicit VCE command prefix is normalized.

    ms = list(payload["messages"])

    ms[-1] = dict(
        ms[-1],
        content=(
            "/vce "
            + ("map" if mode == "map" else "reduce")
            + " "
            + task
            + "\n"
            + source
        ),
    )

    stream, args = _parse_stage3(
        dict(payload, messages=ms),
        physical_window,
        force_options,
        output_margin,
    )

    args.update(
        mode=mode,
        virtual_context=profile,
        guard=Guard(
            utf8(source)
            + utf8(args["task"])
            + utf8(args["system"])
        ),
    )

    return stream, args

