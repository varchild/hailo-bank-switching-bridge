"""OpenAI protocol adapter for Hailo Bridge v7.0."""

import asyncio
import json
import time
import uuid

from fastapi.responses import JSONResponse

from backends.ollama import (
    _ManagedStream,
    _ManagedStreamingResponse,
    _await_cleanup,
)

MAX_RESPONSE_BYTES = 16 * 1024 * 1024

SUPPORTED = {
    "model", "messages", "stream",
    "stream_options", "temperature",
    "top_p", "top_k", "seed", "stop",
    "max_tokens", "max_completion_tokens",
    "frequency_penalty", "presence_penalty",
    "tools", "tool_choice", "parallel_tool_calls",
    "response_format", "n", "user",
}


class ProtocolError(ValueError):
    pass


def error(message, status=400):
    return JSONResponse({
        "error": {
            "message": str(message),
            "type": (
                "invalid_request_error"
                if status < 500 else "server_error"
            ),
            "param": None,
            "code": None,
        }
    }, status_code=status)


def request_to_ollama(body):
    unknown = set(body) - SUPPORTED

    if unknown:
        raise ProtocolError(
            "Unsupported request fields: "
            + ", ".join(sorted(unknown))
        )

    model = body.get("model")
    messages = body.get("messages")
    stream = body.get("stream", False)

    if not isinstance(model, str) or not model.strip():
        raise ProtocolError("Model is required")

    if not isinstance(messages, list) or not messages:
        raise ProtocolError("Messages are required")

    if type(stream) is not bool:
        raise ProtocolError("Invalid stream setting")

    if body.get("n", 1) != 1:
        raise ProtocolError("Only n=1 is supported")

    tools = body.get("tools") or []

    if not isinstance(tools, list):
        raise ProtocolError("Invalid tool definitions")

    if any(
        not isinstance(t, dict)
        or t.get("type") != "function"
        or not isinstance(t.get("function"), dict)
        for t in tools
    ):
        raise ProtocolError("Only function tools are supported")

    choice = body.get("tool_choice")

    if choice not in (None, "auto"):
        if not (choice == "none" and not tools):
            raise ProtocolError(
                "Forced tool selection is unsupported"
            )

    if tools and body.get("parallel_tool_calls") is False:
        raise ProtocolError(
            "Strict single-tool enforcement is unsupported"
        )

    if body.get("response_format") not in (
        None, {"type": "text"}
    ):
        raise ProtocolError(
            "Only text response format is supported"
        )

    stream_options = body.get("stream_options") or {}

    if (
        not isinstance(stream_options, dict)
        or set(stream_options) - {"include_usage"}
        or type(
            stream_options.get("include_usage", False)
        ) is not bool
    ):
        raise ProtocolError("Invalid stream_options")

    converted = []
    call_names = {}

    for original in messages:
        if not isinstance(original, dict):
            raise ProtocolError("Invalid message")

        role = original.get("role")

        if role not in (
            "system", "developer", "user",
            "assistant", "tool",
        ):
            raise ProtocolError(
                f"Unsupported role: {role}"
            )

        if set(original) - {
            "role", "content", "name",
            "tool_calls", "tool_call_id",
        }:
            raise ProtocolError(
                "Unsupported message fields"
            )

        content = original.get("content")

        if content is None and role == "assistant":
            content = ""

        if isinstance(content, list):
            if not all(
                isinstance(p, dict)
                and p.get("type") == "text"
                and isinstance(p.get("text"), str)
                for p in content
            ):
                raise ProtocolError(
                    "Only text content is supported"
                )

            content = "\n".join(
                p["text"] for p in content
            )

        if not isinstance(content, str):
            raise ProtocolError("Invalid text content")

        message = {
            "role": (
                "system" if role == "developer" else role
            ),
            "content": content,
        }

        if "name" in original:
            message["name"] = original["name"]

        calls = original.get("tool_calls")

        if calls:
            if role != "assistant" or not isinstance(calls, list):
                raise ProtocolError("Invalid tool calls")

            message["tool_calls"] = []

            for call in calls:
                if not isinstance(call, dict):
                    raise ProtocolError("Invalid tool call")

                function = call.get("function")

                if (
                    call.get("type", "function") != "function"
                    or not isinstance(function, dict)
                ):
                    raise ProtocolError("Invalid function call")

                call_id = call.get("id")
                name = function.get("name")
                arguments = function.get("arguments")

                if (
                    not isinstance(call_id, str)
                    or not call_id
                    or not isinstance(name, str)
                    or not name
                ):
                    raise ProtocolError("Invalid tool identity")

                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except ValueError as exc:
                        raise ProtocolError(
                            "Invalid tool arguments JSON"
                        ) from exc

                if not isinstance(arguments, dict):
                    raise ProtocolError(
                        "Tool arguments must be objects"
                    )

                call_names[call_id] = name

                message["tool_calls"].append({
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": arguments,
                    },
                })

        if role == "tool":
            call_id = original.get("tool_call_id")

            if call_id not in call_names:
                raise ProtocolError(
                    "Unmatched tool_call_id"
                )

            message["tool_call_id"] = call_id
            message["tool_name"] = call_names[call_id]

        converted.append(message)

    options = {}

    for key in (
        "temperature", "top_p", "top_k",
        "seed", "stop", "frequency_penalty",
        "presence_penalty",
    ):
        if body.get(key) is not None:
            options[key] = body[key]

    if isinstance(options.get("stop"), str):
        options["stop"] = [options["stop"]]

    if (
        body.get("max_tokens") is not None
        and body.get("max_completion_tokens") is not None
    ):
        raise ProtocolError(
            "Specify only one output-token limit"
        )

    requested = body.get(
        "max_completion_tokens",
        body.get("max_tokens"),
    )

    if requested is not None:
        if type(requested) is not int or requested <= 0:
            raise ProtocolError("Invalid output-token limit")

        options["num_predict"] = requested

    result = {
        "model": model,
        "messages": converted,
        "stream": stream,
        "options": options,
    }

    if tools:
        result["tools"] = tools

    return result


def convert_calls(calls, start=0, streaming=False):
    converted = []

    for index, call in enumerate(calls, start):
        function = call.get("function") or {}
        name = function.get("name")
        arguments = function.get("arguments")

        if not isinstance(name, str) or not name:
            raise ProtocolError("Invalid upstream tool name")

        if isinstance(arguments, str):
            arguments = json.loads(arguments)

        if not isinstance(arguments, dict):
            raise ProtocolError(
                "Incomplete upstream tool arguments"
            )

        item = {
            "id": (
                call.get("id")
                or "call_" + uuid.uuid4().hex
            ),
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(
                    arguments,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            },
        }

        if streaming:
            item["index"] = index

        converted.append(item)

    return converted


def usage(data):
    prompt = data.get("prompt_eval_count")
    completion = data.get("eval_count")

    if (
        type(prompt) is int and prompt >= 0
        and type(completion) is int and completion >= 0
    ):
        return {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }

    # Do not invent usage for VCE or command responses.
    return None


def finish_reason(data, has_tools=False):
    reason = data.get("done_reason")

    if reason in ("length", "max_tokens"):
        return "length"

    return "tool_calls" if has_tools else "stop"


def response_headers(response):
    return {
        k: v for k, v in response.headers.items()
        if k.lower().startswith("x-hailo-")
    }


async def close_source(response):
    iterator = getattr(response, "body_iterator", None)
    close = getattr(iterator, "aclose", None)

    if close is not None:
        await close()


async def read_source(response):
    body = getattr(response, "body", None)

    if body is not None:
        if len(body) > MAX_RESPONSE_BYTES:
            raise ProtocolError("Response exceeds size limit")
        return json.loads(body)

    buf = bytearray()

    try:
        async for chunk in response.body_iterator:
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8")

            if len(buf) + len(chunk) > MAX_RESPONSE_BYTES:
                raise ProtocolError(
                    "Response exceeds size limit"
                )

            buf.extend(chunk)

        return json.loads(buf)

    finally:
        await _await_cleanup(
            asyncio.create_task(close_source(response))
        )


async def source_records(response):
    buf = bytearray()

    async for chunk in response.body_iterator:
        if isinstance(chunk, str):
            chunk = chunk.encode("utf-8")

        if len(buf) + len(chunk) > MAX_RESPONSE_BYTES:
            raise ProtocolError(
                "Upstream record exceeds size limit"
            )

        buf.extend(chunk)

        while True:
            end = buf.find(b"\n")

            if end < 0:
                break

            line = bytes(buf[:end]).strip()
            del buf[:end + 1]

            if line:
                yield json.loads(line)

    if buf.strip():
        yield json.loads(buf)


def sse(data):
    return (
        "data: "
        + json.dumps(data, ensure_ascii=False)
        + "\n\n"
    ).encode("utf-8")


async def response_to_openai(response, body):
    model = body["model"]
    stream = body.get("stream", False)

    base = {
        "id": "chatcmpl-" + uuid.uuid4().hex,
        "created": int(time.time()),
        "model": model,
    }

    headers = response_headers(response)

    if response.status_code >= 400:
        try:
            data = await read_source(response)
            message = data.get(
                "error", "Upstream request failed"
            )
        except Exception:
            message = "Upstream request failed"

        return error(message, response.status_code)

    if not stream:
        try:
            data = await read_source(response)

            if data.get("error"):
                return error(data["error"], 502)

            if data.get("done") is not True:
                raise ProtocolError(
                    "Upstream completion is incomplete"
                )

            original = data["message"]
            calls = convert_calls(
                original.get("tool_calls") or []
            )

            message = {
                "role": "assistant",
                "content": (
                    original.get("content")
                    or (None if calls else "")
                ),
            }

            if calls:
                message["tool_calls"] = calls

            if original.get("thinking"):
                message["reasoning_content"] = (
                    original["thinking"]
                )

            result = {
                **base,
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason(
                        data, bool(calls)
                    ),
                }],
            }

            counts = usage(data)

            if counts is not None:
                result["usage"] = counts

            return JSONResponse(
                result, headers=headers
            )

        except Exception:
            return error(
                "Invalid upstream completion", 502
            )

    include_usage = (
        body.get("stream_options") or {}
    ).get("include_usage", False)

    async def generate():
        total_calls = 0

        def chunk(delta, reason=None):
            result = {
                **base,
                "object": "chat.completion.chunk",
                "choices": [{
                    "index": 0,
                    "delta": delta,
                    "finish_reason": reason,
                }],
            }

            if include_usage:
                result["usage"] = None

            return sse(result)

        try:
            yield chunk({"role": "assistant"})

            if not hasattr(response, "body_iterator"):
                raise ProtocolError(
                    "Expected upstream streaming response"
                )

            async for data in source_records(response):
                if data.get("error"):
                    raise ProtocolError(
                        str(data["error"])
                    )

                message = data.get("message") or {}
                delta = {}

                if message.get("content"):
                    delta["content"] = message["content"]

                if message.get("thinking"):
                    delta["reasoning_content"] = (
                        message["thinking"]
                    )

                calls = message.get("tool_calls") or []

                if calls:
                    delta["tool_calls"] = convert_calls(
                        calls,
                        start=total_calls,
                        streaming=True,
                    )

                    total_calls += len(calls)

                if delta:
                    yield chunk(delta)
                elif data.get("done") is not True:
                    yield b": processing\\n\\n"

                if data.get("done") is True:
                    yield chunk(
                        {},
                        finish_reason(
                            data, total_calls > 0
                        ),
                    )

                    counts = usage(data)

                    if include_usage and counts is not None:
                        yield sse({
                            **base,
                            "object": "chat.completion.chunk",
                            "choices": [],
                            "usage": counts,
                        })

                    yield b"data: [DONE]\n\n"
                    return

            raise ProtocolError(
                "Upstream stream ended before completion"
            )

        except asyncio.CancelledError:
            raise

        except Exception:
            yield sse({
                "error": {
                    "message": "Upstream stream incomplete",
                    "type": "server_error",
                    "code": None,
                }
            })

    async def cleanup():
        await close_source(response)

    return _ManagedStreamingResponse(
        _ManagedStream(generate(), cleanup),
        media_type="text/event-stream",
        headers={
            **headers,
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
