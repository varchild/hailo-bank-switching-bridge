"""Hailo Bridge v7.0 - automatic and tool-aware context routing."""

import json
import logging
import re

from fastapi.responses import JSONResponse

from vce_core import VCEError, utf8
from vce_tokenizer import (
    count_prompt,
    fallback_message,
)
from vce_limits import (
    DEFAULT,
    MAX_CONTEXT,
    PROFILES,
    Guard,
    ResourceError,
    cpu,
    retrieve,
)

logger = logging.getLogger(__name__)

STANDARD_FIELDS = {
    "model", "messages", "stream",
    "options", "keep_alive",
}


def error(message, status=422):
    return JSONResponse(
        {"error": str(message)},
        status_code=status,
    )


def plain_message(message):
    return (
        message.get("role") in {
            "system", "user", "assistant"
        }
        and isinstance(message.get("content"), str)
        and not set(message) - {"role", "content"}
    )


def structured_request(payload):
    if any(
        v for k, v in payload.items()
        if k not in STANDARD_FIELDS
    ):
        return True

    return not all(
        plain_message(m)
        for m in payload["messages"]
    )


def encoded(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def message_cost(message, ratio):
    return fallback_message(message, ratio)


def context_cost(messages, payload, ratio):
    return count_prompt(
        messages, payload, ratio
    )[0]


def boundaries(turns):
    """Only evict complete user-led exchanges."""

    starts = [0]

    starts.extend(
        i for i, m in enumerate(turns)
        if i and m.get("role") == "user"
    )

    return starts


def native_suffix(
    systems, turns, payload, limit, ratio
):
    if not turns:
        return 0, False

    starts = boundaries(turns)
    kept_start = len(turns)

    for start in reversed(starts):
        cost = context_cost(
            systems + turns[start:],
            payload,
            ratio,
        )

        if cost > limit:
            break

        kept_start = start

    if kept_start == len(turns):
        return starts[-1], False

    return kept_start, True


def validate_tool_exchange(turns):
    """Check tool associations before compacting an exchange."""

    pending = []
    known_ids = set()

    for message in turns:
        role = message.get("role")

        if role == "tool":
            if not pending:
                raise VCEError(
                    "Tool result without preceding tool call"
                )

            result_id = message.get("tool_call_id")

            if result_id is not None and known_ids:
                if result_id not in pending:
                    raise VCEError(
                        "Unmatched or duplicate tool result"
                    )

                pending.remove(result_id)
            else:
                pending.pop(0)

            continue

        if pending:
            raise VCEError(
                "Incomplete tool exchange"
            )

        calls = message.get("tool_calls")

        if calls:
            if (
                role != "assistant"
                or not isinstance(calls, list)
                or not all(
                    isinstance(c, dict) for c in calls
                )
            ):
                raise VCEError(
                    "Invalid tool-call structure"
                )

            pending = [
                c.get("id") for c in calls
            ]

            known_ids = {
                i for i in pending
                if isinstance(i, str)
            }

    if pending:
        raise VCEError(
            "Incomplete final tool exchange"
        )


def tool_query(turns):
    """Use the current task and tool arguments for retrieval."""

    parts = []

    for message in turns:
        if message.get("role") == "user":
            content = message.get("content")

            if isinstance(content, str):
                parts.append(content[:2048])

        if message.get("tool_calls"):
            parts.append(
                encoded(message["tool_calls"])[:2048]
            )

    return "\n".join(parts)[-4096:]


def excerpt_message(
    original, query, allowance, ratio, guard
):
    """Select verbatim source fragments, never invent facts."""

    content = original["content"]

    if message_cost(original, ratio) <= allowance:
        return dict(original), False

    chunks = [
        content[i:i + 256]
        for i in range(0, len(content), 256)
    ]

    guard.check()

    selected = retrieve(chunks, query, guard)

    if not selected:
        selected = list(
            dict.fromkeys([0, len(chunks) - 1])
        )

    prefix = (
        "[PARTIAL TOOL RESULT; "
        f"original {len(content)} chars; "
        "selected excerpts only]\n"
    )

    pieces = []

    def candidate(parts):
        return dict(
            original,
            content=prefix + "\n".join(parts),
        )

    for index in selected:
        guard.check()

        label = f"[offset {index * 256}] "
        piece = label + chunks[index]

        trial = candidate(pieces + [piece])

        if message_cost(trial, ratio) <= allowance:
            pieces.append(piece)
            continue

        # Retain a smaller exact excerpt if a complete
        # fragment cannot fit the remaining allowance.
        lo, hi = 0, len(chunks[index])

        while lo < hi:
            mid = (lo + hi + 1) // 2

            trial = candidate(
                pieces
                + [label + chunks[index][:mid]]
            )

            if message_cost(trial, ratio) <= allowance:
                lo = mid
            else:
                hi = mid - 1

        if lo:
            pieces.append(
                label + chunks[index][:lo]
            )

    if not pieces:
        raise VCEError(
            "Insufficient context for tool-result evidence"
        )

    return candidate(pieces), True


def compact_tools(
    systems, turns, payload, limit, ratio, guard
):
    """Preserve active calls and compact only their results."""

    validate_tool_exchange(turns)

    result = [dict(m) for m in turns]

    indices = [
        i for i, m in enumerate(result)
        if m.get("role") == "tool"
        and isinstance(m.get("content"), str)
        and m["content"]
    ]

    if not indices:
        raise VCEError(
            "Active structured exchange exceeds context; "
            "no text tool results can be compacted"
        )

    originals = {
        i: result[i] for i in indices
    }

    # Reserve the structural cost of every tool result.
    for i in indices:
        result[i] = dict(
            result[i],
            content="",
        )

    base = context_cost(
        systems + result, payload, ratio
    )

    remaining = limit - base

    if remaining <= 0:
        raise VCEError(
            "System instructions, task, tool definitions "
            "and call arguments exceed physical context"
        )

    query = tool_query(turns)
    compacted = 0

    for position, index in enumerate(indices):
        guard.check()

        old_cost = message_cost(
            result[index], ratio
        )

        left = len(indices) - position

        allowance = old_cost + remaining // left

        message, changed = excerpt_message(
            originals[index],
            query,
            allowance,
            ratio,
            guard,
        )

        new_cost = message_cost(message, ratio)

        remaining -= new_cost - old_cost
        result[index] = message
        compacted += int(changed)

    if context_cost(
        systems + result, payload, ratio
    ) > limit:
        raise VCEError(
            "Compacted tool exchange exceeds budget"
        )

    return result, compacted


async def prepare_native(
    systems, turns, payload, limit, ratio
):
    """Return native messages, omitted count and excerpt count."""

    start, fits = native_suffix(
        systems, turns, payload, limit, ratio
    )

    if fits:
        selected = turns[start:]

        if any(
            m.get("role") == "tool"
            or m.get("tool_calls")
            for m in selected
        ):
            validate_tool_exchange(selected)

        return systems + selected, start, 0

    active = turns[start:]

    if not structured_request(payload):
        raise VCEError(
            "Plain-text request requires automatic VCE"
        )

    from vce_bridge import _job

    if _job.locked():
        raise ResourceError(
            "Virtual context processor busy", 429
        )

    async with _job:
        guard = Guard(
            utf8(encoded(systems + active))
        )

        kept, compacted = await cpu(
            compact_tools,
            systems,
            active,
            payload,
            limit,
            ratio,
            guard,
        )

    return systems + kept, start, compacted


def oversized_history(
    systems, turns, payload, limit, ratio
):
    """Detect an earlier document too large for native recall."""

    if len(turns) < 2:
        return False

    available = limit - context_cost(
        systems, payload, ratio
    )

    return any(
        m.get("role") == "user"
        and message_cost(m, ratio) > available
        for m in turns[:-1]
    )


def select_profile(size):
    for profile in sorted(
        set(PROFILES.values())
        | {DEFAULT, MAX_CONTEXT}
    ):
        if (
            DEFAULT <= profile <= MAX_CONTEXT
            and size <= profile * 4
        ):
            return profile

    raise VCEError(
        "Request exceeds maximum virtual context capacity"
    )


def task_hint(text):
    clean = " ".join(text.split())
    data = clean.encode("utf-8")

    if len(data) <= 320:
        return "Answer the final user request: " + clean

    return (
        "Fulfil the final USER request using the source. "
        "Request begins: "
        + data[:125].decode("utf-8", "ignore")
        + " | Request ends: "
        + data[-125:].decode("utf-8", "ignore")
    )


async def automatic(
    request,
    payload,
    systems,
    turns,
    backend_chat,
    *,
    physical_window,
    force_options,
    output_margin,
    historical=False,
    backend_stream=None,
):
    """Execute extended plain-text inference transparently."""

    from vce_bridge import (
        _parse_stage3,
        _execute,
        _job,
    )

    if _job.locked():
        return error(
            "Virtual context processor busy", 429
        )

    if (
        not turns
        or turns[-1].get("role") != "user"
        or structured_request(payload)
    ):
        return error(
            "Automatic text VCE requires a final user message"
        )

    try:
        system = "\n\n".join(
            m["content"] for m in systems
        )

        task = task_hint(turns[-1]["content"])

        size = sum(
            utf8(m["content"])
            + utf8(m["role"]) + 12
            for m in turns
        )

        profile = select_profile(size)

        guard = Guard(
            size + utf8(system) + utf8(task)
        )

        source = "\n".join(
            "--- " + m["role"].upper() + " ---\n"
            + m["content"]
            for m in turns
        )

        options = payload.get("options") or {}

        if not isinstance(options, dict):
            raise VCEError(
                "Invalid inference options"
            )

        options = {
            **options,
            **force_options,
        }

        options["num_ctx"] = physical_window

        if options.get("num_predict") in (None, 0):
            options["num_predict"] = -1

        synthetic = {
            "model": payload.get("model"),
            "stream": payload.get("stream", True),
            "options": options,
            "messages": [
                {
                    "role": "system",
                    "content": system,
                },
                {
                    "role": "user",
                    "content": (
                        "/vce reduce " + task
                        + "\n" + source
                    ),
                },
            ],
        }

        stream, args = _parse_stage3(
            synthetic,
            physical_window,
            {},
            output_margin,
        )

        # Exhaustive processing for large new documents.
        # Selective retrieval for ordinary follow-ups.
        exhaustive = bool(re.search(
            r"\b(all|every|entire|complete|"
            r"exhaustive|comprehensive)\b",
            turns[-1]["content"],
            re.I,
        ))

        mode = (
            "retrieve"
            if historical and not exhaustive
            else "reduce"
        )

        args.update(
            mode=mode,
            virtual_context=profile,
            guard=guard,
        )

        async def call_backend(call):
            if payload.get("keep_alive") is not None:
                call = dict(
                    call,
                    keep_alive=payload["keep_alive"],
                )

            return await backend_chat(call)

        logger.info(
            "auto VCE mode=%s profile=%d source=%d bytes",
            mode, profile, utf8(source),
        )

        async def call_stream(call):
            if payload.get("keep_alive") is not None:
                call = dict(
                    call,
                    keep_alive=payload["keep_alive"],
                )

            return await backend_stream(call)

        return await _execute(
            request,
            call_backend,
            args,
            stream,
            backend_stream=(
                call_stream
                if backend_stream is not None
                else None
            ),
        )

    except ResourceError as exc:
        return error(exc, exc.status)

    except (VCEError, UnicodeError) as exc:
        return error(exc)
