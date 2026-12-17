"""Integrate extracted HEF-native tokenizers."""

from pathlib import Path

bp = Path("hailo_bridge.py")
rp = Path("vce_router.py")
ap = Path("vce_bridge.py")

bridge = bp.read_text()
router = rp.read_text()
adapter = ap.read_text()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(
            f"Missing or ambiguous anchor: {old[:100]!r}"
        )

    return text.replace(old, new, 1)


# Native context accounting.

router = replace_once(
    router,
    "from vce_core import VCEError, utf8\n",
    """from vce_core import VCEError, utf8
from vce_tokenizer import (
    count_prompt,
    fallback_message,
)
""",
)

start = router.index("def message_cost(")
end = router.index("def boundaries(", start)

router = (
    router[:start]
    + """def message_cost(message, ratio):
    return fallback_message(message, ratio)


def context_cost(messages, payload, ratio):
    return count_prompt(
        messages, payload, ratio
    )[0]


"""
    + router[end:]
)


# Count complete conversations, including templates
# and tool schemas, rather than isolated messages.

start = router.index("def native_suffix(")
end = router.index(
    "def validate_tool_exchange(", start
)

router = (
    router[:start]
    + """def native_suffix(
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


"""
    + router[end:]
)


# Apply the same tokenizer to map/reduce planning.

adapter = replace_once(
    adapter,
    """    return stream, dict(
        model=model,
""",
    """    from dataclasses import replace
    from vce_tokenizer import vce_counter

    budget = replace(
        budget,
        count_messages=vce_counter(model),
    )

    return stream, dict(
        model=model,
""",
)


# Preload tokenizer assets through the CPU worker.

bridge = replace_once(
    bridge,
    """    structured = structured_request(payload)

""",
    """    from vce_tokenizer import warm, count_prompt
    from vce_limits import cpu

    await cpu(warm, payload.get("model"))

    structured = structured_request(payload)

""",
)


# Final physical-prompt accounting.

bridge = replace_once(
    bridge,
    """    est_prompt = context_cost(
        native, payload, ratio
    )
""",
    """    est_prompt, accounting_mode = count_prompt(
        native, payload, ratio
    )
""",
)


# Response diagnostics.

bridge = replace_once(
    bridge,
    '    resp.headers["X-Hailo-Context-Omitted"] = str(omitted)\n',
    """    resp.headers["X-Hailo-Prompt-Estimate"] = str(est_prompt)
    resp.headers["X-Hailo-Token-Accounting"] = accounting_mode
    resp.headers["X-Hailo-Context-Omitted"] = str(omitted)
""",
)


# Syntax verification only.

compile(bridge, str(bp), "exec")
compile(router, str(rp), "exec")
compile(adapter, str(ap), "exec")

tp = Path("vce_tokenizer.py")
compile(tp.read_text(), str(tp), "exec")

bp.write_text(bridge)
rp.write_text(router)
ap.write_text(adapter)

print("Stage 8 HEF tokenizer integration applied.")
print("Python syntax verified.")
