"""Final integration corrections for v7.0 release candidate."""

from pathlib import Path

ep = Path("vce_engine.py")
op = Path("vce_openai.py")
sp = Path("vce_stream.py")
tp = Path("vce_tokenizer.py")

engine = ep.read_text()
openai = op.read_text()
stream = sp.read_text()
tokenizer = tp.read_text()


def replace_once(text, old, new):
    count = text.count(old)

    if count != 1:
        raise RuntimeError(
            f"Expected one anchor, found {count}: "
            f"{old[:100]!r}"
        )

    return text.replace(old, new, 1)


def normalize_escape(text, old, new):
    if old in text:
        return replace_once(text, old, new)

    if new in text:
        return text

    raise RuntimeError(
        f"Missing newline anchor: {old!r}"
    )


# ================================================
# Correct incremental output separators.
# ================================================

engine = normalize_escape(
    engine,
    r'("\\n\\n" if notes else "")',
    r'("\n\n" if notes else "")',
)

engine = normalize_escape(
    engine,
    r'"not exhaustive.\\n\\n"',
    r'"not exhaustive.\n\n"',
)

openai = normalize_escape(
    openai,
    r'b": processing\\n\\n"',
    r'b": processing\n\n"',
)


# ================================================
# Report RAM pressure through the streaming
# protocol instead of abruptly terminating HTTP.
# ================================================

stream = replace_once(
    stream,
    """            except TimeoutError:
                guard.check()

                heartbeat = message_record(model)
""",
    """            except TimeoutError:
                try:
                    guard.check()
                except ResourceError as exc:
                    yield encode_record({
                        "error": str(exc),
                    })
                    return

                heartbeat = message_record(model)
""",
)


# ================================================
# Conservative fallback accounting.
#
# Native HEF tokenization remains preferred.
# Without it, charge serialized UTF-8 bytes
# plus additional estimated template overhead.
# ================================================

if tokenizer.count(
    "    divisor = max(1, min(2, ratio))"
) != 2:
    raise RuntimeError(
        "Unexpected tokenizer fallback implementation"
    )

tokenizer = tokenizer.replace(
    "    divisor = max(1, min(2, ratio))",
    "    divisor = 1",
)

tokenizer = replace_once(
    tokenizer,
    """    total = 16 + sum(
""",
    """    template_overhead = (
        192 if payload.get("tools") else 64
    )

    total = template_overhead + sum(
""",
)

tokenizer = replace_once(
    tokenizer,
    """        return sum(
            utf8(m["content"])
            + utf8(m["role"])
            + 8
            for m in messages
        )
""",
    """        return fallback_prompt(
            messages,
            {"model": model},
            ratio=1,
        )
""",
)


# ================================================
# Verify Python syntax before writing changes.
# ================================================

changes = {
    ep: engine,
    op: openai,
    sp: stream,
    tp: tokenizer,
}

for path, source in changes.items():
    compile(source, str(path), "exec")

for path, source in changes.items():
    path.write_text(source)

print("Stage 11 integration corrections applied.")
print("Python syntax verified.")
