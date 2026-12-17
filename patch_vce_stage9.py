"""Connect OpenAI chat completions to the shared VCE router."""

from pathlib import Path

path = Path("hailo_bridge.py")
bridge = path.read_text()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(
            f"Missing or ambiguous anchor: {old[:100]!r}"
        )

    return text.replace(old, new, 1)


# Separate HTTP decoding from the shared routing logic.

start = bridge.index('@app.post("/api/chat")')

end = bridge.index(
    '@app.api_route("/{path:path}"',
    start,
)

handler = bridge[start:end]

handler = replace_once(
    handler,
    "    from vce_core import VCEError\n",
    """    return await _route_chat(request, payload)


async def _route_chat(request: Request, payload: dict):
    from vce_limits import ResourceError
    from vce_core import VCEError
""",
)


# Avoid reexecuting historical /save and /forget commands
# during subsequent assistant/tool continuations.

handler = replace_once(
    handler,
    '    last_user = next((m for m in reversed(turns) if m.get("role") == "user"), None)\n',
    """    last_user = (
        turns[-1]
        if turns and turns[-1].get("role") == "user"
        else None
    )
""",
)


# Register OpenAI route before the catch-all.

handler += '''
@app.post("/v1/chat/completions")
async def openai_chat(request: Request):
    from vce_limits import (
        read_chat_payload,
        ResourceError,
    )

    from vce_openai import (
        ProtocolError,
        request_to_ollama,
        response_to_openai,
        error,
    )

    try:
        original = await read_chat_payload(request)
        payload = request_to_ollama(original)

    except ResourceError as exc:
        return error(exc, exc.status)

    except ProtocolError as exc:
        return error(exc, 400)

    except Exception:
        return error("Invalid request JSON", 400)

    response = await _route_chat(request, payload)

    return await response_to_openai(
        response, original
    )


'''

bridge = (
    bridge[:start]
    + handler
    + bridge[end:]
)

compile(bridge, str(path), "exec")

adapter = Path("vce_openai.py")

compile(
    adapter.read_text(),
    str(adapter),
    "exec",
)

path.write_text(bridge)

print("Stage 9 OpenAI integration applied.")
print("Python syntax verified.")
