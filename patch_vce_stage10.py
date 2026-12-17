"""Integrate incremental VCE generation."""

from pathlib import Path

ep = Path("vce_engine.py")
ap = Path("vce_bridge.py")
rp = Path("vce_router.py")
bp = Path("hailo_bridge.py")
op = Path("vce_openai.py")

engine = ep.read_text()
adapter = ap.read_text()
router = rp.read_text()
bridge = bp.read_text()
openai = op.read_text()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(
            f"Missing or ambiguous anchor: {old[:120]!r}"
        )

    return text.replace(old, new, 1)


# ================================================
# Engine callbacks for incremental output.
# ================================================

engine = replace_once(
    engine,
    """    options=None,
):
""",
    """    options=None,
    emit=None,
    final_stream=None,
):
""",
)

engine = replace_once(
    engine,
    "    async def call(msgs, limit):\n",
    "    async def call(msgs, limit, final=False):\n",
)

engine = replace_once(
    engine,
    """        data = await backend_chat({
            "model": model,
            "messages": msgs,
            "stream": False,
            "options": dict(
                options or {},
                num_predict=limit,
            ),
        })
""",
    """        payload = {
            "model": model,
            "messages": msgs,
            "stream": False,
            "options": dict(
                options or {},
                num_predict=limit,
            ),
        }

        if final and final_stream is not None:
            data = await final_stream(payload)
        else:
            data = await backend_chat(payload)
""",
)


# Explicit map jobs can emit each validated
# fragment instead of waiting for the entire job.

engine = replace_once(
    engine,
    "            notes.append(text)\n",
    """            if mode == "map" and emit is not None:
                await emit(
                    ("\\\\n\\\\n" if notes else "") + text
                )

            notes.append(text)
""",
)


# Stream the final generation, not intermediate notes.

engine = replace_once(
    engine,
    """            notes = [
                await call(
                    final_prompt(notes),
                    b.reserve,
                )
            ]
""",
    """            if (
                mode == "retrieve"
                and emit is not None
            ):
                await emit(
                    f"Selective retrieval: "
                    f"{len(selected)}/{total} "
                    "source parts inspected; "
                    "not exhaustive.\\\\n\\\\n"
                )

            notes = [
                await call(
                    final_prompt(notes),
                    b.reserve,
                    final=True,
                )
            ]
""",
)


# ================================================
# Pass native streaming through the VCE adapter.
# ================================================

adapter = replace_once(
    adapter,
    """    output_margin=64,
):
    \"\"\"Return None for ordinary requests.
""",
    """    output_margin=64,
    backend_stream=None,
):
    \"\"\"Return None for ordinary requests.
""",
)

adapter = replace_once(
    adapter,
    """    return await _execute(
        request, backend_chat, args, stream
    )
""",
    """    return await _execute(
        request,
        backend_chat,
        args,
        stream,
        backend_stream=backend_stream,
    )
""",
)

adapter = replace_once(
    adapter,
    """async def _execute(
    request, backend_chat, args, stream
):
""",
    """async def _execute(
    request,
    backend_chat,
    args,
    stream,
    backend_stream=None,
):
""",
)

adapter = replace_once(
    adapter,
    """    async with _job:

        try:

            result = await _process(
""",
    """    if stream and backend_stream is not None:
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
""",
)


# ================================================
# Automatic VCE requests use the same stream.
# ================================================

router = replace_once(
    router,
    """    historical=False,
):
""",
    """    historical=False,
    backend_stream=None,
):
""",
)

router = replace_once(
    router,
    """        return await _execute(
            request,
            call_backend,
            args,
            stream,
        )
""",
    """        async def call_stream(call):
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
""",
)


# ================================================
# Reuse the Bridge's existing inference transport.
# ================================================

bridge = replace_once(
    bridge,
    """async def _route_chat(request: Request, payload: dict):
""",
    """async def _vce_stream_backend(payload):
    return await forward(
        "POST",
        "api/chat",
        json.dumps(payload).encode("utf-8"),
        {
            "content-type": "application/json",
            "accept-encoding": "identity",
        },
        locked=True,
    )


async def _route_chat(request: Request, payload: dict):
""",
)

bridge = replace_once(
    bridge,
    """        output_margin=OUTPUT_MARGIN_TOKENS,
    )
    if vce_response is not None:
""",
    """        output_margin=OUTPUT_MARGIN_TOKENS,
        backend_stream=_vce_stream_backend,
    )
    if vce_response is not None:
""",
)

bridge = replace_once(
    bridge,
    """            historical=historical,
        )
""",
    """            historical=historical,
            backend_stream=_vce_stream_backend,
        )
""",
)


# ================================================
# Preserve connection keepalive through the
# OpenAI SSE adapter without generating fake text.
# ================================================

openai = replace_once(
    openai,
    """                if delta:
                    yield chunk(delta)

                if data.get("done") is True:
""",
    """                if delta:
                    yield chunk(delta)
                elif data.get("done") is not True:
                    yield b": processing\\\\n\\\\n"

                if data.get("done") is True:
""",
)


# ================================================
# Syntax verification only.
# ================================================

changes = {
    ep: engine,
    ap: adapter,
    rp: router,
    bp: bridge,
    op: openai,
}

for path, source in changes.items():
    compile(source, str(path), "exec")

sp = Path("vce_stream.py")
compile(sp.read_text(), str(sp), "exec")

for path, source in changes.items():
    path.write_text(source)

print("Stage 10 incremental streaming applied.")
print("Python syntax verified.")
