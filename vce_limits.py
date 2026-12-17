"""VCE Stage 4: resource management and selective retrieval."""

import asyncio
import json
import os
import re
import sqlite3

MIB = 1024 * 1024

PROFILES = {
    f"{n}k": n * 1024
    for n in (4, 8, 16, 32, 64, 128, 256, 512)
}

PROFILES["1m"] = 1048576


def setting(name, default, low, high):
    value = int(os.environ.get(name, default))

    if not low <= value <= high:
        raise ValueError(f"Invalid {name}: {value}")

    return value


DEFAULT = setting(
    "VCE_DEFAULT_CONTEXT_TOKENS",
    65536, 4096, 1048576,
)

MAX_CONTEXT = setting(
    "VCE_MAX_CONTEXT_TOKENS",
    1048576, DEFAULT, 1048576,
)

RAM = setting(
    "VCE_MAX_RAM_MB",
    128, 32, 512,
) * MIB

RESERVE = setting(
    "VCE_OS_RESERVE_MB",
    2048, 1024, 4096,
) * MIB

STOP = setting(
    "VCE_STOP_AVAILABLE_MB",
    1536, 512, 4096,
) * MIB

RESUME = setting(
    "VCE_RESUME_AVAILABLE_MB",
    2560, 1024, 6144,
) * MIB

CALLS = setting(
    "VCE_MAX_CALLS",
    768, 16, 4096,
)

TIMEOUT = setting(
    "VCE_JOB_TIMEOUT_S",
    7200, 60, 14400,
)

TOP_K = setting(
    "VCE_RETRIEVAL_PARTS",
    8, 2, 24,
)

WIRE_LIMIT = 8 * MIB
OUTPUT_LIMIT = 4 * MIB

if (
    not STOP < RESERVE < RESUME
    or DEFAULT not in PROFILES.values()
    or MAX_CONTEXT not in PROFILES.values()
):
    raise ValueError(
        "Invalid VCE RAM thresholds or context profiles"
    )


class ResourceError(RuntimeError):

    def __init__(self, message, status=503):
        super().__init__(message)
        self.status = status


def proc_bytes(path, field):

    try:

        with open(path, encoding="ascii") as f:

            for line in f:

                if line.startswith(field + ":"):

                    return int(line.split()[1]) * 1024

    except (OSError, ValueError, IndexError):

        pass

    raise ResourceError(
        f"Cannot read {field}; VCE refused"
    )


def available():

    return proc_bytes(
        "/proc/meminfo",
        "MemAvailable",
    )


class Guard:
    """Monitored working allowance, not a kernel reservation."""

    def __init__(self, input_bytes):

        free = available()

        self.rss = proc_bytes(
            "/proc/self/status",
            "VmRSS",
        )

        self.cap = min(
            RAM,
            max(0, free - RESERVE),
        )

        # Conservative planning allowance covering
        # text copies, indexing, output and buffers.

        self.estimate = (
            24 * MIB + 16 * input_bytes
        )

        if (
            free < RESUME
            or self.estimate > self.cap
        ):

            raise ResourceError(
                "Insufficient RAM headroom for VCE job"
            )

    def check(self):

        if available() < max(STOP, RESERVE):

            raise ResourceError(
                "VCE stopped: host RAM below emergency floor"
            )

        rss = proc_bytes(
            "/proc/self/status",
            "VmRSS",
        )

        if rss - self.rss > self.cap:

            raise ResourceError(
                "VCE stopped: Bridge RSS growth above job budget"
            )


async def read_chat_payload(request):
    """Bound request size before JSON decoding."""

    length = request.headers.get(
        "content-length"
    )

    if length is not None:

        n = int(length)

        if n < 0:

            raise ValueError(
                "Invalid content-length"
            )

        if n > WIRE_LIMIT:

            raise ResourceError(
                "Chat request exceeds 8 MiB wire limit",
                413,
            )

        if (
            n > 256 * 1024
            and available() < RESUME
        ):

            raise ResourceError(
                "Large chat request refused under RAM pressure"
            )

    buf = bytearray()

    async for chunk in request.stream():

        n = len(buf) + len(chunk)

        if n > WIRE_LIMIT:

            raise ResourceError(
                "Chat request exceeds 8 MiB wire limit",
                413,
            )

        if (
            n > 256 * 1024
            and available() < RESUME
        ):

            raise ResourceError(
                "Large chat request refused under RAM pressure"
            )

        buf.extend(chunk)

    data = json.loads(buf)

    if not isinstance(data, dict):

        raise ValueError(
            "JSON object required"
        )

    return data


async def cpu(fn, *args, **kwargs):
    """CPU processing without blocking the inference event loop."""

    task = asyncio.create_task(
        asyncio.to_thread(
            fn, *args, **kwargs,
        )
    )

    try:

        return await asyncio.shield(task)

    except asyncio.CancelledError:

        # Reuse our existing Bridge cancellation protection.
        # Do not admit another VCE job while its predecessor
        # still has an active CPU worker.

        from backends.ollama import _await_cleanup

        await _await_cleanup(task)

        raise


STOPWORDS = set("""
the and for with from this that these those into
about what which where when how please find list
show give explain summarize summarise document
source code text relevant information identify
extract describe search tell me
""".split())


def retrieve(chunks, question, guard):
    """Request-local FTS5 index with BM25 relevance ranking.

    Reuses the retrieval approach of Hailo Bridge's
    existing FTS5 memory engine, without modifying
    its persistent or session databases.
    """

    terms = list(dict.fromkeys(
        w for w in re.findall(
            r"\w+",
            question.casefold(),
        )
        if (
            len(w) >= 3 or w.isdigit()
        )
        and w not in STOPWORDS
    ))[:24]

    if not terms:

        return []

    conn = sqlite3.connect(":memory:")

    try:

        conn.execute(
            "CREATE VIRTUAL TABLE docs USING fts5(body)"
        )

        for start in range(0, len(chunks), 32):

            guard.check()

            conn.executemany(
                "INSERT INTO docs(rowid,body) VALUES (?,?)",
                [
                    (i + 1, chunks[i])
                    for i in range(
                        start,
                        min(start + 32, len(chunks)),
                    )
                ],
            )

        query = " OR ".join(
            '"' + t.replace('"', '""') + '"'
            for t in terms
        )

        rows = conn.execute(
            "SELECT rowid FROM docs "
            "WHERE docs MATCH ? "
            "ORDER BY bm25(docs), rowid LIMIT ?",
            (query, TOP_K),
        ).fetchall()

        guard.check()

        # Restore original document order.

        return sorted(
            row[0] - 1 for row in rows
        )

    finally:

        conn.close()
