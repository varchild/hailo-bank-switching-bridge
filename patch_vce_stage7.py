"""Unify VCE evidence and existing Bridge memory management."""

from pathlib import Path

bp = Path("hailo_bridge.py")
lp = Path("vce_limits.py")
rp = Path("vce_router.py")

bridge = bp.read_text()
limits = lp.read_text()
router = rp.read_text()


def replace_once(text, old, new):
    count = text.count(old)

    if count != 1:
        raise RuntimeError(
            f"Expected one anchor, found {count}: "
            f"{old[:100]!r}"
        )

    return text.replace(old, new, 1)


# ================================================
# Share existing memory lifecycle.
# ================================================

bridge = replace_once(
    bridge,
    "    _index_delete_chat(chat_id)\n",
    """    from vce_memory import discard as discard_evidence

    discard_evidence(_db(), chat_id)

    _index_delete_chat(chat_id)
""",
)


# ================================================
# Protect a common host RAM reserve.
# ================================================

bridge = replace_once(
    bridge,
    '    os_reserve = max(OS_RESERVE_MIN_MB * _MIB, int(OS_RESERVE_FRACTION * total))',
    """    from vce_limits import RESERVE

    os_reserve = max(
        OS_RESERVE_MIN_MB * _MIB,
        int(OS_RESERVE_FRACTION * total),
        RESERVE,
    )""",
)

bridge = replace_once(
    bridge,
    """def _low_floor(total: int) -> int:
    return max(LOW_MEM_FLOOR_MB * _MIB, int(0.06 * total))
""",
    """def _low_floor(total: int) -> int:
    from vce_limits import RESERVE

    return max(
        LOW_MEM_FLOOR_MB * _MIB,
        int(0.06 * total),
        RESERVE,
    )
""",
)

limits = replace_once(
    limits,
    "        if available() < STOP:\n",
    "        if available() < max(STOP, RESERVE):\n",
)


# ================================================
# Prevent evidence from surviving a newly
# discovered /forget boundary.
# ================================================

bridge = replace_once(
    bridge,
    """        _floor[chat_id] = max(_floor.get(chat_id, 0), _forget_floor(turns))
""",
    """        previous_floor = _floor.get(chat_id, 0)

        _floor[chat_id] = max(
            previous_floor,
            _forget_floor(turns),
        )

        if _floor[chat_id] > previous_floor:
            from vce_memory import discard

            discard(_db(), chat_id)
""",
)


# ================================================
# Add evidence retention to the existing
# request and memory-budget path.
# ================================================

bridge = replace_once(
    bridge,
    """    first_start, first_fits = native_suffix(
        systems, active, payload, limit, ratio
    )
""",
    """    first_start, first_fits = native_suffix(
        systems, active, payload, limit, ratio
    )

    evidence_ids = {}
    evidence_conn = None

    if (
        MEMORY_ENABLED
        and INDEX_ENABLED
        and chat_id != "unknown"
        and not _mem_paused
        and _on_ram(CHATS_DIR)
        and _on_ram(INDEX_DB)
    ):
        from vce_memory import remember

        evidence_conn = _db()

        if evidence_conn is not None:
            # Account for the existing archive, banks,
            # index and caches before adding evidence.

            spare = max(
                0,
                RAM_PLAN["budget"] - _ram_used(),
            )

            evidence_ids = remember(
                evidence_conn,
                chat_id,
                active,
                chat_cap=min(
                    RAM_PLAN["chat_cap"],
                    RAM_PLAN["budget"] // 8,
                ),
                global_cap=RAM_PLAN["budget"] // 4,
                available_budget=spare,
                paused=_mem_paused,
            )

            if evidence_ids:
                # Keep evidence-only sessions visible
                # to the existing LRU/TTL governor.
                (CHATS_DIR / chat_id).mkdir(
                    parents=True,
                    exist_ok=True,
                )
""",
)


# ================================================
# Recall earlier source material only if it
# does not displace the active conversation.
# ================================================

bridge = replace_once(
    bridge,
    """    historical = (
        fits
""",
    """    n_evidence = 0

    if (
        fits
        and start > 0
        and evidence_ids
        and not complex_system
        and evidence_conn is not None
    ):
        from vce_memory import recall as recall_evidence

        # Only recover source evidence belonging to
        # complete exchanges omitted from this prompt.
        allowed = {
            digest
            for pos, digest in evidence_ids.items()
            if pos < start
        } - {
            digest
            for pos, digest in evidence_ids.items()
            if pos >= start
        }

        block, count = recall_evidence(
            evidence_conn,
            chat_id,
            q_terms,
            allowed,
            max_bytes=600,
        )

        if block:
            proposed = [
                dict(
                    systems[0],
                    content=(
                        systems[0]["content"]
                        + "\\\\n\\\\n"
                        + block
                    ),
                )
            ]

            new_start, new_fits = native_suffix(
                proposed,
                active,
                payload,
                limit,
                ratio,
            )

            if new_fits and new_start == start:
                systems = proposed
                n_evidence = count

    historical = (
        fits
""",
)


# ================================================
# Expose evidence recall diagnostics without
# changing the native response protocol.
# ================================================

bridge = replace_once(
    bridge,
    '    resp.headers["X-Hailo-Tool-Excerpts"] = str(compacted)\n',
    """    resp.headers["X-Hailo-Tool-Excerpts"] = str(compacted)
    resp.headers["X-Hailo-Evidence-Excerpts"] = str(n_evidence)
""",
)


# ================================================
# Validate complete structured exchanges even
# when they already fit the physical budget.
# ================================================

router = replace_once(
    router,
    """    if fits:
        return systems + turns[start:], start, 0
""",
    """    if fits:
        selected = turns[start:]

        if any(
            m.get("role") == "tool"
            or m.get("tool_calls")
            for m in selected
        ):
            validate_tool_exchange(selected)

        return systems + selected, start, 0
""",
)


# ================================================
# Add memory diagnostics to /hailo/ram.
# ================================================

bridge = replace_once(
    bridge,
    """async def ram_status():
    mi = _meminfo()
""",
    """async def ram_status():
    from vce_memory import status as evidence_status

    mi = _meminfo()
""",
)

bridge = replace_once(
    bridge,
    '        "chats_in_ram": len(_chats_lru(None))})',
    """        "chats_in_ram": len(_chats_lru(None)),
        "vce_evidence": evidence_status(_db())})""",
)


# ================================================
# Syntax verification, not regression testing.
# ================================================

compile(bridge, str(bp), "exec")
compile(limits, str(lp), "exec")
compile(router, str(rp), "exec")

memory_path = Path("vce_memory.py")

compile(
    memory_path.read_text(),
    str(memory_path),
    "exec",
)

bp.write_text(bridge)
lp.write_text(limits)
rp.write_text(router)

print("Stage 7 integration applied.")
print("Python syntax verified.")
