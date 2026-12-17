"""Hailo Bridge v7.0 - HEF-native token accounting.

Uses tokenizer and chat-template resources extracted
from installed Hailo HEFs. CPU-only.
"""

import functools
import json
import logging
import os
import re
import threading

from datetime import datetime
from pathlib import Path

from vce_limits import available, RESUME

logger = logging.getLogger(__name__)

ROOT = Path(os.environ.get(
    "VCE_TOKENIZER_DIR",
    "/opt/hailo-bridge/tokenizers",
))

MAX_ASSET_BYTES = 32 * 1024 * 1024
MAX_CONFIG_BYTES = 1024 * 1024
MAX_PROMPT_BYTES = 65536

MODEL_ID = re.compile(
    r"^[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+$"
)

STANDARD_FIELDS = {
    "model", "messages", "stream",
    "options", "keep_alive",
}

TEMPLATE_FIELDS = {"tools", "think"}

MESSAGE_FIELDS = {
    "role", "content", "tool_calls",
    "tool_call_id", "tool_name", "name",
}

_lock = threading.RLock()


def utf8(text):
    return len(text.encode("utf-8"))


def serialize(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def fallback_message(message, ratio=3):
    divisor = 1

    return (
        (utf8(serialize(message)) + divisor - 1)
        // divisor + 8
    )


def fallback_prompt(messages, payload, ratio=3):
    divisor = 1

    extras = {
        k: v for k, v in payload.items()
        if k not in STANDARD_FIELDS and v
    }

    template_overhead = (
        192 if payload.get("tools") else 64
    )

    total = template_overhead + sum(
        fallback_message(m, ratio)
        for m in messages
    )

    if extras:
        total += (
            utf8(serialize(extras)) + divisor - 1
        ) // divisor + 16

    return total


def raise_exception(message):
    raise ValueError(str(message))


def template_json(value, indent=None, **kwargs):
    kwargs.setdefault("ensure_ascii", False)

    if indent is None:
        kwargs.setdefault(
            "separators", (",", ":")
        )

    return json.dumps(
        value,
        indent=indent,
        **kwargs,
    )


class HEFCounter:

    def __init__(self, directory):
        from tokenizers import Tokenizer
        from jinja2.sandbox import (
            ImmutableSandboxedEnvironment,
        )

        tokenizer_path = directory / "tokenizer.json"
        config_path = directory / "hailo-config.json"

        if (
            tokenizer_path.stat().st_size
            > MAX_ASSET_BYTES
        ):
            raise ValueError(
                "Tokenizer resource too large"
            )

        if (
            config_path.stat().st_size
            > MAX_CONFIG_BYTES
        ):
            raise ValueError(
                "Hailo configuration too large"
            )

        config = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        source = config.get("chat_template")

        if not isinstance(source, str) or not source:
            raise ValueError(
                "Missing native HEF chat template"
            )

        self.tokenizer = Tokenizer.from_file(
            str(tokenizer_path)
        )

        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()

        self.special = {}

        for kind in ("bos", "eos", "pad", "unk"):
            token = config.get(f"{kind}_token")
            token_id = config.get(f"{kind}_token_id")

            if not isinstance(token, str):
                token = (
                    self.tokenizer.id_to_token(token_id)
                    if type(token_id) is int
                    else ""
                )

            self.special[f"{kind}_token"] = token or ""

        env = ImmutableSandboxedEnvironment(
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=["jinja2.ext.loopcontrols"],
        )

        env.filters["tojson"] = template_json

        env.globals["raise_exception"] = raise_exception

        env.globals["strftime_now"] = (
            lambda fmt: datetime.now().strftime(fmt)
        )

        self.template = env.from_string(source)

    def count(self, messages, payload):
        arguments = {
            **self.special,
            "messages": messages,
            "tools": payload.get("tools") or [],
            "add_generation_prompt": True,
        }

        if type(payload.get("think")) is bool:
            arguments["enable_thinking"] = (
                payload["think"]
            )

        rendered = self.template.render(**arguments)

        if utf8(rendered) > MAX_PROMPT_BYTES:
            raise ValueError(
                "Rendered prompt exceeds counting limit"
            )

        return len(self.tokenizer.encode(
            rendered,
            add_special_tokens=False,
        ).ids)


@functools.lru_cache(maxsize=1)
def load(model):
    directory = ROOT / model.replace(":", "-")

    try:
        counter = HEFCounter(directory)

        logger.info(
            "HEF tokenizer loaded: %s",
            model,
        )

        return counter

    except Exception as exc:
        logger.warning(
            "HEF tokenizer unavailable: %s (%s)",
            model,
            type(exc).__name__,
        )

        return None


def get_counter(model):
    if (
        not isinstance(model, str)
        or not MODEL_ID.fullmatch(model)
    ):
        return None

    if available() < RESUME:
        with _lock:
            load.cache_clear()

        return None

    with _lock:
        return load(model)


def warm(model):
    return get_counter(model) is not None


def compatible(messages, payload):
    if any(
        value for key, value in payload.items()
        if key not in STANDARD_FIELDS
        and key not in TEMPLATE_FIELDS
    ):
        return False

    if not isinstance(
        payload.get("tools") or [], list
    ):
        return False

    for message in messages:
        if set(message) - MESSAGE_FIELDS:
            return False

        if message.get("role") not in {
            "system", "user", "assistant", "tool"
        }:
            return False

        if (
            message.get("content") is not None
            and not isinstance(
                message.get("content"), str
            )
        ):
            return False

    return True


def count_prompt(messages, payload, ratio=3):
    """Count a complete rendered conversation."""

    if compatible(messages, payload):
        try:
            size = utf8(serialize(messages))

            size += utf8(serialize(
                payload.get("tools") or []
            ))

            if size <= MAX_PROMPT_BYTES:
                with _lock:
                    counter = get_counter(
                        payload.get("model")
                    )

                    if counter is not None:
                        return (
                            counter.count(
                                messages, payload
                            ),
                            "hef-template",
                        )

        except Exception as exc:
            logger.debug(
                "HEF template accounting failed: %s",
                type(exc).__name__,
            )

    return (
        fallback_prompt(
            messages, payload, ratio
        ),
        "utf8-estimate",
    )


def vce_counter(model):
    """Provide the existing VCE Budget callback."""

    def count(messages):
        result, mode = count_prompt(
            messages,
            {"model": model},
        )

        if mode == "hef-template":
            return result

        # Retain conservative byte-based planning
        # when the native tokenizer is unavailable.
        return fallback_prompt(
            messages,
            {"model": model},
            ratio=1,
        )

    return count
