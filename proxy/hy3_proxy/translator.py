"""Translator: OpenAI ChatCompletionRequest → Hy3 ``api_chat`` kwargs.

The upstream Hy3 Space exposes this generator via ``gradio_client``::

    api_chat(
        message: str,
        system_prompt: str = "",
        history: list | None = None,
        think_level: str = "high",            # "no_think" | "low" | "high"
        temperature: float | None = None,    # None = use upstream default
        max_tokens: int = 0,                  # 0 = omit
        top_p: float = 0,                     # 0 = omit
        preserved_thinking: bool | None = None,
        functions_json_str: str = "",
    ) -> Iterator[tuple[content, reasoning_content, tool_calls, updated_history]]

This module turns an ``ChatCompletionRequest`` into the positional/keyword
args that ``gradio_client.Client.predict(api_name="/chat", ...)`` expects.

Key translations
----------------
* ``messages`` → ``(message, history, system_prompt)`` tuple. The LAST
  user message becomes ``message``; everything before it becomes
  ``history``; the leading ``system`` message (if any) is pulled out
  into ``system_prompt`` (Hy3 wants it as a separate arg).
* ``reasoning_effort`` (OpenAI's ``low|medium|high``) → Hy3's
  ``think_level`` (``no_think|low|high``). ``medium`` is mapped to
  ``high``; unknown values fall back to the configured default.
* ``tools`` (OpenAI array) → ``functions_json_str`` (JSON-encoded string).
* ``preserved_thinking`` is ALWAYS forced to ``True`` per the project
  requirement (the upstream auto-decides when omitted, but we want
  chain-of-thought preserved across all turns — text or tool — for
  maximum reasoning continuity).
* ``temperature`` is passed through as-is (``None`` = use upstream default).
  OpenAI sends ``0`` for greedy decoding; Hy3 accepts that literally.
* ``max_tokens`` and ``top_p`` follow Hy3's "0 means omit" convention —
  if the client sends ``0`` (rare) we treat it as "use upstream default".
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from .config import settings
from .models import (
    ChatCompletionRequest,
    Message,
    Tool,
)

logger = logging.getLogger(__name__)


# ─── Helpers ────────────────────────────────────────────────────────────


# OpenAI's reasoning_effort enum → Hy3's think_level enum.
# OpenAI standard: low | medium | high
# Hy3 native: no_think | low | high
# We also accept "no_think" as a Hy3-specific override.
_REASONING_EFFORT_MAP: Dict[str, str] = {
    "low": "low",
    "medium": "high",     # Hy3 has no "medium" — bump to "high"
    "high": "high",
    "no_think": "no_think",
    "none": "no_think",   # friendly alias
    "off": "no_think",    # friendly alias
    "disabled": "no_think",
}


def map_reasoning_effort(effort: Optional[str]) -> str:
    """Translate OpenAI ``reasoning_effort`` → Hy3 ``think_level``.

    Falls back to ``settings.hy3_default_reasoning_effort`` when the
    client didn't specify one or sent an unknown value.
    """
    if not effort:
        return settings.hy3_default_reasoning_effort
    normalized = effort.strip().lower()
    return _REASONING_EFFORT_MAP.get(
        normalized, settings.hy3_default_reasoning_effort
    )


def _content_to_str(content: Any) -> str:
    """Coerce a Message ``content`` field to plain text.

    OpenAI allows content to be either a string OR an array of
    content parts (e.g. ``[{"type":"text","text":"hello"}, ...]``).
    Hy3's backend only handles plain strings, so we extract the
    text parts and join them. Non-text parts (images, etc.) are
    silently dropped with a warning — Hy3 doesn't support them.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                parts.append(part.get("text", ""))
            else:
                logger.warning(
                    "dropping non-text content part of type %r — "
                    "Hy3 backend only supports text",
                    part.get("type"),
                )
        return "".join(parts)
    # Unknown type — stringify as a last resort.
    return str(content)


def _message_to_history_dict(msg: Message) -> Dict[str, Any]:
    """Convert a pydantic Message into the dict Hy3 expects in ``history``.

    The result is a plain ``{"role": ..., "content": ...}`` (plus
    ``tool_calls`` / ``reasoning_content`` / ``tool_call_id`` when
    present). This is exactly what Hy3's ``api_chat`` consumes.
    """
    out: Dict[str, Any] = {
        "role": msg.role,
        "content": _content_to_str(msg.content),
    }
    if msg.tool_calls:
        out["tool_calls"] = [
            {
                "id": tc.id,
                "type": tc.type,
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in msg.tool_calls
        ]
    if msg.reasoning_content:
        out["reasoning_content"] = msg.reasoning_content
    if msg.tool_call_id:
        out["tool_call_id"] = msg.tool_call_id
    if msg.name:
        out["name"] = msg.name
    return out


def _split_messages(
    messages: List[Message],
) -> Tuple[Optional[str], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Split the OpenAI ``messages`` array into Hy3's three-arg shape.

    Returns ``(system_prompt, history, last_user_message)``.

    Rules:
    * The leading message (if it's ``role: system``) is extracted into
      ``system_prompt``. We only honor the FIRST system message — if the
      client sends multiple, the rest go into ``history`` as-is.
    * The LAST ``role: user`` message becomes ``last_user_message``.
      If the last message isn't a user message (unusual but legal in
      OpenAI's API — e.g. client pre-filling an assistant turn), we
      still need a non-empty ``message`` for Hy3 (it raises ValueError
      on empty), so we fall back to the empty string and let the
      translator layer surface a clean error.
    * Everything else goes into ``history`` as plain dicts.
    """
    system_prompt: Optional[str] = None
    history: List[Dict[str, Any]] = []
    last_user: Optional[Dict[str, Any]] = None

    # Walk the list; treat the very first system message specially.
    start_idx = 0
    if messages and messages[0].role == "system":
        system_prompt = _content_to_str(messages[0].content)
        start_idx = 1

    # The LAST user message is the "current" turn — everything from
    # start_idx up to (but not including) that becomes history.
    last_user_idx: Optional[int] = None
    for i in range(len(messages) - 1, start_idx - 1, -1):
        if messages[i].role == "user":
            last_user_idx = i
            break

    if last_user_idx is not None:
        # History = everything from start_idx to last_user_idx (exclusive).
        for i in range(start_idx, last_user_idx):
            history.append(_message_to_history_dict(messages[i]))
        last_user = _message_to_history_dict(messages[last_user_idx])
        # Anything after the last user message? (e.g. pre-filled assistant
        # continuation) — append to history too so the model sees it.
        for i in range(last_user_idx + 1, len(messages)):
            history.append(_message_to_history_dict(messages[i]))
    else:
        # No user message at all — unusual. Send everything as history.
        for i in range(start_idx, len(messages)):
            history.append(_message_to_history_dict(messages[i]))

    return system_prompt, history, last_user


def _tools_to_functions_json(tools: Optional[List[Tool]]) -> str:
    """Serialize OpenAI ``tools`` array → Hy3 ``functions_json_str``.

    Hy3's ``build_tools_list`` accepts both the typed
    ``[{"type":"function","function":{...}}]`` shape AND the bare
    ``[{"name":...,"parameters":{...}}]`` shape. We send the typed
    form (the OpenAI-native one) for maximum fidelity.
    """
    if not tools:
        return ""
    # Serialize each tool, dropping None fields to keep payloads small.
    out: List[Dict[str, Any]] = []
    for t in tools:
        fn: Dict[str, Any] = {"name": t.function.name}
        if t.function.description is not None:
            fn["description"] = t.function.description
        fn["parameters"] = t.function.parameters
        if t.function.strict is not None:
            fn["strict"] = t.function.strict
        out.append({"type": "function", "function": fn})
    return json.dumps(out, ensure_ascii=False)


# ─── Main entry point ───────────────────────────────────────────────────


def translate_request(req: ChatCompletionRequest) -> Dict[str, Any]:
    """Translate an OpenAI ChatCompletionRequest into gradio_client kwargs.

    Returns a dict suitable for::

        client.predict(api_name=settings.hy3_api_name_resolved, **kwargs)

    Raises ``ValueError`` when the request is unusable (e.g. no user
    message at all).
    """
    system_prompt, history, last_user = _split_messages(req.messages)

    if last_user is None or not last_user.get("content"):
        raise ValueError(
            "OpenAI request must contain at least one non-empty user message"
        )

    # Sampling knobs — collapse None / 0 to the upstream-default sentinel.
    temperature: Optional[float] = req.temperature
    if temperature is None:
        temperature = settings.hy3_default_temperature

    max_tokens: int = 0  # 0 = "omit, use upstream default"
    if req.max_completion_tokens is not None:
        max_tokens = int(req.max_completion_tokens)
    elif req.max_tokens is not None:
        max_tokens = int(req.max_tokens)
    elif settings.hy3_default_max_tokens is not None:
        max_tokens = int(settings.hy3_default_max_tokens)
    if max_tokens < 0:
        max_tokens = 0

    top_p: float = 0.0  # 0 = "omit, use upstream default"
    if req.top_p is not None:
        top_p = float(req.top_p)
    elif settings.hy3_default_top_p is not None:
        top_p = float(settings.hy3_default_top_p)
    if top_p < 0:
        top_p = 0.0

    think_level = map_reasoning_effort(req.reasoning_effort)
    functions_json_str = _tools_to_functions_json(req.tools)

    # Per project requirement: ALWAYS enable preserved_thinking.
    # The upstream auto-decides when this is None (tools → on, text → off);
    # we want it ON for all turns to maximize reasoning continuity.
    preserved_thinking: bool = True

    kwargs: Dict[str, Any] = {
        "message": last_user["content"],
        "system_prompt": system_prompt or "",
        "history": history,
        "think_level": think_level,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
        "preserved_thinking": preserved_thinking,
        "functions_json_str": functions_json_str,
    }

    if logger.isEnabledFor(logging.DEBUG):
        # Don't log full history — too noisy.
        loggable = {k: v for k, v in kwargs.items() if k != "history"}
        loggable["history_len"] = len(history)
        logger.debug("translated request: %r", loggable)

    return kwargs


__all__ = [
    "translate_request",
    "map_reasoning_effort",
]
