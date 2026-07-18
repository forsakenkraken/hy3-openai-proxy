"""Streamer: diff cumulative ``api_chat`` yields → OpenAI SSE chunks.

The Hy3 ``api_chat`` generator yields cumulative snapshots::

    Iterator[tuple[content, reasoning_content, tool_calls, updated_history]]

Each yield is the FULL state so far — not a delta. To produce a
proper OpenAI SSE stream we must:

1. **Diff consecutive snapshots** to find what changed.
2. Emit proper OpenAI ``chat.completion.chunk`` events:
   - First chunk: ``delta.role = "assistant"``
   - Reasoning chunks: ``delta.reasoning_content = "<new chars>"``
   - Content chunks: ``delta.content = "<new chars>"``
   - Tool-call first appearance: full tool_call dict with ``id`` + name
   - Tool-call argument growth: only the new argument-string fragment
   - Final chunk: empty ``delta`` + ``finish_reason``
   - ``data: [DONE]\\n\\n`` terminator
3. Map ``finish_reason`` correctly:
   - tool_calls present  → ``"tool_calls"``
   - otherwise           → ``"stop"``
4. Synthesize ``usage`` on the final chunk when ``stream_options.include_usage``
   is set (OpenAI clients use this to get token counts).

The diffing logic is the trickiest part. We rely on the fact that
``content`` and ``reasoning_content`` only GROW (Hy3 appends chars
incrementally). For tool_calls, we accumulate per-index and emit:
- A "first sighting" chunk (with ``id`` + ``function.name`` + empty ``arguments``)
  when a new index appears
- An "arguments fragment" chunk for each new tail of ``function.arguments``
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .models import (
    ChatCompletionChunk,
    ChunkChoice,
    Delta,
    DeltaFunction,
    DeltaToolCall,
)

logger = logging.getLogger(__name__)


# ─── Helpers ────────────────────────────────────────────────────────────


def _new_completion_id() -> str:
    """Generate an OpenAI-style ``chatcmpl-...`` id."""
    return "chatcmpl-" + uuid.uuid4().hex[:24]


def _now() -> int:
    return int(time.time())


def _is_prefix(prefix: str, full: str) -> bool:
    """True when ``prefix`` is a string-prefix of ``full``."""
    return full.startswith(prefix)


def _chunk_to_sse(chunk: ChatCompletionChunk) -> str:
    """Serialize a chunk to an OpenAI SSE line.

    Format: ``data: {json}\\n\\n``

    OpenAI always includes ``finish_reason`` (as ``null`` for non-terminal
    chunks) and ``logprobs: null`` inside each choice. We mirror that
    so agent frameworks that gate on ``finish_reason is None`` work
    correctly. Top-level optional fields (``system_fingerprint``,
    ``usage``) are only emitted when set.
    """
    payload = chunk.model_dump(exclude_none=True)
    # Re-add the fields that OpenAI always includes as null on non-terminal chunks.
    for choice in payload.get("choices", []):
        choice.setdefault("finish_reason", None)
        choice.setdefault("logprobs", None)
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


def _done_marker() -> str:
    """The terminating ``data: [DONE]\\n\\n`` line."""
    return "data: [DONE]\n\n"


# ─── Tool-call diffing ──────────────────────────────────────────────────


class _ToolCallAccumulator:
    """Tracks per-index state of streamed tool calls.

    On the first sighting of a new ``index`` we emit a chunk with
    ``id`` + ``function.name`` + empty ``arguments`` (OpenAI convention).
    On subsequent sightings we emit only the new ``arguments`` tail.

    The Hy3 backend gives us the FULL tool_call list (cumulative) on
    every yield — we diff against our last-seen snapshot to figure
    out what's new.
    """

    def __init__(self) -> None:
        # Per-index: {"id": str, "name": str, "arguments": str}
        self._seen: Dict[int, Dict[str, str]] = {}

    def diff(
        self,
        snapshot: List[Dict[str, Any]],
    ) -> List[DeltaToolCall]:
        """Compare the latest snapshot to our state; return delta tool calls.

        ``snapshot`` is the latest ``tool_calls`` list from Hy3 (cumulative).
        The returned list is the per-index deltas to emit in a single SSE
        chunk — usually 0 or 1 entries, but can be >1 if multiple new
        tool calls appear simultaneously.
        """
        deltas: List[DeltaToolCall] = []

        # Normalize snapshot entries: each may have ``index`` set,
        # otherwise default to 0 (Hy3 always sends index 0 in practice).
        for i, tc in enumerate(snapshot or []):
            idx = int(tc.get("index", i))
            id_ = tc.get("id", "") or ""
            fn = tc.get("function") or {}
            name = fn.get("name", "") or ""
            args = fn.get("arguments", "") or ""

            seen = self._seen.get(idx)
            if seen is None:
                # First sighting of this index.
                # Emit: {index, id, type:"function", function:{name, arguments:""}}
                # Per OpenAI: arguments must START as empty string, even if
                # Hy3 already has some args in the first sighting. We then
                # immediately emit the full args as a follow-up delta.
                self._seen[idx] = {"id": id_, "name": name, "arguments": ""}
                deltas.append(DeltaToolCall(
                    index=idx,
                    id=id_ if id_ else None,
                    type="function",
                    function=DeltaFunction(
                        name=name if name else None,
                        arguments="",
                    ),
                ))
                # If args already present, schedule them as a follow-up delta.
                if args:
                    deltas.append(DeltaToolCall(
                        index=idx,
                        function=DeltaFunction(arguments=args),
                    ))
                    self._seen[idx]["arguments"] = args
            else:
                # Subsequent sighting — only emit new arguments tail.
                # Also update id/name if they weren't present before.
                prev_args = seen["arguments"]
                if not _is_prefix(prev_args, args):
                    # The arguments string changed in a non-append way
                    # (shouldn't happen with a well-behaved upstream).
                    # Fall back to re-sending the whole string.
                    logger.warning(
                        "tool_call[%d] arguments non-monotonic — "
                        "re-sending full string", idx
                    )
                    new_args = args
                else:
                    new_args = args[len(prev_args):]
                if new_args:
                    deltas.append(DeltaToolCall(
                        index=idx,
                        function=DeltaFunction(arguments=new_args),
                    ))
                    seen["arguments"] = args

                # Backfill missing id/name if the first sighting was empty.
                if not seen["id"] and id_:
                    seen["id"] = id_
                    deltas.append(DeltaToolCall(
                        index=idx,
                        id=id_,
                    ))
                if not seen["name"] and name:
                    seen["name"] = name
                    deltas.append(DeltaToolCall(
                        index=idx,
                        function=DeltaFunction(name=name),
                    ))

        return deltas

    def has_any(self) -> bool:
        return bool(self._seen)


# ─── Main streamer ──────────────────────────────────────────────────────


def stream_openai_chunks(
    cumulative_yields: Iterator[Tuple[str, str, List[Dict[str, Any]], List[Dict[str, Any]]]],
    model: str,
    include_usage: bool = False,
) -> Iterator[str]:
    """Convert Hy3 cumulative yields into OpenAI SSE lines.

    Args:
        cumulative_yields: iterator of ``(content, reasoning_content,
            tool_calls, updated_history)`` snapshots from Hy3's api_chat.
        model: model name to put in each chunk's ``model`` field.
        include_usage: when True, emit a final empty chunk carrying a
            ``usage`` object (per OpenAI ``stream_options.include_usage``).

    Yields:
        Strings of the form ``data: {...}\\n\\n`` and a final
        ``data: [DONE]\\n\\n``.
    """
    completion_id = _new_completion_id()
    created = _now()

    # ── First chunk: role-only announcement ───────────────────────────
    first_chunk = ChatCompletionChunk(
        id=completion_id,
        created=created,
        model=model,
        choices=[ChunkChoice(
            index=0,
            delta=Delta(role="assistant"),
            finish_reason=None,
        )],
    )
    yield _chunk_to_sse(first_chunk)

    # ── State trackers ────────────────────────────────────────────────
    prev_content = ""
    prev_reasoning = ""
    tc_acc = _ToolCallAccumulator()

    # Final state (populated from the last yield — needed for finish_reason)
    final_content = ""
    final_reasoning = ""
    final_tool_calls: List[Dict[str, Any]] = []
    final_history: List[Dict[str, Any]] = []

    saw_any_yield = False

    for content, reasoning, tool_calls, history in cumulative_yields:
        saw_any_yield = True
        final_content = content or ""
        final_reasoning = reasoning or ""
        final_tool_calls = list(tool_calls or [])
        final_history = list(history or [])

        deltas_to_emit: List[Dict[str, Any]] = {}

        # ── Reasoning content delta ──────────────────────────────────
        if reasoning and len(reasoning) > len(prev_reasoning):
            # Sanity check: reasoning should only grow.
            if _is_prefix(prev_reasoning, reasoning):
                delta_r = reasoning[len(prev_reasoning):]
                deltas_to_emit["reasoning_content"] = delta_r
                prev_reasoning = reasoning
            else:
                # Non-monotonic — send the whole thing.
                logger.warning("reasoning_content non-monotonic — re-sending full")
                deltas_to_emit["reasoning_content"] = reasoning
                prev_reasoning = reasoning

        # ── Assistant content delta ──────────────────────────────────
        if content and len(content) > len(prev_content):
            if _is_prefix(prev_content, content):
                delta_c = content[len(prev_content):]
                # Merge into the same delta dict.
                deltas_to_emit["content"] = delta_c
                prev_content = content
            else:
                logger.warning("content non-monotonic — re-sending full")
                deltas_to_emit["content"] = content
                prev_content = content

        # ── Tool-call deltas ─────────────────────────────────────────
        tc_deltas = tc_acc.diff(tool_calls or [])
        if tc_deltas:
            deltas_to_emit["tool_calls"] = tc_deltas

        # Emit a chunk if there's anything to send.
        if deltas_to_emit:
            chunk = ChatCompletionChunk(
                id=completion_id,
                created=created,
                model=model,
                choices=[ChunkChoice(
                    index=0,
                    delta=Delta(**deltas_to_emit),
                    finish_reason=None,
                )],
            )
            yield _chunk_to_sse(chunk)

    # ── Final chunk: finish_reason ────────────────────────────────────
    # If we never received a yield (shouldn't happen, but be defensive),
    # emit an empty-content chunk so clients don't hang.
    if not saw_any_yield:
        logger.warning("api_chat produced no yields — emitting empty stop")

    finish_reason = "tool_calls" if tc_acc.has_any() else "stop"

    final_chunk = ChatCompletionChunk(
        id=completion_id,
        created=created,
        model=model,
        choices=[ChunkChoice(
            index=0,
            delta=Delta(),  # empty delta
            finish_reason=finish_reason,
        )],
    )
    if include_usage:
        final_chunk.usage = _estimate_usage(final_history, final_content, final_reasoning)
    yield _chunk_to_sse(final_chunk)

    yield _done_marker()


def _estimate_usage(
    history: List[Dict[str, Any]],
    content: str,
    reasoning: str,
) -> Dict[str, int]:
    """Rough token estimate (1 token ≈ 4 chars for English).

    Hy3 doesn't currently expose real usage info through ``api_chat``'s
    cumulative yields — the upstream ``stream_response`` discards the
    OpenAI ``usage`` field when streaming. We provide a heuristic so
    ``stream_options.include_usage`` consumers get *something*.
    """
    prompt_chars = 0
    for msg in history:
        # Serialize each message to its character count.
        prompt_chars += len(str(msg.get("content", "")))
        for tc in msg.get("tool_calls") or []:
            prompt_chars += len(str(tc.get("function", {}).get("arguments", "")))

    completion_chars = len(content) + len(reasoning)
    prompt_tokens = max(1, prompt_chars // 4)
    completion_tokens = max(1, completion_chars // 4)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def build_non_streaming_response(
    final_snapshot: Tuple[str, str, List[Dict[str, Any]], List[Dict[str, Any]]],
    model: str,
) -> Dict[str, Any]:
    """Build a single ``ChatCompletionResponse`` JSON dict from the final yield.

    Used by the non-streaming route — just consumes the full iterator
    and returns one JSON object.
    """
    content, reasoning, tool_calls, _history = final_snapshot
    completion_id = _new_completion_id()

    message: Dict[str, Any] = {
        "role": "assistant",
        "content": content or None,
    }
    if reasoning:
        message["reasoning_content"] = reasoning
    if tool_calls:
        message["tool_calls"] = [
            {
                "id": tc.get("id", ""),
                "type": "function",
                "function": {
                    "name": tc.get("function", {}).get("name", ""),
                    "arguments": tc.get("function", {}).get("arguments", ""),
                },
            }
            for tc in tool_calls
        ]

    finish_reason = "tool_calls" if tool_calls else "stop"

    response = {
        "id": completion_id,
        "object": "chat.completion",
        "created": _now(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
            "logprobs": None,
        }],
        "usage": _estimate_usage(_history or [], content or "", reasoning or ""),
    }
    return response


__all__ = [
    "stream_openai_chunks",
    "build_non_streaming_response",
]
