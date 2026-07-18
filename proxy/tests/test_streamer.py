"""Tests for the streamer module (cumulative yields → SSE chunks)."""

import json

from hy3_proxy.streamer import (
    stream_openai_chunks,
    build_non_streaming_response,
)


def _parse_sse(sse_text: str) -> list:
    """Parse a stream of SSE ``data: {...}\\n\\n`` lines into JSON objects.
    Returns the list of dicts; the trailing ``[DONE]`` marker is appended
    as the literal string ``"[DONE]"``.
    """
    out = []
    for chunk in sse_text.split("data: "):
        chunk = chunk.strip()
        if not chunk:
            continue
        if chunk == "[DONE]":
            out.append("[DONE]")
        else:
            out.append(json.loads(chunk))
    return out


# ─── Basic streaming ────────────────────────────────────────────────────


def test_empty_stream_emits_role_and_done():
    """No yields → role chunk + finish + DONE."""
    yields = []
    sse = "".join(stream_openai_chunks(iter(yields), model="hy3"))
    parsed = _parse_sse(sse)

    # 1: role chunk, 2: finish_reason chunk, 3: [DONE]
    assert len(parsed) == 3
    assert parsed[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert parsed[0]["choices"][0]["finish_reason"] is None
    assert parsed[1]["choices"][0]["finish_reason"] == "stop"
    assert parsed[2] == "[DONE]"


def test_simple_content_streaming():
    """Cumulative content yields → token-level content deltas."""
    yields = [
        ("Hel", "", [], []),
        ("Hello", "", [], []),
        ("Hello world", "", [], []),
    ]
    sse = "".join(stream_openai_chunks(iter(yields), model="hy3"))
    parsed = _parse_sse(sse)

    # Expected: role, "Hel", "lo", " world", finish_reason=stop, [DONE]
    assert len(parsed) == 6
    assert parsed[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert parsed[1]["choices"][0]["delta"]["content"] == "Hel"
    assert parsed[2]["choices"][0]["delta"]["content"] == "lo"
    assert parsed[3]["choices"][0]["delta"]["content"] == " world"
    assert parsed[4]["choices"][0]["finish_reason"] == "stop"
    assert parsed[5] == "[DONE]"


def test_reasoning_then_content():
    """Reasoning streams first, then content."""
    yields = [
        ("", "Let me think", [], []),
        ("", "Let me think step by step", [], []),
        ("Answer", "Let me think step by step", [], []),
        ("Answer is 42", "Let me think step by step", [], []),
    ]
    sse = "".join(stream_openai_chunks(iter(yields), model="hy3"))
    parsed = _parse_sse(sse)

    # Find each delta type
    deltas = [p["choices"][0]["delta"] for p in parsed if p != "[DONE]" and "delta" in p.get("choices", [{}])[0]]

    reasoning_deltas = [d.get("reasoning_content") for d in deltas if d.get("reasoning_content")]
    content_deltas = [d.get("content") for d in deltas if d.get("content")]

    assert reasoning_deltas == ["Let me think", " step by step"]
    assert content_deltas == ["Answer", " is 42"]


def test_tool_call_streaming_first_sighting():
    """First sighting of a tool call emits id + name + empty arguments."""
    tc = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": ""},
    }
    yields = [
        ("", "", [tc], []),
    ]
    sse = "".join(stream_openai_chunks(iter(yields), model="hy3"))
    parsed = _parse_sse(sse)

    # Find the tool_call delta chunk
    tc_chunks = [
        p for p in parsed
        if p != "[DONE]" and p.get("choices", [{}])[0].get("delta", {}).get("tool_calls")
    ]
    assert len(tc_chunks) == 1
    tc_delta = tc_chunks[0]["choices"][0]["delta"]["tool_calls"][0]
    assert tc_delta["index"] == 0
    assert tc_delta["id"] == "call_1"
    assert tc_delta["type"] == "function"
    assert tc_delta["function"]["name"] == "get_weather"
    assert tc_delta["function"]["arguments"] == ""

    # Finish reason must be "tool_calls"
    finish_chunk = [p for p in parsed if p != "[DONE]" and p["choices"][0].get("finish_reason")][0]
    assert finish_chunk["choices"][0]["finish_reason"] == "tool_calls"


def test_tool_call_argument_streaming():
    """Tool call arguments grow incrementally — deltas emit only the tail."""
    yields = [
        (
            "", "",
            [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": ""},
            }],
            [],
        ),
        (
            "", "",
            [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"loc"},
            }],
            [],
        ),
        (
            "", "",
            [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"location\":\"paris\"}"},
            }],
            [],
        ),
    ]
    sse = "".join(stream_openai_chunks(iter(yields), model="hy3"))
    parsed = _parse_sse(sse)

    # Collect all tool_call deltas in order
    tc_deltas = []
    for p in parsed:
        if p == "[DONE]":
            continue
        d = p.get("choices", [{}])[0].get("delta", {})
        if "tool_calls" in d:
            tc_deltas.extend(d["tool_calls"])

    # First delta: full envelope (id, type, function.name, arguments="")
    assert tc_deltas[0]["id"] == "call_1"
    assert tc_deltas[0]["function"]["name"] == "get_weather"
    assert tc_deltas[0]["function"]["arguments"] == ""

    # Second delta: just the new arguments fragment
    assert "id" not in tc_deltas[1] or tc_deltas[1].get("id") is None
    assert tc_deltas[1]["function"]["arguments"] == "{\"loc"

    # Third delta: the rest of the arguments string
    assert tc_deltas[2]["function"]["arguments"] == "ation\":\"paris\"}"


def test_include_usage_emits_usage_in_final_chunk():
    """stream_options.include_usage → usage in the final chunk."""
    yields = [("hi back", "", [], [{"role": "user", "content": "hi"}])]
    sse = "".join(stream_openai_chunks(iter(yields), model="hy3", include_usage=True))
    parsed = _parse_sse(sse)

    # The second-to-last chunk is the finish_reason chunk; it should have usage.
    finish_chunk = [p for p in parsed if p != "[DONE]" and p["choices"][0].get("finish_reason")][0]
    assert "usage" in finish_chunk
    assert finish_chunk["usage"]["total_tokens"] > 0


def test_finish_reason_stop_when_no_tool_calls():
    yields = [("hi back", "", [], [])]
    sse = "".join(stream_openai_chunks(iter(yields), model="hy3"))
    parsed = _parse_sse(sse)
    finish_chunk = [p for p in parsed if p != "[DONE]" and p["choices"][0].get("finish_reason")][0]
    assert finish_chunk["choices"][0]["finish_reason"] == "stop"


def test_completion_id_consistent_across_chunks():
    """All chunks in a single stream share the same ``id``."""
    yields = [
        ("Hel", "", [], []),
        ("Hello", "", [], []),
    ]
    sse = "".join(stream_openai_chunks(iter(yields), model="hy3"))
    parsed = _parse_sse(sse)
    ids = {p["id"] for p in parsed if p != "[DONE]"}
    assert len(ids) == 1


# ─── Non-streaming builder ──────────────────────────────────────────────


def test_non_streaming_simple_content():
    snapshot = ("Hello!", "", [], [{"role": "user", "content": "hi"}])
    resp = build_non_streaming_response(snapshot, model="hy3")
    assert resp["object"] == "chat.completion"
    assert resp["model"] == "hy3"
    assert resp["choices"][0]["message"]["role"] == "assistant"
    assert resp["choices"][0]["message"]["content"] == "Hello!"
    assert resp["choices"][0]["finish_reason"] == "stop"
    assert resp["usage"]["total_tokens"] > 0


def test_non_streaming_with_reasoning():
    snapshot = ("42", "thinking...", [], [])
    resp = build_non_streaming_response(snapshot, model="hy3")
    assert resp["choices"][0]["message"]["reasoning_content"] == "thinking..."


def test_non_streaming_with_tool_calls():
    tc = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "ping", "arguments": "{}"},
    }
    snapshot = ("", "", [tc], [])
    resp = build_non_streaming_response(snapshot, model="hy3")
    assert resp["choices"][0]["finish_reason"] == "tool_calls"
    assert resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "ping"
    # arguments must be a JSON-encoded STRING, not a dict
    assert isinstance(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], str)


def test_non_streaming_null_content_when_only_tool_calls():
    """When content is empty and tool_calls present, content should be null."""
    tc = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "ping", "arguments": "{}"},
    }
    snapshot = ("", "", [tc], [])
    resp = build_non_streaming_response(snapshot, model="hy3")
    assert resp["choices"][0]["message"]["content"] is None


if __name__ == "__main__":
    import sys
    funcs = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in funcs:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"FAIL  {fn.__name__}: {e}")
            failed += 1
    sys.exit(1 if failed else 0)
