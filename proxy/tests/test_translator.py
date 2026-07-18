"""Tests for the OpenAI → Hy3 request translator."""

import json

from hy3_proxy.models import ChatCompletionRequest
from hy3_proxy.translator import (
    map_reasoning_effort,
    translate_request,
)


# ─── map_reasoning_effort ──────────────────────────────────────────────


def test_effort_low_passthrough():
    assert map_reasoning_effort("low") == "low"


def test_effort_medium_bumps_to_high():
    """OpenAI's medium has no Hy3 equivalent — we bump to high."""
    assert map_reasoning_effort("medium") == "high"


def test_effort_high_passthrough():
    assert map_reasoning_effort("high") == "high"


def test_effort_no_think_passthrough():
    """Hy3-specific extension — accepted as-is."""
    assert map_reasoning_effort("no_think") == "no_think"


def test_effort_none_uses_default():
    assert map_reasoning_effort(None) == "high"  # default in .env.example


def test_effort_unknown_uses_default():
    assert map_reasoning_effort("ultra") == "high"


def test_effort_case_insensitive():
    assert map_reasoning_effort("HIGH") == "high"
    assert map_reasoning_effort("Medium") == "high"


# ─── translate_request ─────────────────────────────────────────────────


def test_minimal_request():
    req = ChatCompletionRequest.model_validate({
        "model": "hy3",
        "messages": [{"role": "user", "content": "hi"}],
    })
    out = translate_request(req)
    assert out["message"] == "hi"
    assert out["system_prompt"] == ""
    assert out["history"] == []
    assert out["think_level"] == "high"  # default
    assert out["temperature"] is None
    assert out["max_tokens"] == 0
    assert out["top_p"] == 0.0
    assert out["preserved_thinking"] is True  # ALWAYS True per requirement
    assert out["functions_json_str"] == ""


def test_system_prompt_extracted():
    req = ChatCompletionRequest.model_validate({
        "model": "hy3",
        "messages": [
            {"role": "system", "content": "you are a helpful bot"},
            {"role": "user", "content": "hello"},
        ],
    })
    out = translate_request(req)
    assert out["system_prompt"] == "you are a helpful bot"
    assert out["message"] == "hello"
    assert out["history"] == []


def test_multi_turn_history_split():
    """Everything BEFORE the last user message → history."""
    req = ChatCompletionRequest.model_validate({
        "model": "hy3",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "q3"},
        ],
    })
    out = translate_request(req)
    assert out["system_prompt"] == "sys"
    assert out["message"] == "q3"
    # History: [q1, a1, q2, a2]  (system extracted, last user is q3)
    assert len(out["history"]) == 4
    assert [m["role"] for m in out["history"]] == [
        "user", "assistant", "user", "assistant"
    ]
    assert [m["content"] for m in out["history"]] == [
        "q1", "a1", "q2", "a2"
    ]


def test_tool_history_passes_through():
    """Assistant tool_calls + tool result messages survive in history."""
    req = ChatCompletionRequest.model_validate({
        "model": "hy3",
        "messages": [
            {"role": "user", "content": "weather in paris?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location":"paris"}'
                    }
                }]
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "sunny, 22C"
            },
            {"role": "user", "content": "and tomorrow?"}
        ],
    })
    out = translate_request(req)
    assert out["message"] == "and tomorrow?"
    assert len(out["history"]) == 3
    # history[1] is the assistant with tool_calls
    assert out["history"][1]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert out["history"][1]["tool_calls"][0]["function"]["arguments"] == '{"location":"paris"}'
    # history[2] is the tool result
    assert out["history"][2]["role"] == "tool"
    assert out["history"][2]["tool_call_id"] == "call_1"
    assert out["history"][2]["content"] == "sunny, 22C"


def test_tools_serialized_to_json_string():
    req = ChatCompletionRequest.model_validate({
        "model": "hy3",
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"}
                    },
                    "required": ["location"]
                }
            }
        }],
    })
    out = translate_request(req)
    # functions_json_str must be a JSON-encoded STRING (not a dict)
    assert isinstance(out["functions_json_str"], str)
    parsed = json.loads(out["functions_json_str"])
    assert parsed[0]["type"] == "function"
    assert parsed[0]["function"]["name"] == "get_weather"
    assert parsed[0]["function"]["parameters"]["required"] == ["location"]


def test_temperature_zero_is_greedy():
    """temperature=0 must reach the wire as 0.0 (not collapsed to None)."""
    req = ChatCompletionRequest.model_validate({
        "model": "hy3",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0,
    })
    out = translate_request(req)
    assert out["temperature"] == 0.0


def test_max_tokens_passed_through():
    req = ChatCompletionRequest.model_validate({
        "model": "hy3",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4096,
    })
    out = translate_request(req)
    assert out["max_tokens"] == 4096


def test_max_completion_tokens_preferred_over_max_tokens():
    """OpenAI's newer name takes precedence."""
    req = ChatCompletionRequest.model_validate({
        "model": "hy3",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1000,
        "max_completion_tokens": 2000,
    })
    out = translate_request(req)
    assert out["max_tokens"] == 2000


def test_reasoning_effort_translated_to_think_level():
    req = ChatCompletionRequest.model_validate({
        "model": "hy3",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "medium",
    })
    out = translate_request(req)
    assert out["think_level"] == "high"  # medium → high mapping


def test_preserved_thinking_always_true():
    """Per project requirement: ALWAYS enabled, regardless of request."""
    # Without tools
    req1 = ChatCompletionRequest.model_validate({
        "model": "hy3",
        "messages": [{"role": "user", "content": "hi"}],
    })
    assert translate_request(req1)["preserved_thinking"] is True

    # With tools
    req2 = ChatCompletionRequest.model_validate({
        "model": "hy3",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "ping",
                "parameters": {"type": "object", "properties": {}}
            }
        }],
    })
    assert translate_request(req2)["preserved_thinking"] is True


def test_content_array_parts_joined():
    """OpenAI allows content as an array of parts — text parts joined."""
    req = ChatCompletionRequest.model_validate({
        "model": "hy3",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "hello "},
                {"type": "text", "text": "world"},
            ],
        }],
    })
    out = translate_request(req)
    assert out["message"] == "hello world"


def test_empty_user_message_rejected():
    req = ChatCompletionRequest.model_validate({
        "model": "hy3",
        "messages": [{"role": "user", "content": ""}],
    })
    import pytest
    with pytest.raises(ValueError, match="non-empty"):
        translate_request(req)


def test_no_user_message_rejected():
    req = ChatCompletionRequest.model_validate({
        "model": "hy3",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "assistant", "content": "hello"},
        ],
    })
    import pytest
    with pytest.raises(ValueError, match="non-empty"):
        translate_request(req)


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
