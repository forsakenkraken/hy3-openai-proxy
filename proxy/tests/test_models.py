"""Sanity-check the OpenAI request/response models parse correctly."""

from hy3_proxy.models import (
    ChatCompletionRequest,
    ChatCompletionChunk,
    ChatCompletionResponse,
    ModelList,
)


def test_request_minimal():
    req = ChatCompletionRequest.model_validate({
        "model": "hy3",
        "messages": [{"role": "user", "content": "hi"}],
    })
    assert req.stream is False
    assert req.messages[0].role == "user"
    assert req.messages[0].content == "hi"


def test_request_with_tools_and_reasoning():
    req = ChatCompletionRequest.model_validate({
        "model": "hy3",
        "messages": [
            {"role": "system", "content": "you are a helpful bot"},
            {"role": "user", "content": "weather in paris?"},
        ],
        "stream": True,
        "reasoning_effort": "high",
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather info",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"}
                    },
                    "required": ["location"]
                }
            }
        }],
        "tool_choice": "auto",
    })
    assert req.tools[0].function.name == "get_weather"
    assert req.reasoning_effort == "high"


def test_request_with_tool_history():
    """Multi-turn with prior assistant tool_calls + tool result message."""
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
                        "arguments": "{\"location\":\"paris\"}"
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
    assert len(req.messages) == 4
    assert req.messages[1].tool_calls[0].function.arguments == '{"location":"paris"}'
    assert req.messages[2].role == "tool"
    assert req.messages[2].tool_call_id == "call_1"


def test_chunk_first_role():
    chunk = ChatCompletionChunk.model_validate({
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "hy3",
        "choices": [{
            "index": 0,
            "delta": {"role": "assistant"},
            "finish_reason": None
        }]
    })
    assert chunk.choices[0].delta.role == "assistant"


def test_chunk_content():
    chunk = ChatCompletionChunk.model_validate({
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "hy3",
        "choices": [{
            "index": 0,
            "delta": {"content": "Hello"},
            "finish_reason": None
        }]
    })
    assert chunk.choices[0].delta.content == "Hello"


def test_chunk_tool_call_delta():
    chunk = ChatCompletionChunk.model_validate({
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "hy3",
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"loc"}
                }]
            },
            "finish_reason": None
        }]
    })
    tc = chunk.choices[0].delta.tool_calls[0]
    assert tc.index == 0
    assert tc.function.name == "get_weather"


def test_non_streaming_response():
    resp = ChatCompletionResponse.model_validate({
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "hy3",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Hello!",
                "reasoning_content": "I should greet back."
            },
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
    })
    assert resp.choices[0].message.content == "Hello!"
    assert resp.choices[0].message.reasoning_content == "I should greet back."
    assert resp.usage.total_tokens == 8


def test_model_list():
    ml = ModelList.model_validate({
        "object": "list",
        "data": [{
            "id": "hy3",
            "object": "model",
            "created": 1700000000,
            "owned_by": "tencent"
        }]
    })
    assert ml.data[0].id == "hy3"
    assert ml.data[0].owned_by == "tencent"


if __name__ == "__main__":
    # Run all tests manually when pytest isn't available.
    import sys
    funcs = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in funcs:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except Exception as e:
            print(f"FAIL  {fn.__name__}: {e}")
            failed += 1
    if failed:
        sys.exit(1)
    print(f"\nAll {len(funcs)} tests passed.")
