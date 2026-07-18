"""Live end-to-end test against the REAL HuggingFace Space.

Unlike scripts/e2e_openai_sdk.py (which mocks the upstream), this
script hits the real https://tencent-hy3.hf.space. Run with::

    python scripts/e2e_live.py

Expects the proxy server to be running on http://127.0.0.1:8787.
"""

from __future__ import annotations

import json
import sys

from openai import OpenAI


BASE_URL = "http://127.0.0.1:8787/v1"


def main() -> int:
    client = OpenAI(api_key="test", base_url=BASE_URL)
    results = []

    def check(name, fn):
        try:
            fn()
            results.append((name, True, "OK"))
            print(f"PASS  {name}")
        except Exception as e:
            results.append((name, False, str(e)))
            print(f"FAIL  {name}: {e}")

    # 1. models.list
    def t_models():
        m = client.models.list()
        assert m.data[0].id == "hy3"
    check("models.list", t_models)

    # 2. Non-streaming chat
    def t_chat():
        r = client.chat.completions.create(
            model="hy3",
            messages=[{"role": "user", "content": "Reply with the single word: pong"}],
            reasoning_effort="low",
        )
        assert r.choices[0].finish_reason == "stop"
        assert r.choices[0].message.content
        # Reasoning should be present (preserved_thinking=True is forced)
        assert r.choices[0].message.reasoning_content is not None
    check("chat (non-stream, real Hy3)", t_chat)

    # 3. Streaming chat
    def t_stream():
        chunks = list(client.chat.completions.create(
            model="hy3",
            messages=[{"role": "user", "content": "Say hi in one word."}],
            stream=True,
            reasoning_effort="low",
        ))
        assert len(chunks) >= 3
        assert chunks[0].choices[0].delta.role == "assistant"
        assert chunks[-1].choices[0].finish_reason == "stop"
        # Reconstruct content
        content = "".join(c.choices[0].delta.content for c in chunks if c.choices[0].delta.content)
        assert content, "no content streamed"
    check("chat (stream, real Hy3)", t_stream)

    # 4. Tool calling (non-streaming)
    def t_tool():
        r = client.chat.completions.create(
            model="hy3",
            messages=[{"role": "user", "content": "What's the weather in Tokyo?"}],
            tools=[{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                }
            }],
            reasoning_effort="low",
        )
        assert r.choices[0].finish_reason == "tool_calls"
        tc = r.choices[0].message.tool_calls[0]
        assert tc.function.name == "get_weather"
        # arguments must be a JSON-encoded STRING
        assert isinstance(tc.function.arguments, str)
        args = json.loads(tc.function.arguments)
        assert "Tokyo" in args.get("location", "") or "tokyo" in args.get("location", "").lower()
    check("tool calling (non-stream, real Hy3)", t_tool)

    # 5. Tool calling (streaming)
    def t_tool_stream():
        chunks = list(client.chat.completions.create(
            model="hy3",
            messages=[{"role": "user", "content": "What's the weather in Berlin?"}],
            stream=True,
            tools=[{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                }
            }],
            reasoning_effort="low",
        ))
        assert chunks[-1].choices[0].finish_reason == "tool_calls"
        # Collect argument fragments
        arg_fragments = []
        for c in chunks:
            if c.choices[0].delta.tool_calls:
                for tc in c.choices[0].delta.tool_calls:
                    if tc.function and tc.function.arguments:
                        arg_fragments.append(tc.function.arguments)
        full_args = "".join(arg_fragments)
        args = json.loads(full_args)
        assert "Berlin" in args.get("location", "") or "berlin" in args.get("location", "").lower()
    check("tool calling (stream, real Hy3)", t_tool_stream)

    # 6. Multi-turn (tool result → final reply)
    def t_multi_turn():
        r1 = client.chat.completions.create(
            model="hy3",
            messages=[{"role": "user", "content": "What's the weather in Madrid?"}],
            tools=[{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                }
            }],
            reasoning_effort="low",
        )
        tc = r1.choices[0].message.tool_calls[0]
        r2 = client.chat.completions.create(
            model="hy3",
            messages=[
                {"role": "user", "content": "What's the weather in Madrid?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        }
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": "Sunny, 24°C",
                },
                {"role": "user", "content": "Thanks, summarize in one sentence."},
            ],
            reasoning_effort="low",
        )
        assert r2.choices[0].finish_reason == "stop"
        assert r2.choices[0].message.content
    check("multi-turn with tool result", t_multi_turn)

    # ─── Summary ─────────────────────────────────────────────────────
    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print()
    print("=" * 60)
    print(f"LIVE E2E RESULTS: {passed}/{total} passed")
    print("=" * 60)
    for name, ok, msg in results:
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {name}")
        if not ok:
            print(f"         {msg}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
