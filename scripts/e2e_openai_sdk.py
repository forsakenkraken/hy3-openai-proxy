"""End-to-end test: spin up the real FastAPI server, point the official
``openai`` Python SDK at it, and verify a battery of scenarios work.

The upstream Hy3 Space is MOCKED (we don't want flaky tests depending
on HuggingFace uptime). We replace ``_get_gradio_client`` with a fake
that yields canned responses — the same fake used in tests/test_server.py.

Run with::

    python scripts/e2e_openai_sdk.py
"""

from __future__ import annotations

import json
import socket
import sys
import time
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import httpx
from openai import OpenAI


# ─── Fake upstream ─────────────────────────────────────────────────────


class _FakeJob:
    def __init__(self, yields: List[Tuple[str, str, List, List]]):
        self._yields = list(yields)
        self._emitted: List[Tuple[str, str, List, List]] = []

    def outputs(self):
        # Pump: each call advances by one (emulating streaming).
        if len(self._emitted) < len(self._yields):
            self._emitted.append(self._yields[len(self._emitted)])
        return list(self._emitted)

    def done(self):
        return len(self._emitted) >= len(self._yields)

    def exception(self):
        return None

    def cancel(self):
        return True


class _FakeGradioClient:
    """Routes different api_chat kwargs to different canned responses."""

    def __init__(self):
        self._routes: List = []
        self._default: List = []

    def submit(self, *args, api_name=None, **kwargs):
        for matcher, yields in self._routes:
            if matcher(kwargs):
                return _FakeJob(yields)
        return _FakeJob(self._default)

    def when(self, matcher, yields):
        self._routes.append((matcher, yields))
        return self

    def default(self, yields):
        self._default = yields
        return self


def _make_simple_yields(text: str) -> List[Tuple[str, str, List, List]]:
    """Split a string into 3-chunk cumulative yields."""
    n = len(text)
    return [
        (text[:n // 3], "", [], []),
        (text[:2 * n // 3], "", [], []),
        (text, "", [], []),
    ]


def _make_tool_call_yields(name: str, args: Dict[str, Any], call_id: str = "call_test"):
    args_str = json.dumps(args)
    half = len(args_str) // 2
    return [
        ("", "", [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": ""},
        }], []),
        ("", "", [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": args_str[:half]},
        }], []),
        ("", "", [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": args_str},
        }], []),
    ]


# ─── Server lifecycle ──────────────────────────────────────────────────


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_for_server(url: str, timeout: float = 15.0) -> bool:
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        try:
            r = httpx.get(url, timeout=1.0)
            if r.status_code == 200:
                return True
        except Exception:
            time.sleep(0.1)
    return False


def main() -> int:
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}/v1"
    root_url = f"http://127.0.0.1:{port}"

    # ─── Build the fake upstream ──────────────────────────────────────
    fake = _FakeGradioClient()
    fake.default(_make_simple_yields("Hello! How can I help you today?"))
    fake.when(
        lambda kw: "weather" in kw.get("message", "").lower(),
        _make_tool_call_yields("get_weather", {"location": "Paris"}, call_id="call_weather"),
    )
    fake.when(
        lambda kw: "think" in kw.get("message", "").lower(),
        [
            ("", "Let me consider...", [], []),
            ("", "Let me consider the question.", [], []),
            ("The answer is 42.", "Let me consider the question.", [], []),
        ],
    )

    # Patch BEFORE importing the server module so the patch takes effect.
    with patch("hy3_proxy.server._get_gradio_client", return_value=fake):
        import threading
        import uvicorn
        from hy3_proxy.server import app

        config = uvicorn.Config(
            app, host="127.0.0.1", port=port, log_level="warning",
        )
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        if not _wait_for_server(root_url):
            print("FAIL: server did not start")
            return 1

        client = OpenAI(api_key="test-key", base_url=base_url)

        results: List[Tuple[str, bool, str]] = []

        def check(name, fn):
            try:
                fn()
                results.append((name, True, "OK"))
                print(f"PASS  {name}")
            except Exception as e:
                import traceback
                traceback.print_exc()
                results.append((name, False, str(e)))
                print(f"FAIL  {name}: {e}")

        # 1. /v1/models
        def t_models():
            models = client.models.list()
            assert len(models.data) == 1
            assert models.data[0].id == "hy3"
            assert models.data[0].owned_by == "tencent"
        check("models.list", t_models)

        # 2. Non-streaming chat
        def t_chat_nonstream():
            r = client.chat.completions.create(
                model="hy3",
                messages=[{"role": "user", "content": "hi"}],
            )
            assert r.object == "chat.completion"
            assert r.model == "hy3"
            assert r.choices[0].message.role == "assistant"
            assert "Hello!" in r.choices[0].message.content
            assert r.choices[0].finish_reason == "stop"
            assert r.usage.total_tokens > 0
        check("chat.completions.create (non-stream)", t_chat_nonstream)

        # 3. Streaming chat
        def t_chat_stream():
            stream = client.chat.completions.create(
                model="hy3",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            )
            chunks = list(stream)
            assert len(chunks) >= 3
            assert chunks[0].choices[0].delta.role == "assistant"
            assert chunks[-1].choices[0].finish_reason == "stop"
            content = "".join(
                c.choices[0].delta.content for c in chunks
                if c.choices[0].delta.content
            )
            assert "Hello!" in content
        check("chat.completions.create (stream)", t_chat_stream)

        # 4. Reasoning content
        def t_reasoning():
            r = client.chat.completions.create(
                model="hy3",
                messages=[{"role": "user", "content": "think about the answer"}],
            )
            assert r.choices[0].message.reasoning_content is not None
            assert "consider" in r.choices[0].message.reasoning_content
            assert r.choices[0].message.content == "The answer is 42."
        check("reasoning_content field", t_reasoning)

        # 5. Tool calling (non-streaming)
        def t_tool_call_nonstream():
            r = client.chat.completions.create(
                model="hy3",
                messages=[{"role": "user", "content": "what is the weather in Paris?"}],
                tools=[{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get current weather for a location",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                            "required": ["location"],
                        },
                    }
                }],
            )
            assert r.choices[0].finish_reason == "tool_calls"
            tc = r.choices[0].message.tool_calls[0]
            assert tc.id == "call_weather"
            assert tc.function.name == "get_weather"
            assert isinstance(tc.function.arguments, str)
            args = json.loads(tc.function.arguments)
            assert args == {"location": "Paris"}
        check("tool calling (non-stream)", t_tool_call_nonstream)

        # 6. Tool calling (streaming)
        def t_tool_call_stream():
            stream = client.chat.completions.create(
                model="hy3",
                messages=[{"role": "user", "content": "weather please"}],
                stream=True,
                tools=[{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object", "properties": {}},
                    }
                }],
            )
            chunks = list(stream)
            assert chunks[-1].choices[0].finish_reason == "tool_calls"
            arg_fragments = []
            for c in chunks:
                if c.choices[0].delta.tool_calls:
                    for tc in c.choices[0].delta.tool_calls:
                        if tc.function and tc.function.arguments:
                            arg_fragments.append(tc.function.arguments)
            full_args = "".join(arg_fragments)
            args = json.loads(full_args)
            assert args == {"location": "Paris"}
        check("tool calling (stream)", t_tool_call_stream)

        # 7. Multi-turn with tool result
        def t_multi_turn():
            r1 = client.chat.completions.create(
                model="hy3",
                messages=[{"role": "user", "content": "weather please"}],
                tools=[{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object", "properties": {}},
                    }
                }],
            )
            tc = r1.choices[0].message.tool_calls[0]
            # Second turn: the user message is now "thanks" (not "weather")
            # so it routes to the default canned response, NOT another tool call.
            r2 = client.chat.completions.create(
                model="hy3",
                messages=[
                    {"role": "user", "content": "weather please"},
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
                        "content": "sunny, 22C",
                    },
                    {"role": "user", "content": "thanks"},
                ],
            )
            assert r2.choices[0].finish_reason == "stop"
            assert r2.choices[0].message.content
        check("multi-turn tool calling", t_multi_turn)

        # 8. reasoning_effort=medium → maps to high
        def t_reasoning_effort_medium():
            r = client.chat.completions.create(
                model="hy3",
                messages=[{"role": "user", "content": "hi"}],
                reasoning_effort="medium",
            )
            assert r.choices[0].message.content
        check("reasoning_effort=medium (mapped to high)", t_reasoning_effort_medium)

        # 9. stream_options.include_usage
        def t_stream_usage():
            stream = client.chat.completions.create(
                model="hy3",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
                stream_options={"include_usage": True},
            )
            chunks = list(stream)
            usage_chunks = [c for c in chunks if c.usage]
            assert len(usage_chunks) >= 1
            assert usage_chunks[-1].usage.total_tokens > 0
        check("stream_options.include_usage", t_stream_usage)

        # ─── Summary ─────────────────────────────────────────────────
        passed = sum(1 for _, ok, _ in results if ok)
        total = len(results)
        print()
        print("=" * 60)
        print(f"E2E RESULTS: {passed}/{total} passed")
        print("=" * 60)
        for name, ok, msg in results:
            mark = "PASS" if ok else "FAIL"
            print(f"  [{mark}] {name}")
            if not ok:
                print(f"         {msg}")
        return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
