"""End-to-end tests for the FastAPI server (with mocked upstream).

These tests stub out the gradio_client.Client so we don't hit the real
HuggingFace Space. They verify the full request→translate→stream→SSE
pipeline produces correct OpenAI-compatible output.
"""

import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from hy3_proxy import server as server_module
from hy3_proxy.server import create_app


# ─── Helpers ────────────────────────────────────────────────────────────


class _FakeJob:
    """Mimics gradio_client.Job just enough for our iterator.

    Yields the supplied list of (content, reasoning, tool_calls, history)
    tuples one at a time as ``job.outputs`` grows.
    """

    def __init__(self, yields):
        self._yields = list(yields)
        self._emitted = []
        self._exc = None

    def outputs(self):
        return list(self._emitted)

    def done(self):
        return len(self._emitted) >= len(self._yields)

    def exception(self):
        return self._exc

    def cancel(self):
        return True

    def _advance(self):
        """Push the next yield into the emitted list (called by the fake thread)."""
        if len(self._emitted) < len(self._yields):
            self._emitted.append(self._yields[len(self._emitted)])


def _patch_client_with_yields(yields):
    """Patch _get_gradio_client to return a Client whose submit() returns a FakeJob.

    Each call to ``submit`` returns a new FakeJob whose outputs grow
    by one entry per polling iteration. We do this by intercepting the
    submit call and having the iterator pump ``_advance()`` on each poll.
    """
    fake_client = MagicMock()

    def fake_submit(*args, **kwargs):
        job = _FakeJob(yields)
        # Each time .outputs() is called, advance by one — emulating streaming.
        original_outputs = job.outputs

        def pumping_outputs():
            # First return current state, then advance by one for next call.
            current = original_outputs()
            if len(current) < len(job._yields):
                job._advance()
            return current

        # Pump once to populate the first yield (so the iterator sees progress).
        job._advance()
        job.outputs = pumping_outputs
        return job

    fake_client.submit = fake_submit
    return patch.object(server_module, "_get_gradio_client", return_value=fake_client)


# ─── Tests ──────────────────────────────────────────────────────────────


@pytest.fixture
def client():
    app = create_app()
    return TestClient(app)


def test_root_endpoint(client):
    resp = client.get("/")
    assert resp.status_code == 200
    data = resp.json()
    assert data["service"] == "hy3-openai-proxy"
    assert any("chat/completions" in e for e in data["endpoints"])


def test_health_endpoint(client):
    resp = client.get("/v1/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_models_endpoint(client):
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "list"
    assert len(data["data"]) == 1
    assert data["data"][0]["id"] == "hy3"
    assert data["data"][0]["owned_by"] == "tencent"


def test_models_detail_endpoint(client):
    resp = client.get("/v1/models/hy3")
    assert resp.status_code == 200
    assert resp.json()["id"] == "hy3"

    resp = client.get("/v1/models/nonexistent")
    assert resp.status_code == 404


def test_non_streaming_simple_response(client):
    """Non-streaming chat completion with a single content response."""
    yields = [("Hello!", "", [], [{"role": "user", "content": "hi"}])]
    with _patch_client_with_yields(yields):
        resp = client.post("/v1/chat/completions", json={
            "model": "hy3",
            "messages": [{"role": "user", "content": "hi"}],
        })
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "chat.completion"
    assert data["model"] == "hy3"
    assert data["choices"][0]["message"]["content"] == "Hello!"
    assert data["choices"][0]["message"]["role"] == "assistant"
    assert data["choices"][0]["finish_reason"] == "stop"
    assert data["usage"]["total_tokens"] > 0


def test_non_streaming_with_reasoning(client):
    yields = [("42", "thinking about it...", [], [])]
    with _patch_client_with_yields(yields):
        resp = client.post("/v1/chat/completions", json={
            "model": "hy3",
            "messages": [{"role": "user", "content": "what is the answer?"}],
            "reasoning_effort": "high",
        })
    data = resp.json()
    assert data["choices"][0]["message"]["content"] == "42"
    assert data["choices"][0]["message"]["reasoning_content"] == "thinking about it..."


def test_non_streaming_tool_calls(client):
    """Tool calls in the response get the proper finish_reason."""
    tc = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"location":"paris"}'},
    }
    yields = [("", "", [tc], [])]
    with _patch_client_with_yields(yields):
        resp = client.post("/v1/chat/completions", json={
            "model": "hy3",
            "messages": [{"role": "user", "content": "weather in paris?"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {}},
                }
            }],
        })
    data = resp.json()
    assert data["choices"][0]["finish_reason"] == "tool_calls"
    tool_call = data["choices"][0]["message"]["tool_calls"][0]
    assert tool_call["id"] == "call_1"
    assert tool_call["function"]["name"] == "get_weather"
    # arguments must be a JSON-encoded STRING
    assert isinstance(tool_call["function"]["arguments"], str)
    assert json.loads(tool_call["function"]["arguments"]) == {"location": "paris"}


def test_streaming_simple_response(client):
    """Streaming chat completion emits proper SSE chunks."""
    yields = [
        ("Hel", "", [], []),
        ("Hello", "", [], []),
        ("Hello!", "", [], []),
    ]
    with _patch_client_with_yields(yields):
        resp = client.post("/v1/chat/completions", json={
            "model": "hy3",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        })
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers.get("content-type", "")

    # Parse the SSE stream
    chunks = []
    for line in resp.text.split("\n"):
        if line.startswith("data: "):
            payload = line[len("data: "):].strip()
            if payload == "[DONE]":
                chunks.append("[DONE]")
            else:
                chunks.append(json.loads(payload))

    # Expected: role, "Hel", "lo", "!", finish_reason=stop, [DONE]
    assert chunks[-1] == "[DONE]"
    finish_chunk = [c for c in chunks if c != "[DONE]" and c["choices"][0].get("finish_reason")][0]
    assert finish_chunk["choices"][0]["finish_reason"] == "stop"

    content_deltas = [
        c["choices"][0]["delta"]["content"]
        for c in chunks
        if c != "[DONE]" and c["choices"][0]["delta"].get("content")
    ]
    assert content_deltas == ["Hel", "lo", "!"]


def test_streaming_with_tool_calls(client):
    """Tool calls stream correctly with proper finish_reason."""
    yields = [
        ("", "", [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": ""},
        }], []),
        ("", "", [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"loc'},
        }], []),
        ("", "", [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"location":"paris"}'},
        }], []),
    ]
    with _patch_client_with_yields(yields):
        resp = client.post("/v1/chat/completions", json={
            "model": "hy3",
            "messages": [{"role": "user", "content": "weather?"}],
            "stream": True,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {}},
                }
            }],
        })

    chunks = []
    for line in resp.text.split("\n"):
        if line.startswith("data: "):
            payload = line[len("data: "):].strip()
            if payload == "[DONE]":
                chunks.append("[DONE]")
            else:
                chunks.append(json.loads(payload))

    # finish_reason must be "tool_calls" (not "stop")
    finish_chunk = [c for c in chunks if c != "[DONE]" and c["choices"][0].get("finish_reason")][0]
    assert finish_chunk["choices"][0]["finish_reason"] == "tool_calls"

    # Collect tool_call deltas
    tc_deltas = []
    for c in chunks:
        if c == "[DONE]":
            continue
        d = c["choices"][0]["delta"]
        if "tool_calls" in d:
            tc_deltas.extend(d["tool_calls"])

    # First delta has id + name
    assert tc_deltas[0]["id"] == "call_1"
    assert tc_deltas[0]["function"]["name"] == "get_weather"
    assert tc_deltas[0]["function"]["arguments"] == ""

    # Subsequent deltas carry argument fragments
    arg_fragments = [d["function"]["arguments"] for d in tc_deltas[1:]]
    assert arg_fragments == ['{"loc', 'ation":"paris"}']


def test_invalid_request_no_user_message(client):
    """Requests without a user message get a 400."""
    resp = client.post("/v1/chat/completions", json={
        "model": "hy3",
        "messages": [{"role": "system", "content": "sys"}],
    })
    assert resp.status_code == 400
    data = resp.json()
    assert "error" in data
    assert "non-empty" in data["error"]["message"]


def test_multi_turn_with_tool_history(client):
    """Multi-turn conversation with prior tool_calls passes through."""
    yields = [("Tomorrow looks sunny too.", "", [], [])]
    with _patch_client_with_yields(yields):
        resp = client.post("/v1/chat/completions", json={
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
    assert resp.status_code == 200
    data = resp.json()
    assert data["choices"][0]["message"]["content"] == "Tomorrow looks sunny too."


if __name__ == "__main__":
    import sys
    funcs = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in funcs:
        try:
            # Need a fixture-aware runner — fall back to pytest.
            print(f"SKIP  {fn.__name__} (use pytest)")
        except Exception as e:
            print(f"FAIL  {fn.__name__}: {e}")
            failed += 1
    sys.exit(0)
