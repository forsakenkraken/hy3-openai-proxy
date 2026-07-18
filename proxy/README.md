# Hy3 OpenAI-Compatible API Proxy

An OpenAI-compatible HTTP proxy that exposes the **Tencent Hy3** chat
model (hosted on Hugging Face Spaces at
[`tencent/Hy3`](https://huggingface.co/spaces/tencent/Hy3)) as a
standard OpenAI Chat Completions API server.

Drop-in backend for **OpenClaw**, **Hermes Agent**, **Agent Zero**,
**LangChain**, **vLLM-style clients**, and the **official OpenAI Python SDK**.

---

## Features

- ✅ `POST /v1/chat/completions` — streaming (SSE) and non-streaming
- ✅ `GET /v1/models` and `GET /v1/models/{id}` — model discovery
- ✅ **Tool / function calling** with proper `finish_reason: "tool_calls"`
- ✅ **Reasoning content** streaming via `delta.reasoning_content`
  (DeepSeek-style, adopted by vLLM / GLM / Qwen3 / Hy3)
- ✅ **`reasoning_effort`** translation (OpenAI's `low|medium|high` →
  Hy3's `no_think|low|high`)
- ✅ **`preserved_thinking`** forced ON for every request — keeps the
  model's chain-of-thought across all turns for maximum reasoning
  continuity (per the Space's own recommendation for tool-call workflows,
  extended to ALL workflows here)
- ✅ Optional bearer-token auth
- ✅ Multi-turn conversations with prior `tool_calls` + `tool` result
  messages pass through transparently
- ✅ `stream_options.include_usage` for token usage in the final chunk
- ✅ Docker / docker-compose ready

---

## Quickstart

### Local

```bash
# 1. Install deps
pip install -r requirements.txt

# 2. Configure env (defaults point at the public tencent/Hy3 Space)
cp .env.example .env
# Optional: edit .env to change PORT, model name, set PROXY_API_KEY, etc.

# 3. Run
python -m hy3_proxy.server
# → listening on http://0.0.0.0:8787
```

### Docker

```bash
cp .env.example .env
docker compose up -d --build
# → listening on http://localhost:8787
```

---

## Using with the OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(
    api_key="anything",             # ignored unless you set PROXY_API_KEY
    base_url="http://localhost:8787/v1",
)

# Simple chat
r = client.chat.completions.create(
    model="hy3",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(r.choices[0].message.content)

# Streaming
for chunk in client.chat.completions.create(
    model="hy3",
    messages=[{"role": "user", "content": "Tell me a story."}],
    stream=True,
):
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)

# Tool calling
r = client.chat.completions.create(
    model="hy3",
    messages=[{"role": "user", "content": "What's the weather in Paris?"}],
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
# r.choices[0].finish_reason == "tool_calls"
# r.choices[0].message.tool_calls[0].function.name == "get_weather"
# r.choices[0].message.tool_calls[0].function.arguments == '{"location":"Paris"}'
```

---

## Using with Hermes Agent

```bash
hermes setup \
    --provider custom \
    --base-url http://localhost:8787/v1 \
    --api-key anything \
    --model hy3
```

## Using with OpenClaw

```bash
# In your OpenClaw config (typically ~/.openclaw/config.toml)
[model]
provider = "openai"
base_url = "http://localhost:8787/v1"
api_key  = "anything"
model    = "hy3"
```

## Using with Agent Zero

Add to your Agent Zero `models.toml`:

```toml
[hy3]
provider = "openai"
model    = "hy3"
base_url = "http://localhost:8787/v1"
api_key  = "anything"
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `HY3_SPACE_URL` | `https://tencent-hy3.hf.space` | HuggingFace Space URL |
| `HY3_API_NAME` | `/chat` | Gradio api_name (registered via `gr.api` in the Space) |
| `HY3_MODEL_NAME` | `hy3` | Model name advertised via `/v1/models` |
| `HY3_DEFAULT_REASONING_EFFORT` | `high` | Used when the client doesn't specify `reasoning_effort` |
| `HY3_DEFAULT_TEMPERATURE` | *(empty)* | Used when client omits `temperature`. Empty = upstream default |
| `HY3_DEFAULT_MAX_TOKENS` | *(empty)* | Used when client omits `max_tokens`. Empty = upstream default |
| `HY3_DEFAULT_TOP_P` | *(empty)* | Used when client omits `top_p`. Empty = upstream default |
| `PORT` | `8787` | TCP port |
| `HOST` | `0.0.0.0` | Bind address |
| `PROXY_API_KEY` | *(empty)* | When set, every `/v1/*` request must carry `Authorization: Bearer <key>` |
| `HY3_REQUEST_TIMEOUT` | `300` | Seconds before the proxy cancels a stuck upstream call |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |

---

## Architecture

```
                OpenAI-compatible clients
                (OpenClaw / Hermes / Agent Zero /
                 LangChain / openai SDK / curl)
                            │
                            ▼
            ┌────────────────────────────────────────┐
            │  FastAPI Proxy  (hy3_proxy/)            │
            │                                         │
            │  /v1/chat/completions  ── stream + non  │
            │  /v1/models           ── discovery      │
            │                                         │
            │  translator.py  OpenAI req → api_chat   │
            │  streamer.py    cumulative → SSE deltas │
            │  server.py      FastAPI routes + auth   │
            └──────────────────┬─────────────────────┘
                               │  gradio_client (HTTP/SSE)
                               ▼
            ┌────────────────────────────────────────┐
            │  HuggingFace Space (tencent/Hy3)        │
            │  https://tencent-hy3.hf.space           │
            │                                         │
            │  gr.api(api_chat, api_name="/chat")     │
            │  → Iterator[(content, reasoning,        │
            │             tool_calls, history)]        │
            └────────────────────────────────────────┘
```

### Key design decisions

1. **Cumulative-yield diffing** — Hy3's `api_chat` yields cumulative
   snapshots, not deltas. The streamer module diffs consecutive yields
   to produce token-level SSE chunks, matching OpenAI's streaming format
   exactly.
2. **`preserved_thinking=True` always** — the Space's own UI recommends
   this option for tool-call workflows and disabling it for pure text.
   This proxy forces it ON for ALL workflows to maximize reasoning
   continuity, per the project requirement.
3. **`reasoning_effort` translation** — OpenAI's enum is `low|medium|high`;
   Hy3's is `no_think|low|high`. `medium` is mapped to `high`; `no_think`
   is accepted as a Hy3-specific extension.
4. **No silent drops** — `extra="allow"` on all pydantic models means
   new OpenAI parameters pass through without breaking the proxy.
5. **Lazy client** — the `gradio_client.Client` is created once on the
   first request and refreshed every hour (in case the Space cycles).

---

## Testing

### Unit tests (mocked upstream)

```bash
PYTHONPATH=. python -m pytest tests/ -v
# → 51 tests, all passing
```

### End-to-end (real OpenAI SDK, mocked upstream)

```bash
PYTHONPATH=. python scripts/e2e_openai_sdk.py
# → 9/9 e2e scenarios pass against the real OpenAI Python SDK
```

### Live test against the real HF Space

> ⚠️ The public Space may be rate-limited, cold-starting, or temporarily
> unavailable. Don't rely on it for CI.

```bash
# Start the proxy
python -m hy3_proxy.server &

# Make a real request
curl http://localhost:8787/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "hy3",
        "messages": [{"role": "user", "content": "Hello!"}],
        "stream": true
    }'
```

---

## Known Limitations

- **Latency**: every request goes client → proxy → HF Space → Hy3 upstream.
  Expect 100–500 ms overhead per request on top of the model's own latency.
- **Space cold starts**: HF Spaces sleep when idle; first request after a
  idle period may take 30+ seconds to wake the Space.
- **Concurrency cap**: the Space limits to 64 concurrent `api_chat` calls
  server-wide. Bursty workloads may queue.
- **No real token usage**: Hy3's `api_chat` doesn't expose the upstream's
  `usage` field. We provide a heuristic estimate (1 token ≈ 4 chars) when
  `stream_options.include_usage=true`.
- **No image / multimodal input**: Hy3's backend is text-only; non-text
  content parts in OpenAI requests are silently dropped.

---

## License

This proxy code is released under the MIT license. The Hy3 model itself
is governed by Tencent's own license terms — see the
[HuggingFace Space](https://huggingface.co/spaces/tencent/Hy3) for
details.
