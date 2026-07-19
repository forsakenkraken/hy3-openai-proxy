# Hy3 OpenAI-Compatible API Proxy + Admin Panel

An OpenAI-compatible HTTP proxy that exposes the **Tencent Hy3** chat model
(hosted on Hugging Face Spaces at
[`tencent/Hy3`](https://huggingface.co/spaces/tencent/Hy3)) as a standard
OpenAI Chat Completions API server — **plus a built-in admin panel** and
**Cloudflare Worker edition** for edge deployment.

Three deployment options included:

| Edition | Runtime | Best for |
|---|---|---|
| **`proxy/`** | Python FastAPI | Local dev, self-hosted, full control |
| **`cloudflare-worker/`** | TypeScript on Cloudflare Workers | Edge deployment, zero ops, low latency |
| **`admin/`** | Next.js 16 + TypeScript | Web UI for testing / monitoring either backend |

Drop-in backend for **OpenClaw**, **Hermes Agent**, **Agent Zero**,
**LangChain**, **vLLM-style clients**, and the **official OpenAI Python SDK**.

---

## What's inside

```
hy3-openai-proxy/
├── proxy/                  # Python FastAPI proxy (self-hosted backend)
│   ├── hy3_proxy/          # Source code
│   ├── tests/              # 51 unit tests + 9 e2e tests
│   ├── Dockerfile          # One-command Docker deploy
│   ├── docker-compose.yml
│   ├── requirements.txt
│   └── .env.example
│
├── cloudflare-worker/      # Cloudflare Worker edition (edge backend)
│   ├── src/
│   │   ├── index.ts        # Hono app, routes, auth
│   │   ├── translator.ts   # OpenAI request → Gradio queue/join
│   │   ├── gradio.ts       # Gradio wire protocol client (no gradio_client!)
│   │   ├── streamer.ts     # Gradio diff events → OpenAI SSE chunks
│   │   └── types.ts
│   ├── wrangler.toml
│   └── README.md           # Cloudflare-specific deploy instructions
│
├── admin/                  # Next.js 16 admin panel (frontend UI)
│   ├── src/
│   │   ├── app/            # Next.js App Router (single-page admin)
│   │   ├── components/admin/   # Dashboard, Playground, Tool Tester, API Ref
│   │   ├── lib/            # Proxy client + TypeScript types
│   │   └── components/ui/  # shadcn/ui component library
│   ├── package.json
│   └── next.config.ts      # /v1/* → localhost:8787 rewrite
│
└── scripts/                # End-to-end test scripts
    ├── e2e_openai_sdk.py   # 9 e2e tests with the real openai SDK (mocked upstream)
    └── e2e_live.py         # Live tests against the real HuggingFace Space
```

---

## Features

### Proxy (backend)
- ✅ `POST /v1/chat/completions` — streaming (SSE) and non-streaming
- ✅ `GET /v1/models` and `GET /v1/models/{id}` — model discovery
- ✅ **Tool / function calling** with proper `finish_reason: "tool_calls"`
- ✅ **Reasoning content** streaming via `delta.reasoning_content`
  (DeepSeek-style, adopted by vLLM / GLM / Qwen3 / Hy3)
- ✅ **`reasoning_effort`** translation (OpenAI's `low|medium|high` →
  Hy3's `no_think|low|high`)
- ✅ **`preserved_thinking`** forced ON for every request — keeps the
  model's chain-of-thought across all turns for maximum reasoning
  continuity
- ✅ Optional bearer-token auth
- ✅ Multi-turn conversations with prior `tool_calls` + `tool` result
  messages pass through transparently
- ✅ `stream_options.include_usage` for token usage in the final chunk
- ✅ Docker / docker-compose ready

### Admin Panel (frontend)
- 📊 **Dashboard** — Live health check (auto-refresh every 15s), latency,
  model info, endpoint inventory, reasoning config display
- 💬 **Chat Playground** — Multi-turn streaming chat with collapsible
  reasoning_content, system prompt editor, reasoning_effort selector,
  stop button, auto-scroll
- 🔧 **Tool Calling Tester** — Editable tools JSON editor, run test
  prompts, see parsed tool_call arguments + usage stats
- 📚 **API Reference** — All endpoints documented with copy-paste
  Python/curl examples

---

## Quickstart

### Option A: Run both with Docker (recommended for production)

```bash
git clone https://github.com/forsakenkraken/hy3-openai-proxy.git
cd hy3-openai-proxy

# Start the proxy
cd proxy
cp .env.example .env
docker compose up -d --build
# Proxy now listening on http://localhost:8787

# In another terminal, start the admin panel
cd ../admin
bun install        # or: npm install
bun run dev        # or: npm run dev
# Admin panel now at http://localhost:3000
```

### Option B: Run both locally (recommended for development)

```bash
git clone https://github.com/forsakenkraken/hy3-openai-proxy.git
cd hy3-openai-proxy

# ─── 1. Start the proxy ────────────────────────────────────────────
cd proxy
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# (Edit .env if you want to change PORT, model name, etc.)
python -m hy3_proxy.server
# → listening on http://localhost:8787

# ─── 2. Start the admin panel (separate terminal) ─────────────────
cd ../admin
bun install        # or: npm install
bun run dev        # or: npm run dev
# → http://localhost:3000
```

Open `http://localhost:3000` in your browser. The dashboard should
show **Proxy online** with a green badge.

---

## Using with the OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(
    api_key="anything",             # ignored unless PROXY_API_KEY is set
    base_url="http://localhost:8787/v1",
)

# Simple chat
r = client.chat.completions.create(
    model="hy3",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(r.choices[0].message.content)
# The reasoning_content is also available (preserved_thinking=True is forced):
print(r.choices[0].message.reasoning_content)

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

## Using with agentic frameworks

### Hermes Agent

```bash
hermes setup \
    --provider custom \
    --base-url http://localhost:8787/v1 \
    --api-key anything \
    --model hy3
```

### OpenClaw

```toml
# ~/.openclaw/config.toml
[model]
provider = "openai"
base_url = "http://localhost:8787/v1"
api_key  = "anything"
model    = "hy3"
```

### Agent Zero

```toml
# models.toml
[hy3]
provider = "openai"
model    = "hy3"
base_url = "http://localhost:8787/v1"
api_key  = "anything"
```

### LangChain

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="hy3",
    base_url="http://localhost:8787/v1",
    api_key="anything",
)
```

---

## Configuration

### Proxy environment variables (`proxy/.env`)

| Variable | Default | Description |
|---|---|---|
| `HY3_SPACE_URL` | `https://tencent-hy3.hf.space` | HuggingFace Space URL |
| `HY3_API_NAME` | `/chat` | Gradio api_name |
| `HY3_MODEL_NAME` | `hy3` | Model name advertised via `/v1/models` |
| `HY3_DEFAULT_REASONING_EFFORT` | `high` | Used when client omits `reasoning_effort` |
| `HY3_DEFAULT_TEMPERATURE` | *(empty)* | Default temperature (empty = upstream default) |
| `HY3_DEFAULT_MAX_TOKENS` | *(empty)* | Default max_tokens (empty = upstream default) |
| `HY3_DEFAULT_TOP_P` | *(empty)* | Default top_p (empty = upstream default) |
| `PORT` | `8787` | TCP port for the proxy |
| `HOST` | `0.0.0.0` | Bind address |
| `PROXY_API_KEY` | *(empty)* | When set, every `/v1/*` request must carry `Authorization: Bearer <key>` |
| `HY3_REQUEST_TIMEOUT` | `300` | Seconds before cancelling a stuck upstream call |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |

### Admin panel

The admin panel expects the proxy to be running on `http://localhost:8787`.
The Next.js dev server proxies `/v1/*` requests to it via the rewrite rule
in `admin/next.config.ts`. To change the proxy port, set the
`HY3_PROXY_PORT` environment variable before starting the admin panel:

```bash
HY3_PROXY_PORT=9000 bun run dev
```

---

## Architecture

```
                ┌──────────────────────────────┐
                │  Admin Panel (Next.js :3000)  │
                │  - Dashboard                  │
                │  - Chat Playground            │
                │  - Tool Tester                │
                │  - API Reference              │
                └────────────┬─────────────────┘
                             │  /v1/* (Next.js rewrite)
                             ▼
                ┌──────────────────────────────┐
                │  FastAPI Proxy  (:8787)       │
                │  /v1/chat/completions         │
                │  /v1/models                   │
                │  /v1/health                   │
                │                               │
                │  translator.py                │
                │  streamer.py                  │
                │  server.py                    │
                └────────────┬─────────────────┘
                             │  gradio_client (HTTP/SSE)
                             ▼
                ┌──────────────────────────────┐
                │  HuggingFace Space            │
                │  tencent/Hy3                  │
                │  gr.api(api_chat, "/chat")    │
                └──────────────────────────────┘
```

### Key design decisions

1. **Cumulative-yield diffing** — Hy3's `api_chat` yields cumulative
   snapshots, not deltas. The streamer module diffs consecutive yields
   to produce token-level SSE chunks, matching OpenAI's streaming format
   exactly.
2. **`preserved_thinking=True` always** — the Space's own UI recommends
   this option for tool-call workflows and disabling it for pure text.
   This proxy forces it ON for ALL workflows to maximize reasoning
   continuity.
3. **`reasoning_effort` translation** — OpenAI's enum is `low|medium|high`;
   Hy3's is `no_think|low|high`. `medium` is mapped to `high`; `no_think`
   is accepted as a Hy3-specific extension.
4. **No silent drops** — `extra="allow"` on all pydantic models means
   new OpenAI parameters pass through without breaking the proxy.
5. **Lazy client** — the `gradio_client.Client` is created once on the
   first request and refreshed every hour (in case the Space cycles).
6. **Next.js rewrite** — admin panel uses Next.js's built-in `rewrites()`
   to forward `/v1/*` to the Python proxy. No CORS configuration needed.

---

## Testing

### Unit tests (mocked upstream)

```bash
cd proxy
PYTHONPATH=. python -m pytest tests/ -v
# → 51 tests, all passing
```

### End-to-end with real OpenAI SDK (mocked upstream)

```bash
cd proxy
PYTHONPATH=. python ../scripts/e2e_openai_sdk.py
# → 9/9 e2e scenarios pass against the real OpenAI Python SDK
```

### Live test against the real HuggingFace Space

> ⚠️ The public Space may be rate-limited, cold-starting, or temporarily
> unavailable. Don't rely on it for CI.

```bash
# Start the proxy
cd proxy && python -m hy3_proxy.server &

# Run live tests
python ../scripts/e2e_live.py
```

### Admin panel lint

```bash
cd admin
bun run lint
```

---

## Known Limitations

- **Latency**: every request goes client → proxy → HF Space → Hy3 upstream.
  Expect 100–500 ms overhead per request on top of the model's own latency.
- **Space cold starts**: HF Spaces sleep when idle; first request after an
  idle period may take 30+ seconds to wake the Space.
- **Concurrency cap**: the Space limits to 64 concurrent `api_chat` calls
  server-wide. Bursty workloads may queue.
- **No real token usage**: Hy3's `api_chat` doesn't expose the upstream's
  `usage` field. We provide a heuristic estimate (1 token ≈ 4 chars) when
  `stream_options.include_usage=true`.
- **No image / multimodal input**: Hy3's backend is text-only; non-text
  content parts in OpenAI requests are silently dropped.

---

## Reverse-engineering notes

This project reverse-engineers the `tencent/Hy3` HuggingFace Space. The
key discovery: **the Space's upstream Hy3 backend already speaks OpenAI
Chat Completions API** — the Space's `core/chat.py` calls
`client.chat.completions.create(**kwargs)` with the standard `openai` SDK.

The Space itself exposes a Gradio `/chat` endpoint via `gr.api(api_chat,
api_name="/chat")`. This proxy calls that endpoint via `gradio_client`
and re-exposes the underlying OpenAI-compatible API surface.

Hy3-specific extensions discovered:
- `reasoning_effort` enum: `"no_think" | "low" | "high"` (not OpenAI's `low|medium|high`)
- `delta.reasoning_content` for chain-of-thought streaming (DeepSeek-style)
- `extra_body={"preserved_thinking": bool}` non-standard extension

See `research/RESEARCH_NOTES.md` (in the original dev workspace) for the
full reverse-engineering writeup.

---

## License

MIT License. The Hy3 model itself is governed by Tencent's own license
terms — see the
[HuggingFace Space](https://huggingface.co/spaces/tencent/Hy3) for
details.

---

## Acknowledgements

- [Tencent Hy3 team](https://huggingface.co/tencent) for the model and the
  original Gradio demo
- [HuggingFace](https://huggingface.co/) for hosting the Space
- [OpenAI](https://openai.com/) for the Chat Completions API spec
- [Gradio](https://gradio.app/) for the `gradio_client` library
- [shadcn/ui](https://ui.shadcn.com/) for the admin panel components
