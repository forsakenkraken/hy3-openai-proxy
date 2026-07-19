# Hy3 OpenAI-Compatible API Proxy — Cloudflare Worker Edition

An OpenAI-compatible HTTP proxy that exposes the **Tencent Hy3** chat model
(hosted on Hugging Face Spaces at
[`tencent/Hy3`](https://huggingface.co/spaces/tencent/Hy3)) as a standard
OpenAI Chat Completions API — **running entirely on Cloudflare Workers'
edge network**.

This is a TypeScript rewrite of the [Python FastAPI proxy](../proxy/) that:

- Runs in ~5 ms cold-start on Cloudflare's edge (vs. ~30s for the Python proxy)
- Has zero servers to manage (no Docker, no HF Space wake-ups for the proxy itself)
- Scales automatically with Cloudflare's traffic
- Costs ~$5/month on the Workers Paid plan (or free for up to 100k req/day)
- Talks **directly** to the HuggingFace Space's Gradio wire protocol (no `gradio_client` dependency)

The Python proxy is still the reference implementation; this Worker is for
when you want edge-deployed, low-latency, zero-ops infrastructure.

---

## Architecture

```
                OpenAI-compatible clients
                (OpenClaw / Hermes / Agent Zero /
                 LangChain / openai SDK / curl)
                            │
                            ▼
            ┌────────────────────────────────────────┐
            │  Cloudflare Worker (TypeScript + Hono)  │
            │  Edge runtime (V8 isolate)              │
            │                                         │
            │  /v1/chat/completions  ── stream + non  │
            │  /v1/models           ── discovery      │
            │  /v1/health           ── liveness       │
            │                                         │
            │  translator.ts  OpenAI req → Gradio     │
            │  gradio.ts      Gradio wire protocol    │
            │  streamer.ts    Gradio diffs → OpenAI   │
            └──────────────────┬─────────────────────┘
                               │  fetch + SSE
                               ▼
            ┌────────────────────────────────────────┐
            │  HuggingFace Space (tencent/Hy3)        │
            │  https://tencent-hy3.hf.space           │
            │                                         │
            │  POST /gradio_api/queue/join            │
            │  GET  /gradio_api/queue/data (SSE)      │
            └────────────────────────────────────────┘
```

### Key design notes

1. **No `gradio_client`** — the Python lib doesn't run in a Worker. We
   reimplement the Gradio wire protocol directly in TypeScript using
   `fetch()` + `ReadableStream`. Two HTTP calls per request:
   - `POST /gradio_api/queue/join` — get an `event_id`
   - `GET /gradio_api/queue/data?session_hash=...` — SSE stream of events

2. **Gradio's native diffs** — the SSE stream sends us diff operations
   (`["append", path, value]`, `["add", path, value]`) instead of
   cumulative snapshots. We apply these directly to a state array,
   producing token-level OpenAI SSE chunks **without needing to diff
   consecutive yields** like the Python proxy does.

3. **`preserved_thinking=True` always** — forced in `translator.ts`
   per the project requirement. CoT is preserved across all turns.

4. **`reasoning_effort` translation** — OpenAI's `low|medium|high` →
   Hy3's `no_think|low|high` (medium maps to high).

5. **Lazy `fn_index` discovery** — pinned to `8` in `wrangler.toml`
   for the current Hy3 Space, but auto-discovers from
   `/gradio_api/info` if the pin is `0`.

---

## Quickstart

### Prerequisites

- A Cloudflare account (free tier works for testing; $5/mo for production)
- Node.js 18+ and `npm` (or `bun`)
- The Wrangler CLI (`npm install -g wrangler` or use `npx wrangler`)

### Local development

```bash
cd cloudflare-worker
npm install
npx wrangler dev
# → http://127.0.0.1:8788
```

Test it:

```bash
# Health check
curl http://127.0.0.1:8788/v1/health

# List models
curl http://127.0.0.1:8788/v1/models

# Chat (non-streaming)
curl http://127.0.0.1:8788/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "hy3",
        "messages": [{"role": "user", "content": "Hello!"}],
        "reasoning_effort": "low"
    }'

# Chat (streaming SSE)
curl -N http://127.0.0.1:8788/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "hy3",
        "messages": [{"role": "user", "content": "Count to 5."}],
        "stream": true
    }'
```

### Deploy to Cloudflare

1. **Login to Cloudflare** (one-time):
   ```bash
   npx wrangler login
   ```

2. **Deploy**:
   ```bash
   npx wrangler deploy
   ```

3. Wrangler prints your Worker URL, e.g.:
   ```
   https://hy3-openai-proxy.<your-subdomain>.workers.dev
   ```

4. **Test the deployed Worker**:
   ```bash
   curl https://hy3-openai-proxy.<your-subdomain>.workers.dev/v1/health
   ```

### Optional: set secrets

Set a bearer-token auth key (so only you can use the Worker):

```bash
npx wrangler secret put PROXY_API_KEY
# (paste your secret key when prompted)
```

After this, every `/v1/*` request must carry `Authorization: Bearer <your-key>`.

To override other defaults:

```bash
npx wrangler secret put HY3_DEFAULT_REASONING_EFFORT   # low | medium | high | no_think
npx wrangler secret put HY3_DEFAULT_TEMPERATURE
npx wrangler secret put HY3_DEFAULT_MAX_TOKENS
npx wrangler secret put HY3_DEFAULT_TOP_P
```

(Or just edit `[vars]` in `wrangler.toml` for non-secret values.)

---

## Using with the OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    api_key="anything",  # or your PROXY_API_KEY if you set one
    base_url="https://hy3-openai-proxy.<your-subdomain>.workers.dev/v1",
)

# Simple chat
r = client.chat.completions.create(
    model="hy3",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(r.choices[0].message.content)
print(r.choices[0].message.reasoning_content)  # preserved_thinking=True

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
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
        }
    }],
)
# r.choices[0].finish_reason == "tool_calls"
# r.choices[0].message.tool_calls[0].function.arguments == '{"location":"Paris"}'
```

---

## Configuration

All settings come from environment variables (set in `wrangler.toml`'s `[vars]`
section, or via `wrangler secret put` for secrets).

| Variable | Default | Description |
|---|---|---|
| `HY3_SPACE_URL` | `https://tencent-hy3.hf.space` | HuggingFace Space URL |
| `HY3_API_NAME` | `/chat` | Gradio api_name (must match what the Space exposes) |
| `HY3_MODEL_NAME` | `hy3` | Model name advertised via `/v1/models` |
| `HY3_DEFAULT_REASONING_EFFORT` | `high` | Used when client omits `reasoning_effort` |
| `HY3_DEFAULT_TEMPERATURE` | *(empty)* | Default temperature (empty = upstream default) |
| `HY3_DEFAULT_MAX_TOKENS` | *(empty)* | Default max_tokens (empty = upstream default) |
| `HY3_DEFAULT_TOP_P` | *(empty)* | Default top_p (empty = upstream default) |
| `HY3_FN_INDEX` | `8` | Gradio fn_index for `/chat`. Set to `0` to auto-discover. |
| `PROXY_API_KEY` | *(empty)* | When set, every `/v1/*` request must carry `Authorization: Bearer <key>` |

---

## Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/chat/completions` | OpenAI Chat Completions (stream + non-stream) |
| `GET` | `/v1/models` | List models |
| `GET` | `/v1/models/:id` | Model detail |
| `GET` | `/v1/health` | Liveness probe |
| `GET` | `/` | Service info |

---

## Cloudflare Workers limits

| Plan | CPU time | Wall-clock | Requests/day |
|---|---|---|---|
| Free | 10 ms | 30s | 100,000 |
| Paid ($5/mo) | 50 ms default, up to 5 min with `cpuLimit` | 30s default, up to 5 min | 10,000,000 |

**Important**: CPU time is NOT wall-clock time. While waiting for the
HuggingFace Space to respond (which can take 5-30 seconds), the Worker
is "asleep" and not consuming CPU time. So even on the free plan, you
can typically serve streaming responses that take 20+ seconds of
wall-clock time, as long as the actual JS computation stays under 10ms.

For production with high traffic, the Paid plan is recommended because:
- Higher CPU limit handles large request/response JSON parsing better
- Higher daily request cap
- No 10ms CPU cap means more headroom for edge cases

---

## Known limitations

- **Space cold starts**: when the HuggingFace Space goes to sleep (idle for
  ~48h), the first request to wake it can take 30+ seconds. The Worker
  itself doesn't sleep — only the upstream Space does.
- **No real token usage**: Hy3 doesn't expose token counts; we estimate
  (1 token ≈ 4 chars) when `stream_options.include_usage=true`.
- **No multimodal input**: Hy3 backend is text-only.
- **Single-concurrency per session_hash**: each request gets a fresh
  `session_hash`, so the Worker doesn't benefit from Gradio's per-session
  event multiplexing. That's fine — the Hy3 Space caps at 64 concurrent
  requests server-wide anyway.

---

## Files

```
cloudflare-worker/
├── src/
│   ├── index.ts          # Hono app, routes, auth middleware
│   ├── types.ts          # OpenAI + Gradio TypeScript types
│   ├── translator.ts     # OpenAI request → Gradio queue/join payload
│   ├── gradio.ts         # Gradio wire protocol (queue/join + queue/data SSE)
│   └── streamer.ts       # Gradio diff events → OpenAI SSE chunks
├── package.json
├── wrangler.toml         # Cloudflare Worker config
├── tsconfig.json
├── .gitignore
└── README.md             # this file
```

---

## Reverse-engineering notes

This Worker reimplements the Gradio wire protocol from scratch in
TypeScript. The key wire-format insights (captured by sniffing real
`gradio_client` traffic):

- **`POST /gradio_api/queue/join`** body:
  ```json
  {
    "data": [message, system_prompt, history, think_level, temperature,
             max_tokens, top_p, preserved_thinking, functions_json_str],
    "fn_index": 8,
    "session_hash": "<uuid>"
  }
  ```
  Returns: `{"event_id": "..."}`

- **`GET /gradio_api/queue/data?session_hash=...`** is an SSE stream.
  Each event has a `msg` field:
  - `estimation` — queue position info (ignore)
  - `process_starts` — model is starting work
  - `process_generating` (first event) — **full snapshot**:
    `output.data = [[content, reasoning, tool_calls, history]]`
  - `process_generating` (subsequent) — **diff operations**:
    `output.data = [[["append", path, value], ["add", path, value], ...]]`
  - `process_completed` — final snapshot
  - `close_stream` — end of stream

- **Diff op paths** index into the data array:
  - `[0]` → content (string)
  - `[1]` → reasoning_content (string)
  - `[2]` → tool_calls array
  - `[2, idx, "function", "arguments"]` → tool_calls[idx].function.arguments
  - `[3]` → history array

See `research/gradio_wire_capture.json` in the original dev workspace for
a captured sample of real events.

---

## License

MIT
