// Hy3 OpenAI-Compatible API Proxy — Cloudflare Worker entry point.
//
// Endpoints:
//   POST /v1/chat/completions    streaming + non-streaming chat
//   GET  /v1/models              list available models
//   GET  /v1/models/:id          model detail
//   GET  /v1/health              liveness probe
//   GET  /                       service info
//
// All /v1/* routes are optionally gated by bearer-token auth when
// env.PROXY_API_KEY is set.

import { Hono } from "hono";
import { stream } from "hono/streaming";

import type { Env, OpenAIChatRequest, OpenAIError } from "./types";
import { translateRequest } from "./translator";
import { joinGradioQueue, streamGradioEvents, discoverFnIndex } from "./gradio";
import { streamOpenAIChunks, buildNonStreamingResponse } from "./streamer";

const app = new Hono<{ Bindings: Env }>();

// ─── Optional bearer auth ──────────────────────────────────────────────

app.use("/v1/*", async (c, next) => {
  const expected = c.env.PROXY_API_KEY;
  if (!expected) return next();
  const auth = c.req.header("Authorization") || "";
  if (!auth.startsWith("Bearer ")) {
    return c.json<OpenAIError>(
      { error: { message: "missing bearer token", type: "invalid_request_error" } },
      401,
    );
  }
  const token = auth.slice(7).trim();
  if (token !== expected) {
    return c.json<OpenAIError>(
      { error: { message: "invalid bearer token", type: "invalid_request_error" } },
      401,
    );
  }
  return next();
});

// ─── Resolve fn_index (cached on the global scope per isolate) ─────────

let _cachedFnIndex: number | null = null;

async function getFnIndex(env: Env): Promise<number> {
  if (_cachedFnIndex !== null) return _cachedFnIndex;
  const pinned = parseInt(env.HY3_FN_INDEX || "0", 10);
  if (pinned > 0) {
    _cachedFnIndex = pinned;
    return pinned;
  }
  // Auto-discover from /gradio_api/info (slower, runs once per isolate).
  _cachedFnIndex = await discoverFnIndex(env.HY3_SPACE_URL, env.HY3_API_NAME);
  return _cachedFnIndex;
}

// ─── Routes ────────────────────────────────────────────────────────────

app.get("/", (c) =>
  c.json({
    service: "hy3-openai-proxy-worker",
    version: "0.1.0",
    endpoints: [
      "POST /v1/chat/completions",
      "GET  /v1/models",
      "GET  /v1/health",
    ],
    model: c.env.HY3_MODEL_NAME,
    upstream: c.env.HY3_SPACE_URL,
  }),
);

app.get("/v1/health", (c) =>
  c.json({ status: "ok", upstream: c.env.HY3_SPACE_URL }),
);

app.get("/v1/models", (c) =>
  c.json({
    object: "list",
    data: [
      {
        id: c.env.HY3_MODEL_NAME,
        object: "model",
        created: Math.floor(Date.now() / 1000),
        owned_by: "tencent",
      },
    ],
  }),
);

app.get("/v1/models/:id", (c) => {
  const id = c.req.param("id");
  if (id !== c.env.HY3_MODEL_NAME) {
    return c.json<OpenAIError>(
      { error: { message: `model '${id}' not found`, type: "invalid_request_error" } },
      404,
    );
  }
  return c.json({
    id: c.env.HY3_MODEL_NAME,
    object: "model",
    created: Math.floor(Date.now() / 1000),
    owned_by: "tencent",
  });
});

// ─── /v1/chat/completions ──────────────────────────────────────────────

app.post("/v1/chat/completions", async (c) => {
  let req: OpenAIChatRequest;
  try {
    req = (await c.req.json()) as OpenAIChatRequest;
  } catch {
    return c.json<OpenAIError>(
      { error: { message: "invalid JSON body", type: "invalid_request_error" } },
      400,
    );
  }

  // Translate to Gradio queue/join payload.
  let fnIndex: number;
  try {
    fnIndex = await getFnIndex(c.env);
  } catch (e) {
    return c.json<OpenAIError>(
      {
        error: {
          message: `failed to discover fn_index: ${(e as Error).message}`,
          type: "internal_error",
        },
      },
      502,
    );
  }

  let payload;
  try {
    payload = translateRequest(req, c.env, fnIndex);
  } catch (e) {
    return c.json<OpenAIError>(
      { error: { message: (e as Error).message, type: "invalid_request_error" } },
      400,
    );
  }

  // Join the Gradio queue.
  let eventId: string;
  try {
    eventId = await joinGradioQueue(c.env.HY3_SPACE_URL, payload);
  } catch (e) {
    return c.json<OpenAIError>(
      {
        error: {
          message: `upstream queue/join failed: ${(e as Error).message}`,
          type: "upstream_error",
        },
      },
      502,
    );
  }

  // Open the SSE stream from Gradio.
  const events = streamGradioEvents(
    c.env.HY3_SPACE_URL,
    payload.session_hash,
    eventId,
  );

  const includeUsage =
    !!req.stream_options && !!req.stream_options.include_usage;

  // ─── Streaming response ───────────────────────────────────────────
  if (req.stream) {
    const model = c.env.HY3_MODEL_NAME;
    c.header("Content-Type", "text/event-stream");
    c.header("Cache-Control", "no-cache");
    c.header("Connection", "keep-alive");
    c.header("X-Accel-Buffering", "no");
    return stream(c, async (s) => {
      for await (const line of streamOpenAIChunks(events, { model, includeUsage })) {
        await s.write(line);
      }
    });
  }

  // ─── Non-streaming response ───────────────────────────────────────
  try {
    const resp = await buildNonStreamingResponse(events, c.env.HY3_MODEL_NAME);
    return c.json(resp);
  } catch (e) {
    return c.json<OpenAIError>(
      {
        error: {
          message: `upstream stream failed: ${(e as Error).message}`,
          type: "upstream_error",
        },
      },
      502,
    );
  }
});

// ─── 404 catch-all ─────────────────────────────────────────────────────

app.all("*", (c) =>
  c.json<OpenAIError>(
    { error: { message: `not found: ${c.req.method} ${c.req.path}`, type: "not_found" } },
    404,
  ),
);

export default app;
