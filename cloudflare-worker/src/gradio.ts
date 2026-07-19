// Low-level Gradio wire-protocol client for Cloudflare Workers.
//
// Reimplements what `gradio_client` does in Python, but using Web fetch +
// ReadableStream. Two calls per request:
//
// 1. POST /gradio_api/queue/join
//      Body: { data: [...], fn_index, session_hash }
//      Returns: { event_id: "..." }
//
// 2. GET /gradio_api/queue/data?session_hash=...
//      SSE stream of events for this session. We read it incrementally,
//      parse each `data: {...}\n\n` line, and yield GradioSSEEvent objects.
//
// The first `process_generating` event for our event_id contains a full
// SNAPSHOT of the api_chat tuple. Subsequent events contain DIFF OPERATIONS
// (["append", path, value], ["add", path, value], etc.) that we apply
// incrementally to keep our state in sync with what the upstream api_chat
// generator is yielding.

import type { GradioSSEEvent, GradioJoinPayload } from "./types";

/** Join the queue — POST to /gradio_api/queue/join and get an event_id back. */
export async function joinGradioQueue(
  spaceUrl: string,
  payload: GradioJoinPayload,
  timeoutMs = 30000,
): Promise<string> {
  const url = `${spaceUrl.replace(/\/$/, "")}/gradio_api/queue/join`;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const r = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "User-Agent": "hy3-openai-proxy-worker/0.1",
      },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    if (r.status === 503) {
      throw new Error("Upstream Gradio queue is full (503). Please retry.");
    }
    if (!r.ok) {
      const text = await r.text().catch(() => "");
      throw new Error(`queue/join failed: ${r.status} ${text.slice(0, 200)}`);
    }
    const body = (await r.json()) as { event_id?: string; error?: string };
    if (!body.event_id) {
      throw new Error(
        `queue/join returned no event_id: ${body.error || JSON.stringify(body)}`,
      );
    }
    return body.event_id;
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Subscribe to the queue/data SSE stream. Yields parsed events.
 *
 * Stops after `close_stream` or when the stream ends.
 */
export async function* streamGradioEvents(
  spaceUrl: string,
  sessionHash: string,
  ourEventId: string,
  timeoutMs = 300_000,
): AsyncGenerator<GradioSSEEvent, void, unknown> {
  const url = `${spaceUrl.replace(/\/$/, "")}/gradio_api/queue/data?session_hash=${encodeURIComponent(sessionHash)}`;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const r = await fetch(url, {
      headers: {
        Accept: "text/event-stream",
        "User-Agent": "hy3-openai-proxy-worker/0.1",
      },
      signal: controller.signal,
    });
    if (!r.ok || !r.body) {
      throw new Error(`queue/data fetch failed: ${r.status}`);
    }
    const reader = r.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let sawCloseStream = false;

    while (!sawCloseStream) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      // SSE events are separated by \n\n
      while (true) {
        const idx = buffer.indexOf("\n\n");
        if (idx === -1) break;
        const eventBlock = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);

        for (const line of eventBlock.split("\n")) {
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (!payload) continue;
          try {
            const evt = JSON.parse(payload) as GradioSSEEvent;
            // Heartbeat / queue_full / close_stream are global; others carry an event_id.
            if (evt.msg === "close_stream") {
              sawCloseStream = true;
              yield evt;
              break;
            }
            // Only forward events for OUR event_id (Gradio multiplexes events
            // for all in-flight requests on the same session_hash — but since
            // we generate a fresh session_hash per request, all events here
            // are ours anyway. Defensive check just in case).
            if (evt.event_id && evt.event_id !== ourEventId) continue;
            yield evt;
          } catch {
            // Malformed JSON — skip the line.
          }
        }
      }
    }
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Discover the fn_index for a given api_name by querying /gradio_api/info.
 *
 * Used as a fallback when HY3_FN_INDEX isn't pinned in env. The Hy3 Space
 * currently has fn_index=8 for /chat, but Spaces can reshuffle indices
 * on app rebuilds, so this auto-discovery is more robust.
 */
export async function discoverFnIndex(
  spaceUrl: string,
  apiName: string,
  timeoutMs = 15000,
): Promise<number> {
  const url = `${spaceUrl.replace(/\/$/, "")}/gradio_api/info?serialize=False`;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const r = await fetch(url, {
      headers: { "User-Agent": "hy3-openai-proxy-worker/0.1" },
      signal: controller.signal,
    });
    if (!r.ok) {
      throw new Error(`info fetch failed: ${r.status}`);
    }
    const body = (await r.json()) as {
      named_endpoints?: Record<string, { id: number }>;
    };
    const key = apiName.startsWith("/") ? apiName : "/" + apiName;
    const ep = body.named_endpoints?.[key];
    if (!ep || typeof ep.id !== "number") {
      throw new Error(`api_name ${key} not found in /gradio_api/info`);
    }
    return ep.id;
  } finally {
    clearTimeout(timer);
  }
}
