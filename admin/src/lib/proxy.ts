// Client for talking to the Hy3 OpenAI-compatible proxy.
//
// In the sandbox preview, requests go to Next.js on port 3000 and a
// rewrite rule in next.config.ts forwards /v1/* to the Python proxy on
// localhost:8787. When deployed via Caddy (port 81), the XTransformPort
// query param is used instead — we add it defensively so the same code
// works in both environments.

import type {
  ChatCompletionRequest,
  ChatCompletionResponse,
  ChatCompletionChunk,
  HealthResponse,
  ModelList,
} from "./types";

const PROXY_PORT = "8787";

function withPort(path: string): string {
  // The XTransformPort query is only used when going through Caddy.
  // When going through Next.js rewrites, the query is ignored — but
  // appending it is harmless and keeps the same code path working
  // in both setups.
  const sep = path.includes("?") ? "&" : "?";
  return `${path}${sep}XTransformPort=${PROXY_PORT}`;
}

export async function getHealth(): Promise<HealthResponse> {
  const r = await fetch(withPort("/v1/health"), { cache: "no-store" });
  if (!r.ok) throw new Error(`health failed: ${r.status}`);
  return r.json();
}

export async function getModels(): Promise<ModelList> {
  const r = await fetch(withPort("/v1/models"), { cache: "no-store" });
  if (!r.ok) throw new Error(`models failed: ${r.status}`);
  return r.json();
}

export async function createChatCompletion(
  body: ChatCompletionRequest,
): Promise<ChatCompletionResponse> {
  const r = await fetch(withPort("/v1/chat/completions"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...body, stream: false }),
  });
  if (!r.ok) {
    const err = await r.json().catch(() => ({ error: { message: r.statusText } }));
    throw new Error(err.error?.message || `request failed: ${r.status}`);
  }
  return r.json();
}

/**
 * Stream a chat completion via SSE. Calls onChunk for each parsed chunk.
 * Returns the final assembled state (content + reasoning + tool_calls).
 */
export async function streamChatCompletion(
  body: ChatCompletionRequest,
  onChunk: (chunk: ChatCompletionChunk) => void,
  signal?: AbortSignal,
): Promise<{
  content: string;
  reasoning: string;
  toolCalls: Array<{
    id: string;
    function: { name: string; arguments: string };
  }>;
  finishReason: string | null;
}> {
  const r = await fetch(withPort("/v1/chat/completions"), {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify({ ...body, stream: true }),
    signal,
  });

  if (!r.ok) {
    const err = await r.json().catch(() => ({ error: { message: r.statusText } }));
    throw new Error(err.error?.message || `stream failed: ${r.status}`);
  }
  if (!r.body) throw new Error("no response body");

  const reader = r.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  let content = "";
  let reasoning = "";
  const toolCalls: Map<number, {
    id: string;
    function: { name: string; arguments: string };
  }> = new Map();
  let finishReason: string | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    // SSE events are separated by \n\n
    const events = buffer.split("\n\n");
    buffer = events.pop() || "";

    for (const evt of events) {
      const lines = evt.split("\n");
      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const data = line.slice(6).trim();
        if (data === "[DONE]") continue;
        try {
          const chunk = JSON.parse(data) as ChatCompletionChunk;
          onChunk(chunk);
          const choice = chunk.choices?.[0];
          if (!choice) continue;
          if (choice.delta.content) content += choice.delta.content;
          if (choice.delta.reasoning_content)
            reasoning += choice.delta.reasoning_content;
          if (choice.delta.tool_calls) {
            for (const tc of choice.delta.tool_calls) {
              const idx = tc.index ?? 0;
              const existing =
                toolCalls.get(idx) ||
                { id: "", function: { name: "", arguments: "" } };
              if (tc.id) existing.id = tc.id;
              if (tc.function?.name)
                existing.function.name += tc.function.name;
              if (tc.function?.arguments)
                existing.function.arguments += tc.function.arguments;
              toolCalls.set(idx, existing);
            }
          }
          if (choice.finish_reason) finishReason = choice.finish_reason;
        } catch {
          // Skip malformed lines
        }
      }
    }
  }

  return {
    content,
    reasoning,
    toolCalls: Array.from(toolCalls.values()),
    finishReason,
  };
}
