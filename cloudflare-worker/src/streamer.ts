// Streamer: reduce Gradio SSE diff events → OpenAI-compatible SSE chunks.
//
// ## The Gradio diff protocol
//
// The first `process_generating` event carries a SNAPSHOT of the api_chat
// tuple in `output.data`:
//
//   [content, reasoning_content, tool_calls, history]
//   ↓ indices
//   [0]       [1]                 [2]         [3]
//
// Subsequent `process_generating` events carry DIFF OPERATIONS in
// `output.data` — an array of [op, path, value] tuples:
//
//   ["append", [0], "Hello!"]                                 // append to content
//   ["append", [1], "We"]                                     // append to reasoning
//   ["add", [2, 0], {id, type, function:{name, arguments:""}}] // add tool_call at index 0
//   ["append", [2, 0, "function", "arguments"], "{\"loc"]      // append to tool_call args
//
// We maintain a state array mirroring Gradio's, apply each op, and emit
// OpenAI-shaped chunks (delta.role first, then delta.content /
// delta.reasoning_content / delta.tool_calls deltas, then a final chunk
// with finish_reason + [DONE]).
//
// ## Why this is faster than the Python proxy
//
// The Python proxy uses gradio_client which delivers CUMULATIVE yields.
// The proxy has to diff consecutive yields to extract deltas.
//
// Here we consume Gradio's NATIVE diff events directly — no diffing needed.
// This is more accurate (no risk of dropping deltas if a yield is missed)
// and uses less memory.

import type {
  GradioSSEEvent,
  GradioPath,
  OpenAIChatChunk,
  OpenAIChunkDelta,
  OpenAIToolCall,
} from "./types";

// ─── State container ───────────────────────────────────────────────────

interface ReducerState {
  /** [content, reasoning, tool_calls, history] — mirrors Gradio's data array. */
  data: [string, string, OpenAIToolCall[], unknown[]];
  /** True once we've processed the first snapshot. */
  initialized: boolean;
  /** Set of tool_call indices we've already emitted the "first sighting" chunk for. */
  emittedToolCalls: Set<number>;
}

function newState(): ReducerState {
  return {
    data: ["", "", [], []],
    initialized: false,
    emittedToolCalls: new Set(),
  };
}

/** Navigate to the parent object of `path` in our state, returning [parent, lastKey]. */
function navigate(state: ReducerState, path: GradioPath): { parent: any; lastKey: string | number } {
  let cur: any = state.data;
  for (let i = 0; i < path.length - 1; i++) {
    cur = cur[path[i] as any];
  }
  return { parent: cur, lastKey: path[path.length - 1] };
}

/** Apply a single diff op to the state. */
function applyOp(state: ReducerState, op: any[]): void {
  if (!Array.isArray(op) || op.length < 2) return;
  const [opName, path, value] = op as [string, GradioPath, unknown];
  const { parent, lastKey } = navigate(state, path);

  if (opName === "append") {
    // Append a string fragment to a string field.
    if (typeof parent[lastKey as any] !== "string") {
      (parent as any)[lastKey] = "";
    }
    (parent as any)[lastKey] += value;
  } else if (opName === "add") {
    // Add to array (insert) or set key on object.
    (parent as any)[lastKey] = value;
  } else if (opName === "replace") {
    (parent as any)[lastKey] = value;
  } else if (opName === "delete") {
    if (Array.isArray(parent)) {
      parent.splice(lastKey as number, 1);
    } else {
      delete (parent as any)[lastKey];
    }
  }
  // Unknown ops silently ignored — log via console.debug if needed.
}

// ─── Helpers for emitting OpenAI chunks ────────────────────────────────

function newCompletionId(): string {
  return "chatcmpl-" + Math.random().toString(36).slice(2, 26);
}

function makeChunk(
  id: string,
  created: number,
  model: string,
  delta: OpenAIChunkDelta,
  finishReason: string | null,
  usage?: { prompt_tokens: number; completion_tokens: number; total_tokens: number },
): string {
  const chunk: OpenAIChatChunk = {
    id,
    object: "chat.completion.chunk",
    created,
    model,
    choices: [
      {
        index: 0,
        delta,
        finish_reason: finishReason,
        logprobs: null,
      },
    ],
  };
  if (usage) (chunk as any).usage = usage;
  return "data: " + JSON.stringify(chunk) + "\n\n";
}

const DONE_MARKER = "data: [DONE]\n\n";

/** Rough token estimate (1 token ≈ 4 chars). Hy3 doesn't expose real usage. */
function estimateUsage(
  historyLen: number,
  content: string,
  reasoning: string,
): { prompt_tokens: number; completion_tokens: number; total_tokens: number } {
  const promptChars = historyLen * 20; // very rough
  const completionChars = content.length + reasoning.length;
  const promptTokens = Math.max(1, Math.ceil(promptChars / 4));
  const completionTokens = Math.max(1, Math.ceil(completionChars / 4));
  return {
    prompt_tokens: promptTokens,
    completion_tokens: completionTokens,
    total_tokens: promptTokens + completionTokens,
  };
}

// ─── Streaming generator ───────────────────────────────────────────────

export interface StreamOptions {
  model: string;
  includeUsage?: boolean;
}

/**
 * Consume a stream of Gradio SSE events and yield OpenAI SSE lines.
 *
 * Yields strings of the form `data: {...}\n\n` and a terminating
 * `data: [DONE]\n\n`.
 */
export async function* streamOpenAIChunks(
  events: AsyncIterable<GradioSSEEvent>,
  opts: StreamOptions,
): AsyncGenerator<string, void, unknown> {
  const id = newCompletionId();
  const created = Math.floor(Date.now() / 1000);
  const state = newState();
  let emittedFirstRole = false;
  let finishReason: string | null = null;

  for await (const evt of events) {
    switch (evt.msg) {
      case "process_starts": {
        // First signal that the model is working. Emit the role-only chunk
        // once (some clients wait for delta.role before consuming content).
        if (!emittedFirstRole) {
          yield makeChunk(id, created, opts.model, { role: "assistant" }, null);
          emittedFirstRole = true;
        }
        break;
      }

      case "process_generating": {
        if (!evt.output?.data) break;
        // Gradio wraps the payload in an outer array: output.data = [payload]
        // where payload is either a snapshot [c,r,tc,h] or a list of diff ops.
        const wrappedData = evt.output.data as unknown[];
        if (!Array.isArray(wrappedData) || wrappedData.length === 0) break;
        const dataField = wrappedData[0];

        if (!state.initialized) {
          // SNAPSHOT — first event for this event_id.
          // dataField = [content, reasoning, tool_calls, history]
          if (Array.isArray(dataField) && dataField.length >= 4) {
            state.data = [
              typeof dataField[0] === "string" ? dataField[0] : "",
              typeof dataField[1] === "string" ? dataField[1] : "",
              Array.isArray(dataField[2]) ? dataField[2] : [],
              Array.isArray(dataField[3]) ? dataField[3] : [],
            ];
            state.initialized = true;

            // Emit role chunk if we haven't already (process_starts may be skipped).
            if (!emittedFirstRole) {
              yield makeChunk(id, created, opts.model, { role: "assistant" }, null);
              emittedFirstRole = true;
            }

            // If snapshot already has content/reasoning, emit deltas for them.
            const [content, reasoning, toolCalls] = state.data;
            if (reasoning) {
              yield makeChunk(
                id,
                created,
                opts.model,
                { reasoning_content: reasoning },
                null,
              );
            }
            if (content) {
              yield makeChunk(id, created, opts.model, { content }, null);
            }
            // Emit first-sighting chunks for any tool_calls already present.
            for (let i = 0; i < toolCalls.length; i++) {
              const tc = toolCalls[i];
              yield makeChunk(
                id,
                created,
                opts.model,
                {
                  tool_calls: [
                    {
                      index: i,
                      id: tc.id,
                      type: "function",
                      function: { name: tc.function.name, arguments: "" },
                    },
                  ],
                },
                null,
              );
              if (tc.function.arguments) {
                yield makeChunk(
                  id,
                  created,
                  opts.model,
                  {
                    tool_calls: [
                      {
                        index: i,
                        function: { arguments: tc.function.arguments },
                      },
                    ],
                  },
                  null,
                );
              }
              state.emittedToolCalls.add(i);
            }
          }
        } else {
          // DIFF OPERATIONS — apply each op and emit a delta if interesting.
          // dataField = [[op, path, value], ...]
          if (!Array.isArray(dataField)) break;
          const ops = dataField as unknown[][];

          // We may need to emit multiple deltas per event (e.g. content +
          // reasoning append in the same event). Group them.
          let contentDelta = "";
          let reasoningDelta = "";
          const toolCallArgDeltas: Map<number, string> = new Map();
          const newToolCalls: Array<{ index: number; id: string; name: string }> = [];

          for (const op of ops) {
            const opName = op[0] as string;
            const path: GradioPath = (op[1] as GradioPath) || [];
            const value: unknown = op[2];
            applyOp(state, op as any[]);

            // Translate the op into an OpenAI delta.
            // Path [0] → content, [1] → reasoning, [2, idx, ...] → tool_calls
            if (opName === "append") {
              if (path.length === 1 && path[0] === 0) {
                contentDelta += String(value);
              } else if (path.length === 1 && path[0] === 1) {
                reasoningDelta += String(value);
              } else if (
                path.length >= 4 &&
                path[0] === 2 &&
                path[2] === "function" &&
                path[3] === "arguments"
              ) {
                const tcIdx = path[1] as number;
                toolCallArgDeltas.set(
                  tcIdx,
                  (toolCallArgDeltas.get(tcIdx) || "") + String(value),
                );
              }
              // history-side appends (path[0]===3) are ignored — we use the
              // top-level tool_calls array (path[0]===2) for OpenAI output.
            } else if (opName === "add") {
              // Adding a new tool_call at [2, idx]
              if (path.length === 2 && path[0] === 2) {
                const tcIdx = path[1] as number;
                const tc = value as OpenAIToolCall;
                if (tc && tc.function && tc.function.name) {
                  newToolCalls.push({
                    index: tcIdx,
                    id: tc.id || "",
                    name: tc.function.name,
                  });
                  state.emittedToolCalls.add(tcIdx);
                }
              }
              // `add` to history (path[0]===3) is ignored for OpenAI output.
            }
          }

          // Emit accumulated deltas.
          if (reasoningDelta) {
            yield makeChunk(
              id,
              created,
              opts.model,
              { reasoning_content: reasoningDelta },
              null,
            );
          }
          if (contentDelta) {
            yield makeChunk(id, created, opts.model, { content: contentDelta }, null);
          }
          for (const { index, id: tcId, name } of newToolCalls) {
            yield makeChunk(
              id,
              created,
              opts.model,
              {
                tool_calls: [
                  {
                    index,
                    id: tcId,
                    type: "function",
                    function: { name, arguments: "" },
                  },
                ],
              },
              null,
            );
          }
          for (const [tcIdx, args] of toolCallArgDeltas) {
            yield makeChunk(
              id,
              created,
              opts.model,
              {
                tool_calls: [
                  { index: tcIdx, function: { arguments: args } },
                ],
              },
              null,
            );
          }
        }
        break;
      }

      case "process_completed": {
        // Final snapshot — sync state and determine finish_reason.
        if (evt.output?.data && Array.isArray(evt.output.data)) {
          const snap = evt.output.data as any[];
          if (snap.length >= 4) {
            state.data = [
              typeof snap[0] === "string" ? snap[0] : "",
              typeof snap[1] === "string" ? snap[1] : "",
              Array.isArray(snap[2]) ? snap[2] : [],
              Array.isArray(snap[3]) ? snap[3] : [],
            ];
          }
        }
        // If the upstream errored, surface it.
        if (evt.output?.error) {
          const errPayload = {
            error: { message: evt.output.error, type: "upstream_error" },
          };
          yield "data: " + JSON.stringify(errPayload) + "\n\n";
          yield DONE_MARKER;
          return;
        }
        finishReason = state.data[2].length > 0 ? "tool_calls" : "stop";
        // Emit any tail content/reasoning that may not have been diffed
        // (defensive — usually process_generating already covered it).
        // Then the final empty-delta + finish_reason chunk.
        const usage = opts.includeUsage
          ? estimateUsage(state.data[3].length, state.data[0], state.data[1])
          : undefined;
        yield makeChunk(id, created, opts.model, {}, finishReason, usage);
        yield DONE_MARKER;
        return;
      }

      case "close_stream": {
        // If we somehow didn't see process_completed, emit a defensive final.
        if (finishReason === null) {
          finishReason = state.data[2].length > 0 ? "tool_calls" : "stop";
          const usage = opts.includeUsage
            ? estimateUsage(state.data[3].length, state.data[0], state.data[1])
            : undefined;
          yield makeChunk(id, created, opts.model, {}, finishReason, usage);
        }
        yield DONE_MARKER;
        return;
      }

      case "unexpected_error": {
        const errPayload = {
          error: {
            message: (evt as any).message || "upstream unexpected_error",
            type: "upstream_error",
          },
        };
        yield "data: " + JSON.stringify(errPayload) + "\n\n";
        yield DONE_MARKER;
        return;
      }

      case "queue_full": {
        const errPayload = {
          error: { message: "Upstream Gradio queue is full", type: "queue_full" },
        };
        yield "data: " + JSON.stringify(errPayload) + "\n\n";
        yield DONE_MARKER;
        return;
      }

      // 'estimation', 'heartbeat', 'log', 'progress', 'send_hash', 'send_data',
      // 'process_streaming' — all ignored (informational only).
      default:
        break;
    }
  }

  // Stream ended without close_stream — emit a defensive final chunk.
  if (finishReason === null) {
    const fr = state.data[2].length > 0 ? "tool_calls" : "stop";
    const usage = opts.includeUsage
      ? estimateUsage(state.data[3].length, state.data[0], state.data[1])
      : undefined;
    yield makeChunk(id, created, opts.model, {}, fr, usage);
    yield DONE_MARKER;
  }
}

// ─── Non-streaming helper ──────────────────────────────────────────────

/**
 * Consume the entire Gradio stream and return a single OpenAI chat
 * completion response (non-streaming shape).
 */
export async function buildNonStreamingResponse(
  events: AsyncIterable<GradioSSEEvent>,
  model: string,
): Promise<Record<string, unknown>> {
  const id = newCompletionId();
  const created = Math.floor(Date.now() / 1000);
  const state = newState();

  for await (const evt of events) {
    if (evt.msg === "process_generating" && evt.output?.data) {
      // Gradio wraps the payload: output.data = [payload] where payload
      // is either a snapshot or a list of diff ops.
      const wrapped = evt.output.data as unknown[];
      if (!Array.isArray(wrapped) || wrapped.length === 0) continue;
      const dataField = wrapped[0];

      if (!state.initialized) {
        if (Array.isArray(dataField) && dataField.length >= 4) {
          state.data = [
            typeof dataField[0] === "string" ? dataField[0] : "",
            typeof dataField[1] === "string" ? dataField[1] : "",
            Array.isArray(dataField[2]) ? dataField[2] : [],
            Array.isArray(dataField[3]) ? dataField[3] : [],
          ];
          state.initialized = true;
        }
      } else if (Array.isArray(dataField)) {
        for (const op of dataField as unknown[][]) {
          applyOp(state, op);
        }
      }
    } else if (evt.msg === "process_completed") {
      if (evt.output?.data && Array.isArray(evt.output.data)) {
        const wrapped = evt.output.data as unknown[];
        if (wrapped.length > 0 && Array.isArray(wrapped[0]) && (wrapped[0] as unknown[]).length >= 4) {
          const snap = wrapped[0] as unknown[];
          state.data = [
            typeof snap[0] === "string" ? snap[0] : "",
            typeof snap[1] === "string" ? snap[1] : "",
            Array.isArray(snap[2]) ? snap[2] : [],
            Array.isArray(snap[3]) ? snap[3] : [],
          ];
        }
      }
      if (evt.output?.error) {
        throw new Error(`Upstream: ${evt.output.error}`);
      }
      break;
    } else if (evt.msg === "close_stream") {
      break;
    } else if (evt.msg === "unexpected_error" || evt.msg === "queue_full") {
      throw new Error((evt as any).message || `Upstream ${evt.msg}`);
    }
  }

  const [content, reasoning, toolCalls, history] = state.data;
  const finishReason = toolCalls.length > 0 ? "tool_calls" : "stop";

  const message: Record<string, unknown> = {
    role: "assistant",
    content: content || null,
  };
  if (reasoning) message.reasoning_content = reasoning;
  if (toolCalls.length > 0) {
    message.tool_calls = toolCalls.map((tc) => ({
      id: tc.id,
      type: "function",
      function: {
        name: tc.function.name,
        arguments: tc.function.arguments,
      },
    }));
  }

  return {
    id,
    object: "chat.completion",
    created,
    model,
    choices: [
      {
        index: 0,
        message,
        finish_reason: finishReason,
        logprobs: null,
      },
    ],
    usage: estimateUsage(history.length, content, reasoning),
  };
}
