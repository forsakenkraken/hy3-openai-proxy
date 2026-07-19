// Shared types for the Hy3 Cloudflare Worker.
//
// Two universes of types:
// 1. OpenAI Chat Completions API — what clients send us / we return.
// 2. Gradio wire protocol — what we send to / receive from the HF Space.

// ─── OpenAI request side ───────────────────────────────────────────────

export type Role = "system" | "user" | "assistant" | "tool";

export interface OpenAITool {
  type: "function";
  function: {
    name: string;
    description?: string;
    parameters: Record<string, unknown>;
    strict?: boolean;
  };
}

export interface OpenAIToolCall {
  id: string;
  type: "function";
  function: { name: string; arguments: string }; // arguments is JSON-encoded string per OpenAI spec
}

export interface OpenAIMessage {
  role: Role;
  content: string | null | Array<{ type: string; text?: string }>;
  tool_calls?: OpenAIToolCall[];
  reasoning_content?: string;
  tool_call_id?: string;
  name?: string;
}

export interface OpenAIChatRequest {
  model: string;
  messages: OpenAIMessage[];
  stream?: boolean;
  temperature?: number | null;
  top_p?: number | null;
  max_tokens?: number | null;
  max_completion_tokens?: number | null;
  reasoning_effort?: "low" | "medium" | "high" | "no_think" | string;
  tools?: OpenAITool[];
  tool_choice?: string | { type: string; function: { name: string } };
  stream_options?: { include_usage?: boolean };
  // All other OpenAI fields are accepted via passthrough (we don't act on them).
  [key: string]: unknown;
}

// ─── OpenAI response side ──────────────────────────────────────────────

export interface OpenAIUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export interface OpenAIChatResponse {
  id: string;
  object: "chat.completion";
  created: number;
  model: string;
  choices: Array<{
    index: number;
    message: {
      role: "assistant";
      content: string | null;
      reasoning_content?: string;
      tool_calls?: OpenAIToolCall[];
    };
    finish_reason: "stop" | "tool_calls" | "length" | "content_filter" | null;
    logprobs: null;
  }>;
  usage: OpenAIUsage;
}

export interface OpenAIChunkDelta {
  role?: "assistant";
  content?: string;
  reasoning_content?: string;
  tool_calls?: Array<{
    index: number;
    id?: string;
    type?: "function";
    function?: { name?: string; arguments?: string };
  }>;
}

export interface OpenAIChatChunk {
  id: string;
  object: "chat.completion.chunk";
  created: number;
  model: string;
  choices: Array<{
    index: number;
    delta: OpenAIChunkDelta;
    finish_reason: string | null;
    logprobs: null;
  }>;
  usage?: OpenAIUsage;
}

export interface OpenAIModelInfo {
  id: string;
  object: "model";
  created: number;
  owned_by: string;
}

export interface OpenAIModelList {
  object: "list";
  data: OpenAIModelInfo[];
}

export interface OpenAIError {
  error: { message: string; type: string };
}

// ─── Gradio wire-protocol side ─────────────────────────────────────────
//
// The Hy3 Space's `api_chat` generator yields tuples
//   (content, reasoning_content, tool_calls, updated_history)
// Gradio serializes these as the data array:
//   [content, reasoning, tool_calls, history]
// Where indices are:
//   [0] = content (string)
//   [1] = reasoning_content (string)
//   [2] = tool_calls (array of OpenAIToolCall-shaped dicts)
//   [3] = history (array of message dicts)

export type GradioPath = Array<string | number>;

/** A single diff operation in a `process_generating` SSE event. */
export type GradioDiffOp =
  | { op: "append"; path: GradioPath; value: string }
  | { op: "add"; path: GradioPath; value: unknown }
  | { op: "replace"; path: GradioPath; value: unknown }
  | { op: "delete"; path: GradioPath };

/** Shape of each `data:` line in /gradio_api/queue/data SSE stream. */
export interface GradioSSEEvent {
  msg:
    | "send_hash"
    | "queue_full"
    | "estimation"
    | "send_data"
    | "process_starts"
    | "process_generating"
    | "process_completed"
    | "log"
    | "progress"
    | "heartbeat"
    | "unexpected_error"
    | "close_stream"
    | "process_streaming";
  event_id?: string;
  output?: {
    data?: unknown; // either a snapshot [c,r,tc,h] or a list of diff ops
    is_generating?: boolean;
    duration?: number;
    average_duration?: number;
    success?: boolean;
    error?: string;
    visible?: boolean;
  };
  success?: boolean;
  rank?: number;
  queue_size?: number;
  rank_eta?: number;
  eta?: number;
  message?: string;
}

// ─── Worker env ────────────────────────────────────────────────────────

export interface Env {
  HY3_SPACE_URL: string;
  HY3_API_NAME: string;
  HY3_MODEL_NAME: string;
  HY3_DEFAULT_REASONING_EFFORT: string;
  HY3_DEFAULT_TEMPERATURE?: string;
  HY3_DEFAULT_MAX_TOKENS?: string;
  HY3_DEFAULT_TOP_P?: string;
  HY3_FN_INDEX: string;
  PROXY_API_KEY?: string;
}

// ─── Gradio queue/join payload ─────────────────────────────────────────

export interface GradioJoinPayload {
  data: [
    string, // message
    string, // system_prompt
    Array<Record<string, unknown>>, // history
    string, // think_level
    number | null, // temperature
    number, // max_tokens (0 = omit)
    number, // top_p (0 = omit)
    boolean, // preserved_thinking (ALWAYS true)
    string, // functions_json_str
  ];
  fn_index: number;
  session_hash: string;
}
