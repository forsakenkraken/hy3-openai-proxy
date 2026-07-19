// Translator: OpenAI ChatCompletionRequest → Gradio queue/join payload.
//
// The Hy3 Space's `api_chat` is exposed as a Gradio endpoint with this
// signature (positional, in this order):
//
//   api_chat(
//     message: str,
//     system_prompt: str = "",
//     history: list | None = None,
//     think_level: str = "high",            # "no_think" | "low" | "high"
//     temperature: float | None = None,    # None = upstream default
//     max_tokens: int = 0,                  # 0 = omit
//     top_p: float = 0,                     # 0 = omit
//     preserved_thinking: bool | None = None,
//     functions_json_str: str = "",
//   )
//
// We translate the OpenAI request into the `data` array Gradio expects.

import type { OpenAIChatRequest, OpenAIMessage, OpenAITool, Env, GradioJoinPayload } from "./types";

/** OpenAI's reasoning_effort enum → Hy3's think_level enum. */
const REASONING_EFFORT_MAP: Record<string, string> = {
  low: "low",
  medium: "high", // Hy3 has no "medium" — bump to "high"
  high: "high",
  no_think: "no_think",
  none: "no_think",
  off: "no_think",
  disabled: "no_think",
};

function mapReasoningEffort(effort: string | undefined, env: Env): string {
  if (!effort) return env.HY3_DEFAULT_REASONING_EFFORT || "high";
  const normalized = effort.trim().toLowerCase();
  return REASONING_EFFORT_MAP[normalized] || env.HY3_DEFAULT_REASONING_EFFORT || "high";
}

/** Coerce an OpenAI message content (string OR array of parts) to plain text. */
function contentToText(content: unknown): string {
  if (content === null || content === undefined) return "";
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .map((part) => {
        if (typeof part !== "object" || part === null) return "";
        if (part.type === "text") return part.text || "";
        // Non-text parts (images, etc.) silently dropped — Hy3 backend is text-only.
        return "";
      })
      .join("");
  }
  return String(content);
}

/** Convert an OpenAI Message to the dict shape Hy3 expects in `history`. */
function messageToHistoryDict(msg: OpenAIMessage): Record<string, unknown> {
  const out: Record<string, unknown> = {
    role: msg.role,
    content: contentToText(msg.content),
  };
  if (msg.tool_calls && msg.tool_calls.length > 0) {
    out.tool_calls = msg.tool_calls.map((tc) => ({
      id: tc.id,
      type: tc.type,
      function: {
        name: tc.function.name,
        arguments: tc.function.arguments,
      },
    }));
  }
  if (msg.reasoning_content) out.reasoning_content = msg.reasoning_content;
  if (msg.tool_call_id) out.tool_call_id = msg.tool_call_id;
  if (msg.name) out.name = msg.name;
  return out;
}

/**
 * Split the OpenAI `messages` array into Hy3's three-arg shape:
 *   (system_prompt, history, last_user_message)
 */
function splitMessages(messages: OpenAIMessage[]): {
  systemPrompt: string;
  history: Array<Record<string, unknown>>;
  lastUser: { role: "user"; content: string } | null;
} {
  let systemPrompt = "";
  const history: Array<Record<string, unknown>> = [];
  let lastUser: { role: "user"; content: string } | null = null;

  let startIdx = 0;
  if (messages.length > 0 && messages[0].role === "system") {
    systemPrompt = contentToText(messages[0].content);
    startIdx = 1;
  }

  // Find the LAST user message — it becomes the "current" turn.
  let lastUserIdx = -1;
  for (let i = messages.length - 1; i >= startIdx; i--) {
    if (messages[i].role === "user") {
      lastUserIdx = i;
      break;
    }
  }

  if (lastUserIdx >= 0) {
    // History = everything from startIdx up to (but not including) lastUserIdx.
    for (let i = startIdx; i < lastUserIdx; i++) {
      history.push(messageToHistoryDict(messages[i]));
    }
    lastUser = {
      role: "user",
      content: contentToText(messages[lastUserIdx].content),
    };
    // Anything AFTER the last user message (e.g. pre-filled assistant) → history.
    for (let i = lastUserIdx + 1; i < messages.length; i++) {
      history.push(messageToHistoryDict(messages[i]));
    }
  } else {
    // No user message at all — unusual. Send everything as history.
    for (let i = startIdx; i < messages.length; i++) {
      history.push(messageToHistoryDict(messages[i]));
    }
  }

  return { systemPrompt, history, lastUser };
}

/** Serialize OpenAI `tools` array → Hy3 `functions_json_str`. */
function toolsToFunctionsJson(tools: OpenAITool[] | undefined): string {
  if (!tools || tools.length === 0) return "";
  const out = tools.map((t) => {
    const fn: Record<string, unknown> = { name: t.function.name };
    if (t.function.description !== undefined) fn.description = t.function.description;
    fn.parameters = t.function.parameters;
    if (t.function.strict !== undefined) fn.strict = t.function.strict;
    return { type: "function", function: fn };
  });
  return JSON.stringify(out);
}

/** Resolve a number env var with a fallback. */
function envFloat(env: Env, key: keyof Env, fallback: number | null): number | null {
  const raw = (env[key] as string | undefined)?.trim();
  if (!raw) return fallback;
  const n = parseFloat(raw);
  return Number.isNaN(n) ? fallback : n;
}

function envInt(env: Env, key: keyof Env, fallback: number): number {
  const raw = (env[key] as string | undefined)?.trim();
  if (!raw) return fallback;
  const n = parseInt(raw, 10);
  return Number.isNaN(n) ? fallback : n;
}

/**
 * Translate an OpenAI ChatCompletionRequest into the Gradio queue/join payload.
 *
 * Throws Error when the request is unusable (e.g. no user message).
 */
export function translateRequest(
  req: OpenAIChatRequest,
  env: Env,
  fnIndex: number,
): GradioJoinPayload {
  const { systemPrompt, history, lastUser } = splitMessages(req.messages);

  if (!lastUser || !lastUser.content.trim()) {
    throw new Error(
      "OpenAI request must contain at least one non-empty user message",
    );
  }

  // Temperature: client value wins, else env default, else null (upstream default).
  let temperature: number | null = null;
  if (typeof req.temperature === "number") {
    temperature = req.temperature;
  } else {
    temperature = envFloat(env, "HY3_DEFAULT_TEMPERATURE", null);
  }

  // max_tokens: prefer OpenAI's newer name, then legacy, then env default, else 0 (omit).
  let maxTokens = 0;
  if (typeof req.max_completion_tokens === "number") {
    maxTokens = req.max_completion_tokens;
  } else if (typeof req.max_tokens === "number") {
    maxTokens = req.max_tokens;
  } else {
    maxTokens = envInt(env, "HY3_DEFAULT_MAX_TOKENS", 0);
  }
  if (maxTokens < 0) maxTokens = 0;

  // top_p: same pattern as max_tokens.
  let topP = 0;
  if (typeof req.top_p === "number") {
    topP = req.top_p;
  } else {
    const envTopP = envFloat(env, "HY3_DEFAULT_TOP_P", null);
    topP = envTopP === null ? 0 : envTopP;
  }
  if (topP < 0) topP = 0;

  const thinkLevel = mapReasoningEffort(req.reasoning_effort as string | undefined, env);
  const functionsJsonStr = toolsToFunctionsJson(req.tools);

  // Per project requirement: ALWAYS enable preserved_thinking.
  const preservedThinking = true;

  // Generate a session_hash (UUID v4) — required by Gradio.
  const sessionHash = crypto.randomUUID();

  return {
    data: [
      lastUser.content,
      systemPrompt,
      history,
      thinkLevel,
      temperature,
      maxTokens,
      topP,
      preservedThinking,
      functionsJsonStr,
    ],
    fn_index: fnIndex,
    session_hash: sessionHash,
  };
}
