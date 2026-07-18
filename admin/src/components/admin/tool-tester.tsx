"use client";

import { useState } from "react";
import {
  Brain,
  Code2,
  Hammer,
  Loader2,
  Play,
  RotateCcw,
  Wrench,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { Badge } from "@/components/ui/badge";
import { createChatCompletion } from "@/lib/proxy";
import type { ChatCompletionResponse, Tool } from "@/lib/types";

const DEFAULT_TOOLS: Tool[] = [
  {
    type: "function",
    function: {
      name: "get_weather",
      description: "Get the current weather for a given city.",
      parameters: {
        type: "object",
        properties: {
          location: {
            type: "string",
            description: "City name (e.g. 'Paris', 'Tokyo')",
          },
          unit: {
            type: "string",
            enum: ["celsius", "fahrenheit"],
            description: "Temperature unit",
          },
        },
        required: ["location"],
      },
    },
  },
];

const DEFAULT_PROMPT =
  "What's the weather like in Paris right now? Use celsius.";

interface ResultState {
  request: unknown;
  response: ChatCompletionResponse | null;
  raw: string;
  error?: string;
  elapsedMs?: number;
}

export function ToolTester() {
  const [toolsJson, setToolsJson] = useState(
    JSON.stringify(DEFAULT_TOOLS, null, 2),
  );
  const [prompt, setPrompt] = useState(DEFAULT_PROMPT);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<ResultState | null>(null);

  async function run() {
    setBusy(true);
    setResult(null);
    const t0 = performance.now();

    let tools: Tool[];
    try {
      tools = JSON.parse(toolsJson);
    } catch (e) {
      setResult({
        request: null,
        response: null,
        raw: "",
        error: `Invalid tools JSON: ${e instanceof Error ? e.message : e}`,
      });
      setBusy(false);
      return;
    }

    const body = {
      model: "hy3",
      messages: [{ role: "user" as const, content: prompt }],
      tools,
      reasoning_effort: "low" as const,
      stream: false,
    };

    try {
      const r = await createChatCompletion(body);
      setResult({
        request: body,
        response: r,
        raw: JSON.stringify(r, null, 2),
        elapsedMs: Math.round(performance.now() - t0),
      });
    } catch (e) {
      setResult({
        request: body,
        response: null,
        raw: "",
        error: e instanceof Error ? e.message : String(e),
        elapsedMs: Math.round(performance.now() - t0),
      });
    } finally {
      setBusy(false);
    }
  }

  function reset() {
    setToolsJson(JSON.stringify(DEFAULT_TOOLS, null, 2));
    setPrompt(DEFAULT_PROMPT);
    setResult(null);
  }

  const choice = result?.response?.choices[0];
  const toolCalls = choice?.message.tool_calls ?? [];

  return (
    <div className="grid lg:grid-cols-2 gap-4">
      {/* Input panel */}
      <div className="space-y-4">
        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-sm flex items-center gap-2">
              <Wrench className="size-4 text-emerald-500" />
              Tool Definitions
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="space-y-2">
              <Label className="text-xs">
                Tools JSON (OpenAI tools schema)
              </Label>
              <Textarea
                value={toolsJson}
                onChange={(e) => setToolsJson(e.target.value)}
                className="font-mono text-xs min-h-[260px] resize-y"
                spellCheck={false}
              />
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-sm flex items-center gap-2">
              <Hammer className="size-4 text-emerald-500" />
              Test Prompt
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <Textarea
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              className="resize-none"
              rows={3}
            />
            <div className="flex gap-2">
              <Button
                onClick={run}
                disabled={busy || !prompt.trim()}
                className="bg-emerald-600 hover:bg-emerald-700 text-white"
              >
                {busy ? (
                  <Loader2 className="size-3.5 mr-1 animate-spin" />
                ) : (
                  <Play className="size-3.5 mr-1" />
                )}
                Run tool test
              </Button>
              <Button variant="outline" onClick={reset} disabled={busy}>
                <RotateCcw className="size-3.5 mr-1" />
                Reset
              </Button>
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Result panel */}
      <Card className="h-fit">
        <CardHeader className="pb-3">
          <CardTitle className="text-sm flex items-center gap-2">
            <Code2 className="size-4 text-emerald-500" />
            Response
            {result?.elapsedMs != null && (
              <Badge variant="outline" className="ml-auto text-xs">
                {result.elapsedMs} ms
              </Badge>
            )}
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          {!result && !busy && (
            <div className="text-center py-12 text-muted-foreground">
              <Brain className="size-10 mx-auto mb-3 opacity-40" />
              <p className="text-sm">Run a test to see the response</p>
            </div>
          )}

          {busy && (
            <div className="text-center py-12">
              <Loader2 className="size-8 mx-auto mb-3 animate-spin text-emerald-500" />
              <p className="text-sm text-muted-foreground">
                Calling Hy3…
              </p>
            </div>
          )}

          {result?.error && (
            <div className="text-xs text-destructive bg-destructive/10 border border-destructive/30 rounded-md p-3 font-mono break-all">
              {result.error}
            </div>
          )}

          {choice && (
            <>
              {/* Summary */}
              <div className="space-y-3">
                <div className="flex items-center gap-2">
                  <span className="text-xs text-muted-foreground">
                    finish_reason
                  </span>
                  <Badge
                    className={
                      choice.finish_reason === "tool_calls"
                        ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-400 border-emerald-500/30"
                        : "bg-amber-500/15 text-amber-700 dark:text-amber-400 border-amber-500/30"
                    }
                  >
                    {choice.finish_reason}
                  </Badge>
                </div>

                {choice.message.content && (
                  <div>
                    <p className="text-xs text-muted-foreground mb-1">
                      content
                    </p>
                    <p className="text-sm bg-muted rounded-md p-2">
                      {choice.message.content}
                    </p>
                  </div>
                )}

                {choice.message.reasoning_content && (
                  <details>
                    <summary className="text-xs text-muted-foreground cursor-pointer flex items-center gap-1">
                      <Brain className="size-3" />
                      reasoning_content (preserved_thinking)
                    </summary>
                    <pre className="text-xs bg-muted rounded-md p-2 mt-1.5 whitespace-pre-wrap font-mono">
                      {choice.message.reasoning_content}
                    </pre>
                  </details>
                )}

                {/* Tool calls */}
                {toolCalls.length > 0 && (
                  <div className="space-y-2">
                    <p className="text-xs text-muted-foreground">
                      tool_calls ({toolCalls.length})
                    </p>
                    {toolCalls.map((tc, i) => (
                      <div
                        key={tc.id || i}
                        className="border rounded-md p-3 space-y-2 bg-emerald-500/5 border-emerald-500/20"
                      >
                        <div className="flex items-center gap-2 text-xs">
                          <Badge variant="outline" className="font-mono">
                            {tc.id}
                          </Badge>
                          <span className="font-semibold text-emerald-700 dark:text-emerald-400">
                            {tc.function.name}()
                          </span>
                        </div>
                        <pre className="text-xs bg-background/60 rounded p-2 font-mono whitespace-pre-wrap break-all">
                          {(() => {
                            try {
                              return JSON.stringify(
                                JSON.parse(tc.function.arguments),
                                null,
                                2,
                              );
                            } catch {
                              return tc.function.arguments;
                            }
                          })()}
                        </pre>
                      </div>
                    ))}
                  </div>
                )}

                {/* Usage */}
                {result.response?.usage && (
                  <div className="grid grid-cols-3 gap-2 text-xs pt-2 border-t">
                    <UsageStat
                      label="prompt"
                      value={result.response.usage.prompt_tokens}
                    />
                    <UsageStat
                      label="completion"
                      value={result.response.usage.completion_tokens}
                    />
                    <UsageStat
                      label="total"
                      value={result.response.usage.total_tokens}
                    />
                  </div>
                )}
              </div>

              {/* Raw response */}
              <details>
                <summary className="text-xs text-muted-foreground cursor-pointer">
                  Raw JSON response
                </summary>
                <pre className="text-xs bg-muted rounded-md p-2 mt-1.5 font-mono overflow-x-auto max-h-96">
                  {result.raw}
                </pre>
              </details>
            </>
          )}
        </CardContent>
      </Card>
    </div>
  );
}

function UsageStat({ label, value }: { label: string; value: number }) {
  return (
    <div className="text-center">
      <p className="text-muted-foreground uppercase tracking-wide text-[10px]">
        {label}
      </p>
      <p className="font-semibold">{value}</p>
    </div>
  );
}
