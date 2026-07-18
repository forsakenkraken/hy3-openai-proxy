"use client";

import { useState } from "react";
import { Copy, Check, Terminal } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

interface Endpoint {
  method: "GET" | "POST";
  path: string;
  title: string;
  description: string;
  curl: string;
  python?: string;
}

const ENDPOINTS: Endpoint[] = [
  {
    method: "GET",
    path: "/v1/models",
    title: "List models",
    description:
      "Returns the single model served by this proxy. Used by agent frameworks (OpenClaw, Hermes, etc.) to verify connectivity.",
    curl: `curl http://localhost:8787/v1/models \\
  -H "Authorization: Bearer $PROXY_API_KEY"`,
    python: `from openai import OpenAI
client = OpenAI(base_url="http://localhost:8787/v1", api_key="…")
models = client.models.list()
print(models.data[0].id)  # 'hy3'`,
  },
  {
    method: "GET",
    path: "/v1/health",
    title: "Health probe",
    description: "Liveness probe. Returns the configured upstream Space URL.",
    curl: `curl http://localhost:8787/v1/health`,
  },
  {
    method: "POST",
    path: "/v1/chat/completions",
    title: "Chat completion (non-streaming)",
    description:
      "Standard OpenAI Chat Completions endpoint. Returns a single JSON response with content, optional reasoning_content, and optional tool_calls.",
    curl: `curl http://localhost:8787/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "hy3",
    "messages": [
      {"role": "user", "content": "Hello!"}
    ],
    "reasoning_effort": "low"
  }'`,
    python: `r = client.chat.completions.create(
    model="hy3",
    messages=[{"role": "user", "content": "Hello!"}],
    reasoning_effort="low",
)
print(r.choices[0].message.content)
print(r.choices[0].message.reasoning_content)`,
  },
  {
    method: "POST",
    path: "/v1/chat/completions",
    title: "Chat completion (streaming SSE)",
    description:
      "Set stream=true to receive token-by-token chunks. Reasoning content streams via delta.reasoning_content (DeepSeek-style).",
    curl: `curl -N http://localhost:8787/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "hy3",
    "messages": [{"role": "user", "content": "Count to 5."}],
    "stream": true
  }'`,
    python: `stream = client.chat.completions.create(
    model="hy3",
    messages=[{"role": "user", "content": "Count to 5."}],
    stream=True,
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)`,
  },
  {
    method: "POST",
    path: "/v1/chat/completions",
    title: "Tool calling",
    description:
      "Provide a tools array (OpenAI schema). Model responds with finish_reason='tool_calls' and tool_calls[].function.arguments as a JSON-encoded string.",
    curl: `curl http://localhost:8787/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "hy3",
    "messages": [{"role": "user", "content": "Weather in Paris?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "parameters": {
          "type": "object",
          "properties": {"location": {"type": "string"}},
          "required": ["location"]
        }
      }
    }]
  }'`,
    python: `r = client.chat.completions.create(
    model="hy3",
    messages=[{"role": "user", "content": "Weather in Paris?"}],
    tools=[{
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
        },
    }],
)
tc = r.choices[0].message.tool_calls[0]
args = json.loads(tc.function.arguments)
# args == {"location": "Paris"}`,
  },
];

export function ApiReference() {
  return (
    <div className="space-y-4">
      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="text-sm">OpenAI-compatible API</CardTitle>
        </CardHeader>
        <CardContent>
          <p className="text-sm text-muted-foreground leading-relaxed">
            The proxy speaks the standard OpenAI Chat Completions protocol.
            Point any OpenAI-compatible client at{" "}
            <code className="bg-muted px-1.5 py-0.5 rounded text-xs">
              http://localhost:8787/v1
            </code>{" "}
            and use any string as the API key (unless{" "}
            <code>PROXY_API_KEY</code> is set on the server).
          </p>
        </CardContent>
      </Card>

      {ENDPOINTS.map((ep, i) => (
        <EndpointCard key={i} endpoint={ep} />
      ))}
    </div>
  );
}

function EndpointCard({ endpoint }: { endpoint: Endpoint }) {
  const [tab, setTab] = useState<"curl" | "python">(
    endpoint.python ? "python" : "curl",
  );
  const [copied, setCopied] = useState<string | null>(null);

  const code = tab === "curl" ? endpoint.curl : endpoint.python || "";

  async function copy() {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(code);
      setTimeout(() => setCopied(null), 1500);
    } catch {
      // ignore
    }
  }

  return (
    <Card>
      <CardHeader className="pb-3">
        <div className="flex items-start gap-3">
          <Badge
            className={`w-14 justify-center shrink-0 ${
              endpoint.method === "POST"
                ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-400 border-emerald-500/30"
                : "bg-amber-500/15 text-amber-700 dark:text-amber-400 border-amber-500/30"
            }`}
          >
            {endpoint.method}
          </Badge>
          <div className="min-w-0 flex-1">
            <CardTitle className="text-sm">{endpoint.title}</CardTitle>
            <p className="text-xs font-mono text-muted-foreground mt-0.5 break-all">
              {endpoint.path}
            </p>
            <p className="text-xs text-muted-foreground mt-2 leading-relaxed">
              {endpoint.description}
            </p>
          </div>
        </div>
      </CardHeader>
      {endpoint.python && (
        <CardContent>
          <div className="flex items-center justify-between mb-2">
            <div className="flex gap-1">
              <Button
                size="sm"
                variant={tab === "python" ? "default" : "ghost"}
                className="h-7 text-xs"
                onClick={() => setTab("python")}
              >
                Python
              </Button>
              <Button
                size="sm"
                variant={tab === "curl" ? "default" : "ghost"}
                className="h-7 text-xs"
                onClick={() => setTab("curl")}
              >
                <Terminal className="size-3 mr-1" />
                curl
              </Button>
            </div>
            <Button
              size="sm"
              variant="ghost"
              className="h-7 text-xs"
              onClick={copy}
            >
              {copied === code ? (
                <>
                  <Check className="size-3 mr-1 text-emerald-500" />
                  Copied
                </>
              ) : (
                <>
                  <Copy className="size-3 mr-1" />
                  Copy
                </>
              )}
            </Button>
          </div>
          <pre className="text-xs bg-muted rounded-md p-3 font-mono overflow-x-auto leading-relaxed">
            {code}
          </pre>
        </CardContent>
      )}
      {!endpoint.python && (
        <CardContent>
          <pre className="text-xs bg-muted rounded-md p-3 font-mono overflow-x-auto leading-relaxed">
            {endpoint.curl}
          </pre>
        </CardContent>
      )}
    </Card>
  );
}
