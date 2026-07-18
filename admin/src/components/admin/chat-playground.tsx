"use client";

import { useEffect, useRef, useState } from "react";
import {
  ArrowDown,
  Brain,
  Loader2,
  Send,
  Square,
  Trash2,
  Zap,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { Badge } from "@/components/ui/badge";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { createChatCompletion, streamChatCompletion } from "@/lib/proxy";
import type { Message } from "@/lib/types";

interface PlaygroundMessage {
  role: "user" | "assistant";
  content: string;
  reasoning?: string;
  streaming?: boolean;
}

const SYSTEM_DEFAULT = "You are a helpful AI assistant. Be concise.";

export function ChatPlayground() {
  const [systemPrompt, setSystemPrompt] = useState(SYSTEM_DEFAULT);
  const [messages, setMessages] = useState<PlaygroundMessage[]>([]);
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(true);
  const [reasoningEffort, setReasoningEffort] = useState<
    "low" | "medium" | "high" | "no_think"
  >("low");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [elapsedMs, setElapsedMs] = useState<number | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const [autoScroll, setAutoScroll] = useState(true);

  // Auto-scroll on new content if user hasn't scrolled up
  useEffect(() => {
    if (autoScroll && scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, autoScroll]);

  function onScroll() {
    const el = scrollRef.current;
    if (!el) return;
    const nearBottom =
      el.scrollHeight - el.scrollTop - el.clientHeight < 60;
    setAutoScroll(nearBottom);
  }

  async function send() {
    if (!input.trim() || busy) return;
    const userText = input.trim();
    setInput("");
    setError(null);
    setElapsedMs(null);

    // Append user message + empty assistant placeholder
    const userMsg: PlaygroundMessage = { role: "user", content: userText };
    const assistantIdx = messages.length + 1;
    setMessages((prev) => [
      ...prev,
      userMsg,
      { role: "assistant", content: "", reasoning: "", streaming: true },
    ]);
    setBusy(true);

    const t0 = performance.now();
    const history: Message[] = [
      ...(systemPrompt.trim()
        ? [{ role: "system" as const, content: systemPrompt.trim() }]
        : []),
      ...messages.map((m) => ({ role: m.role, content: m.content })),
      { role: "user", content: userText },
    ];

    try {
      if (streaming) {
        const ac = new AbortController();
        abortRef.current = ac;
        await streamChatCompletion(
          {
            model: "hy3",
            messages: history,
            reasoning_effort: reasoningEffort,
            stream: true,
          },
          (chunk) => {
            const choice = chunk.choices?.[0];
            if (!choice) return;
            setMessages((prev) => {
              const next = [...prev];
              const a = { ...next[assistantIdx] };
              if (choice.delta.content) a.content += choice.delta.content;
              if (choice.delta.reasoning_content)
                a.reasoning = (a.reasoning || "") + choice.delta.reasoning_content;
              next[assistantIdx] = a;
              return next;
            });
          },
          ac.signal,
        );
      } else {
        const r = await createChatCompletion({
          model: "hy3",
          messages: history,
          reasoning_effort: reasoningEffort,
          stream: false,
        });
        const choice = r.choices[0];
        setMessages((prev) => {
          const next = [...prev];
          next[assistantIdx] = {
            role: "assistant",
            content: choice.message.content || "",
            reasoning: choice.message.reasoning_content || "",
          };
          return next;
        });
      }
      setElapsedMs(Math.round(performance.now() - t0));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      // Remove the empty assistant placeholder
      setMessages((prev) => prev.slice(0, assistantIdx));
    } finally {
      setBusy(false);
      abortRef.current = null;
      // Mark streaming complete
      setMessages((prev) => {
        const next = [...prev];
        if (next[assistantIdx]) {
          next[assistantIdx] = { ...next[assistantIdx], streaming: false };
        }
        return next;
      });
    }
  }

  function stop() {
    abortRef.current?.abort();
    setBusy(false);
  }

  function clear() {
    setMessages([]);
    setError(null);
    setElapsedMs(null);
  }

  return (
    <div className="grid lg:grid-cols-[1fr_320px] gap-4">
      {/* Chat surface */}
      <Card className="flex flex-col h-[calc(100vh-220px)] min-h-[500px]">
        <CardHeader className="pb-3 border-b">
          <div className="flex items-center justify-between">
            <CardTitle className="text-sm flex items-center gap-2">
              <Zap className="size-4 text-emerald-500" />
              Conversation
            </CardTitle>
            <div className="flex items-center gap-2">
              {elapsedMs != null && (
                <Badge variant="outline" className="text-xs">
                  {elapsedMs} ms
                </Badge>
              )}
              <Button
                variant="ghost"
                size="sm"
                onClick={clear}
                disabled={busy || messages.length === 0}
              >
                <Trash2 className="size-3.5 mr-1" />
                Clear
              </Button>
            </div>
          </div>
        </CardHeader>

        <div
          ref={scrollRef}
          onScroll={onScroll}
          className="flex-1 overflow-y-auto p-4 space-y-4"
        >
          {messages.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center text-center text-muted-foreground">
              <Brain className="size-10 mb-3 opacity-40" />
              <p className="text-sm font-medium">Start a conversation</p>
              <p className="text-xs mt-1">
                Try: <em>&quot;Explain recursion in one sentence&quot;</em>
              </p>
            </div>
          ) : (
            messages.map((m, i) => <Bubble key={i} msg={m} />)
          )}
          {error && (
            <div className="text-xs text-destructive bg-destructive/10 border border-destructive/30 rounded-md p-3 font-mono break-all">
              {error}
            </div>
          )}
        </div>

        {/* Input */}
        <div className="border-t p-3 space-y-2">
          <div className="flex gap-2 items-end">
            <Textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Type a message… (Enter to send, Shift+Enter for newline)"
              className="resize-none min-h-[44px] max-h-[160px]"
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  send();
                }
              }}
              rows={1}
              disabled={busy}
            />
            {busy ? (
              <Button variant="destructive" size="icon" onClick={stop}>
                <Square className="size-4" />
              </Button>
            ) : (
              <Button
                size="icon"
                onClick={send}
                disabled={!input.trim()}
                className="bg-emerald-600 hover:bg-emerald-700 text-white"
              >
                <Send className="size-4" />
              </Button>
            )}
          </div>
          {!autoScroll && (
            <Button
              variant="outline"
              size="sm"
              className="w-full"
              onClick={() => {
                setAutoScroll(true);
                if (scrollRef.current) {
                  scrollRef.current.scrollTop =
                    scrollRef.current.scrollHeight;
                }
              }}
            >
              <ArrowDown className="size-3.5 mr-1" />
              Scroll to bottom
            </Button>
          )}
        </div>
      </Card>

      {/* Settings sidebar */}
      <Card className="h-fit">
        <CardHeader className="pb-3">
          <CardTitle className="text-sm">Settings</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="space-y-2">
            <Label htmlFor="system">System prompt</Label>
            <Textarea
              id="system"
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
              className="resize-none text-xs"
              rows={4}
              placeholder="You are a helpful assistant…"
            />
          </div>

          <div className="space-y-2">
            <Label>Reasoning effort</Label>
            <Select
              value={reasoningEffort}
              onValueChange={(v) =>
                setReasoningEffort(v as typeof reasoningEffort)
              }
            >
              <SelectTrigger className="w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="no_think">
                  no_think
                  <span className="text-muted-foreground ml-2">
                    (Hy3 — skip CoT)
                  </span>
                </SelectItem>
                <SelectItem value="low">low</SelectItem>
                <SelectItem value="medium">
                  medium
                  <span className="text-muted-foreground ml-2">(→ high)</span>
                </SelectItem>
                <SelectItem value="high">high</SelectItem>
              </SelectContent>
            </Select>
            <p className="text-xs text-muted-foreground">
              OpenAI&apos;s <code>medium</code> maps to Hy3&apos;s{" "}
              <code>high</code>.
            </p>
          </div>

          <div className="flex items-center justify-between">
            <div>
              <Label htmlFor="stream-toggle">Stream response</Label>
              <p className="text-xs text-muted-foreground">
                Token-by-token SSE
              </p>
            </div>
            <Switch
              id="stream-toggle"
              checked={streaming}
              onCheckedChange={setStreaming}
            />
          </div>

          <div className="border-t pt-3 space-y-1.5 text-xs">
            <div className="flex justify-between">
              <span className="text-muted-foreground">preserved_thinking</span>
              <Badge className="bg-emerald-500/15 text-emerald-700 dark:text-emerald-400 border-emerald-500/30 text-xs">
                always ON
              </Badge>
            </div>
            <div className="flex justify-between">
              <span className="text-muted-foreground">model</span>
              <span className="font-mono">hy3</span>
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

function Bubble({ msg }: { msg: PlaygroundMessage }) {
  const isUser = msg.role === "user";
  return (
    <div className={`flex ${isUser ? "justify-end" : "justify-start"}`}>
      <div
        className={`max-w-[85%] sm:max-w-[75%] rounded-2xl px-4 py-2.5 ${
          isUser
            ? "bg-emerald-600 text-white rounded-br-md"
            : "bg-muted rounded-bl-md"
        }`}
      >
        {msg.reasoning && !isUser && (
          <details className="mb-2 group">
            <summary className="text-xs opacity-70 cursor-pointer flex items-center gap-1 select-none">
              <Brain className="size-3" />
              {msg.streaming && !msg.content
                ? "Thinking…"
                : "Reasoning"}
            </summary>
            <pre className="text-xs opacity-80 whitespace-pre-wrap mt-1.5 font-mono leading-relaxed">
              {msg.reasoning}
            </pre>
          </details>
        )}
        <div
          className={`text-sm whitespace-pre-wrap break-words ${
            isUser ? "" : "text-foreground"
          }`}
        >
          {msg.content || (msg.streaming && !isUser ? "" : "")}
          {msg.streaming && !isUser && (
            <Loader2 className="size-3.5 inline-block ml-1 animate-spin align-text-bottom" />
          )}
        </div>
      </div>
    </div>
  );
}
