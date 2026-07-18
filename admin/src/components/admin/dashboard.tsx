"use client";

import { useEffect, useState } from "react";
import {
  Activity,
  Brain,
  CheckCircle2,
  Cpu,
  Globe,
  RefreshCw,
  Server,
  XCircle,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { getHealth, getModels } from "@/lib/proxy";
import type { HealthResponse, ModelList } from "@/lib/types";

interface DashboardProps {
  onStatusChange?: (up: boolean | null) => void;
}

export function Dashboard({ onStatusChange }: DashboardProps) {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [models, setModels] = useState<ModelList | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);

  async function refresh() {
    setLoading(true);
    setError(null);
    const t0 = performance.now();
    try {
      const [h, m] = await Promise.all([getHealth(), getModels()]);
      setHealth(h);
      setModels(m);
      setLatencyMs(Math.round(performance.now() - t0));
      onStatusChange?.(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      onStatusChange?.(false);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    refresh();
    const id = setInterval(refresh, 15000);
    return () => clearInterval(id);
  }, []);

  const isUp = !!health && health.status === "ok";

  return (
    <div className="space-y-6">
      {/* Status hero */}
      <Card
        className={
          isUp
            ? "border-emerald-500/30 bg-emerald-500/5"
            : error
              ? "border-destructive/30 bg-destructive/5"
              : ""
        }
      >
        <CardHeader className="pb-3">
          <div className="flex items-center justify-between">
            <CardTitle className="text-base flex items-center gap-2">
              {isUp ? (
                <CheckCircle2 className="size-5 text-emerald-600 dark:text-emerald-400" />
              ) : error ? (
                <XCircle className="size-5 text-destructive" />
              ) : (
                <Activity className="size-5 text-muted-foreground animate-pulse" />
              )}
              Proxy Status
            </CardTitle>
            <Button
              variant="ghost"
              size="sm"
              onClick={refresh}
              disabled={loading}
            >
              <RefreshCw
                className={`size-3.5 mr-1 ${loading ? "animate-spin" : ""}`}
              />
              Refresh
            </Button>
          </div>
        </CardHeader>
        <CardContent>
          {error ? (
            <div className="space-y-2">
              <p className="text-sm text-destructive font-medium">
                Proxy unreachable
              </p>
              <p className="text-xs text-muted-foreground font-mono break-all">
                {error}
              </p>
              <p className="text-xs text-muted-foreground mt-2">
                Start it with:{" "}
                <code className="bg-muted px-1.5 py-0.5 rounded text-xs">
                  cd hy3-openai-proxy && python -m hy3_proxy.server
                </code>
              </p>
            </div>
          ) : health ? (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
              <Stat
                label="Status"
                value={health.status.toUpperCase()}
                tone={isUp ? "good" : "bad"}
              />
              <Stat
                label="Latency"
                value={latencyMs != null ? `${latencyMs} ms` : "—"}
              />
              <Stat label="Model" value={models?.data[0]?.id ?? "—"} />
              <Stat
                label="Upstream"
                value={
                  health.upstream
                    .replace("https://", "")
                    .replace("http://", "")
                    .split("/")[0]
                }
              />
            </div>
          ) : (
            <p className="text-sm text-muted-foreground">Checking…</p>
          )}
        </CardContent>
      </Card>

      {/* Detail cards */}
      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-sm flex items-center gap-2">
              <Server className="size-4 text-muted-foreground" />
              Endpoints
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-2">
            {[
              ["POST", "/v1/chat/completions"],
              ["GET", "/v1/models"],
              ["GET", "/v1/models/:id"],
              ["GET", "/v1/health"],
            ].map(([method, path]) => (
              <div
                key={path}
                className="flex items-center gap-2 text-xs font-mono"
              >
                <Badge
                  variant="outline"
                  className={`w-12 justify-center ${
                    method === "POST"
                      ? "text-emerald-600 border-emerald-500/40"
                      : "text-amber-600 border-amber-500/40"
                  }`}
                >
                  {method}
                </Badge>
                <span className="text-foreground">{path}</span>
              </div>
            ))}
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-sm flex items-center gap-2">
              <Cpu className="size-4 text-muted-foreground" />
              Model Info
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-2">
            <Row label="ID" value={models?.data[0]?.id ?? "—"} />
            <Row
              label="Owner"
              value={models?.data[0]?.owned_by ?? "—"}
            />
            <Row
              label="Created"
              value={
                models?.data[0]?.created
                  ? new Date(models.data[0].created * 1000).toLocaleDateString()
                  : "—"
              }
            />
            <Row label="Object" value={models?.data[0]?.object ?? "—"} />
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-sm flex items-center gap-2">
              <Brain className="size-4 text-muted-foreground" />
              Reasoning
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-2 text-xs">
            <Row label="preserved_thinking" value="always ON" />
            <Row
              label="reasoning_content"
              value="streamed"
            />
            <Row
              label="effort enum"
              value="low · medium · high · no_think"
            />
            <p className="text-muted-foreground pt-2 leading-relaxed">
              Per project requirement, CoT is preserved across all turns.
              OpenAI&apos;s <code>medium</code> maps to Hy3&apos;s{" "}
              <code>high</code>.
            </p>
          </CardContent>
        </Card>
      </div>

      {/* Upstream info */}
      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="text-sm flex items-center gap-2">
            <Globe className="size-4 text-muted-foreground" />
            Upstream Connection
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid sm:grid-cols-2 gap-4 text-sm">
            <Row
              label="Space URL"
              value={health?.upstream ?? "—"}
              mono
            />
            <Row
              label="API name"
              value="/chat (Gradio api_chat)"
              mono
            />
            <Row
              label="Transport"
              value="gradio_client → SSE"
            />
            <Row
              label="Concurrency"
              value="64 (Space-wide cap)"
            />
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

function Stat({
  label,
  value,
  tone,
}: {
  label: string;
  value: string;
  tone?: "good" | "bad";
}) {
  return (
    <div>
      <p className="text-xs text-muted-foreground uppercase tracking-wide">
        {label}
      </p>
      <p
        className={`text-base font-semibold mt-0.5 ${
          tone === "good"
            ? "text-emerald-600 dark:text-emerald-400"
            : tone === "bad"
              ? "text-destructive"
              : ""
        }`}
      >
        {value}
      </p>
    </div>
  );
}

function Row({
  label,
  value,
  mono,
}: {
  label: string;
  value: string;
  mono?: boolean;
}) {
  return (
    <div className="flex items-start justify-between gap-3">
      <span className="text-xs text-muted-foreground shrink-0">{label}</span>
      <span
        className={`text-xs text-right break-all ${
          mono ? "font-mono" : ""
        }`}
      >
        {value}
      </span>
    </div>
  );
}
