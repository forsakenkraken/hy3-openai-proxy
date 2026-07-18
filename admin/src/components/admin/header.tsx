"use client";

import { Activity, Zap } from "lucide-react";
import { Badge } from "@/components/ui/badge";

export function Header({ proxyUp }: { proxyUp: boolean | null }) {
  return (
    <header className="border-b border-border bg-card/50 backdrop-blur sticky top-0 z-40">
      <div className="container mx-auto px-4 py-3 flex items-center justify-between gap-4">
        <div className="flex items-center gap-3 min-w-0">
          <div className="size-9 rounded-lg bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 flex items-center justify-center shrink-0">
            <Zap className="size-5" />
          </div>
          <div className="min-w-0">
            <h1 className="text-base font-semibold tracking-tight truncate">
              Hy3 Proxy Admin
            </h1>
            <p className="text-xs text-muted-foreground truncate">
              OpenAI-compatible API · Tencent Hy3
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          {proxyUp === null ? (
            <Badge variant="outline" className="text-muted-foreground">
              <Activity className="size-3 mr-1 animate-pulse" />
              Checking…
            </Badge>
          ) : proxyUp ? (
            <Badge className="bg-emerald-500/15 text-emerald-700 dark:text-emerald-400 border-emerald-500/30">
              <span className="size-1.5 rounded-full bg-emerald-500 mr-1.5 animate-pulse" />
              Proxy online
            </Badge>
          ) : (
            <Badge variant="destructive">
              <span className="size-1.5 rounded-full bg-destructive mr-1.5" />
              Proxy offline
            </Badge>
          )}
        </div>
      </div>
    </header>
  );
}
