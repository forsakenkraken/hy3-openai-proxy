"use client";

import { useState } from "react";
import {
  BookOpen,
  LayoutDashboard,
  MessageSquare,
  Wrench,
} from "lucide-react";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import { Header } from "@/components/admin/header";
import { Dashboard } from "@/components/admin/dashboard";
import { ChatPlayground } from "@/components/admin/chat-playground";
import { ToolTester } from "@/components/admin/tool-tester";
import { ApiReference } from "@/components/admin/api-reference";

export default function Home() {
  const [proxyUp, setProxyUp] = useState<boolean | null>(null);
  const [tab, setTab] = useState<string>(() => {
    // Lazy init from localStorage — runs once, no effect needed.
    if (typeof window === "undefined") return "dashboard";
    return localStorage.getItem("hy3-admin-tab") || "dashboard";
  });

  function onTabChange(value: string) {
    setTab(value);
    try {
      localStorage.setItem("hy3-admin-tab", value);
    } catch {
      // ignore
    }
  }

  return (
    <div className="min-h-screen flex flex-col bg-background">
      <Header proxyUp={proxyUp} />

      <main className="flex-1 container mx-auto px-4 py-6 w-full max-w-7xl">
        <Tabs value={tab} onValueChange={onTabChange} className="w-full">
          <TabsList className="grid w-full grid-cols-2 sm:grid-cols-4 mb-6 h-auto">
            <TabsTrigger value="dashboard" className="py-2">
              <LayoutDashboard className="size-3.5 mr-1.5" />
              Dashboard
            </TabsTrigger>
            <TabsTrigger value="playground" className="py-2">
              <MessageSquare className="size-3.5 mr-1.5" />
              Playground
            </TabsTrigger>
            <TabsTrigger value="tools" className="py-2">
              <Wrench className="size-3.5 mr-1.5" />
              Tool Tester
            </TabsTrigger>
            <TabsTrigger value="api" className="py-2">
              <BookOpen className="size-3.5 mr-1.5" />
              API Reference
            </TabsTrigger>
          </TabsList>

          <TabsContent value="dashboard" className="mt-0">
            <Dashboard onStatusChange={setProxyUp} />
          </TabsContent>

          <TabsContent value="playground" className="mt-0">
            <ChatPlayground />
          </TabsContent>

          <TabsContent value="tools" className="mt-0">
            <ToolTester />
          </TabsContent>

          <TabsContent value="api" className="mt-0">
            <ApiReference />
          </TabsContent>
        </Tabs>
      </main>

      <footer className="border-t border-border bg-card/30 mt-auto">
        <div className="container mx-auto px-4 py-3 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-muted-foreground">
          <p>
            Hy3 OpenAI-Compatible Proxy · v0.1.0 · backend at{" "}
            <code className="font-mono">localhost:8787</code>
          </p>
          <p>
            Powered by{" "}
            <a
              href="https://huggingface.co/spaces/tencent/Hy3"
              target="_blank"
              rel="noreferrer"
              className="underline hover:text-foreground"
            >
              tencent/Hy3
            </a>
          </p>
        </div>
      </footer>
    </div>
  );
}
