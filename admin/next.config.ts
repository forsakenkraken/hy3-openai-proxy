import type { NextConfig } from "next";

const HY3_PROXY_PORT = process.env.HY3_PROXY_PORT || "8787";

const nextConfig: NextConfig = {
  output: "standalone",
  typescript: {
    ignoreBuildErrors: true,
  },
  reactStrictMode: false,
  // In sandbox preview the user accesses Next.js on port 3000 directly
  // (Caddy on port 81 is only used for the external preview URL). Forward
  // all /v1/* calls to the Hy3 Python proxy on localhost:8787.
  async rewrites() {
    return [
      {
        source: "/v1/:path*",
        destination: `http://127.0.0.1:${HY3_PROXY_PORT}/v1/:path*`,
      },
    ];
  },
};

export default nextConfig;
