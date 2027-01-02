import type { NextConfig } from "next";

const apiOrigin = "http://127.0.0.1:8000";
const apiPaths = ["/api/v1/health", "/api/v1/openapi.json"];

const config: NextConfig = {
  agentRules: false,
  experimental: { agentUpgrade: false },
  devIndicators: false,
  poweredByHeader: false,
  async rewrites() {
    return apiPaths.map((source) => ({ source, destination: `${apiOrigin}${source}` }));
  },
};

export default config;
