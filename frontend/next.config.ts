import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Required for the slim Docker runner image (copies .next/standalone).
  output: "standalone",
};

export default nextConfig;
