/** @type {import('next').NextConfig} */
const nextConfig = {
  // The page calls http://127.0.0.1:8000 directly. This rewrite remains as a
  // fallback. Its default 30s timeout is too short for a large upload.
  experimental: {
    proxyTimeout: 120_000,
  },
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        destination: "http://127.0.0.1:8000/api/:path*",
      },
    ];
  },
};

export default nextConfig;
