/** @type {import('next').NextConfig} */
const nextConfig = {
  // The Python backend runs on 8000 and is proxied through /api so the browser
  // never has to deal with a second origin (no CORS, no mixed content).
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
