import type { NextConfig } from "next";

// `/api/py/*` is the shiftlock Python API (`src/shiftlock/web.py`).
// - Development: it runs beside `next dev` (`uv run python -m shiftlock.web --port 8787`).
// - Production: set SHIFTLOCK_API_ORIGIN (server-side env, e.g. the Python backend's Vercel URL).
//   The browser only ever talks to this site; the OpenAI key lives only in the backend.
const PY_DEV_ORIGIN = "http://127.0.0.1:8787";

function apiOrigin(): string | null {
  if (process.env.NODE_ENV !== "production") return PY_DEV_ORIGIN;
  const origin = process.env.SHIFTLOCK_API_ORIGIN?.trim().replace(/\/+$/, "");
  return origin && /^https:\/\/[a-z0-9.-]+$/i.test(origin) ? origin : null;
}

const nextConfig: NextConfig = {
  devIndicators: false,
  async rewrites() {
    const origin = apiOrigin();
    return origin ? [{ source: "/api/py/:path*", destination: `${origin}/api/py/:path*` }] : [];
  },
};

export default nextConfig;
