/** Server-side FastAPI origin for Next.js route-handler proxies. */
export function getFastApiBaseUrl(): string {
  return (process.env.FASTAPI_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");
}
