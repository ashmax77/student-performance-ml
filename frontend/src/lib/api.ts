import type { HealthResponse, PredictResponse, StudentFeaturePayload } from "./types";

async function readError(response: Response): Promise<string> {
  try {
    const data = await response.json();
    if (typeof data?.detail === "string") return data.detail;
    if (Array.isArray(data?.detail)) {
      return data.detail.map((item: { msg?: string }) => item.msg ?? String(item)).join("; ");
    }
    if (typeof data?.error === "string") return data.error;
  } catch {
    /* fall through */
  }
  return `Request failed (${response.status})`;
}

/** Browser → Next.js proxy → FastAPI /health */
export async function fetchHealth(): Promise<HealthResponse> {
  const response = await fetch("/api/backend/health", { cache: "no-store" });
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  return response.json() as Promise<HealthResponse>;
}

/** Browser → Next.js proxy → FastAPI /predict */
export async function fetchPredict(
  payload: StudentFeaturePayload,
): Promise<PredictResponse> {
  const response = await fetch("/api/backend/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    throw new Error(await readError(response));
  }
  return response.json() as Promise<PredictResponse>;
}
