import { NextResponse } from "next/server";

import { getFastApiBaseUrl } from "@/lib/config";

export const dynamic = "force-dynamic";

export async function GET() {
  try {
    const response = await fetch(`${getFastApiBaseUrl()}/health`, {
      cache: "no-store",
    });
    const body = await response.json();
    return NextResponse.json(body, { status: response.status });
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Unable to reach FastAPI /health";
    return NextResponse.json(
      {
        status: "unreachable",
        model_loaded: false,
        error: message,
        detail: `Start the API first (uvicorn api.main:app). ${message}`,
      },
      { status: 502 },
    );
  }
}
