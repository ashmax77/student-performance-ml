import { NextResponse } from "next/server";

import { getFastApiBaseUrl } from "@/lib/config";

export const dynamic = "force-dynamic";

export async function POST(request: Request) {
  let payload: unknown;
  try {
    payload = await request.json();
  } catch {
    return NextResponse.json({ detail: "Invalid JSON body" }, { status: 400 });
  }

  try {
    const response = await fetch(`${getFastApiBaseUrl()}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      cache: "no-store",
    });
    const body = await response.json();
    return NextResponse.json(body, { status: response.status });
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Unable to reach FastAPI /predict";
    return NextResponse.json(
      { detail: `Start the API first (uvicorn api.main:app). ${message}` },
      { status: 502 },
    );
  }
}
