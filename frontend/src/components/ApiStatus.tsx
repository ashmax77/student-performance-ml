"use client";

import { useEffect, useState } from "react";

import { fetchHealth } from "@/lib/api";
import type { HealthResponse } from "@/lib/types";

type StatusState =
  | { kind: "loading" }
  | { kind: "ok"; health: HealthResponse }
  | { kind: "error"; message: string };

export function ApiStatus() {
  const [state, setState] = useState<StatusState>({ kind: "loading" });

  useEffect(() => {
    let cancelled = false;
    fetchHealth()
      .then((health) => {
        if (!cancelled) setState({ kind: "ok", health });
      })
      .catch((error: unknown) => {
        if (!cancelled) {
          setState({
            kind: "error",
            message: error instanceof Error ? error.message : "API unreachable",
          });
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  if (state.kind === "loading") {
    return <p className="api-status api-status--muted">Checking FastAPI…</p>;
  }

  if (state.kind === "error") {
    return (
      <p className="api-status api-status--warn" role="status">
        API offline — {state.message}
      </p>
    );
  }

  const { health } = state;
  const source = health.model_source ?? "unknown";
  const alias = health.alias ? `@${health.alias}` : "";
  const version = health.version ? ` v${health.version}` : "";

  return (
    <p className="api-status api-status--ok" role="status">
      API {health.status}
      {health.model_loaded ? ` · ${source}${alias}${version}` : " · model not loaded"}
    </p>
  );
}
