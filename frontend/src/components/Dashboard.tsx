"use client";

import { useEffect, useState } from "react";

import { fetchHealth, fetchPredict } from "@/lib/api";
import type { HealthResponse, PredictResponse, StudentFeaturePayload } from "@/lib/types";

import { PredictForm } from "./PredictForm";
import { ResultView } from "./ResultView";

export function Dashboard() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetchHealth()
      .then((data) => {
        if (!cancelled) {
          setHealth(data);
          setHealthError(null);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setHealth(null);
          setHealthError(err instanceof Error ? err.message : "Health check failed");
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  async function handleSubmit(payload: StudentFeaturePayload) {
    setBusy(true);
    setError(null);
    try {
      const result = await fetchPredict(payload);
      setPrediction(result);
      try {
        const latest = await fetchHealth();
        setHealth(latest);
        setHealthError(null);
      } catch {
        /* keep prior health meta if refresh fails */
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Prediction failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="workspace">
      <PredictForm busy={busy} error={error} onSubmit={handleSubmit} />
      <ResultView prediction={prediction} health={health} healthError={healthError} />
    </div>
  );
}
