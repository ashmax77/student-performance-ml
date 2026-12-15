"use client";

import { FormEvent, useMemo, useState } from "react";

import {
  DEFAULT_FEATURES,
  DEFAULT_THRESHOLD,
  FEATURE_FIELDS,
} from "@/lib/features";
import type { StudentFeaturePayload } from "@/lib/types";

type PredictFormProps = {
  busy?: boolean;
  error?: string | null;
  onSubmit: (payload: StudentFeaturePayload) => void | Promise<void>;
};

export function PredictForm({ busy = false, error = null, onSubmit }: PredictFormProps) {
  const [values, setValues] = useState<Record<string, string | number>>(DEFAULT_FEATURES);
  const [threshold, setThreshold] = useState<string>(String(DEFAULT_THRESHOLD));
  const [useCustomThreshold, setUseCustomThreshold] = useState(true);

  const payload = useMemo(() => {
    const body: Record<string, string | number> = {};
    for (const field of FEATURE_FIELDS) {
      const raw = values[field.name];
      body[field.name] = field.kind === "number" ? Number(raw) : String(raw);
    }
    const result = body as unknown as StudentFeaturePayload;
    if (useCustomThreshold) {
      const parsed = Number(threshold);
      if (!Number.isNaN(parsed)) result.threshold = parsed;
    }
    return result;
  }, [threshold, useCustomThreshold, values]);

  function updateField(name: string, value: string, kind: "number" | "text" | "select") {
    setValues((prev) => ({
      ...prev,
      [name]: kind === "number" ? Number(value) : value,
    }));
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    await onSubmit(payload);
  }

  return (
    <form className="panel" onSubmit={handleSubmit}>
      <h2>Student features</h2>
      <p className="placeholder" style={{ marginBottom: "1rem" }}>
        v1 base inputs only — grades G1/G2/G3 are never sent.
      </p>
      <div className="form-grid">
        {FEATURE_FIELDS.map((field) => (
          <div className="field" key={field.name}>
            <label htmlFor={field.name}>{field.label}</label>
            {field.kind === "select" ? (
              <select
                id={field.name}
                name={field.name}
                value={String(values[field.name] ?? "")}
                onChange={(event) => updateField(field.name, event.target.value, "select")}
                disabled={busy}
              >
                {(field.options ?? []).map((option) => (
                  <option key={option} value={option}>
                    {option}
                  </option>
                ))}
              </select>
            ) : (
              <input
                id={field.name}
                name={field.name}
                type="number"
                min={field.min}
                max={field.max}
                step={field.step ?? 1}
                value={Number(values[field.name] ?? 0)}
                onChange={(event) => updateField(field.name, event.target.value, "number")}
                disabled={busy}
                required
              />
            )}
          </div>
        ))}
        <div className="field field--wide">
          <label htmlFor="threshold">
            <input
              type="checkbox"
              checked={useCustomThreshold}
              onChange={(event) => setUseCustomThreshold(event.target.checked)}
              disabled={busy}
              style={{ marginRight: "0.45rem" }}
            />
            Decision threshold (Phase 5 train-selected default 0.45)
          </label>
          <input
            id="threshold"
            name="threshold"
            type="number"
            min={0}
            max={1}
            step={0.01}
            value={threshold}
            onChange={(event) => setThreshold(event.target.value)}
            disabled={busy || !useCustomThreshold}
          />
        </div>
      </div>
      <div className="actions">
        <button type="submit" disabled={busy}>
          {busy ? "Scoring…" : "Run prediction"}
        </button>
        <button
          type="button"
          className="ghost"
          disabled={busy}
          onClick={() => {
            setValues(DEFAULT_FEATURES);
            setThreshold(String(DEFAULT_THRESHOLD));
            setUseCustomThreshold(true);
          }}
        >
          Reset sample
        </button>
      </div>
      {error ? <p className="form-error">{error}</p> : null}
    </form>
  );
}
