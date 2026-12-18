"use client";

import type { HealthResponse, PredictResponse } from "@/lib/types";

type ResultViewProps = {
  prediction: PredictResponse | null;
  health: HealthResponse | null;
  healthError?: string | null;
};

export function ResultView({ prediction, health, healthError = null }: ResultViewProps) {
  return (
    <aside className="panel result-stack">
      <h2>Result</h2>
      {!prediction ? (
        <p className="placeholder">Run a prediction to see class, probability, and threshold.</p>
      ) : (
        <>
          <div className={`result-banner ${prediction.at_risk ? "at-risk" : "clear"}`}>
            <h3>{prediction.at_risk ? "At risk" : "Not at risk"}</h3>
            <p>
              Class {prediction.predicted_class} · feature set {prediction.feature_set_version} ·{" "}
              model {prediction.model_version}
            </p>
          </div>
          <dl className="metric-row">
            <div className="metric">
              <dt>Probability</dt>
              <dd>{(prediction.probability * 100).toFixed(1)}%</dd>
            </div>
            <div className="metric">
              <dt>Threshold</dt>
              <dd>{prediction.threshold.toFixed(2)}</dd>
            </div>
          </dl>
          <ul className="meta-list">
            <li>
              <strong>Human review:</strong>{" "}
              {prediction.requires_human_review ? "Required (decision support only)" : "Optional"}
            </li>
            <li>
              <strong>Model version:</strong> {prediction.model_version}
            </li>
            <li>
              <strong>Limitations:</strong> {prediction.limitations}
            </li>
          </ul>
        </>
      )}

      <h2 style={{ marginTop: "0.5rem" }}>Model meta</h2>
      {healthError ? <p className="form-error">{healthError}</p> : null}
      {!health && !healthError ? (
        <p className="placeholder">Waiting for /health…</p>
      ) : null}
      {health ? (
        <ul className="meta-list">
          <li>
            <strong>Status:</strong> {health.status}
            {health.model_loaded ? " (loaded)" : " (not loaded)"}
          </li>
          <li>
            <strong>Source:</strong> {health.model_source ?? "—"}
          </li>
          <li>
            <strong>URI:</strong> {health.model_uri ?? "—"}
          </li>
          <li>
            <strong>Registry:</strong>{" "}
            {health.registered_model
              ? `${health.registered_model}${health.alias ? `@${health.alias}` : ""}${
                  health.version ? ` v${health.version}` : ""
                }`
              : "—"}
          </li>
          <li>
            <strong>Feature set:</strong> {health.feature_set_version}
          </li>
          <li>
            <strong>API default threshold:</strong> {health.default_threshold}
          </li>
        </ul>
      ) : null}
    </aside>
  );
}
