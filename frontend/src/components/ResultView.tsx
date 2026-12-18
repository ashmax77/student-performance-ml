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
            <li>
              <strong>Input check:</strong>{" "}
              {!prediction.drift_checked
                ? "Not available (no training reference loaded)"
                : prediction.drift_flag
                  ? `Unusual vs training data: ${(prediction.drift_features ?? []).join(", ")}. Treat this score with extra caution.`
                  : "Looks similar to the training data"}
            </li>
          </ul>
          {prediction.top_contributions && prediction.top_contributions.length > 0 ? (
            <div className="shap-block">
              <h3>Top drivers (local SHAP)</h3>
              <ul className="shap-list">
                {prediction.top_contributions.map((item) => {
                  const sign = item.shap_value >= 0 ? "+" : "";
                  return (
                    <li key={item.feature} className="shap-row">
                      <span className="shap-feature">{item.feature}</span>
                      <span className={`shap-value ${item.direction}`}>
                        {sign}
                        {item.shap_value.toFixed(3)}
                      </span>
                    </li>
                  );
                })}
              </ul>
            </div>
          ) : null}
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
          <li>
            <strong>Model file hash:</strong>{" "}
            {health.artifact_sha256
              ? `${health.artifact_sha256.slice(0, 12)}… (${health.artifact_verified ? "verified" : "not verified"})`
              : "—"}
          </li>
        </ul>
      ) : null}
    </aside>
  );
}
