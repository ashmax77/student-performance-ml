"""Evidence that the drift check works: flag rates on normal vs deliberately shifted data.

Writes reports/drift_check_evidence.csv and reports/figures/drift_check_evidence.png.
Uses held-out test rows as "normal" traffic and applies fixed, documented shifts.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.drift import (  # noqa: E402
    build_reference,
    check_batch_drift,
    row_drift_flag_rate,
)
from student_risk.models import load_split_for_training  # noqa: E402

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def _scenarios(clean: pd.DataFrame) -> dict[str, pd.DataFrame]:
    older = clean.copy()
    older["age"] = older["age"] + 4
    absent = clean.copy()
    absent["absences"] = absent["absences"] * 3 + 10
    one_sex = clean.copy()
    one_sex["sex"] = "F"
    combined = older.copy()
    combined["absences"] = absent["absences"]
    combined["failures"] = 3
    return {
        "Normal test rows": clean,
        "Age +4 years": older,
        "Absences x3 + 10": absent,
        "All students female": one_sex,
        "Age, absences, failures shifted": combined,
    }


def main() -> None:
    _, _, split = load_split_for_training()
    reference = build_reference(split.X_train)
    rows = []
    for name, frame in _scenarios(split.X_test).items():
        batch = check_batch_drift(frame, reference)
        rows.append(
            {
                "scenario": name,
                "n_rows": len(frame),
                "row_flag_rate": row_drift_flag_rate(frame, reference),
                "batch_features_drifted": int(batch["drifted"].sum()),
            }
        )
    table = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORTS_DIR / "drift_check_evidence.csv", index=False)
    print(table.round(3).to_string(index=False))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.8))
    colors = ["#0f766e"] + ["#b45309"] * (len(table) - 1)
    ys = range(len(table))[::-1]
    ax.barh(list(ys), table["row_flag_rate"] * 100, color=colors)
    ax.set_yticks(list(ys))
    ax.set_yticklabels(table["scenario"])
    for y, rate, n_drift in zip(ys, table["row_flag_rate"], table["batch_features_drifted"]):
        ax.text(rate * 100 + 1, y, f"{rate:.0%}  ({n_drift} features drifted in batch)", va="center", fontsize=8)
    ax.set_xlim(0, 130)
    ax.set_xlabel("% of requests flagged as unusual")
    ax.set_title("Per-request flags vs batch drift (batch check catches population shifts)", fontsize=10)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / "drift_check_evidence.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
