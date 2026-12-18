"""Seal artifacts: hash the champion joblib and save training reference statistics.

Run after training/promoting a model. It writes:
* ``models/<file>.joblib.sha256`` so serving can verify the file before loading it;
* ``configs/drift_reference.json`` (training means, category frequencies, missingness);
and prints the dataset hash, git commit, and split-index hash for the record.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.drift import (  # noqa: E402
    DEFAULT_DRIFT_REFERENCE_PATH,
    build_reference,
    save_reference,
)
from student_risk.governance import collect_provenance, write_sha256_sidecar  # noqa: E402
from student_risk.models import load_split_for_training  # noqa: E402
from student_risk.serving import DEFAULT_JOBLIB_PATH  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joblib", type=Path, default=DEFAULT_JOBLIB_PATH)
    parser.add_argument("--reference-out", type=Path, default=DEFAULT_DRIFT_REFERENCE_PATH)
    parser.add_argument("--skip-joblib", action="store_true", help="Only write the drift reference.")
    args = parser.parse_args()

    _, _, split = load_split_for_training()

    reference = build_reference(split.X_train)
    ref_path = save_reference(reference, args.reference_out)
    print(
        f"Wrote {ref_path.relative_to(PROJECT_ROOT)} "
        f"({len(reference['numeric'])} numeric, {len(reference['categorical'])} categorical "
        f"features, n={reference['n_rows']})"
    )

    if not args.skip_joblib:
        if args.joblib.is_file():
            side = write_sha256_sidecar(args.joblib)
            print(f"Wrote {side.name}: {side.read_text(encoding='utf-8').strip()}")
        else:
            print(f"No joblib at {args.joblib}; skipped hash sidecar.")

    print("Provenance:")
    print(json.dumps(collect_provenance(split), indent=2))


if __name__ == "__main__":
    main()
