from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from student_risk.eda import run_eda

def main() -> None:
    saved_paths = run_eda()
    print(f"Wrote {len(saved_paths)} figures:")
    for path in saved_paths:
        print(f"  - {path.relative_to(PROJECT_ROOT)}")

if __name__ == "__main__":
    main()
