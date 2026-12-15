"""Download UCI Student Performance Math CSV into data/student-mat.csv.

The UCI archive is a zip that contains another ``student.zip``; the CSV lives
in the inner archive. This script unwraps that layout so CI and local setup
share one reliable fetch path.
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = PROJECT_ROOT / "data" / "student-mat.csv"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
INNER_ZIP_NAME = "student.zip"
CSV_NAME = "student-mat.csv"


def extract_student_mat_csv(outer_zip_bytes: bytes) -> bytes:
    """Unwrap UCI outer zip → inner student.zip → student-mat.csv bytes."""
    try:
        with zipfile.ZipFile(io.BytesIO(outer_zip_bytes)) as outer:
            names = outer.namelist()
            if INNER_ZIP_NAME not in names:
                raise FileNotFoundError(
                    f"Expected inner archive {INNER_ZIP_NAME!r} in UCI zip; found {names}"
                )
            inner_bytes = outer.read(INNER_ZIP_NAME)
    except zipfile.BadZipFile as exc:
        raise ValueError("UCI download is not a valid zip archive") from exc

    try:
        with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
            if CSV_NAME not in inner.namelist():
                raise FileNotFoundError(
                    f"Expected {CSV_NAME!r} in {INNER_ZIP_NAME}; found {inner.namelist()}"
                )
            return inner.read(CSV_NAME)
    except zipfile.BadZipFile as exc:
        raise ValueError(
            f"Inner archive {INNER_ZIP_NAME!r} from UCI zip is corrupted or invalid"
        ) from exc


def fetch_student_mat(
    output_path: Path | None = None,
    *,
    url: str = UCI_ZIP_URL,
) -> Path:
    out = Path(output_path) if output_path is not None else DEFAULT_OUT
    out.parent.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(url, timeout=120) as response:
        outer_bytes = response.read()

    payload = extract_student_mat_csv(outer_bytes)
    out.write_bytes(payload)
    if out.stat().st_size < 1000:
        raise RuntimeError(f"Downloaded file looks too small: {out} ({out.stat().st_size} bytes)")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Destination CSV path (default: {DEFAULT_OUT})",
    )
    args = parser.parse_args()
    path = fetch_student_mat(args.output)
    print(f"Wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 — CLI exit code
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
