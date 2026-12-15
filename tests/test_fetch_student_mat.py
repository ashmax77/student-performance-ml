from __future__ import annotations

import io
import sys
import unittest
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from fetch_student_mat import CSV_NAME, INNER_ZIP_NAME, extract_student_mat_csv  # noqa: E402


def _nested_uci_bytes(csv_text: str = "school;sex\nGP;F\n") -> bytes:
    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, "w") as inner:
        inner.writestr(CSV_NAME, csv_text)
        inner.writestr("student-por.csv", "school;sex\nMS;M\n")
    outer_buf = io.BytesIO()
    with zipfile.ZipFile(outer_buf, "w") as outer:
        outer.writestr(INNER_ZIP_NAME, inner_buf.getvalue())
        outer.writestr(".student.zip_old", b"ignored")
    return outer_buf.getvalue()


class FetchStudentMatTests(unittest.TestCase):
    def test_extracts_csv_from_nested_zip(self):
        payload = extract_student_mat_csv(_nested_uci_bytes("a;b\n1;2\n"))
        self.assertEqual(payload.decode("utf-8"), "a;b\n1;2\n")

    def test_missing_inner_zip_raises(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as outer:
            outer.writestr("readme.txt", "no inner zip")
        with self.assertRaises(FileNotFoundError):
            extract_student_mat_csv(buf.getvalue())

    def test_corrupt_inner_zip_raises_value_error(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as outer:
            outer.writestr(INNER_ZIP_NAME, b"not-a-zip")
        with self.assertRaises(ValueError) as ctx:
            extract_student_mat_csv(buf.getvalue())
        self.assertIn(INNER_ZIP_NAME, str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
