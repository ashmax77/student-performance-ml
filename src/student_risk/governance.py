"""Artifact governance: content hashes, run provenance, and checked model loading.

Three things are recorded or enforced here:

* ``dataset_sha256`` - which exact CSV the model was trained on.
* ``git_commit`` / ``split_index_hash`` - which code and which train/test rows.
* A joblib model file is hashed and compared with a trusted SHA-256 *before*
  ``joblib.load`` runs, because loading a pickle can execute arbitrary code.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .data import DEFAULT_DATA_PATH, PROJECT_ROOT

HASH_CHUNK_BYTES = 1024 * 1024
UNAVAILABLE = "unavailable"
SIDECAR_SUFFIX = ".sha256"
ENV_EXPECTED_SHA256 = "STUDENT_RISK_JOBLIB_SHA256"
ENV_REQUIRE_HASH = "STUDENT_RISK_REQUIRE_HASH"


class ArtifactIntegrityError(RuntimeError):
    """A model file does not match its trusted SHA-256 (or none is available in strict mode)."""


def sha256_file(path: Path | str) -> str:
    """SHA-256 of a file's bytes, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_index_hash(train_index: Iterable[Any], test_index: Iterable[Any]) -> str:
    """Order-independent SHA-256 of which row ids are in train and in test."""
    train = ",".join(str(i) for i in sorted(int(i) for i in train_index))
    test = ",".join(str(i) for i in sorted(int(i) for i in test_index))
    return hashlib.sha256(f"train:{train}|test:{test}".encode("utf-8")).hexdigest()


def git_state(repo_root: Path | None = None) -> dict[str, str]:
    """Current git commit and whether the working tree has uncommitted changes."""
    root = str(repo_root or PROJECT_ROOT)

    def _run(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip()

    commit = _run("rev-parse", "HEAD")
    if not commit:
        return {"git_commit": UNAVAILABLE, "git_dirty": UNAVAILABLE}
    status = _run("status", "--porcelain")
    dirty = UNAVAILABLE if status is None else str(bool(status)).lower()
    return {"git_commit": commit, "git_dirty": dirty}


def collect_provenance(
    split: Any | None = None,
    *,
    data_path: Path | str | None = None,
) -> dict[str, str]:
    """
    Dataset hash, git state, and split-index hash for a training run.

    Never raises for a missing piece: that field is set to ``"unavailable"`` so
    logging a run cannot fail because of governance metadata.
    """
    path = Path(data_path) if data_path is not None else DEFAULT_DATA_PATH
    try:
        dataset = sha256_file(path)
    except OSError:
        dataset = UNAVAILABLE
    out = {"dataset_sha256": dataset, **git_state()}
    if split is not None:
        out["split_index_hash"] = split_index_hash(split.X_train.index, split.X_test.index)
        out["n_train"] = str(len(split.X_train))
        out["n_test"] = str(len(split.X_test))
    else:
        out["split_index_hash"] = UNAVAILABLE
    return out


def sidecar_path(path: Path | str) -> Path:
    path = Path(path)
    return path.with_name(path.name + SIDECAR_SUFFIX)


def write_sha256_sidecar(path: Path | str) -> Path:
    """Write ``<file>.sha256`` holding the file's current SHA-256; returns the sidecar path."""
    target = sidecar_path(path)
    target.write_text(sha256_file(path) + "\n", encoding="utf-8")
    return target


def _read_sidecar(path: Path) -> str | None:
    side = sidecar_path(path)
    if not side.is_file():
        return None
    text = side.read_text(encoding="utf-8").strip()
    return text.split()[0].lower() if text else None


@dataclass(frozen=True)
class IntegrityResult:
    sha256: str
    verified: bool
    reference: str  # "env", "sidecar", or "none"


def verify_artifact(
    path: Path | str,
    *,
    expected_sha256: str | None = None,
    require_reference: bool | None = None,
) -> IntegrityResult:
    """
    Check a model file's SHA-256 against a trusted value *before* loading it.

    The trusted value is ``expected_sha256``, else ``STUDENT_RISK_JOBLIB_SHA256``,
    else the ``<file>.sha256`` sidecar. A mismatch always raises. With no trusted
    value the file is returned as ``verified=False`` (so existing setups keep
    working), unless strict mode is on (``require_reference`` or
    ``STUDENT_RISK_REQUIRE_HASH=1``), which raises instead.
    """
    file_path = Path(path)
    actual = sha256_file(file_path)

    reference = "env"
    expected = expected_sha256 or os.environ.get(ENV_EXPECTED_SHA256)
    if not expected:
        expected = _read_sidecar(file_path)
        reference = "sidecar"
    if expected:
        if actual.lower() != expected.strip().lower():
            raise ArtifactIntegrityError(
                f"SHA-256 mismatch for {file_path.name}: expected {expected.strip().lower()[:12]}..., "
                f"got {actual[:12]}.... Refusing to load a model that does not match its recorded hash."
            )
        return IntegrityResult(sha256=actual, verified=True, reference=reference)

    strict = (
        require_reference
        if require_reference is not None
        else os.environ.get(ENV_REQUIRE_HASH, "0").lower() in {"1", "true", "yes"}
    )
    if strict:
        raise ArtifactIntegrityError(
            f"No trusted SHA-256 for {file_path.name} (no sidecar or "
            f"{ENV_EXPECTED_SHA256}) and strict mode is on."
        )
    return IntegrityResult(sha256=actual, verified=False, reference="none")
