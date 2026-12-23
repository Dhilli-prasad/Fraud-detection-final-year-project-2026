"""Verify deployment copies of the frozen model and metadata without loading them."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "FINAL_EVALUATION_FREEZE.json"
MODEL_RELATIVE = Path("artifacts/selected_model/provisional_calibrated_model.joblib")
METADATA_RELATIVE = Path("artifacts/selected_model/provisional_calibrated_model.json")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path) -> list[str]:
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = freeze.get("sha256", {})
    if freeze.get("freeze_status") != "frozen_before_holdout_access":
        raise ValueError("Freeze record is not in its approved state")
    if not expected.get("model") or not expected.get("metadata"):
        raise ValueError("Freeze record has no model and metadata hashes")

    verified = []
    for relative, key in ((MODEL_RELATIVE, "model"), (METADATA_RELATIVE, "metadata")):
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Required frozen artifact is missing: {relative.as_posix()}")
        actual = sha256(path)
        if actual.casefold() != expected[key].casefold():
            raise ValueError(f"Frozen artifact integrity check failed: {relative.as_posix()}")
        verified.append(relative.as_posix())
    return verified


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_root", nargs="?", type=Path, default=ROOT)
    args = parser.parse_args()
    try:
        for item in verify(args.artifact_root.resolve()):
            print(f"verified: {item}")
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        print(f"artifact verification failed: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
