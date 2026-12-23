"""Save and load local experimental baseline pipelines with JSON metadata."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np


_SLUG_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def _json_safe(value: Any) -> Any:
    """Convert NumPy values and estimator parameters into JSON-safe values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def save_model_artifact(
    slug: str,
    fitted_pipeline: Any,
    metadata: dict[str, Any],
    artifact_dir: str | Path,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Serialize a fitted pipeline and a matching metadata JSON file."""
    if not _SLUG_PATTERN.fullmatch(slug):
        raise ValueError(f"Unsafe model artifact name: {slug!r}")
    destination = Path(artifact_dir)
    model_path = destination / f"{slug}.joblib"
    metadata_path = destination / f"{slug}.json"
    if not overwrite and (model_path.exists() or metadata_path.exists()):
        raise FileExistsError(
            f"Model artifact already exists for {slug!r}; use --overwrite to replace it."
        )
    destination.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted_pipeline, model_path, compress=3)
    metadata_path.write_text(
        json.dumps(_json_safe(metadata), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return model_path, metadata_path


def load_model_artifact(path: str | Path) -> Any:
    """Load a trusted local Joblib model artifact."""
    artifact_path = Path(path).expanduser()
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")
    return joblib.load(artifact_path)
