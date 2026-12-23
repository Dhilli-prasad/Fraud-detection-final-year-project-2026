"""Validation helpers for the source and cleaned insurance claims tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML configuration from an explicit path."""
    import yaml

    config_path = Path(path).expanduser()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must contain a YAML mapping: {config_path}")
    return config


def load_claims_csv(path: str | Path, target_column: str) -> pd.DataFrame:
    """Read a claims CSV without changing it and require the target column."""
    csv_path = Path(path).expanduser()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Claims CSV not found: {csv_path}")
    frame = pd.read_csv(csv_path, low_memory=False)
    validate_required_columns(frame, (target_column,))
    return frame


def validate_required_columns(
    frame: pd.DataFrame, required_columns: list[str] | tuple[str, ...]
) -> None:
    """Raise a useful error when expected source columns are absent."""
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Required column(s) missing: {', '.join(missing)}")


def validate_target_values(
    frame: pd.DataFrame, target_column: str, target_mapping: dict[str, int]
) -> None:
    """Require a complete target column whose values are all explicitly mapped."""
    validate_required_columns(frame, (target_column,))
    if frame[target_column].isna().any():
        raise ValueError(f"Target column {target_column!r} contains missing values.")

    observed = set(frame[target_column].astype(str).unique())
    allowed = {str(value) for value in target_mapping}
    unexpected = sorted(observed - allowed)
    if unexpected:
        raise ValueError(
            f"Unexpected values in target column {target_column!r}: "
            f"{', '.join(unexpected)}. Expected only: {', '.join(sorted(allowed))}"
        )
    if not observed:
        raise ValueError(f"Target column {target_column!r} contains no values.")
