"""Check the configured primary feature set against the availability matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.preprocessing.schema_validator import load_config


def audit_feature_matrix(
    dataset_columns: list[str],
    matrix_path: str | Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Validate matrix coverage and ensure excluded fields are not predictors."""
    path = Path(matrix_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Feature availability matrix not found: {path}")
    matrix = pd.read_csv(path, dtype=str, keep_default_na=False)
    required_matrix_columns = {
        "Feature",
        "Availability_class",
        "Recommended_action",
    }
    absent = required_matrix_columns - set(matrix.columns)
    if absent:
        raise ValueError(f"Matrix column(s) missing: {', '.join(sorted(absent))}")
    if matrix["Feature"].duplicated().any():
        raise ValueError("Feature availability matrix contains duplicate feature names.")

    matrix_features = set(matrix["Feature"])
    source_features = set(dataset_columns)
    if matrix_features != source_features:
        missing = sorted(source_features - matrix_features)
        unexpected = sorted(matrix_features - source_features)
        raise ValueError(
            f"Feature matrix does not match the CSV. Missing={missing}; "
            f"unexpected={unexpected}"
        )

    feature_config = config["features"]
    primary = list(feature_config["primary"])
    excluded = set(feature_config["excluded"])
    target = config["dataset"]["target_column"]
    forbidden = excluded | {target}
    if len(primary) != len(set(primary)):
        raise ValueError("Primary feature configuration contains duplicates.")
    invalid_primary = sorted(set(primary) & forbidden)
    if invalid_primary:
        raise ValueError(
            f"Excluded/target columns are configured as predictors: {invalid_primary}"
        )
    unknown_primary = sorted(set(primary) - source_features)
    if unknown_primary:
        raise ValueError(f"Configured primary features are absent: {unknown_primary}")
    unclassified = sorted(source_features - set(primary) - excluded)
    unexpected_exclusions = sorted(excluded - source_features)
    if unclassified or unexpected_exclusions:
        raise ValueError(
            "Every non-primary source field must be explicitly classified. "
            f"Unclassified={unclassified}; unknown exclusions={unexpected_exclusions}"
        )

    matrix_by_feature = matrix.set_index("Feature")
    valid_availability = {
        "Available at initial claim assessment",
        "Available only after assessment",
        "Identifier",
        "Target",
        "Uncertain availability",
    }
    invalid_availability = sorted(
        set(matrix["Availability_class"]) - valid_availability
    )
    if invalid_availability:
        raise ValueError(
            f"Unknown availability class(es): {invalid_availability}"
        )
    non_available = [
        column
        for column in primary
        if matrix_by_feature.at[column, "Availability_class"]
        != "Available at initial claim assessment"
    ]
    if non_available:
        raise ValueError(
            "Primary features must be documented as available at assessment: "
            f"{non_available}"
        )

    return {
        "dataset_column_count": len(dataset_columns),
        "matrix_feature_count": len(matrix),
        "primary_feature_count": len(primary),
        "primary_features": primary,
        "excluded_features": sorted(excluded),
        "target_column": target,
        "target_in_primary_features": target in primary,
        "matrix_coverage_valid": True,
    }


def main() -> None:
    """Validate the configured feature list against the source CSV and matrix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/preprocessing.yaml"))
    parser.add_argument(
        "--matrix",
        type=Path,
        default=Path("FEATURE_AVAILABILITY_MATRIX.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/preprocessing/feature_audit.json"),
    )
    args = parser.parse_args()

    config = load_config(args.config)
    source_path = Path(config["dataset"]["input_path"])
    if not source_path.is_file():
        parser.error(f"Source CSV not found: {source_path}")
    columns = list(pd.read_csv(source_path, nrows=0).columns)
    report = audit_feature_matrix(columns, args.matrix, config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Feature matrix verified: {report['matrix_feature_count']} columns; "
        f"{report['primary_feature_count']} conservative predictors."
    )


if __name__ == "__main__":
    main()
