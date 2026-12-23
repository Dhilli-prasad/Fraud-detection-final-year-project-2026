"""Apply documented, reversible value-code handling to a copy of the claims CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.preprocessing.schema_validator import (
    load_claims_csv,
    load_config,
    validate_target_values,
)


def clean_claims_dataframe(
    frame: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Return a cleaned copy and a row-preserving transformation log."""
    dataset_config = config["dataset"]
    target_column = dataset_config["target_column"]
    target_mapping = config["target_mapping"]
    validate_target_values(frame, target_column, target_mapping)

    cleaned = frame.copy(deep=True)
    transformations: list[dict[str, Any]] = []
    for column, codes in config.get("missing_value_codes", {}).items():
        if column not in cleaned.columns:
            raise ValueError(f"Configured missing-value column {column!r} is absent.")
        mask = cleaned[column].isin(codes)
        replacement_count = int(mask.sum())
        if replacement_count:
            cleaned.loc[mask, column] = np.nan
        transformations.append(
            {
                "column": column,
                "codes_interpreted_as_missing": list(codes),
                "replaced_count": replacement_count,
                "decision": "Replace the configured sentinel with missing; retain the row.",
            }
        )

    cleaned[target_column] = (
        cleaned[target_column].astype(str).map(target_mapping).astype("int8")
    )
    transformations.append(
        {
            "column": target_column,
            "mapping": target_mapping,
            "transformed_count": int(len(cleaned)),
            "decision": "Encode the validated label only; do not use it as an input feature.",
        }
    )

    if len(cleaned) != len(frame):
        raise RuntimeError("Cleaning unexpectedly changed the number of source rows.")
    return cleaned, transformations


def _target_counts(frame: pd.DataFrame, target_column: str) -> dict[str, int]:
    return {
        str(value): int(count)
        for value, count in frame[target_column].value_counts(dropna=False).items()
    }


def clean_csv(
    input_path: str | Path,
    output_path: str | Path,
    report_path: str | Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Clean to a separate CSV and write an aggregate transformation manifest."""
    source = Path(input_path).expanduser()
    frame = load_claims_csv(source, config["dataset"]["target_column"])
    target_column = config["dataset"]["target_column"]
    cleaned, transformations = clean_claims_dataframe(frame, config)

    destination = Path(output_path).expanduser()
    report_destination = Path(report_path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    report_destination.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(destination, index=False)

    report = {
        "source_path": str(source),
        "cleaned_path": str(destination),
        "source_shape": {"rows": int(frame.shape[0]), "columns": int(frame.shape[1])},
        "cleaned_shape": {
            "rows": int(cleaned.shape[0]),
            "columns": int(cleaned.shape[1]),
        },
        "source_missing_cells": int(frame.isna().sum().sum()),
        "cleaned_missing_cells": int(cleaned.isna().sum().sum()),
        "source_target_counts": _target_counts(frame, target_column),
        "cleaned_target_counts": _target_counts(cleaned, target_column),
        "rows_removed": 0,
        "source_modified": False,
        "transformations": transformations,
    }
    report_destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    """Run configured cleaning while keeping the source CSV untouched."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/preprocessing.yaml"))
    parser.add_argument("--input", type=Path, help="Override the configured source CSV.")
    parser.add_argument("--output", type=Path, help="Override the cleaned CSV path.")
    parser.add_argument("--report", type=Path, help="Override the JSON manifest path.")
    args = parser.parse_args()

    config = load_config(args.config)
    dataset = config["dataset"]
    report_path = args.report or Path("reports/preprocessing/cleaning_manifest.json")
    report = clean_csv(
        args.input or dataset["input_path"],
        args.output or dataset["cleaned_path"],
        report_path,
        config,
    )
    print(
        f"Cleaned copy saved: {report['cleaned_path']} "
        f"({report['cleaned_shape']['rows']} rows; source unchanged)."
    )
    print(f"Transformation manifest saved: {report_path}")


if __name__ == "__main__":
    main()
