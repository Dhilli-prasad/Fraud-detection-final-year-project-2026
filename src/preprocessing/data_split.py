"""Create reproducible chronological splits and isolate the final test holdout."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd

from src.preprocessing.schema_validator import load_config, load_claims_csv


def assign_split_labels(
    frame: pd.DataFrame,
    year_column: str,
    split_years: dict[str, list[int]],
) -> pd.Series:
    """Assign each row to exactly one configured chronological partition."""
    if year_column not in frame.columns:
        raise ValueError(f"Year column {year_column!r} is missing.")
    if not frame.index.is_unique:
        raise ValueError("Source frame index must be unique before splitting.")
    year_to_split: dict[int, str] = {}
    for split_name, years in split_years.items():
        for year in years:
            year_number = int(year)
            if year_number in year_to_split:
                raise ValueError(f"Year {year_number} is assigned to multiple splits.")
            year_to_split[year_number] = split_name

    numeric_years = pd.to_numeric(frame[year_column], errors="coerce")
    invalid_years = numeric_years.isna() | (numeric_years.mod(1) != 0)
    observed_years = set(numeric_years.dropna().astype(int))
    unmapped_years = sorted(observed_years - set(year_to_split))
    if invalid_years.any() or unmapped_years:
        raise ValueError(
            f"Every row must have a configured integer year; "
            f"invalid={int(invalid_years.sum())}, "
            f"unmapped={unmapped_years}"
        )

    labels = numeric_years.astype(int).map(year_to_split)
    if labels.isna().any():
        raise ValueError("Some rows could not be assigned to a split.")
    return labels.rename("split")


def build_split_metadata(
    frame: pd.DataFrame,
    labels: pd.Series,
    year_column: str,
    target_column: str,
    target_mapping: dict[str, int],
) -> dict[str, Any]:
    """Summarize partition counts without recording individual row identifiers."""
    if not frame.index.equals(labels.index):
        raise ValueError("Split labels must align exactly with the frame index.")
    reverse_target = {int(value): str(key) for key, value in target_mapping.items()}
    metadata: dict[str, Any] = {"splits": {}, "row_overlap": False}
    index_sets = {
        name: set(labels.index[labels == name])
        for name in labels.unique()
    }
    for left_name, left_indices in index_sets.items():
        for right_name, right_indices in index_sets.items():
            if left_name < right_name and left_indices & right_indices:
                metadata["row_overlap"] = True
    if metadata["row_overlap"]:
        raise ValueError("A row was assigned to more than one partition.")

    for split_name in ("train", "validation", "final_test"):
        partition = frame.loc[labels == split_name]
        counts = partition[target_column].value_counts(dropna=False)
        target_counts = {
            reverse_target.get(int(value), str(value)): int(count)
            for value, count in counts.items()
        }
        metadata["splits"][split_name] = {
            "rows": int(len(partition)),
            "fraud_positive": target_counts.get("Yes", 0),
            "genuine": target_counts.get("No", 0),
            "class_counts": target_counts,
            "years": sorted(int(year) for year in partition[year_column].unique()),
        }
    metadata["chronological_order"] = [
        "train",
        "validation",
        "final_test",
    ]
    metadata["exact_duplicate_rows_in_source"] = int(frame.duplicated().sum())
    if "PolicyNumber" in frame:
        policy_ids = {
            name: set(frame.loc[labels == name, "PolicyNumber"])
            for name in index_sets
        }
        metadata["policy_number_unique"] = bool(frame["PolicyNumber"].is_unique)
        metadata["policy_number_overlap_across_splits"] = sum(
            len(policy_ids[left] & policy_ids[right])
            for left, right in combinations(policy_ids, 2)
        )
    else:
        metadata["policy_number_unique"] = None
        metadata["policy_number_overlap_across_splits"] = None

    if "RepNumber" in frame:
        representative_ids = {
            name: set(frame.loc[labels == name, "RepNumber"])
            for name in index_sets
        }
        metadata["representative_id_overlap_counts"] = {
            f"{left}:{right}": len(representative_ids[left] & representative_ids[right])
            for left, right in combinations(representative_ids, 2)
        }
    else:
        metadata["representative_id_overlap_counts"] = None
    metadata["final_test_rows_written_to_holdout_only"] = True
    return metadata


def write_chronological_splits(
    frame: pd.DataFrame,
    labels: pd.Series,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write development partitions separately from the final test holdout."""
    destination = Path(output_dir)
    destinations = {
        "train": destination / "development" / "train.csv",
        "validation": destination / "development" / "validation.csv",
        "final_test": destination / "holdout" / "final_test.csv",
    }
    for split_name, path in destinations.items():
        partition = frame.loc[labels == split_name]
        if partition.empty:
            raise ValueError(f"Configured split {split_name!r} contains no records.")
        path.parent.mkdir(parents=True, exist_ok=True)
        partition.to_csv(path, index=False)
    return destinations


def run_split(config: dict[str, Any], manifest_path: str | Path) -> dict[str, Any]:
    """Load cleaned claims, verify and write the configured splits."""
    dataset = config["dataset"]
    cleaned_path = Path(dataset["cleaned_path"])
    frame = load_claims_csv(cleaned_path, dataset["target_column"])
    labels = assign_split_labels(
        frame,
        dataset["year_column"],
        config["splits"],
    )
    metadata = build_split_metadata(
        frame,
        labels,
        dataset["year_column"],
        dataset["target_column"],
        config["target_mapping"],
    )
    paths = write_chronological_splits(
        frame, labels, dataset["split_output_dir"]
    )
    metadata["output_paths"] = {
        name: str(path) for name, path in paths.items()
    }

    output = Path(manifest_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    """Create the configured split files and aggregate manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/preprocessing.yaml"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("reports/preprocessing/split_manifest.json"),
    )
    args = parser.parse_args()
    config = load_config(args.config)
    try:
        metadata = run_split(config, args.manifest)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    for split_name, summary in metadata["splits"].items():
        print(
            f"{split_name}: {summary['rows']} rows, "
            f"{summary['fraud_positive']} fraud-positive, "
            f"{summary['genuine']} genuine"
        )
    print(f"Aggregate split manifest saved: {args.manifest}")
    print("Final test data is isolated under the configured holdout directory.")


if __name__ == "__main__":
    main()
