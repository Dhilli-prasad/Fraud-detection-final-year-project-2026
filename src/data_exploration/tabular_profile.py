"""Profile a CSV dataset and save aggregate EDA reports and plots.

Run from the project root:
    python .\\src\\data_exploration\\tabular_profile.py data.csv --target fraud_label
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def load_csv(path: str | Path, target_column: str) -> pd.DataFrame:
    """Load a CSV and verify that the caller-specified target column exists."""
    csv_path = Path(path).expanduser()
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    frame = pd.read_csv(csv_path, low_memory=False)
    if target_column not in frame.columns:
        raise ValueError(
            f"Target column {target_column!r} is missing. "
            f"Available columns: {', '.join(map(str, frame.columns))}"
        )
    return frame


def _json_safe(value: Any) -> Any:
    """Convert common NumPy/Pandas values into JSON-compatible values."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _category_counts(series: pd.Series, limit: int = 50) -> dict[str, Any]:
    """Return bounded category counts, including missing values."""
    counts = series.value_counts(dropna=False)
    displayed = counts.head(limit)
    values: dict[str, int] = {}
    for value, count in displayed.items():
        label = "<missing>" if pd.isna(value) else str(value)
        values[label] = values.get(label, 0) + int(count)
    return {
        "counts": values,
        "distinct_values": int(counts.size),
        "truncated": bool(counts.size > limit),
    }


def _outlier_summary(numeric: pd.DataFrame) -> dict[str, Any]:
    """Count values outside Tukey's 1.5-IQR fences; do not modify any values."""
    summary: dict[str, Any] = {}
    for column in numeric.columns:
        values = numeric[column].dropna()
        if values.empty:
            summary[str(column)] = {"count": 0, "lower_fence": None, "upper_fence": None}
            continue
        first_quartile = values.quantile(0.25)
        third_quartile = values.quantile(0.75)
        spread = third_quartile - first_quartile
        lower = first_quartile - 1.5 * spread
        upper = third_quartile + 1.5 * spread
        summary[str(column)] = {
            "count": int(((values < lower) | (values > upper)).sum()),
            "lower_fence": float(lower),
            "upper_fence": float(upper),
        }
    return summary


def build_profile(frame: pd.DataFrame, target_column: str) -> dict[str, Any]:
    """Build an aggregate dataset quality report without changing the frame."""
    if target_column not in frame.columns:
        raise ValueError(f"Target column {target_column!r} is missing.")

    numeric = frame.select_dtypes(include=[np.number])
    categorical = frame.select_dtypes(include=["object", "category", "bool", "string"])
    target_counts = _category_counts(frame[target_column])["counts"]
    nonmissing_target_counts = frame[target_column].value_counts(dropna=True)
    nonzero_counts = [int(count) for count in nonmissing_target_counts.values if count]
    imbalance_ratio = (
        float(max(nonzero_counts) / min(nonzero_counts))
        if len(nonzero_counts) > 1
        else None
    )

    missing = frame.isna().sum()
    return {
        "dataset_shape": {"rows": int(frame.shape[0]), "columns": int(frame.shape[1])},
        "column_names": [str(column) for column in frame.columns],
        "data_types": {str(column): str(dtype) for column, dtype in frame.dtypes.items()},
        "missing_values": {
            str(column): {
                "count": int(count),
                "percentage": float(count / len(frame) * 100) if len(frame) else 0.0,
            }
            for column, count in missing.items()
        },
        "duplicate_records": {
            "count": int(frame.duplicated().sum()),
            "includes_target": True,
        },
        "unique_value_counts": {
            str(column): int(frame[column].nunique(dropna=False))
            for column in frame.columns
        },
        "numerical_summary": _json_safe(numeric.describe().to_dict()),
        "categorical_distributions": {
            str(column): _category_counts(frame[column])
            for column in categorical.columns
        },
        "target": {
            "column": target_column,
            "class_counts": target_counts,
            "missing_target_rows": int(frame[target_column].isna().sum()),
            "class_imbalance_ratio_max_to_min": imbalance_ratio,
            "ratio_note": (
                "Largest non-missing class count divided by smallest non-empty "
                "non-missing class count; null means fewer than two target classes."
            ),
        },
        "numerical_correlations": _json_safe(numeric.corr().to_dict()),
        "potential_outliers_iqr_1_5": _outlier_summary(numeric),
        "interpretation_notes": [
            "This is descriptive profiling, not evidence of model performance or causality.",
            "IQR outliers are review flags only; no rows or features were removed.",
            "Category values may contain sensitive information; keep generated reports local.",
        ],
    }


def _safe_filename(value: str) -> str:
    """Make a stable, filesystem-friendly plot/report component."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return cleaned[:80] or "column"


def save_profile(
    frame: pd.DataFrame,
    target_column: str,
    output_dir: str | Path,
    dataset_name: str,
) -> dict[str, Any]:
    """Save a JSON profile and aggregate EDA visualizations."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    stem = _safe_filename(dataset_name)
    profile = build_profile(frame, target_column)

    profile_path = destination / f"{stem}_profile.json"
    profile["report_file"] = str(profile_path)

    target_figure, target_axis = plt.subplots(figsize=(8, 5))
    target_counts = frame[target_column].astype("string").fillna("<missing>").value_counts()
    sns.barplot(x=target_counts.index.astype(str), y=target_counts.values, ax=target_axis)
    target_axis.set_title(f"Target class distribution: {target_column}")
    target_axis.set_xlabel(target_column)
    target_axis.set_ylabel("Records")
    target_axis.tick_params(axis="x", rotation=30)
    target_figure.tight_layout()
    target_figure.savefig(destination / f"{stem}_target_distribution.png", dpi=150)
    plt.close(target_figure)

    numeric = frame.select_dtypes(include=[np.number])
    if not numeric.empty:
        figure_size = min(max(7, len(numeric.columns) * 0.65), 24)
        heatmap_figure, heatmap_axis = plt.subplots(
            figsize=(figure_size, figure_size * 0.75)
        )
        sns.heatmap(
            numeric.corr(),
            cmap="coolwarm",
            center=0,
            annot=len(numeric.columns) <= 12,
            fmt=".2f",
            ax=heatmap_axis,
        )
        heatmap_axis.set_title("Numerical feature correlations (descriptive only)")
        heatmap_figure.tight_layout()
        heatmap_figure.savefig(destination / f"{stem}_correlation_heatmap.png", dpi=150)
        plt.close(heatmap_figure)

    categorical = frame.select_dtypes(include=["object", "category", "bool", "string"])
    categorical_dir = destination / f"{stem}_categorical"
    for column in categorical.columns[:30]:
        counts = categorical[column].value_counts(dropna=False).head(20)
        labels = ["<missing>" if pd.isna(value) else str(value) for value in counts.index]
        category_figure, category_axis = plt.subplots(figsize=(9, 5))
        sns.barplot(x=labels, y=counts.values, ax=category_axis)
        category_axis.set_title(f"Top categories: {column}")
        category_axis.set_xlabel(str(column))
        category_axis.set_ylabel("Records")
        category_axis.tick_params(axis="x", rotation=45)
        category_figure.tight_layout()
        categorical_dir.mkdir(parents=True, exist_ok=True)
        category_figure.savefig(
            categorical_dir / f"{_safe_filename(str(column))}.png", dpi=130
        )
        plt.close(category_figure)

    profile["visualizations"] = {
        "target_distribution": str(destination / f"{stem}_target_distribution.png"),
        "correlation_heatmap": (
            str(destination / f"{stem}_correlation_heatmap.png") if not numeric.empty else None
        ),
        "categorical_plot_directory": str(categorical_dir) if len(categorical.columns) else None,
        "categorical_plot_limit": 30,
    }
    profile_path.write_text(
        json.dumps(profile, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    return profile


def main() -> None:
    """Command-line interface for CSV profiling."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="Path to the input CSV file")
    parser.add_argument("--target", required=True, help="Name of the target column")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "reports" / "eda",
        help="Directory for JSON reports and plots (default: reports/eda)",
    )
    args = parser.parse_args()

    try:
        frame = load_csv(args.csv_path, args.target)
        profile = save_profile(
            frame,
            args.target,
            args.output_dir,
            args.csv_path.stem,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    print(f"Profile saved: {profile['report_file']}")
    print(
        f"Shape: {profile['dataset_shape']['rows']} rows x "
        f"{profile['dataset_shape']['columns']} columns"
    )


if __name__ == "__main__":
    main()
