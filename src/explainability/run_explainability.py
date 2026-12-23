"""Generate Step 9 explanations without training or opening the final holdout."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.calibration.calibration import create_development_subsets
from src.decision.prediction_service import ClaimPredictionService
from src.explainability.calibrated_explainer import (
    CalibratedProbabilityPredictor,
    build_calibrated_explainer,
    explain_calibrated_probability,
)
from src.explainability.error_analysis import compare_false_positive_patterns
from src.explainability.explanation_service import ClaimExplanationService
from src.explainability.explanation_validator import (
    normalize_scalar_shap_output,
    validate_reconstruction,
)
from src.explainability.feature_mapping import aggregate_signed_contributions
from src.explainability.global_explanations import (
    build_global_importance,
    save_global_explanation_plots,
)
from src.explainability.local_explanations import (
    build_error_analysis_table,
    build_sensitive_feature_table,
    choose_local_cases,
    explain_local_cases,
    sample_error_groups,
)
from src.explainability.tree_explainer import (
    build_tree_explainer,
    explain_raw_margin,
    extract_fitted_xgboost,
    transform_for_tree,
)
from src.models.model_evaluation import extract_positive_class_probabilities
from src.models.model_registry import load_model_artifact
from src.preprocessing.schema_validator import load_config


_FORBIDDEN_FEATURES = {
    "FraudFound",
    "PolicyNumber",
    "RepNumber",
    "Year",
    "Fault",
    "PolicyType",
    "PoliceReportFiled",
    "WitnessPresent",
    "NumberOfSuppliments",
    "AddressChange-Claim",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_data_path(path: Path, expected_name: str) -> None:
    path_parts = {part.casefold().replace("-", "_") for part in path.parts}
    if path_parts & {"test", "final_test", "holdout"}:
        raise ValueError(f"Final-test/holdout paths are forbidden: {path}")
    if path.name.casefold() != expected_name.casefold():
        raise ValueError(f"Expected {expected_name!r}, got data path {path}.")
    if not path.is_file():
        raise FileNotFoundError(f"Required development data are missing: {path}")


def _load_training_data(
    path: Path,
    features: list[str],
    target: str,
    year_column: str,
) -> tuple[pd.DataFrame, pd.Series]:
    _safe_data_path(path, "train.csv")
    frame = pd.read_csv(
        path,
        usecols=features + [target, year_column],
        low_memory=False,
    )
    if set(frame[year_column].unique().tolist()) != {1994}:
        raise ValueError("SHAP background data must contain only the 1994 training split.")
    labels = pd.to_numeric(frame[target], errors="raise").astype(int)
    if len(frame) != 6142 or labels.value_counts().to_dict() != {0: 5733, 1: 409}:
        raise ValueError("The original 1994 training split differs from verified counts.")
    if set(labels.unique().tolist()) != {0, 1}:
        raise ValueError("Training labels must use the approved 0/1 encoding.")
    return frame.loc[:, features].copy(), labels


def _load_validation_data(
    path: Path,
    features: list[str],
    target: str,
    year_column: str,
) -> tuple[pd.DataFrame, pd.Series]:
    _safe_data_path(path, "validation.csv")
    frame = pd.read_csv(
        path,
        usecols=features + [target, year_column],
        low_memory=False,
    )
    if set(frame[year_column].unique().tolist()) != {1995}:
        raise ValueError("Development explanations may use only the 1995 validation split.")
    labels = pd.to_numeric(frame[target], errors="raise").astype(int)
    if len(frame) != 5195 or labels.value_counts().to_dict() != {0: 4894, 1: 301}:
        raise ValueError("The original 1995 validation split differs from verified counts.")
    if set(labels.unique().tolist()) != {0, 1}:
        raise ValueError("Validation labels must use the approved 0/1 encoding.")
    return frame.loc[:, features].copy(), labels


def _verify_metadata(
    selected: dict[str, Any],
    calibrated: dict[str, Any],
    features: list[str],
    training_path: Path,
    validation_path: Path,
) -> dict[str, Any]:
    if selected.get("algorithm") != "xgboost":
        raise ValueError("The frozen Step 7/8 model is not XGBoost.")
    if selected.get("calibration_method") != "sigmoid":
        raise ValueError("The frozen calibration method is not sigmoid.")
    if selected.get("model_version") != "step_07_08_provisional":
        raise ValueError("The selected research model version has changed.")
    if selected.get("risk_tiers", {}).get("supported") is not False:
        raise ValueError("Risk tiers must remain disabled for this research candidate.")
    if selected.get("split_metadata", {}).get("final_test_accessed") is not False:
        raise ValueError("Selected-model metadata does not certify holdout isolation.")
    if calibrated.get("final_test_accessed") is not False:
        raise ValueError("Calibrator metadata does not certify holdout isolation.")
    if calibrated.get("calibration_method") != "sigmoid":
        raise ValueError("Selected calibrated artifact metadata does not use sigmoid.")
    if float(selected["selected_threshold"]) != float(calibrated["selected_threshold"]):
        raise ValueError("The frozen threshold differs between saved metadata files.")
    if selected["feature_schema"]["input_features"] != features:
        raise ValueError("The selected model feature schema differs from config.")
    leakage = sorted(set(features) & _FORBIDDEN_FEATURES)
    if leakage:
        raise ValueError(f"Forbidden leakage/identifier fields are in the schema: {leakage}")
    train_fingerprint = selected["dataset_fingerprint"]["value"]
    if _sha256_file(training_path) != train_fingerprint:
        raise ValueError("1994 training split fingerprint does not match frozen metadata.")
    validation_fingerprint = calibrated["validation_split_fingerprint"]["value"]
    if _sha256_file(validation_path) != validation_fingerprint:
        raise ValueError("1995 validation split fingerprint does not match frozen metadata.")
    return {
        "threshold": float(selected["selected_threshold"]),
        "selected_model_version": selected["model_version"],
        "calibration_method": selected["calibration_method"],
        "feature_count": len(features),
        "training_split_fingerprint_verified": True,
        "validation_split_fingerprint_verified": True,
        "final_test_accessed": False,
        "risk_tiers_supported": False,
    }


def _load_subset_positions(
    path: Path,
    labels: pd.Series,
    selected_metadata: dict[str, Any],
    seed: int,
) -> dict[str, np.ndarray]:
    _safe_data_path(path, "subset_assignments.csv")
    assignments = pd.read_csv(path)
    if list(assignments.columns) != [
        "source_validation_row_ordinal",
        "subset",
    ]:
        raise ValueError("Saved Step 7 subset assignments have an unexpected schema.")
    if len(assignments) != len(labels):
        raise ValueError("Step 7 subset assignment count differs from validation data.")
    if not np.array_equal(
        assignments["source_validation_row_ordinal"].to_numpy(),
        np.arange(len(labels)),
    ):
        raise ValueError("Saved subset assignments do not preserve validation row order.")
    expected = create_development_subsets(labels, seed)
    positions = {
        name: np.flatnonzero(assignments["subset"].to_numpy() == name)
        for name in ("calibration_fit", "selection", "development_evaluation")
    }
    for name in positions:
        if not np.array_equal(np.sort(positions[name]), expected[name]):
            raise ValueError(f"Saved {name} rows differ from the frozen Step 7 split.")
        expected_meta = selected_metadata["split_metadata"][name]
        if len(positions[name]) != int(expected_meta["records"]):
            raise ValueError(f"Saved {name} row count differs from frozen metadata.")
        fingerprint = hashlib.sha256(
            np.sort(positions[name]).astype(np.int64).tobytes()
        ).hexdigest()
        if fingerprint != expected_meta["source_row_ordinal_sha256"]:
            raise ValueError(f"Saved {name} row fingerprint differs from metadata.")
    return positions


def _class_counts(labels: pd.Series) -> dict[str, int]:
    counts = labels.value_counts().sort_index()
    return {str(int(label)): int(count) for label, count in counts.items()}


def _stratified_sample_positions(
    labels: Any,
    sample_size: int,
    seed: int,
) -> np.ndarray:
    """Sample original row positions with class proportions rounded by largest remainder."""
    values = np.asarray(labels)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("Stratified sampling requires a non-empty label vector.")
    if not 0 < sample_size <= len(values):
        raise ValueError("Sample size must be between one and the available row count.")
    classes, class_counts = np.unique(values, return_counts=True)
    exact_quotas = class_counts / len(values) * sample_size
    quotas = np.floor(exact_quotas).astype(int)
    remainder = sample_size - int(quotas.sum())
    order = np.argsort(-(exact_quotas - quotas), kind="stable")
    for class_index in order:
        if remainder == 0:
            break
        if quotas[class_index] < class_counts[class_index]:
            quotas[class_index] += 1
            remainder -= 1
    if remainder:
        raise ValueError("Could not allocate the requested stratified sample size.")
    rng = np.random.default_rng(seed)
    selected = [
        rng.choice(
            np.flatnonzero(values == label),
            size=int(quota),
            replace=False,
        )
        for label, quota in zip(classes, quotas)
        if quota > 0
    ]
    return np.sort(np.concatenate(selected).astype(int))


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _write_json(path: Path, content: Any) -> None:
    path.write_text(
        json.dumps(_json_safe(content), indent=2, allow_nan=False),
        encoding="utf-8",
    )


def _save_class_distribution_plot(
    labels: pd.Series,
    background_labels: pd.Series,
    path: Path,
) -> None:
    counts = pd.DataFrame(
        {
            "1994 full training split": labels.value_counts().reindex([0, 1], fill_value=0),
            "100-row SHAP background": background_labels.value_counts().reindex(
                [0, 1], fill_value=0
            ),
        }
    )
    axis = counts.T.plot(kind="bar", figsize=(7, 4), color=["#7b9acc", "#d06b56"])
    axis.set_xticklabels(axis.get_xticklabels(), rotation=0)
    axis.set_xlabel("")
    axis.set_ylabel("Claim count")
    axis.set_title("Training labels and sampled SHAP background")
    axis.legend(["Genuine-labelled (0)", "Fraud-positive-labelled (1)"])
    figure = axis.get_figure()
    figure.tight_layout()
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _write_reports(
    report_dir: Path,
    result: dict[str, Any],
    importance: pd.DataFrame,
    error_patterns: dict[str, Any],
) -> None:
    top10 = importance.head(10)
    error_groups = result["error_group_counts"]
    shared = error_patterns[
        "shared_top_10_features_true_positive_false_positive"
    ]
    local_lines = "\n".join(
        f"| {item['case_type']} | {item['source_validation_row_ordinal']} | "
        f"{item['actual_historical_label']} | {item['calibrated_probability']:.6f} | "
        f"{item['review_recommendation']} | "
        f"{', '.join(c['feature'] for c in item['top_positive_contributions'][:3])} | "
        f"{', '.join(c['feature'] for c in item['top_negative_contributions'][:3])} | "
        f"{item['reconstruction_residual']:.3g} |"
        for item in result["local_examples"]
    )
    sensitive_lines = "\n".join(
        f"| {row['feature']} | {row['category_or_scope']} | "
        f"{int(row['sample_size'])} | {row['mean_signed_contribution']:.6f} | "
        f"{row['mean_absolute_contribution']:.6f} |"
        for row in result["sensitive_feature_rows"]
    )
    top_lines = "\n".join(
        f"| {rank} | {row['feature']} | "
        f"{row['calibrated_mean_absolute_contribution']:.8f} | "
        f"{row['calibrated_mean_signed_contribution']:.8f} |"
        for rank, row in enumerate(top10.to_dict(orient="records"), start=1)
    )
    plots = "\n".join(f"- `{Path(plot).name}`" for plot in result["plots"])
    threshold = result["threshold"]
    report = f"""# Step 9 — Explainability report

## Frozen model and scope

- Selected artifact: unweighted XGBoost with frozen sigmoid (Platt) calibration.
- Model version: `{result['model_version']}`; status: `research_only`.
- Full-precision frozen review threshold: `{threshold:.16f}`.
- Threshold and artifact hashes were unchanged by this workflow.
- Risk categories remain disabled; the response carries a continuous probability and a binary review recommendation only.
- Only the 1994 training split and 1995 development/validation subsets were read. The 1996 final-test split was not opened.
- The Step 7/8 development evaluation had TP={result['development_confusion']['tp']}, FP={result['development_confusion']['fp']}, TN={result['development_confusion']['tn']}, FN={result['development_confusion']['fn']}; precision={result['development_precision']:.2%}, recall={result['development_recall']:.2%}, and {result['development_flagged_percent']:.2f}% of claims flagged.

The threshold is a research-only review rule, not a finding of fraud. At the frozen setting the model has low precision and many false positives. A person must not treat a score or explanation as proof or use it to automatically reject a claim.

## SHAP modes

### Base-model diagnostics

TreeSHAP explains the XGBoost classifier output with `model_output='raw'`. For the saved `binary:logistic` objective this is the uncalibrated raw margin/log-odds, **not** a probability and **not** the sigmoid-calibrated probability. Encoded one-hot contributions were summed back to original feature fields before ranking. On the global explanation sample, the maximum additivity residual was `{result['tree_additivity']['maximum_absolute_residual']:.3g}` (tolerance `{result['tree_additivity']['tolerance']:.3g}`).

### Complete calibrated probability

The preferred future user-facing mode is SHAP PermutationExplainer over the original named 23 claim fields. Its schema-preserving masker substitutes actual 1994 background values, preserving categorical levels and numeric values; the callable returns the frozen model's positive-class sigmoid-calibrated probability. No individual TreeSHAP value was passed through sigmoid.

- Training background: {result['background']['sample_size']} sampled from 6,142 1994 training records; class counts `{result['background']['sample_class_counts']}` (full training counts `{result['background']['training_class_counts']}`).
- Global sample: {result['global_sample']['sample_size']} real claims from the saved 1995 selection subset; class counts `{result['global_sample']['class_counts']}`.
- Error analysis: up to {result['error_group_sample_per_group']} cases per outcome group, from the frozen 1995 development-evaluation subset.
- Global probability reconstruction maximum residual: `{result['probability_additivity']['maximum_absolute_residual']:.3g}` (tolerance `{result['probability_additivity']['tolerance']:.3g}`).
- Prediction wrapper maximum difference from the existing prediction service: `{result['wrapper_equivalence_maximum_absolute_difference']:.3g}`.
- Background sensitivity: alternate 100-record training-only background; Spearman rank correlation `{result['background_sensitivity']['spearman_rank_correlation']:.4f}`, top-10 overlap {result['background_sensitivity']['top_10_overlap']}/10, base-value absolute difference `{result['background_sensitivity']['absolute_base_value_difference']:.6g}`.
- Reproducibility check maximum contribution difference: `{result['reproducibility']['maximum_absolute_difference']:.3g}`.
- Runtime: total `{result['runtime_seconds']:.2f}s`; calibrated global SHAP `{result['runtime_by_phase_seconds']['global_calibrated_shap']:.2f}s`; sampled error analysis `{result['runtime_by_phase_seconds']['error_analysis_shap']:.2f}s`.

## Global ranking — top ten calibrated probability contributors

Importance is mean absolute probability-space contribution across the 100 sampled selection records. Signed means indicate average direction in that sample; they are descriptive and not causal.

| Rank | Original feature | Mean absolute contribution | Mean signed contribution |
|---:|---|---:|---:|
{top_lines}

See `global_feature_importance.csv` for all 23 original features and separately labelled raw-margin diagnostics. The one-hot feature contributions were summed with their signs before absolute values and ranking.

## Local examples

`local_explanations.json` and the local contribution CSVs include actual historical labels, frozen probability, full threshold, review outcome, base value, top positive/negative contributions, units and exact reconstruction residual for true-positive, false-positive, true-negative, false-negative, and near-threshold examples. The five user-facing examples were chosen only from complete records because the reusable explanation service returns insufficient-information when required fields are missing; {result['development_incomplete_record_count']} incomplete development-evaluation records (all with a missing Age value) were excluded from local case selection. Their source row ordinals refer only to the 1995 development file. Global and group analysis still use the frozen pipeline's training-fitted missing-value handling and do not invent values.

| Case | 1995 row | Historical label | Calibrated probability | Review recommendation | Largest positive contributors | Largest negative contributors | Residual |
|---|---:|---:|---:|---|---|---|---:|
{local_lines}

Contribution wording means “increased/decreased the model output relative to the reference prediction.” It does not mean a feature caused fraud or proves wrongdoing.

## False-positive behaviour

The frozen threshold produced {error_groups['false_positive']['total']} false positives in the complete development-evaluation subset. The explanation comparison used the documented sample counts `{ {k: v['sample_size'] for k, v in error_groups.items()} }`. Top-ten feature overlap between sampled true-positive and false-positive patterns was {len(shared)} features: {', '.join(shared) if shared else 'none'}. Review `error_analysis.csv` for means and bootstrap intervals.

Similar contributions in both groups would show that the model responds to similar patterns among both labels in this sample. SHAP does not establish why errors occurred. Limited discrimination, the narrow feature set, historical label uncertainty, temporal/data-shift effects, and prior validation reuse are plausible limitations to investigate, not conclusions established by these explanations.

## Demographic and proxy-sensitive fields

The table below reports actual sampled probability-space contributions for sensitive or proxy-prone fields. The sample is 100 claims from the selection subset; counts are within that sample.

| Feature | Value/scope | n | Mean signed contribution | Mean absolute contribution |
|---|---|---:|---:|---:|
{sensitive_lines}

These fields can encode sensitive or proxy information. The analysis is descriptive and is not a fairness assessment; SHAP cannot establish fairness or justify a feature's use. No features were removed and no model was retrained.

## Plots

{plots}

## Limitations

- The 1995 validation data and its subsets were previously used during model selection; they are not independent.
- The error-analysis groups are sampled and have uncertainty intervals; bootstrap intervals do not account for model-selection or distribution shift.
- Independent masking can combine individually real feature values into implausible cross-feature records.
- Permutation explanations depend on the sampled background, feature dependence, and permutation budget; rankings may be unstable.
- TreeSHAP is diagnostic-only in raw-margin units. The calibrated probability explanation is model-agnostic and more computationally expensive.
- Historical labels and feature availability are uncertain; no result establishes performance in current Indian motor insurance.
- An explanation is a description of a frozen model, not an explanation of the true causal process.

## Reproducible PowerShell commands

```powershell
python -m pip install -r .\\requirements.txt
.\\.venv\\Scripts\\python.exe -m src.explainability.run_explainability --config .\\configs\\explainability.yaml --overwrite
.\\.venv\\Scripts\\python.exe -m pytest -q
```
"""
    (report_dir / "EXPLAINABILITY_REPORT.md").write_text(report, encoding="utf-8")

    methodology = f"""# SHAP methodology

## Frozen model

The analysis loads `artifacts/selected_model/provisional_calibrated_model.joblib`; it does not call `fit`, retrain XGBoost, refit preprocessing, refit sigmoid calibration, or select a threshold. It verifies the 1994/1995 data fingerprints and uses the exact full-precision cutoff `{threshold:.16f}`.

## TreeSHAP diagnostics

The saved pipeline's fitted preprocessing transforms the approved 23 original features to {result['transformed_feature_count']} columns. It returns a sparse one-hot matrix. In this fitted XGBoost pipeline, implicit sparse zeros follow XGBoost's missing-value path; therefore the dense matrix supplied to TreeSHAP replaces those implicit zeros with `NaN`. This conversion was checked against the original sparse prediction output. Interventional `shap.TreeExplainer` receives a stratified 100-row background drawn only from the original 1994 training split, and explains XGBoost's raw margin. For binary logistic XGBoost the raw margin is a log-odds quantity `m`; the uncalibrated probability would be `1 / (1 + exp(-m))`. TreeSHAP terms add to `m`. The later saved sigmoid calibration is a separate fitted mapping; applying sigmoid to individual terms would be mathematically invalid and was not done.

Encoded feature values belonging to an original categorical field were summed with sign intact. Mean absolute importance was calculated only after this grouping. This gives one source-field ranking rather than overstating a feature because it has many one-hot levels.

## Calibrated-probability Permutation SHAP

For an original feature vector `x`, the explained function is

`f(x) = P(FraudFound = 1 | x)` returned by the saved complete calibrated pipeline.

With background records `b` from 1994, each masked evaluation replaces hidden feature positions with the corresponding values from those real background rows. The custom masker uses equality for categorical values, rather than a numeric distance, and the predictor restores numeric dtypes before calling the frozen pipeline. No one-hot representation is exposed to the user-facing explanation.

For each claim, SHAP gives a reference value `phi_0` and feature contributions `phi_j` with

`phi_0 + sum(phi_j) ~= f(x)`.

The recorded maximum residual on the primary sample is `{result['probability_additivity']['maximum_absolute_residual']:.3g}`; the acceptance tolerance is `{result['probability_additivity']['tolerance']:.3g}`. Contributions are absolute probability units on a 0-to-1 scale, not percentages unless multiplied by 100. A contribution of `0.01` corresponds to one percentage point of the estimated model probability relative to the SHAP reference.

## Sampling and limitations

The 100-row primary background was stratified by the original 1994 labels and sampled without replacement with seed 42, preserving the natural class ratio as closely as integer sample counts allow; actual counts are recorded in `explanation_validation.json`. The 100 global explanation records are likewise stratified from the 1995 selection subset. The separate error comparison samples up to 25 records from each frozen development-evaluation confusion group. A second 100-row 1994 background and 25 shared global records measure background sensitivity.

Independent masking preserves each original value/category but may create combinations that did not occur in the data. Correlated features can make attribution allocation non-unique. One or two sampled permutation paths are computationally practical, but are approximate and may be unstable. Results are not causal explanations, fraud evidence, fairness certification, or proof of generalization.
"""
    (report_dir / "SHAP_METHODOLOGY.md").write_text(
        methodology, encoding="utf-8"
    )

    validation_report = f"""# Explanation validation

| Check | Result |
|---|---|
| Selected XGBoost/sigmoid metadata and frozen threshold | Verified; `{threshold:.16f}` |
| 1994 training split fingerprint | Verified; only train.csv loaded |
| 1995 validation fingerprint and exact subset assignments | Verified |
| 1996 final-test access | No; no holdout path was loaded |
| Excluded target, identifiers and Year | Absent from all 23 model inputs |
| Original base estimator vs frozen calibrated estimator | Maximum probability difference `{result['base_model_equivalence_maximum_absolute_difference']:.3g}` |
| Positive-class probability wrapper vs prediction service | Maximum difference `{result['wrapper_equivalence_maximum_absolute_difference']:.3g}` |
| TreeSHAP output shape | `{result['tree_shap_shape']}` |
| TreeSHAP raw-margin additivity | Maximum residual `{result['tree_additivity']['maximum_absolute_residual']:.3g}`; tolerance `{result['tree_additivity']['tolerance']:.3g}` |
| Calibrated SHAP output shape | `{result['calibrated_shap_shape']}` |
| Calibrated-probability reconstruction | Maximum residual `{result['probability_additivity']['maximum_absolute_residual']:.3g}`; tolerance `{result['probability_additivity']['tolerance']:.3g}` |
| Background sensitivity | Spearman `{result['background_sensitivity']['spearman_rank_correlation']:.4f}`; top-10 overlap `{result['background_sensitivity']['top_10_overlap']}/10` |
| Reproducibility | Maximum difference `{result['reproducibility']['maximum_absolute_difference']:.3g}` |
| Risk tiers | Disabled |
| Model, preprocessing, calibration, threshold fit/changes | None |

Any failed additivity or wrapper-equivalence check stops report generation. The full values, tolerances, sample sizes, random seeds, package versions, class distributions, and runtimes are in `explanation_validation.json`.
"""
    (report_dir / "EXPLANATION_VALIDATION_REPORT.md").write_text(
        validation_report, encoding="utf-8"
    )

    summary = f"""# Step 9 summary — SHAP explainability

- Frozen candidate: XGBoost with sigmoid calibration; research-only; threshold `{threshold:.16f}` unchanged.
- SHAP modes: interventional TreeSHAP for uncalibrated raw log-odds diagnostics; PermutationExplainer for the complete calibrated positive-class probability.
- Background: {result['background']['sample_size']} sampled 1994 training records; global explanations: {result['global_sample']['sample_size']} actual 1995 selection records.
- Probability reconstruction maximum residual: `{result['probability_additivity']['maximum_absolute_residual']:.3g}`; validation passed.
- Top feature by mean absolute calibrated probability contribution: `{top10.iloc[0]['feature']}` (`{top10.iloc[0]['calibrated_mean_absolute_contribution']:.8f}`).
- Development-evaluation errors remain TP={result['development_confusion']['tp']}, FP={result['development_confusion']['fp']}, TN={result['development_confusion']['tn']}, FN={result['development_confusion']['fn']}; explanations did not change model decisions.
- No final-test data was accessed; model, preprocessing, calibration, and threshold were not refit or changed.

See [EXPLAINABILITY_REPORT.md](reports/explainability/EXPLAINABILITY_REPORT.md) for detailed global/local results and limitations. Step 10 has not started.
"""
    (Path.cwd() / "STEP_09_SUMMARY.md").write_text(summary, encoding="utf-8")


def run_explainability(
    config_path: str | Path = "configs/explainability.yaml",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create validated SHAP diagnostics using only the frozen model and development data."""
    started = time.perf_counter()
    config = load_config(config_path)
    workspace = Path.cwd()
    data_config = config["data"]
    artifact_config = config["artifacts"]
    output_config = config["outputs"]
    training_path = workspace / data_config["training_path"]
    validation_path = workspace / data_config["validation_path"]
    selected_model_path = workspace / artifact_config["selected_model"]
    selected_metadata_path = workspace / artifact_config["selected_metadata"]
    base_model_path = workspace / artifact_config["base_model"]
    calibrated_metadata_path = workspace / artifact_config["calibrated_metadata"]
    assignments_path = workspace / artifact_config["subset_assignments"]
    report_dir = workspace / output_config["report_dir"]
    artifact_dir = workspace / output_config["artifact_dir"]
    plots_dir = report_dir / "plots"
    summary_path = workspace / "STEP_09_SUMMARY.md"

    destinations = [report_dir, artifact_dir, summary_path]
    occupied = [path for path in destinations if path.exists()]
    if occupied and not overwrite:
        raise FileExistsError(
            "Explainability outputs already exist; inspect them or pass --overwrite: "
            + ", ".join(str(path) for path in occupied)
        )

    selected_metadata = json.loads(selected_metadata_path.read_text(encoding="utf-8"))
    calibrated_metadata = json.loads(
        calibrated_metadata_path.read_text(encoding="utf-8")
    )
    feature_names = list(selected_metadata["feature_schema"]["input_features"])
    numeric_features = list(selected_metadata["feature_schema"]["numeric_features"])
    categorical_features = list(
        selected_metadata["feature_schema"]["categorical_features"]
    )
    if set(numeric_features) | set(categorical_features) != set(feature_names):
        raise ValueError("Numeric and categorical schema does not cover all inputs.")
    if set(numeric_features) & set(categorical_features):
        raise ValueError("A claim feature is assigned to both schema groups.")

    metadata_check = _verify_metadata(
        selected_metadata,
        calibrated_metadata,
        feature_names,
        training_path,
        validation_path,
    )
    training_features, training_labels = _load_training_data(
        training_path,
        feature_names,
        data_config["target_column"],
        data_config["year_column"],
    )
    validation_features, validation_labels = _load_validation_data(
        validation_path,
        feature_names,
        data_config["target_column"],
        data_config["year_column"],
    )
    subsets = _load_subset_positions(
        assignments_path,
        validation_labels,
        selected_metadata,
        int(config["random_seed"]),
    )

    selected_artifact_hash = _sha256_file(selected_model_path)
    base_artifact_hash = _sha256_file(base_model_path)
    prediction_service = ClaimPredictionService(
        selected_model_path,
        selected_metadata,
    )
    model = prediction_service.model
    base_pipeline, preprocessing, classifier = extract_fitted_xgboost(model)
    original_base_pipeline = load_model_artifact(base_model_path)
    base_check_features = training_features.iloc[:25]
    original_base_probabilities = extract_positive_class_probabilities(
        original_base_pipeline, base_check_features, positive_class=1
    )
    frozen_base_probabilities = extract_positive_class_probabilities(
        base_pipeline, base_check_features, positive_class=1
    )
    base_equivalence_difference = float(
        np.max(np.abs(original_base_probabilities - frozen_base_probabilities))
    )
    if base_equivalence_difference > 1e-12:
        raise ValueError("The selected artifact's frozen base model differs from Step 5.")

    threshold = float(selected_metadata["selected_threshold"])
    development_positions = subsets["development_evaluation"]
    development_features = validation_features.iloc[development_positions].reset_index(
        drop=True
    )
    development_labels = validation_labels.iloc[development_positions].reset_index(
        drop=True
    )
    development_probabilities = extract_positive_class_probabilities(
        model, development_features, positive_class=1
    )
    development_predictions = (
        development_probabilities >= threshold
    ).astype(int)
    true_labels = development_labels.to_numpy(dtype=int)
    confusion = {
        "tp": int(((true_labels == 1) & (development_predictions == 1)).sum()),
        "fp": int(((true_labels == 0) & (development_predictions == 1)).sum()),
        "tn": int(((true_labels == 0) & (development_predictions == 0)).sum()),
        "fn": int(((true_labels == 1) & (development_predictions == 0)).sum()),
    }
    expected_metrics = selected_metadata["development_evaluation_metrics"][
        "threshold_metrics"
    ]
    for key in ("tp", "fp", "tn", "fn"):
        expected_key = {
            "tp": "true_positives",
            "fp": "false_positives",
            "tn": "true_negatives",
            "fn": "false_negatives",
        }[key]
        if confusion[key] != int(expected_metrics[expected_key]):
            raise ValueError("Development predictions differ from frozen Step 8 metrics.")
    development_precision = confusion["tp"] / (
        confusion["tp"] + confusion["fp"]
    )
    development_recall = confusion["tp"] / (
        confusion["tp"] + confusion["fn"]
    )
    development_flagged_percent = (
        100.0 * (confusion["tp"] + confusion["fp"]) / len(development_labels)
    )

    random_seed = int(config["random_seed"])
    background_size = min(int(config["background_sample_size"]), len(training_features))
    background_positions = _stratified_sample_positions(
        training_labels,
        background_size,
        random_seed,
    )
    background = training_features.iloc[background_positions].copy()
    background_labels = training_labels.iloc[background_positions]
    sensitivity_positions = _stratified_sample_positions(
        training_labels,
        background_size,
        int(config["background_sensitivity_seed"]),
    )
    sensitivity_background = training_features.iloc[sensitivity_positions].copy()
    sensitivity_labels = training_labels.iloc[sensitivity_positions]

    selection_positions = subsets["selection"]
    global_size = min(
        int(config["global_explanation_sample_size"]),
        len(selection_positions),
    )
    selection_labels = validation_labels.iloc[selection_positions]
    global_relative_positions = _stratified_sample_positions(
        selection_labels,
        global_size,
        random_seed,
    )
    global_positions = np.sort(selection_positions[global_relative_positions])
    global_features = validation_features.iloc[global_positions].copy()
    global_labels = validation_labels.iloc[global_positions]
    global_target_probability = extract_positive_class_probabilities(
        model, global_features, positive_class=1
    )

    calibrated_predictor = CalibratedProbabilityPredictor(
        model, feature_names, numeric_features
    )
    predictor_outputs = calibrated_predictor.predict(global_features)
    service_outputs = np.asarray(
        [
            prediction_service.predict(record)["calibrated_probability"]
            for record in global_features.iloc[:10].to_dict(orient="records")
        ],
        dtype=float,
    )
    wrapper_equivalence_difference = float(
        np.max(np.abs(predictor_outputs[: len(service_outputs)] - service_outputs))
    )
    if wrapper_equivalence_difference > 1e-12:
        raise ValueError("SHAP predictor does not reproduce the prediction service.")
    if not np.allclose(
        predictor_outputs, global_target_probability, rtol=0.0, atol=1e-12
    ):
        raise ValueError("SHAP wrapper did not extract positive-class probability 1.")

    tree_started = time.perf_counter()
    transformed_background, transformed_names = transform_for_tree(
        preprocessing, background
    )
    tree_explainer = build_tree_explainer(
        classifier, transformed_background, transformed_names
    )
    tree_values, tree_bases, tree_margins, transformed_names = explain_raw_margin(
        tree_explainer, classifier, preprocessing, global_features
    )
    tree_duration = time.perf_counter() - tree_started
    tree_contributions = aggregate_signed_contributions(
        tree_values, transformed_names, feature_names
    )
    tree_additivity = validate_reconstruction(
        tree_bases,
        tree_values,
        tree_margins,
        float(config["tree_margin_additivity_tolerance"]),
    )
    if not tree_additivity["passed"]:
        raise ValueError("TreeSHAP failed raw-margin additivity validation.")

    calibrated_explainer = build_calibrated_explainer(
        calibrated_predictor,
        background,
        random_seed,
    )
    global_started = time.perf_counter()
    global_explanation = explain_calibrated_probability(
        calibrated_explainer,
        global_features,
        permutation_repeats=int(config["permutation_repeats"]),
        batch_size=int(config["batch_size"]),
    )
    global_duration = time.perf_counter() - global_started
    calibrated_values, calibrated_bases = normalize_scalar_shap_output(
        global_explanation.values,
        global_explanation.base_values,
        len(global_features),
        len(feature_names),
    )
    probability_additivity = validate_reconstruction(
        calibrated_bases,
        calibrated_values,
        global_target_probability,
        float(config["probability_reconstruction_tolerance"]),
    )
    if not probability_additivity["passed"]:
        raise ValueError(
            "Calibrated SHAP failed probability reconstruction; no explanation "
            "outputs were written."
        )
    calibrated_contributions = pd.DataFrame(
        calibrated_values, columns=feature_names
    )
    importance = build_global_importance(
        calibrated_contributions,
        tree_contributions,
    )

    sensitivity_size = min(
        int(config["sensitivity_explanation_sample_size"]),
        len(global_features),
    )
    sensitivity_features = global_features.iloc[:sensitivity_size]
    sensitivity_predictor = CalibratedProbabilityPredictor(
        model, feature_names, numeric_features
    )
    sensitivity_explainer = build_calibrated_explainer(
        sensitivity_predictor,
        sensitivity_background,
        int(config["background_sensitivity_seed"]),
    )
    sensitivity_explanation = explain_calibrated_probability(
        sensitivity_explainer,
        sensitivity_features,
        permutation_repeats=int(config["permutation_repeats"]),
        batch_size=int(config["batch_size"]),
    )
    sensitivity_values, sensitivity_bases = normalize_scalar_shap_output(
        sensitivity_explanation.values,
        sensitivity_explanation.base_values,
        len(sensitivity_features),
        len(feature_names),
    )
    sensitivity_contributions = pd.DataFrame(
        sensitivity_values, columns=feature_names
    )
    sensitivity_rank = (
        sensitivity_contributions.abs().mean().sort_values(ascending=False)
    )
    primary_sensitivity_rank = (
        calibrated_contributions.iloc[:sensitivity_size]
        .abs()
        .mean()
        .sort_values(ascending=False)
    )
    sensitivity_correlation = float(
        spearmanr(primary_sensitivity_rank, sensitivity_rank).statistic
    )
    top10_primary = set(primary_sensitivity_rank.head(10).index)
    top10_alternate = set(sensitivity_rank.head(10).index)
    background_sensitivity = {
        "background_size": len(sensitivity_background),
        "background_seed": int(config["background_sensitivity_seed"]),
        "explanation_size": sensitivity_size,
        "spearman_rank_correlation": sensitivity_correlation,
        "top_10_overlap": len(top10_primary & top10_alternate),
        "absolute_base_value_difference": float(
            abs(
                np.mean(calibrated_bases[:sensitivity_size])
                - np.mean(sensitivity_bases)
            )
        ),
        "top_10_primary": primary_sensitivity_rank.head(10).index.tolist(),
        "top_10_alternate": sensitivity_rank.head(10).index.tolist(),
        "ranking_stable_at_configured_minimum": bool(
            sensitivity_correlation
            >= float(config["global_ranking_minimum_spearman"])
        ),
    }

    reproducibility_size = min(3, len(global_features))
    reproducibility_explainer = build_calibrated_explainer(
        calibrated_predictor,
        background,
        random_seed,
    )
    reproducibility_explanation = explain_calibrated_probability(
        reproducibility_explainer,
        global_features.iloc[:reproducibility_size],
        permutation_repeats=int(config["permutation_repeats"]),
        batch_size=int(config["batch_size"]),
    )
    reproducibility_values, _ = normalize_scalar_shap_output(
        reproducibility_explanation.values,
        reproducibility_explanation.base_values,
        reproducibility_size,
        len(feature_names),
    )
    reproducibility = {
        "sample_size": reproducibility_size,
        "seed": random_seed,
        "maximum_absolute_difference": float(
            np.max(
                np.abs(
                    calibrated_values[:reproducibility_size]
                    - reproducibility_values
                )
            )
        ),
    }

    local_cases = choose_local_cases(
        development_labels,
        development_probabilities,
        threshold,
        complete_mask=~development_features.isna().any(axis=1).to_numpy(),
    )
    error_samples = sample_error_groups(
        development_labels,
        development_probabilities,
        threshold,
        per_group=int(config["error_analysis_sample_per_group"]),
        seed=random_seed,
    )
    analysis_positions = sorted(
        set(
            int(position)
            for group_positions in error_samples.values()
            for position in group_positions
        )
        | set(local_cases.values())
    )
    analysis_features = development_features.iloc[analysis_positions].copy()
    error_started = time.perf_counter()
    analysis_explanation = explain_calibrated_probability(
        calibrated_explainer,
        analysis_features,
        permutation_repeats=int(config["permutation_repeats"]),
        batch_size=int(config["batch_size"]),
    )
    error_duration = time.perf_counter() - error_started
    analysis_values, analysis_bases = normalize_scalar_shap_output(
        analysis_explanation.values,
        analysis_explanation.base_values,
        len(analysis_features),
        len(feature_names),
    )
    analysis_probabilities = calibrated_predictor.predict(analysis_features)
    analysis_reconstruction = validate_reconstruction(
        analysis_bases,
        analysis_values,
        analysis_probabilities,
        float(config["probability_reconstruction_tolerance"]),
    )
    if not analysis_reconstruction["passed"]:
        raise ValueError("Error-analysis SHAP values failed reconstruction.")
    analysis_contributions = pd.DataFrame(analysis_values, columns=feature_names)
    error_table = build_error_analysis_table(
        error_samples,
        analysis_positions,
        analysis_contributions,
        seed=random_seed,
        bootstrap_replicates=int(config["bootstrap_replicates"]),
    )
    error_patterns = compare_false_positive_patterns(error_table)

    sensitivity_table = build_sensitive_feature_table(
        global_features.reset_index(drop=True),
        calibrated_contributions.reset_index(drop=True),
    )

    report_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_paths = save_global_explanation_plots(
        calibrated_contributions,
        calibrated_bases,
        global_features.reset_index(drop=True),
        categorical_features,
        importance,
        plots_dir,
    )
    class_distribution_path = plots_dir / "training_background_class_distribution.png"
    _save_class_distribution_plot(
        training_labels,
        background_labels,
        class_distribution_path,
    )
    plot_paths.append(str(class_distribution_path))

    explanation_service = ClaimExplanationService(
        prediction_service,
        calibrated_explainer,
        reconstruction_tolerance=float(
            config["probability_reconstruction_tolerance"]
        ),
        permutation_repeats=int(config["permutation_repeats"]),
    )
    absolute_local_cases = {
        case_type: int(development_positions[position])
        for case_type, position in local_cases.items()
    }
    local_results = explain_local_cases(
        absolute_local_cases,
        validation_features,
        validation_labels,
        prediction_service,
        explanation_service,
        str(plots_dir),
    )
    plot_paths.extend(
        result["waterfall_plot"]
        for result in local_results
        if result.get("waterfall_plot")
    )
    plot_paths.extend(
        result["force_plot"]
        for result in local_results
        if result.get("force_plot")
    )

    wrapper_output_difference = float(
        np.max(
            np.abs(
                calibrated_predictor.predict(global_features)
                - extract_positive_class_probabilities(
                    model, global_features, positive_class=1
                )
            )
        )
    )
    if wrapper_output_difference > 1e-12:
        raise ValueError("The SHAP predictor differs from the frozen model output.")

    if _sha256_file(selected_model_path) != selected_artifact_hash:
        raise RuntimeError("The frozen calibrated model artifact changed during analysis.")
    if _sha256_file(base_model_path) != base_artifact_hash:
        raise RuntimeError("The frozen base model artifact changed during analysis.")

    runtime_by_phase = {
        "tree_shap_diagnostics": tree_duration,
        "global_calibrated_shap": global_duration,
        "error_analysis_shap": error_duration,
        "background_sensitivity_and_reproducibility": (
            time.perf_counter() - started - tree_duration - global_duration - error_duration
        ),
    }
    result: dict[str, Any] = {
        **metadata_check,
        "model_version": selected_metadata["model_version"],
        "threshold": threshold,
        "selected_artifact_sha256": selected_artifact_hash,
        "base_artifact_sha256": base_artifact_hash,
        "base_model_equivalence_maximum_absolute_difference": base_equivalence_difference,
        "wrapper_equivalence_maximum_absolute_difference": wrapper_equivalence_difference,
        "development_confusion": confusion,
        "development_precision": development_precision,
        "development_recall": development_recall,
        "development_flagged_percent": development_flagged_percent,
        "development_subset_size": int(len(development_labels)),
        "development_incomplete_record_count": int(
            development_features.isna().any(axis=1).sum()
        ),
        "development_complete_record_count": int(
            (~development_features.isna().any(axis=1)).sum()
        ),
        "error_group_counts": {
            "true_positive": {
                "total": confusion["tp"],
                "sample_size": len(error_samples["true_positive"]),
            },
            "false_positive": {
                "total": confusion["fp"],
                "sample_size": len(error_samples["false_positive"]),
            },
            "true_negative": {
                "total": confusion["tn"],
                "sample_size": len(error_samples["true_negative"]),
            },
            "false_negative": {
                "total": confusion["fn"],
                "sample_size": len(error_samples["false_negative"]),
            },
        },
        "error_group_sample_per_group": int(config["error_analysis_sample_per_group"]),
        "background": {
            "sample_size": int(len(background)),
            "seed": random_seed,
            "source": "1994 original training split only",
            "training_class_counts": _class_counts(training_labels),
            "sample_class_counts": _class_counts(background_labels),
            "source_row_ordinals": background_positions.tolist(),
        },
        "global_sample": {
            "sample_size": int(len(global_features)),
            "seed": random_seed,
            "source": "1995 selection subset",
            "class_counts": _class_counts(global_labels),
            "source_validation_row_ordinals": global_positions.tolist(),
        },
        "tree_shap_shape": list(tree_values.shape),
        "transformed_feature_count": int(len(transformed_names)),
        "tree_additivity": tree_additivity,
        "calibrated_shap_shape": list(calibrated_values.shape),
        "probability_additivity": probability_additivity,
        "background_sensitivity": background_sensitivity,
        "reproducibility": reproducibility,
        "error_analysis_reconstruction": analysis_reconstruction,
        "runtime_by_phase_seconds": runtime_by_phase,
        "runtime_seconds": time.perf_counter() - started,
        "selected_threshold_unchanged": float(selected_metadata["selected_threshold"])
        == threshold,
        "risk_tiers_disabled": selected_metadata["risk_tiers"]["supported"] is False,
        "model_retrained": False,
        "preprocessing_refit": False,
        "calibration_refit": False,
        "final_test_accessed": False,
        "plots": plot_paths,
        "top_10_features": importance["feature"].head(10).tolist(),
        "versions": {
            "python": platform.python_version(),
            "shap": version("shap"),
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "scikit-learn": version("scikit-learn"),
            "xgboost": version("xgboost"),
            "matplotlib": version("matplotlib"),
        },
        "local_examples": [
            {
                "case_type": item["case_type"],
                "source_validation_row_ordinal": item[
                    "source_validation_row_ordinal"
                ],
                "actual_historical_label": item["actual_historical_label"],
                "calibrated_probability": item["calibrated_probability"],
                "review_recommendation": item["review_recommendation"],
                "top_positive_contributions": item[
                    "top_positive_contributions"
                ],
                "top_negative_contributions": item[
                    "top_negative_contributions"
                ],
                "reconstruction_residual": item["reconstruction_residual"],
            }
            for item in local_results
        ],
        "sensitive_feature_rows": sensitivity_table.to_dict(orient="records"),
    }

    importance.to_csv(report_dir / "global_feature_importance.csv", index=False)
    tree_contributions = tree_contributions.add_prefix("raw_margin_")
    tree_contributions.to_csv(
        report_dir / "tree_raw_margin_contributions.csv", index=False
    )
    error_table.to_csv(report_dir / "error_analysis.csv", index=False)
    sensitivity_table.to_csv(
        report_dir / "sensitive_feature_analysis.csv", index=False
    )
    local_tables = []
    for local_result in local_results:
        for item in local_result["feature_contributions"]:
            local_tables.append(
                {
                    "case_type": local_result["case_type"],
                    "source_validation_row_ordinal": local_result[
                        "source_validation_row_ordinal"
                    ],
                    **item,
                }
            )
    pd.DataFrame(local_tables).to_csv(
        report_dir / "local_contribution_tables.csv", index=False
    )
    _write_json(report_dir / "local_explanations.json", local_results)
    _write_json(report_dir / "explanation_validation.json", result)
    _write_json(
        artifact_dir / "explanation_manifest.json",
        {
            "artifact_status": "experimental_explanations_for_research_model",
            "selected_model_artifact": str(selected_model_path),
            "selected_model_sha256": selected_artifact_hash,
            "base_model_sha256": base_artifact_hash,
            "selected_threshold": threshold,
            "calibration_method": "sigmoid",
            "global_explanation_method": "SHAP PermutationExplainer",
            "diagnostic_explanation_method": "SHAP TreeExplainer raw margin",
            "background_source": "1994 training split",
            "background_rows": background_positions.tolist(),
            "global_source": "1995 selection subset",
            "global_rows": global_positions.tolist(),
            "final_test_accessed": False,
            "research_only": True,
        },
    )
    _write_reports(report_dir, result, importance, error_patterns)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/explainability.yaml"),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing Step 9 outputs after inspecting them.",
    )
    args = parser.parse_args()
    result = run_explainability(args.config, overwrite=args.overwrite)
    print(
        json.dumps(
            {
                "status": "complete",
                "runtime_seconds": result["runtime_seconds"],
                "top_10_features": result["top_10_features"],
                "probability_max_residual": result["probability_additivity"][
                    "maximum_absolute_residual"
                ],
                "report_dir": "reports/explainability",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
