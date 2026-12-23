"""Fit frozen-model calibrators and select a research threshold without holdout use."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.calibration.calibration import (
    create_development_subsets,
    fit_frozen_calibrator,
)
from src.calibration.calibration_metrics import evaluate_calibrated_probabilities
from src.calibration.calibration_plots import (
    save_confusion_comparison,
    save_calibration_plots,
    save_threshold_plots,
)
from src.decision.decision_metrics import evaluate_threshold
from src.decision.risk_tiers import validate_risk_tiers
from src.decision.threshold_selection import threshold_analysis
from src.models.model_evaluation import (
    evaluate_estimator,
    extract_positive_class_probabilities,
)
from src.models.model_registry import load_model_artifact, save_model_artifact
from src.preprocessing.schema_validator import load_config


_CANDIDATES = (
    "xgboost",
    "lightgbm",
    "random_forest",
    "logistic_regression",
)
_UNCALIBRATED_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "average_precision",
    "roc_auc",
    "brier_score",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "pandas": version("pandas"),
        "scikit-learn": version("scikit-learn"),
        "xgboost": version("xgboost"),
        "lightgbm": version("lightgbm"),
        "joblib": version("joblib"),
    }


def _load_validation_only(
    validation_path: Path,
    preprocessing_config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.Series]:
    """Load exactly the approved 1995 features and target; reject holdout paths."""
    parts = {part.casefold().replace("-", "_") for part in validation_path.parts}
    if parts & {"test", "final_test", "holdout"}:
        raise ValueError(f"Final-test/holdout paths are forbidden: {validation_path}")
    if not validation_path.is_file():
        raise FileNotFoundError(f"Validation split not found: {validation_path}")
    dataset = preprocessing_config["dataset"]
    features = list(preprocessing_config["features"]["primary"])
    target = dataset["target_column"]
    year = dataset["year_column"]
    forbidden = {"FraudFound", "PolicyNumber", "Year"}
    if forbidden & set(features):
        raise ValueError(f"Leakage fields found in approved features: {forbidden & set(features)}")
    frame = pd.read_csv(
        validation_path,
        usecols=features + [target, year],
        low_memory=False,
    ).loc[:, features + [target, year]]
    expected_years = set(preprocessing_config["splits"]["validation"])
    if set(frame[year].unique().tolist()) != expected_years:
        raise ValueError("Calibration input is not the configured 1995 validation split.")
    labels = frame[target].astype(int)
    if set(labels.unique().tolist()) != {0, 1}:
        raise ValueError("Validation target must contain encoded classes 0 and 1.")
    return frame.loc[:, features], labels


def _verify_saved_experiments(
    workspace: Path,
    validation_features: pd.DataFrame,
    validation_labels: pd.Series,
    baseline_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Reproduce Step 5/6 validation metrics from all saved candidate artifacts."""
    verified: dict[str, Any] = {}
    baseline_dir = workspace / "artifacts" / "baseline_models"
    step5 = baseline_metrics["models"]
    for model_id in ("dummy_majority_prior", *_CANDIDATES):
        path = baseline_dir / f"{model_id}.joblib"
        pipeline = load_model_artifact(path)
        observed, _ = evaluate_estimator(
            pipeline, validation_features, validation_labels, threshold=0.5
        )
        expected = step5[model_id]["metrics"]
        for metric in _UNCALIBRATED_METRICS:
            if not np.isclose(observed[metric], expected[metric], rtol=0, atol=1e-12):
                raise ValueError(f"Step 5 artifact {model_id} failed {metric} verification.")
        if observed["confusion_matrix"] != expected["confusion_matrix"]:
            raise ValueError(f"Step 5 artifact {model_id} confusion matrix differs.")
        if model_id != "dummy_majority_prior":
            verified[model_id] = {
                metric: observed[metric] for metric in _UNCALIBRATED_METRICS
            }

    imbalance_dir = workspace / "artifacts" / "imbalance_experiments"
    expected_counts = {"0": 818, "1": 409}
    expected_counts_by_strategy = {
        "class_weight": {"0": 5733, "1": 409},
        "smotenc": {"0": 5733, "1": 2866},
        "random_undersampling": expected_counts,
    }
    verified_step6: dict[str, Any] = {}
    for algorithm in _CANDIDATES:
        for strategy in ("class_weight", "smotenc", "random_undersampling"):
            model_id = f"{algorithm}__{strategy}"
            metadata_path = imbalance_dir / f"{model_id}.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            actual_counts = metadata.get("training_class_counts_after")
            if actual_counts != expected_counts_by_strategy[strategy]:
                raise ValueError(
                    f"Step 6 training counts differ for {model_id}: {actual_counts}"
                )
            weighting = metadata.get("weighting")
            sampling_ratio = metadata.get("sampling_ratio")
            if strategy != "class_weight" and not np.isclose(
                float(sampling_ratio), 0.5
            ):
                raise ValueError(f"Unexpected sampling ratio in {model_id}.")
            if strategy == "class_weight":
                if algorithm in {"logistic_regression", "random_forest"}:
                    class_weights = weighting["effective_class_weights"]
                    if not (
                        np.isclose(float(class_weights["0"]), 0.5356706785278214)
                        and np.isclose(float(class_weights["1"]), 7.508557457212714)
                    ):
                        raise ValueError(f"Unexpected balanced class weights in {model_id}.")
                elif not np.isclose(
                    float(weighting["configured_value"]),
                    14.017114914425427,
                ):
                    raise ValueError(f"Unexpected scale_pos_weight in {model_id}.")
            pipeline = load_model_artifact(imbalance_dir / f"{model_id}.joblib")
            observed, _ = evaluate_estimator(
                pipeline, validation_features, validation_labels, threshold=0.5
            )
            expected = metadata["validation_metrics"]
            for metric in _UNCALIBRATED_METRICS:
                if not np.isclose(observed[metric], expected[metric], rtol=0, atol=1e-12):
                    raise ValueError(
                        f"Step 6 artifact {model_id} failed {metric} verification."
                    )
            if observed["confusion_matrix"] != expected["confusion_matrix"]:
                raise ValueError(
                    f"Step 6 artifact {model_id} confusion matrix differs."
                )
            verified_step6[model_id] = {
                "training_class_counts_after": actual_counts,
                "average_precision": observed["average_precision"],
                "brier_score": observed["brier_score"],
                "confusion_matrix": observed["confusion_matrix"],
                "weighting": weighting,
                "sampling_ratio": sampling_ratio,
                "synthetic_sample_count": metadata.get("sampler_summary", {}).get(
                    "synthetic_sample_count", 0
                ),
                "removed_sample_count": metadata.get("sampler_summary", {}).get(
                    "removed_sample_count", 0
                ),
            }
    return {
        "step5_validation_artifacts_reproduced": verified,
        "step6_validation_artifacts_reproduced": verified_step6,
        "corrected_undersampling_counts": expected_counts,
    }


def _metric_table_markdown(frame: pd.DataFrame, digits: int = 5) -> str:
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for record in frame.to_dict(orient="records"):
        cells = []
        for column in columns:
            value = record[column]
            if isinstance(value, (float, np.floating)):
                cells.append("N/A" if not np.isfinite(value) else f"{value:.{digits}f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _threshold_strategy_frame(strategies: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for name, result in strategies.items():
        if not isinstance(result, dict) or "threshold" not in result:
            rows.append(
                {
                    "strategy": name,
                    "feasible": False,
                    "threshold": np.nan,
                    "precision": np.nan,
                    "precision_defined": False,
                    "recall": np.nan,
                    "f1": np.nan,
                    "f2": np.nan,
                    "specificity": np.nan,
                    "balanced_accuracy": np.nan,
                    "false_positive_rate": np.nan,
                    "false_negative_rate": np.nan,
                    "true_positives": np.nan,
                    "true_negatives": np.nan,
                    "claims_flagged_percent": np.nan,
                    "budget_gap_percentage_points": np.nan,
                    "false_positives": np.nan,
                    "false_negatives": np.nan,
                    "false_positives_per_1000": np.nan,
                    "reason": result.get("reason", "Not feasible"),
                }
            )
            continue
        rows.append(
            {
                "strategy": name,
                "feasible": True,
                "threshold": result["threshold"],
                "precision": result["precision"],
                "precision_defined": result["precision_defined"],
                "recall": result["recall"],
                "f1": result["f1"],
                "f2": result["f2"],
                "specificity": result["specificity"],
                "balanced_accuracy": result["balanced_accuracy"],
                "false_positive_rate": result["false_positive_rate"],
                "false_negative_rate": result["false_negative_rate"],
                "true_positives": result["true_positives"],
                "true_negatives": result["true_negatives"],
                "claims_flagged_percent": result["claims_flagged_percent"],
                "budget_gap_percentage_points": result.get(
                    "absolute_gap_percentage_points", np.nan
                ),
                "false_positives": result["false_positives"],
                "false_negatives": result["false_negatives"],
                "false_positives_per_1000": result["false_positives_per_1000"],
                "reason": "",
            }
        )
    return pd.DataFrame(rows)


def strategies_metric(results: dict[str, Any], metric: str) -> float:
    """Return one metric from the F2 strategy selected on the selection subset."""
    return float(results["strategies"]["C_maximize_f2"][metric])


def _write_reports(
    report_dir: Path,
    results: dict[str, Any],
) -> None:
    counts_table = pd.DataFrame(results["subset_counts"])
    comparison = results["calibration_comparison"]
    threshold_table = results["threshold_strategy_table"]
    evaluation = results["development_evaluation"]
    selected = results["selected_model"]
    tiers = results["risk_tiers"]
    selected_metrics = selected["selection_metrics"]
    step5_table = pd.DataFrame(
        [
            {"model_id": name, **metrics}
            for name, metrics in results["verification"][
                "step5_validation_artifacts_reproduced"
            ].items()
        ]
    )
    step6_table = pd.DataFrame(
        [
            {
                "model_id": name,
                "Average Precision": details["average_precision"],
                "Brier Score": details["brier_score"],
                "training_class_counts_after": details[
                    "training_class_counts_after"
                ],
                "sampling_ratio": details["sampling_ratio"],
                "synthetic_sample_count": details["synthetic_sample_count"],
                "removed_sample_count": details["removed_sample_count"],
            }
            for name, details in results["verification"][
                "step6_validation_artifacts_reproduced"
            ].items()
        ]
    )
    context = [
        "",
        "Only the 1995 validation CSV was opened. The 1996 final-test path was not "
        "configured or loaded. Four already-fitted Step 5/6 pipelines were verified "
        "and frozen; only calibration mappings were fitted. Preprocessing was not "
        "refitted and no data were resampled.",
        "",
        "Step 5 validation metrics and all 12 Step 6 artifact metrics/confusion "
        "matrices were reproduced. Random undersampling used 818 genuine and 409 "
        "positive training records, correcting the earlier incomplete `818 / 40` "
        "note. Weighting metadata and sampling counts came from training only. "
        "Logistic Regression and Random Forest used class weights 0.5357 (genuine) "
        "and 7.5086 (positive); XGBoost and LightGBM used `scale_pos_weight=14.0171`.",
        "",
        "Verified Step 5 validation metrics:",
        "",
        _metric_table_markdown(step5_table),
        "",
        "Verified Step 6 class-weighting/resampling variants:",
        "",
        _metric_table_markdown(step6_table),
        "",
        "The original 1995 validation split had already informed model selection. "
        "Splitting it now reduces within-experiment reuse, but these subsets are not "
        "independent of earlier decisions and cannot replace a fresh external dataset.",
        "",
        f"Stratified split seed: {results['random_seed']}. No reliable row-level "
        "timestamp exists in the approved schema, so chronological sub-splitting "
        "within 1995 was not possible. Identifiers are zero-based source-row "
        "ordinals, not `PolicyNumber` and not model features.",
        "",
        _metric_table_markdown(counts_table, 0),
    ]
    calibration_lines = [
        "# Probability calibration report",
        "",
        "## Scope and leakage safeguards",
        *context,
        "",
        "",
        "## Calibration comparison",
        "",
        "The calibration-fitting rows were used only to fit sigmoid or isotonic "
        "mappings around frozen 1994-trained models. All metrics below use the "
        "selection subset. Lower Brier score, log loss, and ECE are better; positive "
        "Brier skill means improvement over the constant training-prior dummy. "
        "ECE uses 10 equal-width probability bins; per-bin counts and rates are in "
        "`calibration_bins.csv`.",
        "",
        _metric_table_markdown(comparison),
        "",
        "## Metrics explained",
        "",
        "Sigmoid (Platt) calibration fits a smooth logistic curve that maps the "
        "frozen model's scores to probabilities. Isotonic calibration learns a "
        "more flexible non-decreasing mapping; it can overfit, especially with "
        "only 120 positive calibration examples.",
        "",
        "Brier score is the average squared difference between predicted "
        "probability and observed 0/1 outcome; lower is better. Brier skill is "
        "`1 - model Brier / dummy Brier`, so positive values beat the training-prior "
        "dummy on this subset. Log Loss measures probability error and penalizes "
        "confident wrong predictions more heavily. ECE is the sample-weighted "
        "difference between average predicted probability and observed positive "
        "rate across 10 equal-width bins; `calibration_bins.csv` records the count "
        "in each bin.",
        "",
        "Average Precision summarizes how well high scores rank positive labels; "
        "the dummy reference equals the observed subset prevalence. ROC-AUC measures "
        "ranking separation between positive and genuine labels (0.5 is no ranking "
        "skill). Calibration intercept and slope are ideally 0 and 1, respectively. "
        "These metrics describe this sample, not future performance.",
        "",
        f"Selection rule: {selected['selection_rule']}. Provisional research "
        f"configuration: `{selected['model_id']}` ({selected['calibration_method']}).",
        "",
        "Isotonic calibration is flexible and may overfit with relatively few "
        "positive examples. Calibration changes probability quality, not necessarily "
        "ranking; discrimination metrics are reported separately.",
        "",
        "Brier score is the primary probability-quality comparison. Log loss "
        "penalizes confident mistakes more strongly. ECE and reliability diagrams "
        "are supplementary diagnostics, not guarantees of future calibration.",
        "",
        "## Limitations",
        "",
        "The 1995 data were previously used for model selection, so these internal "
        "subsets are not independent. The historical data have uncertain labels and "
        "limited features; results do not establish modern or Indian-market performance.",
        "",
        "## Reproducible PowerShell commands",
        "",
        "```powershell",
        ".\\.venv\\Scripts\\python.exe -m src.models.train_calibrators `",
        "  --config .\\configs\\calibration.yaml `",
        "  --threshold-config .\\configs\\threshold_selection.yaml `",
        "  --risk-config .\\configs\\risk_classification.yaml",
        ".\\.venv\\Scripts\\python.exe -m pytest -q",
        "```",
    ]
    threshold_lines = [
        "# Decision threshold selection report",
        "",
        "## Scope and leakage safeguards",
        *context,
        "",
        "## Threshold strategies on selection subset",
        "",
        "Tie-breaking was fixed before evaluation: maximize the stated metric, then "
        "prefer greater threshold (lower review workload); constrained strategies "
        "maximize the secondary metric and then prefer greater threshold. The "
        "budget strategy selects the closest available review fraction and resolves "
        "ties toward the greater threshold.",
        "",
        _metric_table_markdown(threshold_table),
        "",
        "A threshold is a probability cutoff for recommending human review, not "
        "a boundary between fraud and genuine claims. F1 balances precision and "
        "recall; F2 gives recall greater weight, so it can flag more claims and "
        "increase investigator workload. Specificity is the share of genuine "
        "claims not flagged; balanced accuracy averages recall and specificity. "
        "False-positive and false-negative rates show the corresponding error "
        "fractions.",
        "",
        f"The selected F2 operating point uses threshold "
        f"{selected['selected_threshold']:.6f}. On the selection subset it has "
        f"precision {strategies_metric(results, 'precision'):.2%}, recall "
        f"{strategies_metric(results, 'recall'):.2%}, and flags "
        f"{strategies_metric(results, 'claims_flagged_percent'):.2f}% of records.",
        "",
        "Hypothetical cost scenarios use relative units only: FP cost 1 and FN cost "
        "1, 5, 10, or 20. Total relative cost is `FP_count * 1 + FN_count * "
        "FN_cost_ratio`; these are illustrative units, not financial estimates or "
        "verified insurance costs.",
        "",
        "The nearest 10% budget point flags "
        f"{results['strategies']['G_nearest_10_percent_investigation_budget']['claims_flagged_percent']:.2f}% "
        "of selection claims. This is approximate; ties in predicted scores can "
        "prevent an exact claim count.",
        "",
        _metric_table_markdown(results["cost_comparison"]),
        "",
        "## Frozen development-evaluation subset",
        "",
        "This evaluation subset was not used for calibrator or threshold selection. "
        "Results are a one-time development check; selection was not revised after "
        "seeing these values.",
        "",
        _metric_table_markdown(
            pd.DataFrame(
                [
                    {
                        "Brier score": evaluation["brier_score"],
                        "Brier skill vs dummy": evaluation[
                            "brier_skill_score_vs_dummy"
                        ],
                        "Log loss": evaluation["log_loss"],
                        "ECE": evaluation["expected_calibration_error"],
                        "Average Precision": evaluation["average_precision"],
                        "ROC-AUC": evaluation["roc_auc"],
                        "Threshold": evaluation["threshold"],
                        "Precision": evaluation["precision"],
                        "Recall": evaluation["recall"],
                        "F1": evaluation["f1"],
                        "F2": evaluation["f2"],
                        "Specificity": evaluation["specificity"],
                        "Balanced accuracy": evaluation["balanced_accuracy"],
                        "FP / 1000": evaluation["false_positives_per_1000"],
                        "TP": evaluation["true_positives"],
                        "FP": evaluation["false_positives"],
                        "TN": evaluation["true_negatives"],
                        "FN": evaluation["false_negatives"],
                        "Claims flagged %": evaluation["claims_flagged_percent"],
                    }
                ]
            )
        ),
        "",
        f"At threshold 0.5 the development-evaluation confusion matrix is "
        f"`{evaluation['default_threshold_0_5_metrics']['true_negatives']}, "
        f"{evaluation['default_threshold_0_5_metrics']['false_positives']}; "
        f"{evaluation['default_threshold_0_5_metrics']['false_negatives']}, "
        f"{evaluation['default_threshold_0_5_metrics']['true_positives']}`. "
        "At the frozen F2 threshold it is "
        f"`{evaluation['true_negatives']}, {evaluation['false_positives']}; "
        f"{evaluation['false_negatives']}, {evaluation['true_positives']}` "
        "(rows are actual 0/1; columns are predicted 0/1).",
        "",
        "## Risk categories",
        "",
        tiers["reason"],
        "",
        _metric_table_markdown(results["risk_table"])
        if results["risk_table"] is not None
        else "No risk-category boundaries were supported; retain continuous risk "
        "probabilities and binary review recommendation only.",
        "",
        "## Limitations",
        "",
        "The 20% precision target was infeasible on the selection subset. The F2 "
        "threshold achieves higher recall at a very large review workload and low "
        "precision, so no reliable deployment candidate has been established. "
        "The dataset includes demographic/proxy-sensitive fields; subgroup error "
        "rates and fairness were not validated. Human review, fairness analysis, "
        "and policy/legal review would be required before operational use. A score "
        "is not proof of fraud and must never automatically reject a claim.",
        "",
        "## Reproducible PowerShell commands",
        "",
        "```powershell",
        ".\\.venv\\Scripts\\python.exe -m src.models.train_calibrators `",
        "  --config .\\configs\\calibration.yaml `",
        "  --threshold-config .\\configs\\threshold_selection.yaml `",
        "  --risk-config .\\configs\\risk_classification.yaml",
        ".\\.venv\\Scripts\\python.exe -m pytest -q",
        "```",
        "",
    ]
    calibration_report = "\n".join(calibration_lines)
    threshold_report = "\n".join(threshold_lines)
    full_report = calibration_report + "\n\n---\n\n" + threshold_report
    (report_dir / "CALIBRATION_REPORT.md").write_text(calibration_report, encoding="utf-8")
    (report_dir / "THRESHOLD_SELECTION_REPORT.md").write_text(
        threshold_report, encoding="utf-8"
    )
    (report_dir / "STEP_07_SUMMARY.md").write_text(
        "# Step 7 summary\n\n"
        f"- Calibration and selection/evaluation split seed: {results['random_seed']}.\n"
        f"- Selected research calibrator: `{selected['model_id']}`.\n"
        f"- Selection Brier score: {selected_metrics['brier_score']:.5f}; "
        f"training-prior dummy: {selected_metrics['dummy_brier_score']:.5f} "
        f"(Brier skill {selected_metrics['brier_skill_score_vs_dummy']:.2%}).\n"
        f"- Selection Log Loss: {selected_metrics['log_loss']:.5f}; dummy: "
        f"{results['dummy_log_loss']:.5f}.\n"
        f"- Selection Average Precision: {selected_metrics['average_precision']:.5f}; "
        f"dummy: {results['dummy_average_precision']:.5f}.\n"
        "- The calibration improvement is modest and does not establish reliable "
        "deployment or generalization.\n\n"
        + _metric_table_markdown(counts_table, 0)
        + "\n\nSee `CALIBRATION_REPORT.md` for all 13 configurations and diagnostic plots.\n",
        encoding="utf-8",
    )
    (report_dir / "STEP_08_SUMMARY.md").write_text(
        "# Step 8 summary\n\n"
        f"- Provisional research model: `{selected['model_id']}` "
        f"({selected['calibration_method']}).\n"
        f"- Frozen threshold: {selected['selected_threshold']:.6f}, selected by F2.\n"
        f"- Selection precision/recall/workload: "
        f"{strategies_metric(results, 'precision'):.2%} / "
        f"{strategies_metric(results, 'recall'):.2%} / "
        f"{strategies_metric(results, 'claims_flagged_percent'):.2f}%.\n"
        "- The 20% precision target was infeasible; the approximate 10% review "
        "budget point had low recall. No reliable deployment candidate is established.\n\n"
        + _metric_table_markdown(threshold_table)
        + "\n\nSee `THRESHOLD_SELECTION_REPORT.md` for costs, confusion matrices, and limitations."
        + "\n\nReproduce with `python -m src.models.train_calibrators` followed by "
        "`python -m pytest -q` from the project root.\n",
        encoding="utf-8",
    )
    (report_dir / "RISK_CLASSIFICATION_REPORT.md").write_text(
        "# Risk classification report\n\n## Validation\n\n"
        + (
            _metric_table_markdown(results["risk_table"])
            if results["risk_table"] is not None
            else tiers["reason"]
        )
        + "\n\nProposed actions, if three validated categories are supported later: "
        "Low risk — continue standard assessment; Medium risk — consider additional "
        "document verification or manual review; High risk — prioritize investigator "
        "review. These actions are not activated because the 20% precision target "
        "was infeasible and no validated high-risk boundary was available."
        "\n\nContinuous probabilities and review recommendations are research "
        "aids only; no automatic claim approval or rejection is allowed. Subgroup "
        "fairness was not established; investigate potential proxy effects and "
        "review rates by relevant groups before any operational use.\n",
        encoding="utf-8",
    )
    (report_dir / "MODEL_SELECTION_REPORT.md").write_text(
        "# Provisional model selection report\n\n"
        f"- Candidate: `{selected['model_id']}`\n"
        f"- Calibration: `{selected['calibration_method']}`\n"
        f"- Threshold: `{selected['selected_threshold']:.6f}`\n"
        f"- Selection rule: {selected['selection_rule']}\n"
        f"- Research status: `{selected['status']}`\n\n"
        f"- Selection AP: {selected_metrics['average_precision']:.5f}; "
        f"selection Brier: {selected_metrics['brier_score']:.5f}; "
        f"selection Log Loss: {selected_metrics['log_loss']:.5f}.\n"
        f"- Development-evaluation AP: {evaluation['average_precision']:.5f}; "
        f"precision/recall at frozen threshold: {evaluation['precision']:.2%} / "
        f"{evaluation['recall']:.2%}; workload: "
        f"{evaluation['claims_flagged_percent']:.2f}%.\n\n"
        "This research candidate is not production-ready. The precision target "
        "was infeasible and the recall-oriented threshold flags most claims for "
        "review. See the detailed calibration and threshold reports.\n",
        encoding="utf-8",
    )
    (report_dir / "STEP_07_08_SUMMARY.md").write_text(full_report, encoding="utf-8")


def run_calibration_experiments(
    config_path: str | Path = "configs/calibration.yaml",
    threshold_config_path: str | Path = "configs/threshold_selection.yaml",
    risk_config_path: str | Path = "configs/risk_classification.yaml",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Verify prior artifacts, calibrate, choose a threshold, then evaluate once."""
    workspace = Path.cwd()
    config = load_config(config_path)
    threshold_config = load_config(threshold_config_path)
    risk_config = load_config(risk_config_path)
    data_config = config["data"]
    forbidden_paths = [
        value
        for key, value in data_config.items()
        if "test" in key.casefold() or "holdout" in key.casefold()
    ]
    if forbidden_paths:
        raise ValueError("Calibration configuration must not contain holdout paths.")
    configured_fractions = (
        float(config["calibration"]["calibration_fraction"]),
        float(config["calibration"]["selection_fraction"]),
        float(config["calibration"]["development_evaluation_fraction"]),
    )
    if configured_fractions != (0.4, 0.3, 0.3):
        raise ValueError("The predeclared development split must remain 40/30/30.")

    preprocessing_config = load_config(
        workspace / config["preprocessing_config"]
    )
    validation_path = workspace / data_config["validation_path"]
    features, labels = _load_validation_only(validation_path, preprocessing_config)
    baseline_metrics = json.loads(
        (workspace / "reports" / "baseline_models" / "metrics.json").read_text(
            encoding="utf-8"
        )
    )
    if baseline_metrics.get("final_test_accessed") is not False:
        raise ValueError("Step 5 report does not certify no final-test access.")
    verification = _verify_saved_experiments(
        workspace, features, labels, baseline_metrics
    )

    artifact_dir = workspace / config["outputs"]["artifact_dir"]
    report_dir = workspace / config["outputs"]["report_dir"]
    threshold_report_dir = workspace / threshold_config["outputs"]["report_dir"]
    selected_dir = workspace / config["outputs"]["selected_artifact_dir"]
    for directory in (artifact_dir, report_dir, threshold_report_dir, selected_dir):
        directory.mkdir(parents=True, exist_ok=True)
    for directory in (artifact_dir, report_dir, threshold_report_dir, selected_dir):
        if any(directory.iterdir()) and not overwrite:
            raise FileExistsError(
                f"Output directory is not empty: {directory}; inspect it or use --overwrite."
            )

    seed = int(config["random_seed"])
    subsets = create_development_subsets(labels, seed)
    subset_names = np.empty(len(labels), dtype=object)
    for name, positions in subsets.items():
        subset_names[positions] = name
    assignment_path = report_dir / "subset_assignments.csv"
    assignments = pd.DataFrame(
        {
            "source_validation_row_ordinal": np.arange(len(labels), dtype=int),
            "subset": subset_names,
        }
    )
    assignments.to_csv(assignment_path, index=False)
    subset_counts = []
    for name, positions in subsets.items():
        subset_labels = labels.iloc[positions]
        subset_counts.append(
            {
                "subset": name,
                "records": int(len(positions)),
                "genuine_0": int((subset_labels == 0).sum()),
                "fraud_positive_1": int((subset_labels == 1).sum()),
                "source_row_ordinal_sha256": hashlib.sha256(
                    np.sort(positions).astype(np.int64).tobytes()
                ).hexdigest(),
            }
        )

    calibration_positions = subsets["calibration_fit"]
    selection_positions = subsets["selection"]
    evaluation_positions = subsets["development_evaluation"]
    x_cal = features.iloc[calibration_positions]
    y_cal = labels.iloc[calibration_positions]
    x_selection = features.iloc[selection_positions]
    y_selection = labels.iloc[selection_positions]
    x_evaluation = features.iloc[evaluation_positions]
    y_evaluation = labels.iloc[evaluation_positions]
    if set(calibration_positions) & set(selection_positions):
        raise ValueError("Calibration and selection subsets overlap.")
    if set(calibration_positions) & set(evaluation_positions):
        raise ValueError("Calibration and evaluation subsets overlap.")
    if set(selection_positions) & set(evaluation_positions):
        raise ValueError("Selection and evaluation subsets overlap.")

    class_counts = baseline_metrics["training_split"]["class_counts"]
    training_prior = int(class_counts["1"]) / (
        int(class_counts["0"]) + int(class_counts["1"])
    )
    model_dir = workspace / config["candidate_artifact_dir"]
    base_pipelines = {
        algorithm: load_model_artifact(model_dir / f"{algorithm}.joblib")
        for algorithm in _CANDIDATES
    }
    base_pipelines["logistic_regression_class_weight"] = load_model_artifact(
        workspace
        / "artifacts"
        / "imbalance_experiments"
        / "logistic_regression__class_weight.joblib"
    )
    candidates = {
        "xgboost": base_pipelines["xgboost"],
        "lightgbm": base_pipelines["lightgbm"],
        "random_forest": base_pipelines["random_forest"],
        "logistic_regression_class_weight": base_pipelines[
            "logistic_regression_class_weight"
        ],
    }
    metadata_paths = {
        name: (
            workspace / "artifacts" / "baseline_models" / f"{name}.json"
            if name != "logistic_regression_class_weight"
            else workspace
            / "artifacts"
            / "imbalance_experiments"
            / "logistic_regression__class_weight.json"
        )
        for name in candidates
    }
    display_names = {
        "xgboost": "XGBoost (unweighted)",
        "lightgbm": "LightGBM (unweighted)",
        "random_forest": "Random Forest (unweighted)",
        "logistic_regression_class_weight": "Logistic Regression (class weighted)",
    }

    probabilities: dict[str, np.ndarray] = {}
    metrics_rows: list[dict[str, Any]] = []
    bins_rows: list[dict[str, Any]] = []
    fitted_calibrators: dict[str, Any] = {}
    calibrator_metadata: dict[str, dict[str, Any]] = {}
    dummy_model = load_model_artifact(model_dir / "dummy_majority_prior.joblib")
    dummy_probability = extract_positive_class_probabilities(
        dummy_model, x_selection, positive_class=1
    )

    for name, pipeline in candidates.items():
        raw_selection = extract_positive_class_probabilities(
            pipeline, x_selection, positive_class=1
        )
        for method, method_name in (
            ("uncalibrated", None),
            ("sigmoid", "sigmoid"),
            ("isotonic", "isotonic"),
        ):
            model_id = f"{name}__{method}"
            if method == "uncalibrated":
                model = pipeline
                selection_scores = raw_selection
            else:
                start = time.perf_counter()
                model = fit_frozen_calibrator(
                    pipeline, x_cal, y_cal, method_name
                )
                calibration_duration = time.perf_counter() - start
                fitted_calibrators[model_id] = model
                selection_scores = extract_positive_class_probabilities(
                    model, x_selection, positive_class=1
                )
                source_metadata = json.loads(
                    metadata_paths[name].read_text(encoding="utf-8")
                )
                artifact_metadata = {
                    "artifact_status": "experimental_calibrated_not_production",
                    "algorithm": (
                        "logistic_regression"
                        if name == "logistic_regression_class_weight"
                        else name
                    ),
                    "candidate_id": name,
                    "imbalance_strategy": (
                        "class_weight"
                        if name == "logistic_regression_class_weight"
                        else "unweighted"
                    ),
                    "calibration_method": method_name,
                    "base_model_frozen": True,
                    "base_model_artifact": str(
                        metadata_paths[name].with_suffix(".joblib").relative_to(workspace)
                    ),
                    "base_model_parameters": source_metadata.get(
                        "model_parameters",
                        source_metadata.get(
                            "hyperparameters",
                            source_metadata.get("configured_parameters", {}),
                        ),
                    ),
                    "calibration_fit_records": int(len(y_cal)),
                    "calibration_fit_class_counts": {
                        "0": int((y_cal == 0).sum()),
                        "1": int((y_cal == 1).sum()),
                    },
                    "split_metadata": {
                        "calibration_fit": subset_counts[0],
                        "selection": subset_counts[1],
                        "development_evaluation": subset_counts[2],
                        "final_test_accessed": False,
                    },
                    "validation_split_fingerprint": {
                        "scope": "1995_validation_file",
                        "algorithm": "sha256",
                        "value": _sha256_file(validation_path),
                    },
                    "feature_schema": source_metadata["feature_schema"],
                    "training_split": source_metadata.get("training_split"),
                    "dataset_fingerprint": source_metadata.get("dataset_fingerprint"),
                    "random_seed": seed,
                    "library_versions": _versions(),
                    "final_test_accessed": False,
                }
                save_model_artifact(
                    model_id,
                    model,
                    artifact_metadata,
                    artifact_dir,
                    overwrite=overwrite,
                )
                artifact_metadata_path = artifact_dir / f"{model_id}.json"
                artifact_metadata_path.write_text(
                    json.dumps(artifact_metadata, indent=2), encoding="utf-8"
                )
                calibrator_metadata[model_id] = artifact_metadata
            probabilities[model_id] = selection_scores
            metrics, bin_details = evaluate_calibrated_probabilities(
                y_selection,
                selection_scores,
                dummy_probability=training_prior,
                threshold=0.5,
                ece_bins=int(config["evaluation"]["ece_bins"]),
            )
            if model_id in calibrator_metadata:
                calibrator_metadata[model_id]["selection_metrics"] = metrics
                (artifact_dir / f"{model_id}.json").write_text(
                    json.dumps(
                        calibrator_metadata[model_id], indent=2, default=str
                    ),
                    encoding="utf-8",
                )
            slope = metrics["calibration_intercept_slope"]
            metrics_rows.append(
                {
                    "model_id": model_id,
                    "display_name": display_names[name],
                    "calibration_method": method,
                    **{
                        key: value
                        for key, value in metrics.items()
                        if key != "calibration_intercept_slope"
                    },
                    "calibration_intercept": slope["intercept"],
                    "calibration_slope": slope["slope"],
                    "calibration_duration_seconds": (
                        float(calibration_duration) if method != "uncalibrated" else 0.0
                    ),
                }
            )
            bins_rows.extend(
                {"model_id": model_id, **bin_detail} for bin_detail in bin_details
            )

    dummy_metrics, dummy_bins = evaluate_calibrated_probabilities(
        y_selection,
        dummy_probability,
        dummy_probability=training_prior,
        threshold=0.5,
        ece_bins=int(config["evaluation"]["ece_bins"]),
    )
    dummy_slope = dummy_metrics["calibration_intercept_slope"]
    metrics_rows.append(
        {
            "model_id": "dummy_majority_prior__training_prior",
            "display_name": "Training-prior Dummy",
            "calibration_method": "none",
            **{
                key: value
                for key, value in dummy_metrics.items()
                if key != "calibration_intercept_slope"
            },
            "calibration_intercept": dummy_slope["intercept"],
            "calibration_slope": dummy_slope["slope"],
            "calibration_duration_seconds": 0.0,
        }
    )
    bins_rows.extend(
        {
            "model_id": "dummy_majority_prior__training_prior",
            **bin_detail,
        }
        for bin_detail in dummy_bins
    )
    probabilities["dummy_majority_prior__training_prior"] = dummy_probability
    calibration_table = pd.DataFrame(metrics_rows)
    dummy_row = calibration_table.loc[
        calibration_table["model_id"] == "dummy_majority_prior__training_prior"
    ].iloc[0]
    calibration_table["brier_delta_vs_dummy"] = (
        calibration_table["brier_score"] - float(dummy_row["brier_score"])
    )
    calibration_table["log_loss_delta_vs_dummy"] = (
        calibration_table["log_loss"] - float(dummy_row["log_loss"])
    )
    calibration_table["average_precision_delta_vs_dummy"] = (
        calibration_table["average_precision"]
        - float(dummy_row["average_precision"])
    )
    calibration_table = calibration_table.sort_values(
        ["brier_score", "average_precision"], ascending=[True, False]
    )
    calibration_table.to_csv(report_dir / "calibration_comparison.csv", index=False)
    pd.DataFrame(bins_rows).to_csv(report_dir / "calibration_bins.csv", index=False)
    plot_files = save_calibration_plots(
        y_selection,
        probabilities,
        calibration_table,
        report_dir / "plots",
    )

    dummy_ap = float(dummy_metrics["average_precision"])
    qualified = calibration_table.loc[
        (calibration_table["calibration_method"] != "none")
        & (calibration_table["average_precision"] >= dummy_ap)
        & (calibration_table["brier_skill_score_vs_dummy"] > 0)
        & (calibration_table["log_loss"] < float(dummy_metrics["log_loss"]))
    ]
    status = "provisional_research_candidate"
    if qualified.empty:
        qualified = calibration_table.loc[
            calibration_table["calibration_method"] != "none"
        ]
        status = "no_reliable_deployment_candidate"
    selected_row = qualified.sort_values(
        ["brier_score", "average_precision"],
        ascending=[True, False],
        kind="stable",
    ).iloc[0]
    selected_model_id = str(selected_row["model_id"])
    selected_method = str(selected_row["calibration_method"])
    selected_model = fitted_calibrators[selected_model_id]
    selected_selection_scores = probabilities[selected_model_id]
    for model_id in fitted_calibrators:
        loaded_model = load_model_artifact(artifact_dir / f"{model_id}.joblib")
        loaded_scores = extract_positive_class_probabilities(
            loaded_model, x_selection, positive_class=1
        )
        if not np.allclose(
            loaded_scores, probabilities[model_id], rtol=0.0, atol=1e-12
        ):
            raise ValueError(f"Reloaded calibrated artifact {model_id} changed predictions.")
    selected_evaluation_scores = extract_positive_class_probabilities(
        selected_model, x_evaluation, positive_class=1
    )
    threshold_grid, strategies, cost_comparison = threshold_analysis(
        y_selection,
        selected_selection_scores,
        grid_points=int(threshold_config["threshold_grid_points"]),
        recall_target=float(threshold_config["targets"]["recall"]),
        precision_target=float(threshold_config["targets"]["precision"]),
        investigation_budget=float(threshold_config["targets"]["investigation_fraction"]),
        false_positive_cost=float(
            threshold_config["hypothetical_costs"]["false_positive_cost_units"]
        ),
        false_negative_cost_ratios=tuple(
            float(value)
            for value in threshold_config["hypothetical_costs"][
                "false_negative_cost_units"
            ]
        ),
    )
    strategy_table = _threshold_strategy_frame(strategies)
    strategy_table.to_csv(
        threshold_report_dir / "threshold_strategy_comparison.csv", index=False
    )
    threshold_grid.to_csv(threshold_report_dir / "selection_threshold_grid.csv", index=False)
    cost_comparison.to_csv(threshold_report_dir / "hypothetical_cost_comparison.csv", index=False)
    chosen_threshold = float(strategies["C_maximize_f2"]["threshold"])
    budget_percent = (
        float(threshold_config["targets"]["investigation_fraction"]) * 100.0
    )
    f2_workload_percent = float(
        strategies["C_maximize_f2"]["claims_flagged_percent"]
    )
    if (
        not isinstance(strategies["F_precision_at_least_20_percent"], dict)
        or strategies["F_precision_at_least_20_percent"].get("threshold") is None
        or f2_workload_percent > budget_percent
    ):
        status = "no_reliable_deployment_candidate"
    medium_boundary = strategies["G_nearest_10_percent_investigation_budget"].get(
        "threshold"
    )
    high_candidate = strategies["F_precision_at_least_20_percent"]
    risk_tier_result: dict[str, Any] = {
        "supported": False,
        "reason": (
            "The 20% precision target was infeasible, so a data-derived high-risk "
            "boundary could not be established. Retain continuous probability and "
            "binary review recommendation only."
            if not isinstance(high_candidate, dict)
            or high_candidate.get("threshold") is None
            else "Configured selection rules did not yield validated ordered bands."
        ),
    }
    risk_table = None
    if (
        risk_config["enabled"]
        and isinstance(high_candidate, dict)
        and high_candidate.get("threshold") is not None
        and medium_boundary is not None
        and float(medium_boundary) < float(high_candidate["threshold"])
    ):
        risk_tier_result, risk_table = validate_risk_tiers(
            y_selection,
            selected_selection_scores,
            medium_boundary=float(medium_boundary),
            high_boundary=float(high_candidate["threshold"]),
        )
        if risk_tier_result["supported"]:
            risk_table.to_csv(
                threshold_report_dir / "selection_risk_category_validation.csv",
                index=False,
            )
    evaluation_metrics = evaluate_calibrated_probabilities(
        y_evaluation,
        selected_evaluation_scores,
        dummy_probability=training_prior,
        threshold=chosen_threshold,
        ece_bins=int(config["evaluation"]["ece_bins"]),
    )[0]
    evaluation_operating = evaluate_threshold(
        y_evaluation, selected_evaluation_scores, chosen_threshold
    )
    default_operating = evaluate_threshold(
        y_evaluation, selected_evaluation_scores, 0.5
    )
    evaluation_metrics.update(
        {
            "selected_threshold": chosen_threshold,
            "threshold_metrics": evaluation_operating,
            "default_threshold_0_5_metrics": default_operating,
            "selection_unchanged_after_evaluation": True,
        }
    )
    eval_risk_table = None
    if risk_tier_result["supported"]:
        _, eval_risk_table = validate_risk_tiers(
            y_evaluation,
            selected_evaluation_scores,
            float(risk_tier_result["medium_boundary"]),
            float(risk_tier_result["high_boundary"]),
        )
        eval_risk_table.to_csv(
            threshold_report_dir / "evaluation_risk_category_coverage.csv",
            index=False,
        )
    calibrator_metadata[selected_model_id].update(
        {
            "selected_threshold": chosen_threshold,
            "selection_rule": (
                "Lowest selection-subset Brier score among calibrated configurations "
                "with Average Precision at least the training-prior dummy, positive "
                "Brier skill, and Log Loss below the dummy."
            ),
            "development_evaluation_metrics": evaluation_metrics,
            "risk_tiers": risk_tier_result,
            "artifact_status": status,
        }
    )
    (artifact_dir / f"{selected_model_id}.json").write_text(
        json.dumps(
            calibrator_metadata[selected_model_id],
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    selected_metadata_path = metadata_paths[
        "logistic_regression_class_weight"
        if "logistic_regression_class_weight" in selected_model_id
        else selected_model_id.split("__")[0]
    ]
    selected_base_metadata = json.loads(
        selected_metadata_path.read_text(encoding="utf-8")
    )
    selected_feature_schema = {
        "input_features": list(preprocessing_config["features"]["primary"]),
        "numeric_features": list(preprocessing_config["features"]["numeric"]),
        "categorical_features": list(
            preprocessing_config["features"]["categorical"]
        ),
        "transformed_feature_names": selected_base_metadata["feature_schema"].get(
            "transformed_feature_names", []
        ),
    }
    selected_algorithm = (
        "logistic_regression"
        if selected_model_id.startswith("logistic_regression_class_weight__")
        else selected_model_id.split("__")[0]
    )
    selected_metadata = {
        "artifact_status": status,
        "algorithm": selected_algorithm,
        "candidate_id": selected_model_id.split("__")[0],
        "calibration_method": selected_method,
        "model_version": "step_07_08_provisional",
        "base_model_parameters": selected_base_metadata.get(
            "model_parameters",
            selected_base_metadata.get(
                "hyperparameters",
                selected_base_metadata.get("configured_parameters", {}),
            ),
        ),
        "selected_threshold": chosen_threshold,
        "selection_rule": (
            "Lowest selection-subset Brier score among calibrated configurations "
            "with Average Precision at least the training-prior dummy, positive "
            "Brier skill, and Log Loss below the dummy; if none qualify, the lowest "
            "Brier configuration is retained only as a research candidate."
        ),
        "selection_metrics": selected_row.to_dict(),
        "development_evaluation_metrics": evaluation_metrics,
        "risk_tiers": risk_tier_result,
        "feature_schema": selected_feature_schema,
        "dataset_fingerprint": selected_base_metadata.get("dataset_fingerprint"),
        "split_metadata": {
            "calibration_fit": subset_counts[0],
            "selection": subset_counts[1],
            "development_evaluation": subset_counts[2],
            "original_validation_previously_used_for_model_selection": True,
            "final_test_accessed": False,
        },
        "library_versions": _versions(),
        "random_seed": seed,
        "limitations": [
            "Experimental research artifact; not production-ready or calibrated for a modern population.",
            "1995 data were previously used in model selection, so internal subsets are not fully independent.",
            "Historical labels and feature availability are uncertain.",
            "Prediction scores are not proof of fraud and must not drive automatic claim rejection.",
        ],
    }
    selected_dir.mkdir(parents=True, exist_ok=True)
    save_model_artifact(
        "provisional_calibrated_model",
        selected_model,
        selected_metadata,
        selected_dir,
        overwrite=overwrite,
    )
    selected_metadata_path = selected_dir / "provisional_calibrated_model.json"
    selected_metadata_path.write_text(
        json.dumps(selected_metadata, indent=2, default=str), encoding="utf-8"
    )
    selected_artifact = load_model_artifact(
        selected_dir / "provisional_calibrated_model.joblib"
    )
    reloaded_evaluation_scores = extract_positive_class_probabilities(
        selected_artifact, x_evaluation, positive_class=1
    )
    if not np.allclose(
        reloaded_evaluation_scores,
        selected_evaluation_scores,
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("Reloaded selected artifact changed evaluation predictions.")

    threshold_plot_files = save_threshold_plots(
        y_selection,
        selected_selection_scores,
        threshold_grid,
        strategies,
        cost_comparison,
        risk_table if risk_tier_result["supported"] else None,
        threshold_report_dir / "plots",
    )
    threshold_plot_files.append(
        save_confusion_comparison(
            y_evaluation,
            selected_evaluation_scores,
            chosen_threshold,
            threshold_report_dir
            / "plots"
            / "development_evaluation_default_vs_selected_confusion_matrices.png",
            "Development-evaluation",
        )
    )
    results: dict[str, Any] = {
        "random_seed": seed,
        "subset_counts": subset_counts,
        "verification": verification,
        "calibration_comparison": calibration_table,
        "threshold_strategy_table": strategy_table,
        "cost_comparison": cost_comparison,
        "threshold_grid": threshold_grid,
        "strategies": strategies,
        "selected_model": {
            "model_id": selected_model_id,
            "calibration_method": selected_method,
            "selected_threshold": chosen_threshold,
            "selection_rule": selected_metadata["selection_rule"],
            "status": status,
            "selection_metrics": selected_row.to_dict(),
        },
        "development_evaluation": {
            **evaluation_metrics,
            **evaluation_operating,
        },
        "dummy_log_loss": float(dummy_metrics["log_loss"]),
        "dummy_average_precision": float(dummy_metrics["average_precision"]),
        "selection_risk_table": risk_table,
        "evaluation_risk_table": eval_risk_table,
        "risk_tiers": risk_tier_result,
        "risk_table": eval_risk_table if eval_risk_table is not None else risk_table,
        "plot_files": plot_files,
        "threshold_plot_files": threshold_plot_files,
        "validation_sha256": _sha256_file(validation_path),
        "validation_record_count": int(len(labels)),
        "validation_class_counts": {
            "0": int((labels == 0).sum()),
            "1": int((labels == 1).sum()),
        },
        "final_test_accessed": False,
    }
    _write_reports(report_dir, results)
    _write_reports(threshold_report_dir, results)
    root_documents = {
        "STEP_07_SUMMARY.md": report_dir / "STEP_07_SUMMARY.md",
        "CALIBRATION_REPORT.md": report_dir / "CALIBRATION_REPORT.md",
        "STEP_08_SUMMARY.md": threshold_report_dir / "STEP_08_SUMMARY.md",
        "THRESHOLD_SELECTION_REPORT.md": threshold_report_dir
        / "THRESHOLD_SELECTION_REPORT.md",
        "RISK_CLASSIFICATION_REPORT.md": threshold_report_dir
        / "RISK_CLASSIFICATION_REPORT.md",
        "MODEL_SELECTION_REPORT.md": threshold_report_dir
        / "MODEL_SELECTION_REPORT.md",
        "STEP_07_08_SUMMARY.md": report_dir / "STEP_07_08_SUMMARY.md",
    }
    for name, source in root_documents.items():
        destination = workspace / name
        if destination.exists() and not overwrite:
            raise FileExistsError(
                f"Documentation file already exists: {destination}; use --overwrite."
            )
        destination.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    (report_dir / "metrics.json").write_text(
        json.dumps(
            {
                "verification": verification,
                "subset_counts": subset_counts,
                "calibration_comparison": calibration_table.to_dict(orient="records"),
                "selected_model": results["selected_model"],
                "development_evaluation": results["development_evaluation"],
                "risk_tiers": risk_tier_result,
                "validation_sha256": results["validation_sha256"],
                "final_test_accessed": False,
                "plot_files": plot_files,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    (threshold_report_dir / "metrics.json").write_text(
        json.dumps(
            {
                "threshold_strategies": strategies,
                "cost_comparison": cost_comparison.to_dict(orient="records"),
                "selected_model": results["selected_model"],
                "development_evaluation": results["development_evaluation"],
                "risk_tiers": risk_tier_result,
                "final_test_accessed": False,
                "plot_files": threshold_plot_files,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/calibration.yaml"))
    parser.add_argument(
        "--threshold-config",
        type=Path,
        default=Path("configs/threshold_selection.yaml"),
    )
    parser.add_argument(
        "--risk-config",
        type=Path,
        default=Path("configs/risk_classification.yaml"),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    result = run_calibration_experiments(
        args.config,
        args.threshold_config,
        args.risk_config,
        overwrite=args.overwrite,
    )
    print(
        f"Completed calibration and threshold analysis. "
        f"Selected: {result['selected_model']['model_id']} "
        f"at {result['selected_model']['selected_threshold']:.6f}. "
        "The 1996 final-test dataset was not accessed."
    )


if __name__ == "__main__":
    main()

