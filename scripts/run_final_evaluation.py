"""One-shot, frozen-protocol evaluation of the 1996 tabular holdout."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.calibration.calibration_metrics import (  # noqa: E402
    calibration_intercept_slope,
    evaluate_calibrated_probabilities,
)
from src.decision.decision_metrics import evaluate_threshold  # noqa: E402
from src.models.model_evaluation import extract_positive_class_probabilities  # noqa: E402
from src.models.model_registry import load_model_artifact  # noqa: E402


FREEZE_PATH = ROOT / "FINAL_EVALUATION_FREEZE.json"
OUTPUT = ROOT / "reports/final_evaluation"
DATA = ROOT / "datasets/processed/insurance_claims/splits/holdout/final_test.csv"
MODEL = ROOT / "artifacts/selected_model/provisional_calibrated_model.joblib"
METADATA = ROOT / "artifacts/selected_model/provisional_calibrated_model.json"
PROTOCOL = ROOT / "FINAL_EVALUATION_PROTOCOL.md"
CONFIG = ROOT / "configs/preprocessing.yaml"
SCRIPT = Path(__file__).resolve()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_freeze() -> dict:
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    paths = {
        "model": MODEL,
        "metadata": METADATA,
        "protocol": PROTOCOL,
        "preprocessing_config": CONFIG,
        "evaluator": SCRIPT,
    }
    for key, path in paths.items():
        actual = sha256(path)
        if freeze.get("sha256", {}).get(key) != actual:
            raise RuntimeError(f"Frozen evaluation input changed: {key}")
    return freeze


def bootstrap_intervals(y: np.ndarray, p: np.ndarray, threshold: float, *, resamples: int = 2000) -> dict:
    rng = np.random.default_rng(42)
    requested = resamples
    metrics: dict[str, list[float]] = {
        "average_precision": [],
        "roc_auc": [],
        "brier_score": [],
        "log_loss": [],
        "precision_at_frozen_threshold": [],
        "recall_at_frozen_threshold": [],
        "flagged_workload_at_frozen_threshold": [],
    }
    attempts = 0
    max_attempts = requested * 20
    while len(metrics["roc_auc"]) < requested and attempts < max_attempts:
        attempts += 1
        indices = rng.integers(0, len(y), len(y))
        sampled_y, sampled_p = y[indices], p[indices]
        if np.unique(sampled_y).size != 2:
            continue
        predicted = sampled_p >= threshold
        values = {
            "average_precision": average_precision_score(sampled_y, sampled_p),
            "roc_auc": roc_auc_score(sampled_y, sampled_p),
            "brier_score": brier_score_loss(sampled_y, sampled_p),
            "log_loss": log_loss(sampled_y, sampled_p, labels=[0, 1]),
            "precision_at_frozen_threshold": precision_score(sampled_y, predicted, zero_division=0),
            "recall_at_frozen_threshold": recall_score(sampled_y, predicted, zero_division=0),
            "flagged_workload_at_frozen_threshold": float(predicted.mean()),
        }
        for name, value in values.items():
            metrics[name].append(float(value))
    if len(metrics["roc_auc"]) != requested:
            raise RuntimeError(f"Could not produce the protocol's {requested} two-class bootstrap samples")
    return {
        "method": "row bootstrap with replacement; percentile interval; NumPy seed 42",
        "requested_resamples": requested,
        "accepted_resamples": len(metrics["roc_auc"]),
        "attempted_resamples": attempts,
        "confidence_level": 0.95,
        "intervals": {
            name: [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]
            for name, values in metrics.items()
        },
    }


def main() -> None:
    freeze = verify_freeze()
    if not DATA.is_file():
        raise FileNotFoundError("Frozen final-test input is unavailable at the approved path")
    dataset_hash = sha256(DATA)
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    features = metadata["feature_schema"]["input_features"]
    threshold = float(metadata["selected_threshold"])
    if threshold != 0.0413937886823599:
        raise RuntimeError("Frozen threshold does not match the Step 8 artifact")

    frame = pd.read_csv(DATA)
    target_name = "FraudFound"
    required = [*features, target_name]
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError(f"Final-test schema is missing required columns: {missing}")
    labels_raw = frame[target_name]
    label_map = {"No": 0, "Yes": 1, 0: 0, 1: 1}
    labels = labels_raw.map(label_map)
    if labels.isna().any() or set(labels.astype(int).unique()) != {0, 1}:
        raise ValueError("Final-test target did not match the frozen No/Yes binary mapping")
    y = labels.to_numpy(dtype=int)
    x = frame.loc[:, features]

    estimator = load_model_artifact(MODEL)
    probabilities = extract_positive_class_probabilities(estimator, x, positive_class=1)
    calibration, bins = evaluate_calibrated_probabilities(
        y, probabilities, dummy_probability=409 / 6142, threshold=threshold, ece_bins=10
    )
    frozen_operating = evaluate_threshold(y, probabilities, threshold)
    default_operating = evaluate_threshold(y, probabilities, 0.5)
    bootstrap = bootstrap_intervals(y, probabilities, threshold)
    matrix = confusion_matrix(y, probabilities >= threshold, labels=[0, 1]).tolist()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(7, 6))
    false_positive, true_positive, _ = roc_curve(y, probabilities)
    axis.plot(false_positive, true_positive, label=f"Frozen model (AUC {calibration['roc_auc']:.3f})")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    axis.set(xlabel="False-positive rate", ylabel="True-positive rate", title="1996 final-test ROC")
    axis.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "final_test_roc.png", dpi=160)
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(y, probabilities)
    fig, axis = plt.subplots(figsize=(7, 6))
    axis.plot(recall, precision, label=f"Frozen model (AP {calibration['average_precision']:.3f})")
    axis.axhline(float(y.mean()), linestyle="--", color="gray", label="Holdout prevalence")
    axis.set(xlabel="Recall", ylabel="Precision", title="1996 final-test precision-recall")
    axis.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "final_test_precision_recall.png", dpi=160)
    plt.close(fig)

    nonempty = [item for item in bins if item["sample_count"]]
    fig, axis = plt.subplots(figsize=(7, 6))
    axis.plot([item["mean_predicted_probability"] for item in nonempty], [item["observed_positive_rate"] for item in nonempty], marker="o", label="Frozen model")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Ideal calibration")
    axis.set(xlabel="Mean predicted probability", ylabel="Observed positive rate", title="1996 final-test reliability (10 equal-width bins)")
    axis.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "final_test_reliability.png", dpi=160)
    plt.close(fig)

    result = {
        "protocol_version": freeze["protocol_version"],
        "evaluation_dataset": "chronological 1996 final-test holdout",
        "dataset_sha256": dataset_hash,
        "model_sha256": freeze["sha256"]["model"],
        "metadata_sha256": freeze["sha256"]["metadata"],
        "protocol_sha256": freeze["sha256"]["protocol"],
        "evaluator_sha256": freeze["sha256"]["evaluator"],
        "row_count": int(len(frame)),
        "positive_count": int(y.sum()),
        "positive_prevalence": float(y.mean()),
        "feature_count": len(features),
        "feature_names": features,
        "threshold": threshold,
        "probability_metrics": calibration,
        "fixed_threshold_metrics": frozen_operating,
        "threshold_0_5_metrics": default_operating,
        "confusion_matrix_labels": ["genuine_0", "fraud_positive_1"],
        "frozen_threshold_confusion_matrix": matrix,
        "reliability_bins": bins,
        "bootstrap": bootstrap,
        "warnings": [
            "Single retrospective holdout evaluation; no threshold/model tuning was performed.",
            "Historical dataset limitations and temporal/domain shift prevent modern-market generalization.",
            "The review threshold is not an automatic rejection rule or proof of fraud.",
        ],
    }
    (OUTPUT / "final_test_metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report = [
        "# 1996 final-test evaluation — one-shot frozen protocol",
        "",
        f"- Rows: {len(frame)}; positive labels: {int(y.sum())}; positive prevalence: {y.mean():.4%}.",
        f"- Frozen model: XGBoost + sigmoid; probability threshold: `{threshold:.16f}`.",
        f"- Dataset SHA-256: `{dataset_hash}`.",
        "- No model, preprocessing, calibration, or threshold changes were made after evaluation.",
        "",
        "## Probability quality and ranking",
        "",
        f"- Average precision: {calibration['average_precision']:.6f}.",
        f"- ROC AUC: {calibration['roc_auc']:.6f}.",
        f"- Brier score: {calibration['brier_score']:.6f}.",
        f"- Log loss: {calibration['log_loss']:.6f}.",
        f"- 10-bin ECE: {calibration['expected_calibration_error']:.6f}.",
        f"- Calibration intercept/slope: {calibration['calibration_intercept_slope']}.",
        "",
        "## Frozen-threshold operating metrics",
        "",
        f"- Precision: {frozen_operating['precision']:.6f}; recall: {frozen_operating['recall']:.6f}; F1: {frozen_operating['f1']:.6f}; F2: {frozen_operating['f2']:.6f}.",
        f"- Specificity: {frozen_operating['specificity']:.6f}; FPR: {frozen_operating['false_positive_rate']:.6f}; FNR: {frozen_operating['false_negative_rate']:.6f}.",
        f"- Flagged workload: {frozen_operating['claims_flagged']} ({frozen_operating['claims_flagged_percent']:.4f}%).",
        f"- Confusion matrix `[genuine, fraud]` rows/columns: `{matrix}`.",
        "",
        "## Bootstrap uncertainty",
        "",
        f"2,000 accepted row-bootstrap samples; seed 42. Intervals: `{json.dumps(bootstrap['intervals'], sort_keys=True)}`.",
        "",
        "## Fixed figures",
        "",
        "![ROC curve](final_test_roc.png)",
        "![Precision-recall curve](final_test_precision_recall.png)",
        "![Reliability diagram](final_test_reliability.png)",
        "",
        "## Limitations",
        "",
        "This is a single retrospective evaluation on a historical holdout. It does not establish modern-market performance, production readiness, or fraud. The threshold only defines a research review recommendation. Claims require human review; automatic rejection is prohibited.",
    ]
    (OUTPUT / "FINAL_TEST_EVALUATION_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"status": "completed", "row_count": len(frame), "positive_count": int(y.sum()), "output": str(OUTPUT.relative_to(ROOT))}, indent=2))


if __name__ == "__main__":
    main()
