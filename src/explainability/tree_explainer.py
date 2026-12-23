"""TreeSHAP diagnostics for the frozen XGBoost model's raw log-odds output."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from scipy import sparse


def extract_fitted_xgboost(model: Any) -> tuple[Any, Any, Any]:
    """Return the frozen base pipeline, fitted preprocessing, and XGBoost model."""
    calibrated = getattr(model, "calibrated_classifiers_", None)
    if not calibrated or len(calibrated) != 1:
        raise ValueError("Expected one frozen calibrated classifier.")
    frozen = calibrated[0].estimator
    base_pipeline = getattr(frozen, "estimator", frozen)
    if not hasattr(base_pipeline, "named_steps"):
        raise TypeError("The selected calibrated artifact has no fitted base pipeline.")
    preprocessing = base_pipeline.named_steps["preprocessing"]
    classifier = base_pipeline.named_steps["classifier"]
    class_labels = np.asarray(getattr(classifier, "classes_", []))
    if not np.array_equal(class_labels, np.array([0, 1])):
        raise ValueError(f"Expected classifier classes [0, 1], got {class_labels}.")
    if not hasattr(classifier, "get_booster"):
        raise TypeError("The frozen base classifier is not a supported XGBoost model.")
    return base_pipeline, preprocessing, classifier


def transform_for_tree(
    preprocessing: Any,
    features: pd.DataFrame,
) -> tuple[Any, list[str]]:
    """Apply the already-fitted transformer and retain its encoded feature names."""
    matrix = preprocessing.transform(features)
    transformer = preprocessing.named_steps["preprocessor"]
    names = list(transformer.get_feature_names_out())
    if matrix.shape[1] != len(names):
        raise ValueError("Transformed matrix and fitted feature names do not align.")
    return matrix, names


def _dense_with_sparse_missing_semantics(matrix: Any) -> np.ndarray:
    """Make sparse implicit zeros explicit as NaN for TreeSHAP's dense XGBoost path."""
    if sparse.issparse(matrix):
        dense = matrix.toarray().astype(float, copy=False)
        dense[dense == 0.0] = np.nan
        return dense
    return np.asarray(matrix, dtype=float)


def build_tree_explainer(
    classifier: Any,
    transformed_background: Any,
    transformed_feature_names: list[str],
) -> shap.TreeExplainer:
    """Build interventional TreeSHAP in the model's uncalibrated raw-margin space."""
    dense_background = _dense_with_sparse_missing_semantics(transformed_background)
    return shap.TreeExplainer(
        classifier,
        data=dense_background,
        model_output="raw",
        feature_perturbation="interventional",
        feature_names=transformed_feature_names,
    )


def explain_raw_margin(
    explainer: shap.TreeExplainer,
    classifier: Any,
    preprocessing: Any,
    features: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Return TreeSHAP values, reference margins, model margins, and feature names."""
    transformed, names = transform_for_tree(preprocessing, features)
    tree_shap_features = _dense_with_sparse_missing_semantics(transformed)
    explanation = explainer(tree_shap_features, check_additivity=False)
    values = np.asarray(explanation.values, dtype=float)
    bases = np.asarray(explanation.base_values, dtype=float)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    if values.shape != (len(features), len(names)):
        raise ValueError("TreeSHAP output shape differs from transformed features.")
    if bases.ndim == 0:
        bases = np.full(len(features), float(bases))
    if bases.shape != (len(features),):
        raise ValueError("TreeSHAP base values have an unexpected shape.")
    margins = np.asarray(
        classifier.predict(transformed, output_margin=True), dtype=float
    ).reshape(-1)
    return values, bases, margins, names
