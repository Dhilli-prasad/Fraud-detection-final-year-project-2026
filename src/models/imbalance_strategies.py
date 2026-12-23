"""Training-only class weighting and mixed-type resampling pipelines."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


_ALGORITHMS = {
    "logistic_regression",
    "random_forest",
    "xgboost",
    "lightgbm",
}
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


def _class_counts(labels: Any) -> dict[int, int]:
    values = np.asarray(labels)
    if values.ndim != 1 or not len(values):
        raise ValueError("Class labels must be a non-empty one-dimensional array.")
    observed = set(np.unique(values).tolist())
    if observed != {0, 1}:
        raise ValueError(f"Expected binary labels 0 and 1; received {observed}.")
    return {
        0: int(np.count_nonzero(values == 0)),
        1: int(np.count_nonzero(values == 1)),
    }


def training_class_weights(training_labels: Any) -> dict[str, Any]:
    """Calculate all class-balancing values from training labels only."""
    counts = _class_counts(training_labels)
    total = sum(counts.values())
    balanced = {
        label: total / (2.0 * count) for label, count in counts.items()
    }
    return {
        "training_class_counts": {str(key): value for key, value in counts.items()},
        "balanced_class_weights": {
            str(key): value for key, value in balanced.items()
        },
        "positive_to_negative_weight_ratio": counts[0] / counts[1],
    }


def build_weighted_estimator(
    baseline_estimator: Any,
    algorithm: str,
    training_labels: Any,
) -> tuple[Any, dict[str, Any]]:
    """Clone a baseline estimator and apply one training-derived weight method."""
    if algorithm not in _ALGORITHMS:
        raise ValueError(f"Unsupported weighted algorithm: {algorithm!r}.")
    weight_details = training_class_weights(training_labels)
    estimator = clone(baseline_estimator)
    positive_weight = float(weight_details["positive_to_negative_weight_ratio"])

    if algorithm in {"logistic_regression", "random_forest"}:
        estimator.set_params(class_weight="balanced")
        weighting = {
            "parameter": "class_weight",
            "configured_value": "balanced",
            "effective_class_weights": weight_details["balanced_class_weights"],
        }
    elif algorithm == "xgboost":
        estimator.set_params(scale_pos_weight=positive_weight)
        weighting = {
            "parameter": "scale_pos_weight",
            "configured_value": positive_weight,
        }
    else:
        parameters = estimator.get_params(deep=False)
        if parameters.get("class_weight") is not None or parameters.get(
            "is_unbalance", False
        ):
            raise ValueError(
                "LightGBM class_weight and is_unbalance must be disabled when "
                "scale_pos_weight is used."
            )
        estimator.set_params(scale_pos_weight=positive_weight)
        weighting = {
            "parameter": "scale_pos_weight",
            "configured_value": positive_weight,
            "class_weight": None,
            "is_unbalance": False,
        }

    return estimator, {
        **weight_details,
        "weighting": weighting,
    }


def _counts_as_strings(labels: Any) -> dict[str, int]:
    return {str(key): value for key, value in _class_counts(labels).items()}


class ValidatedSMOTENC(SMOTENC):
    """SMOTENC sampler that verifies categorical outputs remain valid codes."""

    def fit_resample(self, X: Any, y: Any, **params: Any) -> tuple[Any, Any]:
        self.fit_resample_calls_ = getattr(self, "fit_resample_calls_", 0) + 1
        original = np.asarray(X)
        original_counts = _counts_as_strings(y)
        resampled_X, resampled_y = super().fit_resample(X, y, **params)
        sampled = np.asarray(resampled_X)

        categorical_features = list(self.categorical_features)
        for column in categorical_features:
            allowed = set(np.unique(original[:, column]).tolist())
            observed = set(np.unique(sampled[:, column]).tolist())
            if not observed.issubset(allowed):
                raise ValueError(
                    "SMOTENC produced a categorical value not present in the "
                    f"training data for encoded column {column}."
                )

        self.original_class_counts_ = original_counts
        self.resampled_class_counts_ = _counts_as_strings(resampled_y)
        self.categorical_values_validated_ = True
        self.synthetic_sample_count_ = len(resampled_y) - len(y)
        return resampled_X, resampled_y


class TrackedRandomUnderSampler(RandomUnderSampler):
    """RandomUnderSampler that records the actual post-sampling class counts."""

    def fit_resample(self, X: Any, y: Any, **params: Any) -> tuple[Any, Any]:
        self.fit_resample_calls_ = getattr(self, "fit_resample_calls_", 0) + 1
        self.original_class_counts_ = _counts_as_strings(y)
        resampled_X, resampled_y = super().fit_resample(X, y, **params)
        self.resampled_class_counts_ = _counts_as_strings(resampled_y)
        self.removed_sample_count_ = len(y) - len(resampled_y)
        return resampled_X, resampled_y


def _validate_feature_groups(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    algorithm: str,
) -> tuple[list[str], list[str]]:
    if algorithm not in _ALGORITHMS:
        raise ValueError(f"Unsupported algorithm: {algorithm!r}.")
    numeric = list(numeric_features)
    categorical = list(categorical_features)
    features = numeric + categorical
    if not features or len(features) != len(set(features)):
        raise ValueError("Feature groups must be non-empty and contain no duplicates.")
    forbidden = sorted(set(features) & _FORBIDDEN_FEATURES)
    if forbidden:
        raise ValueError(f"Forbidden target/leakage/identifier features: {forbidden}")
    return numeric, categorical


def build_sampling_pipeline(
    estimator: Any,
    algorithm: str,
    strategy: str,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    sampling_ratio: float,
    random_seed: int,
    smotenc_k_neighbors: int = 5,
) -> ImbalancedPipeline:
    """Build train-fold-only preprocessing, resampling, encoding, and estimator."""
    numeric, categorical = _validate_feature_groups(
        numeric_features, categorical_features, algorithm
    )
    if strategy not in {"smotenc", "random_undersampling"}:
        raise ValueError(f"Unsupported sampling strategy: {strategy!r}.")
    if sampling_ratio != 0.5:
        raise ValueError("The predeclared sampling ratio must remain 0.5.")
    if strategy == "smotenc" and smotenc_k_neighbors < 1:
        raise ValueError("SMOTENC k_neighbors must be a positive integer.")

    estimator_params = estimator.get_params(deep=False)
    prohibited_weights = {
        key: estimator_params.get(key)
        for key in ("class_weight", "scale_pos_weight", "is_unbalance")
        if estimator_params.get(key) not in (None, False, 1)
    }
    if prohibited_weights:
        raise ValueError(
            "Sampling variants must not also use class weighting: "
            f"{prohibited_weights}"
        )

    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if strategy == "smotenc":
        numeric_steps.append(("scaler", StandardScaler()))
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            (
                "ordinal",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    dtype=np.float64,
                ),
            ),
        ]
    )
    pre_sampler = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(steps=numeric_steps), numeric),
            ("categorical", categorical_pipeline, categorical),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )

    numeric_indices = list(range(len(numeric)))
    categorical_indices = list(
        range(len(numeric), len(numeric) + len(categorical))
    )
    final_numeric_transformer: Any = "passthrough"
    if strategy == "random_undersampling" and algorithm == "logistic_regression":
        final_numeric_transformer = StandardScaler()
    post_sampler = ColumnTransformer(
        transformers=[
            ("numeric", final_numeric_transformer, numeric_indices),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_indices,
            ),
        ],
        remainder="drop",
    )

    if strategy == "smotenc":
        sampler: Any = ValidatedSMOTENC(
            categorical_features=categorical_indices,
            sampling_strategy=sampling_ratio,
            random_state=random_seed,
            k_neighbors=smotenc_k_neighbors,
        )
    else:
        sampler = TrackedRandomUnderSampler(
            sampling_strategy=sampling_ratio,
            random_state=random_seed,
        )

    return ImbalancedPipeline(
        steps=[
            ("pre_sampler", pre_sampler),
            ("sampler", sampler),
            ("post_sampler", post_sampler),
            ("classifier", estimator),
        ]
    )


def fitted_sampling_summary(pipeline: ImbalancedPipeline) -> dict[str, Any]:
    """Read actual fitted sampler counts without resampling any data again."""
    sampler = pipeline.named_steps["sampler"]
    if not hasattr(sampler, "resampled_class_counts_"):
        raise ValueError("The sampling pipeline has not completed fit_resample().")
    summary = {
        "original_class_counts": sampler.original_class_counts_,
        "resampled_class_counts": sampler.resampled_class_counts_,
        "fit_resample_calls": sampler.fit_resample_calls_,
    }
    if isinstance(sampler, ValidatedSMOTENC):
        summary.update(
            {
                "categorical_values_validated": sampler.categorical_values_validated_,
                "synthetic_sample_count": sampler.synthetic_sample_count_,
            }
        )
    else:
        summary["removed_sample_count"] = sampler.removed_sample_count_
    return summary
