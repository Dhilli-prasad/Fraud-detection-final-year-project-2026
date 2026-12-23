"""Reusable training-fold-only preprocessing for linear and tree algorithms."""

from __future__ import annotations

from typing import Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


_NUMERIC_SCALING = {
    "logistic_regression": True,
    "random_forest": False,
    "xgboost": False,
    "lightgbm": False,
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


def build_preprocessing_pipeline(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    algorithm: str,
) -> Pipeline:
    """Build a ColumnTransformer pipeline; learned steps fit when caller fits it."""
    if algorithm not in _NUMERIC_SCALING:
        raise ValueError(
            f"Unsupported algorithm {algorithm!r}; "
            f"choose one of {', '.join(_NUMERIC_SCALING)}."
        )
    numeric = list(numeric_features)
    categorical = list(categorical_features)
    features = numeric + categorical
    if not features:
        raise ValueError("At least one numeric or categorical feature is required.")
    if len(features) != len(set(features)):
        raise ValueError("A feature cannot appear in more than one feature group.")
    forbidden = sorted(set(features) & _FORBIDDEN_FEATURES)
    if forbidden:
        raise ValueError(f"Leakage-risk/identifier/target fields are forbidden: {forbidden}")

    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if _NUMERIC_SCALING[algorithm]:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="constant", fill_value="__MISSING__"),
            ),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    transformer = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(steps=[("preprocessor", transformer)])


def fit_preprocessor_on_training_data(
    preprocessor: Pipeline,
    training_features: pd.DataFrame,
    expected_features: Sequence[str],
) -> Pipeline:
    """Fit learned preprocessing steps on training features only."""
    expected = list(expected_features)
    actual = list(training_features.columns)
    if actual != expected:
        raise ValueError(
            "Training feature columns/order must match the configured primary feature set."
        )
    forbidden = sorted(set(actual) & _FORBIDDEN_FEATURES)
    if forbidden:
        raise ValueError(f"Training features contain forbidden fields: {forbidden}")
    return preprocessor.fit(training_features)


def build_algorithm_preprocessors(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
) -> dict[str, Pipeline]:
    """Create preprocessing-only pipelines for the planned algorithm families."""
    return {
        algorithm: build_preprocessing_pipeline(
            numeric_features, categorical_features, algorithm
        )
        for algorithm in _NUMERIC_SCALING
    }
