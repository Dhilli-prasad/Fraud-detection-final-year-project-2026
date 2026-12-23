"""Model-agnostic SHAP explanations of the frozen calibrated probability."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import shap

from src.models.model_evaluation import extract_positive_class_probabilities


class CalibratedProbabilityPredictor:
    """Expose the frozen estimator's FraudFound=1 probability to SHAP."""

    def __init__(
        self,
        model: Any,
        feature_names: Sequence[str],
        numeric_features: Sequence[str],
    ) -> None:
        self.model = model
        self.feature_names = list(feature_names)
        self.numeric_features = set(numeric_features)

    def to_frame(self, values: Any) -> pd.DataFrame:
        """Restore named columns and numeric dtypes after SHAP masking."""
        if isinstance(values, pd.DataFrame):
            missing = [name for name in self.feature_names if name not in values]
            extra = [name for name in values if name not in self.feature_names]
            if missing or extra:
                raise ValueError(
                    f"Explanation input schema mismatch; missing={missing}, extra={extra}."
                )
            frame = values.loc[:, self.feature_names].copy()
        else:
            array = np.asarray(values, dtype=object)
            if array.ndim == 1:
                array = array.reshape(1, -1)
            if array.ndim != 2 or array.shape[1] != len(self.feature_names):
                raise ValueError("Explanation input does not match the feature schema.")
            frame = pd.DataFrame(array, columns=self.feature_names)
        for feature in self.numeric_features:
            frame[feature] = pd.to_numeric(frame[feature], errors="raise")
        return frame

    def predict(self, values: Any) -> np.ndarray:
        """Return the class-1 probability without fitting or mutating the model."""
        frame = self.to_frame(values)
        return extract_positive_class_probabilities(
            self.model, frame, positive_class=1
        )

    def __call__(self, values: Any) -> np.ndarray:
        return self.predict(values)


class MixedTypeIndependentMasker(shap.maskers.Masker):
    """Replace masked fields with original background values, including categories."""

    def __init__(
        self,
        background: pd.DataFrame,
        feature_names: Sequence[str],
    ) -> None:
        if list(background.columns) != list(feature_names):
            raise ValueError("Background columns must match the approved schema.")
        if background.empty:
            raise ValueError("The explanation background cannot be empty.")
        self.data = background.to_numpy(dtype=object)
        self.shape = self.data.shape
        self.clustering = None
        self.feature_names = list(feature_names)
        self.supports_delta_masking = False

    def invariants(self, row: Any) -> np.ndarray:
        """Use equality rather than numeric distance for categorical values."""
        return np.equal(self.data, np.asarray(row, dtype=object)[None, :])

    def __call__(self, mask: Any, row: Any) -> tuple[np.ndarray]:
        """Preserve each field's original type and category when masking."""
        boolean_mask = self._standardize_mask(mask, row)
        if np.issubdtype(np.asarray(boolean_mask).dtype, np.integer):
            raise ValueError("Delta masking is not supported for mixed-type data.")
        boolean_mask = np.asarray(boolean_mask, dtype=bool)
        values = np.asarray(row, dtype=object)
        if values.shape != (len(self.feature_names),):
            raise ValueError("Masked row does not match the approved feature schema.")
        masked = self.data.copy()
        masked[:, boolean_mask] = values[boolean_mask]
        return (masked,)


def build_calibrated_explainer(
    predictor: CalibratedProbabilityPredictor,
    background: pd.DataFrame,
    seed: int,
) -> shap.PermutationExplainer:
    """Build a reproducible permutation explainer with a mixed-type masker."""
    masker = MixedTypeIndependentMasker(background, predictor.feature_names)
    return shap.PermutationExplainer(
        predictor,
        masker,
        feature_names=predictor.feature_names,
        seed=seed,
    )


def explain_calibrated_probability(
    explainer: shap.PermutationExplainer,
    features: pd.DataFrame,
    permutation_repeats: int = 2,
    batch_size: int = 200,
) -> shap.Explanation:
    """Explain calibrated class-1 probabilities with explicit permutation budget."""
    if permutation_repeats < 1:
        raise ValueError("At least one permutation repeat is required.")
    maximum_evaluations = (2 * features.shape[1] + 1) * permutation_repeats
    return explainer(
        features,
        max_evals=maximum_evaluations,
        batch_size=batch_size,
        silent=True,
    )
