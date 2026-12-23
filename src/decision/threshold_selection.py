"""Selection-subset threshold sweeps and predeclared operating strategies."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.decision.decision_metrics import evaluate_threshold


def build_threshold_grid(
    labels: Any,
    probabilities: Any,
    grid_points: int = 2001,
) -> np.ndarray:
    """Combine a fine [0, 1] grid with exact score and PR-curve thresholds."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if (
        y.ndim != 1
        or p.ndim != 1
        or len(p) == 0
        or len(y) != len(p)
        or not np.isfinite(p).all()
    ):
        raise ValueError("Labels and probabilities must be aligned finite vectors.")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Threshold labels must contain both binary classes.")
    if ((p < 0.0) | (p > 1.0)).any() or grid_points < 2:
        raise ValueError("Probabilities must be in [0, 1] and grid_points at least 2.")
    _, _, pr_thresholds = precision_recall_curve(y, p)
    uniform = np.linspace(0.0, 1.0, grid_points)
    return np.unique(np.concatenate(([0.0, 0.5, 1.0], p, pr_thresholds, uniform)))


def threshold_analysis(
    labels: Any,
    probabilities: Any,
    grid_points: int = 2001,
    recall_target: float = 0.70,
    precision_target: float = 0.20,
    investigation_budget: float = 0.10,
    false_positive_cost: float = 1.0,
    false_negative_cost_ratios: tuple[float, ...] = (1.0, 5.0, 10.0, 20.0),
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Compare predeclared F-score, balance, recall, precision, and budget rules."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) == 0 or len(y) != len(p):
        raise ValueError("Labels and probabilities must be equal, non-empty vectors.")
    if set(np.unique(y)) != {0, 1} or not np.isfinite(p).all():
        raise ValueError("Require binary labels and finite probabilities.")
    if not 0.0 < recall_target <= 1.0:
        raise ValueError("recall_target must be in (0, 1].")
    if not 0.0 < precision_target <= 1.0:
        raise ValueError("precision_target must be in (0, 1].")
    if not 0.0 < investigation_budget <= 1.0:
        raise ValueError("investigation_budget must be in (0, 1].")

    thresholds = build_threshold_grid(y, p, grid_points)
    rows = [evaluate_threshold(y, p, float(threshold)) for threshold in thresholds]
    grid = pd.DataFrame(rows).sort_values("threshold", kind="stable").reset_index(drop=True)

    def best(metric: str) -> dict[str, Any]:
        return grid.sort_values(
            [metric, "threshold"], ascending=[False, False], kind="stable"
        ).iloc[0].to_dict()

    def constrained(
        mask: pd.Series,
        primary: str,
        secondary: str,
    ) -> dict[str, Any] | None:
        candidates = grid.loc[mask].copy()
        if candidates.empty:
            return None
        return candidates.sort_values(
            [primary, secondary, "threshold"],
            ascending=[False, False, False],
            kind="stable",
        ).iloc[0].to_dict()

    budget_rows = grid.assign(
        distance=(grid["claims_flagged"] / len(y) - investigation_budget).abs()
    ).sort_values(
        ["distance", "threshold"], ascending=[True, False], kind="stable"
    )
    budget_strategy = budget_rows.iloc[0].to_dict()
    budget_strategy["target_investigation_fraction"] = float(investigation_budget)
    budget_strategy["achieved_investigation_fraction"] = float(
        budget_strategy["claims_flagged"] / len(y)
    )
    budget_strategy["absolute_gap_percentage_points"] = float(
        100.0 * budget_strategy["distance"]
    )
    strategies: dict[str, Any] = {
        "A_default_0_5": evaluate_threshold(y, p, 0.5),
        "B_maximize_f1": best("f1"),
        "C_maximize_f2": best("f2"),
        "D_maximize_balanced_accuracy": best("balanced_accuracy"),
        "E_recall_at_least_70_percent": constrained(
            grid["recall"] >= recall_target, "precision", "balanced_accuracy"
        ),
        "F_precision_at_least_20_percent": constrained(
            grid["precision"] >= precision_target, "recall", "balanced_accuracy"
        ),
        "G_nearest_10_percent_investigation_budget": budget_strategy,
    }
    if strategies["E_recall_at_least_70_percent"] is None:
        strategies["E_recall_at_least_70_percent"] = {
            "feasible": False,
            "reason": f"No selection threshold achieved recall >= {recall_target:.0%}.",
        }
    if strategies["F_precision_at_least_20_percent"] is None:
        strategies["F_precision_at_least_20_percent"] = {
            "feasible": False,
            "reason": (
                f"No selection threshold achieved precision >= {precision_target:.0%}."
            ),
        }

    cost_rows: list[dict[str, Any]] = []
    if false_positive_cost <= 0 or any(cost <= 0 for cost in false_negative_cost_ratios):
        raise ValueError("Hypothetical cost weights must be positive.")
    for fn_cost in false_negative_cost_ratios:
        costs = grid.assign(
            false_positive_cost=false_positive_cost,
            false_negative_cost=fn_cost,
            total_cost=(
                false_positive_cost * grid["false_positives"]
                + fn_cost * grid["false_negatives"]
            ),
        )
        selected = costs.sort_values(
            ["total_cost", "threshold"], ascending=[True, False], kind="stable"
        ).iloc[0]
        cost_rows.append(
            {
                "false_positive_to_false_negative_cost_ratio": (
                    f"{false_positive_cost:g}:{fn_cost:g}"
                ),
                "threshold": float(selected["threshold"]),
                "false_positive_count": int(selected["false_positives"]),
                "false_negative_count": int(selected["false_negatives"]),
                "relative_total_cost_units": int(selected["total_cost"]),
                "workload_percent": float(selected["claims_flagged_percent"]),
            }
        )
    return grid, strategies, pd.DataFrame(cost_rows)

