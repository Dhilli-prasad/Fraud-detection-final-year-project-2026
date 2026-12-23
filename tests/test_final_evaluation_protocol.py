from __future__ import annotations

import numpy as np

from scripts.run_final_evaluation import bootstrap_intervals


def test_final_holdout_bootstrap_is_seeded_and_aggregate_only():
    labels = np.array([0, 0, 1, 0, 1, 0, 1, 0], dtype=int)
    probabilities = np.array([0.02, 0.03, 0.7, 0.04, 0.4, 0.01, 0.9, 0.08])
    first = bootstrap_intervals(labels, probabilities, 0.0413937886823599, resamples=50)
    second = bootstrap_intervals(labels, probabilities, 0.0413937886823599, resamples=50)
    assert first == second
    assert first["accepted_resamples"] == 50
    assert "average_precision" in first["intervals"]
    assert "claim_id" not in str(first).casefold()
