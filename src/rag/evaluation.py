"""Retrieval metrics requiring manually verified relevant source IDs."""

from __future__ import annotations

from typing import Iterable


def retrieval_metrics(rows: Iterable[tuple[list[str], set[str]]], *, k: int = 5) -> dict[str, float | int]:
    examples = list(rows)
    if not examples or k < 1 or any(not relevant for _, relevant in examples):
        raise ValueError("Provide labeled retrieval examples and positive k")
    recall, reciprocal_rank = [], []
    for retrieved, relevant in examples:
        top = retrieved[:k]
        hits = [index for index, source_id in enumerate(top, 1) if source_id in relevant]
        recall.append(float(bool(hits)))
        reciprocal_rank.append(1 / hits[0] if hits else 0.0)
    return {f"recall_at_{k}": sum(recall) / len(recall), "mrr": sum(reciprocal_rank) / len(reciprocal_rank), "query_count": len(examples)}
