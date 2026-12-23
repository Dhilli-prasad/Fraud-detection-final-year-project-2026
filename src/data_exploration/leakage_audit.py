"""Heuristic, review-only audit for possible tabular data leakage."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


_SUSPECT_TERMS: dict[str, tuple[str, ...]] = {
    "post_investigation_information": (
        "investigat",
        "specialinvestigation",
        "siu",
        "fraudinvestigation",
        "investigatorfinding",
    ),
    "claim_settlement_information": (
        "settle",
        "settlement",
        "paidamount",
        "payout",
        "recoveryamount",
        "indemnitypaid",
        "finalpayment",
    ),
    "fraud_outcome_or_target_derived": (
        "fraudfound",
        "fraudreported",
        "fraudoutcome",
        "frauddecision",
        "fraudlabel",
        "finaldecision",
        "claimoutcome",
    ),
    "future_information": (
        "claimclosed",
        "closuredate",
        "finalized",
        "repairinvoice",
        "postclaim",
        "afterinvestigation",
        "adjudication",
    ),
    "claim_process_timing_unclear": (
        "fault",
        "policereportfiled",
        "witnesspresent",
        "numberofsupplements",
        "numberofsuppliments",
        "addresschangeclaim",
    ),
}

_IDENTIFIER_TERMS = (
    "claimid",
    "claimnumber",
    "policynumber",
    "policyid",
    "customerid",
    "insuredid",
    "vehicleid",
    "repnumber",
    "representativenumber",
    "adjusterid",
    "agentid",
    "vin",
    "registration",
    "licenseplate",
    "email",
    "phone",
    "name",
)


def _normalized_name(name: Any) -> str:
    """Normalize a column name for conservative keyword matching."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def audit_dataframe(
    frame: pd.DataFrame,
    target_column: str,
    availability: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Flag suspicious fields and duplicates without dropping or changing data.

    ``availability`` may map column names to ``available``, ``unavailable`` or
    ``unknown`` at the claim-assessment time. Keyword matches remain suspects;
    only a human with source/process evidence can confirm leakage.
    """
    if target_column not in frame.columns:
        raise ValueError(f"Target column {target_column!r} is missing.")

    availability_map = availability or {}
    findings: list[dict[str, str]] = []
    for column in frame.columns:
        if column == target_column:
            continue
        normalized = _normalized_name(column)
        matched_categories = [
            category
            for category, terms in _SUSPECT_TERMS.items()
            if any(term in normalized for term in terms)
        ]
        if "fraud" in normalized and "fraud_outcome_or_target_derived" not in matched_categories:
            matched_categories.append("fraud_outcome_or_target_derived")
        if any(
            term in normalized
            for term in _IDENTIFIER_TERMS
            if term != "vin"
        ) or normalized == "vin" or normalized.endswith("vin") or (
            "address" in normalized and "addresschange" not in normalized
        ):
            matched_categories.append("identifier_or_memorization_risk")
        if not matched_categories:
            continue
        findings.append(
            {
                "column": str(column),
                "categories": ", ".join(sorted(set(matched_categories))),
                "unique_values": int(frame[column].nunique(dropna=False)),
                "unique_fraction": (
                    float(frame[column].nunique(dropna=False) / len(frame))
                    if len(frame)
                    else None
                ),
                "assessment_time_availability": availability_map.get(
                    str(column), "unknown"
                ),
                "status": "suspected - review required",
                "reason": (
                    "Column-name heuristics are not proof. Verify how and when "
                    "the value is created and available in the intended workflow."
                ),
            }
        )

    return {
        "target_column": target_column,
        "row_count": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "suspected_leakage_features": findings,
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_note": (
            "Exact duplicate rows are reported as a quality/split-contamination "
            "risk, not automatically classified as target leakage."
        ),
        "confirmed_leakage": [],
        "confirmation_note": (
            "No feature is confirmed as leakage by this name-only audit. "
            "Confirm using data lineage and claim-time availability evidence."
        ),
        "feature_removal_performed": False,
    }


def main() -> None:
    """Run a CSV leakage audit and write its JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument(
        "--output",
        type=Path,
        help="Output JSON path (default: reports/dataset_audit/<csv>_leakage.json)",
    )
    args = parser.parse_args()

    csv_path = args.csv_path.expanduser()
    if not csv_path.is_file():
        parser.error(f"CSV file not found: {csv_path}")
    try:
        frame = pd.read_csv(csv_path, low_memory=False)
        report = audit_dataframe(frame, args.target)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        parser.error(str(error))

    output = args.output or (
        Path(__file__).resolve().parents[2]
        / "reports"
        / "dataset_audit"
        / f"{csv_path.stem}_leakage.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Leakage audit saved: {output}")
    print(
        f"Suspected fields: {len(report['suspected_leakage_features'])}; "
        f"exact duplicate rows: {report['exact_duplicate_rows']}"
    )


if __name__ == "__main__":
    main()
