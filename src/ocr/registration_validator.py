"""Format-only validation for selected Indian registration mark patterns."""

from __future__ import annotations

import re
from typing import Any

STANDARD_STATE_CODES = frozenset(
    "AN AP AR AS BR CG CH DD DL DN GA GJ HR HP JK JH KA KL LA LD MP MH MN ML MZ NL OD OR PB PY RJ SK TN TS TR UP UK UA WB".split()
)
BH_LETTERS = "A-HJ-NP-Z"
STANDARD_PATTERN = re.compile(r"^(?P<state>[A-Z]{2})(?P<district>\d{1,2})(?P<series>[A-Z]{1,3})(?P<number>\d{1,4})$")
BH_PATTERN = re.compile(r"^(?P<year>\d{2})BH(?P<number>\d{4})(?P<series>[" + BH_LETTERS + r"]{1,2})$")


def validate_indian_registration(
    value: str,
    *,
    state_codes: frozenset[str] = STANDARD_STATE_CODES,
) -> dict[str, Any]:
    """Check syntax only; this never verifies issuance or ownership with an RTO."""
    normalized = "".join(character for character in value.upper() if not character.isspace() and character != "-")
    if not normalized:
        return {"status": "unsupported_format", "format": None, "normalized": normalized, "reason": "Registration text is empty."}
    bh_match = BH_PATTERN.fullmatch(normalized)
    if bh_match and bh_match.group("number") != "0000":
        return {
            "status": "supported_format",
            "format": "bharat_series",
            "normalized": normalized,
            "components": bh_match.groupdict(),
            "reason": "Syntax matches the selected Bharat series pattern; issuance is not verified.",
        }
    standard_match = STANDARD_PATTERN.fullmatch(normalized)
    if standard_match:
        parts = standard_match.groupdict()
        if parts["state"] in state_codes:
            return {
                "status": "supported_format",
                "format": "standard_state_series",
                "normalized": normalized,
                "components": parts,
                "reason": "Syntax matches the selected standard state series pattern; issuance is not verified.",
            }
    return {
        "status": "unsupported_format",
        "format": None,
        "normalized": normalized,
        "reason": "The text does not match a configured standard or Bharat series pattern.",
    }
