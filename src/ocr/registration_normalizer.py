"""Conservative registration text normalization and ambiguity candidates."""

from __future__ import annotations

from typing import Any

OCR_CONFUSIONS: dict[str, tuple[str, ...]] = {
    "O": ("0",),
    "0": ("O",),
    "I": ("1",),
    "1": ("I",),
    "B": ("8",),
    "8": ("B",),
    "S": ("5",),
    "5": ("S",),
    "Z": ("2",),
    "2": ("Z",),
}


def normalize_registration(raw_text: str, *, max_alternatives: int = 12) -> dict[str, Any]:
    """Uppercase and remove only whitespace/hyphen formatting; never auto-correct."""
    if not isinstance(raw_text, str):
        raise TypeError("raw_text must be a string")
    if max_alternatives < 0:
        raise ValueError("max_alternatives must be non-negative")
    normalized = "".join(character for character in raw_text.upper() if not character.isspace() and character != "-")
    alternatives: list[dict[str, Any]] = []
    seen = {normalized}
    for index, character in enumerate(normalized):
        for replacement in OCR_CONFUSIONS.get(character, ()):
            candidate = normalized[:index] + replacement + normalized[index + 1 :]
            if candidate in seen:
                continue
            seen.add(candidate)
            alternatives.append(
                {"value": candidate, "changed_index": index, "from": character, "to": replacement}
            )
            if len(alternatives) >= max_alternatives:
                break
        if len(alternatives) >= max_alternatives:
            break
    return {
        "raw_text": raw_text,
        "normalized": normalized,
        "ambiguous_characters_present": any(character in OCR_CONFUSIONS for character in normalized),
        "alternatives": alternatives,
        "automatic_correction_applied": False,
    }
