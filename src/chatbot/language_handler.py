"""Conservative script/language handling for English, Telugu, and mixed input."""

from __future__ import annotations

import re


TELUGU = re.compile(r"[\u0c00-\u0c7f]")
ROMAN_TELUGU = re.compile(r"\b(naku|naaku|ela|cheppandi|emi|enti|avuthundi|avtundi|cheyali|kavali|undhi|undi)\b", re.I)
ENGLISH = re.compile(r"[A-Za-z]")


def detect_language(text: str, preference: str | None = None) -> str:
    if preference in {"en", "te", "te-en", "romanized-te"}:
        return preference
    has_telugu, has_latin = bool(TELUGU.search(text)), bool(ENGLISH.search(text))
    if has_telugu and has_latin:
        return "te-en"
    if has_telugu:
        return "te"
    if ROMAN_TELUGU.search(text):
        return "romanized-te"
    return "en"
