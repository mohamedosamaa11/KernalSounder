"""
KernalSounder — Arabic (Egyptian / MSA) text normalization for NLU.

Whisper transcripts are normalized once so phrase tables and verb rules can
match a single canonical form. No ML, no extra dependencies.
"""

from __future__ import annotations

import re
import unicodedata

# Tatweel / kashida
_TATWEEL = "\u0640"

# Harakat and Quranic annotation marks commonly seen in ASR output
_DIACRITICS = re.compile(
    "[\u064B-\u0652\u0670\u06D6-\u06ED]"
)

_ALEF_FORMS = str.maketrans({
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
})

_YA_TA_MAP = str.maketrans({
    "ى": "ي",
    "ة": "ه",
})

_ARABIC_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

_AR_PUNCT = re.compile(r"[،؛؟٫۔]")
_MULTI_SPACE = re.compile(r"\s+")


def normalize_arabic(text: str) -> str:
    """Canonicalize Arabic script for matching; leave Latin text alone."""
    if not text:
        return ""
    out = text.replace(_TATWEEL, "")
    out = _DIACRITICS.sub("", out)
    out = out.translate(_ALEF_FORMS)
    out = out.translate(_YA_TA_MAP)
    out = out.translate(_ARABIC_INDIC_DIGITS)
    out = _AR_PUNCT.sub(" ", out)
    out = _MULTI_SPACE.sub(" ", out).strip()
    return out


def has_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text or ""))


def collapse_compat(text: str) -> str:
    """Optional NFKC pass for odd presentation forms (kept separate from matching)."""
    return unicodedata.normalize("NFKC", text or "")
