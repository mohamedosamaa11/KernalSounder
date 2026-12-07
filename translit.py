"""
KernalSounder — English words written in Arabic letters.

Egyptian speakers say English names ("Spotify", "price", "demo sales"), and an
Arabic recognizer writes them in Arabic script ("سبوتيفاي", "برايس", "ديمو سيلز").
to_latin() gives a rough Latin spelling and sound_key() a consonant skeleton
that ignores vowels and the letters Arabic cannot tell apart (p/b, v/f, c/k/q),
so the two spellings can be matched.
"""

from __future__ import annotations

import re

_MAP = {
    "ا": "a", "أ": "a", "إ": "e", "آ": "a", "ب": "b", "ت": "t", "ث": "th", "ج": "g", "ح": "h",
    "خ": "kh", "د": "d", "ذ": "z", "ر": "r", "ز": "z", "س": "s", "ش": "sh", "ص": "s", "ض": "d",
    "ط": "t", "ظ": "z", "ع": "a", "غ": "gh", "ف": "f", "ق": "k", "ك": "k", "ل": "l", "م": "m",
    "ن": "n", "ه": "h", "ة": "a", "و": "o", "ي": "i", "ى": "a", "ء": "", "ئ": "e", "ؤ": "o",
    "پ": "p", "ڤ": "v", "گ": "g",
}
_ARABIC = re.compile("[؀-ۿ]")


def has_arabic(text: str) -> bool:
    return bool(_ARABIC.search(text or ""))


def to_latin(text: str) -> str:
    out = []
    for ch in (text or "").lower():
        out.append(_MAP.get(ch, ch))
    latin = "".join(out)
    latin = re.sub(r"^al(?=\w{3,})", "", latin)
    return re.sub(r"\s+", " ", latin).strip()


def sound_key(text: str) -> str:
    """Consonant skeleton: 'spotify' and 'سبوتيفاي' both become 'sbtf'."""
    t = to_latin(text) if has_arabic(text) else (text or "").lower()
    t = re.sub(r"[^a-z]", "", t)
    if not t:
        return ""
    t = (t.replace("ph", "f").replace("ck", "k").replace("sh", "s").replace("th", "t")
         .replace("kh", "k").replace("gh", "g").replace("ch", "k").replace("wh", "w"))
    t = re.sub(r"c(?=[eiy])", "s", t).replace("x", "ks")
    t = t.translate(str.maketrans("pvcqjw", "bfkkgo"))
    head = "a" if t[0] in "aeiou" else t[0]
    rest = re.sub(r"[aeiouy]", "", t[1:])
    return head + re.sub(r"(.)\1+", r"\1", rest)
