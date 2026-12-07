"""
KernalSounder — date and time questions, answered locally (no network, no model).

    "what day is today"            "النهارده ايه"
    "what time is it"              "الساعه كام"
    "how many days until Dec 25"   "فاضل كام يوم على 25 ديسمبر"
    "what day is new year"         "راس السنه يوم ايه"
    "what's the date in 10 days"   "التاريخ بعد 10 ايام"
    "how many days since March 3"  "عدى كام يوم من 3 مارس"

parse() turns a question into slots; answer() computes the reply. Both are pure
functions of (text, now), so they are cheap and easy to test.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Dict, Optional, Tuple

_EN_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4,
    "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9, "october": 10, "oct": 10, "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}
_AR_MONTHS = {
    "يناير": 1, "فبراير": 2, "مارس": 3, "ابريل": 4, "مايو": 5, "يونيو": 6, "يونيه": 6,
    "يوليو": 7, "يوليه": 7, "اغسطس": 8, "سبتمبر": 9, "اكتوبر": 10, "نوفمبر": 11, "ديسمبر": 12,
}
_EN_DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_AR_DAYS = {
    "الاتنين": 0, "الاثنين": 0, "اتنين": 0, "التلات": 1, "الثلاثاء": 1, "التلاتاء": 1,
    "الاربع": 2, "الاربعاء": 2, "الخميس": 3, "الجمعه": 4, "جمعه": 4, "السبت": 5, "سبت": 5,
    "الحد": 6, "الاحد": 6, "حد": 6,
}
_AR_DAY_NAMES = ("الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد")
_AR_MONTH_NAMES = ("", "يناير", "فبراير", "مارس", "ابريل", "مايو", "يونيو", "يوليو", "اغسطس",
                   "سبتمبر", "اكتوبر", "نوفمبر", "ديسمبر")
_EN_NUMBERS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
    "thirty": 30, "hundred": 100,
}
_AR_NUMBERS = {
    "واحد": 1, "يوم": 1, "اتنين": 2, "اثنين": 2, "تلاته": 3, "ثلاثه": 3, "تلات": 3, "اربعه": 4,
    "اربع": 4, "خمسه": 5, "خمس": 5, "سته": 6, "ست": 6, "سبعه": 7, "سبع": 7, "تمانيه": 8,
    "ثمانيه": 8, "تمن": 8, "تسعه": 9, "تسع": 9, "عشره": 10, "عشر": 10,
}
# Fixed-date holidays only (lunar holidays move every year and are not guessed).
_NAMED_DATES = {
    "new year": (1, 1), "new years": (1, 1), "new year's day": (1, 1), "new years day": (1, 1),
    "christmas": (12, 25), "christmas day": (12, 25), "valentine's day": (2, 14),
    "valentines day": (2, 14), "valentine": (2, 14), "halloween": (10, 31),
    "راس السنه": (1, 1), "السنه الجديده": (1, 1), "الكريسماس": (12, 25), "الكريسمس": (12, 25),
    "عيد الحب": (2, 14), "عيد الام": (3, 21), "عيد الميلاد": (12, 25), "راس السنه الميلاديه": (1, 1),
}

_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def _norm(text: str) -> str:
    t = (text or "").lower().translate(_ARABIC_DIGITS)
    t = re.sub(r"[ً-ْـ]", "", t)
    t = re.sub(r"[أإآ]", "ا", t).replace("ة", "ه").replace("ى", "ي")
    t = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", t)
    t = re.sub(r"[?!؟,،.]+(?=\s|$)", " ", t)
    t = re.sub(r"(?<!\S)كم(?!\S)", "كام", t)
    return re.sub(r"\s+", " ", t).strip()


def _number(token: str) -> Optional[int]:
    if token.isdigit():
        return int(token)
    return _EN_NUMBERS.get(token) or _AR_NUMBERS.get(token)


def _next_weekday(today: date, weekday: int, force_next: bool = False) -> date:
    delta = (weekday - today.weekday()) % 7
    if delta == 0 and force_next:
        delta = 7
    return today + timedelta(days=delta)


def _future(today: date, month: int, day: int) -> Optional[date]:
    try:
        candidate = date(today.year, month, day)
    except ValueError:
        return None
    if candidate < today:
        try:
            candidate = date(today.year + 1, month, day)
        except ValueError:
            return None
    return candidate


def resolve_date(expr: str, today: date, prefer_future: bool = True) -> Optional[date]:
    """Turn a spoken date ("next friday", "25 december", "بعد 10 ايام") into a date."""
    e = _norm(expr)
    e = re.sub(r"^(?:the|on|of|at|يوم|ل|لـ|على|علي)\s+", "", e).strip()
    if not e:
        return None
    if e in {"today", "now", "النهارده", "النهاردا", "اليوم", "انهارده"}:
        return today
    if e in {"tomorrow", "بكره", "بكرا", "غدا", "الغد"}:
        return today + timedelta(days=1)
    if e in {"yesterday", "امبارح", "امس", "البارحه"}:
        return today - timedelta(days=1)
    if e in {"the day after tomorrow", "day after tomorrow", "بعد بكره", "بعد بكرا", "بعد غد", "بعد الغد"}:
        return today + timedelta(days=2)

    m = re.fullmatch(r"(?:in|after)\s+(\w+)\s+(day|days|week|weeks|month|months)(?:\s+from now)?", e)
    if not m:
        m = re.fullmatch(r"(\w+)\s+(day|days|week|weeks)\s+from (?:now|today)", e)
    if m:
        n = _number(m.group(1))
        if n is None:
            return None
        unit = m.group(2)
        days = n * (7 if unit.startswith("week") else 30 if unit.startswith("month") else 1)
        return today + timedelta(days=days)
    m = re.fullmatch(r"بعد\s+(?:(\d+|\w+)\s+)?(يوم|ايام|يومين|اسبوع|اسابيع|اسبوعين|شهر|شهور|شهرين)", e)
    if m:
        unit = m.group(2)
        n = 2 if unit in {"يومين", "اسبوعين", "شهرين"} else (_number(m.group(1)) if m.group(1) else 1)
        if n is None:
            return None
        days = n * (7 if unit.startswith("اسبوع") or unit == "اسابيع" else
                    30 if unit.startswith("شهر") or unit == "شهور" else 1)
        return today + timedelta(days=days)

    m = re.fullmatch(r"(next|this|coming)?\s*(" + "|".join(_EN_DAYS) + r")", e)
    if m:
        return _next_weekday(today, _EN_DAYS.index(m.group(2)), force_next=m.group(1) == "next")
    for name, wd in _AR_DAYS.items():
        if re.fullmatch(rf"(?:يوم\s+)?{name}(?:\s+(?:الجاي|الجايه|اللي جاي|الجاية|القادم|القادمه|المقبل|المقبله))?", e):
            return _next_weekday(today, wd, force_next=bool(re.search("جاي|قادم|مقبل", e)))

    if e in _NAMED_DATES:
        month, day = _NAMED_DATES[e]
        return _future(today, month, day) if prefer_future else date(today.year, month, day)

    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", e)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    m = re.fullmatch(r"(\d{1,2})[/\-](\d{1,2})(?:[/\-](\d{2,4}))?", e)
    if m:
        day, month = int(m.group(1)), int(m.group(2))
        if m.group(3):
            year = int(m.group(3))
            year += 2000 if year < 100 else 0
            try:
                return date(year, month, day)
            except ValueError:
                return None
        return _future(today, month, day) if prefer_future else _safe(today.year, month, day)

    months = {**_EN_MONTHS, **_AR_MONTHS}
    month_alt = "|".join(sorted(months, key=len, reverse=True))
    m = re.fullmatch(rf"(\d{{1,2}})\s*(?:of\s+)?({month_alt})(?:\s+(\d{{4}}))?", e) or None
    if m:
        day, month, year = int(m.group(1)), months[m.group(2)], m.group(3)
    else:
        m = re.fullmatch(rf"({month_alt})\s+(\d{{1,2}})(?:\s+(\d{{4}}))?", e)
        if not m:
            return None
        month, day, year = months[m.group(1)], int(m.group(2)), m.group(3)
    if year:
        return _safe(int(year), month, day)
    return _future(today, month, day) if prefer_future else _safe(today.year, month, day)


def _safe(year: int, month: int, day: int) -> Optional[date]:
    try:
        return date(year, month, day)
    except ValueError:
        return None


_EN_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("time", r"\b(?:what time is it|what(?:'s| is) the time|current time|time now|tell me the time)\b"),
    ("days_until", r"\bhow many (?:more )?days (?:are )?(?:left )?(?:until|till|til|to|before) (?P<when>.+)"),
    ("days_until", r"\bhow long (?:until|till|before) (?P<when>.+)"),
    ("days_until", r"\bdays (?:left )?(?:until|till|to) (?P<when>.+)"),
    ("days_since", r"\bhow many days (?:have passed )?(?:since|from) (?P<when>.+)"),
    ("date_of", r"\bwhat(?:'s| is| will be) the date (?:on |of |for )?(?P<when>(?!today\b).+)"),
    ("date_of", r"\bwhat date (?:is|will it be|was) (?P<when>(?!it\b|today\b).+)"),
    ("weekday_of", r"\bwhat day (?:of the week )?(?:is|will be|was|does) (?P<when>(?!it\b|today\b).+?)(?: fall| fall on| be)?$"),
    ("today", r"\b(?:what day is (?:it|today)|what(?:'s| is) (?:the )?(?:date|day)(?: today)?|today'?s date|what is today|which day is today)\b"),
)
_AR_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("time", r"(?:الساعه كام|كام الساعه|الوقت كام|الساعه دلوقتي|ما الوقت|كام الوقت|الساعه الان)"),
    ("days_until", r"كام (?:يوما|يوم|ايام) (?:تبقي|تبقى|بقي|متبقي|متبقيه|باقي|يتبقي|يتبقى|يفصلنا)? ?"
                   r"(?:على|علي|حتي|حتى|عن|الي|الى|ل) (?P<when>.+)"),
    ("days_since", r"كام (?:يوما|يوم|ايام) (?:مضي|مضى|مر|مرت|انقضي|انقضى) (?:منذ|من|على|علي) (?P<when>.+)"),
    ("weekday_of", r"(?:في )?(?:اي|ما) يوم (?:يوافق|يكون|هو|سيكون) (?P<when>.+)"),
    ("weekday_of", r"^(?P<when>.+?) (?:يوافق|سيوافق|يكون) (?:اي|ما) يوم$"),
    ("today", r"(?:ما|ماهو|ما هو) (?:تاريخ )?اليوم|(?:اي|ما) يوم (?:هو )?اليوم|ما التاريخ(?: اليوم)?$|تاريخ اليوم"),
    ("days_until", r"(?:فاضل|باقي|ناقص) كام يوم (?:على|علي|ل|لحد|لغايه) (?P<when>.+)"),
    ("days_until", r"كام يوم (?:على|علي|لحد|لغايه) (?P<when>.+)"),
    ("days_since", r"(?:عدي|عدى|فات|مر) كام يوم (?:من|على|علي) (?P<when>.+)"),
    ("date_of", r"(?:التاريخ|تاريخ) (?P<when>بعد .+)"),
    ("date_of", r"(?P<when>بعد .+?) (?:يبقي|يبقى|هيبقى|هيبقي) (?:كام|ايه)(?: في الشهر)?"),
    ("weekday_of", r"^(?P<when>.+?) (?:يوم ايه|هيبقى يوم ايه|يجي يوم ايه|بيجي يوم ايه)$"),
    ("weekday_of", r"^يوم ايه (?P<when>.+)$"),
    ("today", r"(?:النهارده|النهاردا|اليوم|انهارده)(?: يوم)? (?:ايه|كام)|(?:تاريخ|التاريخ) (?:النهارده|اليوم|ايه)|انهي يوم النهارده|النهارده كام في الشهر"),
)


def parse(text: str) -> Optional[Dict[str, str]]:
    """Return {"kind": ..., "when": ...} for a date/time question, else None."""
    t = _norm(text)
    if not t:
        return None
    for kind, pattern in _AR_PATTERNS + _EN_PATTERNS:
        m = re.search(pattern, t)
        if not m:
            continue
        when = (m.groupdict().get("when") or "").strip()
        if kind in {"days_until", "days_since", "date_of", "weekday_of"}:
            if not when or resolve_date(when, date.today(), prefer_future=kind != "days_since") is None:
                continue
        return {"kind": kind, "when": when}
    return None


def _ar_days(n: int) -> str:
    if n == 1:
        return "يوم واحد"
    if n == 2:
        return "يومان"
    if 3 <= n <= 10:
        return f"{n} أيام"
    return f"{n} يومًا"


def _fmt_en(d: date) -> str:
    return f"{_EN_DAYS[d.weekday()].title()}, {d.strftime('%B')} {d.day}, {d.year}"


def _fmt_ar(d: date) -> str:
    return f"{_AR_DAY_NAMES[d.weekday()]} {d.day} {_AR_MONTH_NAMES[d.month]} {d.year}"


def answer(slots: Dict[str, str], now: Optional[datetime] = None, language: str = "en") -> Tuple[str, str]:
    """Return (arabic_or_english_reply, english_reply). The second is a TTS fallback."""
    now = now or datetime.now()
    today = now.date()
    kind = slots.get("kind", "today")
    when = slots.get("when", "")
    ar = language == "ar"

    if kind == "time":
        en = f"It's {now.strftime('%I:%M %p').lstrip('0')}."
        return (f"الساعة الآن {now.strftime('%H:%M')}." if ar else en), en
    if kind == "today":
        en = f"Today is {_fmt_en(today)}."
        return (f"اليوم هو {_fmt_ar(today)}." if ar else en), en

    target = resolve_date(when, today, prefer_future=kind != "days_since")
    if target is None:
        en = "I couldn't understand that date."
        return ("لم أفهم هذا التاريخ." if ar else en), en

    if kind == "date_of" or kind == "weekday_of":
        en = f"{when.capitalize()} is {_fmt_en(target)}." if kind == "date_of" else \
            f"That's a {_EN_DAYS[target.weekday()].title()}: {_fmt_en(target)}."
        return (f"{_fmt_ar(target)}." if ar else en), en

    delta = (target - today).days
    if kind == "days_since":
        delta = -delta
        if delta < 0:
            en = f"That's in the future: {abs(delta)} days from now."
            return (f"هذا التاريخ لم يأتِ بعد، فهو بعد {_ar_days(abs(delta))}." if ar else en), en
        en = f"{delta} days have passed since {_fmt_en(target)}."
        return (f"مضى {_ar_days(delta)} منذ {_fmt_ar(target)}." if ar else en), en

    if delta == 0:
        en = f"That's today, {_fmt_en(target)}."
        return (f"إنه اليوم، {_fmt_ar(target)}." if ar else en), en
    weeks = f" (about {delta // 7} weeks)" if delta >= 14 else ""
    en = f"{delta} day{'s' if delta != 1 else ''} until {_fmt_en(target)}{weeks}."
    return (f"يتبقى {_ar_days(delta)} على {_fmt_ar(target)}." if ar else en), en
