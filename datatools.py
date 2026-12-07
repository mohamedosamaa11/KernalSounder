"""
KernalSounder — work inside text / CSV / Excel files by voice, without opening them.

    "write buy milk in notes"                "اكتب اشتري لبن في notes"
    "read notes"                             "اقرا notes"
    "search for Ahmed in sales"              "دور على Ahmed في sales"
    "delete column B from sales.xlsx"        "امسح عمود B من sales"
    "delete rows with cancelled in orders"   "امسح الصفوف اللي فيها cancelled من orders"
    "sum of price in sales"                  "مجموع عمود price في sales"
    "statistics of sales"                    "احصائيات sales"
    "make a dashboard for sales"             "اعمل داشبورد ل sales"
    "undo"                                   "رجع"

Light by design: CSV is streamed with the csv module, Excel is read with
openpyxl in read-only mode (imported only when an .xlsx is touched), and a
dashboard is one self-contained HTML file with inline SVG (no chart library).
Everything stays inside the workspace; every change is backed up first and can
be undone. Sheets that contain formulas are never restructured (openpyxl does
not rewrite formula references).
"""

from __future__ import annotations

import csv
import difflib
import html
import json
import re
import shutil
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from config import WORKSPACE

TEXT_EXT = {".txt", ".md", ".log"}
TABLE_EXT = {".csv", ".tsv", ".xlsx"}
DATA_EXT = TEXT_EXT | TABLE_EXT
MAX_READ_BYTES = 25 * 1024 * 1024
MAX_EDIT_XLSX_BYTES = 8 * 1024 * 1024
MAX_ROWS = 200_000
BACKUP_DIR_NAME = ".ks_backups"
UNDO_DEPTH = 20

_DATA_INTENTS = (
    "FILE_WRITE", "FILE_READ", "FILE_SEARCH", "DATA_DELETE_COLUMN", "DATA_DELETE_ROWS",
    "DATA_STATS", "DATA_DASHBOARD", "UNDO",
)

_FILE = r"(?:the\s+)?(?:file\s+|ملف\s+|الملف\s+)?(?P<file>[\w.\-]+(?:\s[\w.\-]+){0,2}?)(?:\s+(?:file|sheet|spreadsheet|excel))?"
_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("UNDO", r"^(?:undo|undo that|undo the last change|revert(?: that)?|رجع|رجعه|تراجع|تراجع عن [اآ]خر تعديل|"
             r"رجع [اآ]خر تعديل|[اأ]?لغ(?:ي)? [اآ]خر تعديل)$"),
    ("DATA_DASHBOARD", rf"^(?:make|create|build|generate|show)(?: me)?(?: an?)? (?:dashboard|report|charts?)"
                       rf"(?: for| of| from| on)? {_FILE}$"),
    ("DATA_DASHBOARD", rf"^(?:اعمل|اعملي|اعملّي|طلع|طلعلي|[اأ]نشئ|[اأ]عد)\s+(?:داش ?بورد|داشبورد|تقريرا?|"
                       rf"رسما?(?: بيانيا?)?|لوح[ةه] معلومات|لوح[ةه])"
                       rf"(?:\s+(?:ل|لـ|عن|من|على))?\s+{_FILE}$"),
    ("DATA_DELETE_COLUMN", rf"^(?:delete|remove|drop)\s+(?:the\s+)?column\s+(?P<col>.+?)\s+(?:from|in|of)\s+{_FILE}$"),
    ("DATA_DELETE_COLUMN", rf"^(?:امسح|[اإ]حذف|شيل|[اأ]زل)\s+(?:ال)?عمود\s+(?P<col>.+?)\s+(?:من|في|فى)\s+{_FILE}$"),
    ("DATA_DELETE_ROWS", rf"^(?:delete|remove)\s+(?:the\s+|all\s+)?(?:rows|lines)\s+(?:with|containing|that contain|"
                         rf"where|matching)\s+(?P<query>.+?)\s+(?:from|in)\s+{_FILE}$"),
    ("DATA_DELETE_ROWS", rf"^(?:امسح|[اإ]حذف|شيل|[اأ]زل)\s+(?:ال)?(?:صفوف|سطور|الصفوف|السطور)\s+"
                         rf"(?:اللي\s+|التي\s+)?(?:فيها|بها|تحتوي على|تحتوي)\s+"
                         rf"(?P<query>.+?)\s+(?:من|في)\s+{_FILE}$"),
    ("DATA_STATS", rf"^(?:what(?:'s| is) the\s+)?(?P<op>sum|total|average|mean|max|maximum|highest|min|minimum|lowest|count)"
                   rf"\s+(?:of\s+)?(?:the\s+)?(?:column\s+)?(?P<col>.+?)\s+(?:in|of|from)\s+{_FILE}$"),
    ("DATA_STATS", rf"^(?:(?:احسب|احسبلي|هات|قولي|[اأ]عطني|ما هو|ما)(?:\s*لي)?\s+)?(?:ال)?"
                   rf"(?P<op>مجموعه|مجموع|[اإ]جمالي|متوسط|[اأ]كبر|[اأ]على|[اأ]صغر|[اأ]قل|عدد)\s+(?:ال)?(?:عمود\s+)?"
                   rf"(?P<col>.+?)\s+(?:في|فى|من)\s+{_FILE}$"),
    ("DATA_STATS", rf"^(?:statistics|stats|summary|summarize|analyze|analyse)(?:\s+(?:of|for|on))?\s+{_FILE}$"),
    ("DATA_STATS", rf"^(?:[اإ]حصائيات|[اإ]حصائي[ةه]|ملخص|لخص|حلل|[اأ]عطني ملخص)\s+{_FILE}$"),
    ("FILE_SEARCH", rf"^(?:search|find|look|look up)\s+(?:for\s+)?(?P<query>.+?)\s+in\s+{_FILE}$"),
    ("FILE_SEARCH", rf"^(?:دور|دورلي|[اإ]بحث|ابحثلي|دوّر|فتش)\s+(?:على|علي|عن)\s+(?P<query>.+?)\s+(?:في|فى)\s+{_FILE}$"),
    ("FILE_WRITE", rf"^(?:write|add|append|type|put|note)\s+(?P<text>.+?)\s+(?:in|into|to|on)\s+{_FILE}$"),
    ("FILE_WRITE", rf"^(?:in|into|to)\s+{_FILE}\s+(?:write|add|append)\s+(?P<text>.+)$"),
    ("FILE_WRITE", rf"^(?:[اأ]كتب|اكتبلي|ضيف|زود|سجل|[اأ]ضف|دون)\s+(?P<text>.+?)\s+(?:في|فى|ف|[اإ]لى)\s+{_FILE}$"),
    ("FILE_READ", rf"^(?:read|read me|read out)\s+{_FILE}$"),
    ("FILE_READ", rf"^what(?:'s| is) in(?:side)?\s+{_FILE}$"),
    ("FILE_READ", rf"^(?:[اإ]قرا|اقرالي|[اإ]قرأ|اقرألي)\s+{_FILE}$"),
)

_OPS_EN = {"sum": "sum", "total": "sum", "average": "mean", "mean": "mean", "max": "max",
           "maximum": "max", "highest": "max", "min": "min", "minimum": "min", "lowest": "min", "count": "count"}
_OPS_AR = {"مجموع": "sum", "مجموعه": "sum", "اجمالي": "sum", "إجمالي": "sum", "متوسط": "mean", "اكبر": "max",
           "أكبر": "max", "اعلى": "max", "أعلى": "max", "اصغر": "min", "أصغر": "min", "اقل": "min", "أقل": "min",
           "عدد": "count"}
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
             "eighth": 8, "ninth": 9, "tenth": 10, "الاول": 1, "التاني": 2, "الثاني": 2, "التالت": 3,
             "الثالث": 3, "الرابع": 4, "الخامس": 5}


class DataError(Exception):
    """A user-facing problem (missing file, unknown column, ...)."""


def parse(text: str) -> Optional[Tuple[str, Dict[str, str]]]:
    """Match a file/data command. Returns (intent_name, slots) or None. Case is kept."""
    t = re.sub(r"\s+", " ", (text or "").strip().strip(".!?؟")).strip()
    if not t:
        return None
    for intent, pattern in _PATTERNS:
        m = re.match(pattern, t, re.IGNORECASE)
        if not m:
            continue
        slots = {k: v.strip(" '\"") for k, v in m.groupdict().items() if v}
        if "file" in slots:
            slots["file"] = re.sub(r"^(?:my|the|a|our)\s+", "", slots["file"], flags=re.IGNORECASE)
        if "op" in slots:
            op = slots["op"].lower()
            slots["op"] = _OPS_EN.get(op) or _OPS_AR.get(op) or "sum"
        if intent == "FILE_READ" and not _looks_like_data_name(slots.get("file", "")):
            continue
        return intent, slots
    return None


def _looks_like_data_name(name: str) -> bool:
    """'read notes' is a file; 'read the news' should not grab an unrelated word."""
    if Path(name).suffix.lower() in DATA_EXT:
        return True
    try:
        return find_data_file(name) is not None
    except Exception:
        return False


def _workspace() -> Path:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    return WORKSPACE.resolve()


def _data_files() -> List[Path]:
    root = _workspace()
    out = []
    for entry in root.iterdir():
        if entry.name.startswith(".") or not entry.is_file() or entry.is_symlink():
            continue
        if entry.suffix.lower() in DATA_EXT:
            out.append(entry)
    return out


def find_data_file(spoken: str) -> Optional[Path]:
    """Resolve a spoken name ("sales", "sales.xlsx", "sales sheet") to a workspace file."""
    name = (spoken or "").strip().strip(".").lower()
    if not name:
        return None
    files = _data_files()
    for f in files:
        if f.name.lower() == name:
            return f
    stem_hits = [f for f in files if f.stem.lower() == name]
    if stem_hits:
        order = [".xlsx", ".csv", ".tsv", ".txt", ".md", ".log"]
        return sorted(stem_hits, key=lambda f: order.index(f.suffix.lower()))[0]
    stems = {f.stem.lower(): f for f in files}
    close = difflib.get_close_matches(Path(name).stem, list(stems), n=1, cutoff=0.8)
    if close:
        return stems[close[0]]
    return _by_sound(name, stems)


def _by_sound(spoken: str, options: Dict[str, "object"], cutoff: float = 0.75):
    """English names said in Arabic letters ("ديمو سيلز" -> demo_sales)."""
    from translit import has_arabic, sound_key

    if not has_arabic(spoken):
        return None
    target = sound_key(spoken)
    best, best_score = None, 0.0
    for key, value in options.items():
        score = difflib.SequenceMatcher(None, target, sound_key(key)).ratio()
        if score > best_score:
            best, best_score = value, score
    return best if best_score >= cutoff else None


def resolve_target(spoken: str, *, must_exist: bool = True, default_ext: str = ".txt") -> Path:
    """Validated path inside the workspace with an allowed extension."""
    from security import SecurityError, resolve_workspace_path

    found = find_data_file(spoken)
    if found is not None:
        path = resolve_workspace_path(found.name, must_exist=True)
    elif must_exist:
        raise DataError(f"I can't find a file called '{spoken}' in the workspace.")
    else:
        name = spoken.strip().replace(" ", "_")
        if Path(name).suffix.lower() not in DATA_EXT:
            name += default_ext
        path = resolve_workspace_path(name, must_exist=None)
    if path.suffix.lower() not in DATA_EXT:
        raise SecurityError("Only text, CSV and Excel files can be edited by voice.")
    if path.exists() and path.stat().st_size > MAX_READ_BYTES:
        raise DataError(f"{path.name} is larger than {MAX_READ_BYTES // (1024 * 1024)} MB.")
    return path


def _backup_dir() -> Path:
    folder = _workspace() / BACKUP_DIR_NAME
    folder.mkdir(exist_ok=True)
    return folder


def _undo_log() -> Path:
    return _backup_dir() / "undo.json"


def _read_undo() -> List[dict]:
    try:
        data = json.loads(_undo_log().read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def _write_undo(entries: List[dict]) -> None:
    _undo_log().write_text(json.dumps(entries[-UNDO_DEPTH:], ensure_ascii=False), encoding="utf-8")


def backup(path: Path, action: str) -> None:
    """Remember the file as it is now (or that it did not exist) so 'undo' can restore it."""
    entries = _read_undo()
    entry = {"file": path.name, "action": action, "at": time.time(), "backup": None}
    if path.exists():
        copy = _backup_dir() / f"{int(time.time() * 1000)}_{path.name}"
        shutil.copy2(path, copy)
        entry["backup"] = copy.name
    entries.append(entry)
    _write_undo(entries)
    known = {e.get("backup") for e in entries[-UNDO_DEPTH:]}
    for old in _backup_dir().iterdir():
        if old.name != "undo.json" and old.name not in known:
            try:
                old.unlink()
            except OSError:
                pass


def can_undo() -> bool:
    return bool(_read_undo())


def undo() -> str:
    from security import resolve_workspace_path

    entries = _read_undo()
    if not entries:
        raise DataError("There is nothing to undo.")
    entry = entries.pop()
    target = resolve_workspace_path(entry["file"], must_exist=None)
    if entry.get("backup"):
        src = _backup_dir() / entry["backup"]
        if not src.is_file():
            _write_undo(entries)
            raise DataError("The backup for that change is gone.")
        shutil.copy2(src, target)
        src.unlink(missing_ok=True)
        message = f"Restored {target.name} ({entry.get('action', 'last change')} undone)."
    else:
        target.unlink(missing_ok=True)
        message = f"Removed {target.name}, which the last change created."
    _write_undo(entries)
    return message


def _encoding_for(path: Path) -> str:
    raw = path.read_bytes()[:65536]
    for enc in ("utf-8-sig", "cp1256", "latin-1"):
        try:
            raw.decode(enc)
            return enc
        except UnicodeDecodeError:
            continue
    return "latin-1"


def _csv_dialect(path: Path, encoding: str):
    if path.suffix.lower() == ".tsv":
        return csv.excel_tab
    with open(path, newline="", encoding=encoding) as fh:
        sample = fh.read(8192)
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        return csv.excel


def iter_rows(path: Path) -> Iterator[List[str]]:
    """Stream rows as lists of strings (header included). Never loads the whole file."""
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise DataError("Excel support needs openpyxl: pip install openpyxl") from exc
        wb = load_workbook(path, read_only=True, data_only=True)
        try:
            ws = wb.active
            for i, row in enumerate(ws.iter_rows(values_only=True)):
                if i >= MAX_ROWS:
                    break
                yield ["" if v is None else str(v) for v in row]
        finally:
            wb.close()
        return
    encoding = _encoding_for(path)
    if suffix in TEXT_EXT:
        with open(path, encoding=encoding, errors="replace") as fh:
            for i, line in enumerate(fh):
                if i >= MAX_ROWS:
                    break
                yield [line.rstrip("\r\n")]
        return
    dialect = _csv_dialect(path, encoding)
    with open(path, newline="", encoding=encoding, errors="replace") as fh:
        for i, row in enumerate(csv.reader(fh, dialect)):
            if i >= MAX_ROWS:
                break
            yield row


def _column_letter_index(spec: str) -> Optional[int]:
    if re.fullmatch(r"[a-z]{1,2}", spec):
        idx = 0
        for ch in spec:
            idx = idx * 26 + (ord(ch) - 96)
        return idx - 1
    return None


def resolve_column(header: Sequence[str], spec: str) -> int:
    """Column by header name (fuzzy), letter (B), number (2) or ordinal (second)."""
    raw = (spec or "").strip().strip("'\"")
    s = re.sub(r"^(?:column|col|عمود|العمود)\s+", "", raw, flags=re.IGNORECASE).strip().lower()
    names = [str(h).strip().lower() for h in header]
    if s in names:
        return names.index(s)
    if s.startswith("ال") and s[2:] in names:
        return names.index(s[2:])
    if s.isdigit() and 1 <= int(s) <= len(header):
        return int(s) - 1
    if s in _ORDINALS and _ORDINALS[s] <= len(header):
        return _ORDINALS[s] - 1
    letter = _column_letter_index(s)
    if letter is not None and letter < len(header):
        return letter
    close = difflib.get_close_matches(s, names, n=1, cutoff=0.75)
    if close:
        return names.index(close[0])
    by_sound = _by_sound(s, {n: i for i, n in enumerate(names) if n})
    if by_sound is not None:
        return by_sound
    shown = ", ".join(h for h in header[:8] if h)
    raise DataError(f"No column '{raw}'. Columns: {shown}.")


def _to_number(value: str) -> Optional[float]:
    v = str(value).strip().translate(str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789."))
    v = re.sub(r"[,\s$€£%]|EGP|ج\.م", "", v)
    if not v or not re.fullmatch(r"-?\d+(?:\.\d+)?", v):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def _fmt(n: float) -> str:
    return f"{n:,.0f}" if float(n).is_integer() else f"{n:,.2f}"


@dataclass
class Outcome:
    ok: bool
    spoken: str
    details: str = ""
    open_path: Optional[Path] = None


def write_text(path: Path, text: str) -> Outcome:
    if path.suffix.lower() not in TEXT_EXT:
        raise DataError("I only write into text files (.txt, .md, .log).")
    existed = path.exists()
    backup(path, "write")
    with open(path, "a", encoding="utf-8") as fh:
        if existed and path.stat().st_size and not path.read_text(encoding="utf-8", errors="replace").endswith("\n"):
            fh.write("\n")
        fh.write(text.strip() + "\n")
    verb = "Added to" if existed else "Created"
    return Outcome(True, f"{verb} {path.name}.", text.strip())


def read_file(path: Path) -> Outcome:
    rows = []
    for i, row in enumerate(iter_rows(path)):
        rows.append(row)
        if i >= 40:
            break
    if not rows or all(not "".join(r).strip() for r in rows):
        return Outcome(True, f"{path.name} is empty.", "(empty)")
    if path.suffix.lower() in TEXT_EXT:
        text = "\n".join(r[0] for r in rows).strip()
        spoken = text[:260] + ("…" if len(text) > 260 else "")
        return Outcome(True, spoken, text[:4000])
    total = sum(1 for _ in iter_rows(path)) - 1
    header = rows[0]
    preview = "\n".join(" | ".join(r[:8]) for r in rows[:12])
    spoken = f"{path.name} has {total} rows and {len(header)} columns: {', '.join(h for h in header[:6] if h)}."
    return Outcome(True, spoken, preview)


def search(path: Path, query: str) -> Outcome:
    q = query.strip().lower()
    if not q:
        raise DataError("What should I search for?")
    hits: List[str] = []
    count = 0
    header: List[str] = []
    for i, row in enumerate(iter_rows(path)):
        if i == 0 and path.suffix.lower() in TABLE_EXT:
            header = row
            continue
        line = " | ".join(row)
        if q in line.lower():
            count += 1
            if len(hits) < 15:
                label = f"row {i + 1}" if path.suffix.lower() in TABLE_EXT else f"line {i + 1}"
                hits.append(f"{label}: {line[:200]}")
    if not count:
        return Outcome(True, f"No '{query}' in {path.name}.", "(no matches)")
    first = hits[0].split(": ", 1)
    spoken = f"Found {count} match{'es' if count != 1 else ''} for '{query}' in {path.name}. First, {first[0]}: {first[1][:120]}"
    return Outcome(True, spoken, "\n".join(hits))


def column_stats(path: Path, column: str, op: str) -> Outcome:
    rows = iter_rows(path)
    header = next(rows, None)
    if header is None:
        raise DataError(f"{path.name} is empty.")
    idx = resolve_column(header, column)
    numbers: List[float] = []
    non_empty = 0
    for row in rows:
        if idx < len(row) and str(row[idx]).strip():
            non_empty += 1
            n = _to_number(row[idx])
            if n is not None:
                numbers.append(n)
    name = header[idx] or f"column {idx + 1}"
    if op == "count":
        return Outcome(True, f"{name} has {non_empty} values in {path.name}.")
    if not numbers:
        raise DataError(f"Column {name} has no numbers.")
    value = {"sum": sum(numbers), "mean": statistics.fmean(numbers), "max": max(numbers),
             "min": min(numbers)}[op]
    label = {"sum": "Total", "mean": "Average", "max": "Highest", "min": "Lowest"}[op]
    return Outcome(True, f"{label} {name}: {_fmt(value)} ({len(numbers)} rows).")


def _profile(path: Path, max_rows: int = 50_000):
    rows = iter_rows(path)
    header = next(rows, None)
    if header is None:
        raise DataError(f"{path.name} is empty.")
    width = len(header)
    numeric: List[List[float]] = [[] for _ in range(width)]
    texts: List[Dict[str, int]] = [{} for _ in range(width)]
    total = 0
    sample: List[List[str]] = []
    for row in rows:
        total += 1
        if len(sample) < 15:
            sample.append(row)
        if total > max_rows:
            continue
        for i in range(width):
            v = row[i] if i < len(row) else ""
            n = _to_number(v)
            if n is not None:
                numeric[i].append(n)
            elif str(v).strip():
                bucket = texts[i]
                if len(bucket) < 500 or v in bucket:
                    bucket[v] = bucket.get(v, 0) + 1
    num_cols = [i for i in range(width) if numeric[i] and len(numeric[i]) >= max(1, total * 0.6)]
    cat_cols = [i for i in range(width) if i not in num_cols and texts[i] and len(texts[i]) <= max(30, total * 0.5)]
    return header, total, numeric, texts, num_cols, cat_cols, sample


def summary(path: Path) -> Outcome:
    if path.suffix.lower() in TEXT_EXT:
        text = path.read_text(encoding=_encoding_for(path), errors="replace")
        words = len(text.split())
        lines = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
        return Outcome(True, f"{path.name}: {lines} lines, {words} words.")
    header, total, numeric, texts, num_cols, cat_cols, _ = _profile(path)
    parts = [f"{path.name} has {total} rows and {len(header)} columns."]
    lines = [parts[0]]
    for i in num_cols[:5]:
        vals = numeric[i]
        line = (f"{header[i] or f'column {i + 1}'}: total {_fmt(sum(vals))}, average {_fmt(statistics.fmean(vals))}, "
                f"min {_fmt(min(vals))}, max {_fmt(max(vals))}")
        lines.append(line)
    if num_cols:
        i = num_cols[0]
        parts.append(f"{header[i] or 'The first number column'} totals {_fmt(sum(numeric[i]))}, "
                     f"average {_fmt(statistics.fmean(numeric[i]))}.")
    for i in cat_cols[:2]:
        top = sorted(texts[i].items(), key=lambda kv: kv[1], reverse=True)[:3]
        shown = ", ".join(f"{k} ({v})" for k, v in top)
        lines.append(f"{header[i] or f'column {i + 1}'}: {len(texts[i])} distinct, most common {shown}")
    return Outcome(True, " ".join(parts), "\n".join(lines))


def delete_column(path: Path, column: str) -> Outcome:
    suffix = path.suffix.lower()
    if suffix not in TABLE_EXT:
        raise DataError("Columns exist only in CSV and Excel files.")
    if suffix == ".xlsx":
        if path.stat().st_size > MAX_EDIT_XLSX_BYTES:
            raise DataError("That workbook is too large to edit by voice.")
        from openpyxl import load_workbook

        wb = load_workbook(path)
        ws = wb.active
        for row in ws.iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    wb.close()
                    raise DataError("This sheet has formulas, so I won't move its columns. Edit it in Excel.")
        header = ["" if c.value is None else str(c.value) for c in ws[1]]
        idx = resolve_column(header, column)
        name = header[idx] or f"column {idx + 1}"
        backup(path, f"delete column {name}")
        ws.delete_cols(idx + 1)
        try:
            wb.save(path)
        except PermissionError as exc:
            raise DataError(f"{path.name} is open in another program. Close it and try again.") from exc
        return Outcome(True, f"Deleted column {name} from {path.name}. Say undo to bring it back.")
    rows = list(iter_rows(path))
    if not rows:
        raise DataError(f"{path.name} is empty.")
    idx = resolve_column(rows[0], column)
    name = rows[0][idx] or f"column {idx + 1}"
    backup(path, f"delete column {name}")
    _rewrite_csv(path, ([c for j, c in enumerate(r) if j != idx] for r in rows))
    return Outcome(True, f"Deleted column {name} from {path.name}. Say undo to bring it back.")


def delete_rows(path: Path, query: str) -> Outcome:
    q = query.strip().lower()
    if not q:
        raise DataError("Which rows? Tell me a word they contain.")
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        from openpyxl import load_workbook

        if path.stat().st_size > MAX_EDIT_XLSX_BYTES:
            raise DataError("That workbook is too large to edit by voice.")
        wb = load_workbook(path)
        ws = wb.active
        doomed = [r[0].row for r in ws.iter_rows(min_row=2)
                  if any(c.value is not None and q in str(c.value).lower() for c in r)]
        if not doomed:
            wb.close()
            return Outcome(True, f"No rows with '{query}' in {path.name}.")
        if any(isinstance(c.value, str) and c.value.startswith("=") for r in ws.iter_rows() for c in r):
            wb.close()
            raise DataError("This sheet has formulas, so I won't remove its rows. Edit it in Excel.")
        backup(path, f"delete rows with {query}")
        for row_no in reversed(doomed):
            ws.delete_rows(row_no)
        try:
            wb.save(path)
        except PermissionError as exc:
            raise DataError(f"{path.name} is open in another program. Close it and try again.") from exc
        return Outcome(True, f"Deleted {len(doomed)} rows with '{query}' from {path.name}. Say undo to restore them.")
    rows = list(iter_rows(path))
    keep_header = suffix in TABLE_EXT
    kept = [r for i, r in enumerate(rows) if (keep_header and i == 0) or q not in " ".join(r).lower()]
    removed = len(rows) - len(kept)
    if not removed:
        return Outcome(True, f"No rows with '{query}' in {path.name}.")
    backup(path, f"delete rows with {query}")
    if suffix in TEXT_EXT:
        path.write_text("\n".join(r[0] for r in kept) + "\n", encoding="utf-8")
    else:
        _rewrite_csv(path, kept)
    noun = "rows" if keep_header else "lines"
    return Outcome(True, f"Deleted {removed} {noun} with '{query}' from {path.name}. Say undo to restore them.")


def _rewrite_csv(path: Path, rows) -> None:
    encoding = _encoding_for(path)
    dialect = _csv_dialect(path, encoding)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8-sig" if encoding == "utf-8-sig" else encoding) as fh:
        writer = csv.writer(fh, dialect)
        for row in rows:
            writer.writerow(row)
    tmp.replace(path)


def dashboard(path: Path) -> Outcome:
    """One self-contained HTML page (inline SVG, light/dark) next to the data."""
    if path.suffix.lower() not in TABLE_EXT:
        raise DataError("Dashboards are for CSV and Excel files.")
    header, total, numeric, texts, num_cols, cat_cols, sample = _profile(path)
    if not num_cols:
        raise DataError(f"{path.name} has no number columns to chart.")
    out = path.with_name(f"{path.stem}_dashboard.html")
    out.write_text(_render_dashboard(path.name, header, total, numeric, num_cols, cat_cols, sample,
                                     _grouped(path, header, num_cols, cat_cols)), encoding="utf-8")
    return Outcome(True, f"Dashboard ready: {out.name}. Opening it.", str(out), open_path=out)


def _grouped(path: Path, header, num_cols, cat_cols) -> Dict[int, List[Tuple[str, float]]]:
    """Sum of the first number column by each category column (top 10)."""
    if not cat_cols or not num_cols:
        return {}
    value_col = num_cols[0]
    sums: Dict[int, Dict[str, float]] = {c: {} for c in cat_cols[:2]}
    rows = iter_rows(path)
    next(rows, None)
    for i, row in enumerate(rows):
        if i >= 50_000:
            break
        n = _to_number(row[value_col]) if value_col < len(row) else None
        if n is None:
            continue
        for c in sums:
            key = str(row[c]).strip() if c < len(row) else ""
            if key:
                sums[c][key] = sums[c].get(key, 0.0) + n
    return {c: sorted(v.items(), key=lambda kv: kv[1], reverse=True)[:10] for c, v in sums.items() if v}


def _bars_svg(items: List[Tuple[str, float]]) -> str:
    if not items:
        return ""
    top = max(v for _, v in items) or 1.0
    row_h, label_w, width = 30, 150, 560
    h = row_h * len(items)
    parts = [f'<svg viewBox="0 0 {width} {h}" role="img" class="chart">']
    for i, (label, value) in enumerate(items):
        y = i * row_h
        w = max(2.0, (width - label_w - 90) * (value / top))
        parts.append(f'<text x="{label_w - 8}" y="{y + 19}" text-anchor="end" class="lbl">{html.escape(label[:22])}</text>')
        parts.append(f'<rect x="{label_w}" y="{y + 6}" width="{w:.1f}" height="18" rx="4" class="bar"/>')
        parts.append(f'<text x="{label_w + w + 6:.1f}" y="{y + 19}" class="val">{html.escape(_fmt(value))}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _spark_svg(values: List[float]) -> str:
    vals = values[:400]
    if len(vals) < 2:
        return ""
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    w, h = 560, 120
    pts = " ".join(f"{i * (w / (len(vals) - 1)):.1f},{h - 8 - (v - lo) / span * (h - 16):.1f}"
                   for i, v in enumerate(vals))
    return f'<svg viewBox="0 0 {w} {h}" class="chart"><polyline points="{pts}" class="line"/></svg>'


def _render_dashboard(name, header, total, numeric, num_cols, cat_cols, sample, grouped) -> str:
    esc = html.escape
    kpis = [f'<div class="kpi"><span>Rows</span><b>{total:,}</b></div>',
            f'<div class="kpi"><span>Columns</span><b>{len(header)}</b></div>']
    for i in num_cols[:4]:
        kpis.append(f'<div class="kpi"><span>Total {esc(header[i] or f"col {i + 1}")}</span>'
                    f'<b>{esc(_fmt(sum(numeric[i])))}</b></div>')
    cards = []
    for c, items in grouped.items():
        cards.append(f'<section class="card"><h2>{esc(header[num_cols[0]] or "Value")} by {esc(header[c] or "category")}'
                     f'</h2>{_bars_svg(items)}</section>')
    for i in num_cols[:3]:
        vals = numeric[i]
        cards.append(
            f'<section class="card"><h2>{esc(header[i] or f"Column {i + 1}")}</h2>'
            f'<p class="muted">avg {esc(_fmt(statistics.fmean(vals)))} · min {esc(_fmt(min(vals)))} · '
            f'max {esc(_fmt(max(vals)))}</p>{_spark_svg(vals)}</section>')
    head = "".join(f"<th>{esc(h)}</th>" for h in header[:10])
    body = "".join("<tr>" + "".join(f"<td>{esc(str(v)[:40])}</td>" for v in row[:10]) + "</tr>" for row in sample)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(name)} dashboard</title>
<style>
:root{{--bg:#f6f7f9;--panel:#fff;--text:#17191c;--muted:#5f6670;--line:#e3e6ea;--accent:#3a73f0}}
@media (prefers-color-scheme:dark){{:root{{--bg:#0f1115;--panel:#181b21;--text:#e9ecf1;--muted:#9aa2ad;--line:#2a2f37;--accent:#6d9bff}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 system-ui,Segoe UI,Ubuntu,sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:24px 16px}}h1{{font-size:22px;margin:0 0 4px}}
.muted{{color:var(--muted);margin:0 0 8px}}.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:18px 0}}
.kpi,.card{{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px}}
.kpi span{{display:block;color:var(--muted);font-size:13px}}.kpi b{{font-size:22px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px}}
h2{{font-size:15px;margin:0 0 8px}}.chart{{width:100%;height:auto}}.bar{{fill:var(--accent)}}
.lbl,.val{{fill:var(--text);font-size:12px}}.val{{fill:var(--muted)}}.line{{fill:none;stroke:var(--accent);stroke-width:2}}
.table{{overflow-x:auto;margin-top:12px}}table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);white-space:nowrap}}th{{color:var(--muted)}}
</style></head><body><main>
<h1>{esc(name)}</h1><p class="muted">Generated by KernalSounder · {time.strftime('%Y-%m-%d %H:%M')}</p>
<div class="kpis">{''.join(kpis)}</div>
<div class="grid">{''.join(cards)}</div>
<section class="card table"><h2>First rows</h2><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></section>
</main></body></html>
"""
