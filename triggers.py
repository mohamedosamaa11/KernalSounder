"""
KernalSounder — local event triggers (folder / time / app).

Actions are data only: "speak:<text>" or a command string that goes through
parse_command + security.validate. Nothing from config is eval'd or shelled.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set

import psutil

from config import TRIGGER_APP_ENABLED, TRIGGER_PROCESS_CACHE_SEC
from nlp_engine import parse_command
from security import ParsedCommand, ValidationResult, ValidationState, validate

_DAY_NAMES = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_LOG = logging.getLogger(__name__)


@dataclass
class Trigger:
    id: str
    type: str  # folder | time | app
    action: str
    cooldown_sec: float = 60.0
    enabled: bool = True
    # folder
    path: str = ""
    pattern: str = "*"
    event: str = "created"  # created | modified  (folder) / opened | closed (app)
    # time
    at: str = ""
    days: List[str] = field(default_factory=list)
    # app
    process: str = ""

    def to_dict(self) -> dict:
        """Serialize for triggers.json (UI + disk)."""
        data = {
            "id": self.id,
            "type": self.type,
            "action": self.action,
            "cooldown_sec": int(self.cooldown_sec) if float(self.cooldown_sec).is_integer()
            else float(self.cooldown_sec),
            "enabled": bool(self.enabled),
        }
        if self.type == "folder":
            data["path"] = self.path
            data["pattern"] = self.pattern or "*"
            data["event"] = self.event or "created"
        elif self.type == "time":
            data["at"] = self.at
            if self.days:
                data["days"] = list(self.days)
        elif self.type == "app":
            data["process"] = self.process
            data["event"] = self.event or "opened"
        return data


@dataclass
class PreparedAction:
    kind: str  # speak | command | skip
    speak_text: str = ""
    parsed: Optional[ParsedCommand] = None
    result: Optional[ValidationResult] = None
    skip_reason: str = ""


def prepare_action(action: str) -> PreparedAction:
    """Resolve a trigger action. Only SAFE commands (or speak:) may run."""
    text = (action or "").strip()
    if not text:
        return PreparedAction(kind="skip", skip_reason="empty")
    if text.lower().startswith("speak:"):
        spoken = text.split(":", 1)[1].strip()
        if not spoken:
            return PreparedAction(kind="skip", skip_reason="empty-speak")
        return PreparedAction(kind="speak", speak_text=spoken)

    parsed = parse_command(text)
    # Refuse anything the spoken path would not execute freely.
    if parsed.intent.value in ("DANGEROUS", "UNKNOWN", "CONFIRM", "CANCEL"):
        result = validate(parsed)
        return PreparedAction(
            kind="skip",
            parsed=parsed,
            result=result,
            skip_reason=result.state.value if result else parsed.intent.value,
        )
    result = validate(parsed)
    if result.state != ValidationState.SAFE:
        return PreparedAction(
            kind="skip",
            parsed=parsed,
            result=result,
            skip_reason=result.state.value,
        )
    return PreparedAction(kind="command", parsed=parsed, result=result)


class TriggerEngine:
    def __init__(
        self,
        path: Optional[Path] = None,
        clock: Optional[Callable[[], float]] = None,
        process_names: Optional[Callable[[], Set[str]]] = None,
    ) -> None:
        self.path = path
        self._clock = clock or time.time
        self._process_names_fn = process_names
        self.enabled = False
        self.triggers: List[Trigger] = []
        self._last_fired: Dict[str, float] = {}
        self._time_fired_day: Dict[str, str] = {}  # id -> YYYY-MM-DD
        self._folder_seen: Dict[str, Dict[str, float]] = {}  # trigger_id -> {path: mtime}
        self._app_was_running: Dict[str, bool] = {}
        self._proc_cache: Optional[Set[str]] = None
        self._proc_cache_at: float = 0.0
        self.load_error: str = ""

    def _process_names(self) -> Set[str]:
        """Cached process-name snapshot (10 s). Custom injectors bypass the cache."""
        if self._process_names_fn is not None:
            return self._process_names_fn()
        now = self._clock()
        if (
            self._proc_cache is not None
            and (now - self._proc_cache_at) < float(TRIGGER_PROCESS_CACHE_SEC)
        ):
            return self._proc_cache
        names: Set[str] = set()
        for proc in psutil.process_iter(["name"]):
            try:
                name = (proc.info.get("name") or "").strip()
                if name:
                    names.add(name.lower())
            except (psutil.Error, TypeError):
                continue
        self._proc_cache = names
        self._proc_cache_at = now
        return names

    def _has_app_triggers(self) -> bool:
        if not TRIGGER_APP_ENABLED:
            return False
        return any(t.enabled and t.type == "app" for t in self.triggers)

    @staticmethod
    def read_entries(path: Path) -> List[dict]:
        """Raw trigger dicts from disk (for the UI editor)."""
        raw = Path(path).read_text(encoding="utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict) or not isinstance(data.get("triggers"), list):
            raise ValueError('expected {"triggers": [...]}')
        return [e for e in data["triggers"] if isinstance(e, dict)]

    def save(self, triggers: Optional[List[Trigger]] = None, path: Optional[Path] = None) -> Path:
        """Write triggers.json atomically. Used by the dashboard editor."""
        dest = Path(path) if path is not None else self.path
        if dest is None:
            raise ValueError("no triggers path")
        items = triggers if triggers is not None else self.triggers
        payload = {"triggers": [t.to_dict() if isinstance(t, Trigger) else t for t in items]}
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(dest)
        self.path = dest
        return dest

    def load(self, path: Optional[Path] = None, *, skip_missing_folders: bool = True) -> int:
        """Load triggers.json. On malformed config, disable and log once."""
        self.path = Path(path) if path is not None else self.path
        self.triggers = []
        self.enabled = False
        self.load_error = ""
        if self.path is None:
            self.load_error = "no triggers path"
            _LOG.warning("Triggers disabled: %s", self.load_error)
            return 0
        try:
            entries = self.read_entries(self.path)
        except FileNotFoundError:
            self.load_error = f"missing {self.path}"
            _LOG.warning("Triggers disabled: %s", self.load_error)
            return 0
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            self.load_error = f"malformed config: {exc}"
            _LOG.warning("Triggers disabled: %s", self.load_error)
            return 0

        loaded: List[Trigger] = []
        for entry in entries:
            trig = self._parse_entry(entry)
            if trig is None:
                continue
            if trig.type == "folder":
                folder = Path(trig.path).expanduser()
                if not folder.is_dir():
                    _LOG.warning("Trigger %s skipped: folder does not exist (%s)", trig.id, folder)
                    if skip_missing_folders:
                        continue
                else:
                    trig.path = str(folder.resolve())
            loaded.append(trig)

        self.triggers = loaded
        self.enabled = True
        self.snapshot()
        return len(self.triggers)

    def entries_for_ui(self) -> List[Trigger]:
        """All parseable triggers from disk (including missing folders) for editing."""
        if self.path is None or not Path(self.path).is_file():
            return list(self.triggers)
        try:
            entries = self.read_entries(self.path)
        except Exception:
            return list(self.triggers)
        out: List[Trigger] = []
        for entry in entries:
            trig = self._parse_entry(entry)
            if trig is not None:
                out.append(trig)
        return out

    def _parse_entry(self, entry: dict) -> Optional[Trigger]:
        tid = str(entry.get("id") or "").strip()
        ttype = str(entry.get("type") or "").strip().lower()
        action = str(entry.get("action") or "").strip()
        if not tid or ttype not in {"folder", "time", "app"} or not action:
            _LOG.warning("Trigger skipped: incomplete entry %s", entry.get("id"))
            return None
        cooldown = float(entry.get("cooldown_sec", 60) or 60)
        enabled = bool(entry.get("enabled", True))
        trig = Trigger(
            id=tid,
            type=ttype,
            action=action,
            cooldown_sec=cooldown,
            enabled=enabled,
        )
        if ttype == "folder":
            trig.path = str(entry.get("path") or "")
            trig.pattern = str(entry.get("pattern") or "*")
            trig.event = str(entry.get("event") or "created").lower()
            if trig.event not in {"created", "modified"}:
                trig.event = "created"
        elif ttype == "time":
            trig.at = str(entry.get("at") or "").strip()
            days = entry.get("days") or []
            if not isinstance(days, list):
                days = []
            trig.days = [str(d).strip().lower()[:3] for d in days]
            if not self._valid_hhmm(trig.at):
                _LOG.warning("Trigger %s skipped: bad time %r", tid, trig.at)
                return None
        elif ttype == "app":
            trig.process = str(entry.get("process") or "").strip()
            trig.event = str(entry.get("event") or "opened").lower()
            if not trig.process or trig.event not in {"opened", "closed"}:
                _LOG.warning("Trigger %s skipped: bad app entry", tid)
                return None
        return trig

    @staticmethod
    def _valid_hhmm(value: str) -> bool:
        try:
            hour, minute = value.split(":")
            h, m = int(hour), int(minute)
            return 0 <= h <= 23 and 0 <= m <= 59
        except (TypeError, ValueError):
            return False

    def snapshot(self) -> None:
        """Record current folder contents and app states so boot does not fire."""
        self._folder_seen = {}
        self._app_was_running = {}
        names = self._process_names() if self._has_app_triggers() else set()
        for trig in self.triggers:
            if not trig.enabled:
                continue
            if trig.type == "folder":
                self._folder_seen[trig.id] = self._scan_folder(trig)
            elif trig.type == "app":
                self._app_was_running[trig.id] = self._app_running(trig.process, names)

    def _scan_folder(self, trig: Trigger) -> Dict[str, float]:
        found: Dict[str, float] = {}
        root = Path(trig.path)
        try:
            with os_scandir(root) as it:
                for entry in it:
                    try:
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        if not fnmatch.fnmatch(entry.name, trig.pattern):
                            continue
                        # The root was resolved at load time, so entry.path is already
                        # absolute; resolving every file on every poll was wasted I/O.
                        found[entry.path] = entry.stat(follow_symlinks=False).st_mtime
                    except OSError:
                        continue
        except OSError as exc:
            _LOG.warning("Trigger %s scan failed: %s", trig.id, exc)
        return found

    def _app_running(self, process: str, names: Optional[Set[str]] = None) -> bool:
        needle = process.lower().strip()
        bare = needle[:-4] if needle.endswith(".exe") else needle
        if names is None:
            names = self._process_names()
        for name in names:
            n = name.lower()
            if n == needle or n == bare or n.startswith(bare + ".") or Path(n).stem == bare:
                return True
        return False

    def _cooldown_ok(self, trig: Trigger, now: float) -> bool:
        last = self._last_fired.get(trig.id)
        if last is None:
            return True
        return (now - last) >= float(trig.cooldown_sec)

    def _mark_fired(self, trig: Trigger, now: float) -> None:
        self._last_fired[trig.id] = now

    def poll(self, now: Optional[float] = None) -> List[Trigger]:
        """Return triggers that fired on this tick (already filtered by cooldown)."""
        if not self.enabled:
            return []
        now = self._clock() if now is None else now
        # One process_iter per poll tick, and only when an app trigger is armed.
        app_names = self._process_names() if self._has_app_triggers() else None
        fired: List[Trigger] = []
        for trig in self.triggers:
            if not trig.enabled:
                continue
            if not self._cooldown_ok(trig, now):
                continue
            hit = False
            if trig.type == "folder":
                hit = self._poll_folder(trig)
            elif trig.type == "time":
                hit = self._poll_time(trig, now)
            elif trig.type == "app":
                if not TRIGGER_APP_ENABLED:
                    continue
                hit = self._poll_app(trig, app_names or set())
            if hit:
                self._mark_fired(trig, now)
                fired.append(trig)
        return fired

    def _poll_folder(self, trig: Trigger) -> bool:
        # Note: a folder's own mtime is not a reliable "something was added" signal
        # on Windows (it did not change on file creation in testing), so always list.
        current = self._scan_folder(trig)
        seen = self._folder_seen.setdefault(trig.id, {})
        hit = False
        if trig.event == "created":
            for path, mtime in current.items():
                if path not in seen:
                    hit = True
                    break
        else:  # modified
            for path, mtime in current.items():
                old = seen.get(path)
                if old is not None and mtime > old + 0.01:
                    hit = True
                    break
        # Always advance the seen set so one file fires once.
        self._folder_seen[trig.id] = current
        return hit

    def _poll_time(self, trig: Trigger, now: float) -> bool:
        dt = datetime.fromtimestamp(now)
        day = _DAY_NAMES[dt.weekday()]
        if trig.days and day not in trig.days:
            return False
        try:
            hour, minute = map(int, trig.at.split(":"))
        except ValueError:
            return False
        if dt.hour != hour or dt.minute != minute:
            return False
        day_key = dt.strftime("%Y-%m-%d")
        if self._time_fired_day.get(trig.id) == day_key:
            return False
        self._time_fired_day[trig.id] = day_key
        return True

    def _poll_app(self, trig: Trigger, names: Set[str]) -> bool:
        running = self._app_running(trig.process, names)
        was = self._app_was_running.get(trig.id, running)
        self._app_was_running[trig.id] = running
        if trig.event == "opened":
            return (not was) and running
        return was and (not running)


def os_scandir(path: Path):
    """Thin wrapper so tests can monkeypatch if needed."""
    import os

    return os.scandir(path)
