"""
KernalSounder — command validation and sandboxing.

Voice text is NEVER passed to a shell. The NLP layer produces a structured
intent; this module decides whether that intent may become a concrete,
pre-defined action (a Python file API call, a whitelisted app launch, ...).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, Optional

from config import (
    APP_PROCESS_NAMES,
    APP_WHITELIST,
    MAX_NAME_LENGTH,
    PLATFORM_KEY,
    PROTECTED_PROCESS_NAMES,
    WORKSPACE,
)

# Unicode letters/digits (Arabic included); still no leading underscore.
SAFE_NAME_RE = re.compile(r"^[^\W_][\w.\-]*$", re.UNICODE)
HIDDEN_OR_SPECIAL = re.compile(r"(^\.|\.\.|[\x00-\x1f])")
WINDOWS_RESERVED = re.compile(r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?$", re.IGNORECASE)

BLOCKED_NAME_FRAGMENTS = (
    "sudo",
    "passwd",
    "shadow",
    "bashrc",
    "profile",
    "authorized_keys",
    "id_rsa",
    "id_ed25519",
)


class ValidationState(str, Enum):
    SAFE = "SAFE"
    BLOCKED = "BLOCKED"
    NEEDS_CONFIRM = "NEEDS_CONFIRM"
    ERROR = "ERROR"


class Intent(str, Enum):
    LIST_FILES = "LIST_FILES"
    CREATE_FILE = "CREATE_FILE"
    CREATE_FOLDER = "CREATE_FOLDER"
    RENAME_FILE = "RENAME_FILE"
    DELETE_FILE = "DELETE_FILE"
    OPEN_APP = "OPEN_APP"
    CLOSE_APP = "CLOSE_APP"
    SHOW_PROCESSES = "SHOW_PROCESSES"
    SHOW_USAGE = "SHOW_USAGE"
    HELP = "HELP"
    LIST_APPS = "LIST_APPS"
    SET_LANGUAGE = "SET_LANGUAGE"
    CONFIRM = "CONFIRM"
    CANCEL = "CANCEL"
    DANGEROUS = "DANGEROUS"
    DATE_QUERY = "DATE_QUERY"
    FILE_WRITE = "FILE_WRITE"
    FILE_READ = "FILE_READ"
    FILE_SEARCH = "FILE_SEARCH"
    DATA_DELETE_COLUMN = "DATA_DELETE_COLUMN"
    DATA_DELETE_ROWS = "DATA_DELETE_ROWS"
    DATA_STATS = "DATA_STATS"
    DATA_DASHBOARD = "DATA_DASHBOARD"
    UNDO = "UNDO"
    CONVERSATION_END = "CONVERSATION_END"
    UNKNOWN = "UNKNOWN"


@dataclass
class ParsedCommand:
    intent: Intent
    slots: Dict[str, str] = field(default_factory=dict)
    raw_text: str = ""
    confidence: float = 0.0
    language: str = "en"


@dataclass
class ValidationResult:
    state: ValidationState
    reason: str
    action: str = ""
    resolved_path: Optional[Path] = None
    extra_path: Optional[Path] = None
    app_id: Optional[str] = None
    catalog_app: Optional[object] = None
    close_query: Optional[str] = None
    confirm_prompt: str = ""


class SecurityError(Exception):
    """Raised when a voice-derived action fails policy checks."""


_SKILL_INTENTS = frozenset({
    Intent.DATE_QUERY, Intent.FILE_WRITE, Intent.FILE_READ, Intent.FILE_SEARCH,
    Intent.DATA_DELETE_COLUMN, Intent.DATA_DELETE_ROWS, Intent.DATA_STATS,
    Intent.DATA_DASHBOARD, Intent.UNDO, Intent.CONVERSATION_END,
})


def ensure_workspace() -> Path:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    return WORKSPACE.resolve()


def _is_inside_workspace(path: Path) -> bool:
    root = WORKSPACE.resolve()
    try:
        path.resolve().relative_to(root)
        return True
    except (ValueError, OSError):
        return False


def sanitize_name(name: str, *, allow_extension: bool = True) -> str:
    if name is None:
        raise SecurityError("Missing name.")
    cleaned = name.strip().strip("\"'").replace(" ", "_")
    if not cleaned:
        raise SecurityError("Empty name is not allowed.")
    if len(cleaned) > MAX_NAME_LENGTH:
        raise SecurityError(f"Name exceeds {MAX_NAME_LENGTH} characters.")
    if HIDDEN_OR_SPECIAL.search(cleaned):
        raise SecurityError("Hidden, traversal, or control characters are blocked.")
    if "/" in cleaned or "\\" in cleaned:
        raise SecurityError("Path separators are not allowed in names.")
    if not SAFE_NAME_RE.match(cleaned) or cleaned.endswith("."):
        raise SecurityError("Name contains unsupported characters.")
    if WINDOWS_RESERVED.match(cleaned):
        raise SecurityError("That is a reserved device name.")
    lower = cleaned.lower()
    for fragment in BLOCKED_NAME_FRAGMENTS:
        if fragment in lower:
            raise SecurityError("That name is blocked for safety.")
    if not allow_extension and "." in cleaned:
        raise SecurityError("Folder names may not contain a dot extension.")
    return cleaned


def resolve_workspace_path(name: str, *, must_exist: Optional[bool] = None) -> Path:
    safe = sanitize_name(name)
    root = ensure_workspace()
    candidate = root / safe
    if candidate.is_symlink():
        raise SecurityError("Symbolic links are not allowed.")
    path = candidate.resolve()
    if not _is_inside_workspace(path):
        raise SecurityError("Path escapes the KernalSounder workspace.")
    if must_exist is True and not path.exists():
        raise SecurityError(f"'{safe}' does not exist in the workspace.")
    if must_exist is False and path.exists():
        raise SecurityError(f"'{safe}' already exists.")
    return path


def _normalize_app_key(spoken_app: str) -> str:
    """Normalize ASR text so Arabic aliases (جوجل/جوكل/…) hit the whitelist."""
    try:
        from nlp_engine import match_spoken_app, normalize_speech

        norm = normalize_speech(spoken_app or "")
        hit = match_spoken_app(norm) or match_spoken_app(spoken_app or "")
        if hit:
            return hit
        return norm
    except Exception:
        return (spoken_app or "").strip().lower()


def resolve_app(spoken_app: str) -> str:
    """Map a spoken app phrase to a whitelisted logical app id."""
    key = _normalize_app_key(spoken_app)
    if key in APP_WHITELIST:
        return APP_WHITELIST[key]
    raw = (spoken_app or "").strip().lower()
    if raw in APP_WHITELIST:
        return APP_WHITELIST[raw]
    padded = f" {key} "
    contained = [name for name in APP_WHITELIST if f" {name} " in padded]
    if contained:
        return APP_WHITELIST[max(contained, key=len)]
    # Fuzzy rescue for near-miss Arabic/English ASR (جوكل≈جوجل, gogle≈google).
    try:
        import difflib

        from arabic import has_arabic

        keys = [k for k in APP_WHITELIST if len(k) >= 3]
        if has_arabic(key):
            keys = [k for k in keys if has_arabic(k)] or keys
        close = difflib.get_close_matches(key, keys, n=1, cutoff=0.72)
        if close:
            return APP_WHITELIST[close[0]]
    except Exception:
        pass
    raise SecurityError(f"I couldn't find an app called '{spoken_app}' on this computer.")


def resolve_any_app(spoken_app: str):
    """Curated alias first, then any installed app. Returns (app_id, catalog_entry)."""
    key = _normalize_app_key(spoken_app)
    if not key:
        raise SecurityError("Which app? Say open, then the app name.")
    if key in APP_WHITELIST:
        return APP_WHITELIST[key], None
    raw = (spoken_app or "").strip().lower()
    if raw in APP_WHITELIST:
        return APP_WHITELIST[raw], None
    # Prefer whitelist fuzzy before the slow catalog walk.
    try:
        return resolve_app(spoken_app), None
    except SecurityError:
        pass
    from app_catalog import CATALOG
    from config import IS_LINUX

    # Don't stall voice open/close on a cold catalog (Ubuntu VM .desktop scan).
    CATALOG.wait(1.0 if IS_LINUX else 5.0)
    found = CATALOG.find(key) or CATALOG.find(raw)
    if found is None:
        # "the spotify thing for me" -> try the leading words ("spotify thing", "spotify").
        words = [w for w in key.split() if w not in {"the", "a", "my", "app", "application", "program",
                                                    "thing", "for", "me", "please", "now"}]
        for n in range(min(len(words), 3), 0, -1):
            found = CATALOG.find(" ".join(words[:n]))
            if found is not None:
                break
    if found is not None:
        entry, _score = found
        if entry.denied:
            raise SecurityError(f"{entry.name} is a system tool. I won't open it by voice.")
        return None, entry
    raise SecurityError(f"I couldn't find an app called '{spoken_app}' on this computer.")


def closable_process_names(app_id: str) -> list:
    names = APP_PROCESS_NAMES.get(PLATFORM_KEY, {}).get(app_id, [])
    return [n for n in names if n.lower() not in PROTECTED_PROCESS_NAMES]


def _validate_skill(command: ParsedCommand) -> ValidationResult:
    """Date answers, conversation control and workspace data files (datatools)."""
    intent, slots = command.intent, command.slots
    if intent == Intent.DATE_QUERY:
        return ValidationResult(state=ValidationState.SAFE, reason="Answered from the local clock.",
                                action=f"date_answer({slots.get('kind', 'today')})")
    if intent == Intent.CONVERSATION_END:
        return ValidationResult(state=ValidationState.SAFE, reason="Ends the conversation.",
                                action="conversation_end()")

    import datatools

    try:
        if intent == Intent.UNDO:
            if not datatools.can_undo():
                raise datatools.DataError("There is nothing to undo.")
            return ValidationResult(state=ValidationState.SAFE, reason="Restores the last backup.",
                                    action="undo()")
        path = datatools.resolve_target(slots.get("file", ""), must_exist=intent != Intent.FILE_WRITE)
    except datatools.DataError as exc:
        return ValidationResult(state=ValidationState.BLOCKED, reason=str(exc))
    name = path.name
    if intent == Intent.DATA_DELETE_COLUMN:
        column = slots.get("col", "")
        return ValidationResult(
            state=ValidationState.NEEDS_CONFIRM,
            reason="Changes the file; a backup is kept so it can be undone.",
            action=f"delete_column({name}, {column})",
            resolved_path=path,
            confirm_prompt=f"Delete column {column} from {name}?",
        )
    if intent == Intent.DATA_DELETE_ROWS:
        query = slots.get("query", "")
        return ValidationResult(
            state=ValidationState.NEEDS_CONFIRM,
            reason="Changes the file; a backup is kept so it can be undone.",
            action=f"delete_rows({name}, contains={query!r})",
            resolved_path=path,
            confirm_prompt=f"Delete the rows with {query} from {name}?",
        )
    labels = {
        Intent.FILE_WRITE: ("Appends text; a backup is kept.", f"append_text({name})"),
        Intent.FILE_READ: ("Read-only.", f"read({name})"),
        Intent.FILE_SEARCH: ("Read-only.", f"search({name}, {slots.get('query', '')!r})"),
        Intent.DATA_STATS: ("Read-only.", f"stats({name}, {slots.get('col', 'all')})"),
        Intent.DATA_DASHBOARD: ("Writes an HTML report next to the data.", f"dashboard({name})"),
    }
    reason, action = labels[intent]
    return ValidationResult(state=ValidationState.SAFE, reason=reason, action=action, resolved_path=path)


def validate(command: ParsedCommand) -> ValidationResult:
    """
    Map a parsed intent to a frozen, pre-defined action.

    Returns BLOCKED / NEEDS_CONFIRM / SAFE / ERROR. The executor only acts on
    SAFE (or user-confirmed) results and never sees command.raw_text.
    """
    intent = command.intent
    slots = command.slots

    try:
        if intent in _SKILL_INTENTS:
            return _validate_skill(command)

        if intent == Intent.DANGEROUS:
            return ValidationResult(
                state=ValidationState.BLOCKED,
                reason=slots.get("reason") or "That request is not allowed.",
                action="(refused by the safety guard)",
            )

        if intent == Intent.UNKNOWN:
            return ValidationResult(
                state=ValidationState.ERROR,
                reason=(
                    "Command not recognized. You can ask me to list files, "
                    "open the browser, or show cpu usage."
                ),
            )

        if intent in (Intent.HELP, Intent.LIST_APPS):
            label = "app catalog" if intent == Intent.LIST_APPS else "voice help"
            return ValidationResult(
                state=ValidationState.SAFE,
                reason="Help only speaks; nothing is executed.",
                action=f"speak({label})",
            )

        if intent == Intent.SET_LANGUAGE:
            lang = (slots.get("language") or "auto").strip().lower()
            if lang not in {"auto", "en", "ar"}:
                raise SecurityError("Language must be english, arabic, or auto.")
            return ValidationResult(
                state=ValidationState.SAFE,
                reason="Speech language mode only; nothing is executed on disk.",
                action=f"set_language({lang})",
            )

        if intent == Intent.LIST_FILES:
            root = ensure_workspace()
            return ValidationResult(
                state=ValidationState.SAFE,
                reason="Listing is confined to the workspace.",
                action="list_dir(<workspace>)",
                resolved_path=root,
            )

        if intent == Intent.CREATE_FILE:
            path = resolve_workspace_path(slots.get("name", ""), must_exist=False)
            return ValidationResult(
                state=ValidationState.SAFE,
                reason="New empty file inside the workspace.",
                action=f"create_file({path.name})",
                resolved_path=path,
            )

        if intent == Intent.CREATE_FOLDER:
            path = resolve_workspace_path(slots.get("name", ""), must_exist=False)
            return ValidationResult(
                state=ValidationState.SAFE,
                reason="New folder inside the workspace.",
                action=f"create_folder({path.name})",
                resolved_path=path,
            )

        if intent == Intent.RENAME_FILE:
            src = resolve_workspace_path(slots.get("source", ""), must_exist=True)
            dst = resolve_workspace_path(slots.get("destination", ""), must_exist=False)
            if src == dst:
                raise SecurityError("Source and destination are the same.")
            return ValidationResult(
                state=ValidationState.SAFE,
                reason="Rename stays inside the workspace and never overwrites.",
                action=f"rename({src.name} -> {dst.name})",
                resolved_path=src,
                extra_path=dst,
            )

        if intent == Intent.DELETE_FILE:
            path = resolve_workspace_path(slots.get("name", ""), must_exist=True)
            if path.is_dir():
                action = f"remove_empty_folder({path.name})"
                extra = " Empty folders only. Recursive delete is forbidden."
            else:
                action = f"delete_file({path.name})"
                extra = ""
            return ValidationResult(
                state=ValidationState.NEEDS_CONFIRM,
                reason="Delete requires explicit confirmation." + extra,
                action=action,
                resolved_path=path,
            )

        if intent == Intent.OPEN_APP:
            app_id, entry = resolve_any_app(slots.get("app", ""))
            if entry is not None:
                return ValidationResult(
                    state=ValidationState.SAFE,
                    reason="Installed app, launched as the normal user (never elevated).",
                    action=f"launch_installed({entry.name})",
                    catalog_app=entry,
                )
            return ValidationResult(
                state=ValidationState.SAFE,
                reason="Application is on the launch whitelist.",
                action=f"launch({app_id})",
                app_id=app_id,
            )

        if intent == Intent.CLOSE_APP:
            spoken = slots.get("app", "")
            try:
                app_id, entry = resolve_any_app(spoken)
            except SecurityError as exc:
                if not spoken.strip() or "system tool" in str(exc):
                    raise
                app_id, entry = None, None
            if app_id is not None and not closable_process_names(app_id):
                raise SecurityError("That app is part of the system and cannot be closed by voice.")
            label = app_id or (entry.name if entry is not None else spoken)
            return ValidationResult(
                state=ValidationState.SAFE,
                reason="Close is limited to your own, non-system processes.",
                action=f"terminate({label})",
                app_id=app_id,
                catalog_app=entry,
                close_query=spoken,
            )

        if intent == Intent.SHOW_PROCESSES:
            return ValidationResult(
                state=ValidationState.SAFE,
                reason="Read-only process snapshot.",
                action="process_snapshot(top by cpu)",
            )

        if intent == Intent.SHOW_USAGE:
            return ValidationResult(
                state=ValidationState.SAFE,
                reason="Read-only CPU, RAM and disk snapshot.",
                action="usage_snapshot(cpu, ram, disk)",
            )

        return ValidationResult(
            state=ValidationState.BLOCKED,
            reason="Intent is not in the executable whitelist.",
        )
    except SecurityError as exc:
        return ValidationResult(state=ValidationState.BLOCKED, reason=str(exc))
    except Exception as exc:
        return ValidationResult(
            state=ValidationState.ERROR,
            reason=f"Validation failed: {exc}",
        )
