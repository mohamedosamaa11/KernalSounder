"""
KernalSounder — online understanding, with the offline path as fallback.

Two layers, tried in this order:

1. Gemini (optional, needs a free API key in KS_GEMINI_API_KEY / GEMINI_API_KEY):
   the recorded audio goes straight to Gemini with the list of allowed intents,
   installed apps and workspace files; it returns the transcript AND a
   structured command (intent + slots) as JSON. Handles Egyptian Arabic,
   English, both mixed in one sentence, slang and broken grammar.
   The model name is discovered from the account's model list (newest Flash),
   so it does not go stale; KS_GEMINI_MODEL overrides it.

2. Google Web Speech (free, no key): the same audio is sent twice in parallel,
   once as Egyptian Arabic and once as English. The transcript that turns into
   a real command wins (Google's own confidence is not usable for this: the
   English model returns confident nonsense for Arabic speech).

If the network is down, the caller falls back to offline Whisper. Nothing
here executes anything: results go through guard.py and security.validate()
exactly like typed or offline commands.
"""

from __future__ import annotations

import base64
import concurrent.futures as cf
import io
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from config import BASE_DIR, GOOGLE_STT_ARABIC, SAMPLE_RATE

_LOG = logging.getLogger(__name__)
_GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
_MODEL_CACHE = BASE_DIR / "models" / "gemini_model.json"
_OFFLINE_BACKOFF_SEC = 45.0

INTENT_SPEC = {
    "LIST_FILES": "list the workspace files",
    "CREATE_FILE": "slots: name",
    "CREATE_FOLDER": "slots: name",
    "RENAME_FILE": "slots: source, destination",
    "DELETE_FILE": "slots: name (a file in the workspace)",
    "OPEN_APP": "slots: app (an installed app name, in English as installed)",
    "CLOSE_APP": "slots: app",
    "SHOW_PROCESSES": "",
    "SHOW_USAGE": "cpu / ram / disk",
    "HELP": "",
    "LIST_APPS": "",
    "SET_LANGUAGE": "slots: language = en | ar | auto",
    "DATE_QUERY": "slots: kind = today | time | days_until | days_since | date_of | weekday_of, "
                  "when = the date in English words or YYYY-MM-DD (empty for today/time)",
    "FILE_WRITE": "slots: text (exactly what to write, keep the user's language), file",
    "FILE_READ": "slots: file",
    "FILE_SEARCH": "slots: query, file",
    "DATA_STATS": "slots: file, optional col (column), optional op = sum | mean | max | min | count",
    "DATA_DELETE_COLUMN": "slots: col, file",
    "DATA_DELETE_ROWS": "slots: query, file",
    "DATA_DASHBOARD": "slots: file",
    "UNDO": "",
    "CONFIRM": "yes / confirm",
    "CANCEL": "no / cancel",
    "CONVERSATION_END": "bye / thanks / that's all",
    "UNKNOWN": "anything else, including chit-chat and requests you cannot map",
}


@dataclass
class CloudResult:
    text: str = ""
    language: str = ""
    intent: Optional[str] = None
    slots: Dict[str, str] = field(default_factory=dict)
    confidence: float = 0.0
    source: str = ""
    ms: float = 0.0


class OfflineError(Exception):
    """No usable network connection."""


class GeminiHTTPError(RuntimeError):
    def __init__(self, code: int, detail: str) -> None:
        super().__init__(f"Gemini HTTP {code}: {detail}")
        self.code = code


def _windows_user_env(name: str) -> str:
    """A key saved with setx is not in the environment of programs that were already
    running; read it from the user's saved variables (HKCU, key "Environment") instead."""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            value, _ = winreg.QueryValueEx(key, name)
            return str(value or "")
    except (ImportError, OSError):
        return ""


def gemini_key() -> str:
    for name in ("KS_GEMINI_API_KEY", "GEMINI_API_KEY"):
        value = os.environ.get(name) or _windows_user_env(name)
        if value.strip():
            return value.strip()
    return ""


def _wav_bytes(audio: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(np.asarray(audio, dtype=np.int16).tobytes())
    return buf.getvalue()


def _http_json(url: str, payload: Optional[dict], key: str, timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET")
    req.add_header("Content-Type", "application/json")
    req.add_header("x-goog-api-key", key)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise GeminiHTTPError(exc.code, detail) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise OfflineError(str(exc)) from exc


def _version_key(name: str):
    m = re.search(r"gemini-(\d+)(?:\.(\d+))?", name)
    return (int(m.group(1)), int(m.group(2) or 0)) if m else (0, 0)


def gemini_candidates(names: Sequence[str]) -> List[str]:
    """Order to try models in. Lite first: commands are short, and in testing the Lite
    models answered in ~1.4 s while the newest full Flash was overloaded (503) or
    allowed only 5 requests per minute on the free tier (429)."""
    bare = [n.split("/")[-1] for n in names]
    bad = re.compile(r"tts|image|live|embedding|audio-dialog|native-audio|computer|robotics|omni")
    usable = [n for n in bare if "flash" in n and not bad.search(n)]
    stable = [n for n in usable if not re.search(r"preview|exp", n)]
    lite = sorted((n for n in stable if "lite" in n and "latest" not in n), key=_version_key, reverse=True)
    full = sorted((n for n in stable if "lite" not in n and "latest" not in n), key=_version_key, reverse=True)
    order = []
    if "gemini-flash-lite-latest" in usable:
        order.append("gemini-flash-lite-latest")
    order += lite[:2]
    if "gemini-flash-latest" in usable:
        order.append("gemini-flash-latest")
    order += full[:2]
    order += [n for n in usable if n not in order]
    seen, out = set(), []
    for n in order:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def pick_gemini_model(names: Sequence[str]) -> Optional[str]:
    """Newest general Flash model that accepts audio (no tts/image/live/embedding variants)."""
    bad = re.compile(r"tts|image|live|embedding|audio-dialog|native-audio|thinking|exp|preview|computer|robotics")
    flash = [n.split("/")[-1] for n in names
             if re.search(r"gemini-[\d.]+-flash(?:-lite)?(?:-\d+)?$", n.split("/")[-1]) and not bad.search(n)]
    if not flash:
        flash = [n.split("/")[-1] for n in names if "flash" in n and not bad.search(n)]
    if not flash:
        relaxed = re.compile(r"tts|image|live|embedding|audio-dialog|native-audio|computer|robotics")
        flash = [n.split("/")[-1] for n in names if "flash" in n and not relaxed.search(n)]
    if not flash:
        return None
    full = [n for n in flash if "lite" not in n]
    return sorted(full or flash, key=_version_key)[-1]


def build_prompt(apps: Sequence[str], files: Sequence[str]) -> str:
    intents = "\n".join(f"- {k}: {v}" if v else f"- {k}" for k, v in INTENT_SPEC.items())
    return (
        "You turn a spoken request to a desktop voice assistant called Nova into ONE command.\n"
        "The speaker may use Egyptian Arabic, English, or both mixed in one sentence, slang, and "
        "broken grammar. Ignore a leading wake phrase like 'hey nova' / 'يا نوفا'.\n"
        "Return ONLY JSON: {\"transcript\": verbatim words as spoken (Arabic in Arabic script, English "
        "in Latin), \"language\": \"ar\"|\"en\"|\"mixed\", \"intent\": one of the intents below, "
        "\"slots\": {...}, \"confidence\": 0..1}.\n"
        "Never add words that were not spoken and never translate: a name or text said in English "
        "stays English in Latin letters (\"report\", \"notes\"), Arabic stays Arabic.\n"
        "Rules: use English names for apps (\"سبوتيفاي\" -> \"spotify\"); for files and columns use the "
        "exact names from the lists when one matches what was said (\"ديمو سيلز\" -> \"demo_sales.csv\"); "
        "keep file text in the user's language; if the request is dangerous (system files, formatting, "
        "admin rights, shutdown) or not in the list, use UNKNOWN. Never invent other intents.\n"
        f"Intents:\n{intents}\n"
        f"Installed apps: {', '.join(list(apps)[:80]) or '(unknown)'}\n"
        f"Workspace files: {', '.join(list(files)[:60]) or '(none)'}\n"
    )


class CloudSpeech:
    """Thread-safe; one instance per app. Never raises from understand()."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._offline_until = 0.0
        self._forced_model: Optional[str] = os.environ.get("KS_GEMINI_MODEL") or None
        self._model_names: Optional[List[str]] = None
        self._cooldown: Dict[str, float] = {}
        self.model_in_use = ""
        self._pool = cf.ThreadPoolExecutor(max_workers=4, thread_name_prefix="ks-cloud")
        self.last_error = ""

    @property
    def online(self) -> bool:
        return time.monotonic() >= self._offline_until

    def _mark_offline(self, why: str) -> None:
        self._offline_until = time.monotonic() + _OFFLINE_BACKOFF_SEC
        self.last_error = why
        _LOG.warning("Cloud speech offline for %.0fs: %s", _OFFLINE_BACKOFF_SEC, why)

    # -- Gemini ---------------------------------------------------------------
    def _gemini_candidates(self, key: str) -> List[str]:
        """Models to try, best first. The account's list is read once per day."""
        if self._forced_model:
            return [self._forced_model]
        with self._lock:
            names = self._model_names
            if names is None:
                try:
                    cached = json.loads(_MODEL_CACHE.read_text(encoding="utf-8"))
                    if time.time() - cached.get("at", 0) < 86400 and cached.get("names"):
                        names = cached["names"]
                except (OSError, ValueError):
                    names = None
            if names is None:
                listing = _http_json(f"{_GEMINI_BASE}/models?pageSize=200", None, key, timeout=8)
                names = [m.get("name", "").split("/")[-1] for m in listing.get("models", [])
                         if "generateContent" in m.get("supportedGenerationMethods", [])]
                try:
                    _MODEL_CACHE.parent.mkdir(parents=True, exist_ok=True)
                    _MODEL_CACHE.write_text(json.dumps({"names": names, "at": time.time()}), encoding="utf-8")
                except OSError:
                    pass
            self._model_names = names
        return gemini_candidates(names)

    def _cooling(self, model: str) -> bool:
        return time.monotonic() < self._cooldown.get(model, 0.0)

    def gemini(self, audio: np.ndarray, apps: Sequence[str], files: Sequence[str],
               timeout: float = 6.0, max_models: int = 2) -> CloudResult:
        """Try the best available models; a busy, over-quota or retired model is skipped
        for a while (503: 30 s, 429: 65 s, 404/403: for this session)."""
        key = gemini_key()
        if not key:
            raise RuntimeError("no Gemini key")
        started = time.monotonic()
        payload = {
            "contents": [{"role": "user", "parts": [
                {"text": build_prompt(apps, files)},
                {"inline_data": {"mime_type": "audio/wav",
                                 "data": base64.b64encode(_wav_bytes(audio)).decode("ascii")}},
            ]}],
            "generationConfig": {"temperature": 0, "response_mime_type": "application/json"},
        }
        tried = 0
        last: Optional[Exception] = None
        for model in self._gemini_candidates(key):
            if self._cooling(model):
                continue
            if tried >= max_models:
                break
            tried += 1
            try:
                data = _http_json(f"{_GEMINI_BASE}/models/{model}:generateContent", payload, key, timeout)
            except OfflineError as exc:
                if "timed out" not in str(exc).lower():
                    raise
                # A slow model is not an offline computer: pause it briefly, keep going.
                self._cooldown[model] = time.monotonic() + 20.0
                _LOG.info("Gemini %s timed out; paused 20s", model)
                last = exc
                break
            except GeminiHTTPError as exc:
                pause = {503: 30.0, 500: 20.0, 429: 65.0}.get(exc.code, 10 ** 9 if exc.code in (403, 404) else 15.0)
                self._cooldown[model] = time.monotonic() + pause
                _LOG.info("Gemini %s unavailable (HTTP %s); paused %.0fs", model, exc.code, min(pause, 3600))
                last = exc
                continue
            result = parse_gemini_response(data, (time.monotonic() - started) * 1000)
            result.source = f"gemini:{model}"
            self.model_in_use = model
            return result
        raise last or RuntimeError("all Gemini models are paused")

    # -- Google Web Speech (free) ----------------------------------------------
    def _google_one(self, audio: np.ndarray, language: str) -> str:
        import speech_recognition as sr

        data = sr.AudioData(np.asarray(audio, dtype=np.int16).tobytes(), SAMPLE_RATE, 2)
        try:
            result = sr.Recognizer().recognize_google(data, language=language, show_all=True)
        except sr.RequestError as exc:
            raise OfflineError(str(exc)) from exc
        except sr.UnknownValueError:
            return ""
        if not result or not isinstance(result, dict) or not result.get("alternative"):
            return ""
        return str(result["alternative"][0].get("transcript", "")).strip()

    def google_dual(self, audio: np.ndarray, timeout: float = 8.0) -> CloudResult:
        """Egyptian Arabic and English in parallel; the one that parses into a command wins."""
        from nlp_engine import parse_command

        started = time.monotonic()
        fut_ar = self._pool.submit(self._google_one, audio, GOOGLE_STT_ARABIC)
        fut_en = self._pool.submit(self._google_one, audio, "en-US")
        try:
            ar, en = fut_ar.result(timeout=timeout), fut_en.result(timeout=timeout)
        except cf.TimeoutError as exc:
            raise OfflineError("Google speech timed out") from exc
        ms = (time.monotonic() - started) * 1000
        return choose_transcript(ar, en, parse_command, ms)

    # -- entry point ----------------------------------------------------------
    def understand(self, audio: np.ndarray, apps: Sequence[str] = (), files: Sequence[str] = ()) -> Optional[CloudResult]:
        """Best online result, or None when offline (caller then uses Whisper)."""
        if not self.online:
            return None
        if gemini_key():
            # Google runs at the same time, so a Gemini failure costs no extra wait.
            hedge = self._pool.submit(self.google_dual, audio)
            try:
                result = self.gemini(audio, apps, files)
                if result.text or result.intent:
                    hedge.cancel()
                    return result
            except Exception as exc:
                self.last_error = f"Gemini failed: {exc}"
                _LOG.warning(self.last_error)
            try:
                return hedge.result(timeout=10)
            except (OfflineError, cf.TimeoutError) as exc:
                self._mark_offline(str(exc))
                return None
            except Exception as exc:
                self.last_error = f"Google speech failed: {exc}"
                _LOG.warning(self.last_error)
                return None
        try:
            return self.google_dual(audio)
        except OfflineError as exc:
            self._mark_offline(str(exc))
            return None
        except Exception as exc:
            self.last_error = f"Google speech failed: {exc}"
            _LOG.warning(self.last_error)
            return None


def _loads_lenient(text: str) -> dict:
    """json.loads, repairing the stray backslashes models sometimes emit."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        fixed = re.sub(r"\\u(?![0-9a-fA-F]{4})", r"\\\\u", text)
        fixed = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", fixed)
        try:
            return json.loads(fixed)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", fixed, re.S)
            if m:
                return json.loads(m.group(0))
            raise


def parse_gemini_response(data: dict, ms: float = 0.0) -> CloudResult:
    """Read Gemini's JSON answer. Unknown intents become UNKNOWN; slots are strings only."""
    from security import Intent

    try:
        text = data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("Gemini returned no content")
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?|```$", "", text).strip()
    obj = _loads_lenient(text)
    intent = str(obj.get("intent") or "UNKNOWN").strip().upper()
    if intent not in Intent.__members__ or intent == "DANGEROUS":
        intent = "UNKNOWN"
    slots = {str(k): str(v) for k, v in (obj.get("slots") or {}).items()
             if v is not None and str(v).strip() and isinstance(v, (str, int, float))}
    try:
        confidence = float(obj.get("confidence", 0.8))
    except (TypeError, ValueError):
        confidence = 0.8
    language = str(obj.get("language") or "").lower()
    return CloudResult(text=str(obj.get("transcript") or "").strip(),
                       language="ar" if language in {"ar", "mixed"} else "en",
                       intent=intent, slots=slots, confidence=max(0.0, min(1.0, confidence)),
                       source="gemini", ms=ms)


def choose_transcript(ar: str, en: str, parse, ms: float = 0.0) -> CloudResult:
    """Pick between the Egyptian-Arabic and English transcripts of the same audio."""
    def known(text: str) -> bool:
        if not text:
            return False
        p = parse(text)
        return p.intent.value not in ("UNKNOWN",) and p.confidence >= 0.45

    ar_ok, en_ok = known(ar), known(en)
    arabic_letters = len(re.findall(r"[؀-ۿ]", ar))
    if ar_ok and not en_ok:
        pick = ("ar", ar)
    elif en_ok and not ar_ok:
        pick = ("en", en)
    elif ar_ok and en_ok:
        pick = ("en", en) if len(en.split()) > len(ar.split()) + 1 else ("ar", ar)
    elif ar and arabic_letters >= 4 and len(ar.split()) >= 2:
        pick = ("ar", ar)
    else:
        pick = ("en", en) if en else ("ar", ar)
    return CloudResult(text=pick[1], language=pick[0], source=f"google-{pick[0]}", ms=ms)
