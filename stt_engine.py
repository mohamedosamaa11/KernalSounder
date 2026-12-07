"""
KernalSounder — speech-to-text.

Default backend: faster-whisper (CTranslate2, int8) running offline.

With KS_STT_LANGUAGE=auto (default) one multilingual decode with language=None
detects EN/AR. A second Arabic-locked decode runs only when the detect
probability sits between STT_LANG_MIN_PROB and STT_LANG_HIGH_PROB. Confident
detections cost exactly one decode. Below the low threshold the result is
marked uncertain so the app asks the user to repeat.

Optional backend: Google Web Speech through SpeechRecognition (needs internet).
Both receive the same 16 kHz int16 audio from audio.MicStream.
"""

from __future__ import annotations

import lean_runtime  # noqa: F401

import difflib
import logging
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple, Union

import numpy as np

from arabic import has_arabic
from config import (
    SAMPLE_RATE,
    STT_BACKEND,
    STT_LANG_HIGH_PROB,
    STT_LANG_MIN_PROB,
    STT_LANGUAGE,
    STT_NETWORK_ERROR,
    STT_PAD_SEC,
    STT_VOCAB_PROMPT,
    STT_VOCAB_PROMPT_AR,
    WHISPER_BEAM_SIZE,
    WHISPER_BEST_OF,
    WHISPER_COMPUTE_TYPE,
    WHISPER_DIR,
    WHISPER_MODEL,
    WHISPER_MODEL_AR_FALLBACK,
    WHISPER_MODEL_EN,
    WHISPER_THREADS,
)

_LOG = logging.getLogger(__name__)


class STTNetworkError(Exception):
    """Raised when the cloud recognizer cannot be reached."""


@dataclass
class TranscriptionResult:
    """Transcript plus language metadata. Behaves like a string for old callers."""

    text: str = ""
    language: Optional[str] = None
    language_probability: float = 0.0
    uncertain: bool = False
    decode_count: int = 0

    def __str__(self) -> str:
        return self.text

    def __bool__(self) -> bool:
        return bool(self.text) and not self.uncertain

    def strip(self, *args, **kwargs) -> str:
        return self.text.strip(*args, **kwargs)

    def lower(self) -> str:
        return self.text.lower()


def _base_vocab_prompt(language: Optional[str]) -> str:
    lang = (language or "en").lower()
    if lang.startswith("ar"):
        return STT_VOCAB_PROMPT_AR
    return STT_VOCAB_PROMPT


def _tokenize_words(text: str) -> List[str]:
    """Split into words keeping Latin and Arabic letters (Unicode-aware)."""
    cleaned = re.sub(r"[^\w\s]", " ", (text or "").lower(), flags=re.UNICODE)
    return [w for w in cleaned.split() if w]


_PROMPT_WORDS = _tokenize_words(STT_VOCAB_PROMPT)


def _looks_like_prompt_echo(text: str, prompt: str = STT_VOCAB_PROMPT) -> bool:
    words = _tokenize_words(text)
    if len(words) < 6:
        return False
    if has_arabic(text) and len(words) < 10:
        return False
    joined = " ".join(words)
    prompt_words = " ".join(_tokenize_words(prompt))
    if has_arabic(prompt):
        base_words = " ".join(_tokenize_words(STT_VOCAB_PROMPT_AR))
    else:
        base_words = " ".join(_PROMPT_WORDS)
    return joined in prompt_words or joined in base_words


def _faster_whisper_available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


_FASTER_WHISPER_HINT = (
    "faster-whisper is not installed. In the app venv run: "
    "pip install -r requirements.txt"
)


def _skip_pyav() -> None:
    """faster-whisper imports PyAV (FFmpeg) only to decode audio files; we pass raw
    arrays, so a placeholder module saves ~10 MB of RAM. Real PyAV wins if loaded."""
    import sys
    import types

    if "av" in sys.modules:
        return
    placeholder = types.ModuleType("av")

    def __getattr__(name):
        raise ImportError("PyAV is not loaded; KernalSounder only transcribes raw audio arrays.")

    placeholder.__getattr__ = __getattr__
    sys.modules["av"] = placeholder


def _normalize_lang_code(code: Optional[str]) -> Optional[str]:
    if not code:
        return None
    code = code.lower().strip()
    if code.startswith("ar"):
        return "ar"
    if code.startswith("en"):
        return "en"
    return code


def _is_english_only_model(name: str) -> bool:
    base = Path(name).name.lower()
    return base.endswith(".en") or ".en." in base or base.endswith(".en/")


def _mean_logprob(segments: Any) -> float:
    vals = [float(getattr(seg, "avg_logprob", -1.0) or -1.0) for seg in (segments or [])]
    if not vals:
        return -1.0
    return sum(vals) / len(vals)


def _arabic_letter_count(text: str) -> int:
    return len(re.findall(r"[\u0600-\u06FF]", text or ""))


def _arabic_word_count(text: str) -> int:
    return sum(1 for w in _tokenize_words(text) if has_arabic(w))


def _candidate_score(text: str, language: str, logprob: float, prompt: str) -> float:
    """Logprob-first score. Forced-language AR always emits Arabic script, so script
    alone must never outrank a solid English transcript."""
    cleaned = (text or "").strip()
    if not cleaned or _looks_like_prompt_echo(cleaned, prompt):
        return -999.0
    words = _tokenize_words(cleaned)
    if language == "ar":
        letters = _arabic_letter_count(cleaned)
        if letters < 3:
            return -200.0
        # Substance beats single-token forced-language hallucinations.
        substance = min(_arabic_word_count(cleaned), 4) * 0.08 + min(letters, 12) * 0.01
        return logprob + substance
    if has_arabic(cleaned):
        return -200.0
    if not words:
        return -200.0
    return logprob + min(len(words), 6) * 0.05


_AR_OPEN_HINT = re.compile(r"(?:^|[\s.,])(?:افتح|افتحلي|شغل|هات)\b")
_AR_CLOSE_HINT = re.compile(r"(?:^|[\s.,])(?:اقفل|قفل|سد)\b")
_EN_OPEN_HINT = re.compile(r"\b(?:open|launch|start)\b", re.I)
_EN_CLOSE_HINT = re.compile(r"\b(?:close|quit|kill|exit)\b", re.I)


def _command_polarity(text: str) -> Optional[str]:
    """Return 'open' | 'close' | None from a short command transcript."""
    t = (text or "").strip()
    if not t:
        return None
    if _AR_CLOSE_HINT.search(t) or _EN_CLOSE_HINT.search(t):
        return "close"
    if _AR_OPEN_HINT.search(t) or _EN_OPEN_HINT.search(t):
        return "open"
    return None


def _safe_ar_refine(probe: str, refined: str) -> str:
    """Keep probe when a vocab prompt flips اقفل→افتح (or the reverse)."""
    if not refined:
        return probe
    probe_pol = _command_polarity(probe)
    refined_pol = _command_polarity(refined)
    if probe_pol and refined_pol and probe_pol != refined_pol:
        _LOG.info(
            "STT AR refine rejected verb flip %s→%s (kept %r, dropped %r)",
            probe_pol, refined_pol, probe, refined,
        )
        return probe
    # Prefer probe if it already has a clear open/close verb.
    if probe_pol and not refined_pol:
        return probe
    return refined


def _prefer_arabic(en_text: str, en_score: float, en_lp: float,
                   ar_text: str, ar_score: float, ar_lp: float) -> bool:
    """English is the default. Arabic wins only with real script + competitive quality."""
    if ar_score <= -100:
        return False
    letters = _arabic_letter_count(ar_text)
    words = _arabic_word_count(ar_text)
    en_ok = en_score > -100 and bool((en_text or "").strip())
    if not en_ok:
        return letters >= 3
    # Reject thin AR hallucinations when English heard something usable.
    if letters < 5 and words < 2:
        return False
    # Need a clear logprob edge — forced AR + prompt used to invent confident junk.
    return ar_lp >= en_lp + 0.15 or (words >= 2 and letters >= 6 and ar_lp >= en_lp - 0.05)


class STTEngine:
    def __init__(self, backend: str = STT_BACKEND, model: str = WHISPER_MODEL,
                 on_status: Optional[Callable[[str], None]] = None) -> None:
        self.backend = backend
        self.model_name = model
        self.model_name_en = WHISPER_MODEL_EN
        self.language = (STT_LANGUAGE or "auto").lower()
        self._on_status = on_status
        self._model = None          # multilingual (handles EN+AR) or locked-en model
        self._model_en = None       # optional English-only when language=en
        self._load_lock = threading.Lock()
        self.ready = threading.Event()
        self.last_error: Optional[str] = None
        self.model_source: str = ""
        self.model_origin: str = ""  # local | download | deferred
        self.model_source_en: str = ""
        self.device: str = "cpu"
        self.compute_type: str = WHISPER_COMPUTE_TYPE
        self.bilingual: bool = False
        self._prompt = _base_vocab_prompt("en" if self.language == "auto" else self.language)
        self._app_names: List[str] = []
        self._last_language: Optional[str] = None
        self._last_decode_count: int = 0

    def set_app_names(self, names: List[str]) -> None:
        """Bias recognition toward the installed apps and the personal vocabulary."""
        self._app_names = list(names)
        self._prompt = self._build_prompt(self._prompt_language())

    def set_language(self, language: str) -> str:
        """Switch speech mode to auto|en|ar instantly — never load models here.

        Model download/load happens on the next listen (ensure_for_listen). Loading
        on the Tk click used to freeze Ubuntu VMs and blow up if faster-whisper
        was missing.
        """
        mode = (language or "auto").strip().lower()
        if mode not in {"auto", "en", "ar"}:
            mode = "auto"
        previous = self.language
        self.language = mode
        if mode in {"auto", "ar"}:
            self.bilingual = True
        self._prompt = self._build_prompt(self._prompt_language())
        _LOG.info("STT language mode set to %s (was %s)", mode, previous)
        return mode

    def _ensure_models_for_mode(self, mode: str) -> None:
        """Load only what the mode needs (called from listen / prewarm, not UI)."""
        if mode == "auto":
            self.bilingual = True
            # Keep lazy until ensure_for_listen / first utterance.
            return
        if mode == "ar":
            self._ensure_multilingual(reason="language=ar")
            return
        if mode == "en":
            self._ensure_english(reason="language=en")

    def _has_multilingual(self) -> bool:
        return self._model is not None and not _is_english_only_model(self.model_name)

    def _load_multilingual_unlocked(self, reason: str) -> None:
        """Caller must hold _load_lock."""
        if self._has_multilingual():
            return
        started = time.monotonic()
        if self._model is not None and _is_english_only_model(self.model_name):
            self._model = None
        if not self.model_name or _is_english_only_model(self.model_name):
            self.model_name = (
                WHISPER_MODEL if not _is_english_only_model(WHISPER_MODEL)
                else WHISPER_MODEL_AR_FALLBACK
            )
        self._status(f"Loading speech model ({self.model_name})…")
        self._load_ar_model()
        self._warm(self._model, None)
        ms = (time.monotonic() - started) * 1000
        _LOG.info(
            "MODEL_LOAD multilingual name=%s origin=%s reason=%s took=%.0fms",
            self.model_name, self.model_origin, reason, ms,
        )
        print(
            f"MODEL_LOAD multilingual name={self.model_name} "
            f"origin={self.model_origin} reason={reason} took={ms:.0f}ms",
            flush=True,
        )

    def _ensure_multilingual(self, reason: str = "utterance") -> None:
        """Load the multilingual model once and keep it."""
        with self._load_lock:
            self._load_multilingual_unlocked(reason)

    def is_model_ready(self) -> bool:
        """True when a decode model is already in memory (no first-utterance stall)."""
        if self.backend != "whisper":
            return self.ready.is_set()
        if self.language == "auto":
            return self._has_multilingual()
        if self.language == "en":
            return (
                self._model_en is not None
                or self._has_multilingual()
                or (self._model is not None and _is_english_only_model(self.model_name))
            )
        return self._has_multilingual()

    def ensure_for_listen(self) -> None:
        """Block until the speech model can decode. Call before opening the mic window."""
        if self.backend != "whisper":
            if not self.ready.is_set() and not self.load():
                raise RuntimeError(self.last_error or "Speech recognition is unavailable.")
            return
        if not _faster_whisper_available():
            if self._google_available():
                self.backend = "google"
                self.ready.set()
                _LOG.warning("%s — falling back to Google speech", _FASTER_WHISPER_HINT)
                return
            raise RuntimeError(_FASTER_WHISPER_HINT)
        try:
            if self.language == "en":
                self._ensure_english(reason="pre-listen")
            else:
                self._ensure_multilingual(reason="pre-listen")
        except ImportError as exc:
            raise RuntimeError(_FASTER_WHISPER_HINT) from exc
        except Exception as exc:
            msg = str(exc)
            if "faster_whisper" in msg or "No module named" in msg:
                raise RuntimeError(_FASTER_WHISPER_HINT) from exc
            raise
        self.ready.set()

    def _ensure_english(self, reason: str = "language=en") -> None:
        """English-locked mode: prefer base.en, else multilingual locked to en."""
        with self._load_lock:
            if self._model_en is not None or (
                self._model is not None and _is_english_only_model(self.model_name)
            ):
                return
            if self._has_multilingual():
                return
            started = time.monotonic()
            en_name, en_source, en_origin = self._resolve_named_source(self.model_name_en)
            self.model_name_en = en_name
            self.model_source_en = en_source
            self._status(f"Loading English speech model ({en_name})…")
            try:
                self._model_en = self._make_whisper(en_source)
                self._warm(self._model_en, "en")
                if self._model is None:
                    self._model = self._model_en
                    self.model_name = en_name
                    self.model_source = en_source
                    self.model_origin = en_origin
                    self.bilingual = False
                ms = (time.monotonic() - started) * 1000
                _LOG.info(
                    "MODEL_LOAD english name=%s origin=%s reason=%s took=%.0fms",
                    en_name, en_origin, reason, ms,
                )
            except Exception as exc:
                _LOG.warning("English model failed (%s); falling back to multilingual", exc)
                self._load_multilingual_unlocked(f"{reason}-fallback")

    def _prompt_language(self) -> str:
        if self.language == "auto":
            return self._last_language or "en"
        return self.language

    def _build_prompt(self, language: Optional[str] = None) -> str:
        from vocabulary import load_vocabulary

        lang = language or self._prompt_language()
        apps = sorted({n for n in self._app_names
                       if len(n) <= 24 and not re.search(r"[\d()&]", n)}, key=len)
        words = ", ".join(load_vocabulary())
        vocab_prompt = _base_vocab_prompt(lang)
        tail = (f"Names: {words}. " if words else "") + vocab_prompt
        tokenizer = getattr(self._active_model(lang), "hf_tokenizer", None)

        def size(text: str) -> int:
            if tokenizer is None:
                return len(text) // 4
            return len(tokenizer.encode(" " + text).ids)

        budget = 120 if (lang or "").startswith("ar") else 210
        if self.language == "auto" and language is None:
            budget = 150
        while apps and size("Apps: " + ", ".join(apps) + ". " + tail) > budget:
            apps.pop()
        return ("Apps: " + ", ".join(apps) + ". " + tail) if apps else tail

    def _active_model(self, language: Optional[str] = None):
        lang = (language or self._prompt_language() or "en").lower()
        if lang.startswith("en") and self._model_en is not None:
            return self._model_en
        return self._model

    def _status(self, text: str) -> None:
        if self._on_status:
            self._on_status(text)

    def describe(self) -> str:
        if self.backend == "whisper":
            if self.language == "auto":
                name = self.model_name if self._has_multilingual() else f"{self.model_name or 'base'}(lazy)"
                return f"offline whisper {name} [auto/detect]"
            bi = "bilingual" if self.bilingual else "en-only"
            return f"offline whisper {self.model_name} [{self.language}/{bi}]"
        return "Google Web Speech (online)"

    def load_report(self) -> str:
        """One-line summary of what was loaded (for logs / console)."""
        if self.language == "auto":
            state = "loaded" if self._has_multilingual() else "deferred"
            return (
                f"Speech model: multilingual={self.model_name} state={state} "
                f"origin={self.model_origin or '?'} compute={self.compute_type} "
                f"device={self.device} language=auto bilingual=yes router=detect "
                f"en_leg=no beam={WHISPER_BEAM_SIZE} best_of={WHISPER_BEST_OF}"
            )
        return (
            f"Speech model: name={self.model_name} source={self.model_source or '?'} "
            f"origin={self.model_origin or '?'} compute={self.compute_type} "
            f"device={self.device} language={self.language} "
            f"bilingual={'yes' if self.bilingual else 'no'} "
            f"beam={WHISPER_BEAM_SIZE} best_of={WHISPER_BEST_OF}"
        )

    def load(self) -> bool:
        """Load and warm up the model. Safe to call from a background thread."""
        with self._load_lock:
            if self.ready.is_set():
                return True
            if self.backend == "whisper":
                if not _faster_whisper_available():
                    self.last_error = _FASTER_WHISPER_HINT
                    if self._google_available():
                        self.backend = "google"
                        self.last_error += " Falling back to Google speech."
                    else:
                        return False
                else:
                    try:
                        self._load_whisper()
                    except Exception as exc:
                        self.last_error = f"Offline speech model failed to load: {exc}"
                        if self._google_available():
                            self.backend = "google"
                            self.last_error += " Falling back to Google speech."
                        else:
                            return False
            elif not self._google_available():
                self.last_error = "SpeechRecognition is not installed."
                return False
            self.ready.set()
            return True

    def _resolve_named_source(self, name: str) -> Tuple[str, str, str]:
        """Return (resolved_name, source_path_or_hub_id, origin)."""
        local = WHISPER_DIR / name
        if (local / "model.bin").is_file():
            return name, str(local), "local"
        cache_hit = list(WHISPER_DIR.glob(f"models--*--{name.replace('/', '--')}/**/model.bin"))
        if not cache_hit and name == "tiny":
            cache_hit = list(WHISPER_DIR.glob("models--Systran--faster-whisper-tiny/**/model.bin"))
        if not cache_hit and name == "tiny.en":
            cache_hit = list(WHISPER_DIR.glob("models--Systran--faster-whisper-tiny.en/**/model.bin"))
        if cache_hit:
            # Prefer hub id so faster-whisper can reuse the cache layout.
            return name, name, "download"
        return name, name, "download"

    def _resolve_model_source(self) -> Tuple[str, str]:
        """Return (source_path_or_name, origin) where origin is local|download."""
        name = self.model_name
        # Auto/ar cannot use an English-only checkpoint as the AR leg.
        if self.language in {"auto", "ar"} and _is_english_only_model(name):
            _LOG.warning(
                "Model %s is English-only; switching to '%s' for language=%s",
                name, WHISPER_MODEL_AR_FALLBACK, self.language,
            )
            name = WHISPER_MODEL_AR_FALLBACK
            self.model_name = name
        resolved, source, origin = self._resolve_named_source(name)
        self.model_name = resolved
        return source, origin

    def _make_whisper(self, source: str):
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(_FASTER_WHISPER_HINT) from exc

        WHISPER_DIR.mkdir(parents=True, exist_ok=True)
        local_dir = Path(source)
        looks_local = local_dir.is_dir() and (local_dir / "model.bin").is_file()
        if not looks_local:
            cache_hit = list(WHISPER_DIR.glob(f"models--*--{str(source).replace('/', '--')}/**/model.bin"))
            looks_local = bool(cache_hit)
        if looks_local:
            self._status(f"Loading speech model ({source})…")
            print(f"STT_LOAD local source={source}", flush=True)
        else:
            self._status("Downloading speech model first time (~75 MB)… keep the app open.")
            print(
                f"STT_DOWNLOAD starting source={source} root={WHISPER_DIR} "
                "(first run only — or run: python3 download_models.py)",
                flush=True,
            )

        model = WhisperModel(
            source,
            device=self.device,
            compute_type=self.compute_type,
            cpu_threads=WHISPER_THREADS,
            num_workers=1,
            download_root=str(WHISPER_DIR),
        )
        print(f"STT_LOAD ready source={source}", flush=True)
        return model

    def _load_ar_model(self) -> None:
        """Load Arabic / multilingual leg, with fallback if the primary hub id fails."""
        candidates = [self.model_name]
        if WHISPER_MODEL_AR_FALLBACK and WHISPER_MODEL_AR_FALLBACK not in candidates:
            candidates.append(WHISPER_MODEL_AR_FALLBACK)
        last_exc: Optional[Exception] = None
        for name in candidates:
            self.model_name = name
            try:
                source, origin = self._resolve_model_source()
                self.model_source = source
                self.model_origin = origin
                self.bilingual = not _is_english_only_model(self.model_name)
                self._model = self._make_whisper(source)
                return
            except Exception as exc:
                last_exc = exc
                _LOG.warning("Failed to load AR model %s (%s); trying fallback", name, exc)
                self._model = None
        raise RuntimeError(f"Arabic STT model failed to load: {last_exc}")

    def _warm(self, model, language: Optional[str]) -> None:
        # Tiny silence pass — skip on very short clips to save VM CPU; one 0.25s is enough.
        silence = np.zeros(SAMPLE_RATE // 4, dtype=np.float32)
        list(model.transcribe(
            silence, language=language, beam_size=1, without_timestamps=True, task="transcribe",
        )[0])

    def _load_whisper(self) -> None:
        _skip_pyav()

        self.device = "cpu"
        self.compute_type = WHISPER_COMPUTE_TYPE

        if self.language == "auto":
            # Do not load the multilingual (Arabic-capable) model at startup.
            # First utterance loads it once and keeps it.
            self.bilingual = True
            self.model_origin = "deferred"
            self._model = None
            self._model_en = None
            _LOG.info(
                "MODEL_LOAD deferred multilingual=%s (auto mode; loads on first utterance)",
                self.model_name,
            )
            print(
                f"MODEL_LOAD deferred multilingual={self.model_name} "
                f"(auto; loads on first utterance)",
                flush=True,
            )
        elif self.language == "en":
            self._ensure_english(reason="startup")
        else:
            self._ensure_multilingual(reason="startup-ar")

        line = self.load_report()
        _LOG.info(line)
        print(line, flush=True)

        self._prompt = self._build_prompt(self._prompt_language())

    @staticmethod
    def _google_available() -> bool:
        try:
            import speech_recognition  # noqa: F401
            return True
        except Exception:
            return False

    def transcribe(self, audio: np.ndarray) -> TranscriptionResult:
        if audio.size < SAMPLE_RATE // 4:
            return TranscriptionResult()
        if not self.ready.is_set() and not self.load():
            raise RuntimeError(self.last_error or "Speech recognition is unavailable.")
        if self.backend == "whisper":
            return self._transcribe_whisper(audio)
        return self._transcribe_google(audio)

    def _pad_samples(self, samples: np.ndarray) -> np.ndarray:
        pad = max(0, int(STT_PAD_SEC * SAMPLE_RATE))
        if pad <= 0:
            return samples
        silence = np.zeros(pad, dtype=np.float32)
        return np.concatenate([silence, samples, silence])

    def _transcribe_once(
        self,
        samples: np.ndarray,
        language: Optional[str],
        prompt: Optional[str],
        model=None,
    ) -> Tuple[str, Optional[str], float, float]:
        model = model if model is not None else self._model
        beam = max(1, WHISPER_BEAM_SIZE)
        best_of = max(1, WHISPER_BEST_OF)
        kwargs = dict(
            beam_size=beam,
            best_of=best_of if best_of > 1 else beam,
            patience=1.0,
            temperature=0.0,
            condition_on_previous_text=False,
            without_timestamps=True,
            vad_filter=False,
            task="transcribe",
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
        )
        if language is not None:
            kwargs["language"] = language
        if prompt:
            kwargs["initial_prompt"] = prompt
        segments, info = model.transcribe(samples, **kwargs)
        segs = list(segments)
        parts = []
        for seg in segs:
            if seg.no_speech_prob > 0.75 and seg.avg_logprob < -0.8:
                continue
            parts.append(seg.text)
        text = " ".join(parts).strip()
        detected = _normalize_lang_code(getattr(info, "language", None))
        prob = float(getattr(info, "language_probability", 0.0) or 0.0)
        self._last_decode_count += 1
        return text, detected, prob, _mean_logprob(segs)

    def _transcribe_whisper(self, audio: np.ndarray) -> TranscriptionResult:
        samples = self._pad_samples(audio.astype(np.float32) / 32768.0)
        self._last_decode_count = 0

        if self.language == "auto":
            return self._transcribe_auto(samples)

        if self.language.startswith("ar"):
            self._ensure_multilingual(reason="locked-ar")
        else:
            self._ensure_english(reason="locked-en")

        model = self._active_model(self.language)
        prompt = self._build_prompt(self.language)
        # Single decode for locked modes (weak-machine default).
        text, detected, prob, _lp = self._transcribe_once(
            samples, self.language, prompt, model=model,
        )
        if _looks_like_prompt_echo(text, prompt):
            text = ""
        # Locked AR: if prompt flipped polarity, fall back to a promptless pass.
        if self.language.startswith("ar") and text and _command_polarity(text):
            pass
        elif self.language.startswith("ar") and not text:
            probe, detected, prob, _ = self._transcribe_once(
                samples, "ar", None, model=model,
            )
            text = probe
        lang = _normalize_lang_code(detected) or self.language
        self._last_language = lang
        _LOG.info(
            "STT detected language=%s prob=%.2f decodes=%d transcript=%r",
            lang, prob if detected else 1.0, self._last_decode_count, text,
        )
        return TranscriptionResult(
            text=text,
            language=lang,
            language_probability=prob if detected else 1.0,
            decode_count=self._last_decode_count,
        )

    def _transcribe_auto(self, samples: np.ndarray) -> TranscriptionResult:
        """One detect decode; optional second AR decode only when mid-confidence."""
        self._ensure_multilingual(reason="first-auto-utterance")
        model = self._model

        # Language detection runs on the audio before decoding, so a prompt does not
        # bias it. When the previous utterance was English, decode with the English
        # vocabulary prompt (app names, vocabulary.txt): names like "Anas", "Ahmed"
        # and app names come out right far more often. Arabic keeps the promptless
        # pass (an Arabic prompt can flip open/close). A language change costs one
        # extra decode, once.
        en_first = self._last_language == "en"
        en_prompt = self._build_prompt("en") if en_first else None
        draft, detected, prob, _lp = self._transcribe_once(
            samples, None, en_prompt, model=model,
        )
        detected = _normalize_lang_code(detected)
        if en_prompt and detected != "en":
            draft, detected, prob, _lp = self._transcribe_once(
                samples, None, None, model=model,
            )
            detected = _normalize_lang_code(detected)
        low = STT_LANG_MIN_PROB
        high = STT_LANG_HIGH_PROB

        _LOG.info(
            "STT detect lang=%s prob=%.2f text=%r",
            detected, prob, draft,
        )

        if detected not in {"en", "ar"} or prob < low:
            _LOG.info(
                "STT language uncertain: detected=%s prob=%.2f transcript=%r",
                detected, prob, draft,
            )
            return TranscriptionResult(
                text=draft or "",
                language=detected,
                language_probability=prob,
                uncertain=True,
                decode_count=self._last_decode_count,
            )

        # Mid-confidence Arabic only → second locked decode with vocab prompt.
        if detected == "ar" and low <= prob < high:
            ar_prompt = self._build_prompt("ar")
            refined, _, _, ref_lp = self._transcribe_once(
                samples, "ar", ar_prompt, model=model,
            )
            if refined and not _looks_like_prompt_echo(refined, ar_prompt):
                draft = _safe_ar_refine(draft, refined) if draft else refined
            elif not draft:
                draft = refined
            # Script sanity: AR path should show Arabic letters.
            if draft and not has_arabic(draft):
                _LOG.info("STT AR refine lacked Arabic script; uncertain")
                return TranscriptionResult(
                    text=draft,
                    language="ar",
                    language_probability=prob,
                    uncertain=True,
                    decode_count=self._last_decode_count,
                )

        # Confident EN/AR (or mid EN): keep the single detect transcript.
        if detected == "en" and has_arabic(draft or ""):
            # Detect said English but script is Arabic — treat as AR if letters enough.
            if _arabic_letter_count(draft) >= 3:
                detected = "ar"
            else:
                return TranscriptionResult(
                    text=draft or "",
                    language=detected,
                    language_probability=prob,
                    uncertain=True,
                    decode_count=self._last_decode_count,
                )
        if detected == "ar" and draft and not has_arabic(draft):
            # Detect said Arabic but no Arabic script — ask to repeat.
            return TranscriptionResult(
                text=draft,
                language="ar",
                language_probability=prob,
                uncertain=True,
                decode_count=self._last_decode_count,
            )

        en_prompt = self._build_prompt("en")
        if detected == "en" and _looks_like_prompt_echo(draft or "", en_prompt):
            draft = ""

        self._last_language = detected
        _LOG.info(
            "STT detected language=%s prob=%.2f decodes=%d transcript=%r",
            detected, prob, self._last_decode_count, draft,
        )
        return TranscriptionResult(
            text=draft or "",
            language=detected,
            language_probability=prob,
            decode_count=self._last_decode_count,
        )

    def verify_keyword(self, audio: np.ndarray, phrase: str,
                       aliases: Tuple[str, ...] = ()) -> Tuple[Optional[bool], str]:
        """Second-stage wake check. Returns (True/False, transcript) or (None, "") if it can't check.

        No vocabulary prompt here on purpose: a prompt makes the model "hear" the
        wake word in look-alikes such as "hi founder".
        """
        if self.backend != "whisper" or not self.ready.is_set():
            return None, ""
        # Lazy: wake verify can load multilingual once, then reuse.
        if self._model is None and self._model_en is None:
            try:
                self._ensure_multilingual(reason="wake-verify")
            except Exception as exc:
                _LOG.warning("Wake verify model load failed: %s", exc)
                return None, ""
        model = self._model_en if self._model_en is not None else self._model
        if model is None:
            return None, ""
        keyword = re.sub(r"[^a-z]", "", phrase.lower().split()[-1])
        samples = audio.astype(np.float32) / 32768.0
        segments, _info = model.transcribe(
            samples, language="en", beam_size=1, best_of=1, temperature=0.0,
            condition_on_previous_text=False, without_timestamps=True, vad_filter=False,
            task="transcribe",
        )
        text = " ".join(seg.text for seg in segments).strip()
        for word in re.findall(r"[a-z]+", text.lower()):
            if word == keyword or word in aliases:
                return True, text
            cutoff = 0.72 if len(keyword) > 5 else 0.85
            if word[:1] == keyword[:1] and difflib.SequenceMatcher(None, word, keyword).ratio() >= cutoff:
                return True, text
        return False, text

    def _transcribe_google(self, audio: np.ndarray) -> TranscriptionResult:
        import speech_recognition as sr

        data = sr.AudioData(audio.astype(np.int16).tobytes(), SAMPLE_RATE, 2)
        try:
            if self.language == "auto":
                # Prefer Egyptian Arabic first when auto; fall back to English.
                for code, lang in (("ar-EG", "ar"), ("en-US", "en")):
                    try:
                        text = (sr.Recognizer().recognize_google(data, language=code) or "").strip()
                    except sr.UnknownValueError:
                        continue
                    if text:
                        if lang == "ar" and not has_arabic(text):
                            continue
                        self._last_language = lang
                        _LOG.info("STT detected language=%s prob=1.00 transcript=%r", lang, text)
                        return TranscriptionResult(text=text, language=lang, language_probability=0.7)
                return TranscriptionResult(uncertain=True)
            lang = "ar-EG" if self.language.startswith("ar") else "en-US"
            text = (sr.Recognizer().recognize_google(data, language=lang) or "").strip()
            code = "ar" if self.language.startswith("ar") else "en"
            _LOG.info("STT detected language=%s prob=1.00 transcript=%r", code, text)
            return TranscriptionResult(text=text, language=code, language_probability=1.0)
        except sr.UnknownValueError:
            return TranscriptionResult()
        except sr.RequestError as exc:
            self.last_error = STT_NETWORK_ERROR
            raise STTNetworkError(STT_NETWORK_ERROR) from exc
