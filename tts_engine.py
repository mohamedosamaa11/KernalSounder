"""
KernalSounder — text-to-speech.

Talks to the operating system's own speech engine, one sentence at a time:
  Windows: SAPI (SAPI.SpVoice through comtypes), synchronous Speak().
  Linux:   espeak-ng / espeak, run per sentence with an argument list.
  Other:   pyttsx3, re-initialized for every sentence.

pyttsx3's reusable engine is avoided on purpose: on Windows its loop stops
after the first runAndWait(), so every later reply was silent.
A dedicated worker thread owns the engine; is_busy() lets the mic loop
ignore the app's own voice.
"""

from __future__ import annotations

import logging
import queue
import re
import shutil
import subprocess
import threading
import time
from typing import Callable, Optional

from config import (
    IS_WINDOWS,
    TTS_CACHE_DIR,
    TTS_CACHE_MAX,
    TTS_ENGINE,
    TTS_RATE,
    TTS_VOICE,
    TTS_VOICE_AR,
    TTS_VOICE_EN,
    TTS_VOLUME,
)

_ECHO_TAIL_SEC = 0.35
_ARABIC = re.compile("[؀-ۿ]")


class _SapiVoice:
    def __init__(self) -> None:
        import comtypes
        import comtypes.client

        comtypes.CoInitialize()
        self._voice = comtypes.client.CreateObject("SAPI.SpVoice")
        self._arabic_token = None
        self.name = self._pick_voice(comtypes.client)
        self._default_token = self._voice.Voice
        self._voice.Rate = max(-10, min(10, round((TTS_RATE - 165) / 12)))
        self._voice.Volume = int(max(0.0, min(1.0, TTS_VOLUME)) * 100)

    def _pick_voice(self, client) -> str:
        """Prefer the newer OneCore voices (clearer, same cost) and the configured name."""
        tokens = []
        try:
            cat = client.CreateObject("SAPI.SpObjectTokenCategory")
            cat.SetId(r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices", False)
            found = cat.EnumerateTokens()
            tokens += [found.Item(i) for i in range(found.Count)]
        except Exception:
            pass
        try:
            desktop = self._voice.GetVoices()
            tokens += [desktop.Item(i) for i in range(desktop.Count)]
        except Exception:
            pass
        arabic = [t for t in tokens if "arabic" in t.GetDescription().lower()]
        self._arabic_token = arabic[0] if arabic else None
        english = [t for t in tokens if "english" in t.GetDescription().lower()] or tokens
        preferred = [t for t in english if TTS_VOICE.lower() in t.GetDescription().lower()]
        for token in preferred + english:
            try:
                self._voice.Voice = token
                return token.GetDescription()
            except Exception:
                continue
        return "default"

    def say(self, text: str) -> None:
        # SVSFDefault (0) = synchronous. Re-assert volume each call — some apps
        # (Chrome) change the default endpoint mid-session.
        try:
            self._voice.Volume = int(max(0.0, min(1.0, TTS_VOLUME)) * 100)
        except Exception:
            pass
        if self._arabic_token is not None and _ARABIC.search(text):
            self._voice.Voice = self._arabic_token
            try:
                self._voice.Speak(text, 0)
            finally:
                self._voice.Voice = self._default_token
            return
        self._voice.Speak(text, 0)

    @property
    def supports_arabic(self) -> bool:
        """Windows needs an Arabic voice (Settings > Time & language > Speech > Add voices)."""
        return self._arabic_token is not None

    def stop(self) -> None:
        try:
            self._voice.Speak("", 2)
        except Exception:
            pass


class _EspeakVoice:
    def __init__(self) -> None:
        self._exe = shutil.which("espeak-ng") or shutil.which("espeak")
        if not self._exe:
            raise RuntimeError("espeak-ng is not installed (sudo apt install espeak-ng)")
        self._proc: Optional[subprocess.Popen] = None
        self.name = self._pick_voice()

    def _pick_voice(self) -> str:
        """MBROLA voices (apt: mbrola mbrola-us1) sound far less robotic than the
        default formant voice and still run as a tiny separate process."""
        wanted = [TTS_VOICE, "mb-us1", "mb-us2", "en-us+f3"]
        try:
            listing = subprocess.run([self._exe, "--voices=mb"], capture_output=True, text=True,
                                     timeout=10).stdout.lower()
        except Exception:
            listing = ""
        for voice in wanted:
            if not voice.startswith("mb-") or voice.lower() in listing:
                if voice.startswith("mb-") and not self._mbrola_works(voice):
                    continue
                return voice
        return "en-us+f3"

    def _mbrola_works(self, voice: str) -> bool:
        try:
            done = subprocess.run([self._exe, "-v", voice, "-q", "--", "test"], capture_output=True,
                                  timeout=10)
            return done.returncode == 0 and not done.stderr.strip()
        except Exception:
            return False

    supports_arabic = True

    def say(self, text: str) -> None:
        voice = "ar" if _ARABIC.search(text) else self.name
        argv = [self._exe, "-v", voice, "-s", str(int(TTS_RATE)),
                "-a", str(int(max(0.0, min(1.0, TTS_VOLUME)) * 200)), "--", text]
        self._proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self._proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self._proc.kill()
        finally:
            self._proc = None

    def stop(self) -> None:
        proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.kill()


class _Pyttsx3Voice:
    name = "pyttsx3 default"
    supports_arabic = False

    def say(self, text: str) -> None:
        import pyttsx3

        engine = pyttsx3.init()
        engine.setProperty("rate", TTS_RATE)
        engine.setProperty("volume", TTS_VOLUME)
        engine.say(text)
        engine.runAndWait()
        engine.stop()

    def stop(self) -> None:
        pass


class _NeuralVoice:
    """Natural voices: Egyptian Arabic (ar-EG-Salma) and English (Ava multilingual).

    Online through edge-tts, decoded in memory with miniaudio and played with
    sounddevice (already used for the mic). Every sentence is cached on disk,
    so repeated replies ("Opening Spotify.") play instantly and offline. Any
    failure falls back to the system voice for that sentence and pauses the
    service for a minute.
    """

    supports_arabic = True
    takes_alt = True

    def __init__(self, fallback) -> None:
        import edge_tts  # noqa: F401
        import miniaudio  # noqa: F401
        import sounddevice  # noqa: F401

        self._fallback = fallback
        self._offline_until = 0.0
        self._playing = False
        self.name = f"neural {TTS_VOICE_EN} / {TTS_VOICE_AR}"
        TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, text: str, voice: str):
        import hashlib

        digest = hashlib.sha1(f"{voice}|{TTS_RATE}|{text}".encode("utf-8")).hexdigest()[:20]
        return TTS_CACHE_DIR / f"{digest}.mp3"

    def _synthesize(self, text: str, voice: str) -> bytes:
        path = self._cache_path(text, voice)
        if path.is_file():
            return path.read_bytes()
        import asyncio

        import edge_tts

        rate = f"{max(-50, min(50, round((TTS_RATE - 165) / 1.65))):+d}%"

        async def run() -> bytes:
            buf = bytearray()
            async for chunk in edge_tts.Communicate(text, voice, rate=rate).stream():
                if chunk["type"] == "audio":
                    buf += chunk["data"]
            return bytes(buf)

        data = asyncio.run(asyncio.wait_for(run(), timeout=10))
        if not data:
            raise RuntimeError("empty audio")
        path.write_bytes(data)
        self._trim_cache()
        return data

    @staticmethod
    def _trim_cache() -> None:
        try:
            files = sorted(TTS_CACHE_DIR.glob("*.mp3"), key=lambda p: p.stat().st_mtime)
            for old in files[:-TTS_CACHE_MAX]:
                old.unlink(missing_ok=True)
        except OSError:
            pass

    def say(self, text: str, alt: str = "") -> None:
        arabic = bool(_ARABIC.search(text))
        voice = TTS_VOICE_AR if arabic else TTS_VOICE_EN
        cached = self._cache_path(text, voice).is_file()
        if cached or time.monotonic() >= self._offline_until:
            try:
                self._play(self._synthesize(text, voice))
                return
            except Exception as exc:
                self._offline_until = time.monotonic() + 60.0
                logging.warning("Neural voice unavailable (%s); using the system voice", exc)
        self._say_fallback(text, alt, arabic)

    def _say_fallback(self, text: str, alt: str, arabic: bool) -> None:
        if self._fallback is None:
            return
        if arabic and not getattr(self._fallback, "supports_arabic", False):
            if not alt:
                return
            text = alt
        self._fallback.say(text)

    def _play(self, mp3: bytes) -> None:
        import miniaudio
        import numpy as np
        import sounddevice as sd

        pcm = miniaudio.decode(mp3, output_format=miniaudio.SampleFormat.SIGNED16, nchannels=1,
                               sample_rate=24000)
        samples = np.frombuffer(pcm.samples, dtype=np.int16).astype(np.float32) / 32768.0
        self._playing = True
        try:
            sd.play(samples * max(0.0, min(1.0, TTS_VOLUME)), 24000, blocking=True)
        finally:
            self._playing = False

    def stop(self) -> None:
        if self._playing:
            try:
                import sounddevice as sd

                sd.stop()
            except Exception:
                pass
        if self._fallback is not None:
            self._fallback.stop()


def _make_system_voice():
    candidates = [_SapiVoice, _Pyttsx3Voice] if IS_WINDOWS else [_EspeakVoice, _Pyttsx3Voice]
    errors = []
    for factory in candidates:
        try:
            return factory()
        except Exception as exc:
            errors.append(f"{factory.__name__}: {exc}")
    raise RuntimeError("; ".join(errors))


def _make_voice():
    system = None
    try:
        system = _make_system_voice()
    except Exception as exc:
        if TTS_ENGINE != "neural":
            raise
        logging.warning("No system voice (%s); neural voice only", exc)
    if TTS_ENGINE == "neural":
        try:
            return _NeuralVoice(system)
        except Exception as exc:
            logging.warning("Neural voice not available (%s); using the system voice", exc)
    if system is None:
        raise RuntimeError("No voice output available.")
    return system


class TTSEngine:
    def __init__(self, on_start: Optional[Callable[[str], None]] = None,
                 on_done: Optional[Callable[[], None]] = None, enabled: bool = True) -> None:
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue(maxsize=16)
        self._on_start = on_start
        self._on_done = on_done
        self._pending = 0
        self._pending_lock = threading.Lock()
        self._quiet_after = 0.0
        self._failed = not enabled
        self._voice = None
        self.last_error: Optional[str] = None
        self._thread = threading.Thread(target=self._loop, name="ks-tts", daemon=True)
        self._thread.start()

    def is_busy(self) -> bool:
        with self._pending_lock:
            if self._pending > 0:
                return True
        return time.monotonic() < self._quiet_after

    def speak(self, text: str, alt: Optional[str] = None) -> None:
        """Queue a sentence. `alt` is said instead when the text is Arabic and no
        Arabic voice is installed (otherwise an English voice reads Arabic as noise)."""
        cleaned = (text or "").strip()
        if not cleaned or self._failed:
            return
        with self._pending_lock:
            self._pending += 1
        try:
            self._queue.put_nowait((cleaned, (alt or "").strip()))
        except queue.Full:
            with self._pending_lock:
                self._pending -= 1

    def stop_speaking(self) -> None:
        """Cut the current sentence and drop queued ones (e.g. when the user starts talking)."""
        while True:
            try:
                if self._queue.get_nowait() is not None:
                    with self._pending_lock:
                        self._pending = max(0, self._pending - 1)
            except queue.Empty:
                break
        if self._voice is not None:
            self._voice.stop()

    def _loop(self) -> None:
        if self._failed:
            return
        try:
            self._voice = _make_voice()
        except Exception as exc:
            self.last_error = f"Voice output is unavailable: {exc}"
            logging.warning(self.last_error)
            self._failed = True
            with self._pending_lock:
                self._pending = 0
            return

        logging.info("TTS ready: %s", getattr(self._voice, "name", type(self._voice).__name__))
        while True:
            item = self._queue.get()
            if item is None:
                break
            text, alt = item
            if _ARABIC.search(text) and not getattr(self._voice, "supports_arabic", False):
                if not alt:
                    logging.info("TTS skipped (no Arabic voice): %r", text)
                    with self._pending_lock:
                        self._pending = max(0, self._pending - 1)
                    continue
                text = alt
            try:
                if self._on_start:
                    self._on_start(text)
                logging.info("TTS saying: %r", text)
                if getattr(self._voice, "takes_alt", False):
                    self._voice.say(text, alt)
                else:
                    self._voice.say(text)
                logging.info("TTS finished: %r", text)
            except Exception as exc:
                logging.warning("Speech output failed: %s", exc)
                # Last-resort Windows beep so the user still hears feedback.
                try:
                    import winsound

                    winsound.MessageBeep(winsound.MB_ICONASTERISK)
                except Exception:
                    pass
            finally:
                with self._pending_lock:
                    self._pending = max(0, self._pending - 1)
                    idle = self._pending == 0
                self._quiet_after = time.monotonic() + _ECHO_TAIL_SEC
                if idle and self._on_done:
                    self._on_done()

    def shutdown(self) -> None:
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
