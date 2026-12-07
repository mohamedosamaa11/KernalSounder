#!/usr/bin/env python3
"""
KernalSounder
=============
Hands-free voice layer over Linux and Windows.

    "Hey Nova" ──► wake word (locally trained head on openWakeWord features,
                     always on, ~6 ms per 80 ms) + Whisper double-check
         │
         ▼
    floating overlay opens, mic records until you stop talking (WebRTC VAD)
         │
         ▼
    offline speech-to-text (faster-whisper tiny.en, vocabulary-biased)
         │
         ▼
    rule-based NLP ──► validator ──► executor (no shell, ever) ──► voice reply

Nothing needs a click: the wake word opens the overlay, silence closes it.
"""

from __future__ import annotations

import lean_runtime  # noqa: F401  (must run before numpy / whisper load)

import argparse
import logging
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional, Tuple

import psutil

from config import (
    APP_NAME,
    CAPTURE_START_TIMEOUT_SEC,
    CONFIRM_TIMEOUT_SEC,
    EARCON,
    IDLE_STATS_SEC,
    LAZY_APP_CATALOG,
    CONVERSATION_IDLE_SEC,
    CONVERSATION_MAX_MISSES,
    CONVERSATION_MODE,
    CLOUD_SPEECH,
    SPOKEN_APP_MAP,
    LOG_FILE,
    MIC_DEVICE,
    MONITOR_INTERVAL_SEC,
    SHOW_IDLE_PILL,
    STT_BACKEND,
    STT_LANGUAGE,
    STT_PREWARM,
    TRIGGER_POLL_SEC,
    TRIGGERS_ENABLED,
    TRIGGERS_FILE,
    WAKE_COOLDOWN_SEC,
    WAKE_ENABLED,
    WAKE_ENERGY_MIN,
    WAKE_MODEL,
    WAKE_PHRASE,
    WAKE_SPEECH_GATE_SEC,
    WAKE_STRIDE,
    WAKE_THRESHOLD,
    WAKE_VERIFY,
    WAKE_VERIFY_SEC,
    WHISPER_DIR,
    WHISPER_MODEL,
    WORKSPACE,
)
import numpy as np

from audio import CommandRecorder, MicStream, play_earcon, rms_level
from config import CHUNK_SAMPLES, MODELS_DIR, SAMPLE_RATE
from executor import ExecutionResult, execute
from gui import KernelSounderGUI
from nlp_engine import (
    answer_to_slot,
    fallback_text,
    missing_slot,
    parse_command,
    parse_commands,
)
from security import (
    Intent,
    ParsedCommand,
    ValidationResult,
    ValidationState,
    ensure_workspace,
    validate,
)
from stt_engine import STTEngine, STTNetworkError, TranscriptionResult
from triggers import TriggerEngine, prepare_action
from tts_engine import TTSEngine

PendingDelete = Tuple[ParsedCommand, ValidationResult]


def _setup_logging() -> None:
    handlers = [logging.FileHandler(LOG_FILE, encoding="utf-8")]
    if sys.stdout is not None:
        handlers.append(logging.StreamHandler(sys.stdout))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=handlers,
    )


class KernelSounder:
    def __init__(self, args: argparse.Namespace) -> None:
        ensure_workspace()
        self.args = args
        self._stop = threading.Event()
        self._busy = threading.Lock()
        self._pending: Optional[PendingDelete] = None
        self._awaiting: Optional[dict] = None
        self._conversation = False
        self._conv_misses = 0
        self._utterance_reason = ""
        self.cloud = None
        if CLOUD_SPEECH and getattr(args, "stt", "whisper") != "offline":
            from cloud_speech import CloudSpeech

            self.cloud = CloudSpeech()
        self._pending_at = 0.0
        self._state = "idle"
        self._capture_reason = ""
        self._capture_t0 = 0.0
        self._manual = threading.Event()
        self._enroll = None
        self._wizard = None
        self._finish_now = threading.Event()
        self._abort = threading.Event()
        self._abort_quiet = False
        self._followup_after_tts = False
        self._wake_dirty = False
        self._idle_stats_at = 0.0
        self._timing: dict = {}
        self._apps_ready = False
        self._wake_ticks = 0
        self.mic: Optional[MicStream] = None
        self.wake = None
        self.wake_aliases: list = []
        self.recorder = CommandRecorder()
        self.speech_gate = CommandRecorder(aggressiveness=3)
        self.gate_rejects = 0
        self.wake_enabled = WAKE_ENABLED and not args.no_wake

        hint = f"Say “{args.wake_phrase}”" if self.wake_enabled else "Click to talk"
        self.gui = KernelSounderGUI(
            on_toggle_listen=self.toggle_listen,
            on_confirm=self.confirm_from_ui,
            on_cancel=self.cancel_from_ui,
            on_typed=lambda text: self.submit_text(text, source="typed"),
            on_language=self.set_speech_language,
            on_triggers=self.open_triggers_manager,
            overlay_callbacks=dict(
                on_talk=self.request_capture,
                on_stop=self.stop_from_ui,
                on_send=self.finish_capture,
                on_confirm=self.confirm_from_ui,
                on_cancel=self.cancel_from_ui,
                on_dashboard=self.gui_show_dashboard,
                on_quit=self.quit,
                on_train=self.open_trainer,
                on_language=self.set_speech_language,
                on_triggers=self.open_triggers_manager,
            ),
            on_train=self.open_trainer,
            start_hidden=not args.dashboard,
            hint=hint if self.wake_enabled else "Click to talk",
            show_idle_pill=not args.no_pill and SHOW_IDLE_PILL,
        )
        self._trigger_thread_started = False
        self.tts = TTSEngine(enabled=not args.mute)
        self.stt = STTEngine(
            backend=args.stt,
            model=args.whisper_model,
            on_status=lambda text: self.gui.emit("status", text=text),
        )
        if getattr(args, "language", None):
            self.stt.language = args.language
        self.gui.emit("language", mode=self.stt.language)
        self.triggers = TriggerEngine(TRIGGERS_FILE)
        self._triggers_on = TRIGGERS_ENABLED and not getattr(args, "no_triggers", False)
        if self._triggers_on:
            count = self.triggers.load(TRIGGERS_FILE)
            logging.info("Triggers loaded: %d from %s", count, TRIGGERS_FILE)
            self._log(f"Triggers loaded: {count}", "info")
        else:
            logging.info("Triggers disabled (--no-triggers or KS_TRIGGERS=0)")

        threading.Thread(target=self._load_models, name="ks-models", daemon=True).start()
        threading.Thread(target=self._voice_loop, name="ks-voice", daemon=True).start()
        threading.Thread(target=self._monitor_loop, name="ks-monitor", daemon=True).start()
        if self._triggers_on and self.triggers.enabled:
            self._start_trigger_thread()
        self._log(f"{APP_NAME} ready. Workspace: {WORKSPACE}", "info")

    def _start_trigger_thread(self) -> None:
        if self._trigger_thread_started:
            return
        self._trigger_thread_started = True
        threading.Thread(target=self._trigger_loop, name="ks-triggers", daemon=True).start()

    def open_triggers_manager(self) -> None:
        """Dashboard / pill menu: edit triggers.json visually and reload live."""
        self.gui_show_dashboard()

        def _reload() -> None:
            # Saving from Automations always arms triggers for this session.
            self._triggers_on = True
            count = self.triggers.load(TRIGGERS_FILE)
            self._start_trigger_thread()
            self._log(f"Triggers reloaded: {count} (app triggers on)", "ok")
            logging.info("Triggers reloaded: %d from %s", count, TRIGGERS_FILE)

        from triggers_ui import TriggersManager

        TriggersManager(self.gui.root, self.triggers, on_saved=_reload)

    def _log(self, text: str, tag: str = "info") -> None:
        self.gui.emit("log", text=text, tag=tag)

    def _ui(self, phase: str, text: str = "", tone: str = "info") -> None:
        self.gui.emit("overlay", phase=phase, text=text, tone=tone)

    def open_trainer(self) -> None:
        """Runs on the Tk thread (dashboard button / pill menu)."""
        from trainer_ui import TrainerWizard

        if self._wizard is not None:
            try:
                self._wizard.win.lift()
                return
            except Exception:
                self._wizard = None
        self._wizard = TrainerWizard(
            self.gui.root,
            phrase=self.args.wake_phrase,
            begin=self._begin_enroll,
            end=self._end_enroll,
            train=self._run_personalize,
            apply=self._apply_personal,
        )
        self._wizard.win.bind("<Destroy>", lambda e: setattr(self, "_wizard", None)
                              if e.widget is self._wizard.win else None)

    def _begin_enroll(self, session) -> bool:
        if self.mic is None:
            return False
        self._quiet_abort()
        self._enroll = session
        self._ui("idle")
        self.gui.emit("hint", text="Training\u2026")
        return True

    def _end_enroll(self) -> None:
        self._enroll = None
        self._wake_dirty = True
        hint = f"Say \u201c{self.args.wake_phrase}\u201d" if self.wake is not None else "Click to talk"
        self.gui.emit("hint", text=hint)

    def _run_personalize(self, session, progress) -> dict:
        from personalize import personalize, save_samples

        name = self._wake_base_name()
        save_samples(name, session.clips, session.background, session.others)
        report = personalize(name, self.args.wake_phrase, session.clips, session.background,
                             stt=self.stt, progress=progress, extra_negatives=session.others)
        logging.info("Personalization: %s", report)
        return report

    def _apply_personal(self, use: bool) -> None:
        from personalize import aliases_path, personal_model_path
        from wake_word import WakeWordDetector

        name = self._wake_base_name()
        if not use:
            personal_model_path(name).unlink(missing_ok=True)
            aliases_path(name).unlink(missing_ok=True)
        try:
            self.wake = WakeWordDetector(self._wake_model_choice(), threshold=self._threshold_choice())
            self.wake_aliases = self._load_wake_aliases()
            self._log(f"Wake word now: {self.wake.name} (threshold {self.wake.threshold:.2f}, "
                      f"aliases {self.wake_aliases or 'none'})", "ok")
        except Exception as exc:
            self._log(f"Could not reload the wake word: {exc}", "bad")

    def gui_show_dashboard(self) -> None:
        self.gui.emit("show_dashboard")

    def set_speech_language(self, mode: str, *, announce: bool = True) -> None:
        """Switch STT/NLU mode: auto | en | ar (voice, dashboard, or overlay).

        Instant — does not load Whisper on the UI thread (that froze Ubuntu VMs).
        """
        try:
            applied = self.stt.set_language(mode)
        except Exception as exc:
            logging.exception("Language switch failed")
            self._ui("result", f"Language switch failed: {exc}", "bad")
            if announce:
                self.tts.speak("Language switch failed.")
            return
        labels = {
            "auto": ("Auto bilingual mode.", "الوضع التلقائي: العربية والإنجليزية."),
            "en": ("English mode.", "English mode."),
            "ar": ("Arabic mode. You can say افتح جوجل.", "الوضع العربي. يمكنك أن تقول: افتح جوجل."),
        }
        en_msg, ar_msg = labels.get(applied, labels["auto"])
        spoken = ar_msg if applied == "ar" else en_msg
        self.gui.emit("language", mode=applied)
        self.gui.emit("status", text=f"speech language={applied}")
        self._log(f"Speech language → {applied}", "info")
        self._ui("result", spoken, "ok")
        if announce:
            self.tts.speak(spoken)

    def run(self) -> None:
        logging.info("Starting %s", APP_NAME)
        try:
            self.gui.run()
        finally:
            self.shutdown()

    def quit(self) -> None:
        self.gui.emit("quit")

    def shutdown(self) -> None:
        self._stop.set()
        if self.mic is not None:
            self.mic.stop()
        self.tts.shutdown()
        logging.info("Shutdown complete")

    def _load_models(self) -> None:
        if self.wake_enabled:
            try:
                from wake_word import WakeWordDetector

                self.wake = WakeWordDetector(self._wake_model_choice(), threshold=self._threshold_choice())
                self.wake_aliases = self._load_wake_aliases()
                self._log(f"Wake word ready: {self.wake.name} (threshold {self.wake.threshold:.2f})", "ok")
            except Exception as exc:
                self.wake = None
                self._log(f"Wake word unavailable: {exc}", "warn")
                self.gui.emit("hint", text="Click to talk")
        self._apps_ready = False
        if LAZY_APP_CATALOG:
            self._log("App list loads on first open/close (lean mode).", "info")
        else:
            self._ensure_app_catalog()
        started = time.monotonic()
        if self.stt.load():
            if self._apps_ready:
                try:
                    from app_catalog import CATALOG

                    self.stt.set_app_names(CATALOG.allowed_names())
                except Exception:
                    pass
            report = self.stt.load_report()
            logging.info(report)
            print(report, flush=True)
            self._log(report, "info")
            self._log(f"Speech recognition ready: {self.stt.describe()} "
                      f"({time.monotonic() - started:.1f}s)", "ok")
            if STT_PREWARM and self.stt.backend == "whisper" and not self.stt.is_model_ready():
                self.gui.emit("status", text="Warming speech model… say Hey Nova when Ready.")
                threading.Thread(target=self._prewarm_stt, name="ks-stt-warm", daemon=True).start()
            else:
                self.gui.emit("status", text="Ready. Say the wake word or press Talk.")
            # Windows can scan apps early; Linux .desktop walks stall weak VMs — wait for open.
            from config import IS_LINUX

            if LAZY_APP_CATALOG and not self._apps_ready and not IS_LINUX:
                threading.Thread(
                    target=self._ensure_app_catalog,
                    name="ks-apps-bg",
                    daemon=True,
                ).start()
        if self.stt.last_error:
            self._log(self.stt.last_error, "warn")
            if "faster-whisper" in (self.stt.last_error or "").lower():
                self.gui.emit(
                    "status",
                    text="Install speech: pip install -r requirements.txt",
                )
        if self.tts.last_error:
            self._log(self.tts.last_error, "warn")
        isa = os.environ.get("CT2_FORCE_CPU_ISA", "auto")
        self._log(f"CPU decode ISA: {isa} (set KS_CT2_ISA=GENERIC only if AVX crashes).", "info")

    def _prewarm_stt(self) -> None:
        """Load the deferred Whisper model so the first wake does not burn the listen window."""
        try:
            self._log("Warming speech model in background…", "info")
            t0 = time.monotonic()
            self.stt.ensure_for_listen()
            self._log(
                f"Speech model warm: {self.stt.describe()} ({time.monotonic() - t0:.1f}s)",
                "ok",
            )
            self.gui.emit("status", text="Ready. Say the wake word or press Talk.")
        except Exception as exc:
            self._log(f"Speech warm failed: {exc}", "warn")
            self.gui.emit("status", text="Ready (model loads on first command).")

    def _ensure_app_catalog(self) -> None:
        if self._apps_ready:
            return
        try:
            from app_catalog import CATALOG

            count = CATALOG.refresh()
            self._apps_ready = True
            self._log(f"Found {count} installed apps.", "info")
            try:
                self.stt.set_app_names(CATALOG.allowed_names())
            except Exception:
                pass
        except Exception as exc:
            self._log(f"App catalog unavailable: {exc}", "warn")

    def toggle_listen(self) -> None:
        if self._state in {"capture", "warming"}:
            self.stop_from_ui()
        else:
            self.request_capture()

    def request_capture(self) -> None:
        if self.mic is None:
            self.gui.emit("error", text="No microphone available. Type the command in the dashboard.")
            self.gui.emit("show_dashboard")
            return
        if self._state in {"capture", "warming", "processing"}:
            return
        self._manual.set()

    def finish_capture(self) -> None:
        if self._state == "capture":
            self._finish_now.set()

    def stop_from_ui(self) -> None:
        if self._state in {"capture", "warming"}:
            self._abort_quiet = False
            self._abort.set()
        else:
            self._ui("idle")

    def confirm_from_ui(self) -> None:
        self._quiet_abort()
        self.submit_text("confirm", source="gui")

    def cancel_from_ui(self) -> None:
        self._quiet_abort()
        self.submit_text("cancel", source="gui")

    def _quiet_abort(self) -> None:
        if self._state in {"capture", "warming"}:
            self._abort_quiet = True
            self._abort.set()

    def submit_text(self, text: str, source: str = "typed") -> None:
        threading.Thread(target=self._handle_text, args=(text, source), name="ks-cmd", daemon=True).start()

    def _voice_loop(self) -> None:
        try:
            self.mic = MicStream(self.args.mic)
            self.mic.start()
        except Exception as exc:
            self.mic = None
            self.gui.emit("error", text=f"Microphone unavailable ({exc}). You can still type commands.")
            self.gui.emit("hint", text="No microphone · right-click")
            return

        last_wake = 0.0
        window = max(1, int(WAKE_VERIFY_SEC * SAMPLE_RATE / CHUNK_SAMPLES))
        recent: deque = deque(maxlen=window)
        voiced: deque = deque(maxlen=window)
        silent_chunks = 0
        while not self._stop.is_set():
            chunk = self.mic.read(timeout=0.5)
            if chunk is None:
                continue
            recent.append(chunk)
            enroll = self._enroll
            if enroll is not None:
                enroll.feed(chunk)
                continue
            if self._state == "capture":
                self._capture_step(chunk)
                continue
            if self._state in {"processing", "warming"}:
                continue
            if self.tts.is_busy():
                self._wake_dirty = True
                continue
            if self._followup_after_tts:
                self._followup_after_tts = False
                if self._pending is not None or self._awaiting is not None:
                    self._begin_capture("followup")
                    continue
                if self._conversation:
                    self._begin_capture("conversation")
                    continue
            if self._manual.is_set():
                self._manual.clear()
                self._begin_capture("button")
                continue
            wake = self.wake
            if wake is None:
                continue
            if self._wake_dirty:
                wake.reset()
                self._wake_dirty = False
                silent_chunks = 0
            # Biggest idle win: do not run ONNX wake models on silence.
            energy = rms_level(chunk)
            if energy < WAKE_ENERGY_MIN:
                silent_chunks += 1
                voiced.append(False)
                if silent_chunks == 12:
                    wake.reset()
                continue
            silent_chunks = 0
            # Always feed every chunk — openWakeWord is a streaming pipeline.
            # WAKE_STRIDE only throttles the threshold check, never drops audio.
            score = wake.process(chunk)
            wake_ticks = getattr(self, "_wake_ticks", 0) + 1
            self._wake_ticks = wake_ticks
            self._wake_peak = max(float(getattr(self, "_wake_peak", 0.0)), float(score))
            voiced.append(self.speech_gate.is_voiced(chunk))
            if (wake_ticks % WAKE_STRIDE) != 0:
                continue
            score = float(getattr(self, "_wake_peak", score))
            self._wake_peak = 0.0
            now = time.monotonic()
            if score >= max(0.25, wake.threshold - 0.20) and score < wake.threshold:
                if now - getattr(self, "_wake_near_log", 0.0) > 1.0:
                    self._wake_near_log = now
                    logging.info("Wake near-miss %.3f (need %.3f)", score, wake.threshold)
            if score >= wake.threshold and now - last_wake > WAKE_COOLDOWN_SEC:
                last_wake = now
                wake.reset()
                speech_sec = sum(voiced) * CHUNK_SAMPLES / SAMPLE_RATE
                # Only apply the optional VAD gate to weak scores; strong hits are trusted.
                if (
                    WAKE_SPEECH_GATE_SEC > 0
                    and score < max(wake.threshold + 0.12, 0.62)
                    and speech_sec < WAKE_SPEECH_GATE_SEC
                ):
                    self.gate_rejects += 1
                    logging.info("Wake %.3f ignored: only %.2fs of speech", score, speech_sec)
                    continue
                if self.args.verify:
                    ok, heard = self.stt.verify_keyword(np.concatenate(list(recent)), self.args.wake_phrase,
                                                        tuple(self.wake_aliases))
                    if ok is False:
                        logging.info("Wake %.3f rejected by verifier: %r", score, heard)
                        if self.args.collect_negatives:
                            self._save_hard_negative(np.concatenate(list(recent)))
                        continue
                    logging.info("Wake %.3f verified: %r", score, heard)
                else:
                    logging.info("Wake word %.3f", score)
                self._begin_capture("wake")

    def _wake_model_choice(self) -> str:
        """The personal model from 'Train my voice' wins over the default one."""
        if self.args.wake_model == WAKE_MODEL:
            from personalize import personal_model_path

            personal = personal_model_path(self._wake_base_name())
            if personal.is_file():
                return str(personal)
        return self.args.wake_model

    def _wake_base_name(self) -> str:
        return Path(self.args.wake_model).stem.replace("_personal", "")

    def _threshold_choice(self):
        if self.args.threshold is not None:
            return self.args.threshold
        return WAKE_THRESHOLD if os.environ.get("KS_WAKE_THRESHOLD") else None

    def _load_wake_aliases(self) -> list:
        from personalize import load_aliases

        return load_aliases(self._wake_base_name())

    def _save_hard_negative(self, audio) -> None:
        try:
            from wake_word import find_wake_model

            model = find_wake_model(self.args.wake_model)
            name = model.stem if model else "wake"
            folder = MODELS_DIR / "custom" / f"{name}_samples" / "negative"
            folder.mkdir(parents=True, exist_ok=True)
            np.save(folder / f"auto_{int(time.time() * 1000)}.npy", audio.astype(np.int16))
        except Exception as exc:
            logging.warning("Could not save hard negative: %s", exc)

    def _begin_capture(self, reason: str) -> None:
        """Open the listen window. If the STT model is still deferred, warm it first
        so the start-timeout clock does not tick while the VM loads Whisper."""
        self._abort.clear()
        self._finish_now.clear()
        self._abort_quiet = False
        self._capture_reason = reason
        cloud_ready = self.cloud is not None and self.cloud.online
        if reason in {"wake", "button"} and not cloud_ready and not self.stt.is_model_ready():
            self._state = "warming"
            self.gui.emit("listen", active=True)
            downloaded = (WHISPER_DIR / str(self.stt.model_name or "") / "model.bin").is_file()
            self._ui(
                "thinking",
                "Loading the speech model… wait for the beep." if downloaded else
                "First-time speech download… wait for the beep (or run download_models.py).",
                "muted",
            )
            threading.Thread(
                target=self._warm_stt_then_listen,
                args=(reason,),
                name="ks-stt-ready",
                daemon=True,
            ).start()
            return
        self._start_listening(reason)

    def _warm_stt_then_listen(self, reason: str) -> None:
        stop_hb = threading.Event()

        def _heartbeat() -> None:
            elapsed = 0
            while not stop_hb.wait(5.0):
                elapsed += 5
                self._ui(
                    "thinking",
                    f"Still loading speech… {elapsed}s (first download only).",
                    "muted",
                )
                print(f"STT_WARM waiting… {elapsed}s", flush=True)

        threading.Thread(target=_heartbeat, name="ks-stt-hb", daemon=True).start()
        try:
            print("STT_WARM begin ensure_for_listen", flush=True)
            self.stt.ensure_for_listen()
            print("STT_WARM done — starting listen", flush=True)
        except Exception as exc:
            self._state = "idle"
            self.gui.emit("listen", active=False)
            msg = str(exc)
            if "faster-whisper" in msg.lower() or "faster_whisper" in msg.lower():
                msg = "Install speech engine: pip install -r requirements.txt"
            self._ui("result", msg, "warn")
            return
        finally:
            stop_hb.set()
        if self._stop.is_set():
            self._state = "idle"
            self.gui.emit("listen", active=False)
            return
        if self._abort.is_set():
            self._abort.clear()
            self._state = "idle"
            self.gui.emit("listen", active=False)
            if not self._abort_quiet:
                self._ui("idle")
            self._abort_quiet = False
            return
        self._start_listening(reason)

    def _start_listening(self, reason: str) -> None:
        start_timeout = CAPTURE_START_TIMEOUT_SEC
        if reason == "followup":
            start_timeout = max(6.0, CAPTURE_START_TIMEOUT_SEC * 0.6)
        elif reason == "conversation":
            start_timeout = CONVERSATION_IDLE_SEC
        if reason in {"wake", "button"}:
            self._conversation = CONVERSATION_MODE
            self._conv_misses = 0
        short_answers_ok = reason in {"followup", "conversation"}
        self.recorder.reset(start_timeout=start_timeout, min_speech=0.12 if short_answers_ok else 0.25)
        self._capture_reason = reason
        self._capture_t0 = time.monotonic()
        self._state = "capture"
        self.gui.emit("listen", active=True)
        if reason in {"wake", "button"} and EARCON:
            play_earcon("wake")
        if reason == "followup" and self._pending is not None:
            self._ui("confirm", f"{self._confirm_prompt(self._pending[1])}  Say confirm or cancel.", "warn")
        elif reason == "followup" and self._awaiting is not None:
            self._ui("listening", self._awaiting["question"], "info")
        elif reason == "conversation":
            self._ui("listening", "Still listening… say “bye” to stop.", "muted")
        else:
            self._ui("listening", "Listening… speak now.", "muted")

    def _capture_step(self, chunk) -> None:
        self.gui.emit("level", value=rms_level(chunk))
        reason = self._capture_reason
        if self._abort.is_set():
            self._abort.clear()
            self._state = "idle"
            self.gui.emit("listen", active=False)
            if not self._abort_quiet:
                self._conversation = False
                if reason == "followup" and self._pending is not None:
                    self.submit_text("cancel", source="gui")
                else:
                    self._awaiting = None
                    self._ui("idle")
            self._abort_quiet = False
            return

        status = self.recorder.feed(chunk)
        if self._finish_now.is_set():
            self._finish_now.clear()
            status = "done" if self.recorder.heard_speech else "timeout"

        if status == "done":
            audio = self.recorder.audio()
            capture_ms = (time.monotonic() - self._capture_t0) * 1000.0
            self._state = "processing"
            self.gui.emit("listen", active=False)
            self._ui("thinking", "Working on it…", "muted")
            threading.Thread(
                target=self._handle_audio,
                args=(audio, reason, capture_ms),
                name="ks-stt",
                daemon=True,
            ).start()
        elif status == "timeout":
            self._state = "idle"
            self.gui.emit("listen", active=False)
            if reason == "followup" and self._pending is not None:
                self._clear_pending("No answer, so the delete was cancelled.")
                self.tts.speak("Delete cancelled.")
            elif reason == "followup" and self._awaiting is not None:
                self._awaiting = None
                self._ui("result", "No answer, so I left it.", "muted")
            elif reason == "conversation":
                self._end_conversation("Conversation ended.")
            else:
                self._ui(
                    "result",
                    "I didn't hear a command. Say Hey Nova, wait for the beep, then speak.",
                    "muted",
                )

    def _cloud_apps(self) -> list:
        names = []
        if self._apps_ready:
            try:
                from app_catalog import CATALOG

                names = CATALOG.allowed_names()
            except Exception:
                names = []
        return names or sorted({k for k in SPOKEN_APP_MAP if k.isascii()})

    @staticmethod
    def _cloud_files() -> list:
        try:
            return sorted(p.name for p in WORKSPACE.iterdir() if not p.name.startswith("."))[:60]
        except OSError:
            return []

    def _cloud_to_parsed(self, cloud) -> Optional[list]:
        """Gemini's command, unless the rules refuse it or a follow-up answer is expected."""
        rules = parse_commands(cloud.text, language=cloud.language) if cloud.text else []
        if rules and rules[0].intent == Intent.DANGEROUS:
            return rules
        if self._pending is not None or self._awaiting is not None:
            return None
        try:
            intent = Intent[cloud.intent]
        except KeyError:
            intent = Intent.UNKNOWN
        if intent == Intent.UNKNOWN or cloud.confidence < 0.45:
            return rules if rules and rules[0].intent != Intent.UNKNOWN else None
        return [ParsedCommand(intent=intent, slots=dict(cloud.slots), raw_text=cloud.text or intent.value,
                              confidence=max(0.9, cloud.confidence), language=cloud.language or "en")]

    def _handle_cloud_audio(self, audio, reason: str, capture_ms: float) -> bool:
        """True when handled online; False means offline, so use Whisper."""
        cloud = self.cloud.understand(audio, apps=self._cloud_apps(), files=self._cloud_files())
        if cloud is None:
            if not self.cloud.online:
                self.gui.emit("status", text="Offline — using the local speech model.")
            return False
        self._state = "idle"
        self._utterance_reason = reason
        logging.info("CLOUD %s %.0fms lang=%s intent=%s slots=%s text=%r", cloud.source, cloud.ms,
                     cloud.language, cloud.intent, cloud.slots, cloud.text)
        self.gui.emit("status", text=f"heard via {cloud.source}")
        if not cloud.text and (not cloud.intent or cloud.intent == "UNKNOWN"):
            if reason == "conversation":
                self._conversation_miss("")
            elif reason == "followup" and self._pending is not None:
                self._ui("result", "Say confirm or cancel.", "warn")
                self.tts.speak("Please say confirm or cancel.")
                self._followup_after_tts = True
            else:
                self._awaiting = None
                self._ui("result", "Sorry, I didn't catch that.", "muted")
            return True
        self._handle_text(
            cloud.text or (cloud.intent or ""),
            source="voice",
            language=cloud.language or None,
            capture_ms=capture_ms,
            stt_ms=cloud.ms,
            decode_count=0,
            preparsed=self._cloud_to_parsed(cloud) if cloud.intent else None,
        )
        self._continue_conversation()
        return True

    def _handle_audio(self, audio, reason: str, capture_ms: float = 0.0) -> None:
        if self.cloud is not None and self.cloud.online:
            try:
                if self._handle_cloud_audio(audio, reason, capture_ms):
                    return
            except Exception:
                logging.exception("Cloud understanding failed; using the local model")
        try:
            if not self.stt.ready.is_set():
                self._ui("thinking", "Loading the speech model…", "muted")
            started = time.monotonic()
            result = self.stt.transcribe(audio)
            if not isinstance(result, TranscriptionResult):
                result = TranscriptionResult(text=str(result or ""))
            stt_ms = (time.monotonic() - started) * 1000.0
            logging.info(
                "STT %.0fms for %.1fs audio: lang=%s p=%.2f decodes=%d text=%r",
                stt_ms,
                len(audio) / 16000,
                result.language,
                result.language_probability,
                getattr(result, "decode_count", 0),
                result.text,
            )
        except STTNetworkError as exc:
            self._state = "idle"
            self._ui("result", str(exc), "bad")
            self._log(str(exc), "bad")
            self.tts.speak(str(exc))
            return
        except Exception as exc:
            self._state = "idle"
            logging.exception("Speech recognition failed")
            self._ui("result", f"Speech recognition failed: {exc}", "bad")
            return

        self._state = "idle"
        self._utterance_reason = reason
        if reason == "conversation" and (result.uncertain or not result.text):
            # Background talk or a cough: stay quiet, give up after a few in a row.
            self._conversation_miss(result.text or "")
            return
        if result.uncertain:
            msg = (
                "I didn't catch which language that was. Please repeat in English or Arabic."
                if (result.language or "en") != "ar"
                else "لم أتعرّف على اللغة جيدًا. من فضلك أعد بالعربية أو بالإنجليزية."
            )
            self.gui.emit("status", text=f"language uncertain ({result.language or '?'} "
                                         f"{result.language_probability:.0%})")
            logging.info(
                "TIMING cmd capture=%.0fms stt=%.0fms nlu=0ms action=0ms total=%.0fms "
                "decodes=%d uncertain=1 text=%r",
                capture_ms, stt_ms, capture_ms + stt_ms,
                getattr(result, "decode_count", 0), result.text,
            )
            self._ui("result", msg, "warn")
            self.tts.speak(msg)
            return
        if not result.text:
            if reason == "followup" and self._pending is not None:
                self._ui("result", "Say confirm or cancel.", "warn")
                self.tts.speak("Please say confirm or cancel.")
                self._followup_after_tts = True
            else:
                self._awaiting = None
                self._ui("result", "Sorry, I didn't catch that.", "muted")
            return
        # Locked mode wins over per-utterance detection for NLU routing.
        nlu_lang = result.language
        if self.stt.language in {"en", "ar"}:
            nlu_lang = self.stt.language
        self._handle_text(
            result.text,
            source="voice",
            language=nlu_lang,
            capture_ms=capture_ms,
            stt_ms=stt_ms,
            decode_count=getattr(result, "decode_count", 0),
        )
        self._continue_conversation()

    def _continue_conversation(self) -> None:
        """Keep the conversation open: listen again once the reply has been spoken."""
        if not self._conversation or self._stop.is_set():
            return
        if self._pending is not None or self._awaiting is not None:
            return
        self._followup_after_tts = True

    def _conversation_miss(self, heard: str) -> None:
        self._conv_misses += 1
        logging.info("Conversation: ignored %r (%d/%d)", heard, self._conv_misses, CONVERSATION_MAX_MISSES)
        if self._conv_misses >= CONVERSATION_MAX_MISSES:
            self._end_conversation("Conversation ended.")
            return
        self._ui("listening", "Still listening… say “bye” to stop.", "muted")
        self._followup_after_tts = True

    def _end_conversation(self, message: str = "") -> None:
        self._conversation = False
        self._conv_misses = 0
        if message:
            self._ui("result", message, "muted")
        else:
            self._ui("idle")

    def _handle_text(
        self,
        text: str,
        source: str,
        language: Optional[str] = None,
        capture_ms: float = 0.0,
        stt_ms: float = 0.0,
        decode_count: int = 0,
        preparsed: Optional[list] = None,
    ) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        if not self._busy.acquire(blocking=False):
            self.gui.emit("status", text="Still working on the previous command.")
            return
        try:
            self._process(
                cleaned,
                source,
                language=language,
                capture_ms=capture_ms,
                stt_ms=stt_ms,
                decode_count=decode_count,
                preparsed=preparsed,
            )
        except Exception as exc:
            logging.exception("Command pipeline failed")
            self.gui.emit("validation", state=ValidationState.ERROR.value, reason=str(exc), action="")
            self._log(f"Pipeline error: {exc}", "bad")
            self._ui("result", "Something went wrong, but I am still running.", "bad")
            self.tts.speak("Something went wrong, but I am still running.")
        finally:
            self._busy.release()

    def _process(
        self,
        text: str,
        source: str,
        language: Optional[str] = None,
        capture_ms: float = 0.0,
        stt_ms: float = 0.0,
        decode_count: int = 0,
        preparsed: Optional[list] = None,
    ) -> None:
        total_t0 = time.monotonic()
        self.gui.emit("heard", text=text)
        if language:
            self.gui.emit("status", text=f"language={language}")
        if source != "gui":
            lang_note = f" [{language}]" if language else ""
            self._ui("thinking", f"“{text}”{lang_note}", "info")
        nlu_t0 = time.monotonic()
        commands = preparsed or parse_commands(text, language=language)
        nlu_ms = (time.monotonic() - nlu_t0) * 1000.0
        parsed = commands[0]
        slots = ", ".join(f"{k}={v}" for k, v in parsed.slots.items())
        self.gui.emit("intent", intent=parsed.intent.value, confidence=parsed.confidence, slots=slots)
        logging.info("Heard [%s]: %s -> %s %s %.2f lang=%s", source, text, parsed.intent.value,
                     parsed.slots, parsed.confidence, parsed.language)
        # Stash timings for the execute path / early returns.
        self._timing = {
            "capture_ms": capture_ms,
            "stt_ms": stt_ms,
            "nlu_ms": nlu_ms,
            "decode_count": decode_count,
            "t0": total_t0,
            "text": text,
        }

        if self._pending is not None and time.monotonic() - self._pending_at > CONFIRM_TIMEOUT_SEC:
            self._clear_pending("The pending delete expired.")

        if self._pending is not None:
            if parsed.intent == Intent.CONFIRM:
                self._run_pending_delete()
                return
            if parsed.intent == Intent.CANCEL:
                self._clear_pending("Delete cancelled.")
                self.tts.speak("Delete cancelled.")
                return
            self.gui.emit("status", text="A delete is waiting. Say confirm or cancel, or use the buttons.")
            self._ui("confirm", "A delete is waiting. Say confirm or cancel.", "warn")
            self.tts.speak("Please confirm or cancel the delete first.")
            if source == "voice":
                self._followup_after_tts = True
            return

        if self._awaiting is not None and source != "gui":
            awaiting, self._awaiting = self._awaiting, None
            fresh = time.monotonic() - awaiting["at"] <= CONFIRM_TIMEOUT_SEC
            standalone = (parsed.intent not in (Intent.UNKNOWN, Intent.CONFIRM, Intent.CANCEL)
                          and parsed.confidence >= 0.85 and len(text.split()) >= 2
                          and missing_slot(parsed, language=parsed.language) is None)
            if fresh and parsed.intent == Intent.CANCEL:
                self._ui("result", "Okay, cancelled.", "muted")
                self.tts.speak("Okay, cancelled.")
                return
            if fresh and parsed.intent != Intent.DANGEROUS and not standalone:
                value = answer_to_slot(awaiting["slot"], text)
                if not value:
                    self._ui("result", "Sorry, I didn't catch that.", "muted")
                    return
                merged = {**awaiting.get("slots", {}), awaiting["slot"]: value}
                parsed = ParsedCommand(
                    intent=awaiting["intent"],
                    slots=merged,
                    raw_text=text,
                    confidence=0.9,
                    language=awaiting.get("language", "en"),
                )
                self.gui.emit("intent", intent=parsed.intent.value, confidence=parsed.confidence,
                              slots=", ".join(f"{k}={v}" for k, v in parsed.slots.items()))
                logging.info("Follow-up answer %r -> %s %s", text, parsed.intent.value, parsed.slots)
                commands = [parsed]

        for index, parsed in enumerate(commands):
            if parsed.intent in (Intent.CONFIRM, Intent.CANCEL):
                self.gui.emit("validation", state="IDLE", reason="Nothing is waiting for confirmation.", action="")
                self._ui("result", "Nothing is waiting for confirmation.", "muted")
                return

            if parsed.intent == Intent.SET_LANGUAGE:
                mode = parsed.slots.get("language") or "auto"
                self._log_timing(0.0)
                self.set_speech_language(mode, announce=True)
                return

            if parsed.intent == Intent.DANGEROUS:
                reason = parsed.slots.get("reason", "That request is not allowed.")
                self.gui.emit("validation", state=ValidationState.BLOCKED.value, reason=reason,
                              action="(refused by the safety guard)")
                self._log(f"SECURITY refused {text!r}: {reason}", "bad")
                logging.warning("Security refusal: %r -> %s", text, reason)
                self._log_timing(0.0)
                self._ui("result", f"Refused: {reason}", "bad")
                self.tts.speak(reason)
                return

            missing = missing_slot(parsed, language=parsed.language)
            if missing is not None and parsed.intent != Intent.UNKNOWN:
                slot, question = missing
                self._awaiting = {
                    "intent": parsed.intent,
                    "slot": slot,
                    "question": question,
                    "slots": dict(parsed.slots),
                    "language": parsed.language,
                    "at": time.monotonic(),
                }
                self.gui.emit("status", text=question)
                self._ui("listening" if source == "voice" else "result", question, "info")
                self.tts.speak(question)
                if self.mic is not None and source == "voice":
                    self._followup_after_tts = True
                return

            if parsed.intent == Intent.CONVERSATION_END:
                self._conversation = False
                self._conv_misses = 0

            if (parsed.intent == Intent.UNKNOWN or parsed.confidence < 0.45) and \
                    source == "voice" and self._utterance_reason == "conversation":
                self._log(f"Conversation: not a command {text!r}", "info")
                self._conversation_miss(text)
                self._followup_after_tts = False
                return
            if parsed.intent not in (Intent.UNKNOWN,) and parsed.confidence >= 0.45:
                self._conv_misses = 0

            if parsed.intent == Intent.UNKNOWN or parsed.confidence < 0.45:
                fb = fallback_text(parsed.language, text)
                self.gui.emit(
                    "validation",
                    state=ValidationState.BLOCKED.value,
                    reason=fb,
                    action="(blocked — raw voice is never a command)",
                )
                self._log(f"Unmapped: {text!r}", "warn")
                self._log_timing(0.0)
                self._ui("result", f"“{text}” is not a command I know.", "bad")
                self.tts.speak(fb)
                return

            if parsed.intent == Intent.LIST_APPS:
                self._ensure_app_catalog()
            elif parsed.intent in (Intent.OPEN_APP, Intent.CLOSE_APP):
                # Whitelist apps (browser, chrome, …) launch without waiting for a
                # full .desktop / Start-menu scan — that scan stalls weak Ubuntu VMs.
                if self._apps_ready:
                    pass
                elif LAZY_APP_CATALOG:
                    threading.Thread(
                        target=self._ensure_app_catalog,
                        name="ks-apps",
                        daemon=True,
                    ).start()
                else:
                    self._ensure_app_catalog()
            result = validate(parsed)
            self.gui.emit("validation", state=result.state.value, reason=result.reason, action=result.action)

            if result.state in (ValidationState.BLOCKED, ValidationState.ERROR):
                label = "BLOCKED" if result.state == ValidationState.BLOCKED else "ERROR"
                self._log(f"{label} {parsed.intent.value}: {result.reason}", "bad")
                self._log_timing(0.0)
                self._ui("result", f"Blocked: {result.reason}", "bad")
                self.tts.speak(result.reason)
                return

            if result.state == ValidationState.NEEDS_CONFIRM:
                self._pending = (parsed, result)
                self._pending_at = time.monotonic()
                prompt = self._confirm_prompt(result)
                self.gui.emit("confirm_ready", ready=True)
                self._log(f"PENDING {prompt}", "warn")
                self._log_timing(0.0)
                self._ui("confirm", f"{prompt}  Say confirm or cancel.", "warn")
                self.tts.speak(f"{prompt} Say confirm or cancel.")
                if self.mic is not None:
                    self._followup_after_tts = True
                return

            self._run_validated(parsed, result)
            if index + 1 < len(commands):
                slots = ", ".join(f"{k}={v}" for k, v in commands[index + 1].slots.items())
                self.gui.emit(
                    "intent",
                    intent=commands[index + 1].intent.value,
                    confidence=commands[index + 1].confidence,
                    slots=slots,
                )

    @staticmethod
    def _confirm_prompt(result: ValidationResult) -> str:
        if getattr(result, "confirm_prompt", ""):
            return result.confirm_prompt
        target = result.resolved_path.name if result.resolved_path else "that item"
        return f"Delete {target}?"

    def _run_pending_delete(self) -> None:
        if not self._pending:
            return
        parsed, result = self._pending
        self._pending = None
        self.gui.emit("confirm_ready", ready=False)
        result.state = ValidationState.SAFE
        result.reason = "Delete confirmed by the user."
        self.gui.emit("validation", state=result.state.value, reason=result.reason, action=result.action)
        self._run_validated(parsed, result)

    def _clear_pending(self, message: str) -> None:
        self._pending = None
        self._followup_after_tts = False
        self.gui.emit("confirm_ready", ready=False)
        self.gui.emit("status", text=message)
        self._log(message, "warn")
        self.gui.emit("validation", state="IDLE", reason=message, action="(not executed)")
        self._ui("result", message, "warn")

    def _log_timing(self, action_ms: float = 0.0) -> None:
        t = self._timing or {}
        capture_ms = float(t.get("capture_ms", 0.0))
        stt_ms = float(t.get("stt_ms", 0.0))
        nlu_ms = float(t.get("nlu_ms", 0.0))
        total = capture_ms + stt_ms + nlu_ms + action_ms
        logging.info(
            "TIMING cmd capture=%.0fms stt=%.0fms nlu=%.0fms action=%.0fms total=%.0fms "
            "decodes=%s text=%r",
            capture_ms,
            stt_ms,
            nlu_ms,
            action_ms,
            total,
            t.get("decode_count", 0),
            t.get("text", ""),
        )

    def _open_announce_label(self, parsed: ParsedCommand, result: ValidationResult) -> str:
        """Human label for 'Opening …' — prefer what the user said (Google vs Chrome)."""
        slot = (parsed.slots.get("app") or "").strip().lower()
        if slot in {"google", "جوجل", "قوقل", "حوحل"}:
            return "Google"
        if result.catalog_app is not None:
            return result.catalog_app.name
        from executor import _friendly

        return _friendly(result.app_id)

    def _await_tts(self, timeout: float = 2.8) -> None:
        """Block briefly so SAPI finishes before Chrome/Electron steal the audio device."""
        deadline = time.monotonic() + max(0.2, timeout)
        # Let the worker pick the sentence up.
        time.sleep(0.05)
        while self.tts.is_busy() and time.monotonic() < deadline:
            time.sleep(0.04)

    def _run_validated(self, parsed: ParsedCommand, result: ValidationResult) -> None:
        # Announce open/close BEFORE the app launches — Chrome steals the output device
        # and "Opening Google" after Popen is often silent on Windows.
        pre_spoken = ""
        if parsed.intent == Intent.OPEN_APP:
            label = self._open_announce_label(parsed, result)
            pre_spoken = f"Opening {label}."
            self.gui.emit("status", text=pre_spoken)
            self._ui("result", pre_spoken, "ok")
            logging.info("TTS speak: %r (before launch)", pre_spoken)
            if EARCON:
                play_earcon("ok")
            self.tts.speak(pre_spoken)
            self._await_tts()
        elif parsed.intent == Intent.CLOSE_APP:
            label = self._open_announce_label(parsed, result)
            if result.catalog_app is not None:
                label = result.catalog_app.name
            elif not (parsed.slots.get("app") or "").strip():
                label = result.close_query or "that app"
            pre_spoken = f"Closing {label}."
            self.gui.emit("status", text=pre_spoken)
            self._ui("result", pre_spoken, "ok")
            logging.info("TTS speak: %r (before close)", pre_spoken)
            if EARCON:
                play_earcon("ok")
            self.tts.speak(pre_spoken)
            self._await_tts(1.6)

        action_t0 = time.monotonic()
        outcome: ExecutionResult = execute(parsed, result)
        action_ms = (time.monotonic() - action_t0) * 1000.0
        self._log_timing(action_ms)
        tag = "ok" if outcome.ok else "bad"
        self._log(f"{parsed.intent.value}  |  {outcome.display_command}\n{outcome.details}", tag)
        if pre_spoken and outcome.ok:
            # Already announced; keep UI on the pre-speak line.
            self.gui.emit("status", text=outcome.spoken)
            return
        self.gui.emit("status", text=outcome.spoken if outcome.ok else f"Failed: {outcome.spoken}")
        shown = outcome.spoken
        if parsed.intent == Intent.LIST_FILES and outcome.ok and outcome.details != "(empty)":
            names = [row.split("  ")[-1].strip() for row in outcome.details.splitlines()]
            preview = ", ".join(names[:6]) + ("…" if len(names) > 6 else "")
            shown = f"{outcome.spoken} {preview}"
        self._ui("result", shown, "ok" if outcome.ok else "bad")
        self.tts.speak(outcome.spoken, alt=getattr(outcome, "spoken_alt", "") or None)

    def _monitor_loop(self) -> None:
        psutil.cpu_percent(interval=None)
        proc = psutil.Process()
        proc.cpu_percent(interval=None)
        self._idle_stats_at = time.monotonic()
        while not self._stop.is_set():
            # Metrics only while the dashboard is open — pill-only mode stays quiet.
            if self.gui.dashboard_visible:
                try:
                    cpu = psutil.cpu_percent(interval=None)
                    mem = psutil.virtual_memory()
                    disk = psutil.disk_usage(str(WORKSPACE.anchor or "/"))
                    gb = 1024 ** 3
                    self.gui.emit(
                        "metrics",
                        cpu=float(cpu),
                        ram=float(mem.percent),
                        ram_text=f"{mem.used / gb:.1f}/{mem.total / gb:.1f} GB  {mem.percent:.0f}%",
                        disk=float(disk.percent),
                    )
                except Exception as exc:
                    logging.warning("Monitor error: %s", exc)
            now = time.monotonic()
            if now - self._idle_stats_at >= float(IDLE_STATS_SEC):
                self._idle_stats_at = now
                try:
                    rss_mb = proc.memory_info().rss / (1024 * 1024)
                    pcpu = proc.cpu_percent(interval=None)
                    logging.info(
                        "IDLE cpu=%.1f%% rss=%.0fMB state=%s dashboard=%s",
                        pcpu,
                        rss_mb,
                        self._state,
                        self.gui.dashboard_visible,
                    )
                except Exception as exc:
                    logging.warning("Idle stats error: %s", exc)
            wait = MONITOR_INTERVAL_SEC if self.gui.dashboard_visible else max(MONITOR_INTERVAL_SEC, 8.0)
            self._stop.wait(wait)

    def _trigger_loop(self) -> None:
        while not self._stop.is_set():
            try:
                for trig in self.triggers.poll():
                    self._on_trigger(trig.action, trig.id)
            except Exception as exc:
                logging.warning("Trigger poll error: %s", exc)
            self._stop.wait(TRIGGER_POLL_SEC)

    def _on_trigger(self, text: str, trigger_id: str) -> None:
        """Run a trigger action through the same SAFE-only gate as spoken commands."""
        if self._state != "idle" or self._busy.locked() or self.tts.is_busy():
            logging.info("trigger %s deferred: assistant busy", trigger_id)
            return
        prepared = prepare_action(text)
        if prepared.kind == "skip":
            logging.info("trigger %s skipped: %s", trigger_id, prepared.skip_reason)
            self._log(f"trigger {trigger_id} skipped: {prepared.skip_reason}", "warn")
            return
        if not self._busy.acquire(blocking=False):
            logging.info("trigger %s deferred: busy lock", trigger_id)
            return
        try:
            logging.info("trigger %s fired: %s", trigger_id, text)
            self._log(f"trigger {trigger_id}: {text}", "info")
            if prepared.kind == "speak":
                self.gui.emit("status", text=prepared.speak_text)
                self._ui("result", prepared.speak_text, "ok")
                self.tts.speak(prepared.speak_text)
                return
            assert prepared.parsed is not None and prepared.result is not None
            slots = ", ".join(f"{k}={v}" for k, v in prepared.parsed.slots.items())
            self.gui.emit(
                "intent",
                intent=prepared.parsed.intent.value,
                confidence=prepared.parsed.confidence,
                slots=slots,
            )
            self.gui.emit(
                "validation",
                state=prepared.result.state.value,
                reason=prepared.result.reason,
                action=prepared.result.action,
            )
            self._run_validated(prepared.parsed, prepared.result)
        except Exception:
            logging.exception("trigger %s failed", trigger_id)
        finally:
            self._busy.release()


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"{APP_NAME} — hands-free voice layer")
    parser.add_argument("--dashboard", action="store_true", help="open the full console window at start")
    parser.add_argument("--no-wake", action="store_true", help="disable the wake word (click the pill to talk)")
    parser.add_argument("--no-pill", action="store_true", help="hide the idle pill; overlay appears only on wake")
    parser.add_argument("--wake-model", default=WAKE_MODEL, help="openWakeWord .onnx model name or path")
    parser.add_argument("--wake-phrase", default=WAKE_PHRASE, help="phrase shown in the idle hint")
    parser.add_argument("--threshold", type=float, default=None,
                        help="wake sensitivity 0..1 (default: the model's own, usually 0.5)")
    parser.add_argument("--no-verify", dest="verify", action="store_false", default=WAKE_VERIFY,
                        help="skip the whisper double-check of the wake word")
    parser.add_argument("--collect-negatives", action="store_true",
                        help="save rejected wake triggers locally for retraining")
    parser.add_argument("--stt", choices=("whisper", "google"), default=STT_BACKEND)
    parser.add_argument("--whisper-model", default=WHISPER_MODEL, help="tiny.en, base.en, small.en")
    parser.add_argument(
        "--language",
        choices=("auto", "en", "ar"),
        default=STT_LANGUAGE,
        help="speech mode: auto bilingual router, english-only, or arabic-only",
    )
    parser.add_argument("--mute", action="store_true", help="no spoken replies")
    parser.add_argument("--no-triggers", action="store_true",
                        help="disable local folder/time/app triggers")
    parser.add_argument("--mic", default=MIC_DEVICE, help="input device index or name")
    parser.add_argument("--list-mics", action="store_true", help="print input devices and exit")
    parser.add_argument("--install-autostart", action="store_true", help="start at login")
    parser.add_argument("--remove-autostart", action="store_true", help="stop starting at login")
    return parser.parse_args(argv)


def _acquire_single_instance() -> Optional[object]:
    """Keep only one KernalSounder process — duplicates pin weak CPUs."""
    if sys.platform.startswith("win"):
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            kernel32.SetLastError(0)
            # Request initial ownership so a second process always sees ALREADY_EXISTS.
            mutex = kernel32.CreateMutexW(None, True, "Local\\KernalSounderSingleton")
            already = kernel32.GetLastError() == 183  # ERROR_ALREADY_EXISTS
            if not mutex:
                return object()
            if already:
                kernel32.CloseHandle(mutex)
                return None
            return mutex
        except Exception:
            return object()
    lock_path = MODELS_DIR.parent / ".kernal_sounder.lock"
    try:
        import fcntl

        lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(lock_path, "a+b")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return None
        handle.seek(0)
        handle.truncate()
        handle.write(str(os.getpid()).encode("ascii"))
        handle.flush()
        return handle
    except Exception:
        return object()


def main(argv=None) -> int:
    args = _parse_args(argv)
    if args.list_mics:
        import sounddevice as sd

        for index, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] > 0:
                print(f"{index:3d}  {dev['name']}")
        return 0
    if args.install_autostart or args.remove_autostart:
        import autostart

        path = autostart.install() if args.install_autostart else autostart.remove()
        print(("Installed: " if args.install_autostart else "Removed: ") + path)
        return 0

    lock = _acquire_single_instance()
    if lock is None:
        message = f"{APP_NAME} is already running."
        print(message, flush=True)
        try:
            logging.info(message)
        except Exception:
            pass
        os._exit(0)

    _setup_logging()
    try:
        KernelSounder(args).run()
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception:
        logging.exception("Fatal error")
        return 1


if __name__ == "__main__":
    sys.exit(main())
