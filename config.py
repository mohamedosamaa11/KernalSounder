"""
KernalSounder — runtime configuration.

Every default here is chosen for a 4 GB RAM / Core i3 machine:
small offline models, no idle animation, file work confined to a sandbox.
Most values can be overridden with KS_* environment variables or CLI flags.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").strip().lower() in {"1", "true", "yes", "on"}


APP_NAME = "KernalSounder"
APP_VERSION = "2.0.0"

IS_WINDOWS = sys.platform.startswith("win")
IS_LINUX = sys.platform.startswith("linux")
PLATFORM_KEY = "windows" if IS_WINDOWS else "linux"
PLATFORM_LABEL = "WINDOWS" if IS_WINDOWS else ("LINUX" if IS_LINUX else sys.platform.upper())

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
LOG_FILE = BASE_DIR / "kernal_sounder.log"

# File operations never leave this directory (path-confinement sandbox).
WORKSPACE = Path(_env("KS_WORKSPACE", str(Path.home() / "KernalSounderWorkspace"))).expanduser()

# --- Microphone ---------------------------------------------------------------
SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1280                      # 80 ms frames, what the wake model expects
MIC_DEVICE = os.environ.get("KS_MIC") or None
EARCON = _env_bool("KS_EARCON", True)     # short chime when the wake word fires

# --- Wake word (openWakeWord ONNX models, run with onnxruntime only) ----------
WAKE_ENABLED = _env_bool("KS_WAKE", True)
WAKE_MODEL = _env("KS_WAKE_MODEL", "hey_nova.npz")
WAKE_PHRASE = _env("KS_WAKE_PHRASE", "Hey Nova")
WAKE_THRESHOLD = _env_float("KS_WAKE_THRESHOLD", 0.5)
CPU_CORES = os.cpu_count() or 1
# Second stage: Whisper re-check of the wake word. A false wake costs more than
# the check (bar opens, a full STT pass runs), so it is on wherever there are
# cores to spare and off on small VMs (<= 2-3 cores). KS_WAKE_VERIFY overrides.
WAKE_VERIFY = _env_bool("KS_WAKE_VERIFY", CPU_CORES >= 4)
WAKE_VERIFY_SEC = 1.8
WAKE_COOLDOWN_SEC = 1.5
# Skip ONNX wake inference while the mic is quiet (biggest idle-CPU win).
# Keep this low — a high gate makes soft "Hey Nova" invisible.
WAKE_ENERGY_MIN = _env_float("KS_WAKE_ENERGY", 0.012)
# Must stay 1: openWakeWord is streaming — dropping chunks breaks detection.
WAKE_STRIDE = max(1, int(_env_float("KS_WAKE_STRIDE", 1)))
# Extra VAD gate after a wake hit. 0 = off (the ONNX score is enough; a non-zero
# gate was rejecting real "Hey Nova" with "only 0.00s of speech").
WAKE_SPEECH_GATE_SEC = _env_float("KS_WAKE_SPEECH_GATE", 0.0)
# Soft ceiling for personalized wake models (higher = "dead" wake in real rooms).
WAKE_PERSONAL_MAX_THRESHOLD = _env_float("KS_WAKE_PERSONAL_MAX", 0.55)
OWW_DIR = MODELS_DIR / "openwakeword"
OWW_FEATURE_MODELS = ("melspectrogram.onnx", "embedding_model.onnx")
OWW_RELEASE_URL = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/"

# Words the transcriber may keep from the wake phrase; the parser drops them.
WAKE_WORDS_TO_STRIP = (
    "hey nova",
    "hi nova",
    "ok nova",
    "okay nova",
    "nova",
    "hi sounder",
    "high sounder",
    "hey sounder",
    "hi sonder",
    "sounder",
    "hey jarvis",
    "hi jarvis",
    "ok jarvis",
    "okay jarvis",
    "jarvis",
    "hey kernel",
    "hey kernal",
    "kernel sounder",
    "kernal sounder",
    # Arabic wake phrases the recognizer may keep in the transcript (not the wake model).
    "يا نورا",
    "نورا",
    "يا نورة",
    "يا نوره",
    "نوره",
)

# --- Command capture (voice activity detection) -------------------------------
VAD_AGGRESSIVENESS = 2
# Whisper is warmed BEFORE the listen window opens (_begin_capture), so the
# window only has to cover the user starting to talk.
CAPTURE_START_TIMEOUT_SEC = _env_float("KS_CAPTURE_START", 6.0)
CAPTURE_END_SILENCE_SEC = _env_float("KS_CAPTURE_END_SILENCE", 0.85)
CAPTURE_MAX_SEC = _env_float("KS_CAPTURE_MAX", 8.0)
CAPTURE_MIN_SPEECH_SEC = 0.25
# Background STT warm. Off on Linux VMs so startup stays light (loads on first listen).
STT_PREWARM = _env_bool("KS_STT_PREWARM", not IS_LINUX)

# --- Speech-to-text -----------------------------------------------------------
# whisper = offline faster-whisper (default) · google = SpeechRecognition cloud API
STT_BACKEND = _env("KS_STT", "whisper").lower()
# auto = one multilingual detect pass (+ optional second AR pass when mid-confidence).
STT_LANGUAGE = _env("KS_STT_LANGUAGE", "auto").strip().lower() or "auto"
if STT_LANGUAGE not in {"auto", "en", "ar"}:
    STT_LANGUAGE = "auto"
# Multilingual model handles both EN and AR in auto mode (no separate EN leg).
# Optional Egyptian: KS_WHISPER_MODEL=moeshawky/faster-whisper-small-egyptian-arabic
# tiny/tiny.en are the weak-PC defaults. Raise to base/base.en via KS_WHISPER_MODEL*.
WHISPER_MODEL_EN = _env("KS_WHISPER_MODEL_EN", "tiny.en")
_WHISPER_MODEL_ENV = _env("KS_WHISPER_MODEL", "")
_WHISPER_MULTI_DEFAULT = "tiny"
if _WHISPER_MODEL_ENV:
    WHISPER_MODEL = _WHISPER_MODEL_ENV
elif STT_LANGUAGE == "en":
    WHISPER_MODEL = WHISPER_MODEL_EN
else:
    WHISPER_MODEL = _WHISPER_MULTI_DEFAULT
WHISPER_MODEL_AR_FALLBACK = _env("KS_WHISPER_MODEL_FALLBACK", "tiny")
WHISPER_COMPUTE_TYPE = _env("KS_WHISPER_COMPUTE", "int8")
# One thread on small VMs (threads fight there); up to 4 on real multi-core PCs
# (measured: 1046 ms -> 611 ms per command on a 16-core laptop, same accuracy).
_WHISPER_THREADS_DEFAULT = 1 if CPU_CORES <= 2 else min(4, CPU_CORES // 2)
WHISPER_THREADS = max(1, int(_env_float("KS_WHISPER_THREADS", _WHISPER_THREADS_DEFAULT)))
# Weak-machine defaults: greedy decode. Raise KS_WHISPER_BEAM / BEST_OF on a strong PC.
WHISPER_BEAM_SIZE = int(_env_float("KS_WHISPER_BEAM", 1))
WHISPER_BEST_OF = int(_env_float("KS_WHISPER_BEST_OF", 1))
WHISPER_DIR = MODELS_DIR / "whisper"
STT_NETWORK_ERROR = "Network error. Google speech recognition requires internet."
# Detect confidence: below low → ask to repeat; AR between low/high → second decode.
STT_LANG_MIN_PROB = _env_float("KS_STT_LANG_MIN_PROB", 0.45)
STT_LANG_HIGH_PROB = _env_float("KS_STT_LANG_HIGH_PROB", 0.80)
# Pad short clips so Whisper sees clearer word edges.
STT_PAD_SEC = _env_float("KS_STT_PAD", 0.08)
# How often to log idle process CPU / RSS while running.
IDLE_STATS_SEC = _env_float("KS_IDLE_STATS", 60.0)
# Cache psutil process-name scans for app triggers.
TRIGGER_PROCESS_CACHE_SEC = _env_float("KS_TRIGGER_PROC_CACHE", 20.0)

# Biases the recognizer toward the command vocabulary (big accuracy win).
STT_VOCAB_PROMPT = (
    "Voice commands: list files. create file called notes.txt. "
    "create folder called projects. rename old.txt to new.txt. "
    "delete file report.txt. open browser. open google. open chrome. "
    "close google. close chrome. close browser. open firefox. "
    "open terminal. open notepad. open calculator. open excel. open discord. "
    "show processes. show cpu, ram and disk usage. "
    "help. confirm. cancel. switch to arabic. switch to english. auto language."
)

# Balanced open/close pairs — an open-heavy prompt made Whisper hear افتح instead of اقفل.
STT_VOCAB_PROMPT_AR = (
    "اوامر صوتية: افتح جوجل. اقفل جوجل. افتح قوقل. افتح جوكل. "
    "افتح google. اقفل google. افتح كروم. اقفل كروم. افتح chrome. "
    "افتح المتصفح. اقفل المتصفح. افتح فايرفوكس. اقفل فايرفوكس. "
    "افتح اكسل. اقفل اكسل. افتح اكسيل. افتح ديسكورد. اقفل ديسكورد. "
    "اعرض الملفات. اعمل ملف اسمه notes.txt. امسح ملف report.txt. "
    "افتح التيرمينال. افتح المفكرة. اقفل المفكرة. "
    "وريني العمليات. وريني الرام. مساعدة. ايوه. الغي. "
    "حول للانجليزي. حول للعربي. وضع تلقائي."
)

# --- Voice output -------------------------------------------------------------
TTS_RATE = 165
TTS_VOLUME = 0.9
# Preferred voice name (substring). Windows: Zira / Mark / David (the newer OneCore
# voices are tried first). Linux: an espeak voice such as mb-us1 or en-us+f3.
TTS_VOICE = _env("KS_VOICE", "Zira" if IS_WINDOWS else "mb-us1")
# Natural neural voices (Microsoft Edge read-aloud service via edge-tts, online,
# no key). Falls back to the system voice above when offline or refused.
# KS_TTS=system keeps everything local.
TTS_ENGINE = _env("KS_TTS", "neural").lower()
# Modern Standard Arabic voice (clearer than a dialect for most listeners).
# Alternatives: ar-SA-HamedNeural (male), ar-EG-SalmaNeural (Egyptian).
TTS_VOICE_AR = _env("KS_VOICE_AR", "ar-SA-ZariyahNeural")
TTS_VOICE_EN = _env("KS_VOICE_EN", "en-US-AvaMultilingualNeural")
TTS_CACHE_DIR = MODELS_DIR / "tts_cache"
TTS_CACHE_MAX = int(_env_float("KS_TTS_CACHE", 300))

# --- UI -----------------------------------------------------------------------
SHOW_IDLE_PILL = _env_bool("KS_IDLE_PILL", True)
RESULT_LINGER_SEC = 3.5
# Linux VMs share a host CPU — slow the Tk paint / metrics loops hard.
_GUI_POLL_DEFAULT = 350 if IS_LINUX else 200
_MONITOR_DEFAULT = 12.0 if IS_LINUX else 5.0
_OVERLAY_FRAME_DEFAULT = 160 if IS_LINUX else 100
GUI_QUEUE_POLL_MS = int(_env_float("KS_GUI_POLL_MS", _GUI_POLL_DEFAULT))
MAX_LOG_WIDGET_LINES = 80 if IS_LINUX else 120
MONITOR_INTERVAL_SEC = _env_float("KS_MONITOR_INTERVAL", _MONITOR_DEFAULT)
OVERLAY_FRAME_MS = int(_env_float("KS_OVERLAY_FRAME_MS", _OVERLAY_FRAME_DEFAULT))
# Mascot blink loop — off on Linux (dashboard open was pinning VM CPU).
MASCOT_ANIM = _env_bool("KS_MASCOT_ANIM", not IS_LINUX)
# Defer scanning installed apps until first open/close (saves startup CPU/RAM).
LAZY_APP_CATALOG = _env_bool("KS_LAZY_APPS", True)

# --- Online understanding (cloud_speech.py) ------------------------------------
# On: Google speech (Egyptian Arabic + English in parallel), or Gemini when a key
# is set (KS_GEMINI_API_KEY / GEMINI_API_KEY), with offline Whisper as fallback.
# Off (KS_CLOUD=0): nothing leaves the computer.
CLOUD_SPEECH = _env_bool("KS_CLOUD", True)
# Arabic code for Google speech. ar-EG also understands Modern Standard Arabic;
# use ar-SA for MSA-only speakers.
GOOGLE_STT_ARABIC = _env("KS_GOOGLE_AR", "ar-EG")

# --- Conversation mode --------------------------------------------------------
# Say the wake word once; after each reply Nova keeps listening for the next
# command (no wake word) until this much silence, "bye"/"thanks", or the stop
# button. Background talk that is not a command is ignored quietly and ends the
# conversation after CONVERSATION_MAX_MISSES in a row.
CONVERSATION_MODE = _env_bool("KS_CONVERSATION", True)
CONVERSATION_IDLE_SEC = _env_float("KS_CONVERSATION_IDLE", 8.0)
CONVERSATION_MAX_MISSES = int(_env_float("KS_CONVERSATION_MISSES", 2))

# --- Local triggers (folder / time / app) ------------------------------------
# On by default everywhere so Automations the user adds actually fire.
TRIGGERS_ENABLED = _env_bool("KS_TRIGGERS", True)
TRIGGER_POLL_SEC = _env_float("KS_TRIGGER_POLL", 12.0 if IS_LINUX else 5.0)
TRIGGERS_FILE = BASE_DIR / "triggers.json"
# App opened/closed triggers — on by default (set KS_TRIGGER_APP=0 to save CPU).
TRIGGER_APP_ENABLED = _env_bool("KS_TRIGGER_APP", True)

# --- Resource guards ----------------------------------------------------------
PROCESS_LIST_LIMIT = 18
CONFIRM_TIMEOUT_SEC = 30
MAX_NAME_LENGTH = 80

# Spoken words -> logical app id. The parser matches the longest key.
SPOKEN_APP_MAP = {
    "browser": "browser",
    "web browser": "browser",
    "internet": "browser",
    "web": "browser",
    "google": "chrome",
    "firefox": "firefox",
    "chrome": "chrome",
    "google chrome": "chrome",
    "chromium": "chromium",
    "edge": "edge",
    "microsoft edge": "edge",
    "terminal": "terminal",
    "console": "terminal",
    "command line": "terminal",
    "commandline": "terminal",
    "command prompt": "terminal",
    "shell": "terminal",
    "powershell": "terminal",
    "gnome terminal": "terminal",
    "xterm": "terminal",
    "files": "files",
    "folder": "files",
    "folders": "files",
    "file manager": "files",
    "file explorer": "files",
    "explorer": "files",
    "nautilus": "files",
    "home folder": "files",
    "videos": "videos",
    "video": "videos",
    "player": "videos",
    "movie": "videos",
    "movies": "videos",
    "video player": "videos",
    "media player": "videos",
    "media": "videos",
    "totem": "videos",
    "vlc": "vlc",
    "editor": "editor",
    "text editor": "editor",
    "notes editor": "editor",
    "gedit": "editor",
    "notepad": "editor",
    "calculator": "calculator",
    "calc": "calculator",
    "pdf": "pdf",
    "reader": "pdf",
    "evince": "pdf",
    "image viewer": "images",
    "pictures": "images",
    "photos": "images",
    "images": "images",
    "eog": "images",
    "paint": "paint",
    "excel": "excel",
    "microsoft excel": "excel",
    "ms excel": "excel",
    "discord": "discord",
    # Arabic aliases (Egyptian + MSA). Matched after normalize_arabic.
    "فولدر": "files",
    "الفولدر": "files",
    "مجلد": "files",
    "المجلد": "files",
    "مدير الملفات": "files",
    "متصفح": "browser",
    "المتصفح": "browser",
    "جوجل": "chrome",
    "الجوجل": "chrome",
    "قوقل": "chrome",
    "حوحل": "chrome",  # common ASR misspelling of جوجل
    "جوكل": "chrome",
    "جوغل": "chrome",
    "غوغل": "chrome",
    "كوكل": "chrome",
    "جوجيل": "chrome",
    "جوجل كروم": "chrome",
    "قوقل كروم": "chrome",
    "كروم": "chrome",
    "الكروم": "chrome",
    "فايرفوكس": "firefox",
    "فاير فوكس": "firefox",
    "ايدج": "edge",
    "إيدج": "edge",
    "تيرمينال": "terminal",
    "التيرمينال": "terminal",
    "طرفية": "terminal",
    "مفكرة": "editor",
    "المفكرة": "editor",
    "نوتباد": "editor",
    "الة حاسبة": "calculator",
    "الالة الحاسبة": "calculator",
    "حاسبة": "calculator",
    "فيديوهات": "videos",
    "الفيديوهات": "videos",
    "مشغل فيديو": "videos",
    "اكسل": "excel",
    "إكسل": "excel",
    "مايكروسوفت اكسل": "excel",
    "ديسكورد": "discord",
}

# The security whitelist: nothing outside this table can ever be launched.
APP_WHITELIST = SPOKEN_APP_MAP

FRIENDLY_APP_NAMES = {
    "browser": "the browser",
    "firefox": "Firefox",
    "chrome": "Chrome",
    "chromium": "Chromium",
    "edge": "Edge",
    "terminal": "the terminal",
    "files": "the file manager",
    "videos": "the video player",
    "vlc": "VLC",
    "editor": "the text editor",
    "calculator": "the calculator",
    "pdf": "the document reader",
    "images": "the image viewer",
    "paint": "Paint",
    "excel": "Excel",
    "discord": "Discord",
}

# Executables tried in order. "uri:" entries are opened through the desktop shell.
APP_LAUNCH = {
    "linux": {
        "browser": ["firefox", "google-chrome", "chromium-browser", "chromium"],
        "firefox": ["firefox"],
        "chrome": ["google-chrome", "google-chrome-stable", "chromium-browser", "chromium"],
        "chromium": ["chromium-browser", "chromium"],
        "edge": ["microsoft-edge", "microsoft-edge-stable"],
        "terminal": ["gnome-terminal", "x-terminal-emulator", "xterm", "konsole"],
        "files": ["nautilus", "nemo", "thunar", "pcmanfm", "dolphin"],
        "videos": ["totem", "vlc", "mpv", "celluloid"],
        "vlc": ["vlc", "totem", "mpv"],
        "editor": ["gedit", "gnome-text-editor", "mousepad", "leafpad", "xed", "kate"],
        "calculator": ["gnome-calculator", "kcalc", "galculator"],
        "pdf": ["evince", "okular", "atril"],
        "images": ["eog", "gpicview", "gwenview", "eom"],
        "paint": ["pinta", "kolourpaint"],
        "excel": ["libreoffice", "localc", "gnumeric"],
        "discord": ["discord"],
    },
    "windows": {
        "browser": ["msedge.exe", "chrome.exe", "firefox.exe"],
        "firefox": ["firefox.exe"],
        "chrome": ["chrome.exe"],
        "chromium": ["chrome.exe", "msedge.exe"],
        "edge": ["msedge.exe"],
        "terminal": ["wt.exe", "powershell.exe", "cmd.exe"],
        "files": ["explorer.exe"],
        "videos": ["vlc.exe", "wmplayer.exe", "uri:mswindowsvideo:"],
        "vlc": ["vlc.exe"],
        "editor": ["notepad.exe"],
        "calculator": ["calc.exe"],
        "pdf": ["AcroRd32.exe", "Acrobat.exe", "msedge.exe"],
        "images": ["uri:ms-photos:", "mspaint.exe"],
        "paint": ["mspaint.exe"],
        "excel": ["EXCEL.EXE"],
        "discord": ["Discord.exe"],
    },
}

# Apps that should open at the workspace folder.
APPS_OPENED_AT_WORKSPACE = frozenset({"files"})

# Process names that "close <app>" may stop. The first name found running wins.
APP_PROCESS_NAMES = {
    "linux": {
        "browser": ["firefox", "firefox-bin", "chrome", "chromium"],
        "firefox": ["firefox", "firefox-bin"],
        "chrome": ["chrome", "google-chrome"],
        "chromium": ["chromium", "chromium-browser"],
        "edge": ["msedge", "microsoft-edge"],
        "terminal": ["gnome-terminal-server", "xterm", "konsole"],
        "files": ["nautilus", "nemo", "thunar", "pcmanfm", "dolphin"],
        "videos": ["totem", "vlc", "mpv", "celluloid"],
        "vlc": ["vlc"],
        "editor": ["gedit", "gnome-text-editor", "mousepad", "leafpad", "xed", "kate"],
        "calculator": ["gnome-calculator", "kcalc", "galculator"],
        "pdf": ["evince", "okular", "atril"],
        "images": ["eog", "gpicview", "gwenview", "eom"],
        "paint": ["pinta", "kolourpaint"],
        "excel": ["soffice", "libreoffice", "localc"],
        "discord": ["discord"],
    },
    "windows": {
        "browser": ["msedge.exe", "chrome.exe", "firefox.exe"],
        "firefox": ["firefox.exe"],
        "chrome": ["chrome.exe"],
        "chromium": ["chrome.exe"],
        "edge": ["msedge.exe"],
        "terminal": ["WindowsTerminal.exe"],
        "files": [],
        "videos": ["vlc.exe", "wmplayer.exe", "Microsoft.Media.Player.exe"],
        "vlc": ["vlc.exe"],
        "editor": ["notepad.exe"],
        "calculator": ["CalculatorApp.exe", "calc.exe"],
        "pdf": ["AcroRd32.exe", "Acrobat.exe"],
        "images": ["Photos.exe", "Microsoft.Photos.exe"],
        "paint": ["mspaint.exe"],
        "excel": ["EXCEL.EXE"],
        "discord": ["Discord.exe"],
    },
}

# Never stopped by voice, on any platform (compared case-insensitively).
PROTECTED_PROCESS_NAMES = frozenset(
    name.lower()
    for name in (
        "systemd", "init", "kthreadd", "Xorg", "X", "gnome-shell", "gdm", "gdm3",
        "lightdm", "sddm", "dbus-daemon", "pulseaudio", "pipewire", "sshd", "kernel",
        "kernal_sounder", "python", "python3", "python.exe", "pythonw.exe",
        "explorer.exe", "csrss.exe", "winlogon.exe", "services.exe", "lsass.exe",
        "svchost.exe", "dwm.exe", "smss.exe", "wininit.exe", "system", "registry",
        "cmd.exe", "powershell.exe", "pwsh.exe", "conhost.exe", "taskmgr.exe",
    )
)
