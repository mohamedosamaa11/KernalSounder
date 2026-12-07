"""
One-shot CPU / STT latency bench for KernalSounder.

Generates short WAV clips via Windows SAPI when available, then times
STTEngine.transcribe for 5 English + 5 Arabic phrases. Also samples idle
process CPU/RSS for ~15 s with models loaded.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import json
import os
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
import psutil

# Lean settings before heavy imports.
import lean_runtime  # noqa: F401

from config import SAMPLE_RATE
from nlp_engine import parse_command
from security import validate
from executor import execute
from stt_engine import STTEngine


EN_PHRASES = [
    "list files",
    "open notepad",
    "show cpu ram and disk usage",
    "create file called notes.txt",
    "help",
]

AR_PHRASES = [
    "وريني الملفات",
    "افتح المفكرة",
    "وريني الرام",
    "اعمل ملف اسمه notes.txt",
    "مساعدة",
]


def _sapi_wav(text: str, path: Path, culture: str = "en-US") -> bool:
    """Best-effort Windows System.Speech synthesis to a WAV file."""
    if not sys.platform.startswith("win"):
        return False
    import subprocess

    # Escape for PowerShell single-quoted string.
    safe = (text or "").replace("'", "''")
    culture_safe = culture.replace("'", "''")
    script = f"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.Rate = -1
try {{
  foreach ($v in $s.GetInstalledVoices()) {{
    $i = $v.VoiceInfo
    if ('{culture_safe}'.StartsWith('ar') -and ($i.Culture.Name -like 'ar*' -or $i.Name -match 'Arab')) {{
      $s.SelectVoice($i.Name); break
    }}
    if ('{culture_safe}'.StartsWith('en') -and $i.Culture.Name -like 'en*') {{
      $s.SelectVoice($i.Name); break
    }}
  }}
}} catch {{}}
$s.SetOutputToWaveFile('{path}')
$s.Speak('{safe}')
$s.Dispose()
"""
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            check=True, capture_output=True, text=True, timeout=60,
        )
        return path.is_file() and path.stat().st_size > 44
    except Exception as exc:
        print(f"SAPI failed for {text!r}: {exc}", flush=True)
        return False


def _read_wav_mono16(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
        audio = np.frombuffer(frames, dtype=np.int16)
        if wf.getnchannels() > 1:
            audio = audio.reshape(-1, wf.getnchannels())[:, 0]
    if rate != SAMPLE_RATE and audio.size:
        # crude resample
        ratio = SAMPLE_RATE / float(rate)
        idx = (np.arange(int(len(audio) * ratio)) / ratio).astype(np.int64)
        idx = np.clip(idx, 0, len(audio) - 1)
        audio = audio[idx]
    return audio.astype(np.int16)


def _tone_placeholder(seconds: float = 1.2) -> np.ndarray:
    t = np.linspace(0, seconds, int(SAMPLE_RATE * seconds), endpoint=False)
    return (0.1 * np.sin(2 * np.pi * 220 * t) * 32767).astype(np.int16)


def _audio_for(phrase: str, culture: str) -> np.ndarray:
    tmp = Path(tempfile.gettempdir()) / f"ks_bench_{abs(hash(phrase + culture)) % 10**8}.wav"
    if _sapi_wav(phrase, tmp, culture=culture):
        try:
            return _read_wav_mono16(tmp)
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass
    # Fallback: silence-ish tone (STT will be empty/uncertain; still times decode).
    return _tone_placeholder(1.0)


def _time_stt(engine: STTEngine, phrases, culture: str, label: str) -> list:
    rows = []
    for phrase in phrases:
        audio = _audio_for(phrase, culture)
        t0 = time.perf_counter()
        result = engine.transcribe(audio)
        stt_ms = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        parsed = parse_command(str(result), language=result.language)
        nlu_ms = (time.perf_counter() - t1) * 1000
        t2 = time.perf_counter()
        outcome_ms = 0.0
        if parsed.intent.value not in {"UNKNOWN", "DANGEROUS", "CONFIRM", "CANCEL"}:
            try:
                from security import ValidationState
                vr = validate(parsed)
                if vr.state == ValidationState.SAFE:
                    execute(parsed, vr)
            except Exception:
                pass
            outcome_ms = (time.perf_counter() - t2) * 1000
        row = {
            "label": label,
            "phrase": phrase,
            "stt_ms": round(stt_ms, 1),
            "nlu_ms": round(nlu_ms, 1),
            "action_ms": round(outcome_ms, 1),
            "total_ms": round(stt_ms + nlu_ms + outcome_ms, 1),
            "lang": result.language,
            "prob": round(float(result.language_probability or 0), 3),
            "uncertain": bool(result.uncertain),
            "text": (result.text or "")[:80],
            "intent": parsed.intent.value,
        }
        rows.append(row)
        print(
            f"[{label}] {stt_ms:7.0f}ms  lang={result.language} p={result.language_probability:.2f} "
            f"→ {result.text!r}  ({parsed.intent.value})",
            flush=True,
        )
    return rows


def _idle_sample(seconds: float = 15.0) -> dict:
    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)
    time.sleep(1.0)
    samples = []
    end = time.time() + seconds
    while time.time() < end:
        samples.append(proc.cpu_percent(interval=1.0))
    rss = proc.memory_info().rss / (1024 * 1024)
    return {
        "idle_cpu_avg": round(sum(samples) / max(1, len(samples)), 2),
        "idle_cpu_max": round(max(samples) if samples else 0.0, 2),
        "rss_mb": round(rss, 1),
        "samples": samples,
    }


def main() -> int:
    tag = os.environ.get("KS_BENCH_TAG", "run")
    out = Path(__file__).resolve().parent / f"bench_{tag}.json"
    print(f"=== KernalSounder bench ({tag}) ===", flush=True)
    engine = STTEngine(backend="whisper")
    t_load = time.perf_counter()
    ok = engine.load()
    load_ms = (time.perf_counter() - t_load) * 1000
    print(f"load ok={ok} {load_ms:.0f}ms  {engine.load_report()}", flush=True)
    if not ok:
        print(engine.last_error, flush=True)
        return 1

    # Warm once so first timed call is steady-state.
    engine.transcribe(_tone_placeholder(0.6))

    rows = []
    rows += _time_stt(engine, EN_PHRASES, "en-US", "EN")
    rows += _time_stt(engine, AR_PHRASES, "ar-EG", "AR")
    idle = _idle_sample(12.0)
    print(
        f"IDLE avg={idle['idle_cpu_avg']}% max={idle['idle_cpu_max']}% rss={idle['rss_mb']}MB",
        flush=True,
    )

    payload = {
        "tag": tag,
        "load_ms": round(load_ms, 1),
        "report": engine.load_report(),
        "describe": engine.describe(),
        "model_en": getattr(engine, "model_name_en", None),
        "model": engine.model_name,
        "has_en_leg": engine._model_en is not None and engine._model_en is not engine._model,
        "has_ar_leg": engine._model is not None,
        "rows": rows,
        "idle": idle,
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}", flush=True)

    def avg(label):
        xs = [r["stt_ms"] for r in rows if r["label"] == label]
        return sum(xs) / max(1, len(xs))

    print(f"AVG STT EN={avg('EN'):.0f}ms  AR={avg('AR'):.0f}ms", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
