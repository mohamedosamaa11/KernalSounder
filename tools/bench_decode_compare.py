"""Compare one detect decode vs simulated dual locked decodes on the same WAVs."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import subprocess
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

import lean_runtime  # noqa: F401
from config import SAMPLE_RATE, WHISPER_BEAM_SIZE
from stt_engine import STTEngine


PHRASES = [
    "list files",
    "open notepad",
    "show cpu ram and disk usage",
    "create file called notes.txt",
    "help",
]


def synth(text: str, path: Path) -> None:
    safe = text.replace("'", "''")
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.Rate = -1; "
        f"$s.SetOutputToWaveFile('{path}'); "
        f"$s.Speak('{safe}'); "
        "$s.Dispose()"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", script],
        check=True, capture_output=True, text=True, timeout=60,
    )


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        rate = wf.getframerate()
        audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    if rate != SAMPLE_RATE and audio.size:
        ratio = SAMPLE_RATE / float(rate)
        idx = (np.arange(int(len(audio) * ratio)) / ratio).astype(np.int64)
        audio = audio[np.clip(idx, 0, len(audio) - 1)]
    return audio.astype(np.int16)


def main() -> int:
    wavs = []
    for phrase in PHRASES:
        path = Path(tempfile.gettempdir()) / f"ks_cmp_{abs(hash(phrase)) % 10**8}.wav"
        synth(phrase, path)
        wavs.append((phrase, read_wav(path)))

    engine = STTEngine(backend="whisper")
    engine.load()
    engine._ensure_multilingual("bench")
    model = engine._model
    samples0 = engine._pad_samples(wavs[0][1].astype(np.float32) / 32768.0)
    engine._transcribe_once(samples0, None, None, model=model)

    print(f"beam={WHISPER_BEAM_SIZE}  en_leg=no  model={engine.model_name}")
    print(f"{'phrase':40s} {'detect':>8} {'dual':>8} {'save':>8}  result")
    detect_all, dual_all = [], []
    for phrase, audio in wavs:
        samples = engine._pad_samples(audio.astype(np.float32) / 32768.0)
        t0 = time.perf_counter()
        text, lang, prob, _ = engine._transcribe_once(samples, None, None, model=model)
        detect_ms = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        engine._transcribe_once(samples, "en", engine._build_prompt("en"), model=model)
        engine._transcribe_once(samples, "ar", None, model=model)
        dual_ms = (time.perf_counter() - t1) * 1000
        detect_all.append(detect_ms)
        dual_all.append(dual_ms)
        saved = dual_ms - detect_ms
        print(
            f"{phrase!r:40s} {detect_ms:7.0f}ms {dual_ms:7.0f}ms {saved:7.0f}ms  "
            f"{lang} p={prob:.2f} {text!r}"
        )
    print(
        f"AVG detect={sum(detect_all)/len(detect_all):.0f}ms  "
        f"dual={sum(dual_all)/len(dual_all):.0f}ms  "
        f"saved={(sum(dual_all)-sum(detect_all))/len(detect_all):.0f}ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
