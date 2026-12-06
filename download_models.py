"""
Download the offline models KernalSounder uses.

    python download_models.py
    python download_models.py --whisper base.en

Wake word: openWakeWord v0.5.1 release assets.
Speech-to-text: faster-whisper CTranslate2 weights (EN + AR legs for auto).
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

from config import (
    OWW_DIR,
    OWW_FEATURE_MODELS,
    OWW_RELEASE_URL,
    WAKE_MODEL,
    WHISPER_DIR,
    WHISPER_MODEL,
    WHISPER_MODEL_AR_FALLBACK,
    WHISPER_MODEL_EN,
)

PRETRAINED_WAKE_MODELS = (
    "hey_jarvis_v0.1.onnx",
    "alexa_v0.1.onnx",
    "hey_mycroft_v0.1.onnx",
)


def _fetch(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"  ok      {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  fetch   {dest.name}")
    with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as fh:
        while True:
            block = response.read(1 << 16)
            if not block:
                break
            fh.write(block)
    tmp.replace(dest)


def download_wake_models(extra: str) -> None:
    print("Wake-word models ->", OWW_DIR)
    names = list(OWW_FEATURE_MODELS) + list(PRETRAINED_WAKE_MODELS)
    if extra.endswith(".onnx") and "/" not in extra and "\\" not in extra and extra not in names:
        names.append(extra)
    for name in names:
        try:
            _fetch(OWW_RELEASE_URL + name, OWW_DIR / name)
        except Exception as exc:
            print(f"  failed  {name}: {exc}")


def download_whisper(model: str) -> None:
    target = WHISPER_DIR / model.replace("/", "--")
    print("Whisper model ->", model)
    # HuggingFace cache under download_root may already have it.
    cache_hit = list(WHISPER_DIR.glob(f"models--*--{model.replace('/', '--')}/**/model.bin"))
    if (WHISPER_DIR / model / "model.bin").is_file() or cache_hit:
        print(f"  ok      {model}")
        return
    from faster_whisper.utils import download_model

    download_model(model, output_dir=str(WHISPER_DIR / model.replace("/", "--")),
                   local_files_only=False)
    # Also allow hub-style cache via download_root used at runtime.
    try:
        from faster_whisper import WhisperModel

        WhisperModel(model, device="cpu", compute_type="int8", download_root=str(WHISPER_DIR))
    except Exception:
        pass
    print(f"  ok      {model}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--whisper", default="", help="extra whisper id to download (optional)")
    parser.add_argument("--skip-whisper", action="store_true")
    args = parser.parse_args()

    download_wake_models(WAKE_MODEL)
    if not args.skip_whisper:
        models = []
        for name in (WHISPER_MODEL_EN, WHISPER_MODEL, WHISPER_MODEL_AR_FALLBACK, args.whisper):
            if name and name not in models:
                models.append(name)
        failed = 0
        for model in models:
            try:
                download_whisper(model)
            except Exception as exc:
                print(f"  failed  whisper {model}: {exc}")
                failed += 1
        if failed == len(models):
            return 1
    print("Models ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
