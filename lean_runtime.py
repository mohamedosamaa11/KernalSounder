"""
KernalSounder — keep native libraries small. Import this before numpy,
onnxruntime or faster-whisper.

Measured on a 16-core laptop (Windows 11):
  * numpy's OpenBLAS reserved ~480 MB and started one thread per core,
    though the app only does tiny matrix products         -> 1 thread
  * CTranslate2's Intel MKL backend reserved ~650 MB more  -> CT2_USE_MKL=0
    (same transcripts, slightly faster for whisper tiny)
  * OpenMP worker threads spin-waited after each call,
    burning ~30 % of a core while idle                     -> passive wait
Together: private memory 1.4 GB -> ~0.3 GB, idle CPU ~30 % -> ~0 %.

CT2_FORCE_CPU_ISA=GENERIC is applied ONLY when the CPU has no AVX. Forcing
GENERIC on a VM that does expose AVX makes Whisper several times slower.
Values already set in the environment are left alone.
"""

from __future__ import annotations

import os
import re
import sys


def _cpu_has_avx() -> bool:
    """Best-effort AVX probe. Prefer true on modern hosts when unsure."""
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as fh:
                return bool(re.search(r"\bavx\b", fh.read(), re.IGNORECASE))
        except OSError:
            return False
    if sys.platform.startswith("win"):
        try:
            import ctypes

            get_xstate = ctypes.windll.kernel32.GetEnabledXStateFeatures
            get_xstate.restype = ctypes.c_uint64
            # Bit 2 = AVX (XSTATE_AVX).
            return bool(get_xstate() & 4)
        except Exception:
            return True
    return False


_LEAN_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "MKL_DISABLE_FAST_MM": "1",
    "OMP_NUM_THREADS": "1",
    "CT2_USE_MKL": "0",
    "OMP_WAIT_POLICY": "PASSIVE",
    "KMP_BLOCKTIME": "0",
    "TOKENIZERS_PARALLELISM": "false",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    # Xet downloads often stall on Ubuntu VMs; classic HF HTTP is more reliable.
    "HF_HUB_DISABLE_XET": "1",
    "ORT_DISABLE_THREAD_AFFINITY": "1",
}

for _key, _value in _LEAN_ENV.items():
    os.environ.setdefault(_key, _value)

# Only pin GENERIC when AVX is missing (common on locked-down VMs).
# Override anytime with KS_CT2_ISA / CT2_FORCE_CPU_ISA.
_forced_isa = os.environ.get("KS_CT2_ISA") or os.environ.get("CT2_FORCE_CPU_ISA")
if _forced_isa:
    os.environ["CT2_FORCE_CPU_ISA"] = _forced_isa
elif not _cpu_has_avx():
    os.environ.setdefault("CT2_FORCE_CPU_ISA", "GENERIC")
