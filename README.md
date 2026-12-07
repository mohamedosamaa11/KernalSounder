# KernalSounder

Hands-free voice layer for **Linux and Windows**. Say **"Hey Nova"**, a
small floating bar slides up, you say a command, and the app maps it to a
**structured intent**, validates it, and runs a fixed, pre-defined action.
Raw voice text is never sent to a shell. There is no shell at all.

Built to stay light on a **4 GB RAM VM with a Core i3**. Everything runs
offline on the CPU.

## What changed in v2

| | v1 | v2 |
| --- | --- | --- |
| Start listening | click **Listen** every time | say **"Hey Nova"** (always-on wake word) |
| Speech-to-text | Google cloud, needs internet, ~1 s mic calibration each time | **offline** faster-whisper `tiny.en`, vocabulary-biased |
| End of command | fixed 7 s phrase limit | WebRTC VAD stops ~0.75 s after you stop talking |
| UI | full window | floating overlay pill; dashboard is optional |
| Execution | `ls`, `touch`, `mv`, `rm`, `pkill` via subprocess | Python file APIs + psutil, **no subprocess for files** |
| OS | Ubuntu only | **Ubuntu and Windows** from the same code |
| NLP | keywords + regex | same, plus fuzzy repair of misheard words and wake-phrase stripping |

## Pipeline

```
 mic (16 kHz, one stream, never re-opened)
   │
   ├─► wake word  "Hey Nova"           openWakeWord features + local MLP head, ~6 ms / 80 ms
   │        └─► Whisper double-check   only when the wake model fires (~0.4 s)
   ▼
 floating overlay opens ─► record until silence (WebRTC VAD)
   ▼
 faster-whisper tiny.en  (int8, ~150 MB RAM, ~0.5–1.3 s per command)
   ▼
 NLP parser  (intent + slots + confidence, fuzzy repair)
   ▼
 validator  ──► BLOCKED            → spoken + shown in red
            ──► NEEDS_CONFIRM      → "Delete x?" → listens for confirm / cancel
            ──► SAFE action        → executor (Python file APIs / whitelisted app launch)
   ▼
 voice reply (Windows SAPI with the clearer OneCore voices / Linux espeak-ng + MBROLA,
             one sentence at a time, no extra RAM) + overlay result
```

## Footprint (measured on a laptop, Windows 11, Python 3.12)

Whole app, running with the wake word on:

| | RAM (private) | RAM (working set) | Idle CPU |
| --- | --- | --- | --- |
| v2.0 | 1,424 MB | 260 MB | ~26 % of one core |
| **now** | **~190 MB** | **~200 MB** | **~2–3 %** in a quiet room |

What made the difference (`lean_runtime.py`, applied before any library loads):
numpy's OpenBLAS limited to one thread (it reserved ~480 MB for 16 threads),
CTranslate2's Intel MKL backend switched off (`CT2_USE_MKL=0`, ~650 MB less,
same transcripts, slightly faster), OpenMP threads told to sleep instead of
spin-waiting, onnxruntime's memory arena disabled, and PyAV (FFmpeg) never
loaded because only raw audio is transcribed.

| Piece | Working set | CPU |
| --- | --- | --- |
| Wake word (3 small ONNX models + MLP head) | ~15 MB | ~1.6 ms per 80 ms of audio (~2 % of one core) |
| Whisper multilingual `base` int8 (lazy in auto) | ~140 MB | one detect decode by default; optional second AR pass only when mid-confidence |
| Tk overlay / dashboard mascot | few MB | overlay animates only while open; mascot ~1 fps and pauses when unfocused |

## Commands

| Say | Action |
| --- | --- |
| `list files` | list the workspace |
| `create file called notes.txt` (or "notes dot txt") | new empty file |
| `create folder called projects` | new folder |
| `rename old.txt to new.txt` | rename, never overwrites |
| `delete file notes.txt` | delete **after you say confirm** (empty folders only) |
| `open browser` / `terminal` / `files` / `notepad` / `calculator` / `videos` | launch a curated app |
| `open spotify`, `open discord`, `open visual studio code` … | launch **any installed app** (fuzzy: "spot fire" → Spotify) |
| `close spotify` | stop that app (only your own, non-system processes) |
| `show processes` | top processes by CPU |
| `show cpu ram and disk usage` | resource snapshot |
| `help`, `what apps are available` | spoken help |
| `what day is today`, `what time is it` · `النهارده ايه`، `الساعه كام` | date / time from the local clock |
| `how many days until December 25` · `فاضل كام يوم على راس السنه` | days until / since a date, weekday of a date |
| `write buy milk in notes` · `اكتب ... في notes` | append a line to a text file (created if missing) |
| `read notes`, `what's in sales` | read a text file / describe a sheet |
| `search for Ahmed in sales` · `دور على احمد في sales` | matching lines / rows |
| `sum of price in sales`, `average`, `max`, `min`, `count` · `مجموع عمود price في sales` | column math |
| `statistics of sales` · `احصائيات sales` | rows, columns, totals, most common values |
| `delete column B from sales`, `delete rows with cancelled from orders` | edit CSV / Excel **after you confirm** |
| `make a dashboard for sales` · `اعمل داشبورد ل sales` | one self-contained HTML page with charts, opened in the browser |
| `undo` · `رجع` | restore the file as it was before the last change |
| `bye`, `thanks` · `شكرا`، `خلاص` | end the conversation |

All file operations are confined to `~/KernalSounderWorkspace`.

### Conversation mode

Say **"Hey Nova" once**. After each reply Nova keeps listening for the next
command, with no wake word, until 8 s of silence, "bye"/"thanks", or the stop
button. Talk that is not a command (a TV, people in the room) is ignored
silently, and two of those in a row end the conversation. Short answers such
as "yes", "no", "bye" are accepted here (min speech 0.12 s instead of 0.25 s).
`KS_CONVERSATION=0` turns it off; `KS_CONVERSATION_IDLE=12` waits longer.

### Files and data, without opening them

Text, CSV and Excel files in the workspace can be read, searched, summarised,
charted and edited by voice. Nothing opens Excel or a browser to do it:
CSV is streamed with Python's `csv` module, `.xlsx` is read with openpyxl in
read-only mode (imported only when an Excel file is touched), and a dashboard
is a single HTML file with inline SVG charts (no chart library, no network).
File names can be said loosely ("sales", "sales sheet", "sales dot csv").

Every change is backed up first to `.ks_backups/` (hidden, last 20 changes) and
`undo` restores it. Deleting columns or rows always asks for confirmation.
Excel sheets that contain formulas are never restructured, because openpyxl
does not rewrite formula references. Files larger than 25 MB (8 MB for Excel
edits) are refused to keep RAM low.

### Replies in Arabic

Arabic answers (dates, prompts) are spoken with an Arabic voice when one is
installed: Windows Settings → Time & language → Speech → Add voices → Arabic;
Linux uses espeak-ng's `ar` voice. Without one, the English version is spoken
and the Arabic text is shown on screen.

Names can be said naturally: "create a file **named** Mohamed", "create file,
**its name is** Anas", "make a folder **and call it** Projects", or spelled
("M-O-H-A-M-E-D"). The name keeps your capitals. If you leave the name or app
out ("create a file", "open"), it **asks** "What should I call the file?" and
listens for the answer without needing the wake word again.

### Installed apps

At start-up the app reads every installed app: Start-menu apps on Windows
(`Get-StartApps`, launched through `shell:AppsFolder` as the normal user) and
visible `.desktop` apps on Linux (launched from their `Exec` line, no shell).
App names are also given to the speech recognizer, so "Spotify" is heard
correctly. Admin and destructive entries (Registry Editor, Disk Management,
uninstallers, "reset" shortcuts …) are refused.

### Personal vocabulary

`vocabulary.txt` lists names and words you use (Mohamed, Ahmed, Anas …). They
bias the recognizer, and near misses snap to your spelling ("Mohammed" →
"Mohamed"). Add your own words, one per line.

## Install

### Ubuntu

```bash
chmod +x setup.sh run.sh
./setup.sh
./run.sh                 # say "Hey Nova"
./run.sh --dashboard     # also open the full console
```

VirtualBox: enable **Audio Input** for the VM.

### Windows

```bat
setup.bat
run.bat                  REM no console window
run_console.bat --dashboard
```

### Start automatically at login

```bash
python kernal_sounder.py --install-autostart      # --remove-autostart to undo
```

## Options

| Flag / env var | Meaning |
| --- | --- |
| `--dashboard` | open the full console window at start |
| `--no-pill` / `KS_IDLE_PILL=0` | hide the idle pill; the bar appears only on the wake word |
| `--no-wake` | no wake word; click the pill to talk |
| `--threshold 0.5` / `KS_WAKE_THRESHOLD` | wake sensitivity, default 0.5 (lower = more sensitive) |
| `--collect-negatives` | save every trigger the Whisper check rejects to `models/custom/<name>_samples/negative/` so the next `train` learns your room |
| `--no-verify` | skip the Whisper double-check of the wake word |
| `--wake-model hey_jarvis_v0.1.onnx --wake-phrase "Hey Jarvis"` | use another wake word |
| `--whisper-model base` | multilingual model for auto/ar (default); `base.en` only for locked English |
| `--stt google` | old cloud recognizer (needs internet) |
| `KS_STT_LANGUAGE=auto` / `--language auto\|en\|ar` | speech mode: `auto` single-detect router, locked `en`, or locked `ar` (voice: “switch to arabic/english”, “حول للعربي/للانجليزي”; dashboard EN/AR/Auto) |
| `KS_WHISPER_MODEL=base` | multilingual STT (default for auto/ar; optional Egyptian: `moeshawky/faster-whisper-small-egyptian-arabic`) |
| `KS_WHISPER_MODEL_EN=base.en` | used only when language is locked to `en` |
| `KS_WHISPER_BEAM=1` | beam width (default **1** for weak VMs; raise to 5 on a strong PC for accuracy) |
| `KS_WHISPER_BEST_OF=1` | best-of candidates (default 1; raise with beam on a strong PC) |
| `KS_CAPTURE_MAX=6` / `KS_CAPTURE_END_SILENCE=0.7` | short capture window defaults; raise for longer commands |
| `KS_STT_LANG_MIN_PROB=0.45` / `KS_STT_LANG_HIGH_PROB=0.80` | below low → ask to repeat; AR between low/high → second decode |
| `KS_STT=whisper` | STT backend (`whisper` offline default, or `google`) |
| `--mic 3`, `--list-mics` | choose the input device |
| `--mute` | no spoken replies |
| `--no-triggers` / `KS_TRIGGERS=0` | disable local folder/time/app triggers |
| `KS_TRIGGER_POLL=3` | trigger poll interval in seconds (default 3) |
| `KS_VOICE=Mark` | reply voice. Windows: Zira (default) / Mark / David, newer OneCore voices first. Linux: `mb-us1` (MBROLA, default) or any espeak voice |

Arabic input (Egyptian + MSA phrases) works in `KS_STT_LANGUAGE=auto` (single multilingual detect + optional mid-confidence AR refine) or `ar`. Auto mode does **not** load a separate English model — one multilingual `base` handles both, loaded lazily on the first utterance. The wake word and TTS stay English in this build; only recognition, normalization, and NLU understand Arabic.

**Defaults adapt to the machine:** `tiny` STT, `beam=1`, wake ONNX skipped on silence, app list deferred until the first open/close, mascot only while the dashboard is open, single-instance lock. On PCs with 4+ cores the Whisper wake check is on (a false wake costs more than the check) and Whisper uses up to 4 threads (~1 s → ~0.6 s per command); on small VMs (≤ 2–3 cores) both stay at the light setting. Override with `KS_WAKE_VERIFY=0/1` and `KS_WHISPER_THREADS=n`. Prefer the floating pill (no `--dashboard`) for the lowest idle CPU. On a strong PC `KS_WHISPER_MODEL=base` and `KS_WHISPER_BEAM=5` trade speed for accuracy.

## Local triggers (`triggers.json`)

Optional event hooks that reuse the same `parse_command` → `validate` → execute path as voice. Actions are data only — never code, never a shell.

Edit them from the UI: dashboard **Triggers** button, or pill menu → **Triggers…** (saves `triggers.json` and reloads live). You can still edit the JSON by hand if you prefer.

Schema (JSON has no comments; see the committed `triggers.json` example):

| Field | Applies to | Meaning |
| --- | --- | --- |
| `id` | all | unique name for logs |
| `type` | all | `folder`, `time`, or `app` |
| `action` | all | `speak:<text>` **or** a normal command string (e.g. `show cpu ram and disk usage`) |
| `cooldown_sec` | all | minimum seconds between fires (default 60) |
| `enabled` | all | optional, default true |
| `path` | folder | directory to watch (`~` expanded); skipped at load if missing |
| `pattern` | folder | glob, default `*` (e.g. `*.pdf`) |
| `event` | folder | `created` (default) or `modified` |
| `at` | time | `HH:MM` local time |
| `days` | time | `mon`..`sun`; empty / omitted = every day |
| `process` | app | process name (`chrome.exe` or `chrome`) |
| `event` | app | `opened` (default) or `closed` |

Safety: only `validate() == SAFE` actions run. `DANGEROUS`, `UNKNOWN`, and `NEEDS_CONFIRM` (including any delete) are logged and skipped — a trigger can never delete a file on its own. Existing files at startup do not fire.

Right-click the pill for **Talk now / Open dashboard / Quit**. Drag it anywhere.

## The "Hey Nova" wake word

Why "Nova": it was picked by measuring how consistently Whisper spells
candidate words (two voices x three speeds). "Nova", "Jarvis", "Jasper",
"Luna" were spelled right 6/6; "Hi Sounder" became "sound there"/"someone"
with real voices, "Kernel" became "Colonel" 6/6. The earlier
`hi_sounder.npz` model is still included:
`--wake-model hi_sounder.npz --wake-phrase "Hi Sounder"`.

`models/custom/hey_nova.npz` was trained locally with
`train_wake_word.py`:

1. Piper TTS (`en_US-libritts_r`, 904 speakers) synthesizes thousands of
   "Hey Nova" clips plus negatives: normal sentences, commands, and
   sound-alikes ("hey nora", "hey noah", "hey now", "hey rover" …).
2. Clips get random speed, gain, noise and padding.
3. Every clip goes through openWakeWord's frozen feature models
   (melspectrogram → speech embedding), the same ones the app runs.
4. A tiny MLP (1536 → 64 → 1, ~400 KB) is trained in numpy.

At runtime a trigger must first contain at least 0.45 s of real speech
(WebRTC VAD, nearly free), then it is double-checked by Whisper (without a
vocabulary prompt, so a look-alike is not "corrected" into the wake word).
Short keywords like "nova" need a closer match (85 %) so "nora" is rejected.

### Train my voice (in the app, ~2 minutes)

Dashboard → **Train my voice**, or right-click the pill → **Train my voice…**

1. Say "Hey Nova" 10 times.
2. Read 5 short ordinary sentences (your voice saying something else).
3. Stay quiet 15 s so it hears your room (TV/fan is fine).

Then, in ~30 s of CPU and no extra packages:

- **Learns how the recognizer hears you.** If Whisper writes your
  wake phrase as something else (e.g. "hey noah"), that word is accepted by the second-stage
  check from now on. This alone fixes most "it ignores me" cases.
- **Fine-tunes the wake model** on your recordings (augmented ~10x), with
  negatives in your own voice (your sentences plus reversed/cut versions of
  your clips), your room, look-alike phrases spoken by the OS voices
  (SAPI / eSpeak, "hi santa", "hi cinder"…), and an L2-SP pull toward the
  base weights so it can't forget what it learned.
- **Only keeps the new model if it is better** on recordings it never trained
  on, and sets its threshold just above the highest false score it saw.
  Otherwise the original model stays. "Keep the original" undoes everything.

The app switches to the new model immediately, no restart. Your recordings
stay in `models/custom/hey_nova_samples/` (git-ignored).

Same thing from a terminal (useful on a server or over SSH):

```bash
python train_wake_word.py record --count 10            # say "Hey Nova" 10 times
python train_wake_word.py record --negative --seconds 15
python train_wake_word.py personalize                  # ~30 s
python train_wake_word.py test                         # live score meter
```

### Full retrain (heavy, optional)

Rebuilds the base model from scratch with Piper (904 synthetic speakers) plus
your recordings. ~20 minutes on a laptop CPU, longer on a small VM:

```bash
pip install -r requirements-train.txt
python train_wake_word.py train
```

Train a different phrase: `python train_wake_word.py --name hey_kernel --phrase "Hey Kernel" train`,
then run with `--wake-model hey_kernel.npz --wake-phrase "Hey Kernel"`.

## Understanding speech: online first, offline fallback

Measured on 11 test recordings (Egyptian Arabic, English mixed into Arabic,
slang and broken English): the offline `tiny` model understood about 2 of 11 —
it turns Egyptian Arabic into nonsense — while the free online path below
understood 9 of 11 in about 0.9 s.

1. **Gemini (smartest, optional, free key).** With a key, the recorded audio is
   sent to Gemini together with the list of allowed commands, installed apps
   and workspace files, and Gemini returns the command directly. It copes with
   any phrasing, Arabic and English mixed in the same sentence, and broken
   grammar. The newest Flash model is picked from your account automatically.
   1. Get a key at https://aistudio.google.com/app/apikey (free tier).
   2. Set it once:
      - Windows: `setx KS_GEMINI_API_KEY "your-key"` (then reopen the terminal)
      - Ubuntu: add `export KS_GEMINI_API_KEY="your-key"` to `~/.bashrc`
2. **Google speech (free, no key).** The audio is recognised twice in
   parallel, as Arabic (`KS_GOOGLE_AR`, default `ar-EG`, which also handles
   Modern Standard Arabic) and as English, and the transcript that forms a real
   command wins. English names said in Arabic letters are matched by sound
   ("سبوتيفاي" → Spotify, "برايس" → price).
3. **Offline Whisper** when there is no network, as before.

Whatever comes back, Gemini included, goes through the same safety guard and
validator as a typed command. Gemini can only choose from the listed commands,
and dangerous requests are refused before anything runs.
**Privacy:** in modes 1 and 2 the recorded command (only after the wake word)
is sent to Google. `KS_CLOUD=0` keeps everything on the computer.

## Voice

Replies use natural neural voices: English `en-US-AvaMultilingualNeural` and
Modern Standard Arabic `ar-SA-ZariyahNeural` (change them with `KS_VOICE_EN` /
`KS_VOICE_AR`, e.g. `ar-SA-HamedNeural`). They come from the Microsoft Edge
read-aloud service through `edge-tts`, which is online, needs no key, and is
not an official API. Every sentence is cached in `models/tts_cache/`, so
repeated replies play instantly and offline. If the service is unreachable,
the system voice (SAPI / espeak-ng) takes over automatically. `KS_TTS=system`
always uses the local voice.

## Security rules

- A safety guard (`guard.py`) runs **before** intent matching and refuses,
  with a spoken reason: anything that targets the system, Windows, disks,
  drives, registry, "everything/all", the workspace itself, documents or the
  recycle bin; shutdown/restart/log off; sudo/admin/root; formatting;
  installing/uninstalling; raw shell commands (`rm -rf`, "run this command");
  passwords and keys. Example: "delete system" → *"I won't touch 'system'…"*.
- Voice/text is never passed to a shell; there is no `shell=True` and no
  subprocess for file work.
- Only whitelisted intents produce an action. Unknown text is blocked.
- Names are limited to `[A-Za-z0-9._-]`. No `..`, no `/` or `\`, no hidden
  files, no Windows device names (`con`, `nul`, …).
- Paths must resolve inside the workspace; symlinks are rejected.
- Apps launch only from a per-OS whitelist; system processes
  (`explorer.exe`, `systemd`, shells, Python itself …) can never be closed.
- **Delete always waits** for "confirm" / "cancel" (voice or buttons) and
  auto-cancels if nobody answers. Recursive delete does not exist.

## Project layout

```
kernal_sounder.py    entry point, wake → capture → STT → NLP → execute loop
overlay.py           floating Tk overlay (pill + waveform bar)
gui.py               optional dashboard window
audio.py             mic stream, VAD command recorder, chime
wake_word.py         openWakeWord feature pipeline on onnxruntime (+ .npz heads)
stt_engine.py        faster-whisper (default) / Google, wake verification
nlp_engine.py        intent + slot parser, follow-up answers
guard.py             refusal rules for dangerous requests
app_catalog.py       installed apps (Windows Start menu / Linux .desktop), fuzzy matching
vocabulary.py        personal vocabulary (vocabulary.txt)
datetime_skill.py    date / time questions (EN + AR), pure functions
datatools.py         text / CSV / Excel read, search, stats, edits, dashboard, undo
cloud_speech.py      Gemini (audio -> command) and Google speech (ar + en in parallel)
translit.py          English names written in Arabic letters, matched by sound
security.py          sandbox + validator
executor.py          cross-platform actions (no shell)
config.py            all tunables, per-OS app tables
train_wake_word.py   wake-word trainer (full retrain, record, personalize, test)
personalize.py       fast on-device fine-tuning for your voice
trainer_ui.py        "Train my voice" wizard
os_tts.py            OS speech engine (SAPI / eSpeak) for look-alike replay
lean_runtime.py      native-library settings that keep RAM/CPU low
download_models.py   fetches the offline models
autostart.py         start at login (Windows Startup / XDG autostart)
tools/               CPU / decode benchmarks (bench_cpu.py, bench_decode_compare.py)
tests/               unit tests: python -m unittest discover -s tests -t .
```

Credits: wake-word feature models from
[openWakeWord](https://github.com/dscripka/openWakeWord) (Apache-2.0 code;
its pretrained wake models such as `hey_jarvis` are CC BY-NC-SA 4.0),
speech recognition by [faster-whisper](https://github.com/SYSTRAN/faster-whisper),
training voices by [Piper](https://github.com/rhasspy/piper).
