"""
KernalSounder — friendly “Teach my voice” wizard.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
import tkinter as tk
from typing import Callable, Optional

from gui import (
    ACCENT,
    BG,
    BORDER,
    BUTTER,
    CORAL,
    DANGER,
    INK,
    MUTED,
    PANEL,
    PANEL_ALT,
    SUCCESS,
    TEXT,
    WARN,
)
from mascot import draw_nova_bot
from personalize import OTHER_SENTENCES, EnrollSession


def _font(size: int, weight: str = "normal"):
    return ("Segoe UI" if sys.platform.startswith("win") else "Ubuntu", size, weight)


class TrainerWizard:
    def __init__(
        self,
        root: tk.Tk,
        *,
        phrase: str,
        begin: Callable[[EnrollSession], bool],
        end: Callable[[], None],
        train: Callable[[EnrollSession, Callable[[float, str], None]], dict],
        apply: Callable[[bool], None],
    ) -> None:
        self._begin, self._end, self._train, self._apply = begin, end, train, apply
        self.phrase = phrase
        self.session = EnrollSession()
        self._job: Optional[str] = None
        self._progress = (0.0, "")
        self._report: Optional[dict] = None
        self._error: Optional[str] = None
        self._recording = False
        self._step_idx = 0
        self._mood = "idle"

        self.win = tk.Toplevel(root)
        self.win.title("Teach Nova your voice")
        self.win.configure(bg=BG)
        self.win.resizable(False, False)
        self.win.attributes("-topmost", True)
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        try:
            k = max(1.0, float(root.winfo_fpixels("1i")) / 96.0)
        except tk.TclError:
            k = 1.0
        self._k = k
        w, h = int(560 * k), int(440 * k)
        sw, sh = self.win.winfo_screenwidth(), self.win.winfo_screenheight()
        self.win.geometry(f"{w}x{h}+{(sw - w) // 2}+{(sh - h) // 3}")

        hero = tk.Canvas(self.win, height=int(88 * k), bg=INK, highlightthickness=0, bd=0)
        hero.pack(fill=tk.X)
        self._hero = hero
        self._paint_hero()

        self.dots = tk.Canvas(self.win, height=int(22 * k), bg=BG, highlightthickness=0, bd=0)
        self.dots.pack(fill=tk.X, padx=28, pady=(10, 0))

        self.step = tk.Label(self.win, bg=BG, fg=MUTED, font=_font(9, "bold"))
        self.step.pack(anchor="w", padx=28, pady=(8, 2))
        self.title = tk.Label(
            self.win, bg=BG, fg=TEXT, font=_font(18, "bold"),
            wraplength=int(500 * k), justify="left",
        )
        self.title.pack(anchor="w", padx=28)
        self.body = tk.Label(
            self.win, bg=BG, fg=MUTED, font=_font(11),
            wraplength=int(500 * k), justify="left",
        )
        self.body.pack(anchor="w", padx=28, pady=(8, 8))

        self.meter = tk.Canvas(self.win, height=int(16 * k), bg=PANEL, highlightthickness=0, bd=0)
        self.meter.pack(fill=tk.X, padx=28, pady=(2, 6))
        self.status = tk.Label(self.win, bg=BG, fg=ACCENT, font=_font(11, "bold"))
        self.status.pack(anchor="w", padx=28)

        buttons = tk.Frame(self.win, bg=BG)
        buttons.pack(side=tk.BOTTOM, fill=tk.X, padx=28, pady=22)
        self.secondary = self._ghost(buttons, "Maybe later", self.close)
        self.secondary.pack(side=tk.LEFT)
        self.primary = self._filled(buttons, "Let's go!", self._start_phrases, ACCENT)
        self.primary.pack(side=tk.RIGHT)
        self._intro()

    def _paint_hero(self) -> None:
        c = self._hero
        c.delete("all")
        w = int(560 * self._k)
        h = int(88 * self._k)
        c.create_rectangle(0, 0, w, h, fill=INK, outline="")
        c.create_oval(-30, -40, 160, 120, fill="#122018", outline="")
        draw_nova_bot(
            c, 54, h / 2 + 2, scale=1.05 * self._k,
            mood=self._mood, blink_phase=time.monotonic(), tags=("bot",),
        )
        c.create_text(
            108, 30, text="Teach Nova your voice", anchor="w",
            fill=TEXT, font=_font(15, "bold"),
        )
        c.create_text(
            108, 54, text="~2 minutes · stays on this PC · no cloud",
            anchor="w", fill=MUTED, font=_font(9),
        )

    def _paint_dots(self, active: int) -> None:
        c = self.dots
        c.delete("all")
        labels = ("Say it", "Not it", "Room", "Learn")
        x = 8
        for i, label in enumerate(labels):
            color = ACCENT if i == active else (SUCCESS if i < active else PANEL_ALT)
            c.create_oval(x, 4, x + 12, 16, fill=color, outline="")
            c.create_text(
                x + 20, 10, text=label, anchor="w",
                fill=TEXT if i == active else MUTED, font=_font(8, "bold"),
            )
            x += 90

    def _ghost(self, parent, text, command) -> tk.Button:
        return tk.Button(
            parent, text=text, command=command, bg=PANEL, fg=MUTED,
            activebackground=BORDER, activeforeground=TEXT, relief=tk.FLAT,
            font=_font(10, "bold"), padx=14, pady=9, cursor="hand2", bd=0,
        )

    def _filled(self, parent, text, command, fill) -> tk.Button:
        return tk.Button(
            parent, text=text, command=command, bg=fill, fg=INK,
            activebackground=fill, activeforeground=INK, relief=tk.FLAT,
            font=_font(11, "bold"), padx=18, pady=10, cursor="hand2", bd=0,
        )

    def _set(
        self,
        step: str,
        title: str,
        body: str = "",
        status: str = "",
        status_color: str = ACCENT,
        dot: int = 0,
        mood: str = "idle",
    ) -> None:
        self.step.configure(text=step)
        self.title.configure(text=title)
        self.body.configure(text=body)
        self.status.configure(text=status, fg=status_color)
        self._step_idx = dot
        self._mood = mood
        self._paint_dots(dot)
        self._paint_hero()

    def _bar(self, fraction: float, color: str = ACCENT) -> None:
        self.meter.delete("all")
        width = max(1, self.meter.winfo_width())
        h = int(16 * self._k)
        self.meter.create_rectangle(0, 0, width, h, fill=PANEL, outline="")
        self.meter.create_rectangle(
            0, 0, int(width * max(0.0, min(1.0, fraction))), h, fill=color, outline="",
        )

    def _intro(self) -> None:
        self._set(
            "QUICK TOUR",
            f"Help Nova recognize “{self.phrase}”",
            f"Three easy bits:\n"
            f"  1. Say “{self.phrase}” {self.session.target} times (mix it up a little).\n"
            f"  2. Read {len(OTHER_SENTENCES)} normal sentences — so Nova knows what isn't the wake word.\n"
            f"  3. Sit quiet for {int(self.session.background_sec)} seconds so Nova learns your room.\n\n"
            "Then Nova practices for ~30 seconds. You choose whether to switch.",
            "Ready when you are ♪",
            ACCENT,
            dot=0,
            mood="idle",
        )
        self.primary.configure(text="Let's go!", command=self._start_phrases, state=tk.NORMAL)
        self.secondary.configure(text="Maybe later", command=self.close, state=tk.NORMAL)

    def _start_phrases(self) -> None:
        if not self._recording:
            if not self._begin(self.session):
                self._set(
                    "UH OH",
                    "No microphone found",
                    "Plug in a mic (or allow mic access), then try again.",
                    "",
                    DANGER,
                    mood="bad",
                )
                return
            self._recording = True
        self.session.start_phrases()
        self.primary.configure(text="…", state=tk.DISABLED)
        self._poll()

    def _poll(self) -> None:
        s = self.session
        if s.mode == "phrases":
            self._set(
                "STEP 1 · SAY THE MAGIC WORDS",
                f"Say “{self.phrase}”",
                "Speak like you normally would. Louder, softer, faster, slower — all good.",
                f"{len(s.clips)} / {s.target}   {s.message}",
                ACCENT if "✓" not in s.message else SUCCESS,
                dot=0,
                mood="listening",
            )
            self._bar(s.level, ACCENT)
        elif s.mode == "phrases_done":
            s.start_sentences()
        elif s.mode == "sentences":
            idx = min(len(s.others), len(OTHER_SENTENCES) - 1)
            self._set(
                "STEP 2 · SAY SOMETHING ELSE",
                f"Say: “{OTHER_SENTENCES[idx]}”",
                "These are NOT the wake phrase — they teach Nova what to ignore.",
                f"{len(s.others)} / {len(OTHER_SENTENCES)}   {s.message}",
                BUTTER if "✓" not in s.message else SUCCESS,
                dot=1,
                mood="listening",
            )
            self._bar(s.level, WARN)
        elif s.mode == "sentences_done":
            s.start_background()
        elif s.mode == "background":
            self._set(
                "STEP 3 · ROOM VIBES",
                "Stay quiet for a moment",
                "Fan, AC, soft music — leave the room sounding normal. Don't talk.",
                f"{int(s.background_progress * s.background_sec)} / {int(s.background_sec)} seconds",
                CORAL,
                dot=2,
                mood="thinking",
            )
            self._bar(s.background_progress, CORAL)
        elif s.mode == "background_done":
            self._stop_recording()
            self._start_training()
            return
        self._job = self.win.after(80, self._poll)

    def _stop_recording(self) -> None:
        if self._recording:
            self.session.stop()
            self._recording = False
            self._end()

    def _start_training(self) -> None:
        self.primary.configure(state=tk.DISABLED)
        self.secondary.configure(state=tk.DISABLED)
        self._set(
            "NOVA IS PRACTICING",
            "Learning your voice…",
            "About half a minute. Keep using your computer — this stays on this PC.",
            "Warming up…",
            ACCENT,
            dot=3,
            mood="thinking",
        )

        def work() -> None:
            try:
                self._report = self._train(
                    self.session, lambda p, m: setattr(self, "_progress", (p, m))
                )
            except Exception as exc:
                logging.exception("Personalization failed")
                self._error = str(exc)

        threading.Thread(target=work, name="ks-personalize", daemon=True).start()
        self._watch_training()

    def _watch_training(self) -> None:
        if self._report is None and self._error is None:
            fraction, message = self._progress
            self.status.configure(text=message or "Still learning…", fg=ACCENT)
            self._bar(fraction, ACCENT)
            self._paint_hero()
            self._job = self.win.after(150, self._watch_training)
            return
        self.secondary.configure(state=tk.NORMAL)
        if self._error:
            self._set(
                "UH OH",
                "Something went sideways",
                self._error,
                "",
                DANGER,
                dot=3,
                mood="bad",
            )
            self.primary.configure(text="Close", command=self.close, state=tk.NORMAL)
            return
        self._show_result(self._report)

    def _show_result(self, r: dict) -> None:
        self._bar(1.0, SUCCESS)
        lines = []
        if r.get("used_personal_model"):
            lines.append(
                f"Wake word checks: {r['detected_before']} → "
                f"{r['detected_after']} of {r['held_out_clips']} caught."
            )
            lines.append(
                f"False alarms: {r['false_before']} → {r['false_after']} "
                f"(threshold {r['threshold']:.2f})."
            )
        else:
            lines.append(
                "The new model wasn't clearly better, so Nova kept the original ears."
            )
        if r.get("aliases"):
            lines.append(
                "Nova also hears you as: " + ", ".join(r["aliases"]) + "."
            )
        lines.append(f"Took {r.get('seconds', 0):.0f} seconds.")
        improved = bool(r.get("used_personal_model") or r.get("aliases"))
        self._set(
            "ALL DONE",
            "You're all set!" if improved else "Nothing big to change",
            "\n".join(lines),
            "Use the new ears?" if improved else "Keep the original is fine.",
            SUCCESS,
            dot=3,
            mood="ok" if improved else "idle",
        )
        self.primary.configure(
            text="Use new ears!", command=lambda: self._finish(True), state=tk.NORMAL,
        )
        self.secondary.configure(
            text="Keep original", command=lambda: self._finish(False),
        )

    def _finish(self, use: bool) -> None:
        try:
            self._apply(use)
        finally:
            self.close()

    def close(self) -> None:
        if self._job is not None:
            try:
                self.win.after_cancel(self._job)
            except tk.TclError:
                pass
        self._stop_recording()
        try:
            self.win.destroy()
        except tk.TclError:
            pass
