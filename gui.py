"""
KernalSounder — Tkinter operator console.

The Tk main thread only paints. Speech, NLP, execution and psutil sampling run
on worker threads and publish events through a queue so the UI cannot freeze
while the microphone is open. The same Tk root also hosts the floating overlay;
the full dashboard window starts hidden unless --dashboard is passed.
"""

from __future__ import annotations

import logging
import queue
import sys
import time
import tkinter as tk
from tkinter import ttk
from typing import Callable, Dict, Optional

from config import (
    APP_NAME,
    APP_VERSION,
    GUI_QUEUE_POLL_MS,
    IS_LINUX,
    MASCOT_ANIM,
    MAX_LOG_WIDGET_LINES,
    PLATFORM_LABEL,
    WORKSPACE,
)
from mascot import draw_nova_bot
from overlay import VoiceOverlay
from security import ValidationState

# Ink stage + mint / butter / coral — catchy companion console.
BG = "#0b0d12"
PANEL = "#151922"
PANEL_ALT = "#1e2433"
BORDER = "#2a3142"
TEXT = "#fff8ef"
MUTED = "#a7b0c3"
ACCENT = "#3dffc8"
ACCENT_DIM = "#21c9a0"
SUCCESS = "#7dff9a"
WARN = "#ffd166"
DANGER = "#ff5d7a"
INPUT_BG = "#090b10"
CORAL = "#ff8f6b"
BUTTER = "#ffe08a"
INK = "#0f131c"
BUBBLE = "#1b2130"

STATE_COLORS = {
    ValidationState.SAFE.value: SUCCESS,
    ValidationState.NEEDS_CONFIRM.value: WARN,
    ValidationState.BLOCKED.value: DANGER,
    ValidationState.ERROR.value: DANGER,
    "IDLE": MUTED,
    "LISTENING": ACCENT,
    "SPEAKING": WARN,
    "PROCESSING": ACCENT,
}

FRIENDLY_STATE = {
    ValidationState.SAFE.value: "All good ✓",
    ValidationState.NEEDS_CONFIRM.value: "Needs a yes",
    ValidationState.BLOCKED.value: "Blocked",
    ValidationState.ERROR.value: "Oops",
    "IDLE": "Chilling",
}

FRIENDLY_INTENT = {
    "LIST_FILES": "List files",
    "CREATE_FILE": "Make a file",
    "CREATE_FOLDER": "Make a folder",
    "RENAME_FILE": "Rename",
    "DELETE_FILE": "Delete",
    "OPEN_APP": "Open app",
    "CLOSE_APP": "Close app",
    "SHOW_PROCESSES": "Show apps running",
    "SHOW_USAGE": "Show PC usage",
    "HELP": "Help",
    "LIST_APPS": "List apps",
    "SET_LANGUAGE": "Switch language",
    "CONFIRM": "Confirm",
    "CANCEL": "Cancel",
    "DANGEROUS": "Too risky",
    "UNKNOWN": "Not sure yet",
}


def _enable_dpi_awareness() -> None:
    if not sys.platform.startswith("win"):
        return
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _ui_font() -> str:
    return "Segoe UI" if sys.platform.startswith("win") else "Ubuntu"


def _mono_font() -> str:
    if sys.platform.startswith("win"):
        # Cascadia Mono may be missing on older Windows — Consolas always works.
        return "Consolas"
    return "Ubuntu Mono"


class KernelSounderGUI:
    def __init__(self, on_toggle_listen: Callable[[], None],
                 on_confirm: Callable[[], None],
                 on_cancel: Callable[[], None],
                 on_typed: Callable[[str], None],
                 overlay_callbacks: Optional[Dict[str, Callable[[], None]]] = None,
                 start_hidden: bool = False,
                 hint: str = "Click to talk",
                 show_idle_pill: bool = True,
                 on_train: Optional[Callable[[], None]] = None,
                 on_language: Optional[Callable[[str], None]] = None,
                 on_triggers: Optional[Callable[[], None]] = None) -> None:
        self.on_train = on_train
        self.on_language = on_language
        self.on_triggers = on_triggers
        self.on_toggle_listen = on_toggle_listen
        self.on_confirm = on_confirm
        self.on_cancel = on_cancel
        self.on_typed = on_typed

        _enable_dpi_awareness()
        self.root = tk.Tk()
        try:
            self._k = max(1.0, float(self.root.winfo_fpixels("1i")) / 96.0)
        except tk.TclError:
            self._k = 1.0
        self.root.title(f"{APP_NAME}  ·  hey, it's Nova")
        self.root.geometry(f"{int(1120 * self._k)}x{int(820 * self._k)}")
        self.root.minsize(int(940 * self._k), int(700 * self._k))
        self.root.configure(bg=BG)

        self._events: queue.Queue = queue.Queue()
        self._listening = False
        self._log_lines = 0
        self._bot_mood = "idle"
        self._bot_job: Optional[str] = None

        self._build_style()
        self._build_layout()
        self.overlay: Optional[VoiceOverlay] = None
        if overlay_callbacks is not None:
            self.overlay = VoiceOverlay(self.root, hint=hint, show_idle_pill=show_idle_pill,
                                        **overlay_callbacks)
        self.dashboard_visible = not start_hidden
        if start_hidden:
            self.root.withdraw()
        self.root.protocol("WM_DELETE_WINDOW", self._on_dashboard_close)
        self.root.after(GUI_QUEUE_POLL_MS, self._pump)
        # Mascot timer only while the dashboard is actually shown.
        if self.dashboard_visible:
            self._start_bot_anim()

    def run(self) -> None:
        self.root.mainloop()

    def close(self) -> None:
        if self._bot_job is not None:
            try:
                self.root.after_cancel(self._bot_job)
            except tk.TclError:
                pass
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def emit(self, kind: str, **payload) -> None:
        self._events.put((kind, payload))

    def show_dashboard(self) -> None:
        self.dashboard_visible = True
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()
        if self._bot_job is None:
            self._start_bot_anim()

    def quit(self) -> None:
        self.root.after(80, self.close)

    def _on_dashboard_close(self) -> None:
        if self.overlay is not None:
            self.dashboard_visible = False
            if self._bot_job is not None:
                try:
                    self.root.after_cancel(self._bot_job)
                except tk.TclError:
                    pass
                self._bot_job = None
            self.root.withdraw()
            return
        self.quit()

    def _pump(self) -> None:
        for _ in range(48):
            try:
                kind, payload = self._events.get_nowait()
            except queue.Empty:
                break
            handler = self._handlers.get(kind)
            if handler:
                try:
                    handler(**payload)
                except tk.TclError:
                    return
                except Exception:
                    logging.exception("UI handler %s failed", kind)
        try:
            self.root.after(GUI_QUEUE_POLL_MS, self._pump)
        except tk.TclError:
            pass

    def _build_style(self) -> None:
        font = _ui_font()
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(".", background=BG, foreground=TEXT, font=(font, 10))
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("Meter.Horizontal.TProgressbar",
                        troughcolor=INPUT_BG, background=ACCENT, bordercolor=BORDER,
                        lightcolor=ACCENT, darkcolor=ACCENT)
        style.configure("Ram.Horizontal.TProgressbar",
                        troughcolor=INPUT_BG, background=WARN, bordercolor=BORDER,
                        lightcolor=WARN, darkcolor=WARN)
        style.configure("Disk.Horizontal.TProgressbar",
                        troughcolor=INPUT_BG, background=SUCCESS, bordercolor=BORDER,
                        lightcolor=SUCCESS, darkcolor=SUCCESS)

    def _card(self, parent: tk.Widget, bg: str = PANEL) -> tuple:
        outer = tk.Frame(parent, bg=BORDER, bd=0, highlightthickness=0)
        inner = tk.Frame(outer, bg=bg, bd=0)
        inner.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
        return outer, inner

    def _build_layout(self) -> None:
        font = _ui_font()
        mono = _mono_font()
        pad = tk.Frame(self.root, bg=BG)
        pad.pack(fill=tk.BOTH, expand=True, padx=16, pady=14)

        # ---- Hero stage ----
        hero_h = int(132 * self._k)
        self.bot_canvas = tk.Canvas(
            pad, height=hero_h, bg=INK, highlightthickness=0, bd=0,
        )
        self.bot_canvas.pack(fill=tk.X, pady=(0, 8))
        self.mood_line = tk.StringVar(value="Ready when you are.")
        self._paint_bot()

        badge_row = tk.Frame(pad, bg=BG)
        badge_row.pack(fill=tk.X, pady=(0, 8))
        self.mic_badge = self._chip(badge_row, "mic off", MUTED, fill=PANEL_ALT)
        self.mic_badge.pack(side=tk.LEFT)
        self.os_badge = self._chip(
            badge_row, PLATFORM_LABEL.lower(),
            SUCCESS if IS_LINUX or PLATFORM_LABEL == "WINDOWS" else WARN,
            fill=PANEL_ALT,
        )
        self.os_badge.pack(side=tk.LEFT, padx=(8, 0))
        self.lang_var = tk.StringVar(value="language: auto")
        self.lang_chip = self._chip(badge_row, "language: auto", ACCENT, fill=PANEL_ALT)
        self.lang_chip.pack(side=tk.LEFT, padx=(8, 0))
        tk.Label(
            badge_row, text=f"v{APP_VERSION}  ·  safe mode",
            bg=BG, fg=MUTED, font=(font, 9),
        ).pack(side=tk.RIGHT)

        # ---- Compact meters ----
        meters = tk.Frame(pad, bg=BG)
        meters.pack(fill=tk.X, pady=(0, 8))
        for i in range(3):
            meters.columnconfigure(i, weight=1)

        self.cpu_var = tk.DoubleVar(value=0)
        self.ram_var = tk.DoubleVar(value=0)
        self.disk_var = tk.DoubleVar(value=0)
        self.cpu_lbl = tk.StringVar(value="CPU  —")
        self.ram_lbl = tk.StringVar(value="RAM  —")
        self.disk_lbl = tk.StringVar(value="DISK  —")

        self._meter_tile(meters, 0, "brain", self.cpu_lbl, self.cpu_var,
                         "Meter.Horizontal.TProgressbar", ACCENT, "brain power")
        self._meter_tile(meters, 1, "memory", self.ram_lbl, self.ram_var,
                         "Ram.Horizontal.TProgressbar", WARN, "memory snacks")
        self._meter_tile(meters, 2, "disk", self.disk_lbl, self.disk_var,
                         "Disk.Horizontal.TProgressbar", CORAL, "disk room")

        # ---- Heard + safety ----
        body = tk.Frame(pad, bg=BG)
        body.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        stage_outer, stage = self._card(body, bg=PANEL)
        stage_outer.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self._eyebrow(stage, "YOU SAID", CORAL)
        self.heard_var = tk.StringVar(value="Say something fun… or type below.")
        tk.Label(
            stage, textvariable=self.heard_var, bg=PANEL, fg=TEXT,
            wraplength=int(520 * self._k), justify="left",
            font=(font, 20, "bold"), anchor="w",
        ).pack(fill=tk.X, padx=18, pady=(4, 10))

        intent_bar = tk.Frame(stage, bg=BUBBLE)
        intent_bar.pack(fill=tk.X, padx=14, pady=(0, 8))
        self._eyebrow(intent_bar, "NOVA THINKS YOU MEAN", ACCENT, pad_x=12)
        row = tk.Frame(intent_bar, bg=BUBBLE)
        row.pack(fill=tk.X, padx=12, pady=(0, 10))
        self.intent_var = tk.StringVar(value="Not sure yet")
        self.conf_var = tk.StringVar(value="")
        tk.Label(row, textvariable=self.intent_var, bg=BUBBLE, fg=ACCENT,
                 font=(font, 14, "bold")).pack(side=tk.LEFT)
        tk.Label(row, textvariable=self.conf_var, bg=BUBBLE, fg=MUTED,
                 font=(font, 10)).pack(side=tk.RIGHT)

        self.status_var = tk.StringVar(
            value="Say “Hey Nova”, tap Talk, or type a command below."
        )
        tk.Label(
            stage, textvariable=self.status_var, bg=PANEL, fg=MUTED,
            wraplength=int(520 * self._k), justify="left", anchor="w",
            font=(font, 10),
        ).pack(fill=tk.X, padx=18, pady=(0, 12))

        side_outer, side = self._card(body, bg=PANEL)
        side_outer.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        self._eyebrow(side, "CAN NOVA DO IT?", WARN)
        self.valid_var = tk.StringVar(value="Chilling")
        self.valid_badge = tk.Label(
            side, textvariable=self.valid_var, bg=INK, fg=MUTED,
            font=(font, 16, "bold"), padx=14, pady=10,
        )
        self.valid_badge.pack(anchor="w", padx=16, pady=(2, 8))

        self.reason_var = tk.StringVar(value="Nothing yet — Nova is just hanging out.")
        tk.Label(
            side, textvariable=self.reason_var, bg=PANEL, fg=TEXT,
            wraplength=int(300 * self._k), justify="left", anchor="w", font=(font, 10),
        ).pack(fill=tk.X, padx=16, pady=(0, 8))

        self._eyebrow(side, "WHAT NOVA WILL DO", SUCCESS)
        self.argv_box = tk.Text(
            side, height=4, bg=INK, fg=SUCCESS, insertbackground=TEXT,
            relief=tk.FLAT, wrap=tk.WORD, font=(font, 10),
        )
        self.argv_box.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 8))
        self.argv_box.insert("1.0", "Waiting for a command…")
        self.argv_box.configure(state=tk.DISABLED)

        self.ws_var = tk.StringVar(value=f"safe folder · {WORKSPACE}")
        tk.Label(
            side, textvariable=self.ws_var, bg=PANEL, fg=MUTED,
            wraplength=int(300 * self._k), justify="left", anchor="w", font=(font, 8),
        ).pack(fill=tk.X, padx=16, pady=(0, 12))

        # ---- Scrollable live diary (always reachable) ----
        log_outer, log = self._card(pad, bg=PANEL)
        log_outer.pack(fill=tk.BOTH, expand=False, pady=(0, 8))
        head = tk.Frame(log, bg=PANEL)
        head.pack(fill=tk.X, padx=14, pady=(10, 2))
        tk.Label(head, text="NOVA'S DIARY", bg=PANEL, fg=CORAL,
                 font=(font, 9, "bold")).pack(side=tk.LEFT)
        tk.Label(head, text="scroll me ↓", bg=PANEL, fg=MUTED,
                 font=(font, 8)).pack(side=tk.RIGHT)
        feed_wrap = tk.Frame(log, bg=INK)
        feed_wrap.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))
        scroll = ttk.Scrollbar(feed_wrap, orient=tk.VERTICAL)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.log = tk.Text(
            feed_wrap, height=8, bg=INK, fg=TEXT, insertbackground=TEXT,
            relief=tk.FLAT, wrap=tk.WORD, font=(font, 10),
            yscrollcommand=scroll.set, cursor="arrow",
        )
        self.log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.configure(command=self.log.yview)
        self.log.configure(state=tk.DISABLED)
        self.log.tag_configure("ok", foreground=SUCCESS)
        self.log.tag_configure("bad", foreground=DANGER)
        self.log.tag_configure("warn", foreground=WARN)
        self.log.tag_configure("info", foreground=MUTED)
        self._bind_log_scroll(feed_wrap)

        # ---- Composer ----
        composer = tk.Frame(pad, bg=PANEL_ALT, highlightbackground=BORDER, highlightthickness=1)
        composer.pack(fill=tk.X)
        top_c = tk.Frame(composer, bg=PANEL_ALT)
        top_c.pack(fill=tk.X, padx=10, pady=(10, 6))

        self.listen_btn = self._filled_button(top_c, "Talk", self.on_toggle_listen, ACCENT, INK)
        self.listen_btn.pack(side=tk.LEFT)
        self.confirm_btn = self._filled_button(top_c, "Yes, do it", self.on_confirm, SUCCESS, INK)
        self.confirm_btn.pack(side=tk.LEFT, padx=(8, 0))
        self.cancel_btn = self._filled_button(top_c, "Nope", self.on_cancel, DANGER, TEXT)
        self.cancel_btn.pack(side=tk.LEFT, padx=(8, 0))
        self._set_confirm_enabled(False)

        if self.on_language is not None:
            for label, mode in (("EN", "en"), ("AR", "ar"), ("Auto", "auto")):
                btn = self._button(top_c, label, lambda m=mode: self.on_language(m), ACCENT)
                btn.pack(side=tk.LEFT, padx=(8 if label == "EN" else 4, 0))
                btn.configure(padx=10, pady=6, font=(font, 9, "bold"))

        if self.on_triggers is not None:
            self._button(top_c, "Automations", self.on_triggers, WARN).pack(side=tk.RIGHT)
        if self.on_train is not None:
            self._button(top_c, "Teach my voice", self.on_train, CORAL).pack(
                side=tk.RIGHT, padx=(0, 8)
            )

        bottom_c = tk.Frame(composer, bg=PANEL_ALT)
        bottom_c.pack(fill=tk.X, padx=10, pady=(0, 10))
        self.entry = tk.Entry(
            bottom_c, bg=INK, fg=TEXT, insertbackground=ACCENT, relief=tk.FLAT,
            font=(font, 12), highlightthickness=1, highlightbackground=BORDER,
            highlightcolor=ACCENT,
        )
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=11, padx=(0, 8))
        self.entry.bind("<Return>", self._submit_typed)
        self.entry.insert(0, "Type to Nova…")
        self.entry.bind("<FocusIn>", self._clear_placeholder)
        self._filled_button(
            bottom_c, "Send →", lambda: self._submit_typed(None), ACCENT, INK
        ).pack(side=tk.RIGHT)

        self._handlers: Dict[str, Callable[..., None]] = {
            "metrics": self._on_metrics,
            "listen": self._on_listen,
            "partial": self._on_partial,
            "heard": self._on_heard,
            "intent": self._on_intent,
            "validation": self._on_validation,
            "status": self._on_status,
            "log": self._on_log,
            "confirm_ready": self._on_confirm_ready,
            "error": self._on_error,
            "overlay": self._on_overlay,
            "level": self._on_level,
            "hint": self._on_hint,
            "language": self._on_language_mode,
            "show_dashboard": lambda: self.show_dashboard(),
            "quit": lambda: self.quit(),
        }

    def _bind_log_scroll(self, wrap: tk.Widget) -> None:
        """Mouse wheel works even while the diary Text is disabled."""

        def _wheel(event: tk.Event) -> str:
            delta = 0
            if getattr(event, "delta", 0):
                delta = -1 if event.delta > 0 else 1
            elif getattr(event, "num", None) == 4:
                delta = -1
            elif getattr(event, "num", None) == 5:
                delta = 1
            if delta:
                self.log.yview_scroll(delta, "units")
            return "break"

        for widget in (wrap, self.log):
            widget.bind("<MouseWheel>", _wheel)
            widget.bind("<Button-4>", _wheel)
            widget.bind("<Button-5>", _wheel)

    def _eyebrow(self, parent: tk.Widget, text: str, color: str, pad_x: int = 16) -> None:
        tk.Label(
            parent, text=text, bg=parent.cget("bg"), fg=color,
            font=(_ui_font(), 8, "bold"),
        ).pack(anchor="w", padx=pad_x, pady=(12, 2))

    def _chip(self, parent: tk.Widget, text: str, color: str, fill: str = PANEL_ALT) -> tk.Label:
        return tk.Label(
            parent, text=f"  {text}  ", bg=fill, fg=color,
            font=(_ui_font(), 9, "bold"), padx=6, pady=5,
        )

    def _meter_tile(
        self,
        parent: tk.Frame,
        col: int,
        _key: str,
        label: tk.StringVar,
        value: tk.DoubleVar,
        style_name: str,
        accent: str,
        blurb: str,
    ) -> None:
        outer, tile = self._card(parent, bg=PANEL)
        outer.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 6, 0 if col == 2 else 6))
        top = tk.Frame(tile, bg=PANEL)
        top.pack(fill=tk.X, padx=12, pady=(10, 2))
        tk.Label(top, text=blurb.upper(), bg=PANEL, fg=accent,
                 font=(_ui_font(), 8, "bold")).pack(side=tk.LEFT)
        tk.Label(tile, textvariable=label, bg=PANEL, fg=TEXT,
                 font=(_ui_font(), 12, "bold")).pack(anchor="w", padx=12)
        bar = ttk.Progressbar(tile, variable=value, maximum=100, style=style_name)
        bar.pack(fill=tk.X, padx=12, pady=(8, 12))

    def _paint_bot(self) -> None:
        c = self.bot_canvas
        c.delete("all")
        try:
            w = int(c.winfo_width())
            h = int(c.winfo_height())
        except tk.TclError:
            return
        if w < 40:
            w = int(1080 * self._k)
            h = int(132 * self._k)
            c.configure(width=w)

        c.create_rectangle(0, 0, w, h, fill=INK, outline="")
        c.create_oval(-40, -50, 200, 170, fill="#122018", outline="")
        c.create_oval(w - 220, -60, w + 40, 180, fill="#1a1520", outline="")
        for i, col in enumerate((ACCENT, CORAL, BUTTER, SUCCESS)):
            x = 260 + i * 58
            c.create_oval(x, 12 + (i % 2) * 8, x + 11, 23 + (i % 2) * 8, fill=col, outline="")

        c.create_text(
            136, 36, text=APP_NAME, anchor="w",
            fill=TEXT, font=(_ui_font(), 24, "bold"),
        )
        c.create_text(
            136, 64, text="hey, meet nova", anchor="w",
            fill=ACCENT, font=(_ui_font(), 12, "bold"),
        )
        c.create_text(
            136, 88, text="tap Talk · say Hey Nova · or type below",
            anchor="w", fill=MUTED, font=(_ui_font(), 9),
        )

        draw_nova_bot(
            c, 68, h / 2 + 2,
            scale=1.2 * self._k,
            mood=self._bot_mood,
            blink_phase=time.monotonic(),
            tags=("mascot",),
        )

        bubble_x1, bubble_y1 = 136, 100
        bubble_x2, bubble_y2 = min(w - 20, 136 + 400), 124
        self._round_rect_canvas(
            c, bubble_x1, bubble_y1, bubble_x2, bubble_y2, 12,
            fill=BUBBLE, outline=BORDER,
        )
        c.create_polygon(126, 112, 136, 106, 136, 118, fill=BUBBLE, outline="")
        mood = self.mood_line.get()
        c.create_text(
            bubble_x1 + 14, (bubble_y1 + bubble_y2) / 2,
            text=mood[:56], anchor="w", fill=TEXT, font=(_ui_font(), 9, "bold"),
        )

    def _round_rect_canvas(self, c, x1, y1, x2, y2, r, **kw) -> None:
        pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
               x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
        c.create_polygon(pts, smooth=True, splinesteps=20, **kw)

    def _start_bot_anim(self) -> None:
        # Paint once. Optional blink loop is off on Linux VMs (KS_MASCOT_ANIM).
        def paint_once() -> None:
            self._bot_job = None
            self._paint_bot()

        def tick() -> None:
            self._bot_job = None
            if not self.dashboard_visible:
                return
            focused = False
            try:
                focused = bool(self.root.focus_displayof() is not None)
            except tk.TclError:
                focused = False
            if focused:
                self._paint_bot()
            try:
                self._bot_job = self.root.after(2000, tick)
            except tk.TclError:
                pass

        def first() -> None:
            self.bot_canvas.bind("<Configure>", lambda _e: self._paint_bot())
            self.root.bind("<FocusIn>", lambda _e: self._paint_bot())
            if MASCOT_ANIM:
                tick()
            else:
                paint_once()

        self._bot_job = self.root.after(80, first)

    def _set_bot_mood(self, mood: str, line: Optional[str] = None) -> None:
        self._bot_mood = mood
        if line:
            self.mood_line.set(line)
        self._paint_bot()

    def _section_title(self, parent: tk.Widget, text: str) -> None:
        tk.Label(parent, text=text, bg=PANEL, fg=ACCENT_DIM,
                 font=(_ui_font(), 8, "bold")).pack(anchor="w", padx=16, pady=(14, 2))

    def _button(self, parent: tk.Widget, text: str, command: Callable[[], None],
                color: str) -> tk.Button:
        return tk.Button(
            parent, text=text, command=command, bg=PANEL, fg=color,
            activebackground=BORDER, activeforeground=color, relief=tk.FLAT,
            font=(_ui_font(), 10, "bold"), padx=14, pady=8, cursor="hand2",
            highlightthickness=0, bd=0,
        )

    def _filled_button(self, parent: tk.Widget, text: str, command: Callable[[], None],
                       fill: str, fg: str) -> tk.Button:
        return tk.Button(
            parent, text=text, command=command, bg=fill, fg=fg,
            activebackground=fill, activeforeground=fg, relief=tk.FLAT,
            font=(_ui_font(), 10, "bold"), padx=16, pady=9, cursor="hand2",
            highlightthickness=0, bd=0,
        )

    def _clear_placeholder(self, _event: Optional[tk.Event] = None) -> None:
        if self.entry.get().startswith("Type to Nova"):
            self.entry.delete(0, tk.END)

    def _submit_typed(self, _event: Optional[tk.Event]) -> None:
        text = self.entry.get().strip()
        if not text or text.startswith("Type to Nova"):
            return
        self.entry.delete(0, tk.END)
        self.on_typed(text)

    def _set_confirm_enabled(self, enabled: bool) -> None:
        state = tk.NORMAL if enabled else tk.DISABLED
        self.confirm_btn.configure(state=state)
        self.cancel_btn.configure(state=state)

    def _on_metrics(self, cpu: float, ram: float, ram_text: str, disk: float) -> None:
        self.cpu_var.set(cpu)
        self.ram_var.set(ram)
        self.disk_var.set(disk)
        self.cpu_lbl.set(f"CPU  {cpu:.0f}%")
        self.ram_lbl.set(f"RAM  {ram_text}")
        self.disk_lbl.set(f"DISK {disk:.0f}%")

    def _on_listen(self, active: bool) -> None:
        self._listening = active
        if active:
            self.mic_badge.configure(text="  mic on  ", fg=ACCENT)
            self.listen_btn.configure(text="Stop")
            self._set_bot_mood("listening", "I'm listening…")
        else:
            self.mic_badge.configure(text="  mic off  ", fg=MUTED)
            self.listen_btn.configure(text="Talk")
            self._set_bot_mood("idle", "Ready when you are.")

    def _on_partial(self, text: str) -> None:
        if text:
            self.heard_var.set(text)

    def _on_heard(self, text: str) -> None:
        self.heard_var.set(text or "(didn't catch that)")
        self._set_bot_mood("thinking", "Got it — thinking…")

    def _on_intent(self, intent: str, confidence: float, slots: str) -> None:
        self.intent_var.set(FRIENDLY_INTENT.get(intent, intent.replace("_", " ").title()))
        bits = [f"{confidence * 100:.0f}% sure"]
        if slots:
            bits.append(slots)
        self.conf_var.set("  ·  ".join(bits))

    def _on_validation(self, state: str, reason: str, action: str) -> None:
        self.valid_var.set(FRIENDLY_STATE.get(state, state))
        color = STATE_COLORS.get(state, MUTED)
        self.valid_badge.configure(fg=color)
        self.reason_var.set(reason)
        self.argv_box.configure(state=tk.NORMAL)
        self.argv_box.delete("1.0", tk.END)
        self.argv_box.insert("1.0", action or "Nothing to run yet.")
        self.argv_box.configure(state=tk.DISABLED)
        self._set_confirm_enabled(state == ValidationState.NEEDS_CONFIRM.value)
        if state == ValidationState.SAFE.value:
            self._set_bot_mood("ok", "On it.")
        elif state in (ValidationState.BLOCKED.value, ValidationState.ERROR.value):
            self._set_bot_mood("bad", "Hmm — that one didn't work.")
        elif state == ValidationState.NEEDS_CONFIRM.value:
            self._set_bot_mood("listening", "Confirm or cancel?")

    def _on_status(self, text: str) -> None:
        self.status_var.set(text)

    def _on_log(self, text: str, tag: str = "info") -> None:
        self.log.configure(state=tk.NORMAL)
        stamp = time.strftime("%H:%M")
        self.log.insert(tk.END, f"{stamp}  {text.rstrip()}\n", tag)
        self._log_lines += 1
        if self._log_lines > MAX_LOG_WIDGET_LINES:
            self.log.delete("1.0", "40.0")
            self._log_lines -= 39
        self.log.see(tk.END)
        self.log.configure(state=tk.DISABLED)

    def _on_confirm_ready(self, ready: bool) -> None:
        self._set_confirm_enabled(ready)

    def _on_error(self, text: str) -> None:
        self.status_var.set(text)
        self._on_log(text, "bad")
        self._set_bot_mood("bad", "Something went wrong.")

    def _on_overlay(self, phase: str, text: str = "", tone: str = "info") -> None:
        if self.overlay is not None:
            self.overlay.set_phase(phase, text, tone)
        mood_map = {
            "listening": ("listening", "I'm listening…"),
            "thinking": ("thinking", "Thinking…"),
            "confirm": ("listening", "Confirm or cancel?"),
            "result": ("ok" if tone in {"ok", "info"} else "bad", text or "Done."),
            "idle": ("idle", "Ready when you are."),
        }
        if phase in mood_map:
            m, line = mood_map[phase]
            if phase == "result" and tone == "warn":
                m = "thinking"
            self._set_bot_mood(m, line[:48])

    def _on_level(self, value: float) -> None:
        if self.overlay is not None:
            self.overlay.set_level(value)

    def _on_hint(self, text: str) -> None:
        if self.overlay is not None:
            self.overlay.set_hint(text)

    def _on_language_mode(self, mode: str = "auto") -> None:
        label = {"en": "english", "ar": "arabic", "auto": "auto"}.get(
            (mode or "auto").lower(), mode
        )
        text = f"language: {label}"
        self.lang_var.set(text)
        if hasattr(self, "lang_chip"):
            self.lang_chip.configure(text=f"  {text}  ")
        if self.overlay is not None and hasattr(self.overlay, "set_language_mode"):
            self.overlay.set_language_mode(mode)
