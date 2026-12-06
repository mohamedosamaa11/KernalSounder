"""
KernalSounder — simple Automations editor for normal users.
"""

from __future__ import annotations

import re
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Callable, List, Optional

from gui import (
    ACCENT,
    BG,
    BORDER,
    CORAL,
    DANGER,
    INK,
    MUTED,
    PANEL,
    PANEL_ALT,
    SUCCESS,
    TEXT,
    WARN,
    _ui_font,
)
from triggers import Trigger, TriggerEngine, _DAY_NAMES, prepare_action

TYPE_HELP = {
    "folder": "When a file shows up in a folder",
    "time": "At a clock time (like an alarm)",
    "app": "When an app opens or closes",
}

TYPE_EMOJI = {
    "folder": "📁",
    "time": "⏰",
    "app": "💻",
}


def _slug(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", (name or "").strip().lower()).strip("-")
    return s or "automation"


class TriggersManager:
    """Friendly editor over triggers.json."""

    def __init__(
        self,
        parent: tk.Tk,
        engine: TriggerEngine,
        on_saved: Optional[Callable[[], None]] = None,
    ) -> None:
        self.parent = parent
        self.engine = engine
        self.on_saved = on_saved
        self.items: List[Trigger] = []
        self._selected = -1
        self._building = False
        self._name_touched = False

        self.win = tk.Toplevel(parent)
        self.win.title("Automations")
        self.win.configure(bg=BG)
        self.win.transient(parent)
        try:
            k = max(1.0, float(parent.winfo_fpixels("1i")) / 96.0)
        except tk.TclError:
            k = 1.0
        self._k = k
        self.win.geometry(f"{int(880 * k)}x{int(580 * k)}")
        self.win.minsize(int(720 * k), int(480 * k))

        self._build()
        self._reload_from_disk()
        self.win.grab_set()
        self.win.focus_force()

    def _build(self) -> None:
        font = _ui_font()
        pad = tk.Frame(self.win, bg=BG)
        pad.pack(fill=tk.BOTH, expand=True, padx=16, pady=14)

        tk.Label(
            pad, text="Automations", bg=BG, fg=TEXT, font=(font, 20, "bold"),
        ).pack(anchor="w")
        tk.Label(
            pad,
            text="Tell Nova what to watch — then what to say or do. Super simple.",
            bg=BG, fg=MUTED, font=(font, 10),
        ).pack(anchor="w", pady=(2, 10))

        quick = tk.Frame(pad, bg=BG)
        quick.pack(fill=tk.X, pady=(0, 12))
        self._filled(quick, "📁  Watch a folder", lambda: self._add("folder"), ACCENT).pack(
            side=tk.LEFT
        )
        self._filled(quick, "⏰  Daily reminder", lambda: self._add("time"), WARN).pack(
            side=tk.LEFT, padx=(8, 0)
        )
        self._filled(quick, "💻  Watch an app", lambda: self._add("app"), CORAL).pack(
            side=tk.LEFT, padx=(8, 0)
        )

        body = tk.Frame(pad, bg=BG)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        left = tk.Frame(body, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        left.grid(row=0, column=0, sticky="nsw", padx=(0, 10))
        tk.Label(
            left, text="YOUR LIST", bg=PANEL, fg=MUTED, font=(font, 8, "bold"),
        ).pack(anchor="w", padx=12, pady=(12, 4))
        self.listbox = tk.Listbox(
            left, bg=INK, fg=TEXT, selectbackground=ACCENT, selectforeground=INK,
            relief=tk.FLAT, font=(font, 10), activestyle="none", width=30,
            exportselection=False, highlightthickness=0,
        )
        self.listbox.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 8))
        self.listbox.bind("<<ListboxSelect>>", self._on_select)
        self._btn(left, "Delete", self._delete, DANGER).pack(
            anchor="w", padx=10, pady=(0, 12)
        )

        right = tk.Frame(body, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        right.grid(row=0, column=1, sticky="nsew")
        form = tk.Frame(right, bg=PANEL)
        form.pack(fill=tk.BOTH, expand=True, padx=16, pady=14)
        form.columnconfigure(1, weight=1)

        self.vars = {
            "id": tk.StringVar(),
            "name": tk.StringVar(),
            "type": tk.StringVar(value="folder"),
            "enabled": tk.BooleanVar(value=True),
            "action_kind": tk.StringVar(value="speak"),
            "speak": tk.StringVar(value="Hey, something happened!"),
            "command": tk.StringVar(value="show cpu ram and disk usage"),
            "cooldown": tk.StringVar(value="30"),
            "path": tk.StringVar(),
            "pattern": tk.StringVar(value="*"),
            "folder_event": tk.StringVar(value="created"),
            "at": tk.StringVar(value="09:00"),
            "days": tk.StringVar(value=""),
            "process": tk.StringVar(),
            "app_event": tk.StringVar(value="opened"),
        }

        self.type_blurb = tk.StringVar(value=TYPE_HELP["folder"])
        tk.Label(
            form, textvariable=self.type_blurb, bg=PANEL, fg=ACCENT,
            font=(font, 11, "bold"), wraplength=int(420 * self._k), justify="left",
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))

        self._label(form, 1, "Name")
        name_entry = self._entry(form, 1, self.vars["name"])
        name_entry.bind("<KeyRelease>", self._on_name_typed)

        tk.Checkbutton(
            form, text="Turned on", variable=self.vars["enabled"],
            bg=PANEL, fg=TEXT, activebackground=PANEL, selectcolor=PANEL_ALT,
            font=(font, 10),
        ).grid(row=2, column=1, sticky="w", pady=6)

        self._label(form, 3, "Nova should")
        kind_row = tk.Frame(form, bg=PANEL)
        kind_row.grid(row=3, column=1, sticky="w", pady=4)
        tk.Radiobutton(
            kind_row, text="Say something", variable=self.vars["action_kind"],
            value="speak", command=self._show_action_fields,
            bg=PANEL, fg=TEXT, activebackground=PANEL, selectcolor=PANEL_ALT,
            font=(font, 10),
        ).pack(side=tk.LEFT)
        tk.Radiobutton(
            kind_row, text="Do a safe command", variable=self.vars["action_kind"],
            value="command", command=self._show_action_fields,
            bg=PANEL, fg=TEXT, activebackground=PANEL, selectcolor=PANEL_ALT,
            font=(font, 10),
        ).pack(side=tk.LEFT, padx=(12, 0))

        self.speak_frame = tk.Frame(form, bg=PANEL)
        self.speak_frame.grid(row=4, column=0, columnspan=2, sticky="ew", pady=4)
        self.speak_frame.columnconfigure(1, weight=1)
        self._label(self.speak_frame, 0, "Say this")
        self._entry(self.speak_frame, 0, self.vars["speak"], wide=True)

        self.cmd_frame = tk.Frame(form, bg=PANEL)
        self.cmd_frame.grid(row=5, column=0, columnspan=2, sticky="ew", pady=4)
        self.cmd_frame.columnconfigure(1, weight=1)
        self._label(self.cmd_frame, 0, "Command")
        self._entry(self.cmd_frame, 0, self.vars["command"], wide=True)
        tk.Label(
            self.cmd_frame,
            text="Try: show cpu ram and disk usage   ·   open notepad",
            bg=PANEL, fg=MUTED, font=(font, 8),
        ).grid(row=1, column=1, sticky="w")

        self.folder_frame = tk.Frame(form, bg=PANEL)
        self.folder_frame.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        self.folder_frame.columnconfigure(1, weight=1)
        self._label(self.folder_frame, 0, "Folder")
        self._entry(self.folder_frame, 0, self.vars["path"], wide=True)
        self._btn(self.folder_frame, "Browse…", self._browse_folder, MUTED).grid(
            row=0, column=2, padx=(6, 0)
        )
        self._label(self.folder_frame, 1, "Files like")
        self._entry(self.folder_frame, 1, self.vars["pattern"])
        tk.Label(
            self.folder_frame, text="*.pdf  ·  *.jpg  ·  * = anything",
            bg=PANEL, fg=MUTED, font=(font, 8),
        ).grid(row=2, column=1, sticky="w")
        self._label(self.folder_frame, 3, "When")
        ttk.Combobox(
            self.folder_frame, textvariable=self.vars["folder_event"],
            values=("created", "modified"), state="readonly", width=16,
        ).grid(row=3, column=1, sticky="w", pady=4)

        self.time_frame = tk.Frame(form, bg=PANEL)
        self.time_frame.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        self.time_frame.columnconfigure(1, weight=1)
        self._label(self.time_frame, 0, "Time")
        self._entry(self.time_frame, 0, self.vars["at"])
        tk.Label(
            self.time_frame, text="24-hour clock, like 09:00 or 18:30",
            bg=PANEL, fg=MUTED, font=(font, 8),
        ).grid(row=1, column=1, sticky="w")
        self._label(self.time_frame, 2, "Days")
        self._entry(self.time_frame, 2, self.vars["days"], wide=True)
        tk.Label(
            self.time_frame, text="Leave empty for every day  ·  or mon,tue,fri",
            bg=PANEL, fg=MUTED, font=(font, 8),
        ).grid(row=3, column=1, sticky="w")

        self.app_frame = tk.Frame(form, bg=PANEL)
        self.app_frame.grid(row=8, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        self.app_frame.columnconfigure(1, weight=1)
        self._label(self.app_frame, 0, "App")
        self._entry(self.app_frame, 0, self.vars["process"], wide=True)
        tk.Label(
            self.app_frame, text="Windows name: chrome.exe · notepad.exe · spotify.exe",
            bg=PANEL, fg=MUTED, font=(font, 8),
        ).grid(row=1, column=1, sticky="w")
        self._label(self.app_frame, 2, "When")
        ttk.Combobox(
            self.app_frame, textvariable=self.vars["app_event"],
            values=("opened", "closed"), state="readonly", width=16,
        ).grid(row=2, column=1, sticky="w", pady=4)

        cool = tk.Frame(form, bg=PANEL)
        cool.grid(row=9, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        cool.columnconfigure(1, weight=1)
        self._label(cool, 0, "Cooldown")
        self._entry(cool, 0, self.vars["cooldown"])
        tk.Label(
            cool, text="seconds between repeats (so it doesn't spam)",
            bg=PANEL, fg=MUTED, font=(font, 8),
        ).grid(row=1, column=1, sticky="w")

        bottom = tk.Frame(pad, bg=BG)
        bottom.pack(fill=tk.X, pady=(12, 0))
        self._filled(bottom, "Save", self._save, SUCCESS).pack(side=tk.RIGHT)
        self._btn(bottom, "Close", self.win.destroy, MUTED).pack(side=tk.RIGHT, padx=(0, 8))
        self.status = tk.StringVar(value="")
        tk.Label(bottom, textvariable=self.status, bg=BG, fg=MUTED, font=(font, 9)).pack(
            side=tk.LEFT
        )

        self._show_type_fields()
        self._show_action_fields()

    def _label(self, parent, row, text):
        tk.Label(
            parent, text=text, bg=PANEL, fg=MUTED, font=(_ui_font(), 9, "bold"),
        ).grid(row=row, column=0, sticky="w", pady=4, padx=(0, 10))

    def _entry(self, parent, row, variable, wide=False):
        entry = tk.Entry(
            parent, textvariable=variable, bg=INK, fg=TEXT, insertbackground=TEXT,
            relief=tk.FLAT, font=(_ui_font(), 10), highlightthickness=1,
            highlightbackground=BORDER, highlightcolor=ACCENT,
        )
        entry.grid(row=row, column=1, sticky="ew", pady=4, ipady=5)
        return entry

    def _btn(self, parent, text, command, color):
        return tk.Button(
            parent, text=text, command=command, bg=PANEL_ALT, fg=color,
            activebackground=BORDER, activeforeground=color, relief=tk.FLAT,
            font=(_ui_font(), 9, "bold"), padx=12, pady=6, cursor="hand2", bd=0,
        )

    def _filled(self, parent, text, command, fill):
        return tk.Button(
            parent, text=text, command=command, bg=fill, fg=INK,
            activebackground=fill, activeforeground=INK, relief=tk.FLAT,
            font=(_ui_font(), 10, "bold"), padx=14, pady=8, cursor="hand2", bd=0,
        )

    def _friendly_title(self, trig: Trigger) -> str:
        if trig.action.lower().startswith("speak:"):
            tip = trig.action.split(":", 1)[1].strip()[:28] or "says something"
        else:
            tip = trig.action[:28] or "runs a command"
        mark = "●" if trig.enabled else "○"
        return f"{mark}  {TYPE_EMOJI.get(trig.type, '•')}  {trig.id.replace('-', ' ')}  ·  {tip}"

    def _show_type_fields(self) -> None:
        t = self.vars["type"].get()
        self.type_blurb.set(TYPE_HELP.get(t, ""))
        self.folder_frame.grid_remove()
        self.time_frame.grid_remove()
        self.app_frame.grid_remove()
        if t == "folder":
            self.folder_frame.grid()
        elif t == "time":
            self.time_frame.grid()
        else:
            self.app_frame.grid()

    def _show_action_fields(self) -> None:
        if self.vars["action_kind"].get() == "speak":
            self.speak_frame.grid()
            self.cmd_frame.grid_remove()
        else:
            self.speak_frame.grid_remove()
            self.cmd_frame.grid()

    def _on_name_typed(self, _event=None) -> None:
        self._name_touched = True
        name = self.vars["name"].get().strip()
        if name:
            self.vars["id"].set(_slug(name))

    def _reload_from_disk(self) -> None:
        self.items = self.engine.entries_for_ui()
        self._refresh_list()
        if self.items:
            self.listbox.selection_set(0)
            self._on_select()
        else:
            self._clear_form()
        self.status.set(f"{len(self.items)} automation(s) ready")

    def _refresh_list(self) -> None:
        self.listbox.delete(0, tk.END)
        for trig in self.items:
            self.listbox.insert(tk.END, self._friendly_title(trig))

    def _on_select(self, _event=None) -> None:
        sel = self.listbox.curselection()
        if not sel:
            return
        self._flush_form_to_selected()
        self._selected = int(sel[0])
        self._load_form(self.items[self._selected])

    def _clear_form(self) -> None:
        self._building = True
        self._selected = -1
        self._name_touched = False
        self.vars["id"].set("")
        self.vars["name"].set("")
        self.vars["type"].set("folder")
        self.vars["enabled"].set(True)
        self.vars["action_kind"].set("speak")
        self.vars["speak"].set("Hey, something happened!")
        self.vars["command"].set("show cpu ram and disk usage")
        self.vars["cooldown"].set("30")
        self.vars["path"].set("~/Downloads")
        self.vars["pattern"].set("*.pdf")
        self.vars["folder_event"].set("created")
        self.vars["at"].set("09:00")
        self.vars["days"].set("")
        self.vars["process"].set("chrome.exe")
        self.vars["app_event"].set("opened")
        self._show_type_fields()
        self._show_action_fields()
        self._building = False

    def _load_form(self, trig: Trigger) -> None:
        self._building = True
        self._name_touched = False
        self.vars["id"].set(trig.id)
        self.vars["name"].set(trig.id.replace("-", " "))
        self.vars["type"].set(trig.type)
        self.vars["enabled"].set(trig.enabled)
        self.vars["cooldown"].set(str(int(trig.cooldown_sec)))
        action = (trig.action or "").strip()
        if action.lower().startswith("speak:"):
            self.vars["action_kind"].set("speak")
            self.vars["speak"].set(action.split(":", 1)[1].strip())
            self.vars["command"].set("show cpu ram and disk usage")
        else:
            self.vars["action_kind"].set("command")
            self.vars["command"].set(action)
            self.vars["speak"].set("Hey, something happened!")
        self.vars["path"].set(trig.path)
        self.vars["pattern"].set(trig.pattern or "*")
        self.vars["folder_event"].set(trig.event if trig.type == "folder" else "created")
        self.vars["at"].set(trig.at or "09:00")
        self.vars["days"].set(",".join(trig.days))
        self.vars["process"].set(trig.process)
        self.vars["app_event"].set(trig.event if trig.type == "app" else "opened")
        self._show_type_fields()
        self._show_action_fields()
        self._building = False

    def _flush_form_to_selected(self) -> None:
        if self._building or self._selected < 0 or self._selected >= len(self.items):
            return
        try:
            self.items[self._selected] = self._form_to_trigger()
            self._refresh_list()
            self.listbox.selection_set(self._selected)
        except ValueError:
            pass

    def _form_to_trigger(self) -> Trigger:
        name = self.vars["name"].get().strip()
        tid = self.vars["id"].get().strip() or _slug(name)
        if not tid:
            raise ValueError("Give this automation a name.")
        ttype = self.vars["type"].get().strip().lower()
        if self.vars["action_kind"].get() == "speak":
            spoken = self.vars["speak"].get().strip()
            if not spoken:
                raise ValueError("What should Nova say?")
            action = f"speak:{spoken}"
        else:
            action = self.vars["command"].get().strip()
            if not action:
                raise ValueError("What command should Nova run?")
        try:
            cooldown = float(self.vars["cooldown"].get().strip() or "60")
        except ValueError as exc:
            raise ValueError("Pause must be a number of seconds.") from exc
        trig = Trigger(
            id=tid,
            type=ttype,
            action=action,
            cooldown_sec=max(0.0, cooldown),
            enabled=bool(self.vars["enabled"].get()),
        )
        if ttype == "folder":
            trig.path = self.vars["path"].get().strip()
            trig.pattern = self.vars["pattern"].get().strip() or "*"
            trig.event = self.vars["folder_event"].get().strip() or "created"
            if not trig.path:
                raise ValueError("Pick a folder to watch.")
        elif ttype == "time":
            trig.at = self.vars["at"].get().strip()
            if not TriggerEngine._valid_hhmm(trig.at):
                raise ValueError("Time must look like 09:00")
            days_raw = self.vars["days"].get().strip()
            if days_raw:
                days = [d.strip().lower()[:3] for d in days_raw.split(",") if d.strip()]
                bad = [d for d in days if d not in _DAY_NAMES]
                if bad:
                    raise ValueError(f"Weird day name(s): {', '.join(bad)}")
                trig.days = days
        else:
            trig.process = self.vars["process"].get().strip()
            trig.event = self.vars["app_event"].get().strip() or "opened"
            if not trig.process:
                raise ValueError("Which app? (e.g. chrome.exe)")
        prepared = prepare_action(trig.action)
        if prepared.kind == "skip":
            raise ValueError(
                "That action isn't allowed. Pick “Say something” or a safe command "
                "like show cpu ram and disk usage."
            )
        return trig

    def _add(self, ttype: str = "folder") -> None:
        self._flush_form_to_selected()
        defaults = {
            "folder": dict(
                id="watch-downloads",
                action="speak:New file landed in Downloads",
                path="~/Downloads",
                pattern="*",
                event="created",
            ),
            "time": dict(
                id="morning-hello",
                action="speak:Good morning! Time to stretch.",
                at="09:00",
            ),
            "app": dict(
                id="chrome-opened",
                action="speak:Chrome is open",
                process="chrome.exe",
                event="opened",
            ),
        }
        base = defaults.get(ttype, defaults["folder"])
        n = 1
        ids = {t.id for t in self.items}
        tid = base["id"]
        while tid in ids:
            n += 1
            tid = f"{base['id']}-{n}"
        trig = Trigger(
            id=tid,
            type=ttype,
            action=base["action"],
            cooldown_sec=30,
            path=base.get("path", ""),
            pattern=base.get("pattern", "*"),
            event=base.get("event", "created"),
            at=base.get("at", ""),
            process=base.get("process", ""),
        )
        self.items.append(trig)
        self._refresh_list()
        self.listbox.selection_clear(0, tk.END)
        self.listbox.selection_set(len(self.items) - 1)
        self._selected = len(self.items) - 1
        self._load_form(trig)

    def _delete(self) -> None:
        sel = self.listbox.curselection()
        if not sel:
            return
        idx = int(sel[0])
        trig = self.items[idx]
        if not messagebox.askyesno(
            "Delete automation",
            f"Delete “{trig.id.replace('-', ' ')}”?",
            parent=self.win,
        ):
            return
        self.items.pop(idx)
        self._selected = -1
        self._refresh_list()
        if self.items:
            self.listbox.selection_set(min(idx, len(self.items) - 1))
            self._on_select()
        else:
            self._clear_form()

    def _browse_folder(self) -> None:
        path = filedialog.askdirectory(parent=self.win)
        if path:
            self.vars["path"].set(path)

    def _save(self) -> None:
        self._flush_form_to_selected()
        if self._selected >= 0:
            try:
                self.items[self._selected] = self._form_to_trigger()
            except ValueError as exc:
                messagebox.showerror("Almost…", str(exc), parent=self.win)
                return
        elif self.vars["name"].get().strip() or self.vars["id"].get().strip():
            try:
                self.items.append(self._form_to_trigger())
            except ValueError as exc:
                messagebox.showerror("Almost…", str(exc), parent=self.win)
                return

        ids = [t.id for t in self.items]
        if len(ids) != len(set(ids)):
            messagebox.showerror("Almost…", "Two automations share the same name.", parent=self.win)
            return
        for trig in self.items:
            prepared = prepare_action(trig.action)
            if prepared.kind == "skip":
                messagebox.showerror(
                    "Almost…",
                    f"“{trig.id}” has an action Nova can't run safely.",
                    parent=self.win,
                )
                return
        try:
            path = self.engine.save(self.items)
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc), parent=self.win)
            return
        if self.on_saved:
            try:
                self.on_saved()
            except Exception as exc:
                messagebox.showwarning("Saved, but reload failed", str(exc), parent=self.win)
                return
        self._reload_from_disk()
        self.status.set(f"Saved {len(self.items)} · {path.name}")
        messagebox.showinfo("Automations", "Saved! Nova is watching now.", parent=self.win)
