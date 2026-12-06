"""
Tiny canvas mascot for KernalSounder — no image files, pure Tk drawing.
"""

from __future__ import annotations

import math
import tkinter as tk
from typing import Optional, Tuple


# Soft teal companion (not purple-glow AI cliché).
SHELL = "#2a9d8f"
SHELL_DARK = "#1f7a6f"
FACE = "#f4efe6"
CHEEK = "#f2b8a0"
EYE = "#1b2430"
GLOW = "#5eead4"
ANTENNA = "#e9c46a"
MUTED = "#8b93a7"


def draw_nova_bot(
    canvas: tk.Canvas,
    cx: float,
    cy: float,
    *,
    scale: float = 1.0,
    mood: str = "idle",
    tags: Tuple[str, ...] = ("mascot",),
    blink_phase: float = 0.0,
) -> None:
    """Draw a small friendly robot centered at (cx, cy)."""
    s = max(0.5, float(scale))
    tag = tags

    def o(x1, y1, x2, y2, **kw):
        canvas.create_oval(cx + x1 * s, cy + y1 * s, cx + x2 * s, cy + y2 * s, tags=tag, **kw)

    def r(x1, y1, x2, y2, **kw):
        canvas.create_rectangle(cx + x1 * s, cy + y1 * s, cx + x2 * s, cy + y2 * s, tags=tag, **kw)

    def l(*coords, **kw):
        pts = []
        for i in range(0, len(coords), 2):
            pts.extend([cx + coords[i] * s, cy + coords[i + 1] * s])
        canvas.create_line(*pts, tags=tag, **kw)

    def poly(*coords, **kw):
        pts = []
        for i in range(0, len(coords), 2):
            pts.extend([cx + coords[i] * s, cy + coords[i + 1] * s])
        canvas.create_polygon(*pts, tags=tag, smooth=True, **kw)

    # Soft ground shadow
    o(-22, 28, 22, 38, fill="#151820", outline="")

    # Antenna
    l(0, -34, 0, -44, fill=ANTENNA, width=max(2, int(2 * s)))
    tip = GLOW if mood in {"listening", "thinking"} else ANTENNA
    o(-5, -52, 5, -42, fill=tip, outline="")
    if mood in {"listening", "thinking"}:
        ring = 6 + 2 * abs(math.sin(blink_phase * 3.0))
        o(-ring, -52 - ring * 0.3, ring, -42 + ring * 0.2, outline=GLOW, width=1)

    # Ears / side bolts
    o(-34, -8, -22, 8, fill=SHELL_DARK, outline="")
    o(22, -8, 34, 8, fill=SHELL_DARK, outline="")

    # Head shell
    o(-28, -30, 28, 22, fill=SHELL, outline="")
    o(-24, -26, 24, 16, fill=SHELL_DARK, outline="")

    # Face plate
    o(-20, -20, 20, 12, fill=FACE, outline="")

    # Eyes by mood
    eye_y = -6
    if mood == "thinking":
        # Looking up-right a bit
        o(-12, eye_y - 5, -4, eye_y + 5, fill=EYE, outline="")
        o(6, eye_y - 7, 14, eye_y + 3, fill=EYE, outline="")
        o(-10, eye_y - 3, -6, eye_y + 1, fill="white", outline="")
        o(8, eye_y - 5, 12, eye_y - 1, fill="white", outline="")
    elif mood == "listening":
        # Wide happy eyes
        o(-13, eye_y - 6, -3, eye_y + 6, fill=EYE, outline="")
        o(3, eye_y - 6, 13, eye_y + 6, fill=EYE, outline="")
        o(-11, eye_y - 4, -7, eye_y, fill="white", outline="")
        o(5, eye_y - 4, 9, eye_y, fill="white", outline="")
    elif mood == "ok":
        # Crescent smile-eyes
        l(-12, eye_y, -8, eye_y - 4, -4, eye_y, fill=EYE, width=max(2, int(2.2 * s)))
        l(4, eye_y, 8, eye_y - 4, 12, eye_y, fill=EYE, width=max(2, int(2.2 * s)))
    elif mood == "bad":
        # X eyes
        l(-12, eye_y - 5, -4, eye_y + 5, fill=EYE, width=max(2, int(2 * s)))
        l(-12, eye_y + 5, -4, eye_y - 5, fill=EYE, width=max(2, int(2 * s)))
        l(4, eye_y - 5, 12, eye_y + 5, fill=EYE, width=max(2, int(2 * s)))
        l(4, eye_y + 5, 12, eye_y - 5, fill=EYE, width=max(2, int(2 * s)))
    else:
        # Soft blinkable dots
        open_amt = 1.0 if (blink_phase % 4.0) > 0.18 else 0.15
        h = 5 * open_amt
        o(-12, eye_y - h, -4, eye_y + h, fill=EYE, outline="")
        o(4, eye_y - h, 12, eye_y + h, fill=EYE, outline="")
        if open_amt > 0.5:
            o(-10, eye_y - 3, -7, eye_y, fill="white", outline="")
            o(6, eye_y - 3, 9, eye_y, fill="white", outline="")

    # Cheeks
    o(-18, 0, -10, 6, fill=CHEEK, outline="")
    o(10, 0, 18, 6, fill=CHEEK, outline="")

    # Mouth
    if mood == "listening":
        o(-6, 2, 6, 10, fill=EYE, outline="")
        o(-4, 3, 4, 8, fill=FACE, outline="")
    elif mood == "bad":
        l(-8, 8, 0, 4, 8, 8, fill=EYE, width=max(2, int(2 * s)))
    elif mood == "ok":
        l(-8, 4, 0, 9, 8, 4, fill=EYE, width=max(2, int(2 * s)))
    else:
        l(-7, 5, 7, 5, fill=MUTED, width=max(2, int(2 * s)))

    # Body
    r(-18, 18, 18, 36, fill=SHELL, outline="")
    r(-14, 22, 14, 32, fill=SHELL_DARK, outline="")
    # Chest light
    chest = GLOW if mood in {"listening", "thinking", "ok"} else "#4db6a9"
    o(-5, 24, 5, 34, fill=chest, outline="")

    # Arms
    o(-28, 20, -18, 30, fill=SHELL_DARK, outline="")
    o(18, 20, 28, 30, fill=SHELL_DARK, outline="")
