from __future__ import annotations

import math
from typing import TextIO

EMPTY_LEFT = "\uee00"
EMPTY_MIDDLE = "\uee01"
EMPTY_RIGHT = "\uee02"
FILLED_LEFT = "\uee03"
FILLED_MIDDLE = "\uee04"
FILLED_RIGHT = "\uee05"
SPINNER_FRAMES = (
    "\uee06",
    "\uee07",
    "\uee08",
    "\uee09",
    "\uee0a",
    "\uee0b",
)


def _validate(progress: float, width: int) -> float:
    if not isinstance(width, int) or isinstance(width, bool) or width < 2:
        raise ValueError("progress bar width must be an integer of at least 2")
    progress = float(progress)
    if not math.isfinite(progress) or not 0.0 <= progress <= 1.0:
        raise ValueError("progress must be a finite ratio between 0.0 and 1.0")
    return progress


def render_bar(progress: float, width: int) -> str:
    """Return a fixed-width bar using the Fira Code v6.2+ PUA glyph mapping."""
    progress = _validate(progress, width)
    middle_slots = width - 2
    filled_middle = int(progress * middle_slots)

    left = FILLED_LEFT if progress > 0.0 else EMPTY_LEFT
    right = FILLED_RIGHT if progress >= 1.0 else EMPTY_RIGHT
    middle = FILLED_MIDDLE * filled_middle + EMPTY_MIDDLE * (
        middle_slots - filled_middle
    )
    return left + middle + right


def render_progress(
    progress: float,
    width: int,
    *,
    frame: int = 0,
    label: str = "",
    completed: int | None = None,
    total: int | None = None,
) -> str:
    """Return one carriage-return-updated progress line, including percent and spinner."""
    progress = _validate(progress, width)
    if (completed is None) != (total is None):
        raise ValueError("completed and total must be provided together")
    if total is not None and (total < 0 or completed < 0 or completed > total):
        raise ValueError("invalid completed/total counts")

    prefix = f"{label} " if label else ""
    count = f" {completed}/{total}" if total is not None else ""
    spinner = SPINNER_FRAMES[frame % len(SPINNER_FRAMES)]
    return f"\r{prefix}{render_bar(progress, width)}{count} {progress:6.1%} {spinner}"


def write_progress(
    terminal: TextIO,
    progress: float,
    width: int,
    *,
    frame: int = 0,
    label: str = "",
    completed: int | None = None,
    total: int | None = None,
) -> None:
    """Write and flush one progress update to an already-selected terminal."""
    terminal.write(
        render_progress(
            progress,
            width,
            frame=frame,
            label=label,
            completed=completed,
            total=total,
        )
    )
    terminal.flush()
