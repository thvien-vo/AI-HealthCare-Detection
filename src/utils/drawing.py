"""Shared overlay drawing helpers used by all detector classes.

All coordinates are computed relative to the actual frame dimensions
(``h, w = frame.shape[:2]``) so overlays remain correct regardless of the
configured camera resolution.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_REGION_FONT = cv2.FONT_HERSHEY_DUPLEX
_DEBUG_FONT = cv2.FONT_HERSHEY_SIMPLEX
_LINE_SPACING_PX = 22


def _region_band(h: int, region: str) -> tuple[int, int]:
    """Return the (y_start, y_end) pixel band for a named region.

    Args:
        h: Actual frame height in pixels.
        region: One of "top", "middle", "bottom".

    Returns:
        Tuple of (y_start, y_end) pixel coordinates for the band.

    Raises:
        ValueError: If region is not a recognized value.
    """
    if region == "top":
        return 0, 80
    if region == "middle":
        return h // 2 - 40, h // 2 + 40
    if region == "bottom":
        return h - 80, h
    raise ValueError(f"Unknown region '{region}'. Use 'top', 'middle', or 'bottom'.")


def draw_status_bar(
    frame: np.ndarray,
    text: str,
    color: tuple,
    region: str,
    alpha: float = 0.7,
) -> np.ndarray:
    """Draw a semi-transparent status banner in the specified region.

    Args:
        frame: BGR frame to draw onto (modified in place).
        text: Status text to render inside the banner.
        color: BGR color tuple for the text.
        region: One of "top", "middle", "bottom".
        alpha: Opacity of the banner background overlay.

    Returns:
        The frame with the status bar drawn on it.
    """
    h, w = frame.shape[:2]
    y_start, y_end = _region_band(h, region)

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y_start), (w, y_end), (20, 20, 20), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, dst=frame)

    text_y = y_start + (y_end - y_start) // 2 + 10
    cv2.putText(frame, text, (20, text_y), _REGION_FONT, 1.0, color, 2)
    return frame


def draw_alert_border(frame: np.ndarray, color: tuple, thickness: int = 20) -> np.ndarray:
    """Draw a solid colored rectangle border around the entire frame.

    Args:
        frame: BGR frame to draw onto (modified in place).
        color: BGR color tuple for the border.
        thickness: Border thickness in pixels.

    Returns:
        The frame with the border drawn on it.
    """
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, h), color, thickness)
    return frame


def put_debug_text(frame: np.ndarray, lines: list[str], origin: tuple) -> np.ndarray:
    """Render multiple lines of small debug text, spaced 22px apart.

    Args:
        frame: BGR frame to draw onto (modified in place).
        lines: List of text lines to render, top to bottom.
        origin: (x, y) coordinate of the first line's baseline.

    Returns:
        The frame with debug text drawn on it.
    """
    x, y = origin
    for i, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (x, y + i * _LINE_SPACING_PX),
            _DEBUG_FONT,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return frame
