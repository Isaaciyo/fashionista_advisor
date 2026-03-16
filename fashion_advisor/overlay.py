import math
import time
import cv2
import numpy as np
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from fashion_advisor.product_search import Product


PANEL_COLOR = (20, 20, 20)
TEXT_COLOR = (230, 230, 230)
ACCENT_COLOR = (0, 200, 120)
ERROR_COLOR = (60, 60, 220)
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.52
LINE_THICKNESS = 1
LINE_HEIGHT = 22
PANEL_WIDTH = 420
PADDING = 14


def _wrap_text(text: str, max_chars: int) -> list[str]:
    """Wrap a single line of text to fit within max_chars per line."""
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        if len(current) + len(word) + 1 <= max_chars:
            current = f"{current} {word}".strip()
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


def draw_hint_bar(frame: np.ndarray, analyzing: bool) -> np.ndarray:
    """Draw a semi-transparent hint bar at the bottom of the frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    bar_h = 36
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    if analyzing:
        msg = "Analyzing outfit...  Please wait."
        color = ACCENT_COLOR
    else:
        msg = "Show  peace sign  to analyze    |    Press  Q  to quit"
        color = TEXT_COLOR

    cv2.putText(
        frame, msg,
        (PADDING, h - bar_h + 24),
        FONT, 0.55, color, LINE_THICKNESS, cv2.LINE_AA,
    )
    return frame


def draw_results_panel(frame: np.ndarray, analysis_text: str) -> np.ndarray:
    """Overlay a side panel with the Gemini analysis results."""
    h, w = frame.shape[:2]
    panel_x = w - PANEL_WIDTH

    # Semi-transparent dark panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x, 0), (w, h), PANEL_COLOR, -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    # Accent top bar
    cv2.rectangle(frame, (panel_x, 0), (w, 4), ACCENT_COLOR, -1)

    # Title
    cv2.putText(
        frame, "AI Fashion Advisor",
        (panel_x + PADDING, 28),
        FONT, 0.65, ACCENT_COLOR, 1, cv2.LINE_AA,
    )
    cv2.line(frame, (panel_x + PADDING, 38), (w - PADDING, 38), (60, 60, 60), 1)

    # Parse and render lines
    y = 38 + LINE_HEIGHT
    max_chars = (PANEL_WIDTH - 2 * PADDING) // 8  # approx chars that fit

    section_keywords = {"Clothing Items:", "Colors:", "Style:", "Rating:", "Suggestions:"}

    for raw_line in analysis_text.splitlines():
        line = raw_line.rstrip()
        if not line:
            y += LINE_HEIGHT // 2
            continue

        is_section = any(line.startswith(kw) for kw in section_keywords)
        color = ACCENT_COLOR if is_section else TEXT_COLOR
        scale = 0.55 if is_section else FONT_SCALE
        thickness = 1

        for wrapped in _wrap_text(line, max_chars):
            if y > h - 50:
                break
            cv2.putText(
                frame, wrapped,
                (panel_x + PADDING, y),
                FONT, scale, color, thickness, cv2.LINE_AA,
            )
            y += LINE_HEIGHT

    return frame


CARD_W = 310
CARD_H = 104
CARD_MARGIN = 12
THUMB_SIZE = 80
SLIDE_DURATION = 0.6  # seconds for slide-in animation


def _ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


def draw_product_cards(
    frame: np.ndarray,
    products: list,
    appeared_at: float,
) -> np.ndarray:
    """
    Draw hovering product cards in the bottom-left corner.

    appeared_at: time.time() value when products first became available.
                 Used to drive the slide-in and bob animations.
    """
    if not products:
        return frame

    h, w = frame.shape[:2]
    now = time.time()
    elapsed = now - appeared_at
    ease = _ease_out_cubic(elapsed / SLIDE_DURATION)

    # How far off-screen cards start (slides up from below)
    total_stack_h = len(products) * (CARD_H + CARD_MARGIN)
    slide_offset = int((1.0 - ease) * (total_stack_h + 40))

    # Hint bar height so cards don't overlap it
    hint_bar_h = 36

    for i, product in enumerate(products):
        # Bob: each card has a slightly different phase
        bob = int(4 * math.sin(now * 1.8 + i * 1.4))

        # Stack upward from the bottom
        base_y = h - hint_bar_h - CARD_MARGIN - (i + 1) * (CARD_H + CARD_MARGIN)
        y1 = base_y + slide_offset + bob
        x1 = CARD_MARGIN
        x2 = x1 + CARD_W
        y2 = y1 + CARD_H

        # Skip if fully off-screen
        if y2 <= 0 or y1 >= h:
            continue

        # Semi-transparent card background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (18, 18, 18), -1)
        cv2.addWeighted(overlay, 0.86, frame, 0.14, 0, frame)

        # Accent left border
        cv2.rectangle(frame, (x1, y1), (x1 + 3, y2), ACCENT_COLOR, -1)

        # Card border
        cv2.rectangle(frame, (x1, y1), (x2, y2), (65, 65, 65), 1)

        # Thumbnail
        tx, ty = x1 + 12, y1 + (CARD_H - THUMB_SIZE) // 2
        if (
            product.thumbnail is not None
            and ty >= 0 and ty + THUMB_SIZE <= h
            and tx >= 0 and tx + THUMB_SIZE <= w
        ):
            frame[ty : ty + THUMB_SIZE, tx : tx + THUMB_SIZE] = product.thumbnail
        else:
            cv2.rectangle(
                frame, (tx, ty), (tx + THUMB_SIZE, ty + THUMB_SIZE), (45, 45, 45), -1
            )
            cv2.putText(
                frame, "?", (tx + 32, ty + 48),
                FONT, 1.0, (90, 90, 90), 1, cv2.LINE_AA,
            )

        # Text area
        text_x = tx + THUMB_SIZE + 10
        title_lines = _wrap_text(product.title, 22)
        for j, line in enumerate(title_lines[:2]):
            cv2.putText(
                frame, line,
                (text_x, y1 + 24 + j * 19),
                FONT, 0.46, TEXT_COLOR, 1, cv2.LINE_AA,
            )
        cv2.putText(
            frame, product.price,
            (text_x, y1 + 66),
            FONT, 0.68, ACCENT_COLOR, 1, cv2.LINE_AA,
        )
        cv2.putText(
            frame, product.store,
            (text_x, y1 + 88),
            FONT, 0.40, (130, 130, 130), 1, cv2.LINE_AA,
        )

    return frame


def draw_gesture_indicator(
    frame: np.ndarray, peace_detected: bool, cooldown_remaining: float
) -> np.ndarray:
    """
    Top-right pill showing gesture status:
      - Grey  = no hand / no gesture
      - Green = peace sign detected (ready to trigger)
      - Amber = cooldown active (shows remaining seconds)
    """
    h, w = frame.shape[:2]
    pill_w, pill_h = 180, 34
    x1 = w - pill_w - 12
    y1 = 12
    x2, y2 = x1 + pill_w, y1 + pill_h

    if cooldown_remaining > 0:
        color = (0, 165, 255)   # amber — cooling down
        label = f"Ready in {cooldown_remaining:.1f}s"
    elif peace_detected:
        color = ACCENT_COLOR    # green — detected
        label = "Peace sign detected!"
    else:
        color = (80, 80, 80)    # grey — idle
        label = "Show peace sign"

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

    # Coloured dot
    cv2.circle(frame, (x1 + 14, y1 + pill_h // 2), 5, color, -1)

    cv2.putText(
        frame, label,
        (x1 + 26, y1 + 22),
        FONT, 0.42, color, 1, cv2.LINE_AA,
    )
    return frame


def draw_analyzing_indicator(frame: np.ndarray) -> np.ndarray:
    """Show a centered 'Analyzing...' overlay while waiting for Gemini."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    box_w, box_h = 320, 60
    x1 = (w - box_w) // 2
    y1 = (h - box_h) // 2
    cv2.rectangle(overlay, (x1, y1), (x1 + box_w, y1 + box_h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    cv2.putText(
        frame, "Analyzing your outfit...",
        (x1 + 20, y1 + 38),
        FONT, 0.7, ACCENT_COLOR, 1, cv2.LINE_AA,
    )
    return frame
