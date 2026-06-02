import math
import os
import time
import cv2
import numpy as np
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from fashion_advisor.product_search import Product

# Load peace sign image once (RGBA so we can alpha-blend it)
_PEACE_IMG_PATH = os.path.join(
    os.path.dirname(__file__), "..", "peace_sign_transparent.png"
)
_PEACE_IMG: np.ndarray | None = cv2.imread(_PEACE_IMG_PATH, cv2.IMREAD_UNCHANGED)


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
        frame,
        msg,
        (PADDING, h - bar_h + 24),
        FONT,
        0.55,
        color,
        LINE_THICKNESS,
        cv2.LINE_AA,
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
        frame,
        "AI Fashion Advisor",
        (panel_x + PADDING, 28),
        FONT,
        0.65,
        ACCENT_COLOR,
        1,
        cv2.LINE_AA,
    )
    cv2.line(frame, (panel_x + PADDING, 38), (w - PADDING, 38), (60, 60, 60), 1)

    # Parse and render lines
    y = 38 + LINE_HEIGHT
    max_chars = (PANEL_WIDTH - 2 * PADDING) // 8  # approx chars that fit

    section_keywords = {
        "Clothing Items:",
        "Colors:",
        "Style:",
        "Rating:",
        "Suggestions:",
    }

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
                frame,
                wrapped,
                (panel_x + PADDING, y),
                FONT,
                scale,
                color,
                thickness,
                cv2.LINE_AA,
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
    hovered_idx: int | None = None,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """
    Draw hovering product cards in the bottom-left corner.
    Returns (frame, hit_boxes) where hit_boxes is a list of (x1,y1,x2,y2) per card.
    """
    if not products:
        return frame, []

    h, w = frame.shape[:2]
    now = time.time()
    elapsed = now - appeared_at
    ease = _ease_out_cubic(elapsed / SLIDE_DURATION)

    total_stack_h = len(products) * (CARD_H + CARD_MARGIN)
    slide_offset = int((1.0 - ease) * (total_stack_h + 40))
    hint_bar_h = 36
    hit_boxes: list[tuple[int, int, int, int]] = []

    for i, product in enumerate(products):
        bob = int(4 * math.sin(now * 1.8 + i * 1.4))
        base_y = h - hint_bar_h - CARD_MARGIN - (i + 1) * (CARD_H + CARD_MARGIN)
        y1 = base_y + slide_offset + bob
        x1 = CARD_MARGIN
        x2 = x1 + CARD_W
        y2 = y1 + CARD_H

        hit_boxes.append((x1, y1, x2, y2))

        if y2 <= 0 or y1 >= h:
            continue

        is_hovered = hovered_idx == i
        border_color = ACCENT_COLOR if is_hovered else (65, 65, 65)

        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (18, 18, 18), -1)
        cv2.addWeighted(overlay, 0.86, frame, 0.14, 0, frame)
        cv2.rectangle(frame, (x1, y1), (x1 + 3, y2), ACCENT_COLOR, -1)
        cv2.rectangle(
            frame, (x1, y1), (x2, y2), border_color, 1 if not is_hovered else 2
        )

        tx, ty = x1 + 12, y1 + (CARD_H - THUMB_SIZE) // 2
        if (
            product.thumbnail is not None
            and ty >= 0
            and ty + THUMB_SIZE <= h
            and tx >= 0
            and tx + THUMB_SIZE <= w
        ):
            frame[ty : ty + THUMB_SIZE, tx : tx + THUMB_SIZE] = product.thumbnail
        else:
            cv2.rectangle(
                frame, (tx, ty), (tx + THUMB_SIZE, ty + THUMB_SIZE), (45, 45, 45), -1
            )
            cv2.putText(
                frame, "?", (tx + 32, ty + 48), FONT, 1.0, (90, 90, 90), 1, cv2.LINE_AA
            )

        text_x = tx + THUMB_SIZE + 10
        title_lines = _wrap_text(product.title, 22)
        for j, line in enumerate(title_lines[:2]):
            cv2.putText(
                frame,
                line,
                (text_x, y1 + 24 + j * 19),
                FONT,
                0.46,
                TEXT_COLOR,
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            frame,
            product.price,
            (text_x, y1 + 66),
            FONT,
            0.68,
            ACCENT_COLOR,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            product.store,
            (text_x, y1 + 88),
            FONT,
            0.40,
            (130, 130, 130),
            1,
            cv2.LINE_AA,
        )

    return frame, hit_boxes


def draw_expanded_card(frame: np.ndarray, product) -> np.ndarray:
    """Render a large centered card with full product info and dimmed background."""
    h, w = frame.shape[:2]

    # Dim background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    card_w, card_h = 600, 320
    x1 = (w - card_w) // 2
    y1 = (h - card_h) // 2
    x2, y2 = x1 + card_w, y1 + card_h

    # Card background + accent bar + border
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.95, frame, 0.05, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y1 + 4), ACCENT_COLOR, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 80, 80), 1)

    # Large thumbnail
    LARGE_THUMB = 180
    tx = x1 + 20
    ty = y1 + (card_h - LARGE_THUMB) // 2
    if (
        product.thumbnail is not None
        and ty >= 0
        and ty + LARGE_THUMB <= h
        and tx >= 0
        and tx + LARGE_THUMB <= w
    ):
        large = cv2.resize(product.thumbnail, (LARGE_THUMB, LARGE_THUMB))
        frame[ty : ty + LARGE_THUMB, tx : tx + LARGE_THUMB] = large
    else:
        cv2.rectangle(
            frame, (tx, ty), (tx + LARGE_THUMB, ty + LARGE_THUMB), (45, 45, 45), -1
        )

    # ── Text column ──────────────────────────────────────────────
    tx2 = tx + LARGE_THUMB + 20
    cy = y1 + 28

    # Title (up to 3 lines)
    for line in _wrap_text(product.title, 28)[:3]:
        cv2.putText(frame, line, (tx2, cy), FONT, 0.56, TEXT_COLOR, 1, cv2.LINE_AA)
        cy += 22

    cy += 6
    cv2.line(frame, (tx2, cy), (x2 - 16, cy), (55, 55, 55), 1)
    cy += 16

    # Price (large + accent)
    cv2.putText(
        frame, product.price, (tx2, cy), FONT, 0.95, ACCENT_COLOR, 2, cv2.LINE_AA
    )
    cy += 30

    # Store
    if product.store:
        cv2.putText(
            frame,
            f"Sold by  {product.store}",
            (tx2, cy),
            FONT,
            0.45,
            (160, 160, 160),
            1,
            cv2.LINE_AA,
        )
        cy += 20

    # Delivery
    if product.delivery:
        cv2.putText(
            frame,
            product.delivery,
            (tx2, cy),
            FONT,
            0.44,
            (100, 180, 100),
            1,
            cv2.LINE_AA,
        )
        cy += 20

    # Rating + reviews
    if product.rating:
        stars = _star_string(product.rating)
        rating_line = f"{stars}  {product.rating}"
        if product.reviews:
            rating_line += f"  ({product.reviews})"
        cv2.putText(
            frame, rating_line, (tx2, cy), FONT, 0.44, (200, 170, 80), 1, cv2.LINE_AA
        )
        cy += 20

    # Snippet
    if product.snippet:
        cy += 4
        for line in _wrap_text(product.snippet, 38)[:2]:
            cv2.putText(
                frame, line, (tx2, cy), FONT, 0.38, (140, 140, 140), 1, cv2.LINE_AA
            )
            cy += 16

    # Dismiss hint
    cv2.putText(
        frame,
        "Make a fist  to close",
        (x1 + 16, y2 - 12),
        FONT,
        0.40,
        (90, 90, 90),
        1,
        cv2.LINE_AA,
    )
    return frame


def _star_string(rating_str: str) -> str:
    """Convert a numeric rating string like '4.5' into filled/empty star chars."""
    try:
        val = float(rating_str)
        filled = round(val)
        return "*" * filled + "-" * (5 - filled)
    except ValueError:
        return ""


def draw_fingertip_cursor(
    frame: np.ndarray,
    fingertip: tuple[int, int],
    dwell_progress: float = 0.0,
) -> np.ndarray:
    """
    Draw a small cursor dot at the fingertip.
    dwell_progress 0.0–1.0 draws an arc showing how close to triggering.
    """
    x, y = fingertip
    RADIUS = 14

    cv2.circle(frame, (x, y), RADIUS, (30, 30, 30), -1)
    cv2.circle(frame, (x, y), RADIUS, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 4, ACCENT_COLOR, -1, cv2.LINE_AA)

    if dwell_progress > 0:
        angle = int(360 * dwell_progress)
        cv2.ellipse(
            frame,
            (x, y),
            (RADIUS, RADIUS),
            -90,
            0,
            angle,
            ACCENT_COLOR,
            2,
            cv2.LINE_AA,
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
        color = (0, 165, 255)  # amber — cooling down
        label = f"Ready in {cooldown_remaining:.1f}s"
    elif peace_detected:
        color = ACCENT_COLOR  # green — detected
        label = "Peace sign detected!"
    else:
        color = (80, 80, 80)  # grey — idle
        label = "Show peace sign"

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

    # Coloured dot
    cv2.circle(frame, (x1 + 14, y1 + pill_h // 2), 5, color, -1)

    cv2.putText(
        frame,
        label,
        (x1 + 26, y1 + 22),
        FONT,
        0.42,
        color,
        1,
        cv2.LINE_AA,
    )
    return frame


def draw_welcome_overlay(frame: np.ndarray) -> np.ndarray:
    """
    Full-frame welcome screen shown before the first analysis.
    Semi-transparent dark background so the webcam feed bleeds through.
    Disappears as soon as analysis starts.
    """
    h, w = frame.shape[:2]

    # Dark vignette — keep camera feed visible underneath
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.60, frame, 0.40, 0, frame)

    cx, cy = w // 2, h // 2 - 60

    # ── Peace-sign image ─────────────────────────────────────────
    img_w, img_h = 200, 260
    if _PEACE_IMG is not None:
        img = cv2.resize(_PEACE_IMG, (img_w, img_h))
        ix = cx - img_w // 2
        iy = cy - img_h // 2
        if img.shape[2] == 4:
            alpha = img[:, :, 3:4] / 255.0
            roi = frame[iy : iy + img_h, ix : ix + img_w]
            frame[iy : iy + img_h, ix : ix + img_w] = (
                img[:, :, :3] * alpha + roi * (1 - alpha)
            ).astype(np.uint8)
        else:
            frame[iy : iy + img_h, ix : ix + img_w] = img

    # ── Title ────────────────────────────────────────────────────
    title = "AI Fashion Advisor"
    (tw, _), _ = cv2.getTextSize(title, FONT, 1.0, 2)
    cv2.putText(
        frame,
        title,
        ((w - tw) // 2, cy + 110),
        FONT,
        1.0,
        ACCENT_COLOR,
        2,
        cv2.LINE_AA,
    )

    # ── Instruction ──────────────────────────────────────────────
    inst = "Show a peace sign  to get started"
    (iw, _), _ = cv2.getTextSize(inst, FONT, 0.58, 1)
    cv2.putText(
        frame,
        inst,
        ((w - iw) // 2, cy + 148),
        FONT,
        0.58,
        TEXT_COLOR,
        1,
        cv2.LINE_AA,
    )

    return frame


_OUTFIT_THUMB_W = 100
_OUTFIT_THUMB_H = 130
_OUTFIT_MARGIN = 10
_OUTFIT_BORDER = 2
_OUTFIT_CARD_H = _OUTFIT_THUMB_H + _OUTFIT_BORDER * 2


def draw_outfit_thumbnails(
    frame: np.ndarray,
    outfits: list,
    hovered_idx: int | None = None,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """
    Draw the 3 most-recent saved outfit thumbnails in the top-left corner.
    Returns (frame, hit_boxes) — one (x1,y1,x2,y2) per outfit.
    """
    if not outfits:
        return frame, []

    h, w = frame.shape[:2]
    hit_boxes: list[tuple[int, int, int, int]] = []

    for i, outfit in enumerate(outfits):
        x1 = _OUTFIT_MARGIN + i * (
            _OUTFIT_THUMB_W + _OUTFIT_BORDER * 2 + _OUTFIT_MARGIN
        )
        y1 = _OUTFIT_MARGIN
        x2 = x1 + _OUTFIT_THUMB_W + _OUTFIT_BORDER * 2
        y2 = y1 + _OUTFIT_CARD_H

        hit_boxes.append((x1, y1, x2, y2))

        is_hovered = hovered_idx == i
        border_col = ACCENT_COLOR if is_hovered else (70, 70, 70)

        # Border rectangle
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y1 + _OUTFIT_THUMB_H + _OUTFIT_BORDER * 2),
            border_col,
            _OUTFIT_BORDER,
        )

        # Thumbnail
        ix = x1 + _OUTFIT_BORDER
        iy = y1 + _OUTFIT_BORDER
        if (
            outfit.thumbnail is not None
            and iy + _OUTFIT_THUMB_H <= h
            and ix + _OUTFIT_THUMB_W <= w
        ):
            frame[iy : iy + _OUTFIT_THUMB_H, ix : ix + _OUTFIT_THUMB_W] = (
                outfit.thumbnail
            )
        else:
            cv2.rectangle(
                frame,
                (ix, iy),
                (ix + _OUTFIT_THUMB_W, iy + _OUTFIT_THUMB_H),
                (40, 40, 40),
                -1,
            )

        # Rating badge — top-right corner of the thumbnail
        rating_text = outfit.rating if outfit.rating else "N/A"
        (tw, th), _ = cv2.getTextSize(rating_text, FONT, 0.38, 1)
        badge_pad = 3
        bx1 = ix + _OUTFIT_THUMB_W - tw - badge_pad * 2 - 1
        by1 = iy + 1
        bx2 = ix + _OUTFIT_THUMB_W - 1
        by2 = by1 + th + badge_pad * 2
        ov = frame.copy()
        cv2.rectangle(ov, (bx1, by1), (bx2, by2), (10, 10, 10), -1)
        cv2.addWeighted(ov, 0.75, frame, 0.25, 0, frame)
        cv2.putText(
            frame,
            rating_text,
            (bx1 + badge_pad, by2 - badge_pad),
            FONT,
            0.38,
            ACCENT_COLOR,
            1,
            cv2.LINE_AA,
        )

    return frame, hit_boxes


def draw_expanded_outfit(frame: np.ndarray, outfit) -> np.ndarray:
    """Render a large centered card showing a saved outfit photo."""
    import datetime

    h, w = frame.shape[:2]

    # Dim background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    card_w = min(740, w - 40)
    card_h = min(500, h - 40)
    x1 = (w - card_w) // 2
    y1 = (h - card_h) // 2
    x2, y2 = x1 + card_w, y1 + card_h

    # Card background + accent bar + border
    ov2 = frame.copy()
    cv2.rectangle(ov2, (x1, y1), (x2, y2), (18, 18, 18), -1)
    cv2.addWeighted(ov2, 0.95, frame, 0.05, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y1 + 4), ACCENT_COLOR, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 80, 80), 1)

    # Load full-res image from disk for maximum clarity
    img_src = cv2.imread(outfit.filepath) if outfit.filepath else None
    if img_src is None:
        img_src = outfit.thumbnail  # fallback to thumbnail

    IMG_H = card_h - 28
    IMG_W = int(IMG_H * 0.82)  # portrait ratio, wider for clarity
    ix, iy = x1 + 16, y1 + 14

    if img_src is not None and iy + IMG_H <= h and ix + IMG_W <= w:
        large = cv2.resize(img_src, (IMG_W, IMG_H))
        cv2.rectangle(
            frame, (ix - 2, iy - 2), (ix + IMG_W + 2, iy + IMG_H + 2), ACCENT_COLOR, 2
        )
        frame[iy : iy + IMG_H, ix : ix + IMG_W] = large
    else:
        cv2.rectangle(frame, (ix, iy), (ix + IMG_W, iy + IMG_H), (45, 45, 45), -1)

    # Text column
    tx = ix + IMG_W + 20
    cy = y1 + 36

    cv2.putText(
        frame, "Saved Outfit", (tx, cy), FONT, 0.68, ACCENT_COLOR, 1, cv2.LINE_AA
    )
    cy += 30
    cv2.line(frame, (tx, cy), (x2 - 16, cy), (55, 55, 55), 1)
    cy += 22

    rating_label = outfit.rating if outfit.rating else "N/A"
    cv2.putText(
        frame,
        f"Rating:  {rating_label}",
        (tx, cy),
        FONT,
        0.62,
        TEXT_COLOR,
        1,
        cv2.LINE_AA,
    )
    cy += 30

    dt = datetime.datetime.fromtimestamp(outfit.timestamp).strftime("%b %d, %Y  %H:%M")
    cv2.putText(frame, dt, (tx, cy), FONT, 0.44, (130, 130, 130), 1, cv2.LINE_AA)

    cv2.putText(
        frame,
        "Make a fist  to close",
        (x1 + 16, y2 - 12),
        FONT,
        0.40,
        (90, 90, 90),
        1,
        cv2.LINE_AA,
    )
    return frame


def draw_thumbsup_countdown(
    frame: np.ndarray,
    progress: float,
    done_label: str = "Saving...",
    hint: str = "Keep thumb up till save is done",
    bar_color: tuple = ACCENT_COLOR,
) -> np.ndarray:
    """
    Generic 3-second hold countdown overlay.
    progress: 0.0–1.0.
    """
    if progress <= 0:
        return frame

    h, w = frame.shape[:2]
    box_w, box_h = 360, 130
    x1 = (w - box_w) // 2
    y1 = h // 2 - box_h - 20
    x2, y2 = x1 + box_w, y1 + box_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y1 + 3), bar_color, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 70, 70), 1)

    # Countdown number
    seconds_left = max(1, 3 - int(progress * 3))
    count_str = str(seconds_left) if progress < 1.0 else done_label
    (cw, _), _ = cv2.getTextSize(count_str, FONT, 1.6, 2)
    cv2.putText(
        frame,
        count_str,
        ((w - cw) // 2, y1 + 72),
        FONT,
        1.6,
        bar_color,
        2,
        cv2.LINE_AA,
    )

    # Instruction line
    (hw, _), _ = cv2.getTextSize(hint, FONT, 0.46, 1)
    cv2.putText(
        frame,
        hint,
        ((w - hw) // 2, y1 + 108),
        FONT,
        0.46,
        TEXT_COLOR,
        1,
        cv2.LINE_AA,
    )

    # Progress bar
    bar_x1, bar_y = x1 + 16, y2 - 14
    bar_w = box_w - 32
    cv2.rectangle(frame, (bar_x1, bar_y), (bar_x1 + bar_w, bar_y + 6), (50, 50, 50), -1)
    cv2.rectangle(
        frame,
        (bar_x1, bar_y),
        (bar_x1 + int(bar_w * progress), bar_y + 6),
        ACCENT_COLOR,
        -1,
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
        frame,
        "Analyzing your outfit...",
        (x1 + 20, y1 + 38),
        FONT,
        0.7,
        ACCENT_COLOR,
        1,
        cv2.LINE_AA,
    )
    return frame
