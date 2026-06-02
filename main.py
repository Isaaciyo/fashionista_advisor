"""
AI Fashion Advisor
------------------
Show a peace sign ✌️ to analyze your outfit.
Point at a product card and hold for 1 second to expand it.
Press Q to quit.

Required .env keys:
    GEMINI_API_KEY=your_gemini_key
    SERPAPI_KEY=your_serpapi_key      # optional — omit to skip product cards
    GEMINI_MODEL=gemini-2.5-flash     # optional — overrides the default model
"""

import os
import time
import threading
import cv2

from dotenv import load_dotenv

from fashion_advisor.camera import Camera
from fashion_advisor.gemini_client import configure_gemini, analyze_outfit
from fashion_advisor.gesture import GestureDetector
from fashion_advisor.product_search import (
    extract_gender,
    extract_suggestions,
    fetch_products_for_suggestions,
)
from fashion_advisor.outfit_storage import (
    SavedOutfit,
    load_recent_outfits,
    save_outfit,
    delete_outfit,
)
from fashion_advisor.overlay import (
    draw_hint_bar,
    draw_results_panel,
    draw_analyzing_indicator,
    draw_product_cards,
    draw_expanded_card,
    draw_fingertip_cursor,
    draw_gesture_indicator,
    draw_welcome_overlay,
    draw_outfit_thumbnails,
    draw_expanded_outfit,
    draw_thumbsup_countdown,
)
from fashion_advisor.voice import (
    VoiceAdvisor,
    format_analysis_speech,
    format_products_speech,
)

load_dotenv()

WINDOW_TITLE = "AI Fashion Advisor"
DWELL_TIME = 1.0  # seconds finger must hover over a card to expand it


def _extract_rating(text: str) -> str:
    """Pull the Rating line out of Gemini's response, e.g. '7/10'."""
    if not text:
        return "N/A"
    lines = text.splitlines()
    for i, line in enumerate(lines):
        s = line.strip()
        if s.lower().startswith("rating:"):
            val = s[7:].strip()
            if val:
                return val
            # value might be on the next line
            if i + 1 < len(lines):
                return lines[i + 1].strip() or "N/A"
    return "N/A"


def _trigger_analysis(frame, state, lock, voice, serpapi_key):
    voice.stop()
    captured = frame.copy()
    with lock:
        state["analyzing"] = True
        state["result"] = None
        state["error"] = None
        state["products"] = []
        state["products_appeared_at"] = None
        state["expanded_product"] = None
    threading.Thread(
        target=_run_analysis,
        args=(captured, state, lock, voice, serpapi_key),
        daemon=True,
    ).start()


def _run_analysis(frame, state, lock, voice, serpapi_key):
    try:
        text = analyze_outfit(frame)
        with lock:
            state["result"] = text
            state["error"] = None
            state["products"] = []
            state["products_appeared_at"] = None
        voice.speak(format_analysis_speech(text))

        products = []
        if serpapi_key:
            suggestions = extract_suggestions(text)
            gender = extract_gender(text)
            if suggestions:
                products = fetch_products_for_suggestions(
                    suggestions, serpapi_key, gender
                )
                with lock:
                    state["products"] = products
                    state["products_appeared_at"] = time.time()

        voice.wait()
        if products:
            voice.speak(format_products_speech(products))

    except Exception as exc:
        with lock:
            state["error"] = f"Error: {exc}"
            state["result"] = None
    finally:
        with lock:
            state["analyzing"] = False


def main() -> None:
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        raise EnvironmentError("GEMINI_API_KEY not set. Add it to your .env file.")

    serpapi_key = os.getenv("SERPAPI_KEY")
    configure_gemini(gemini_key)
    voice = VoiceAdvisor()
    gesture = GestureDetector()

    state = {
        "analyzing": False,
        "result": None,
        "error": None,
        "products": [],
        "products_appeared_at": None,
        "expanded_product": None,
    }
    lock = threading.Lock()

    # Outfit thumbnails — main-thread only, no lock needed
    saved_outfits = load_recent_outfits()
    expanded_outfit = None

    # Dwell tracking for product cards (main thread only)
    hover_card_idx: int | None = None
    hover_start: float = 0.0

    # Dwell tracking for outfit thumbnails (main thread only)
    hover_outfit_idx: int | None = None
    hover_outfit_start: float = 0.0

    with Camera() as cam:
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)

        while True:
            raw_frame = cam.read()  # clean copy for saving
            frame = raw_frame.copy()
            triggered, frame = gesture.process(frame)

            with lock:
                analyzing = state["analyzing"]
                result = state["result"]
                error = state["error"]
                products = list(state["products"])
                products_appeared_at = state["products_appeared_at"]
                expanded_product = state["expanded_product"]

            if triggered and not analyzing:
                _trigger_analysis(frame, state, lock, voice, serpapi_key)

            # --- Thumbs-up: save outfit ---
            if gesture.thumbs_saved:
                with lock:
                    current_result = state["result"]
                rating = _extract_rating(current_result)
                outfit = save_outfit(raw_frame, rating)
                saved_outfits = [outfit] + saved_outfits[:2]  # keep 3, newest first

            # --- Welcome screen (before first analysis) ---
            if not analyzing and not result and not error:
                frame = draw_welcome_overlay(frame)

            # --- Side panel ---
            if result:
                frame = draw_results_panel(frame, result)
            elif error:
                frame = draw_results_panel(frame, error)

            # --- Product cards + dwell logic ---
            hit_boxes: list = []
            if products and products_appeared_at is not None:
                frame, hit_boxes = draw_product_cards(
                    frame,
                    products,
                    products_appeared_at,
                    hovered_idx=hover_card_idx,
                )

            fingertip = gesture.fingertip
            dwell_progress = 0.0

            if fingertip and hit_boxes and expanded_product is None:
                fx, fy = fingertip
                pointing_at: int | None = None
                for idx, (x1, y1, x2, y2) in enumerate(hit_boxes):
                    if x1 <= fx <= x2 and y1 <= fy <= y2:
                        pointing_at = idx
                        break

                if pointing_at is not None:
                    if hover_card_idx == pointing_at:
                        elapsed = time.time() - hover_start
                        dwell_progress = min(elapsed / DWELL_TIME, 1.0)
                        if elapsed >= DWELL_TIME:
                            # Expand the card
                            with lock:
                                state["expanded_product"] = products[pointing_at]
                            hover_card_idx = None
                    else:
                        hover_card_idx = pointing_at
                        hover_start = time.time()
                else:
                    hover_card_idx = None

            if gesture.fist_detected:
                if expanded_product is not None:
                    with lock:
                        state["expanded_product"] = None
                elif expanded_outfit is not None:
                    expanded_outfit = None

            if not fingertip:
                hover_card_idx = None
                hover_outfit_idx = None

            # --- Outfit thumbnails + dwell ---
            outfit_hit_boxes: list = []
            if saved_outfits and expanded_product is None and expanded_outfit is None:
                frame, outfit_hit_boxes = draw_outfit_thumbnails(
                    frame, saved_outfits, hovered_idx=hover_outfit_idx
                )

            outfit_dwell_progress = 0.0
            if (
                fingertip
                and outfit_hit_boxes
                and expanded_outfit is None
                and expanded_product is None
            ):
                fx, fy = fingertip
                pointing_outfit: int | None = None
                for idx, (ox1, oy1, ox2, oy2) in enumerate(outfit_hit_boxes):
                    if ox1 <= fx <= ox2 and oy1 <= fy <= oy2:
                        pointing_outfit = idx
                        break

                if pointing_outfit is not None:
                    if hover_outfit_idx == pointing_outfit:
                        elapsed = time.time() - hover_outfit_start
                        outfit_dwell_progress = min(elapsed / DWELL_TIME, 1.0)
                        if elapsed >= DWELL_TIME:
                            expanded_outfit = saved_outfits[pointing_outfit]
                            hover_outfit_idx = None
                    else:
                        hover_outfit_idx = pointing_outfit
                        hover_outfit_start = time.time()
                else:
                    hover_outfit_idx = None

            # --- Three-finger hold: delete most recent outfit ---
            if gesture.three_finger_delete and saved_outfits:
                target = saved_outfits[0]
                delete_outfit(target.filepath)
                saved_outfits = saved_outfits[1:]

            # --- Expanded views ---
            if expanded_product is not None:
                frame = draw_expanded_card(frame, expanded_product)
            elif expanded_outfit is not None:
                frame = draw_expanded_outfit(frame, expanded_outfit)

            # --- Thumbs-up save countdown ---
            if gesture.thumbs_up_progress > 0:
                frame = draw_thumbsup_countdown(frame, gesture.thumbs_up_progress)

            # --- Three-finger delete countdown ---
            if gesture.three_finger_delete_progress > 0 and saved_outfits:
                frame = draw_thumbsup_countdown(
                    frame,
                    gesture.three_finger_delete_progress,
                    done_label="Deleted",
                    hint="Keep three fingers up to delete",
                    bar_color=(60, 60, 220),
                )

            # --- Fingertip cursor ---
            combined_dwell = max(dwell_progress, outfit_dwell_progress)
            if fingertip:
                frame = draw_fingertip_cursor(frame, fingertip, combined_dwell)

            # --- Other overlays ---
            if analyzing:
                frame = draw_analyzing_indicator(frame)

            frame = draw_gesture_indicator(
                frame,
                peace_detected=gesture.peace_detected,
                cooldown_remaining=gesture.cooldown_remaining(),
            )
            frame = draw_hint_bar(frame, analyzing)

            cv2.imshow(WINDOW_TITLE, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and not analyzing:
                _trigger_analysis(frame, state, lock, voice, serpapi_key)

    voice.stop()
    gesture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
