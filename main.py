"""
AI Fashion Advisor
------------------
Show a peace sign ✌️ to analyze your outfit.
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
from fashion_advisor.overlay import (
    draw_hint_bar,
    draw_results_panel,
    draw_analyzing_indicator,
    draw_product_cards,
    draw_gesture_indicator,
)
from fashion_advisor.voice import VoiceAdvisor, format_analysis_speech, format_products_speech

load_dotenv()

WINDOW_TITLE = "AI Fashion Advisor"


def _trigger_analysis(frame, state, lock, voice, serpapi_key):
    """Reset state and launch a background analysis thread."""
    voice.stop()
    captured = frame.copy()
    with lock:
        state["analyzing"] = True
        state["result"] = None
        state["error"] = None
        state["products"] = []
        state["products_appeared_at"] = None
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

        # Fetch products in parallel with the analysis speech
        products = []
        if serpapi_key:
            suggestions = extract_suggestions(text)
            gender = extract_gender(text)
            if suggestions:
                products = fetch_products_for_suggestions(suggestions, serpapi_key, gender)
                with lock:
                    state["products"] = products
                    state["products_appeared_at"] = time.time()

        # Wait for analysis speech to finish before speaking products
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
    }
    lock = threading.Lock()

    with Camera() as cam:
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)

        while True:
            frame = cam.read()

            # Gesture detection (annotates frame in-place with landmarks)
            triggered, frame = gesture.process(frame)

            with lock:
                analyzing = state["analyzing"]
                result = state["result"]
                error = state["error"]
                products = list(state["products"])
                products_appeared_at = state["products_appeared_at"]

            # Trigger analysis on peace sign (or spacebar as fallback)
            if triggered and not analyzing:
                _trigger_analysis(frame, state, lock, voice, serpapi_key)

            # Side panel
            if result:
                frame = draw_results_panel(frame, result)
            elif error:
                frame = draw_results_panel(frame, error)

            # Hovering product cards
            if products and products_appeared_at is not None:
                frame = draw_product_cards(frame, products, products_appeared_at)

            # Overlays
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
            # Spacebar as manual fallback
            if key == ord(" ") and not analyzing:
                _trigger_analysis(frame, state, lock, voice, serpapi_key)

    gesture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
