import re
import subprocess
import threading


# --- Speech formatting ---------------------------------------------------

def format_analysis_speech(analysis_text: str) -> str:
    """Extract the key fields from Gemini's response into a natural spoken sentence."""
    fields = {"style": "", "rating": "", "suggestions": []}
    current = None

    for line in analysis_text.splitlines():
        stripped = line.strip()
        low = stripped.lower()

        if low.startswith("style:"):
            current = "style"
            inline = stripped[6:].strip()
            if inline:
                fields["style"] = inline
        elif low.startswith("rating:"):
            current = "rating"
            inline = stripped[7:].strip()
            if inline:
                fields["rating"] = inline.replace("/10", " out of 10")
        elif low.startswith("suggestions:"):
            current = "suggestions"
        elif current == "style" and stripped and not any(
            stripped.lower().startswith(k)
            for k in ("colors:", "rating:", "clothing", "suggestions:")
        ):
            fields["style"] += " " + stripped
        elif current == "suggestions" and stripped.startswith("-"):
            fields["suggestions"].append(stripped.lstrip("- ").strip())

    parts: list[str] = []

    if fields["style"]:
        parts.append(f"Your style is {fields['style'].strip()}.")
    if fields["rating"]:
        parts.append(f"Outfit rating: {fields['rating'].strip()}.")
    if fields["suggestions"]:
        parts.append("Here are some tips to improve your look.")
        for s in fields["suggestions"]:
            parts.append(s + ".")

    return " ".join(parts) if parts else analysis_text[:300]


def format_products_speech(products: list) -> str:
    """Turn a list of Product objects into a spoken recommendation sentence."""
    if not products:
        return ""

    lines = ["Here are some items you might like."]
    for product in products:
        price = product.price or "price unavailable"
        store = product.store or "an online store"
        lines.append(f"{product.title}, {price}, available at {store}.")

    return " ".join(lines)


# --- TTS engine ----------------------------------------------------------

class VoiceAdvisor:
    """
    Uses macOS's built-in `say` command for reliable speech from any thread.
    Calling speak() kills any ongoing speech and starts the new text immediately.
    """

    def __init__(self, rate: int = 175) -> None:
        self._rate = rate
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def speak(self, text: str) -> None:
        """Interrupt any current speech and start speaking text in a background thread."""
        self.stop()
        self._thread = threading.Thread(target=self._worker, args=(text,), daemon=True)
        self._thread.start()

    def wait(self) -> None:
        """Block until the current speech finishes."""
        if self._thread and self._thread.is_alive():
            self._thread.join()

    def stop(self) -> None:
        """Kill any ongoing speech immediately."""
        with self._lock:
            if self._proc and self._proc.poll() is None:
                self._proc.terminate()
                self._proc = None

    def _worker(self, text: str) -> None:
        # Clean up markdown/special characters that sound odd when spoken
        clean = re.sub(r"[-*#]", "", text)
        clean = re.sub(r"\s+", " ", clean).strip()

        with self._lock:
            self._proc = subprocess.Popen(
                ["say", "-r", str(self._rate), clean],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        self._proc.wait()
