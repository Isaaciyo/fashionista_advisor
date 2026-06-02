"""
Saves outfit photos to disk and keeps a rolling metadata log of the 3 most
recent outfits so they can be reloaded on the next run.
"""

import json
import os
import time

import cv2
import numpy as np
from dataclasses import dataclass, field

OUTFITS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saved_outfits"
)
METADATA_FILE = os.path.join(OUTFITS_DIR, "metadata.json")
MAX_OUTFITS = 3
THUMB_W, THUMB_H = 100, 130  # portrait thumbnails


@dataclass
class SavedOutfit:
    filepath: str
    rating: str
    timestamp: float
    thumbnail: np.ndarray | None = field(default=None, repr=False)


def save_outfit(frame: np.ndarray, rating: str = "N/A") -> SavedOutfit:
    """Save a full-resolution frame to disk and update the metadata log."""
    os.makedirs(OUTFITS_DIR, exist_ok=True)
    ts = time.time()
    filename = f"outfit_{int(ts)}.jpg"
    filepath = os.path.join(OUTFITS_DIR, filename)
    cv2.imwrite(filepath, frame, [cv2.IMWRITE_JPEG_QUALITY, 97])

    entry = {"filepath": filepath, "rating": rating, "timestamp": ts}
    existing = _load_metadata()
    existing.append(entry)
    existing = existing[-MAX_OUTFITS:]  # keep only the 3 most recent

    with open(METADATA_FILE, "w") as f:
        json.dump(existing, f, indent=2)

    return SavedOutfit(
        filepath=filepath,
        rating=rating,
        timestamp=ts,
        thumbnail=_make_thumbnail(frame),
    )


def load_recent_outfits(n: int = MAX_OUTFITS) -> list[SavedOutfit]:
    """Return up to n most-recent outfits, newest first, with thumbnails loaded."""
    entries = _load_metadata()[-n:]
    outfits: list[SavedOutfit] = []
    for meta in reversed(entries):  # newest first
        img = cv2.imread(meta["filepath"])
        thumb = _make_thumbnail(img) if img is not None else None
        outfits.append(
            SavedOutfit(
                filepath=meta["filepath"],
                rating=meta.get("rating", "N/A"),
                timestamp=meta["timestamp"],
                thumbnail=thumb,
            )
        )
    return outfits


def delete_outfit(filepath: str) -> None:
    """Remove an outfit image from disk and from the metadata log."""
    try:
        if os.path.exists(filepath):
            os.remove(filepath)
    except OSError:
        pass

    entries = [e for e in _load_metadata() if e["filepath"] != filepath]
    os.makedirs(OUTFITS_DIR, exist_ok=True)
    with open(METADATA_FILE, "w") as f:
        json.dump(entries, f, indent=2)


def _load_metadata() -> list[dict]:
    if not os.path.exists(METADATA_FILE):
        return []
    try:
        with open(METADATA_FILE) as f:
            return json.load(f)
    except Exception:
        return []


def _make_thumbnail(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(frame, (THUMB_W, THUMB_H))
