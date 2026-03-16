import requests
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


SERPAPI_ENDPOINT = "https://serpapi.com/search"
THUMBNAIL_SIZE = (80, 80)


@dataclass
class Product:
    title: str
    price: str
    store: str
    thumbnail_url: str
    thumbnail: Optional[np.ndarray] = field(default=None, repr=False)
    rating: str = ""        # e.g. "4.5"
    reviews: str = ""       # e.g. "1,234 reviews"
    delivery: str = ""      # e.g. "Free delivery"
    snippet: str = ""       # short product description


def extract_gender(analysis_text: str) -> str:
    """Parse the gender field from Gemini's response. Returns 'male', 'female', or ''."""
    lines = analysis_text.splitlines()
    for i, line in enumerate(lines):
        stripped = line.strip().lower()
        if stripped.startswith("gender:"):
            # Value may be inline ("Gender: male") or on the next line
            inline = stripped[7:].strip()
            value = inline if inline else (lines[i + 1].strip().lower() if i + 1 < len(lines) else "")
            if "female" in value:
                return "female"
            if "male" in value:
                return "male"
    return ""


def extract_suggestions(analysis_text: str) -> list[str]:
    """Parse the suggestion lines from Gemini's response."""
    suggestions = []
    in_suggestions = False
    for line in analysis_text.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("suggestions:"):
            in_suggestions = True
            continue
        if in_suggestions and stripped.startswith("-"):
            suggestions.append(stripped.lstrip("- ").strip())
        elif in_suggestions and stripped and not stripped.startswith("-"):
            break
    return suggestions[:2]


def search_products(query: str, api_key: str, max_results: int = 1) -> list[Product]:
    """Search Google Shopping via SerpAPI and return Product objects with thumbnails."""
    params = {
        "engine": "google_shopping",
        "q": query,
        "api_key": api_key,
        "num": max_results,
    }
    try:
        resp = requests.get(SERPAPI_ENDPOINT, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return []

    products = []
    for item in data.get("shopping_results", [])[:max_results]:
        # Rating may be a float or string
        raw_rating = item.get("rating", "")
        rating = str(raw_rating) if raw_rating else ""

        raw_reviews = item.get("reviews", "")
        reviews = f"{raw_reviews:,} reviews" if isinstance(raw_reviews, int) else (f"{raw_reviews} reviews" if raw_reviews else "")

        product = Product(
            title=item.get("title", "Unknown item"),
            price=item.get("price", "N/A"),
            store=item.get("source", ""),
            thumbnail_url=item.get("thumbnail", ""),
            rating=rating,
            reviews=reviews,
            delivery=item.get("delivery", ""),
            snippet=item.get("snippet", ""),
        )
        if product.thumbnail_url:
            product.thumbnail = _fetch_thumbnail(product.thumbnail_url)
        products.append(product)

    return products


def fetch_products_for_suggestions(
    suggestions: list[str], api_key: str, gender: str = ""
) -> list[Product]:
    """Fetch one product per suggestion, prefixed with gender when available."""
    gender_map = {"male": "men's", "female": "women's"}
    prefix = f"{gender_map[gender]} " if gender in gender_map else ""
    products = []
    for suggestion in suggestions:
        query = f"{prefix}{suggestion}"
        results = search_products(query, api_key, max_results=1)
        if results:
            products.append(results[0])
    return products


def _fetch_thumbnail(url: str) -> Optional[np.ndarray]:
    try:
        resp = requests.get(url, timeout=5)
        resp.raise_for_status()
        arr = np.frombuffer(resp.content, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            return cv2.resize(img, THUMBNAIL_SIZE)
    except Exception:
        pass
    return None
