import io
import os
import cv2
import numpy as np
from PIL import Image
from google import genai
from google.genai import types


FASHION_PROMPT = """You are an AI fashion stylist.

Analyze the outfit in this image.

Return exactly in this format:

Gender:
[male / female / unknown]

Clothing Items:
- [item 1]
- [item 2]
- [item 3]

Colors:
[color1], [color2], [color3]

Style:
[style category: casual, formal, streetwear, sporty, etc.]

Rating:
[X]/10

Suggestions:
- [suggestion 1]
- [suggestion 2]

Limit the suggestions to 2 of the most impactful changes the person could make to improve their outfit.
Keep suggestion very brief and actionable, and avoid generic advice. For example, instead of "Consider adding accessories," say "Add a watch or bracelet."

Keep responses concise, but add a little bit of fashion designer flair."""

_client: genai.Client | None = None
_model: str = "gemini-2.5-flash-lite"


def configure_gemini(api_key: str) -> None:
    global _client, _model
    _client = genai.Client(api_key=api_key)
    _model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")


def analyze_outfit(frame: np.ndarray) -> str:
    """Send a BGR OpenCV frame to Gemini Vision and return the analysis text."""
    if _client is None:
        raise RuntimeError("Call configure_gemini() before analyze_outfit().")

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_frame)

    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=90)
    buffer.seek(0)
    image_bytes = buffer.read()

    response = _client.models.generate_content(
        model=_model,
        contents=[
            FASHION_PROMPT,
            types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
        ],
    )
    return response.text
