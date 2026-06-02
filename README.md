# Fashionista

**AI-powered fashion advisor that delivers real-time, personalized outfit feedback and shoppable recommendations through your webcam — completely touchless, completely free.**

---

## The Problem

Millions of people make daily decisions about how they present themselves — job interviews, first dates, professional headshots — yet most have no real guidance on whether their outfit is actually working for them. Personal stylists exist, but they're a luxury reserved for the wealthy. The rest of us are left relying on guesswork, friends' opinions, or influencer content that rarely reflects our own wardrobe. This gap between those who can afford expert style advice and everyone else is wide, and almost nobody is talking about it.

Fashionista closes that gap.

---

## What It Does

Stand in front of your webcam and flash a peace sign ✌️. Fashionista will instantly:

- **Rate your outfit** with a style score
- **Break down each clothing item** — colors, fit, and style notes
- **Suggest improvements** tailored to your specific look
- **Pull shoppable product recommendations** from the web based on those suggestions

The entire experience is **100% touchless** — no keyboard, no mouse. All interaction is driven by hand gestures.

---

## Gesture Controls

| Gesture | Action |
|---|---|
| ✌️ Peace sign | Analyze current outfit |
| ☝️ Point + hold (1s) | Expand a product card or saved outfit |
| 👍 Thumbs up + hold (3s) | Save current outfit |
| ✊ Three-finger point + hold (5s) | Delete a saved outfit |

---

## Tech Stack

- **Google Gemini 2.5 Flash** — vision analysis and style feedback
- **MediaPipe** — real-time hand gesture recognition
- **SerpAPI** — live product search and recommendations
- **OpenCV** — webcam capture and real-time overlay rendering
- **Python / python-dotenv / Pillow / NumPy / Requests**

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/Isaaciyo/fashionista_advisor.git
cd fashionista
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the MediaPipe gesture recognizer model

Download `gesture_recognizer.task` from the [MediaPipe Models page](https://developers.google.com/mediapipe/solutions/vision/gesture_recognizer) and place it in the project root.

### 5. Configure API keys

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
SERPAPI_KEY=your_serpapi_key        # optional — omit to disable product cards
GEMINI_MODEL=gemini-2.5-flash       # optional — overrides the default model
```

- Get a Gemini API key at [aistudio.google.com](https://aistudio.google.com)
- Get a SerpAPI key at [serpapi.com](https://serpapi.com) (free tier available)

### 6. Run

```bash
python main.py
```

Press `Q` to quit.

---

## Project Structure

```
fashionista/
├── main.py                      # App entry point and main loop
├── gesture_recognizer.task      # MediaPipe model file
├── requirements.txt
├── fashion_advisor/
│   ├── camera.py                # Webcam capture
│   ├── gemini_client.py         # Gemini Vision API integration
│   ├── gesture.py               # Hand gesture detection
│   ├── overlay.py               # OpenCV UI overlays
│   ├── product_search.py        # SerpAPI product recommendations
│   ├── outfit_storage.py        # Save/load outfit history
│   └── voice.py                 # Voice feedback
└── saved_outfits/               # Persisted outfit snapshots
```

---

## License

MIT
