import time
import os
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision


PEACE_GESTURE = "Victory"
COOLDOWN_SECONDS = 3.0
FIST_CONFIDENCE = 0.55  # minimum score to count as a fist
FIST_FRAMES_REQUIRED = 2  # consecutive frames needed to confirm
THUMBS_HOLD_SECONDS = 3.0
THUMBS_CONFIDENCE = 0.60
THREE_FINGER_HOLD_SECONDS = 5.0

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_PATH = os.path.join(_BASE_DIR, "gesture_recognizer.task")

# Hand connections for drawing (pairs of landmark indices)
_HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),  # thumb
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),  # index
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),  # middle
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),  # ring
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),  # pinky
    (0, 17),  # palm base
]


class GestureDetector:
    """
    Detects a peace sign (✌️) using the MediaPipe Tasks GestureRecognizer.

    Usage:
        detector = GestureDetector()
        triggered, annotated_frame = detector.process(frame)
    """

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        cooldown: float = COOLDOWN_SECONDS,
    ) -> None:
        base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
        options = vision.GestureRecognizerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self._recognizer = vision.GestureRecognizer.create_from_options(options)
        self._cooldown = cooldown
        self._last_trigger: float = 0.0
        self.peace_detected: bool = False
        self.fist_detected: bool = False
        self.fingertip: tuple[int, int] | None = None
        self._fist_frame_count: int = 0
        # Thumbs-up hold tracking
        self.thumbs_up_progress: float = 0.0  # 0.0–1.0 over THUMBS_HOLD_SECONDS
        self.thumbs_saved: bool = False        # True for exactly one frame when hold completes
        self._thumbs_hold_start: float | None = None
        self._thumbs_triggered: bool = False
        # Three-finger point hold tracking
        self.three_finger_delete: bool = False
        self.three_finger_delete_progress: float = 0.0
        self._three_finger_hold_start: float | None = None
        self._three_finger_triggered: bool = False

    def process(self, frame: np.ndarray) -> tuple[bool, np.ndarray]:
        """
        Process a BGR frame.
        Returns (triggered, frame) where triggered is True on the first frame
        a peace sign is seen after the cooldown has elapsed.
        Also updates self.fingertip with the index fingertip pixel position.
        """
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._recognizer.recognize(mp_image)

        self.peace_detected = False
        self.fist_detected = False
        self.thumbs_saved = False
        self.three_finger_delete = False
        self.fingertip = None
        triggered = False
        now = time.time()

        if not (result.gestures and result.hand_landmarks):
            self._fist_frame_count = 0
            self._thumbs_hold_start = None
            self._thumbs_triggered = False
            self.thumbs_up_progress = 0.0
            self._three_finger_hold_start = None
            self._three_finger_triggered = False
            self.three_finger_delete_progress = 0.0

        if result.gestures and result.hand_landmarks:
            top_gesture = result.gestures[0][0]
            landmarks = result.hand_landmarks[0]
            _draw_landmarks(frame, landmarks)

            tip = landmarks[8]
            self.fingertip = (int(tip.x * w), int(tip.y * h))

            gesture_name = top_gesture.category_name
            gesture_score = top_gesture.score

            if gesture_name == PEACE_GESTURE:
                self._fist_frame_count = 0
                self._thumbs_hold_start = None
                self._thumbs_triggered = False
                self.thumbs_up_progress = 0.0
                self.peace_detected = True
                if now - self._last_trigger >= self._cooldown:
                    self._last_trigger = now
                    triggered = True
            elif gesture_name == "Closed_Fist" and gesture_score >= FIST_CONFIDENCE:
                self._fist_frame_count += 1
                self._thumbs_hold_start = None
                self._thumbs_triggered = False
                self.thumbs_up_progress = 0.0
                if self._fist_frame_count >= FIST_FRAMES_REQUIRED:
                    self.fist_detected = True
            elif gesture_name == "Thumb_Up" and gesture_score >= THUMBS_CONFIDENCE:
                self._fist_frame_count = 0
                if self._thumbs_hold_start is None:
                    self._thumbs_hold_start = now
                elapsed = now - self._thumbs_hold_start
                self.thumbs_up_progress = min(elapsed / THUMBS_HOLD_SECONDS, 1.0)
                if elapsed >= THUMBS_HOLD_SECONDS and not self._thumbs_triggered:
                    self._thumbs_triggered = True
                    self.thumbs_saved = True
            else:
                self._fist_frame_count = 0
                self._thumbs_hold_start = None
                self._thumbs_triggered = False
                self.thumbs_up_progress = 0.0

            # Three-finger point hold — landmark-based, runs on every hand frame
            if _is_three_finger_point(landmarks):
                if self._three_finger_hold_start is None:
                    self._three_finger_hold_start = now
                elapsed = now - self._three_finger_hold_start
                self.three_finger_delete_progress = min(elapsed / THREE_FINGER_HOLD_SECONDS, 1.0)
                if elapsed >= THREE_FINGER_HOLD_SECONDS and not self._three_finger_triggered:
                    self._three_finger_triggered = True
                    self.three_finger_delete = True
            else:
                self._three_finger_hold_start = None
                self._three_finger_triggered = False
                self.three_finger_delete_progress = 0.0

        return triggered, frame

    def cooldown_remaining(self) -> float:
        remaining = self._cooldown - (time.time() - self._last_trigger)
        return max(0.0, remaining)

    def release(self) -> None:
        self._recognizer.close()


def _is_three_finger_point(landmarks: list) -> bool:
    """
    Returns True when index, middle, and ring fingers are all extended
    while the pinky is folded.
    """
    def extended(tip: int, pip: int) -> bool:
        return landmarks[tip].y < landmarks[pip].y

    index_up  = extended(8, 6)
    middle_up = extended(12, 10)
    ring_up   = extended(16, 14)
    pinky_down = landmarks[20].y > landmarks[18].y

    return index_up and middle_up and ring_up and pinky_down


def _draw_landmarks(frame: np.ndarray, landmarks: list) -> None:
    """Draw hand landmarks and connections using plain OpenCV."""
    h, w = frame.shape[:2]
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    for start, end in _HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (80, 80, 80), 1, cv2.LINE_AA)

    for pt in points:
        cv2.circle(frame, pt, 4, (0, 200, 120), -1, cv2.LINE_AA)
        cv2.circle(frame, pt, 4, (255, 255, 255), 1, cv2.LINE_AA)
