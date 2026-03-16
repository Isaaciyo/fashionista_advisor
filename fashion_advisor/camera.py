import cv2
import numpy as np


class Camera:
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720) -> None:
        self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open webcam at index {index}.")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def read(self) -> np.ndarray:
        ok, frame = self._cap.read()
        if not ok:
            raise RuntimeError("Failed to read frame from webcam.")
        return cv2.flip(frame, 1)

    def release(self) -> None:
        self._cap.release()

    # Context-manager support
    def __enter__(self) -> "Camera":
        return self

    def __exit__(self, *_) -> None:
        self.release()
