from __future__ import annotations

import numpy as np

from .types import Frame


class PrivacyFilter:
    """Best-effort privacy filter with optional OpenCV detectors.

    If OpenCV is unavailable the filter leaves frames unchanged and records a warning.
    This keeps the pipeline usable in offline MVP environments while making the
    production dependency explicit.
    """

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.warnings: list[str] = []

    def apply(self, frames: list[Frame]) -> list[Frame]:
        if not self.enabled:
            return frames
        try:
            import cv2  # type: ignore
        except ImportError:
            self.warnings.append("OpenCV is not installed; face/plate blur was skipped.")
            return frames

        face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        detector = cv2.CascadeClassifier(face_cascade_path)
        if detector.empty():
            self.warnings.append("OpenCV face cascade not found; privacy blur was skipped.")
            return frames

        filtered: list[Frame] = []
        for frame in frames:
            image = frame.image.copy()
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
            for x, y, width, height in faces:
                image[y : y + height, x : x + width] = _pixelate(image[y : y + height, x : x + width])
            filtered.append(
                Frame(index=frame.index, source_path=frame.source_path, image=image, timestamp_s=frame.timestamp_s)
            )
        return filtered


def _pixelate(region: np.ndarray, blocks: int = 10) -> np.ndarray:
    height, width = region.shape[:2]
    if height == 0 or width == 0:
        return region
    small_h = max(1, min(blocks, height))
    small_w = max(1, min(blocks, width))
    y_idx = np.linspace(0, height - 1, small_h).astype(np.int64)
    x_idx = np.linspace(0, width - 1, small_w).astype(np.int64)
    small = region[y_idx][:, x_idx]
    yy = np.linspace(0, small_h - 1, height).astype(np.int64)
    xx = np.linspace(0, small_w - 1, width).astype(np.int64)
    return small[yy][:, xx]
