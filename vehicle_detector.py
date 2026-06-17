# =============================================================================
# vehicle_detector.py – Computer-vision vehicle counter using OpenCV
# =============================================================================
# Accepts an aerial/overhead traffic video and estimates the number of
# vehicles visible in each quadrant (mapping to a road direction).
#
# Pipeline
# --------
#   1. Read frame from VideoCapture
#   2. Convert to grayscale + blur
#   3. Background subtraction (MOG2) to isolate moving objects
#   4. Morphological cleanup
#   5. Find contours whose area > DETECT_SENSITIVITY
#   6. Assign contour centroids to quadrants → lane counts
# =============================================================================

import cv2
import numpy as np
from config import (
    FRAME_SKIP, DETECT_SENSITIVITY, MAX_DENSITY,
    DIRECTIONS, NS_PAIR, EW_PAIR
)


class VehicleDetector:
    """
    Detects vehicles in an aerial traffic video stream.

    Parameters
    ----------
    video_path : str
        Path to the input video file.
    """

    def __init__(self, video_path: str):
        self.video_path  = video_path
        self._cap        = cv2.VideoCapture(video_path)
        self._bg_sub     = cv2.createBackgroundSubtractorMOG2(
                               history=200, varThreshold=40, detectShadows=False)
        self._frame_idx  = 0
        self._last_counts = {d: 0 for d in DIRECTIONS}

        if not self._cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        # Grab one frame to learn frame dimensions
        ret, frame = self._cap.read()
        if ret:
            self._h, self._w = frame.shape[:2]
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # rewind
        else:
            self._h, self._w = 480, 640

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self) -> dict | None:
        """
        Read the next relevant frame and return per-direction vehicle counts.

        Returns
        -------
        dict | None
            {direction: int} on success, None when video ends.
        """
        for _ in range(FRAME_SKIP):
            ret, frame = self._cap.read()
            if not ret:
                return None          # video exhausted

        self._frame_idx += 1
        counts = self._count_vehicles(frame)
        self._last_counts = counts
        return counts

    @property
    def last_counts(self) -> dict:
        """Return the most recently computed counts without reading a new frame."""
        return dict(self._last_counts)

    def is_open(self) -> bool:
        return self._cap.isOpened()

    def release(self):
        self._cap.release()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _count_vehicles(self, frame: np.ndarray) -> dict:
        """Run the full detection pipeline on a single frame."""
        # ── Pre-processing ──────────────────────────────────────────────
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur  = cv2.GaussianBlur(gray, (5, 5), 0)
        mask  = self._bg_sub.apply(blur)

        # Morphological ops to remove noise and fill holes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)

        # ── Contour detection ───────────────────────────────────────────
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)

        counts = {d: 0 for d in DIRECTIONS}
        mid_x  = self._w // 2
        mid_y  = self._h // 2

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < DETECT_SENSITIVITY:
                continue            # too small – ignore

            # Centroid of this blob
            M  = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

            # ── Quadrant → direction mapping ────────────────────────────
            # Divide the frame into 4 quadrants:
            #   top-half    → North traffic approaching
            #   bottom-half → South traffic approaching
            #   left-half   → West  traffic approaching
            #   right-half  → East  traffic approaching
            # Overlapping regions are split by distance to midpoint axes.
            dx = abs(cx - mid_x)
            dy = abs(cy - mid_y)

            if dy >= dx:                   # closer to horizontal centre-line
                direction = "North" if cy < mid_y else "South"
            else:                          # closer to vertical centre-line
                direction = "West"  if cx < mid_x else "East"

            counts[direction] = min(MAX_DENSITY, counts[direction] + 1)

        return counts

    # ------------------------------------------------------------------

    def __del__(self):
        try:
            self._cap.release()
        except Exception:
            pass
