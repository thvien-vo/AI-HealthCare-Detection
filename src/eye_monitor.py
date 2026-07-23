"""MediaPipe FaceMesh based eye-closure (drowsiness) monitor.

Uses the Eye Aspect Ratio (EAR) on whichever eye presents a wider pixel
span in the current frame (the "dominant" eye), since a wider projected
eye width indicates a more front-on, reliable view for that side.
"""

from __future__ import annotations

import logging

import mediapipe as mp
import numpy as np
from scipy.spatial import distance as dist

from src.utils.drawing import draw_alert_border, draw_status_bar

logger = logging.getLogger(__name__)

_LEVEL_STABLE = "stable"
_LEVEL_ALERT = "alert"

_COLOR_GREEN = (0, 255, 0)
_COLOR_RED = (0, 0, 255)


class EyeMonitor:
    """Detects sustained eye closure via Eye Aspect Ratio (EAR)."""

    def __init__(self, config: dict) -> None:
        """Initialise MediaPipe FaceMesh and load thresholds from config.

        Args:
            config: Full application config dict, containing an
                "eye_monitor" section.
        """
        em_cfg = config["eye_monitor"]

        mp_cfg = em_cfg["mediapipe"]
        mp_face_mesh = mp.solutions.face_mesh
        self._face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=mp_cfg["min_detection_confidence"],
            min_tracking_confidence=mp_cfg["min_tracking_confidence"],
        )

        self._left_eye_landmarks = em_cfg["left_eye_landmarks"]
        self._right_eye_landmarks = em_cfg["right_eye_landmarks"]
        self._close_threshold = em_cfg["ear_close_threshold"]
        self._closed_frame_limit = em_cfg["closed_frame_limit"]
        self._width_floor = em_cfg["eye_width_floor"]

        self._closed_counter = 0

        logger.info("EyeMonitor initialised")

    def _calculate_eye_frame(self, eye_landmarks: np.ndarray) -> tuple:
        """Compute the Eye Aspect Ratio and pixel width for one eye.

        Args:
            eye_landmarks: 6x2 array of (x, y) pixel coordinates ordered
                as [p0, p1, p2, p3, p4, p5] matching the EAR convention.

        Returns:
            Tuple of (ear_ratio, width_px).
        """
        height_1 = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
        height_2 = dist.euclidean(eye_landmarks[2], eye_landmarks[4])
        width = dist.euclidean(eye_landmarks[0], eye_landmarks[3])
        if width < self._width_floor:
            width = self._width_floor
        ear_ratio = (height_1 + height_2) / (2.0 * width)
        return ear_ratio, width

    def process(self, rgb_frame: np.ndarray) -> dict:
        """Run EAR-based eye closure detection on an RGB frame.

        Args:
            rgb_frame: RGB frame (converted from BGR by the caller).

        Returns:
            Dict with keys "alert", "level", "label", and "debug"
            (ear, dominant_eye, closed_count).
        """
        h, w = rgb_frame.shape[:2]
        results = self._face_mesh.process(rgb_frame)

        dominant = "N/A"
        final_ratio = 0.0
        face_found = False

        if results.multi_face_landmarks:
            face_found = True
            for face_landmarks in results.multi_face_landmarks:
                coords = np.array(
                    [[int(lm.x * w), int(lm.y * h)] for lm in face_landmarks.landmark]
                )
                left_coords = coords[self._left_eye_landmarks]
                right_coords = coords[self._right_eye_landmarks]

                left_ratio, left_width = self._calculate_eye_frame(left_coords)
                right_ratio, right_width = self._calculate_eye_frame(right_coords)

                if left_width > right_width:
                    final_ratio = left_ratio
                    dominant = "Left"
                else:
                    final_ratio = right_ratio
                    dominant = "Right"

        if face_found and final_ratio < self._close_threshold:
            self._closed_counter += 1
        else:
            self._closed_counter = max(0, self._closed_counter - 2)

        alert = self._closed_counter >= self._closed_frame_limit
        level = _LEVEL_ALERT if alert else _LEVEL_STABLE
        label = (
            "!!! EMERGENCY: EYES CLOSED !!!"
            if alert
            else f"Main eye: {dominant} | Ratio: {final_ratio:.3f}"
        )

        return {
            "alert": alert,
            "level": level,
            "label": label,
            "debug": {
                "ear": final_ratio,
                "dominant_eye": dominant,
                "closed_count": self._closed_counter,
            },
        }

    def draw_overlay(self, frame: np.ndarray, result: dict, region: str = "top") -> np.ndarray:
        """Draw status banner and alert border onto frame in-place.

        Args:
            frame: Frame to draw onto.
            result: Result dict returned by process().
            region: Status-bar region ("top", "middle", or "bottom").

        Returns:
            The frame with overlay drawn on it.
        """
        color = _COLOR_RED if result["alert"] else _COLOR_GREEN
        draw_status_bar(frame, result["label"], color, region)
        if result["alert"]:
            draw_alert_border(frame, _COLOR_RED, thickness=15)
        return frame
