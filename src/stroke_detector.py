"""MediaPipe FaceMesh based facial-asymmetry (stroke) detector.

Compares the angle of the eye axis against the angle of the mouth axis.
Sustained deviation between the two axes is used as a proxy for
unilateral facial muscle paralysis (cranial nerve VII / Bell's palsy /
stroke-related facial droop).
"""

from __future__ import annotations

import logging
import math

import mediapipe as mp
import numpy as np

from src.utils.drawing import draw_alert_border, draw_status_bar

logger = logging.getLogger(__name__)

_LEVEL_STABLE = "stable"
_LEVEL_WARNING = "warning"

_COLOR_GREEN = (0, 255, 0)
_COLOR_RED = (0, 0, 255)


class StrokeDetector:
    """Detects sustained facial axis asymmetry indicative of stroke."""

    def __init__(self, config: dict) -> None:
        """Initialise MediaPipe FaceMesh and load thresholds from config.

        Args:
            config: Full application config dict, containing a
                "stroke_detector" section.
        """
        sd_cfg = config["stroke_detector"]

        mp_cfg = sd_cfg["mediapipe"]
        mp_face_mesh = mp.solutions.face_mesh
        self._face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=mp_cfg["min_detection_confidence"],
            min_tracking_confidence=mp_cfg["min_tracking_confidence"],
        )

        self._left_eye_outer = sd_cfg["left_eye_outer"]
        self._right_eye_outer = sd_cfg["right_eye_outer"]
        self._left_mouth_corner = sd_cfg["left_mouth_corner"]
        self._right_mouth_corner = sd_cfg["right_mouth_corner"]
        self._asymmetry_threshold = sd_cfg["asymmetry_threshold_deg"]
        self._stroke_frame_buffer = sd_cfg["stroke_frame_buffer"]

        self._stroke_counter = 0

        logger.info("StrokeDetector initialised")

    @staticmethod
    def _calculate_angle(p1: np.ndarray, p2: np.ndarray) -> float:
        """Compute the angle of the line p1->p2 relative to horizontal.

        Args:
            p1: (x, y) starting point.
            p2: (x, y) ending point.

        Returns:
            Angle in degrees via atan2(dy, dx).
        """
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        return math.degrees(math.atan2(dy, dx))

    def process(self, rgb_frame: np.ndarray) -> dict:
        """Run facial asymmetry detection on an RGB frame.

        Args:
            rgb_frame: RGB frame (converted from BGR by the caller).

        Returns:
            Dict with keys "alert", "level", "label", and "debug"
            (angle_diff, eye_angle, mouth_angle, stroke_count).
        """
        h, w = rgb_frame.shape[:2]
        results = self._face_mesh.process(rgb_frame)

        angle_diff = 0.0
        eye_angle = 0.0
        mouth_angle = 0.0
        face_found = False

        if results.multi_face_landmarks:
            face_found = True
            for face_landmarks in results.multi_face_landmarks:
                coords = np.array(
                    [[int(lm.x * w), int(lm.y * h)] for lm in face_landmarks.landmark]
                )
                eye_l = coords[self._left_eye_outer]
                eye_r = coords[self._right_eye_outer]
                mouth_l = coords[self._left_mouth_corner]
                mouth_r = coords[self._right_mouth_corner]

                eye_angle = self._calculate_angle(eye_l, eye_r)
                mouth_angle = self._calculate_angle(mouth_l, mouth_r)
                angle_diff = abs(mouth_angle - eye_angle)

        if face_found and angle_diff > self._asymmetry_threshold:
            self._stroke_counter += 1
        else:
            self._stroke_counter = max(0, self._stroke_counter - 2)

        alert = self._stroke_counter >= self._stroke_frame_buffer
        level = _LEVEL_WARNING if alert else _LEVEL_STABLE
        label = (
            "!!! WARNING: STROKE !!!"
            if alert
            else (
                f"Facial axis deviation: {angle_diff:.2f} deg | "
                f"Threshold: {self._asymmetry_threshold}"
            )
        )

        return {
            "alert": alert,
            "level": level,
            "label": label,
            "debug": {
                "angle_diff": angle_diff,
                "eye_angle": eye_angle,
                "mouth_angle": mouth_angle,
                "stroke_count": self._stroke_counter,
            },
        }

    def draw_overlay(self, frame: np.ndarray, result: dict, region: str = "middle") -> np.ndarray:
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
            draw_alert_border(frame, _COLOR_RED, thickness=20)
        return frame
