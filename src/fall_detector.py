"""YOLOv8-pose based fall and unconscious-state detector.

Detects two fall patterns from body keypoints (lateral shoulder tilt and
head collapse relative to shoulder width) and escalates to an
"unconscious" alert using YOLO eye-keypoint confidence as a low-accuracy
proxy for eye closure, independent of the MediaPipe-based EyeMonitor.
"""

from __future__ import annotations

import logging
import math

import numpy as np
from ultralytics import YOLO

from src.utils.drawing import draw_alert_border, draw_status_bar

logger = logging.getLogger(__name__)

_NOSE_IDX = 0
_LEFT_SHOULDER_IDX = 5
_RIGHT_SHOULDER_IDX = 6
_LEFT_EYE_IDX = 1
_RIGHT_EYE_IDX = 2

_LEVEL_STABLE = "stable"
_LEVEL_WARNING = "warning"
_LEVEL_SOS = "sos"

_COLOR_GREEN = (0, 255, 0)
_COLOR_ORANGE = (0, 165, 255)
_COLOR_RED = (0, 0, 255)


class FallDetector:
    """Detects falls and unconscious state from YOLOv8-pose keypoints."""

    def __init__(self, config: dict) -> None:
        """Initialise YOLO model and load thresholds from config dict.

        Args:
            config: Full application config dict (as loaded from
                config.yaml), containing "model", "device", and
                "fall_detector" sections.
        """
        model_path = config["model"]["yolo_pose"]
        device = config.get("device", "cpu")

        try:
            self._model = YOLO(model_path)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Model file '{model_path}' not found. Run: "
                f"python -c \"from ultralytics import YOLO; YOLO('yolov8n-pose.pt')\""
            ) from exc

        self._device = self._resolve_yolo_device(device)

        fd_cfg = config["fall_detector"]
        self._tilt_angle_threshold = fd_cfg["tilt_angle_threshold"]
        self._head_drop_ratio = fd_cfg["head_drop_ratio"]
        self._fall_counter_limit = fd_cfg["fall_counter_limit"]
        self._unconscious_counter_limit = fd_cfg["unconscious_counter_limit"]
        self._min_body_confidence = fd_cfg["min_body_confidence"]
        self._yolo_eye_conf_threshold = fd_cfg["yolo_eye_conf_threshold"]
        self._shoulder_width_floor = fd_cfg["shoulder_width_floor"]

        self._fall_frames_count = 0
        self._unconscious_frames_count = 0
        self._last_fall_reason = ""

        logger.info("FallDetector initialised with device=%s", self._device)

    @staticmethod
    def _resolve_yolo_device(device: str) -> str:
        """Map a config device string to the format Ultralytics expects.

        Args:
            device: One of "cpu", "cuda:0", "cuda:1".

        Returns:
            "cpu", "0", or "1" as expected by Ultralytics.
        """
        mapping = {"cuda:0": "0", "cuda:1": "1", "cpu": "cpu"}
        return mapping.get(device, device)

    def process(self, frame: np.ndarray) -> dict:
        """Run fall/unconscious detection on a BGR frame.

        Args:
            frame: Raw BGR frame from the camera.

        Returns:
            Dict with keys "alert", "level", "label", "annotated_frame",
            and "debug" (tilt_angle, head_ratio, eye_confidence,
            fall_count, unconscious_count, last_fall_reason).
        """
        results = self._model(frame, verbose=False, device=self._device)
        annotated_frame = results[0].plot()

        is_falling_now = False
        is_eyes_closed_now = False
        current_action = ""
        tilt_angle = 0.0
        head_ratio = 0.0
        eye_confidence = 0.0

        if len(results[0].keypoints) > 0 and results[0].keypoints.conf is not None:
            kpts = results[0].keypoints.xy[0]
            conf = results[0].keypoints.conf[0]

            has_body = (
                conf[_NOSE_IDX] > self._min_body_confidence
                and conf[_LEFT_SHOULDER_IDX] > self._min_body_confidence
                and conf[_RIGHT_SHOULDER_IDX] > self._min_body_confidence
            )

            if has_body:
                nose = kpts[_NOSE_IDX]
                ls, rs = kpts[_LEFT_SHOULDER_IDX], kpts[_RIGHT_SHOULDER_IDX]

                shoulder_width = math.hypot(ls[0] - rs[0], ls[1] - rs[1])
                if shoulder_width < self._shoulder_width_floor:
                    shoulder_width = self._shoulder_width_floor

                dy = abs(ls[1] - rs[1])
                dx = abs(ls[0] - rs[0])
                tilt_angle = math.degrees(math.atan2(dy, dx))

                if tilt_angle > self._tilt_angle_threshold:
                    is_falling_now = True
                    current_action = f"Lateral Tilt ({int(tilt_angle)} deg)"

                avg_shoulder_y = (ls[1] + rs[1]) / 2
                head_distance = avg_shoulder_y - nose[1]
                head_ratio = head_distance / shoulder_width

                if head_ratio < self._head_drop_ratio:
                    is_falling_now = True
                    current_action = "Head Collapse"

                eye_confidence = float((conf[_LEFT_EYE_IDX] + conf[_RIGHT_EYE_IDX]) / 2)
                if eye_confidence < self._yolo_eye_conf_threshold:
                    is_eyes_closed_now = True

        if current_action != "":
            self._last_fall_reason = current_action

        if is_falling_now:
            self._fall_frames_count += 1
            if is_eyes_closed_now:
                self._unconscious_frames_count += 1
        else:
            self._fall_frames_count = max(0, self._fall_frames_count - 2)
            self._unconscious_frames_count = max(0, self._unconscious_frames_count - 2)

        alert = False
        level = _LEVEL_STABLE
        label = "Status: STABLE"

        if current_action:
            label = f"Detect: {current_action}"

        if self._unconscious_frames_count >= self._unconscious_counter_limit:
            alert = True
            level = _LEVEL_SOS
            label = f"SOS: UNCONSCIOUS [{self._last_fall_reason}]"
        elif self._fall_frames_count >= self._fall_counter_limit:
            alert = True
            level = _LEVEL_WARNING
            label = f"WARNING: FALL [{self._last_fall_reason}]"

        return {
            "alert": alert,
            "level": level,
            "label": label,
            "annotated_frame": annotated_frame,
            "debug": {
                "tilt_angle": tilt_angle,
                "head_ratio": head_ratio,
                "eye_confidence": eye_confidence,
                "fall_count": self._fall_frames_count,
                "unconscious_count": self._unconscious_frames_count,
                "last_fall_reason": self._last_fall_reason,
            },
        }

    def draw_overlay(self, frame: np.ndarray, result: dict, region: str = "bottom") -> np.ndarray:
        """Draw status banner and alert border onto frame in-place.

        Args:
            frame: Frame to draw onto (typically the YOLO-annotated frame).
            result: Result dict returned by process().
            region: Status-bar region ("top", "middle", or "bottom").

        Returns:
            The frame with overlay drawn on it.
        """
        level = result["level"]
        color = _COLOR_GREEN
        if level == _LEVEL_WARNING:
            color = _COLOR_ORANGE
        elif level == _LEVEL_SOS:
            color = _COLOR_RED

        draw_status_bar(frame, result["label"], color, region)
        if result["alert"]:
            draw_alert_border(frame, _COLOR_RED, thickness=20)
        return frame
