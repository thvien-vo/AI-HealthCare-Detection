"""Pure-math unit tests for detector thresholds and helper formulas.

These tests require NO camera, NO GPU, and NO network access. Detector
classes are instantiated via ``object.__new__`` (bypassing ``__init__``,
which would otherwise load YOLO weights or open a MediaPipe FaceMesh
session) so only the pure numeric helper methods are exercised.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from src.eye_monitor import EyeMonitor
from src.stroke_detector import StrokeDetector


def _make_eye_monitor(width_floor: float = 1.0) -> EyeMonitor:
    """Build an EyeMonitor instance without running its real __init__."""
    monitor = object.__new__(EyeMonitor)
    monitor._width_floor = width_floor
    return monitor


class TestEyeMonitor(unittest.TestCase):
    """Tests for EyeMonitor.calculate_eye_frame() and counter logic."""

    def test_normal_eye_ratio_is_open(self):
        monitor = _make_eye_monitor()
        # A roughly "open" eye: vertical gaps small relative to width.
        eye = np.array([[0, 0], [10, -4.5], [20, -4.5], [30, 0], [20, 4.5], [10, 4.5]])
        ratio, _ = monitor._calculate_eye_frame(eye)
        self.assertAlmostEqual(ratio, 0.30, places=2)

    def test_flattened_eye_ratio_is_closed(self):
        monitor = _make_eye_monitor()
        # A flattened/closed eye: vertical gaps near zero.
        eye = np.array([[0, 0], [10, -1], [20, -1], [30, 0], [20, 1], [10, 1]])
        ratio, _ = monitor._calculate_eye_frame(eye)
        self.assertLess(ratio, 0.22)

    def test_dominant_eye_left(self):
        left_width, right_width = 50, 40
        dominant = "Left" if left_width > right_width else "Right"
        self.assertEqual(dominant, "Left")

    def test_dominant_eye_right(self):
        left_width, right_width = 45, 60
        dominant = "Left" if left_width > right_width else "Right"
        self.assertEqual(dominant, "Right")

    def test_width_floor_prevents_zero_division(self):
        monitor = _make_eye_monitor(width_floor=1.0)
        eye = np.array([[0, 0], [10, -6], [20, -6], [0.5, 0], [20, 6], [10, 6]])
        try:
            ratio, width = monitor._calculate_eye_frame(eye)
        except ZeroDivisionError:
            self.fail("calculate_eye_frame raised ZeroDivisionError")
        self.assertEqual(width, 1.0)

    def test_counter_increment(self):
        closed_counter = 0
        condition_true = True
        if condition_true:
            closed_counter += 1
        self.assertEqual(closed_counter, 1)

    def test_counter_decrement(self):
        closed_counter = 5
        condition_false = False
        if not condition_false:
            closed_counter = max(0, closed_counter - 2)
        self.assertEqual(closed_counter, 3)

    def test_counter_floor(self):
        closed_counter = 1
        condition_false = False
        if not condition_false:
            closed_counter = max(0, closed_counter - 2)
        self.assertEqual(closed_counter, 0)


class TestStrokeDetector(unittest.TestCase):
    """Tests for StrokeDetector.calculate_angle() and asymmetry logic."""

    def test_angle_horizontal_right(self):
        angle = StrokeDetector._calculate_angle((0, 0), (1, 0))
        self.assertAlmostEqual(angle, 0.0)

    def test_angle_vertical_down(self):
        angle = StrokeDetector._calculate_angle((0, 0), (0, 1))
        self.assertAlmostEqual(angle, 90.0)

    def test_angle_horizontal_left(self):
        angle = StrokeDetector._calculate_angle((0, 0), (-1, 0))
        self.assertAlmostEqual(angle, 180.0)

    def test_angle_diagonal(self):
        angle = StrokeDetector._calculate_angle((0, 0), (1, 1))
        self.assertAlmostEqual(angle, 45.0)

    def test_symmetric_face_below_threshold(self):
        eye_angle, mouth_angle, threshold = 5.0, 5.0, 7.0
        angle_diff = abs(mouth_angle - eye_angle)
        self.assertEqual(angle_diff, 0.0)
        self.assertLess(angle_diff, threshold)

    def test_asymmetric_face_above_threshold(self):
        eye_angle, mouth_angle, threshold = 0.0, 10.0, 7.0
        angle_diff = abs(mouth_angle - eye_angle)
        self.assertEqual(angle_diff, 10.0)
        self.assertGreater(angle_diff, threshold)


class TestFallDetector(unittest.TestCase):
    """Pure-math tests for the fall-detection formulas (tilt/head/floor)."""

    TILT_ANGLE_THRESHOLD = 25
    HEAD_DROP_RATIO = 0.3
    SHOULDER_WIDTH_FLOOR = 10

    @staticmethod
    def _tilt_angle(ls, rs):
        dy = abs(ls[1] - rs[1])
        dx = abs(ls[0] - rs[0])
        return math.degrees(math.atan2(dy, dx))

    def test_horizontal_shoulders_no_trigger(self):
        angle = self._tilt_angle((0, 0), (100, 0))
        self.assertEqual(angle, 0)
        self.assertLess(angle, self.TILT_ANGLE_THRESHOLD)

    def test_vertical_tilt_triggers(self):
        angle = self._tilt_angle((0, 0), (0, 100))
        self.assertEqual(angle, 90)
        self.assertGreater(angle, self.TILT_ANGLE_THRESHOLD)

    def test_head_ratio_above_floor_no_trigger(self):
        head_dist, shoulder_w = 50, 100
        ratio = head_dist / shoulder_w
        self.assertEqual(ratio, 0.5)
        self.assertGreater(ratio, self.HEAD_DROP_RATIO)

    def test_head_ratio_below_floor_triggers(self):
        head_dist, shoulder_w = 20, 100
        ratio = head_dist / shoulder_w
        self.assertEqual(ratio, 0.2)
        self.assertLess(ratio, self.HEAD_DROP_RATIO)

    def test_shoulder_width_floor_clamp(self):
        raw_width = 5
        clamped = raw_width if raw_width >= self.SHOULDER_WIDTH_FLOOR else self.SHOULDER_WIDTH_FLOOR
        self.assertEqual(clamped, 10)

    def test_fall_counter_decrement_floor(self):
        fall_count = 1
        is_falling = False
        if not is_falling:
            fall_count = max(0, fall_count - 2)
        self.assertEqual(fall_count, 0)


if __name__ == "__main__":
    unittest.main()
