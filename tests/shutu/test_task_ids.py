"""Frames outside a Shutu action range take the adjacent action."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/Multi-Frequency-LeRobot"))
from format_convert.shutu.convert_shutu import nominal_fps, task_ids


def test_leading_and_trailing_frames_use_the_only_action():
    timestamps = np.array([0.0, 0.036, 0.068, 0.100, 3.400, 3.432, 4.468])
    assigned, filled = task_ids(timestamps, [0.100], [3.400])
    assert assigned.tolist() == [0, 0, 0, 0, 0, 0, 0]
    assert filled == 5


def test_interior_gap_uses_the_previous_action():
    timestamps = np.array([0.0, 0.5, 1.2, 1.5, 2.0])
    assigned, filled = task_ids(timestamps, [0.0, 1.5], [1.0, 2.0])
    assert assigned.tolist() == [0, 0, 0, 1, 1]
    assert filled == 1


def test_covered_frames_are_not_counted_as_filled():
    timestamps = np.array([0.0, 0.5, 1.0])
    assigned, filled = task_ids(timestamps, [0.0], [1.0])
    assert assigned.tolist() == [0, 0, 0]
    assert filled == 0


def test_top_level_fps_is_30_when_the_measurement_is_near_30():
    assert nominal_fps(29.9984) == 30
    assert nominal_fps(30.0124) == 30
    with pytest.raises(ValueError, match="near 30"):
        nominal_fps(27.5153)


def test_overlapping_ranges_still_fail():
    with pytest.raises(ValueError, match="overlap"):
        task_ids(np.array([0.0, 0.5, 1.0]), [0.0, 0.4], [0.8, 1.2])
