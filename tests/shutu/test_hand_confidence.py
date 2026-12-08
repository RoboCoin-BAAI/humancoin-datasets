"""A low observation mask keeps the supplier hand points."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/Multi-Frequency-LeRobot"))
from format_convert.shutu.convert_shutu import retained_hand_frames, undistorted_hand_points


def sample(mask):
    count = len(mask)
    valid = np.ones(count, dtype=np.uint8)
    observed = np.array(mask, dtype=np.uint8)
    confidence = np.where(observed == 1, 1.0, 0.55)
    joints = np.zeros((count, 2, 21, 3), dtype=np.float64)
    joints[..., 2] = 1.0
    return valid, observed, confidence, joints


def test_low_mask_is_counted_and_does_not_reject_finite_points():
    valid, observed, confidence, joints = sample([[1, 1], [0, 1], [1, 0]])
    assert retained_hand_frames(valid, observed, confidence, joints) == 2


def test_invalid_camera_frame_still_fails():
    valid, observed, confidence, joints = sample([[1, 1], [1, 1]])
    valid[1] = 0
    with pytest.raises(ValueError, match="Camera observations"):
        retained_hand_frames(valid, observed, confidence, joints)


def test_nonfinite_joint_still_fails():
    valid, observed, confidence, joints = sample([[0, 1]])
    joints[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        retained_hand_frames(valid, observed, confidence, joints)


def test_undistorted_points_keep_camera_xyz():
    points = np.zeros((2, 21, 3), dtype=np.float64)
    points[..., 2] = 1
    points[0, 0] = [0.2, -0.1, 2]
    observed = np.ones(2, dtype=np.uint8)
    assert np.allclose(undistorted_hand_points(points, observed), points)
    points[1, 3, 2] = -0.1
    with pytest.raises(ValueError, match="in front of the camera"):
        undistorted_hand_points(points, observed)


def test_unobserved_origin_placeholder_is_kept():
    points = np.zeros((2, 21, 3), dtype=np.float64)
    points[1, ..., 2] = 0.4
    observed = np.array([0, 1], dtype=np.uint8)
    assert np.allclose(undistorted_hand_points(points, observed), points)
