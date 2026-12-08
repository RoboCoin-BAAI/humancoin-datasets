"""Shutu undistortion follows the camera class and crops invalid edges."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/Multi-Frequency-LeRobot"))
from format_convert.shutu.convert_shutu import (
    HS_X7_DISTORTION, SHARED_BROWN_DISTORTION, SHARED_BROWN_MATRIX,
    hand_points_on_applied_rays, undistort_choice, undistort_geometry, undistort_kannala,
)


def supplier_matrix():
    return SHARED_BROWN_MATRIX.copy()


def test_supplier_calibration_keeps_its_focal_lengths():
    distortion = np.array([-0.3555000126361847, 0.09454499930143356,
                           0.001892999978736043, -0.001415999955497682, 0.0])
    new_matrix, maps = undistort_geometry(supplier_matrix(), distortion, (1920, 1080))
    assert maps[0].shape == maps[1].shape == (1080, 1920)
    assert np.allclose(new_matrix[:2, :2], supplier_matrix()[:2, :2])
    assert abs(new_matrix[0, 0] / new_matrix[1, 1] - 1071.7867431640625 / 1082.3328857421875) < 1e-12


def test_invalid_edges_are_cropped_without_rescaling_focal_lengths():
    matrix = np.array([[500.0, 0, 320.0], [0, 510.0, 240.0], [0, 0, 1]])
    distortion = np.array([0.04, 0, 0, 0, 0])
    new_matrix, maps = undistort_geometry(matrix, distortion, (640, 480))
    height, width = maps[0].shape
    assert width % 2 == 0 and height % 2 == 0
    assert width < 640 and height < 480
    assert new_matrix[0, 0] == 500 and new_matrix[1, 1] == 510
    assert new_matrix[0, 2] < matrix[0, 2] and new_matrix[1, 2] < matrix[1, 2]
    inside = ((maps[0] >= 2) & (maps[0] < 638) & (maps[1] >= 2) & (maps[1] < 478))
    assert inside.mean() > 0.95
    full_x, _ = cv2.initUndistortRectifyMap(
        matrix, distortion, np.eye(3), matrix, (640, 480), cv2.CV_32FC1)
    shift_x = int(round(matrix[0, 2] - new_matrix[0, 2]))
    shift_y = int(round(matrix[1, 2] - new_matrix[1, 2]))
    assert np.allclose(maps[0][height // 2, width // 2],
                       full_x[shift_y + height // 2, shift_x + width // 2])


def test_hs_x7_replaces_the_shared_brown_coefficients():
    choice = undistort_choice(
        "opencv_brown_conrady", "k1,k2,p1,p2,k3", supplier_matrix(), SHARED_BROWN_DISTORTION,
        {"synapath_version": 4, "synapath_lens_type": "HS-X7-650"}, (1920, 1080))
    assert choice["kind"] == "hs_x7_650"
    assert np.allclose(choice["applied"], [-0.08, 0, 0, 0, 0])
    new_matrix, maps = undistort_geometry(supplier_matrix(), choice["applied"], (1920, 1080))
    assert maps[0].shape == (1080, 1920)
    assert np.allclose(new_matrix[:2, :2], supplier_matrix()[:2, :2])


def test_version_string_and_null_lens_select_their_classes():
    named = undistort_choice(
        "opencv_brown_conrady", "k1,k2,p1,p2,k3", supplier_matrix(), SHARED_BROWN_DISTORTION,
        {"synapath_version": "4", "synapath_lens_type": "HS-X7-650"}, (1920, 1080))
    assert named["kind"] == "hs_x7_650"
    unlabeled = undistort_choice(
        "opencv_brown_conrady", "k1,k2,p1,p2,k3", supplier_matrix(), SHARED_BROWN_DISTORTION,
        {"synapath_version": 3, "synapath_lens_type": "null"}, (1920, 1080))
    assert unlabeled["kind"] == "brown_supplier"
    assert np.allclose(unlabeled["applied"], SHARED_BROWN_DISTORTION)


def test_brown_without_a_known_class_is_rejected():
    with pytest.raises(ValueError, match="no undistortion class"):
        undistort_choice(
            "opencv_brown_conrady", "k1,k2,p1,p2,k3", supplier_matrix(), SHARED_BROWN_DISTORTION,
            {}, (1920, 1080))
    other = SHARED_BROWN_DISTORTION.copy()
    other[0] = -0.2
    with pytest.raises(ValueError, match="shared 1920x1080 Brown"):
        undistort_choice(
            "opencv_brown_conrady", "k1,k2,p1,p2,k3", supplier_matrix(), other,
            {"synapath_version": 4, "synapath_lens_type": "HS-X7-650"}, (1920, 1080))


def test_scaled_720_keeps_its_intrinsics_and_the_five_coefficients():
    scaled = SHARED_BROWN_MATRIX.copy()
    scaled[0] *= 1280 / 1920
    scaled[1] *= 720 / 1080
    scaled[2, 2] = 1
    stored = scaled.astype(np.float32).astype(np.float64)
    choice = undistort_choice(
        "opencv_brown_conrady", "k1,k2,p1,p2,k3", stored, SHARED_BROWN_DISTORTION, {}, (1280, 720))
    assert choice["kind"] == "brown_720"
    assert np.allclose(choice["applied"], SHARED_BROWN_DISTORTION)
    new_matrix, maps = undistort_geometry(stored, choice["applied"], (1280, 720))
    assert maps[0].shape == (720, 1280)
    assert np.allclose(new_matrix[:2, :2], stored[:2, :2])
    other = SHARED_BROWN_DISTORTION.copy()
    other[0] = -0.2
    with pytest.raises(ValueError, match="no undistortion class"):
        undistort_choice(
            "opencv_brown_conrady", "k1,k2,p1,p2,k3", stored, other, {}, (1280, 720))


def test_kannala_uses_balance_zero_and_the_l1_crop():
    matrix = np.array([[844.3800659179688, 0, 964.3091430664062],
                       [0, 843.817138671875, 719.8383178710938],
                       [0, 0, 1]], dtype=np.float64)
    distortion = np.array([0.04669025167822838, 0.021036915481090546,
                           -0.007497092708945274, -0.0016333396779373288])
    choice = undistort_choice(
        "opencv_kannala_brandt", "k1,k2,k3,k4", matrix, distortion, {}, (1920, 1440))
    assert choice["kind"] == "kannala_brandt"
    new_matrix, maps = undistort_kannala(matrix, choice["applied"], (1920, 1440))
    assert maps[0].shape == (1434, 1920)
    assert np.allclose(new_matrix[0, 0], 669.60072252, atol=1e-4)
    assert np.allclose(new_matrix[1, 1], 669.15431632, atol=1e-4)
    assert np.allclose([new_matrix[0, 2], new_matrix[1, 2]], [968.27504121, 716.77472755], atol=1e-4)


def test_hs_x7_hand_points_follow_the_applied_ray_and_keep_depth():
    points = np.zeros((2, 21, 3), dtype=np.float64)
    points[0, :, :] = (0.22, -0.08, 0.55)
    points[1, 0] = (0.0, 0.0, 0.0)
    observed = np.array([1, 0], dtype=np.uint8)
    adjusted = hand_points_on_applied_rays(
        points, observed, SHARED_BROWN_MATRIX, SHARED_BROWN_DISTORTION,
        HS_X7_DISTORTION, SHARED_BROWN_MATRIX)
    assert adjusted.dtype == np.float32
    assert np.allclose(adjusted[1], points[1])
    assert np.allclose(adjusted[0, :, 2], 0.55)
    assert not np.allclose(adjusted[0, :, :2], points[0, :, :2])
    source, _ = cv2.projectPoints(
        points[0], np.zeros(3), np.zeros(3), SHARED_BROWN_MATRIX, SHARED_BROWN_DISTORTION)
    expected = cv2.undistortPoints(
        source, SHARED_BROWN_MATRIX, HS_X7_DISTORTION, P=SHARED_BROWN_MATRIX).reshape(-1, 2)
    projected = (SHARED_BROWN_MATRIX @ adjusted[0].astype(np.float64).T).T
    projected = projected[:, :2] / projected[:, 2:3]
    assert np.allclose(projected, expected, atol=1e-3)
    same = hand_points_on_applied_rays(
        points[:1], observed[:1], SHARED_BROWN_MATRIX, SHARED_BROWN_DISTORTION,
        SHARED_BROWN_DISTORTION, SHARED_BROWN_MATRIX)
    assert np.allclose(same, points[:1], atol=1e-4)
