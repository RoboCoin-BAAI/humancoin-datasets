import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/Multi-Frequency-LeRobot"))

from format_convert.gigaai.convert_gigaai import calibration_documents, rig_pose_tables


def world(x):
    matrix = np.eye(4)
    matrix[0, 3] = x
    return ("world", matrix)


def test_rig_poses_repeat_the_head_extrinsic_and_keep_a_gap_at_zero():
    frames = {
        0: {"head": world(0.0), "cam0": world(0.03)},
        1: {"head": world(1.0), "cam0": world(1.03)},
    }
    camera, head, extrinsic, missing = rig_pose_tables(frames, 3)
    assert missing == [2]
    assert camera[2].tolist() == [0.0] * 7
    assert head[2].tolist() == [0.0] * 7
    assert head[1, 0] == pytest.approx(1.0)
    assert camera[1, 0] == pytest.approx(1.03)
    assert extrinsic[:, 0].tolist() == pytest.approx([0.03, 0.03, 0.03])


def test_rectify_params_store_the_rigid_head_extrinsic(tmp_path):
    camera = dict(fx=2.0, fy=2.0, cx=1.0, cy=1.0, source_fx=3.0, source_fy=3.0,
                  source_cx=1.0, source_cy=1.0, source_distortion_coeffs=[0.0, 0.0, 0.0, 0.0])
    params = {
        "R1": np.eye(3), "R2": np.eye(3), "Q": np.eye(4),
        "P1": np.array([[2, 0, 1, 0], [0, 2, 1, 0], [0, 0, 1, 0]], dtype=float),
        "P2": np.array([[2, 0, 1, -0.12], [0, 2, 1, 0], [0, 0, 1, 0]], dtype=float),
    }
    _, geometry, rectify = calibration_documents(
        "clip", tmp_path, {"left": camera, "right": dict(camera)}, params, (4, 4), (0, 0, 4, 4),
        2, 30.0, [0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    stored = rectify["head_to_cam_left"]
    assert stored["transform"] == geometry["head_to_cam_left"]["transform"]
    assert stored["x"] == pytest.approx(0.03)
    assert stored["matrix"][0][3] == pytest.approx(0.03)
    assert geometry["raw_hand_points_frame"] == "rectified left camera"


def test_rig_poses_reject_a_changing_head_extrinsic():
    frames = {
        0: {"head": world(0.0), "cam0": world(0.03)},
        1: {"head": world(1.0), "cam0": world(1.05)},
    }
    with pytest.raises(ValueError, match="extrinsic changes"):
        rig_pose_tables(frames, 2)
