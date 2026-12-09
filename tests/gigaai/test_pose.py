import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/Multi-Frequency-LeRobot"))

from format_convert.gigaai.convert_gigaai import (
    OUTPUT_SIZE, calibration_documents, center_crop_to_size, rig_pose_tables)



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
    imu = dict(
        quaternion_order="xyzw", coordinate_frame="cam_left", child_frame="imu",
        transform="p_cam_left = T @ p_imu",
        source_feature="/calibration/imu t_cam0_imu", translation_unit="m",
        parent_frame="cam0", source_child_frame="imu0",
        x=0.031, y=0.0, z=-0.016, qx=0.0, qy=0.0, qz=0.0, qw=1.0,
        matrix=[[1, 0, 0, 0.031], [0, 1, 0, 0], [0, 0, 1, -0.016], [0, 0, 0, 1]])
    _, geometry, rectify = calibration_documents(
        "clip", tmp_path, {"left": camera, "right": dict(camera)}, params, (4, 4), (0, 0, 4, 4),
        2, 30.0, [0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], imu_extrinsic=imu)
    stored = rectify["head_to_cam_left"]
    assert stored["transform"] == geometry["head_to_cam_left"]["transform"]
    assert stored["x"] == pytest.approx(0.03)
    assert stored["matrix"][0][3] == pytest.approx(0.03)
    assert geometry["raw_hand_points_frame"] == "rectified left camera"
    assert geometry["imu_to_cam_left"]["x"] == pytest.approx(0.031)
    assert rectify["imu_to_cam_left"]["matrix"][0][3] == pytest.approx(0.031)


def test_rig_poses_reject_a_changing_head_extrinsic():
    frames = {
        0: {"head": world(0.0), "cam0": world(0.03)},
        1: {"head": world(1.0), "cam0": world(1.05)},
    }
    with pytest.raises(ValueError, match="extrinsic changes"):
        rig_pose_tables(frames, 2)


def test_center_crop_pins_a_fixed_output_size():
    height, width = 1198, 1920
    maps = [(np.zeros((height, width), np.float32), np.zeros((height, width), np.float32))] * 2
    params = {
        "P1": np.array([[400.0, 0, 960.0, 0], [0, 400.0, 599.0, 0], [0, 0, 1, 0]]),
        "P2": np.array([[400.0, 0, 960.0, -24.0], [0, 400.0, 599.0, 0], [0, 0, 1, 0]]),
        "Q": np.eye(4, dtype=float),
    }
    cropped, updated, size, roi = center_crop_to_size(
        maps, params, (width, height), (0, 0, width, height), OUTPUT_SIZE)
    assert size == OUTPUT_SIZE
    assert cropped[0][0].shape == (OUTPUT_SIZE[1], OUTPUT_SIZE[0])
    assert roi == (0, 16, 1920, 1182)
    assert updated["P1"][1, 2] == pytest.approx(599.0 - 16)
    with pytest.raises(ValueError, match="smaller than fixed output"):
        center_crop_to_size(maps, params, (width, 1000), (0, 0, width, 1000), OUTPUT_SIZE)
