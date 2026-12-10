import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/Multi-Frequency-LeRobot"))

from format_convert.gigaai.convert_gigaai import (
    OUTPUT_SIZE, calibration_documents, check_horizontal_fov, check_vignette, fit_centered_rectification,
    maps_inside_source, rig_pose_tables)
from humancoin_datasets.stereo_rectification.equidistant import EquidistantCameraModel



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


# Recording 019d526d-a153: OpenCV's balance=0 estimate put the principal point at x=-1014.
LEFT = ([624.790139973458, 624.2152151759393, 932.2435075315253, 602.7531402640246],
        [-0.027839927758820285, 0.006908939891130612, -0.005022769583584062, 0.0008207258996401751])
RIGHT = ([621.3426334336854, 620.8687951910734, 939.9609249457233, 594.4748748521598],
         [-0.02687062812055272, 0.006015281246576372, -0.004124433202531433, 0.0005418034046032047])
LEFT_TO_RIGHT = np.array([
    [0.9999828926249654, 0.0002959001260896731, 0.005841823390190526, -0.05889717450612042],
    [-0.00029351148840214445, 0.9999998729825803, -0.00040973873297615545, -0.00027718447003794225],
    [-0.005841943889919944, 0.000408017081143747, 0.999982852459805, -0.0006760205803751915]])


def fit(left_cx_shift=0.0):
    left = (LEFT[0][:2] + [LEFT[0][2] + left_cx_shift, LEFT[0][3]], LEFT[1])
    models = [EquidistantCameraModel(*intrinsics, *distortion) for intrinsics, distortion in (left, RIGHT)]
    params = EquidistantCameraModel.stereo_rectify(
        models[0], models[1], (1920, 1200), LEFT_TO_RIGHT[:, :3].copy(),
        LEFT_TO_RIGHT[:, 3:].copy(), balance=0.0)
    return params, fit_centered_rectification(models, params, (1920, 1200), OUTPUT_SIZE)


def test_centered_rectification_fixes_the_unstable_opencv_principal_point():
    raw, (params, maps) = fit()
    assert raw["P1"][0, 2] < 0
    width, height = OUTPUT_SIZE
    for key in ("P1", "P2"):
        assert params[key][0, 2] == pytest.approx((width - 1) / 2)
        assert params[key][1, 2] == pytest.approx((height - 1) / 2)
    assert params["P1"][0, 0] == params["P2"][0, 0]
    assert params["P2"][0, 3] / params["P2"][0, 0] == pytest.approx(raw["P2"][0, 3] / raw["P2"][0, 0])
    assert maps[0][0].shape == (height, width)
    assert maps_inside_source(maps, (1920, 1200))
    shifted = fit(1.0)[1][0]
    assert shifted["P1"][0, 0] == pytest.approx(params["P1"][0, 0], rel=0.01)
    assert 100 < check_horizontal_fov(params["P1"][0, 0], width) < 150


def test_horizontal_fov_outside_the_known_rig_range_fails():
    with pytest.raises(ValueError, match="outside 100-150 deg"):
        check_horizontal_fov(2000.0, 1920)
    with pytest.raises(ValueError, match="outside 100-150 deg"):
        check_horizontal_fov(200.0, 1920)


def test_vignette_rejects_pixels_black_in_every_sample():
    peak = np.full((100, 100), 120, np.uint8)
    peak[0, :50] = 3
    assert check_vignette(peak, "left") == pytest.approx(0.005)
    peak[:10, :10] = 0
    with pytest.raises(ValueError, match="black in every sampled frame"):
        check_vignette(peak, "left")
