import numpy as np
import pytest
import yaml

from format_convert.prt import convert_prt as converter


@pytest.fixture
def params():
    rotation = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    return {
        "P1": [[500.0, 0.0, 630.0, 0.0], [0.0, 510.0, 350.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        "P2": [[500.0, 0.0, 630.0, -30.0], [0.0, 510.0, 350.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        "R1": rotation,
        "R2": rotation,
        "resolution": [1280, 720],
    }


def test_common_crop_preserves_center_and_excludes_blocked_corners():
    valid = np.ones((60, 80), dtype=bool)
    valid[:8, :12] = False
    valid[-10:, -9:] = False

    left, top, right, bottom = converter.common_rectified_crop(valid)

    assert (left, top, right, bottom) == (11, 8, 69, 52)
    assert valid[top:bottom, left:right].all()


def test_stereo_crop_updates_projections_and_disparity_reprojection():
    width, height = 80, 60
    intrinsics = np.array([[80.0, 0.0, width / 2], [0.0, 80.0, height / 2], [0.0, 0.0, 1.0]])
    camera = (intrinsics, np.zeros(4), np.eye(3), np.zeros(3), (width, height), None)
    right = (*camera[:3], np.array([-0.06, 0.0, 0.0]), *camera[4:])
    mask = np.ones((height, width), dtype=np.uint8)
    clear, _ = converter.stereo_geometry((camera, right), (mask, mask))
    blocked = mask.copy()
    blocked[:12, :16] = 0
    blocked[-12:, -16:] = 0

    cropped, maps = converter.stereo_geometry((camera, right), (blocked, blocked))

    left, top, right, bottom = cropped["crop_roi"]
    assert cropped["resolution"] == [right - left, bottom - top]
    assert cropped["resolution"][0] < clear["resolution"][0]
    assert all(x.shape[:2] == (bottom - top, right - left) for x, _ in maps)
    shift = np.array([left, top]) - clear["crop_roi"][:2]
    for key in ("P1", "P2"):
        np.testing.assert_allclose(np.asarray(cropped[key])[:2, 2], np.asarray(clear[key])[:2, 2] - shift)
    point = np.array([20.0, 15.0, 4.0, 1.0])
    np.testing.assert_allclose(np.asarray(cropped["Q"]) @ point,
                               np.asarray(clear["Q"]) @ (point + [*shift, 0, 0]))


def test_camera_chain_matches_rectified_projections(tmp_path, params):
    directory = tmp_path / "calibrations"

    converter.write_camera_calibration(directory, params)

    chain = yaml.safe_load((directory / "camera-camchain.yaml").read_text())
    assert list(chain) == ["cam0", "cam1"]
    for index, (camera, feature) in enumerate(zip(chain.values(), converter.CAMERAS.values())):
        assert camera["video_feature"] == feature
        assert camera["resolution"] == [1280, 720]
        assert camera["intrinsics"] == [500.0, 510.0, 630.0, 350.0]
        assert camera["distortion_coeffs"] == [0.0] * 4
        assert camera["cam_overlaps"] == [1 - index]
        assert "T_cam_imu" not in camera
        assert "timeshift_cam_imu" not in camera
    expected_transform = np.eye(4)
    expected_transform[0, 3] = -0.06
    np.testing.assert_allclose(chain["cam1"]["T_cn_cnm1"], expected_transform)
    assert not list(directory.glob("*.xml"))
    assert not (directory / "camera_imu-camchain-imucam.yaml").exists()


def test_camera_imu_chain_rectifies_transforms_and_retains_time_shifts(tmp_path, params):
    left = np.eye(4)
    left[:3, 3] = [0.01, 0.02, 0.03]
    right = left.copy()
    right[1, 3] += 0.06
    source = {
        "cam0": {"T_cam_imu": left.tolist(), "timeshift_cam_imu": 0.002},
        "cam1": {"T_cam_imu": right.tolist(), "timeshift_cam_imu": -0.003},
    }

    chain = converter.write_camera_calibration(tmp_path, params, source)
    result = yaml.safe_load((tmp_path / "camera_imu-camchain-imucam.yaml").read_text())
    for index, (key, transform) in enumerate((("cam0", left), ("cam1", right)), 1):
        expected = transform.copy()
        expected[:3] = np.asarray(params[f"R{index}"]) @ transform[:3]
        np.testing.assert_allclose(result[key]["T_cam_imu"], expected)
        assert result[key]["timeshift_cam_imu"] == source[key]["timeshift_cam_imu"]
        assert all(result[key][field] == value for field, value in chain[key].items())

    invalid = tmp_path / "invalid"
    source["cam1"]["T_cam_imu"] = left.tolist()
    with pytest.raises(ValueError, match="disagree with the rectified stereo geometry"):
        converter.write_camera_calibration(invalid, params, source)
    assert not invalid.exists()

    del source["cam1"]["timeshift_cam_imu"]
    with pytest.raises(ValueError, match="cam1.timeshift_cam_imu"):
        converter.write_camera_calibration(invalid, params, source)
    assert not invalid.exists()
