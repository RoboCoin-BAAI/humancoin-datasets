import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/Multi-Frequency-LeRobot"))

from format_convert.gigaai.convert_gigaai import imu_sample, imu_table, imu_to_cam_left, quat_xyzw, vec3


def test_imu_table_keeps_the_measured_rate():
    times, values, rate = imu_table([(0.0, [1, 2, 3, 4, 5, 6]), (0.01, [0, 0, 0, 0, 0, 0])])
    assert len(times) == 2 and values.shape == (2, 6)
    assert rate == pytest.approx(100.0)


def test_imu_table_rejects_a_backward_timestamp():
    with pytest.raises(ValueError, match="strictly increasing"):
        imu_table([(0.02, [0] * 6), (0.01, [0] * 6)])


def test_missing_imu_stays_empty():
    assert imu_table([]) is None


def test_omitted_protobuf_axis_is_zero():
    decoded = {
        "timestamp_ns": "1000",
        "linear_acceleration_m_s2": {"x": 1.0, "y": 2.0, "z": 3.0},
        "angular_velocity_rad_s": {"x": 4.0, "y": 5.0},
    }
    time_s, values = imu_sample(decoded, 1000)
    assert time_s == pytest.approx(1e-6)
    assert values == [1.0, 2.0, 3.0, 4.0, 5.0, 0.0]


def test_imu_to_cam_left_stores_supplier_extrinsic():
    decoded = {
        "imu_id": "imu0",
        "rate_hz": 200.0,
        "time_offset_ns": 0,
        "calibration_source": "factory",
        "t_cam0_imu": {
            "parent_frame": "cam0",
            "child_frame": "imu0",
            "pose": {
                "position_m": {"x": 0.03, "y": 0.0, "z": -0.01},
                "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
            },
        },
    }
    stored = imu_to_cam_left(decoded)
    assert stored["transform"] == "p_cam_left = T @ p_imu"
    assert stored["x"] == pytest.approx(0.03)
    assert stored["z"] == pytest.approx(-0.01)
    assert stored["matrix"][0][3] == pytest.approx(0.03)
    assert stored["rate_hz"] == 200.0


def test_identity_rotation_with_omitted_zero_axes():
    assert quat_xyzw({"w": 1.0}) == [0.0, 0.0, 0.0, 1.0]
    assert vec3({"x": 0.5}) == [0.5, 0.0, 0.0]


def test_imu_to_cam_left_accepts_omitted_zero_axes():
    stored = imu_to_cam_left({
        "t_cam0_imu": {
            "parent_frame": "cam0",
            "child_frame": "imu0",
            "pose": {"position_m": {"x": 0.03}, "orientation": {"w": 1.0}},
        },
    })
    assert [stored[name] for name in ("x", "y", "z", "qx", "qy", "qz", "qw")] == [0.03, 0, 0, 0, 0, 0, 1]


def test_imu_to_cam_left_rejects_unexpected_frames():
    with pytest.raises(ValueError, match="Unexpected IMU extrinsic frames"):
        imu_to_cam_left({
            "t_cam0_imu": {
                "parent_frame": "imu0",
                "child_frame": "cam0",
                "pose": {
                    "position_m": {"x": 0.0, "y": 0.0, "z": 0.0},
                    "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                },
            },
        })
