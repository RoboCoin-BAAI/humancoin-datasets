import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/Multi-Frequency-LeRobot"))

from format_convert.gigaai.convert_gigaai import imu_sample, imu_table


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
