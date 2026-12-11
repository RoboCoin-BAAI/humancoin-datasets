import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

CONVERTER = (Path(__file__).resolve().parents[2]
             / "third_party/Multi-Frequency-LeRobot/format_convert/wuxihuazhi/convert_wuxihuazhi.py")
spec = importlib.util.spec_from_file_location("convert_wuxihuazhi", CONVERTER)
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)

PERIOD = 2_523_000
START = 1_750_000_000_000


def write_stream(path, stamps, values):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["timestamp_ns", "x", "y", "z"])
        for stamp, row in zip(stamps, values):
            writer.writerow([int(stamp), *row])


def episode(tmp_path, accel_stamps, gyro_stamps):
    accel_stamps, gyro_stamps = np.asarray(accel_stamps), np.asarray(gyro_stamps)
    accel = np.column_stack([np.full(len(accel_stamps), 9.8), np.zeros(len(accel_stamps)), np.ones(len(accel_stamps))])
    seconds = (gyro_stamps - START) / 1e9
    gyro = np.column_stack([seconds, 2 * seconds, np.full(len(gyro_stamps), 0.5)])
    write_stream(tmp_path / "accel.csv", accel_stamps, accel)
    write_stream(tmp_path / "gyro.csv", gyro_stamps, gyro)
    return tmp_path


def grid(count, offset=0):
    return START + offset + PERIOD * np.arange(count)


def check_gyro(times, values, first):
    seconds = (first - START) / 1e9 + times
    assert np.allclose(values[:, 3], seconds, atol=1e-6)
    assert np.allclose(values[:, 4], 2 * seconds, atol=1e-6)
    assert np.allclose(values[:, 5], 0.5)
    assert np.allclose(values[:, 0], 9.8)


def test_identical_stamps_pass_through(tmp_path):
    times, values, rate = convert.load_imu(episode(tmp_path, grid(400), grid(400)))
    assert len(times) == 400 and times[0] == 0
    assert rate == pytest.approx(1e9 / PERIOD)
    check_gyro(times, values, grid(400)[0])


def test_nanosecond_jitter_is_aligned(tmp_path):
    gyro = grid(400)
    gyro[[37, 211]] += [-793, 52]
    times, values, _ = convert.load_imu(episode(tmp_path, grid(400), gyro))
    assert len(times) == 400
    check_gyro(times, values, grid(400)[0])


def test_half_period_interleave_is_interpolated(tmp_path):
    times, values, _ = convert.load_imu(episode(tmp_path, grid(400), grid(400, PERIOD // 2)))
    first = grid(400)[1]
    assert len(times) == 399
    check_gyro(times, values, first)


def test_interleave_with_one_extra_gyro_sample(tmp_path):
    times, values, _ = convert.load_imu(episode(tmp_path, grid(400, PERIOD // 2), grid(401)))
    assert len(times) == 400
    check_gyro(times, values, grid(400, PERIOD // 2)[0])


def test_gyro_starting_late_trims_accel(tmp_path):
    times, values, _ = convert.load_imu(episode(tmp_path, grid(400), grid(400)[3:]))
    assert len(times) == 397
    check_gyro(times, values, grid(400)[3])


def test_gap_is_rejected(tmp_path):
    gyro = np.delete(grid(401), 200)
    with pytest.raises(ValueError, match="Gyro has a sample gap"):
        convert.load_imu(episode(tmp_path, grid(400, PERIOD // 2), gyro))


def test_rate_mismatch_is_rejected(tmp_path):
    gyro = START + int(PERIOD * 1.05) * np.arange(380)
    with pytest.raises(ValueError, match="rates differ"):
        convert.load_imu(episode(tmp_path, grid(400), gyro))


def test_large_trim_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="timestamps differ"):
        convert.load_imu(episode(tmp_path, grid(400), grid(400)[20:]))
