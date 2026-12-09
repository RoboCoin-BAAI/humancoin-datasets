import io
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/Multi-Frequency-LeRobot"))

from format_convert.qiyuxiyin.convert_qiyuxiyin import (
    baseline_m,
    conversion_sources,
    delivered_camera,
    dedupe_imu,
    imu_device_text,
    kept_capture_times,
    materialize_unit,
    nominal_fps,
    open_source,
    output_name,
    require_gravity,
    require_icm42688,
    rotate_intrinsics_180,
    scale_imu,
    swapped_extrinsics,
)


UNIT = "recording_primary_box-20260916-89e7_20261029_090002_01__master-000"
PILOT = "recording_primary_box-20260810-237d_20261011_130903_01"


def _tar_bytes(name):
    content = b"{}"
    blob = io.BytesIO()
    with tarfile.open(fileobj=blob, mode="w") as tar:
        member = tarfile.TarInfo(f"{name}/meta/info.json")
        member.size = len(content)
        tar.addfile(member, io.BytesIO(content))
    return blob.getvalue()


def test_split_archive_unpacks_beside_the_parts(tmp_path):
    unit = tmp_path / UNIT
    unit.mkdir()
    data = _tar_bytes(UNIT)
    cut = max(1, len(data) // 2)
    (unit / "dataset.tar.part-000").write_bytes(data[:cut])
    (unit / "dataset.tar.part-001").write_bytes(data[cut:])
    (unit / "audit.tar.gz").write_bytes(b"audit")
    root = materialize_unit(unit)
    assert root == unit / "dataset" / UNIT
    assert (root / "meta/info.json").read_bytes() == b"{}"
    assert materialize_unit(unit) == root


def test_existing_unpack_is_reused_without_archive_parts(tmp_path):
    info = tmp_path / UNIT / "dataset" / UNIT / "meta"
    info.mkdir(parents=True)
    (info / "info.json").write_text("{}", encoding="utf-8")
    assert materialize_unit(tmp_path / UNIT) == info.parent


def test_archive_without_part_zero_is_rejected(tmp_path):
    unit = tmp_path / UNIT
    unit.mkdir()
    (unit / "dataset.tar.part-001").write_bytes(b"tar")
    with pytest.raises(RuntimeError, match="part-000"):
        materialize_unit(unit)
    assert not (unit / "dataset").exists()


def test_pilot_tar_unpacks_inside_its_session_directory(tmp_path):
    session = tmp_path / PILOT
    session.mkdir()
    (session / f"{PILOT}.tar").write_bytes(_tar_bytes(PILOT))
    assert materialize_unit(session) == session / "dataset" / PILOT
    assert open_source(session / f"{PILOT}.tar") == session / "dataset" / PILOT


def test_batch_directory_lists_downloaded_units_and_skips_download_scratch(tmp_path):
    unit = tmp_path / UNIT
    unit.mkdir()
    data = _tar_bytes(UNIT)
    (unit / "dataset.tar.part-000").write_bytes(data)
    (tmp_path / ".downloads").mkdir()
    (tmp_path / ".locks").mkdir()
    assert conversion_sources(tmp_path) == [unit]
    assert conversion_sources(unit) == [unit]


def test_unpacked_dataset_directory_is_one_source(tmp_path):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text("{}", encoding="utf-8")
    assert conversion_sources(tmp_path) == [tmp_path]
    assert open_source(tmp_path) == tmp_path


def test_nominal_fps_accepts_a_near_30_measurement():
    assert nominal_fps(30.048077) == 30
    assert nominal_fps(29.955049) == 30
    with pytest.raises(ValueError, match="near 30"):
        nominal_fps(27.5)


def test_repeated_exposure_is_dropped_and_capture_time_stays_increasing():
    camera = np.array([0, 33280, 33280, 99760], dtype=np.int64)
    duplicate = np.array([False, False, True, False])
    keep, relative, rate, origin, span = kept_capture_times(camera, duplicate)
    assert keep == [0, 1, 3]
    assert origin == 0
    assert span == 99760
    assert relative.tolist() == pytest.approx([0.0, 0.03328, 0.09976])
    assert rate == pytest.approx(2 * 1_000_000 / 99760)
    with pytest.raises(ValueError, match="Repeated exposure"):
        kept_capture_times(np.array([0, 33280]), np.array([True, False]))


def test_identical_imu_overlaps_collapse_and_conflicts_fail():
    times = np.array([10, 10, 20], dtype=np.int64)
    raw = np.array([[1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0]], dtype=np.float64)
    kept_times, kept_raw = dedupe_imu(times, raw)
    assert kept_times.tolist() == [10, 20]
    assert kept_raw.shape == (2, 6)
    conflict = raw.copy()
    conflict[1, 0] = 9
    with pytest.raises(ValueError, match="Conflicting IMU"):
        dedupe_imu(times, conflict)


def test_icm42688_scale_puts_one_g_near_gravity():
    require_icm42688("ICM42688 (6-axis, default +/-4g / +/-1000dps)")
    raw = np.array([[8192.0, 0, 0, 32.8, 0, 0]])
    scaled = scale_imu(raw)
    assert scaled[0, 0] == pytest.approx(9.80665)
    assert scaled[0, 3] == pytest.approx(np.pi / 180.0)
    assert require_gravity(np.repeat(scaled, 4, axis=0)) == pytest.approx(9.80665)
    with pytest.raises(ValueError, match="ICM42688"):
        require_icm42688("unknown imu")


def test_half_turn_moves_the_principal_point_to_the_opposite_corner():
    matrix = np.array([[600.0, 0.0, 100.0], [0.0, 610.0, 200.0], [0.0, 0.0, 1.0]])
    rotated = rotate_intrinsics_180(matrix, 1920, 1200)
    assert rotated[0, 2] == pytest.approx(1819.0)
    assert rotated[1, 2] == pytest.approx(999.0)
    assert rotated[0, 0] == 600.0


def test_supplier_baseline_is_converted_from_millimeters():
    projection = np.zeros((3, 4))
    projection[0, 0] = 633.5556291997913
    projection[0, 3] = -38407.0768512531
    assert baseline_m(projection) == pytest.approx(0.06062147518089758)


def test_derived_nori_container_uses_the_documented_imu_scale():
    device, source = imu_device_text({"imu": {"device": "ICM42688 (6-axis, default +/-4g / +/-1000dps)"}})
    assert "ICM42688" in device and source == "source-meta.json"
    device, source = imu_device_text({
        "derived_container_description": True,
        "derivation": "measured container geometry plus documented Nori layout",
    })
    assert "+/-4g" in device and "+/-1000dps" in device
    assert "Nori" in source
    with pytest.raises(ValueError, match="IMU device"):
        imu_device_text({"derived_container_description": True, "derivation": "something else"})


def test_swapped_extrinsics_reverse_a_positive_baseline():
    rotation = np.eye(3)
    translation = np.array([[58.9], [0.0], [0.0]])
    swapped_rotation, swapped_translation = swapped_extrinsics(rotation, translation)
    assert swapped_rotation.tolist() == np.eye(3).tolist()
    assert swapped_translation[0, 0] == pytest.approx(-58.9)


def test_published_camera_keeps_the_supplier_brown_model():
    calibration = {
        "image_size": [1920, 1200],
        "left_intrinsics": {"fx": 562.55, "fy": 562.54, "cx": 925.4, "cy": 629.2,
                            "dist": [-0.04501, 0.09307, 0.00143, 0.00025, -0.07356]},
        "right_intrinsics": {"fx": 559.57, "fy": 559.52, "cx": 964.9, "cy": 631.5,
                             "dist": [-0.04549, 0.1145, -0.00036, 0.00012, -0.09998]},
        "stereo_extrinsics": {"baseline_mm": 58.97},
    }
    left = delivered_camera("left", calibration, 0)
    assert left["model"] == "brown_conrady"
    assert left["undistorted"] is False and left["rectified"] is False
    assert left["distortion_coeffs"] == pytest.approx(calibration["left_intrinsics"]["dist"])
    assert left["width"] == 1920 and left["height"] == 1200
    assert delivered_camera("right", calibration, 0)["baseline_m"] == pytest.approx(0.05897)
    turned = delivered_camera("left", calibration, 180)
    assert turned["cx"] == pytest.approx(1919 - 925.4)
    assert turned["cy"] == pytest.approx(1199 - 629.2)


def test_one_episode_unit_keeps_its_directory_name():
    assert output_name("unit", 0, 1) == "unit"
    assert output_name("unit", 2, 4) == "unit__episode_000002"
