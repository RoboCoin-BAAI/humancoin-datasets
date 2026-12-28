import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml

from format_convert.prt import convert_prt as converter


def write_sensor_chunk(tmp_path, times):
    (tmp_path / "imu").mkdir(exist_ok=True)
    (tmp_path / "slam").mkdir(exist_ok=True)
    (tmp_path / "hand_tracking").mkdir(exist_ok=True)
    (tmp_path / "chunk_timestamps.json").write_text(
        '{"start_timestamp_xrtime": 100, "end_timestamp_xrtime": 200}', encoding="utf-8")
    columns = ("ax", "ay", "az", "gx", "gy", "gz")
    (tmp_path / "imu/imu_data.jsonl").write_text("".join(
        json.dumps({"t": time, **{column: float(index) for index, column in enumerate(columns)}}) + "\n"
        for time in times), encoding="utf-8")
    pose = ("px", "py", "pz", "qx", "qy", "qz", "qw")
    (tmp_path / "slam/poses.jsonl").write_text("".join(
        json.dumps({"t": time, **{column: float(index) for index, column in enumerate(pose)}}) + "\n"
        for time in times), encoding="utf-8")
    (tmp_path / "hand_tracking/hand_keypoints.jsonl").write_text("".join(
        json.dumps({"t": time, "left": {"detected": False, "keypoints": []},
                    "right": {"detected": False, "keypoints": []}}) + "\n"
        for time in times), encoding="utf-8")


def test_sensors_are_clipped_to_the_video_time_range(tmp_path):
    write_sensor_chunk(tmp_path, [90_000, 119_000, 120_000, 150_000, 180_000, 181_000])

    features, stats = converter.write_sensors(tmp_path, tmp_path / "stage", 120_000_000, 180_000_000)

    path = tmp_path / "stage" / converter.layout.DEFAULT_DATA_PATH.format(
        **converter.EPISODE, feature_key="observation.imu")
    table = pq.read_table(path)
    assert table["timestamp"].to_pylist() == [0.0, 0.03, 0.06]
    assert stats["observation.imu"]["count"] == [3]
    assert features["observation.imu"]["fps"] == pytest.approx(33.333333333333336)


def test_sensors_still_reject_non_increasing_or_disjoint_times(tmp_path):
    write_sensor_chunk(tmp_path, [120_000, 120_000, 150_000])
    with pytest.raises(ValueError, match="non-increasing"):
        converter.write_sensors(tmp_path, tmp_path / "first", 120_000_000, 180_000_000)

    write_sensor_chunk(tmp_path, [90_000, 100_000, 110_000])
    with pytest.raises(ValueError, match="inside video range"):
        converter.write_sensors(tmp_path, tmp_path / "second", 120_000_000, 180_000_000)


def test_source_audio_is_kept_as_aac_bytes(tmp_path):
    source = tmp_path / "audio/audio.aac"
    source.parent.mkdir()
    source.write_bytes(b"original-aac-bytes")

    converter.write_audio(tmp_path, tmp_path / "stage")

    assert (tmp_path / "stage" / converter.AUDIO_PATH).read_bytes() == b"original-aac-bytes"
    (tmp_path / "stage" / converter.AUDIO_PATH).unlink()
    source.unlink()
    with pytest.raises(ValueError, match="source audio"):
        converter.write_audio(tmp_path, tmp_path / "empty")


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


def test_fixed_crop_shifts_down_and_stays_within_the_image():
    valid = np.ones((60, 80), dtype=bool)
    valid[:10, :] = False
    valid[:, :8] = False
    valid[:, -8:] = False
    centered = converter.common_rectified_crop(valid)
    left, top, right, bottom = converter.common_rectified_crop(valid, 12)

    assert bottom == 60 > centered[3]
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


@pytest.mark.parametrize("width,height", [(1800, 1352), (950, 714), (1830, 1374)])
def test_prt_uniform_resolution_preserves_stereo_depth(width, height):
    focal, baseline = 600., .065
    u, v = width / 2 - 10, height / 2 + 20
    params = dict(resolution=[width, height], crop_roi=[7, 5, width+7, height+5],
                  P1=[[focal, 0, u, 0], [0, focal, v, 0], [0, 0, 1, 0]],
                  P2=[[focal, 0, u, -baseline*focal], [0, focal, v, 0], [0, 0, 1, 0]],
                  Q=[[1, 0, 0, -u], [0, 1, 0, -v], [0, 0, 0, focal], [0, 0, 1/baseline, 0]])
    result = converter.uniform_geometry(params)
    assert result["resolution"] == [1728, 1296]
    left, top, right, bottom = result["crop_roi"]
    assert (right-left)*3 == (bottom-top)*4
    if width == 1800:
        assert (left, top, right, bottom) == (7, 6, 1807, 1356)
    scale = 1728 / (right-left)
    xyz = np.array([.12, .32, 1.5, 1.])
    def project(p):
        uv = np.asarray(p) @ xyz
        return uv[:2] / uv[2]
    for key in ("P1", "P2"):
        expected = (project(params[key]) - [left-7, top-5] + .5) * scale - .5
        np.testing.assert_allclose(project(result[key]), expected)
    x, y = project(result["P1"])
    disparity = x - project(result["P2"])[0]
    point = np.array(result["Q"]) @ [x, y, disparity, 1]
    np.testing.assert_allclose(point / point[3], xyz)
    assert converter.uniform_geometry(result) == result


def test_uniform_output_maps_match_new_camera_rays():
    k = np.array([[780., 0, 900], [0, 780., 676], [0, 0, 1.]])
    left = (k, np.zeros(4), np.eye(3), np.zeros(3), (1800, 1352), None)
    right = (*left[:3], np.array([-.06, 0, 0]), *left[4:])
    mask = np.ones((1352, 1800), dtype=np.uint8)
    params, _ = converter.stereo_geometry((left, right), (mask, mask))
    updated, maps = converter.output_geometry((left, right), params)
    for i, (xy, fraction) in enumerate(maps, 1):
        assert xy.shape == (1296, 1728, 2)
        x, y = converter.cv2.convertMaps(xy, fraction, converter.cv2.CV_32FC1)
        ray = np.linalg.solve(np.asarray(updated[f"P{i}"])[:, :3], [800., 610., 1])
        expected = converter.cv2.fisheye.distortPoints(ray[:2].reshape(1, 1, 2), k, left[1])
        np.testing.assert_allclose([x[610, 800], y[610, 800]], expected.ravel(), atol=.02)


def test_prt_video_fixed_gop_across_scene_changes(tmp_path, monkeypatch):
    import shutil
    import subprocess

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg is required for the encoder integration test")
    source = tmp_path / "source.mkv"
    target = tmp_path / "encoded" / "test.mp4"
    subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=30",
                    "-vf", "negate=enable='gte(n,42)'", "-frames:v", "95", "-c:v", "ffv1", str(source)],
                   check=True)
    actual = []
    popen = subprocess.Popen

    def capture(command, **kwargs):
        actual.extend(command)
        return popen(command, **kwargs)

    monkeypatch.setattr(converter.subprocess, "Popen", capture)
    y, x = np.indices((64, 96), dtype=np.float32)
    converter.write_video(source, target, (x, y), (96, 64), (96, 64), 95, 30, ffmpeg)
    with converter.av.open(str(target)) as container:
        frames = list(container.decode(video=0))
        assert len(frames) == 95
        assert [i for i, frame in enumerate(frames) if frame.key_frame] == [0, 30, 60, 90]
        assert all(frame.pict_type != converter.av.video.frame.PictureType.B for frame in frames)
    for option, expected in [("-preset", "fast"), ("-crf", "18"), ("-bf", "0"), ("-g", "30")]:
        assert actual[actual.index(option) + 1] == expected
