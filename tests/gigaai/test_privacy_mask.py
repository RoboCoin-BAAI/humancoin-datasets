import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from humancoin_datasets.video_privacy_blur.gigaai_mask import (
    CAMERAS, HAND_JOINTS, FaceFinder, blur_masked, border_skin, discover_clip,
    face_box_allowed, hand_work_mask, mask_clip, needs_second_pass, normalized_polygons,
    occlusion_fraction, point_hits, polygon_mask, project_points, propose_polygons,
    region_mask, skin_mask,
)
from humancoin_datasets.video_privacy_blur.worker import inspect_video

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


def skin_color():
    patch = np.array([[[90, 150, 110]]], dtype=np.uint8)
    return cv2.cvtColor(patch, cv2.COLOR_YCrCb2BGR)[0, 0]


def paint(shape, bottom=False, center=False, side=False):
    # Blue stays outside the widened skin gate. Neutral gray does not.
    frame = np.full(shape, (80, 20, 20), dtype=np.uint8)
    color = skin_color()
    height, width = shape[:2]
    if bottom:
        frame[int(height * 0.86):] = color
    if center:
        frame[height // 3: height // 3 + 16, width // 3: width // 3 + 24] = color
    if side:
        frame[height // 3: height // 3 + 20, -8:] = color
    return frame


def test_border_skin_keeps_the_chin_and_drops_the_center():
    bottom = paint((80, 120, 3), bottom=True)
    center = paint((80, 120, 3), center=True)
    assert skin_mask(bottom).mean() > 10
    assert propose_polygons([bottom] * 5, 0.24, 0.6, 0.004)
    assert propose_polygons([center] * 5, 0.24, 0.6, 0.004) == []
    assert propose_polygons([paint((80, 120, 3), side=True)] * 5, 0.24, 0.6, 0.004) == []
    edge = border_skin(skin_mask(bottom), 0.24)
    assert edge[-1].any()
    assert not edge[20].any()


def test_work_area_is_removed_from_the_fixed_polygon():
    frame = paint((80, 120, 3), bottom=True)
    work = np.zeros(frame.shape[:2], dtype=bool)
    work[:, :60] = True
    polygons = propose_polygons([frame] * 4, 0.24, 0.6, 0.004, work)
    covered = polygon_mask(frame.shape[:2], polygons)
    assert covered[-2, 90]
    assert not covered[-2, 20]


def test_detection_boxes_do_not_cover_hand_work_area():
    shape = (48, 64, 3)
    polygons = [[[0.2, 0.8], [0.8, 0.8], [0.8, 1.0], [0.2, 1.0]]]
    fixed = polygon_mask(shape[:2], polygons)
    mask = region_mask(shape, polygons, [((8, 8, 40, 36), False)], 1.5, 1.35)
    assert mask[20, 24]
    work = hand_work_mask(shape[:2], np.array([[24.0, 20.0]]))
    protected = fixed | (mask & ~fixed & ~work)
    assert not protected[20, 24]
    assert protected[44, 32]


def test_mid_frame_detections_are_rejected():
    shape = (100, 120, 3)
    assert face_box_allowed((40, 80, 60, 95), shape, 0.12)
    assert face_box_allowed((40, 5, 60, 25), shape, 0.12)
    assert not face_box_allowed((40, 40, 70, 70), shape, 0.12)


def test_union_covers_the_polygon_and_a_detection_box():
    shape = (48, 64, 3)
    polygons = [[[0.2, 0.8], [0.8, 0.8], [0.8, 1.0], [0.2, 1.0]]]
    mask = region_mask(shape, polygons, [((4, 4, 16, 14), False)], 1.5, 1.35)
    assert mask[44, 32]
    assert mask[8, 10]
    assert not mask[24, 32]


def test_blur_changes_only_masked_pixels():
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    frame[::2] = 255
    mask = np.zeros((40, 40), dtype=bool)
    mask[8:32, 8:32] = True
    blurred = blur_masked(frame, mask, 9)
    assert np.array_equal(blurred[~mask], frame[~mask])
    assert not np.array_equal(blurred[mask], frame[mask])


def test_projection_and_occlusion():
    projection = np.array([[100.0, 0, 32, 0], [0, 100.0, 16, 0], [0, 0, 1, 0]])
    points = np.array([[[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]])
    pixels = project_points(points, projection)
    assert pixels.shape == (1, 2, 2)
    assert pixels[0, 0, 0] == pytest.approx(32)
    assert pixels[0, 0, 1] == pytest.approx(16)
    assert np.isnan(pixels[0, 1]).all()
    mask = np.zeros((48, 64), dtype=bool)
    mask[16, 32] = True
    assert occlusion_fraction(mask, pixels[0]) == pytest.approx(1.0)
    assert point_hits(mask, pixels[0]) == (1, 1)
    disks = hand_work_mask((48, 64), pixels)
    assert disks[16, 32]


def test_polygon_coordinates_and_second_pass():
    assert len(normalized_polygons([[0, 1], [1, 1], [0.5, 0]])) == 1
    with pytest.raises(ValueError):
        normalized_polygons([[0, 1], [1.2, 0], [0.5, 0]])
    assert needs_second_pass([(0, 0, 10, 10)], [], 5)
    assert needs_second_pass([(0, 0, 10, 10)], [(80, 0, 90, 10)], 12)
    assert not needs_second_pass([], [], 12)
    calls = []

    def detect(frame, which):
        calls.append(which)
        if which == "review":
            return [(40, 0, 50, 10)]
        return [(0, 0, 10, 10)] if len(calls) == 1 else [(80, 0, 90, 10)]

    finder = FaceFinder(detect, (100, 120, 3), 0.12, 1.5)
    finder(np.zeros((100, 120, 3), dtype=np.uint8))
    found = finder(np.zeros((100, 120, 3), dtype=np.uint8))
    assert "review" in calls
    assert found
    assert finder.secondary_boxes


def write_clip(root, frames, ffmpeg):
    root.mkdir(parents=True)
    for side in CAMERAS.values():
        path = root / "videos" / "chunk-000" / side / "episode_000000.mp4"
        path.parent.mkdir(parents=True)
        height, width = frames[0].shape[:2]
        payload = b"".join(np.ascontiguousarray(frame).tobytes() for frame in frames)
        completed = subprocess.run(
            [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
             "-r", "30", "-i", "pipe:0", "-an", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", str(path)],
            input=payload, capture_output=True)
        if completed.returncode:
            raise RuntimeError(completed.stderr.decode())
    return root


def checker_frames():
    frame = np.full((48, 64, 3), 90, dtype=np.uint8)
    for y in range(36, 48):
        frame[y, :, :] = (((np.arange(64) // 2) + (y // 2)) % 2)[:, None] * 255
    return [frame.copy() for _ in range(6)]


@pytest.mark.skipif(not FFMPEG or not FFPROBE, reason="ffmpeg and ffprobe are required")
def test_mask_keeps_timing_and_leaves_the_work_pixel(tmp_path):
    clip = write_clip(tmp_path / "clip_0625-0641", checker_frames(), FFMPEG)
    sentinel = clip / "meta" / "info.json"
    sentinel.parent.mkdir()
    sentinel.write_text("unchanged", encoding="utf-8")
    import pyarrow as pa
    import pyarrow.parquet as pq
    columns = {f"{name}_{axis}": [0.0 if axis != "z" else 1.0] for name in HAND_JOINTS for axis in "xyz"}
    hand = clip / "data" / "chunk-000" / "episode_000000" / "observation.raw_hand_left_points.parquet"
    hand.parent.mkdir(parents=True)
    pq.write_table(pa.table(columns), hand)
    hand_bytes = hand.read_bytes()
    projection = [[100.0, 0, 32, 0], [0, 100.0, 16, 0], [0, 0, 1, 0]]
    (clip / "calibrations").mkdir()
    (clip / "calibrations" / "rectify_params.yaml").write_text(
        json.dumps({"P1": projection, "P2": projection}), encoding="utf-8")
    calls = {"n": 0}

    def detect(frame, which):
        calls["n"] += 1
        if which == "review":
            return [(4, 4, 12, 12)]
        return [(2, 2, 10, 10)]

    bottom = [[0.2, 0.75], [0.8, 0.75], [0.8, 1.0], [0.2, 1.0]]
    config = dict(regions={"left": bottom, "right": bottom}, threads=1, ffmpeg=FFMPEG,
                  weights_sha256="test", device="cpu")
    state = tmp_path / "state"
    source = clip / "videos" / "chunk-000" / CAMERAS["left"] / "episode_000000.mp4"
    before_capture = cv2.VideoCapture(str(source))
    ok, before = before_capture.read()
    before_capture.release()
    assert ok
    assert mask_clip(clip, state, config, detect) == ["completed", "completed"]
    assert calls["n"] > 0
    used = calls["n"]
    assert mask_clip(clip, state, config, detect) == ["skipped", "skipped"]
    assert calls["n"] == used
    info = inspect_video(source)
    assert info["frames"] == 6
    assert (info["width"], info["height"]) == (64, 48)
    decoded = cv2.VideoCapture(str(source))
    ok, frame = decoded.read()
    decoded.release()
    assert ok
    assert abs(int(frame[16, 32, 0]) - int(before[16, 32, 0])) < 12
    assert abs(int(frame[44, 32, 0]) - int(before[44, 32, 0])) > 20
    report = json.loads((state / "reports" / f"{clip.name}_left.json").read_text())
    assert report["empty_mask_frames"] == 0
    assert report["fixed_work_overlap"] > 0
    assert report["hand_points_covered"] == 0
    assert hand.read_bytes() == hand_bytes
    assert sentinel.read_text(encoding="utf-8") == "unchanged"


@pytest.mark.skipif(not FFMPEG or not FFPROBE, reason="ffmpeg and ffprobe are required")
def test_output_dir_keeps_the_original_video(tmp_path):
    clip = write_clip(tmp_path / "clip_preview", checker_frames(), FFMPEG)
    source = clip / "videos" / "chunk-000" / CAMERAS["left"] / "episode_000000.mp4"
    original = source.read_bytes()
    bottom = [[0.2, 0.75], [0.8, 0.75], [0.8, 1.0], [0.2, 1.0]]
    output = tmp_path / "preview"
    config = dict(regions={"left": bottom, "right": bottom}, threads=1, ffmpeg=FFMPEG,
                  weights_sha256="test", device="cpu", output_dir=str(output))
    assert mask_clip(clip, tmp_path / "state", config, detect=lambda frame, which: []) == ["completed", "completed"]
    assert source.read_bytes() == original
    copied = output / clip.name / f"{CAMERAS['left']}.mp4"
    assert inspect_video(copied)["frames"] == 6
    assert copied.read_bytes() != original
    assert mask_clip(clip, tmp_path / "state", config, detect=lambda frame, which: []) == ["skipped", "skipped"]
    assert source.read_bytes() == original


@pytest.mark.skipif(not FFMPEG or not FFPROBE, reason="ffmpeg and ffprobe are required")
def test_missing_region_is_refused_and_the_video_stays(tmp_path):
    frame = paint((48, 64, 3))
    clip = write_clip(tmp_path / "clip_blank", [frame] * 4, FFMPEG)
    original = (clip / "videos" / "chunk-000" / CAMERAS["left"] / "episode_000000.mp4").read_bytes()
    with pytest.raises(RuntimeError, match="no face polygon"):
        mask_clip(clip, tmp_path / "state", dict(regions={}, threads=1, device="cpu"), detect=lambda frame, which: [])
    assert (clip / "videos" / "chunk-000" / CAMERAS["left"] / "episode_000000.mp4").read_bytes() == original
    report = json.loads((tmp_path / "state" / "reports" / f"{clip.name}_left.json").read_text())
    assert report["status"] == "review"


def test_discover_writes_a_bottom_polygon_without_replacing(tmp_path, monkeypatch):
    frame = paint((48, 64, 3), bottom=True)
    clip = tmp_path / "clip_discover"
    video = clip / "videos" / "chunk-000" / CAMERAS["left"] / "episode_000000.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"original-video")
    monkeypatch.setattr(
        "humancoin_datasets.video_privacy_blur.gigaai_mask.sample_frames",
        lambda path, count: [frame] * 4)
    found = discover_clip(clip, tmp_path / "state", {})
    assert found["left"] and found["right"]
    assert (tmp_path / "state" / "review" / clip.name / "left_region.jpg").is_file()
    assert video.read_bytes() == b"original-video"
