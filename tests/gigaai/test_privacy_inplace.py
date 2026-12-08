import pytest

from humancoin_datasets.video_privacy_blur.gigaai_inplace import discover, main

STEM = "019d4f4c-5f53-75be-80c8-b6eea76083cc_0625-0641"
CAMERAS = (
    "observation.images.head_left_rectified",
    "observation.images.head_right_rectified",
)


def write_clip(batch, stem=STEM):
    clip = batch / stem
    for camera in CAMERAS:
        video = clip / "videos" / "chunk-000" / camera
        video.mkdir(parents=True)
        (video / "episode_000000.mp4").write_bytes(b"frame")
    return clip


def test_discover_selects_both_rectified_videos(tmp_path):
    write_clip(tmp_path / "batch_0000001")
    videos, errors = discover(tmp_path, 1, 1)
    assert errors == []
    assert [path.name for path in videos] == ["episode_000000.mp4", "episode_000000.mp4"]
    assert [path.parent.name for path in videos] == list(CAMERAS)


def test_discover_rejects_a_non_clip_directory(tmp_path):
    batch = tmp_path / "batch_0000001"
    write_clip(batch)
    (batch / "preview").mkdir()
    videos, errors = discover(tmp_path, 1, 1)
    assert videos
    assert any("Unexpected batch entry" in item and item.endswith("preview") for item in errors)


def test_discover_rejects_a_missing_camera(tmp_path):
    clip = write_clip(tmp_path / "batch_0000001")
    (clip / "videos/chunk-000/observation.images.head_right_rectified/episode_000000.mp4").unlink()
    videos, errors = discover(tmp_path, 1, 1)
    assert len(videos) == 1
    assert any("Missing or symlink video" in item and "head_right_rectified" in item for item in errors)


def test_dry_run_stops_before_replacing_videos(tmp_path):
    root = tmp_path / "data"
    write_clip(root / "batch_0000001")
    state = tmp_path / "state"
    assert main(["--root", str(root), "--start", "1", "--end", "1",
                 "--state-dir", str(state), "--dry-run"]) == 0
    assert not state.exists()


def test_state_directory_must_stay_outside_the_dataset(tmp_path):
    write_clip(tmp_path / "batch_0000001")
    with pytest.raises(SystemExit) as caught:
        main(["--root", str(tmp_path), "--state-dir", str(tmp_path / "batch_0000001" / "state"),
             "--dry-run"])
    assert caught.value.code == 2
