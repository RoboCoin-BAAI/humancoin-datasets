import pytest

from humancoin_datasets.video_privacy_blur.wuxihuazhi_inplace import discover, main

NAME = "143424_episode_000001"
CAMERAS = (
    "observation.images.head_left_rectified",
    "observation.images.head_right_rectified",
)


def write_episode(batch, name=NAME):
    episode = batch / name
    (episode / "meta").mkdir(parents=True)
    (episode / "meta/info.json").write_text("{}")
    for camera in CAMERAS:
        video = episode / "videos" / "chunk-000" / camera
        video.mkdir(parents=True)
        (video / "episode_000000.mp4").write_bytes(b"frame")
    return episode


def test_discover_selects_both_rectified_videos(tmp_path):
    write_episode(tmp_path / "batch_0000001")
    videos, errors = discover(tmp_path, 1, 1)
    assert errors == []
    assert [path.parent.name for path in videos] == list(CAMERAS)


def test_discover_ignores_hidden_staging_directories(tmp_path):
    batch = tmp_path / "batch_0000001"
    write_episode(batch)
    (batch / ".143425_episode_000000-tmp").mkdir()
    videos, errors = discover(tmp_path, 1, 1)
    assert errors == [] and len(videos) == 2


def test_discover_rejects_unexpected_and_unconverted_entries(tmp_path):
    batch = tmp_path / "batch_0000001"
    write_episode(batch)
    (batch / "preview").mkdir()
    (batch / "143425_episode_000000").mkdir()
    _, errors = discover(tmp_path, 1, 1)
    assert any("Unexpected batch entry" in item and item.endswith("preview") for item in errors)
    assert any("Not a converted episode" in item for item in errors)


def test_discover_rejects_a_missing_camera(tmp_path):
    episode = write_episode(tmp_path / "batch_0000001")
    (episode / "videos/chunk-000/observation.images.head_right_rectified/episode_000000.mp4").unlink()
    videos, errors = discover(tmp_path, 1, 1)
    assert len(videos) == 1
    assert any("Missing or symlink video" in item and "head_right_rectified" in item for item in errors)


def test_dry_run_stops_before_replacing_videos(tmp_path):
    root = tmp_path / "data"
    write_episode(root / "batch_0000001")
    state = tmp_path / "state"
    assert main(["--root", str(root), "--start", "1", "--end", "1",
                 "--state-dir", str(state), "--dry-run"]) == 0
    assert not state.exists()


def test_state_directory_must_stay_outside_the_dataset(tmp_path):
    write_episode(tmp_path / "batch_0000001")
    with pytest.raises(SystemExit) as caught:
        main(["--root", str(tmp_path), "--state-dir", str(tmp_path / "batch_0000001" / "state"), "--dry-run"])
    assert caught.value.code == 2
