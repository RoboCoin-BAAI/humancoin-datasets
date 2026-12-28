import json

import pytest

from humancoin_datasets.upload_data.base.publication import ANNOTATION, STEREO_KEYS
from humancoin_datasets.upload_data.wujiedongli import run


@pytest.fixture
def batch(tmp_path):
    batch = tmp_path / "batch_0000002"
    for task, index in (("task-129", 0), ("task-129", 1), ("task-130", 0)):
        sample = batch / f"{task}-episode_{index:06d}"
        (sample / "meta").mkdir(parents=True)
        features = {key: dict(dtype="video", shape=[1080, 1920, 3], fps=30) for key in STEREO_KEYS}
        features["observation.images.depth_head_left_rectified"] = dict(dtype="video")
        (sample / "meta/info.json").write_text(json.dumps(dict(codebase_version="v2.1", total_episodes=1,
                                                              features=features)))
        (sample / "meta/episodes.jsonl").write_text(json.dumps(dict(episode_index=0)))
        annotation = sample / ANNOTATION
        annotation.parent.mkdir()
        annotation.write_text(json.dumps(dict(scene_classification={"area": "study_room"},
                                              common_task_name="organize_task", task_name="organize desk")))
    return batch


def test_episode_labels_and_rgb_view_count(batch):
    sample = batch / "task-129-episode_000001"
    group = "l1_study_room_organize_task_1920x1080_30fps_2views"
    target, _ = run.plan_episode(sample, run.DESTINATION)
    assert target == f"{run.DESTINATION}{group}/l1_study_room_organize_desk_task-129_episode_000001/"
    (sample / ANNOTATION).unlink()
    with pytest.raises(ValueError, match=ANNOTATION):
        run.plan_episode(sample, run.DESTINATION)


def test_upload_requires_flat_episode_directories(batch):
    nested = batch / "task-129/episode_000000"
    nested.parent.mkdir()
    (batch / "task-129-episode_000000").rename(nested)
    with pytest.raises(ValueError, match="Invalid conversion directory"):
        run.plan_episode(nested, run.DESTINATION)


@pytest.mark.parametrize("bad_task", [None, "other task", "other_task"])
def test_upload_rejects_missing_or_other_task_name(batch, bad_task):
    sample = batch / "task-129-episode_000000"
    ann = sample / ANNOTATION
    data = json.loads(ann.read_text())
    data["task_name"] = bad_task
    ann.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="task_name|other_task"):
        run.plan_episode(sample, run.DESTINATION)
