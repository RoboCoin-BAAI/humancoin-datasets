import json
from pathlib import Path

import pytest

from humancoin_datasets.download_data_gpu.base.batch import read_mapping
from humancoin_datasets.upload_data.wujiedongli import run


@pytest.fixture
def batch(tmp_path):
    batch = tmp_path / "batch_0000002"
    for task, index in (("task-129", 0), ("task-129", 1), ("task-130", 0)):
        sample = batch / f"{task}-episode_{index:06d}"
        (sample / "meta").mkdir(parents=True)
        features = {key: dict(dtype="video", shape=[1080, 1920, 3], fps=30) for key in run.STEREO_KEYS}
        features["observation.images.depth_head_left_rectified"] = dict(dtype="video")
        (sample / "meta/info.json").write_text(json.dumps(dict(codebase_version="v2.1", total_episodes=1,
                                                              features=features)))
        (sample / "meta/episodes.jsonl").write_text(json.dumps(dict(episode_index=0)))
        annotation = sample / run.ANNOTATION
        annotation.parent.mkdir()
        annotation.write_text(json.dumps(dict(scene_classification={"area": "study_room"},
                                              common_task_name="organize_task", task_name="organize desk")))
    return batch


def test_dry_run_checks_labels_before_contacting_ks3(batch, capsys, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Dry run should not contact KS3 or load video frames")

    monkeypatch.setattr(run, "KS3", unexpected)
    monkeypatch.setattr(run, "validate_dataset_load", unexpected)
    args = ["--batch-dir", str(batch), "--dry-run"]
    group = "l1_study_room_organize_task_1920x1080_30fps_2views"
    assert run.main(args) == 0
    output = capsys.readouterr().out
    assert len(output.splitlines()) == 3
    assert f"{run.DESTINATION}{group}/l1_study_room_organize_desk_task-129_episode_000001/" in output

    annotation = batch / "task-129-episode_000001" / run.ANNOTATION
    annotation.unlink()
    with pytest.raises(SystemExit) as error:
        run.main(args)
    assert error.value.code == 2
    assert str(annotation) in capsys.readouterr().err


def test_upload_requires_flat_episode_directories(batch):
    nested = batch / "task-129/episode_000000"
    nested.parent.mkdir()
    (batch / "task-129-episode_000000").rename(nested)
    with pytest.raises(ValueError, match="Invalid conversion directory"):
        run.plan(batch, run.DESTINATION)


@pytest.mark.parametrize("partial", [False, True])
def test_verified_upload_publishes_a_gpu_mapping_for_split_tasks(batch, monkeypatch, partial):
    checked, uploaded, objects = [], [], {}

    def check(sample, repo_id, info, mode):
        assert repo_id.startswith("HumanCOIN/l1_") and mode == "sampled"
        checked.append(sample)

    class Client:
        def upload_directory(self, sample, target, *, recursive_copy, exclude):
            assert sample == checked[-1] and recursive_copy and exclude == ("annotation/argus",)
            if partial and len(checked) == 2:
                raise RuntimeError("Upload verification failed")
            uploaded.append(target)
            return {"files": 2}

        def copy(self, source, target):
            assert len(checked) == 3
            if source.startswith("ks3://"):
                Path(target).write_bytes(objects[source])
            else:
                objects[target] = Path(source).read_bytes()

    monkeypatch.setattr(run, "KS3", lambda *args: Client())
    monkeypatch.setattr(run, "validate_dataset_load", check)
    assert run.main(["--batch-dir", str(batch)]) == int(partial)
    csv = batch.parent / "final_batch_csv" / (batch.name + ".csv")
    assert objects == {run.DESTINATION + "final_batch_csv/" + csv.name: csv.read_bytes()}
    rows = read_mapping(csv, run.DESTINATION)
    tasks = ["task-129/"] * (1 if partial else 2) + ["task-130/"]
    assert [row["original_path"] for row in rows] == [run.SOURCE + task for task in tasks]
    assert [row["final_path"] for row in rows] == uploaded
