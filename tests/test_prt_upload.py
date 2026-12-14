import json
import shutil
from pathlib import Path

import pytest

from humancoin_datasets.download_data_gpu.base.batch import read_mapping
from humancoin_datasets.upload_data.prt import run


RELATIVE = "20261030/1150065703226042300106/20260702_230621_JWRZSL/chunk_000"
GROUP = "l1_study_room_assemble_task_1846x1386_30fps_2views"
NAME = f"l1_study_room_assemble_paper_craft_{RELATIVE.replace('/', '_')}"


@pytest.fixture
def batch(tmp_path):
    batch = tmp_path / "batch_0000078"
    sample = batch / RELATIVE
    (sample / "meta").mkdir(parents=True)
    features = {key: dict(dtype="video", shape=[1386, 1846, 3], fps=30) for key in run.STEREO_KEYS}
    (sample / "meta/info.json").write_text(json.dumps(dict(codebase_version="v2.1", total_episodes=1,
                                                          features=features)))
    (sample / "meta/episodes.jsonl").write_text(json.dumps(dict(episode_index=0)))
    annotation = sample / run.ANNOTATION
    annotation.parent.mkdir()
    annotation.write_text(json.dumps(dict(scene_classification={"area": "study_room"},
                                          common_task_name="assemble_task", task_name="assemble paper craft")))
    audio = sample / run.AUDIO_PATH
    audio.parent.mkdir(parents=True)
    audio.write_bytes(b"original-aac-bytes")
    return batch


def test_dry_run_uses_prt_batch_layout_and_requires_annotation(batch, capsys, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Dry run should not contact KS3 or load video frames")

    monkeypatch.setattr(run, "KS3", unexpected)
    monkeypatch.setattr(run, "validate_dataset_load", unexpected)
    args = ["--batch-dir", str(batch), "--destination", run.DESTINATION, "--dry-run"]
    assert run.main(args) == 0
    assert capsys.readouterr().out.strip() == f"{batch / RELATIVE} -> {run.DESTINATION}{GROUP}/{NAME}/"
    (batch / RELATIVE / run.ANNOTATION).unlink()
    with pytest.raises(SystemExit) as error:
        run.main(args)
    assert error.value.code == 2
    assert run.ANNOTATION in capsys.readouterr().err
    (batch / RELATIVE / run.AUDIO_PATH).unlink()
    with pytest.raises(SystemExit) as error:
        run.main(args)
    assert error.value.code == 2
    assert run.AUDIO_PATH in capsys.readouterr().err


@pytest.mark.parametrize("fail_upload", [False, True, "partial"])
def test_batch_mapping_requires_verified_upload(batch, monkeypatch, fail_upload):
    checked, objects = [], {}
    if fail_upload == "partial":
        shutil.copytree(batch / RELATIVE, (batch / RELATIVE).with_name("chunk_001"))

    def check(sample, repo_id, info, mode):
        if sample.name == "chunk_001":
            raise ValueError("HumanCoin load failed")
        assert repo_id == f"HumanCOIN/{NAME}" and mode == "sampled"
        checked.append(sample)

    class Client:
        def upload_directory(self, sample, target, *, recursive_copy, exclude):
            assert checked == [sample] and recursive_copy and exclude == ("annotation/argus",)
            assert target == f"{run.DESTINATION}{GROUP}/{NAME}/"
            if fail_upload is True:
                raise RuntimeError("Upload verification failed")
            return {"files": 3}

        def copy(self, source, target):
            assert fail_upload is not True
            if source.startswith("ks3://"):
                Path(target).write_bytes(objects[source])
            else:
                objects[target] = Path(source).read_bytes()

    monkeypatch.setattr(run, "KS3", lambda *args: Client())
    monkeypatch.setattr(run, "validate_dataset_load", check)
    assert run.main(["--batch-dir", str(batch)]) == int(bool(fail_upload))
    csv = batch.parent / "final_batch_csv" / (batch.name + ".csv")
    if fail_upload is True:
        assert not csv.exists() and not objects
    else:
        assert objects == {run.DESTINATION + "final_batch_csv/" + csv.name: csv.read_bytes()}
        assert read_mapping(csv, run.DESTINATION) == [{
            "original_path": run.SOURCE + RELATIVE + "/",
            "final_path": f"{run.DESTINATION}{GROUP}/{NAME}/",
            "local_name": NAME,
        }]
