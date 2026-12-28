import json

import pytest

from humancoin_datasets.upload_data.base.publication import ANNOTATION, STEREO_KEYS
from humancoin_datasets.upload_data.prt import run


RELATIVE = "20261030/1150065703226042300106/20260702_230621_JWRZSL/chunk_000"
GROUP = "l1_study_room_assemble_task_1728x1296_30fps_2views"
NAME = f"l1_study_room_assemble_paper_craft_{RELATIVE.replace('/', '_')}"


@pytest.fixture
def batch(tmp_path):
    batch = tmp_path / "batch_0000078"
    sample = batch / RELATIVE
    (sample / "meta").mkdir(parents=True)
    features = {key: dict(dtype="video", shape=[1296, 1728, 3], fps=30,
                          info={"video.width": 1728, "video.height": 1296}) for key in STEREO_KEYS}
    (sample / "meta/info.json").write_text(json.dumps(dict(codebase_version="v2.1", total_episodes=1,
                                                          features=features)))
    (sample / "meta/episodes.jsonl").write_text(json.dumps(dict(episode_index=0)))
    annotation = sample / ANNOTATION
    annotation.parent.mkdir()
    annotation.write_text(json.dumps(dict(scene_classification={"area": "study_room"},
                                          common_task_name="assemble_task", task_name="assemble paper craft")))
    audio = sample / run.AUDIO_PATH
    audio.parent.mkdir(parents=True)
    audio.write_bytes(b"original-aac-bytes")
    return batch


def test_chunk_requires_annotation_and_audio(batch):
    sample = batch / RELATIVE
    identity = RELATIVE.replace("/", "_")
    assert run.plan_sample(sample, identity, run.DESTINATION) == f"{run.DESTINATION}{GROUP}/{NAME}/"
    (sample / ANNOTATION).unlink()
    with pytest.raises(ValueError, match=ANNOTATION):
        run.plan_sample(sample, identity, run.DESTINATION)
    (sample / run.AUDIO_PATH).unlink()
    with pytest.raises(ValueError, match=run.AUDIO_PATH):
        run.plan_sample(sample, identity, run.DESTINATION)


def test_reject_nonstandard_new_publication(batch):
    sample = batch / RELATIVE
    path = sample / "meta/info.json"
    data = json.loads(path.read_text())
    for key in STEREO_KEYS:
        data["features"][key]["shape"] = [1352, 1800, 3]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="1728"):
        run.plan_sample(sample, RELATIVE.replace("/", "_"), run.DESTINATION)
