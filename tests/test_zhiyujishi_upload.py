import json

import pytest

from humancoin_datasets.upload_data.base.publication import ANNOTATION, STEREO_KEYS
from humancoin_datasets.upload_data.zhiyujishi import run


def test_publication_uses_final_labels_and_recording_id(tmp_path):
    info = {"features": {
        key: {"dtype": "video", "shape": [900, 1600, 3], "fps": 30} for key in STEREO_KEYS
    }}
    destination = "ks3://test-bucket/zhiyujishi"
    with pytest.raises(ValueError, match=ANNOTATION):
        run.plan_recording(tmp_path, info, "186460", destination)
    annotation = tmp_path / ANNOTATION
    annotation.parent.mkdir()
    annotation.write_text(json.dumps({
        "scene_classification": {"area": "study_room"}, "common_task_name": "organize_task",
        "task_name": " Organize Desk-clutter ",
    }))
    assert run.plan_recording(tmp_path, info, "186460", destination) == (
        f"{destination}/l1_study_room_organize_task_1600x900_30fps_2views/"
        "l1_study_room_organize_desk_clutter-186460/"
    )
