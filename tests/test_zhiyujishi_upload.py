import json
from unittest.mock import patch

import pytest

from humancoin_datasets.upload_data.zhiyujishi import run


def test_dry_run_uses_final_labels_and_original_id(tmp_path, capsys):
    sample = tmp_path / "转换标注_原始"
    metadata = sample / "meta"
    metadata.mkdir(parents=True)
    (metadata / "info.json").write_text(json.dumps({"features": {
        key: {"dtype": "video", "shape": [900, 1600, 3], "fps": 30} for key in run.STEREO_KEYS
    }}))
    annotation = sample / "annotation"
    annotation.mkdir()
    (annotation / "raw_episode_000000_structured.json").write_text(json.dumps({
        "annotation_provenance": {"provider": "zhiyujishi"},
        "source": {"file": "/original/186460/annotation.json"},
        "scene_classification": {"area": "other"},
        "common_task_name": "other_task",
    }))
    destination = "ks3://test-bucket/zhiyujishi"
    with pytest.raises(FileNotFoundError, match="episode_000000_structured.json"):
        run.plan(tmp_path, destination)

    (annotation / "episode_000000_structured.json").write_text(json.dumps({
        "scene_classification": {"area": "study_room"}, "common_task_name": "organize_task",
        "task_name": " Organize Desk-clutter ",
    }))
    with patch.object(run, "KS3") as client, patch.object(run, "validate_dataset_load") as loader:
        assert run.main(["--batch-dir", str(sample), "--destination", destination, "--dry-run"]) == 0
        client.assert_not_called()
        loader.assert_not_called()
    assert capsys.readouterr().out.strip() == (
        f"{sample} -> {destination}/l1_study_room_organize_task_1600x900_30fps_2views/"
        "l1_study_room_organize_desk_clutter-186460/"
    )
