import csv
from hashlib import md5
from io import StringIO
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from humancoin_datasets.upload_data.zhiyujishi import run
from scripts.zhiyujishi import migrate_upload_names


def test_dry_run_uses_final_labels_and_original_id(tmp_path, capsys):
    sample = tmp_path / "转换标注_原始"
    metadata = sample / "meta"
    metadata.mkdir(parents=True)
    (metadata / "info.json").write_text(json.dumps({"features": {
        key: {"dtype": "video", "shape": [1180, 1920, 3], "fps": 30} for key in run.STEREO_KEYS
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
        f"{sample} -> {destination}/l1_study_room_organize_task_1920x1180_30fps_2views/"
        "l1_study_room_organize_desk_clutter-186460/"
    )


def test_migration_switches_csv_before_deleting_verified_objects():
    root = "ks3://test-bucket/publish/"
    group = root + "l1_study_room_pack_task_1920x1180_30fps_2views/"
    old, new = group + "186463/", group + "l1_study_room_pack_box-186463/"
    original = "ks3://test-bucket/source/186463/"
    manifest = root + "final_batch_csv/batch_0000001.csv"
    files = {
        "meta/info.json": json.dumps({"features": {
            key: {"dtype": "video", "shape": [1180, 1920, 3], "fps": 30} for key in run.STEREO_KEYS
        }}).encode(),
        run.FINAL_ANNOTATION: b'{"scene_classification":{"area":"study_room"},"common_task_name":"pack_task","task_name":"pack box"}',
        run.RAW_ANNOTATION: b'{"annotation_provenance":{"provider":"zhiyujishi"},"source":{"file":"/raw/186463/annotation.json"}}',
        **{f"videos/chunk-000/{key}/episode_000000.mp4": b"video" for key in run.STEREO_KEYS},
    }
    legacy_csv = f"原始数据路径,最终数据路径\n{original},{old}\n".encode()
    objects = {**{old + path: body for path, body in files.items()}, manifest: legacy_csv}

    class Client:
        corrupt = True

        def objects(self, uri):
            return [dict(uri=key, size=len(body), etag=md5(body).hexdigest())
                    for key, body in objects.items() if key.startswith(uri)]

        def copy(self, source, target):
            if str(target).startswith("ks3://"):
                assert target == manifest and all(old + path in objects for path in files)
                objects[target] = Path(source).read_bytes()
            else:
                Path(target).write_bytes(objects[source])

        def _run(self, args):
            if args[0] == "cp":
                assert args[1:3] == [old, new]
                objects.update({new + path: body for path, body in files.items()})
                if self.corrupt:
                    objects[new + "meta/info.json"] += b"bad"
            else:
                assert args[:3] == ["rm", "ks3://test-bucket/", "--object-file"]
                assert list(csv.reader(StringIO(objects[manifest].decode("utf-8-sig"))))[1:] == [[original, new]]
                for key in args[3].read_text().splitlines():
                    del objects["ks3://test-bucket/" + key]

    client = Client()
    migrate_upload_names.migrate(client, root, workers=1, apply=False)
    assert len(objects) == len(files) + 1
    with pytest.raises(RuntimeError, match="sizes or ETags differ"):
        migrate_upload_names.migrate(client, root, workers=1, apply=True)
    assert objects[manifest] == legacy_csv and all(old + path in objects for path in files)
    client.corrupt = False
    del objects[new + "meta/info.json"]
    migrate_upload_names.migrate(client, root, workers=1, apply=True)
    assert set(objects) == {manifest, *(new + path for path in files)}
