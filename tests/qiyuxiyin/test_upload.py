import csv
import json
from pathlib import Path

import pytest

from humancoin_datasets.upload_data.qiyuxiyin.final_batches import publish
from humancoin_datasets.upload_data.qiyuxiyin.run import (
    plan,
    unit_id_from_dataset_name,
)


UNIT = "recording_primary_box-20260916-d6e1_20261007_211321_02__master-000"
STEM0 = f"{UNIT}__episode_000000"
STEM1 = f"{UNIT}__episode_000001"
DEST = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/qiyuxiyin/qiyuxiyin_humancoin/"


def write_episode(root, name):
    dataset = root / name
    (dataset / "annotation").mkdir(parents=True)
    (dataset / "meta").mkdir()
    (dataset / "annotation/episode_000000_structured.json").write_text(json.dumps({
        "scene_classification": {"area": "laundry_area"},
        "common_task_name": "fold_task",
        "task_name": "fold towel",
    }), encoding="utf-8")
    (dataset / "meta/info.json").write_text(json.dumps({
        "fps": 30,
        "features": {
            "observation.images.head_left_rectified": {
                "dtype": "video", "shape": [1200, 1920, 3], "fps": 29.87},
            "observation.images.head_right_rectified": {
                "dtype": "video", "shape": [1200, 1920, 3], "fps": 29.87},
        },
    }), encoding="utf-8")
    return dataset


def test_unit_id_from_multi_episode_name():
    assert unit_id_from_dataset_name(STEM0) == UNIT
    assert unit_id_from_dataset_name(UNIT) == UNIT


def test_plan_uses_rectified_left_resolution_and_keeps_episode_suffix(tmp_path):
    write_episode(tmp_path, STEM0)
    write_episode(tmp_path, STEM1)
    items = plan(tmp_path, DEST)
    assert [item["unit_id"] for item in items] == [UNIT, UNIT]
    assert items[0]["destination"].endswith(
        "l1_laundry_area_fold_task_1920x1200_30fps_2views/"
        f"l1_laundry_area_fold_towel_{STEM0}/")
    assert items[1]["destination"].endswith(
        f"l1_laundry_area_fold_towel_{STEM1}/")


def test_final_csv_allows_one_source_to_many_finals(tmp_path):
    source = (
        "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/qiyuxiyin/"
        f"deliveries/raw21_nonfactory_20261103/sources/{UNIT}/")
    final0 = DEST + f"group/l1_laundry_area_fold_towel_{STEM0}/"
    final1 = DEST + f"group/l1_laundry_area_fold_towel_{STEM1}/"

    class FakeKS3:
        def __init__(self):
            self.objects = {}

        def copy(self, source_path, destination):
            source = str(source_path)
            dest = str(destination)
            if source.startswith("ks3://"):
                Path(dest).write_bytes(self.objects[source])
                return
            self.objects[dest] = Path(source).read_bytes()

    client = FakeKS3()
    uri = publish(
        [(source, final0), (source, final1)],
        "batch_0000001",
        DEST,
        tmp_path / "final_batch_csv",
        client,
    )
    assert uri.endswith("final_batch_csv/batch_0000001.csv")
    local = tmp_path / "final_batch_csv/batch_0000001.csv"
    rows = list(csv.DictReader(local.open(encoding="utf-8-sig")))
    assert len(rows) == 2
    assert {row["原始数据路径"] for row in rows} == {source}
    assert {row["最终数据路径"] for row in rows} == {final0, final1}


def test_final_csv_rejects_duplicate_final_paths(tmp_path):
    source = (
        "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/qiyuxiyin/"
        f"deliveries/raw21_nonfactory_20261103/sources/{UNIT}/")
    final = DEST + f"group/l1_laundry_area_fold_towel_{STEM0}/"

    class FakeKS3:
        def copy(self, *_arguments):
            raise AssertionError("should not upload")

    with pytest.raises(ValueError, match="Conflicting final path"):
        publish([(source, final), (source + "x/", final)], "1", DEST, tmp_path, FakeKS3())
