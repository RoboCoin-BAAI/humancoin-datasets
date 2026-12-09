from pathlib import Path

import pytest

from humancoin_datasets.download_data.qiyuxiyin.download import read_clip_batch, require_archive_parts


SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/qiyuxiyin/"
UNIT = (SOURCE + "deliveries/raw21_nonfactory_20261103/sources/"
        "recording_primary_box-20260926-f37b_20261015_151828_01__master-000/")
PILOT = (SOURCE + "delivery-pilots/raw21_20261102/actual-v21-20261103/"
         "recording_primary_box-20260810-237d_20261011_130903_01.tar")


def test_read_clip_batch_keeps_directories_and_pilot_tars(tmp_path):
    path = tmp_path / "batch_0000001.csv"
    path.write_text("目标路径\n" + UNIT + "\n" + PILOT + "\n", encoding="utf-8-sig")
    assert read_clip_batch(path) == [UNIT, PILOT]


def test_read_clip_batch_rejects_an_unknown_object(tmp_path):
    path = tmp_path / "batch_0000001.csv"
    path.write_text("目标路径\n" + SOURCE + "README.md\n", encoding="utf-8-sig")
    with pytest.raises(ValueError, match="not a dataset directory or pilot tar"):
        read_clip_batch(path)


def test_archive_parts_must_start_at_zero(tmp_path):
    (tmp_path / "dataset.tar.part-000").write_bytes(b"tar")
    (tmp_path / "dataset.tar.part-001").write_bytes(b"tar")
    (tmp_path / "audit.tar.gz").write_bytes(b"gz")
    require_archive_parts(tmp_path)
    (tmp_path / "dataset.tar.part-000").unlink()
    with pytest.raises(RuntimeError, match="part-000"):
        require_archive_parts(tmp_path)
