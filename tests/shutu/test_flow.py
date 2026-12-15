"""Shutu batch paths, without touching KS3."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/Multi-Frequency-LeRobot"))

from format_convert.shutu.convert_shutu import output_directory
from humancoin_datasets.download_data.shutu.download import read_clip_batch, require_clip_files
from humancoin_datasets.download_data.shutu.inventory import (
    local_directory_name, original_clip_id, published_directory_name)
from humancoin_datasets.upload_data.shutu.final_batches import from_records
from humancoin_datasets.upload_data.shutu.run import plan, published_fps, source_uri_for


CLIP = "--1m0t0rS5qYzqldK9QLOw"
SOURCE = f"ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/shutu/{CLIP}/"


def test_local_name_is_the_clip_id():
    assert len(CLIP) == 22
    assert local_directory_name(SOURCE) == CLIP
    assert local_directory_name(SOURCE + "extra") is None
    assert published_directory_name(CLIP) == CLIP[2:]
    assert original_clip_id(CLIP[2:]) == CLIP
    assert original_clip_id(CLIP) == CLIP


def test_read_clip_batch_keeps_one_row(tmp_path):
    path = tmp_path / "batch_0000001.csv"
    path.write_text("目标路径\n" + SOURCE + "\n", encoding="utf-8-sig")
    assert read_clip_batch(path) == [SOURCE]


def test_read_clip_batch_rejects_a_short_name(tmp_path):
    path = tmp_path / "batch_0000001.csv"
    path.write_text("目标路径\nks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/shutu/batch_csv/\n",
                    encoding="utf-8-sig")
    with pytest.raises(ValueError, match="not a Shutu clip"):
        read_clip_batch(path)


def test_require_clip_files(tmp_path):
    (tmp_path / f"{CLIP}_data.hdf5").write_bytes(b"h")
    with pytest.raises(RuntimeError, match="video.mp4"):
        require_clip_files(tmp_path, CLIP)
    (tmp_path / f"{CLIP}_video.mp4").write_bytes(b"v")
    require_clip_files(tmp_path, CLIP)


def test_publish_path_uses_integer_fps_and_one_view(tmp_path):
    dataset = tmp_path / CLIP
    (dataset / "annotation").mkdir(parents=True)
    (dataset / "meta").mkdir()
    (dataset / "annotation/episode_000000_structured.json").write_text(json.dumps({
        "scene_classification": {"area": "dining_room"},
        "common_task_name": "clean_task",
        "task_name": "wipe table",
    }), encoding="utf-8")
    (dataset / "meta/info.json").write_text(json.dumps({
        "fps": 30,
        "features": {
            "observation.images.head_left_rectified": {
                "dtype": "video", "shape": [1200, 1920, 3], "fps": 30.0124,
            },
        },
    }), encoding="utf-8")
    item = plan(dataset, "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/shutu/shutu_humancoin")[0]
    assert item["destination"] == (
        "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/shutu/shutu_humancoin/"
        "l1_dining_room_clean_task_1920x1200_30fps_1views/"
        f"l1_dining_room_wipe_table_{CLIP[2:]}/"
    )
    assert source_uri_for(CLIP[2:], {CLIP: SOURCE}) == SOURCE
    assert source_uri_for(CLIP, {CLIP: SOURCE}) == SOURCE


def test_conversion_output_drops_a_leading_hyphen_prefix(tmp_path):
    assert output_directory(tmp_path / CLIP, None) == tmp_path / CLIP[2:]
    assert output_directory(tmp_path, CLIP) == tmp_path / CLIP[2:]
    plain = "A" + CLIP[1:]
    assert output_directory(tmp_path, plain) == tmp_path / plain


def test_fractional_top_level_fps_is_rejected():
    with pytest.raises(ValueError, match="integer"):
        published_fps({"fps": 30.0124})


def test_cleanup_removes_the_raw_and_published_directories(tmp_path):
    path = Path(__file__).resolve().parents[2] / "scripts/shutu/pipeline.py"
    spec = importlib.util.spec_from_file_location("shutu_pipeline_cleanup", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    batch = "batch_0000001"
    raw = tmp_path / "raw" / batch / CLIP
    converted = tmp_path / "out" / batch / CLIP[2:]
    raw.mkdir(parents=True)
    converted.mkdir(parents=True)
    record = {"local_name": CLIP, "stages": {"upload": {"status": "done"}}}
    args = type("Args", (), {"raw_root": tmp_path / "raw", "output_root": tmp_path / "out", "batch_id": batch})()
    module.cleanup_clip(raw, converted, args, record, tmp_path / "record.json")
    assert not raw.exists()
    assert not converted.exists()
    assert record["cleanup"]["status"] == "done"


def test_from_records_keeps_uploaded_clips_only(tmp_path):
    done = {
        "clip": CLIP,
        "identity": {"source": SOURCE},
        "stages": {"upload": {"status": "done", "result": {"destination_uri": "ks3://bucket/final/"}}},
    }
    failed = {"clip": CLIP, "stages": {"upload": {"status": "failed"}}}
    (tmp_path / f"{CLIP}.json").write_text(json.dumps(done), encoding="utf-8")
    (tmp_path / "other_error.json").write_text(json.dumps(failed), encoding="utf-8")
    (tmp_path / "summary.json").write_text("{}", encoding="utf-8")
    assert from_records(tmp_path) == [(SOURCE, "ks3://bucket/final/")]
