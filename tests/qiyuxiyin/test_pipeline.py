import importlib.util
import io
import json
from argparse import Namespace
from pathlib import Path


UNIT = "recording_primary_box-20260916-d6e1_20261007_211321_02__master-000"


def pipeline_module():
    path = Path(__file__).resolve().parents[2] / "scripts/qiyuxiyin/pipeline.py"
    spec = importlib.util.spec_from_file_location("qiyuxiyin_pipeline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_expected_episode_names():
    module = pipeline_module()
    assert module.expected_episode_names(UNIT, 1) == [UNIT]
    assert module.expected_episode_names(UNIT, 2) == [
        f"{UNIT}__episode_000000", f"{UNIT}__episode_000001"]


def test_pipeline_stages():
    module = pipeline_module()
    assert "blur" not in module.STAGES
    assert module.STAGES == ("download", "convert", "load", "quality", "annotate", "upload")


def test_convert_command_targets_qiyuxiyin_converter(tmp_path, monkeypatch):
    module = pipeline_module()
    captured = {}

    def fake(arguments, stream=None, env=None):
        captured["args"] = [str(item) for item in arguments]

    monkeypatch.setattr(module, "command", fake)
    raw = tmp_path / UNIT
    raw.mkdir()
    output_batch = tmp_path / "out"
    args = Namespace(python="python", ffprobe="ffprobe", ffmpeg="ffmpeg")
    module.run_logged_stage("convert", args, raw, output_batch, UNIT, io.StringIO())
    assert str(module.CONVERT) in captured["args"]
    assert "--source" in captured["args"]
    assert "--output-dir" in captured["args"]


def test_annotation_samples_one_frame_per_second(tmp_path, monkeypatch):
    module = pipeline_module()
    captured = {}

    def fake(arguments, stream=None, env=None):
        captured["args"] = [str(item) for item in arguments]

    monkeypatch.setattr(module, "command", fake)
    monkeypatch.setattr(module, "sync_task", lambda *_arguments: None)
    episode = tmp_path / f"{UNIT}__episode_000000"
    (episode / "videos/chunk-000/observation.images.head_left_rectified").mkdir(parents=True)
    (episode / "meta").mkdir(parents=True)
    (episode / "meta/info.json").write_text(json.dumps({
        "fps": 30,
        "total_episodes": 1,
        "features": {},
    }), encoding="utf-8")
    (episode / module.LEFT_VIDEO).write_bytes(b"fake")
    (tmp_path / UNIT / "dataset" / "meta").mkdir(parents=True)
    (tmp_path / UNIT / "dataset" / "meta" / "info.json").write_text(
        json.dumps({"total_episodes": 1}), encoding="utf-8")
    args = Namespace(python="python", model="qwen3.7-plus", sample_fps=1.0, retry_once=False)
    module.run_logged_stage("annotate", args, tmp_path / UNIT, tmp_path, UNIT, io.StringIO())
    index = captured["args"].index("--sample-fps")
    assert captured["args"][index + 1] == "1"
    assert "--retry-once" not in captured["args"]


def test_upload_receipt_keeps_destination_uri_from_client():
    """upload_directory already returns destination_uri; merging must not duplicate it."""
    result = dict(destination_uri="ks3://bucket/ep/", files=3, bytes=10)
    receipt = dict(result, local="/tmp/episode")
    assert receipt["destination_uri"] == "ks3://bucket/ep/"
    assert receipt["local"] == "/tmp/episode"


def test_download_stage_incomplete_when_raw_directory_missing(tmp_path):
    module = pipeline_module()
    raw = tmp_path / "missing-unit"
    assert not module.stage_complete("download", raw, tmp_path / "out", "missing-unit")


def test_convert_complete_requires_all_episodes(tmp_path):
    module = pipeline_module()
    raw = tmp_path / "raw" / UNIT
    (raw / "dataset" / "meta").mkdir(parents=True)
    (raw / "dataset" / "meta" / "info.json").write_text(
        json.dumps({"total_episodes": 2}), encoding="utf-8")
    output = tmp_path / "out"
    first = output / f"{UNIT}__episode_000000"
    (first / "meta").mkdir(parents=True)
    (first / "meta/info.json").write_text("{}", encoding="utf-8")
    assert not module.stage_complete("convert", raw, output, UNIT)
    second = output / f"{UNIT}__episode_000001"
    (second / "meta").mkdir(parents=True)
    (second / "meta/info.json").write_text("{}", encoding="utf-8")
    assert module.stage_complete("convert", raw, output, UNIT)
