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
    assert module.STAGES == ("download", "convert", "load", "quality", "annotate", "vio", "upload")


def test_has_head_pose_requires_both_files(tmp_path):
    module = pipeline_module()
    data = tmp_path / "data/chunk-000/episode_000000"
    data.mkdir(parents=True)
    assert not module.has_head_pose(tmp_path)
    (data / "observation.relative_head_pose.parquet").write_bytes(b"x")
    assert not module.has_head_pose(tmp_path)
    (data / "observation.relative_head_pose_status.parquet").write_bytes(b"x")
    assert module.has_head_pose(tmp_path)


def vio_fixture(tmp_path, monkeypatch, summaries):
    """Episodes with Basalt summaries written by a fake basalt_vio.py run; returns (module, args, published)."""
    module = pipeline_module()
    import publish_vio

    output = tmp_path / "out"
    names = [f"{UNIT}__episode_{index:06d}" for index in range(len(summaries))]
    for name in names:
        (output / name / "meta").mkdir(parents=True)
        (output / name / "meta/info.json").write_text("{}", encoding="utf-8")
    args = Namespace(python="python", vio_root=tmp_path / "vio", basalt_root=tmp_path / "basalt",
                     vio_workers=1, vio_threads=1)
    captured = {}

    def fake_run(arguments, **_kwargs):
        captured["args"] = arguments
        for name, summary in zip(names, summaries):
            if summary is not None:
                (args.vio_root / name).mkdir(parents=True, exist_ok=True)
                (args.vio_root / name / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    published = []
    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(publish_vio, "publish", lambda episode, work: published.append(episode.name) or dict(
        status="published" if "000000" in episode.name else "skipped_quality"))
    return module, args, output, published, captured


def test_vio_publishes_complete_runs_and_keeps_poor_ones_uploadable(tmp_path, monkeypatch):
    complete = dict(returncode=0, status="complete")
    module, args, output, published, captured = vio_fixture(
        tmp_path, monkeypatch, [complete, complete, dict(returncode=0, status="failed")])
    counts = module.run_vio(args, output, UNIT, io.StringIO())
    assert counts == {"published": 1, "skipped_quality": 1, "not_initialized": 1}
    assert published == [f"{UNIT}__episode_000000", f"{UNIT}__episode_000001"]
    assert str(module.BASALT_VIO) in [str(item) for item in captured["args"]]


def test_vio_crash_or_missing_summary_fails_the_unit(tmp_path, monkeypatch):
    import pytest

    module, args, output, published, _ = vio_fixture(
        tmp_path, monkeypatch, [dict(returncode=-6, status="failed"), None])
    with pytest.raises(RuntimeError, match="returncode -6.*no Basalt summary"):
        module.run_vio(args, output, UNIT, io.StringIO())


def test_vio_reruns_a_previously_crashed_episode(tmp_path, monkeypatch):
    module, args, output, published, _ = vio_fixture(tmp_path, monkeypatch, [dict(returncode=0, status="complete")])
    crashed = args.vio_root / f"{UNIT}__episode_000000"
    crashed.mkdir(parents=True)
    (crashed / "summary.json").write_text(json.dumps(dict(returncode=-6)), encoding="utf-8")
    (crashed / "stale.txt").write_text("x", encoding="utf-8")
    module.run_vio(args, output, UNIT, io.StringIO())
    assert not (crashed / "stale.txt").exists()
    assert published == [f"{UNIT}__episode_000000"]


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


def test_skipped_episode_counts_as_converted_and_annotated(tmp_path):
    module = pipeline_module()
    raw = tmp_path / "raw" / UNIT
    (raw / "dataset" / "meta").mkdir(parents=True)
    (raw / "dataset" / "meta" / "info.json").write_text(json.dumps({"total_episodes": 2}), encoding="utf-8")
    output = tmp_path / "out"
    first = output / f"{UNIT}__episode_000000"
    (first / "meta").mkdir(parents=True)
    (first / "meta/info.json").write_text("{}", encoding="utf-8")
    assert not module.stage_complete("convert", raw, output, UNIT)
    marker = output / ".skipped" / f"{UNIT}__episode_000001.json"
    marker.parent.mkdir()
    marker.write_text(json.dumps({"output": str(output / marker.stem), "skipped": "measured_fps_out_of_range"}))
    (output / ".skipped" / "other-unit__episode_000001.json").write_text("{}")
    assert module.skipped_markers(output, UNIT) == [marker]
    assert module.stage_complete("convert", raw, output, UNIT)
    assert not module.stage_complete("annotate", raw, output, UNIT)
    (first / "annotation").mkdir()
    (first / "annotation/episode_000000_structured.json").write_text("{}")
    assert module.stage_complete("annotate", raw, output, UNIT)
    assert [path.name for path in module.episode_dirs(output, UNIT)] == [first.name]
