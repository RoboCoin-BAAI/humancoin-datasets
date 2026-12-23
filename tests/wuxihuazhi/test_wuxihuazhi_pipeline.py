import argparse
import json
from pathlib import Path
import threading
import time

import pytest

from humancoin_datasets.download_data.wuxihuazhi.download import episode_files, read_episode_batch
from humancoin_datasets.download_data.wuxihuazhi.inventory import REQUIRED_FILES
from humancoin_datasets.upload_data.wuxihuazhi.run import from_records, plan
from scripts.wuxihuazhi import pipeline

EPISODE = ("ks3://bucket/wuxihuazhi/cloud-packages/143424/"
           "365af084-70c1-4263-8451-6755c2a0f259/episode_000002/")
NAME = "143424_episode_000002"
CAMERAS = pipeline.CAMERAS


def listing(names, size=5):
    return [dict(uri=EPISODE + name, size=size, etag="x") for name in names]


def write_csv(path, rows):
    path.write_text("\ufeff目标路径\n" + "".join(row + "\n" for row in rows), encoding="utf-8")
    return path


def test_read_episode_batch_requires_episode_directories(tmp_path):
    assert read_episode_batch(write_csv(tmp_path / "a.csv", [EPISODE])) == [EPISODE]
    with pytest.raises(ValueError, match="Invalid KS3 episode directory"):
        read_episode_batch(write_csv(tmp_path / "b.csv", [EPISODE + "rgb.mp4"]))
    with pytest.raises(ValueError, match="Duplicate"):
        read_episode_batch(write_csv(tmp_path / "c.csv", [EPISODE, EPISODE]))


def test_episode_files_fetches_only_converter_inputs():
    items = episode_files(EPISODE, listing([*REQUIRED_FILES, "audio.m4a", "derived/audio_timing.json",
                                            "tracking.mp4", "ctrl.mp4", "hand_tracking_21kp.csv"]))
    names = [item["relative"] for item in items]
    assert set(names) == {*REQUIRED_FILES, "audio.m4a", "derived/audio_timing.json"}
    assert all(item["source_uri"] == EPISODE + item["relative"] for item in items)


def test_episode_files_allows_missing_audio_but_not_required_files():
    assert len(episode_files(EPISODE, listing(REQUIRED_FILES))) == len(REQUIRED_FILES)
    with pytest.raises(RuntimeError, match="rgb.mp4"):
        episode_files(EPISODE, listing([name for name in REQUIRED_FILES if name != "rgb.mp4"]))
    with pytest.raises(RuntimeError, match="missing or has empty"):
        episode_files(EPISODE, listing(REQUIRED_FILES, size=0))


def write_converted(root, weights_sha256="w", annotate=True):
    dataset = root / NAME
    (dataset / "meta").mkdir(parents=True)
    features = {key: dict(dtype="video", shape=[1200, 1920, 3], fps=30.0,
                          info={"privacy_blur": {"weights_sha256": weights_sha256}} if weights_sha256 else {})
                for key in CAMERAS}
    (dataset / "meta/info.json").write_text(json.dumps(dict(fps=30, features=features)))
    if annotate:
        (dataset / "annotation").mkdir()
        (dataset / pipeline.ANNOTATION).write_text(json.dumps(dict(
            scene_classification=dict(area="factory"), common_task_name="assembly_task",
            task_name="Glue Gun-Assembly")))
    return dataset


def test_upload_plan_names_group_and_instance(tmp_path):
    dataset = write_converted(tmp_path)
    assert plan(dataset, "ks3://bucket/out") == (
        "ks3://bucket/out/l1_factory_assembly_task_1920x1200_30fps_2views/"
        f"l1_factory_glue_gun_assembly_{NAME}/")


def test_upload_plan_rejects_unexpected_directory(tmp_path):
    dataset = write_converted(tmp_path)
    renamed = dataset.rename(tmp_path / "preview")
    with pytest.raises(ValueError, match="unexpected dataset path"):
        plan(renamed, "ks3://bucket/out")


def test_converted_complete_requires_matching_blur(tmp_path):
    dataset = write_converted(tmp_path, weights_sha256="old")
    assert not pipeline.converted_complete(tmp_path / "missing", "w")
    with pytest.raises(ValueError, match="blur setting"):
        pipeline.converted_complete(dataset, "w")
    assert pipeline.converted_complete(dataset, "old")
    plain = write_converted(tmp_path / "plain", weights_sha256=None)
    assert pipeline.converted_complete(plain, None)


class FakeClient:
    def __init__(self):
        self.uploads = []

    def upload_directory(self, local, destination, **kwargs):
        self.uploads.append((Path(local), destination))
        return dict(destination_uri=destination, files=1)


def make_args(tmp_path):
    return argparse.Namespace(
        batch_id="batch_0000001", raw_root=tmp_path / "raw", output_root=tmp_path / "out",
        report_root=tmp_path / "report", destination="ks3://bucket/out/", model="m",
        sample_fps=1.0, retry_once=False, weights_sha256="w", face_weights=Path("weights.pt"),
        delete_local=True, workers=2, convert_threads=1, source="ks3://bucket/wuxihuazhi/")


def test_process_episode_runs_stages_uploads_and_cleans_up(tmp_path, monkeypatch):
    args = make_args(tmp_path)
    report = tmp_path / "report"
    report.mkdir()
    calls = []

    def download(uri, directory, client):
        (directory / NAME).mkdir(parents=True)
        calls.append("download")
        return directory / NAME, 10

    def logged(stage, args, raw, converted, stream):
        calls.append(stage)
        if stage == "convert":
            write_converted(converted.parent, annotate=False)
        if stage == "annotate":
            write_converted(tmp_path / "scratch")
            (converted / "annotation").mkdir()
            (converted / pipeline.ANNOTATION).write_text(
                (tmp_path / "scratch" / NAME / pipeline.ANNOTATION).read_text())

    monkeypatch.setattr(pipeline, "download_episode", download)
    monkeypatch.setattr(pipeline, "run_logged_stage", logged)
    monkeypatch.setattr(pipeline, "sync_task", lambda dataset: None)
    client = FakeClient()
    record = pipeline.process_episode(EPISODE, args, client, report)
    assert record["status"] == "done", record
    assert calls == ["download", "convert", "load", "annotate"]
    assert client.uploads[0][1].endswith(f"/l1_factory_glue_gun_assembly_{NAME}/")
    assert not (args.raw_root / args.batch_id / NAME).exists()
    assert not (args.output_root / args.batch_id / NAME).exists()
    assert from_records(report) == [(EPISODE, client.uploads[0][1])]

    calls.clear()
    assert pipeline.process_episode(EPISODE, args, client, report)["status"] == "done"
    assert calls == [] and len(client.uploads) == 1


def test_process_episode_rejects_changed_settings(tmp_path, monkeypatch):
    args = make_args(tmp_path)
    report = tmp_path / "report"
    report.mkdir()
    monkeypatch.setattr(pipeline, "download_episode",
                        lambda *a: (_ for _ in ()).throw(RuntimeError("offline")))
    assert pipeline.process_episode(EPISODE, args, FakeClient(), report)["status"] == "failed"
    args.weights_sha256 = "other"
    with pytest.raises(ValueError, match="different settings"):
        pipeline.process_episode(EPISODE, args, FakeClient(), report)


def test_run_range_starts_the_next_batch_while_a_slow_episode_is_still_running(tmp_path, monkeypatch):
    args = make_args(tmp_path)
    first = "ks3://bucket/wuxihuazhi/cloud-packages/143424/365af084-70c1-4263-8451-6755c2a0f259/episode_000001/"
    slow = "ks3://bucket/wuxihuazhi/cloud-packages/143424/365af084-70c1-4263-8451-6755c2a0f259/episode_000002/"
    nxt = "ks3://bucket/wuxihuazhi/cloud-packages/143424/365af084-70c1-4263-8451-6755c2a0f259/episode_000003/"
    started = []
    release_slow = threading.Event()
    next_started = threading.Event()

    def fetch(bound, client, report):
        report.mkdir(parents=True, exist_ok=True)
        return {
            "batch_0000001": [first, slow],
            "batch_0000002": [nxt],
        }[bound.batch_id]

    def process(uri, bound, client, report):
        started.append((bound.batch_id, uri))
        if uri == slow:
            assert next_started.wait(2), "next batch did not start while the slow episode was running"
            release_slow.set()
        if uri == nxt:
            next_started.set()
            release_slow.wait(2)
        return dict(episode=pipeline.episode_identity(uri), status="done")

    monkeypatch.setattr(pipeline, "fetch_batch_csv", fetch)
    monkeypatch.setattr(pipeline, "process_episode", process)
    monkeypatch.setattr(pipeline, "from_records", lambda report: [("src", "dst")])
    monkeypatch.setattr(pipeline, "publish", lambda *a, **k: None)
    began = time.monotonic()
    assert pipeline.run_range(["batch_0000001", "batch_0000002"], args, FakeClient()) == 0
    assert time.monotonic() - began < 2
    assert ("batch_0000002", nxt) in started


def test_main_range_accepts_integer_start_and_end_batch(tmp_path, monkeypatch):
    seen = {}

    def fake_run_range(batch_ids, args, client):
        seen["batch_ids"] = batch_ids
        return 0

    monkeypatch.setattr(pipeline, "KS3", lambda *a, **k: FakeClient())
    monkeypatch.setattr(pipeline, "run_range", fake_run_range)
    assert pipeline.main([
        "--start-batch", "16", "--end-batch", "17", "--no-blur", "--workers", "2",
        "--raw-root", str(tmp_path / "raw"), "--output-root", str(tmp_path / "out"),
        "--report-root", str(tmp_path / "report"), "--ks3-tool", str(tmp_path / "ks3"),
        "--ks3-config", str(tmp_path / "cfg"),
    ]) == 0
    assert seen["batch_ids"] == ["batch_0000016", "batch_0000017"]
