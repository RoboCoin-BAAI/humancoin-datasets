import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from scripts.prt import pipeline
from humancoin_datasets.download_data_gpu.base.batch import read_mapping


BATCH = "batch_0000001"
DEVICE = "1150065703226042300106"
SESSION = "20260702_230621_JWRZSL"
RELATIVES = [Path(f"20261030/{DEVICE}/{SESSION}/chunk_{index:03d}") for index in range(2)]
SOURCES = [pipeline.SOURCE + relative.as_posix() + "/" for relative in RELATIVES]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.mark.parametrize("mode", ["keep", "delete", "download_failure", "conversion_failure",
                                  "invalid_annotation", "upload_failure", "partial_upload", "unexpected_file"])
def test_prt_pipeline_processes_each_chunk_before_publishing(tmp_path, monkeypatch, mode):
    raw_root, output_root = tmp_path / "prt", tmp_path / "prt_humancoin"
    raws = [raw_root / BATCH / relative for relative in RELATIVES]
    samples = [output_root / BATCH / relative for relative in RELATIVES]
    archive = raw_root / "calibration_archive" / DEVICE / "example.xml"
    events, remote = [], {}
    remote[pipeline.SOURCE + f"batch_csv/{BATCH}.csv"] = (
        "目标路径\n" + "".join(f"{source}\n" for source in SOURCES)
    ).encode()
    config = tmp_path / "ks3-config"
    config.touch()

    class Client:
        def copy(self, source, target):
            if source.startswith("ks3://"):
                Path(target).write_bytes(remote[source])
            else:
                if mode == "delete":
                    assert not any(path.exists() for path in (*raws, *samples))
                remote[target] = Path(source).read_bytes()

        def objects(self, uri):
            return [{"uri": uri, "size": len(remote[uri])}]

        def upload_directory(self, folder, target, *, recursive_copy, exclude):
            index = samples.index(folder)
            assert events[-4:] == [f"download-{index}", f"convert-{index}", f"load-{index}", f"annotate-{index}"]
            assert recursive_copy and exclude == ("annotation/argus",)
            if (mode == "upload_failure" and index == 0) or (mode == "partial_upload" and index == 1):
                raise RuntimeError("KS3 did not verify the uploaded objects")
            events.append(f"upload-{index}")
            sizes = {name: size for name, size in pipeline.file_sizes(folder).items()
                     if not name.startswith("annotation/argus/")}
            remote.update({target + name: b"x" * size for name, size in sizes.items()})
            return {"files": len(sizes), "file_sizes": sizes, "destination_uri": target}

    def prepare(sources, output, client):
        assert sources == SOURCES and output == raw_root / BATCH
        archive.parent.mkdir(parents=True)
        archive.touch()
        return {DEVICE: {"path": archive, "source_uris": []}}

    def download(source, output, tool, config, jobs, calibration, *, keep_failed_download):
        index = SOURCES.index(source)
        raw = raws[index]
        assert output == raw_root / BATCH and calibration["path"] == archive and jobs == 3
        assert keep_failed_download == (mode == "keep")
        events.append(f"download-{index}")
        if mode == "download_failure" and index == 0:
            raise RuntimeError("KS3 download failed")
        write_json(raw / "chunk_timestamps.json", {})
        write_json(raw / pipeline.RECEIPT, {
            "source": source, "files": {"chunk_timestamps.json": (raw / "chunk_timestamps.json").stat().st_size},
        })
        write_json(raw / "calibrations/source.json", {"source_uri": source})
        if mode == "unexpected_file" and index == 0:
            (raw / "user_notes.txt").touch()

    def command(argv, log, *, cwd):
        assert cwd == pipeline.REPO
        if argv[1] == str(pipeline.CONVERTER):
            raw, sample = Path(argv[3]), Path(argv[5])
            index = raws.index(raw)
            events.append(f"convert-{index}")
            if mode == "conversion_failure" and index == 0:
                assert log == output_root / "pipeline" / BATCH / RELATIVES[index] / "convert.log"
                log.parent.mkdir(parents=True)
                log.write_text("Left/right video capture timestamps differ\n")
                raise RuntimeError(f"Stage exited with code 1; see {log}")
            features = {key: {"dtype": "video", "shape": [1296, 1728, 3], "fps": 30,
                              "info": {"video.width": 1728, "video.height": 1296}}
                        for key in pipeline.STEREO_KEYS}
            write_json(sample / "meta/info.json", {
                "codebase_version": "v2.1", "total_episodes": 1, "features": features,
            })
            write_json(sample / "meta/episodes.jsonl", {"episode_index": 0})
            audio = sample / pipeline.AUDIO_PATH
            audio.parent.mkdir(parents=True)
            audio.write_bytes(b"original-aac-bytes")
        elif argv[1] == "-m":
            sample = Path(argv[argv.index("--dataset") + 1])
            index = samples.index(sample)
            events.append(f"load-{index}")
            assert argv[-2:] == ["--mode", "sampled"]
        else:
            sample = Path(argv[argv.index("--data") + 1]).parents[3]
            index = samples.index(sample)
            events.append(f"annotate-{index}")
            assert argv[1] == str(pipeline.ARGUS) and "--retry-once" in argv
            write_json(Path(argv[argv.index("--output") + 1]), {
                "scene_classification": {"area": "study_room"},
                "task_name": None if mode == "invalid_annotation" and index == 0 else "assemble paper craft",
                "common_task_name": "assemble_task",
            })
        assert log == output_root / "pipeline" / BATCH / RELATIVES[index] / f"{events[-1].split('-')[0]}.log"

    monkeypatch.setattr(pipeline, "KS3", lambda *args: Client())
    monkeypatch.setattr(pipeline, "prepare_calibrations", prepare)
    monkeypatch.setattr(pipeline, "download_chunk", download)
    monkeypatch.setattr(pipeline, "run_logged_command", command)
    monkeypatch.setattr(pipeline, "qwen_settings", lambda model: None)
    result = pipeline.main(["--batch-id", "1", "--raw-root", str(raw_root), "--output-root", str(output_root),
                            "--ks3-tool", sys.executable, "--ks3-config", str(config), "--ffmpeg", sys.executable,
                            "--jobs", "3", "--workers", "1",
                            "--keep-local" if mode == "keep" else "--delete-local"])
    assert result == int(mode in {"download_failure", "conversion_failure", "invalid_annotation", "upload_failure",
                                  "partial_upload", "unexpected_file"})
    assert archive.is_file()
    csv = output_root / "final_batch_csv" / f"{BATCH}.csv"
    assert remote[pipeline.DESTINATION + f"final_batch_csv/{BATCH}.csv"] == csv.read_bytes()
    if mode in {"download_failure", "conversion_failure"}:
        first_chunk = ["download-0"] if mode == "download_failure" else ["download-0", "convert-0"]
        assert events == first_chunk + ["download-1", "convert-1", "load-1", "annotate-1", "upload-1"]
        assert not raws[0].exists()
        assert not raws[1].exists() and not samples[1].exists()
        assert not samples[0].exists()
        report = output_root / "pipeline" / BATCH / RELATIVES[0]
        assert {path.name for path in report.iterdir()} == {"failed.json"}
        marker = json.loads((report / "failed.json").read_text())
        assert marker["source"] == SOURCES[0]
        assert marker["stage"] == ("download" if mode == "download_failure" else "convert")
        assert (output_root / "pipeline" / BATCH / RELATIVES[1] / "published.json").is_file()
        assert [row["original_path"] for row in read_mapping(csv, pipeline.DESTINATION)] == [SOURCES[1]]
    elif mode in {"invalid_annotation", "upload_failure"}:
        assert events == ["download-0", "convert-0", "load-0", "annotate-0",
                          "download-1", "convert-1", "load-1", "annotate-1", "upload-1"]
        assert not raws[0].exists() and not samples[0].exists()
        assert not raws[1].exists() and not samples[1].exists()
        assert (output_root / "pipeline" / BATCH / RELATIVES[1] / "published.json").is_file()
        assert [row["original_path"] for row in read_mapping(csv, pipeline.DESTINATION)] == [SOURCES[1]]
        report = output_root / "pipeline" / BATCH / RELATIVES[0]
        marker = json.loads((report / "failed.json").read_text())
        assert marker["stage"] == ("upload" if mode == "upload_failure" else "validate")
        with pytest.raises(pipeline.ChunkProcessingError):
            pipeline.process_chunk(SOURCES[0], raw_root / BATCH, output_root / BATCH,
                                   output_root / "pipeline" / BATCH, SimpleNamespace(delete_local=True),
                                   Client(), None)
        assert not raws[0].exists() and not samples[0].exists()
    elif mode == "partial_upload":
        assert [row["original_path"] for row in read_mapping(csv, pipeline.DESTINATION)] == [SOURCES[0]]
        assert not raws[1].exists() and not samples[1].exists()
    elif mode == "unexpected_file":
        assert events == [f"{stage}-{index}" for index in range(1)
                          for stage in ("download", "convert", "load", "annotate", "upload")]
        assert [row["original_path"] for row in read_mapping(csv, pipeline.DESTINATION)] == [SOURCES[0]]
        assert raws[0].is_dir() and samples[0].is_dir()
        assert not raws[1].exists() and not samples[1].exists()
    else:
        assert events == [f"{stage}-{index}" for index in range(2)
                          for stage in ("download", "convert", "load", "annotate", "upload")]
        assert [path.exists() for path in (*raws, *samples)] == [mode == "keep"] * 4
        rows = read_mapping(csv, pipeline.DESTINATION)
        assert [row["original_path"] for row in rows] == SOURCES


def test_published_chunk_resumes_cleanup_without_reprocessing(tmp_path, monkeypatch):
    raw_root, output_root = tmp_path / "prt", tmp_path / "prt_humancoin"
    raw, sample = raw_root / BATCH / RELATIVES[0], output_root / BATCH / RELATIVES[0]
    target = pipeline.DESTINATION + "group/name/"
    report = output_root / "pipeline" / BATCH / RELATIVES[0]
    write_json(raw / "chunk_timestamps.json", {})
    write_json(raw / pipeline.RECEIPT, {
        "source": SOURCES[0], "files": {"chunk_timestamps.json": (raw / "chunk_timestamps.json").stat().st_size},
    })
    write_json(raw / "calibrations/source.json", {"source_uri": SOURCES[0]})
    (sample / "meta").mkdir(parents=True)
    (sample / "meta/info.json").write_text("{}", encoding="utf-8")
    audio = sample / pipeline.AUDIO_PATH
    audio.parent.mkdir(parents=True)
    audio.write_bytes(b"aac")
    receipt = {"destination_uri": target, "file_sizes": {"meta/info.json": 2, pipeline.AUDIO_PATH: 3}}
    write_json(report / "published.json", {"source": SOURCES[0], "receipt": receipt})

    class Client:
        def objects(self, uri):
            return [{"uri": uri + "meta/info.json", "size": 2},
                    {"uri": uri + pipeline.AUDIO_PATH, "size": 3}]

    def unexpected(*args, **kwargs):
        pytest.fail("A published chunk must not be downloaded, converted, annotated or uploaded again")

    monkeypatch.setattr(pipeline, "download_chunk", unexpected)
    monkeypatch.setattr(pipeline, "run_logged_command", unexpected)
    monkeypatch.setattr(pipeline, "prepare_calibrations", lambda *args: {DEVICE: None})
    rows = []
    monkeypatch.setattr(pipeline, "publish", lambda items, *args: rows.extend(items))
    args = SimpleNamespace(delete_local=True, destination=pipeline.DESTINATION, workers=1,
                           raw_root=raw_root, output_root=output_root, report_root=output_root / "pipeline")
    assert pipeline.run_batch(BATCH, SOURCES[:1], args, Client()) == 0
    assert rows == [(SOURCES[0], target)]
    assert not raw.exists() and not sample.exists()


@pytest.mark.parametrize("fatal", [False, True])
def test_batch_range_continues_only_after_conversion_failures(tmp_path, monkeypatch, fatal):
    config = tmp_path / "ks3-config"
    config.touch()
    batches = []

    def fetch(client, batch, path):
        batches.append(batch)
        return SOURCES

    def run(batch, *args):
        if batch != BATCH:
            return 0
        if fatal:
            raise RuntimeError("first batch failed")
        return 1

    monkeypatch.setattr(pipeline, "KS3", lambda *args: object())
    monkeypatch.setattr(pipeline, "fetch_batch", fetch)
    monkeypatch.setattr(pipeline, "run_batch", run)
    result = pipeline.main(["--start-batch", "1", "--end-batch", "3", "--raw-root", str(tmp_path / "prt"),
                            "--output-root", str(tmp_path / "prt_humancoin"), "--ks3-tool", sys.executable,
                            "--ks3-config", str(config), "--ffmpeg", sys.executable])
    assert result == 1
    assert batches == ([BATCH] if fatal else [BATCH, "batch_0000002", "batch_0000003"])


def _repair_sample_dir(root, name=None):
    from humancoin_datasets.upload_data.base.publication import ANNOTATION

    sample = root / "batch_0000001" / "episode"
    path = sample / ANNOTATION
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(task_name=name, task_description="The person folds a shirt.",
                                    common_task_name="fold_task", scene_classification={"area": "bedroom"})))
    meta = sample / "meta"
    meta.mkdir()
    (meta / "info.json").write_text("{}")
    (meta / "episodes.jsonl").write_text('{"episode_index":0,"tasks":[""]}\n')
    (meta / "tasks.jsonl").write_text('{"task_index":0,"task":""}\n')
    return sample


def test_repair_sample_updates_metadata_and_rolls_back(tmp_path, monkeypatch):
    from io import BytesIO
    from humancoin_datasets.upload_data.base import publication as pub

    sample = _repair_sample_dir(tmp_path / "ok")
    info = {"features": {key: dict(dtype="video", shape=[480, 640, 3], fps=30) for key in pub.STEREO_KEYS}}
    with pytest.raises(ValueError, match="Invalid task_name"):
        pub.publication_labels(sample, info)

    original = (sample / pub.ANNOTATION).read_bytes()
    report = tmp_path / "reports"
    calls = []
    monkeypatch.setattr(pub, "generate_task_name", lambda data, model: calls.append(data) or "fold shirt")
    assert pub.repair_sample(sample, report / "ep", "qwen", apply=False) == "pending"
    assert not calls and (sample / pub.ANNOTATION).read_bytes() == original
    assert pub.repair_sample(sample, report / "ep", "qwen", apply=True) == "repaired"
    assert pub.publication_labels(sample, info)[1] == "l1_bedroom_fold_shirt"
    assert json.loads((sample / "meta/tasks.jsonl").read_text())["task"] == "fold shirt"
    assert json.loads((sample / "meta/episodes.jsonl").read_text())["tasks"] == ["fold shirt"]
    assert any(p.read_bytes() == original for p in report.rglob("*.bak"))
    assert pub.repair_sample(sample, report / "ep", "qwen", apply=True) == "valid"
    assert len(calls) == 1

    # Rollback restores all files on write failure
    rb_sample = _repair_sample_dir(tmp_path / "rollback")
    before = {file: file.read_bytes() for file in rb_sample.rglob("*") if file.is_file()}
    orig_replace = pub.replace_bytes

    def fail_annotation(path, data):
        if path == rb_sample / pub.ANNOTATION:
            raise OSError("disk full")
        orig_replace(path, data)

    monkeypatch.setattr(pub, "replace_bytes", fail_annotation)
    with pytest.raises(ValueError, match="disk full"):
        pub.repair_sample(rb_sample, tmp_path / "r_rb", "qwen")
    assert before == {file: file.read_bytes() for file in rb_sample.rglob("*") if file.is_file()}
    monkeypatch.setattr(pub, "replace_bytes", orig_replace)

    # Model request & invalid output keeps original annotation intact
    inv_sample = _repair_sample_dir(tmp_path / "invalid", "???")
    inv_original = (inv_sample / pub.ANNOTATION).read_bytes()
    monkeypatch.undo()
    monkeypatch.setattr(pub, "_qwen_settings", lambda model: ("test", "https://example.invalid", "DashScope"))

    def respond(request, timeout):
        body = json.loads(request.data)
        assert json.loads(body["messages"][1]["content"]) == {"task_description": "The person folds a shirt."}
        return BytesIO(json.dumps({"choices": [{"message": {"content": '{"task_name":"invent shirt"}'}}]}).encode())

    monkeypatch.setattr(pub.urllib.request, "urlopen", respond)
    inv_report = tmp_path / "r_inv"
    with pytest.raises(ValueError, match="unresolved"):
        pub.repair_sample(inv_sample, inv_report, "qwen")
    assert (inv_sample / pub.ANNOTATION).read_bytes() == inv_original
    assert json.loads(next(inv_report.rglob("result.json")).read_text())["status"] == "failed"
