import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from threading import Barrier

from scripts.zhiyujishi import pipeline
from humancoin_datasets.upload_data.base.cleanup import file_sizes
from humancoin_datasets.download_data.downloader import RECEIPT


def test_missing_batch_csv_fetches_and_caches_only_verified_lists(tmp_path, monkeypatch):
    csv_root = tmp_path / "batches"
    batch = "batch_0000001"
    source = pipeline.SOURCE + "sample/186460/"
    valid = f"目标路径\n{source}\n".encode()
    uri = f"{pipeline.SOURCE}batch_csv/"
    copies, processed = [], []

    class Client:
        def copy(self, source, target):
            copies.append(source)
            content = valid if not source.endswith("0000002.csv") else b"invalid CSV"
            Path(target).write_bytes(content)

        def objects(self, source):
            size = len(valid) if source.endswith("0000001.csv") else len(b"invalid CSV")
            return [{"uri": source, "size": size}]

    def run_batch(batch, recordings, args, client):
        assert recordings == [(source, "186460")]
        processed.append(batch)
        return True

    monkeypatch.setattr(pipeline, "KS3", lambda *args: Client())
    monkeypatch.setattr(pipeline, "run_batch", run_batch)
    args = ["--csv-root", str(csv_root)]
    one = [*args, "--batch-id", "1"]
    assert pipeline.main([*one, "--dry-run"]) == 1
    assert pipeline.main([*one, "--batch-csv", str(tmp_path / "explicit.csv")]) == 1
    assert not copies and not csv_root.exists()

    assert pipeline.main([*args, "--start-batch", "1", "--end-batch", "3"]) == 1
    assert copies == [f"{uri}batch_{i:07d}.csv" for i in (1, 2, 3)]
    cached, = csv_root.iterdir()
    assert cached.name == f"{batch}.csv" and cached.read_bytes() == valid
    assert processed == [batch]
    assert pipeline.main(one) == 0
    assert len(copies) == 3 and processed == [batch, batch]


def test_workers_process_two_recordings_concurrently(tmp_path, monkeypatch):
    csv_path = tmp_path / "batch_0000001.csv"
    sources = [pipeline.SOURCE + f"sample/{name}/" for name in ("186460", "186461")]
    csv_path.write_text("目标路径\n" + "\n".join(sources) + "\n", encoding="utf-8")
    destination = "ks3://test-bucket/publish/"
    barrier = Barrier(2, timeout=3)

    def process(source, name, batch, args, client, report):
        assert args.workers == 6 and args.jobs == 16
        barrier.wait()
        return dict(identity=dict(source=source), upload=dict(destination_uri=destination + name + "/"))

    published = []

    def publish(rows, *args):
        published.extend(source for source, _ in rows)
        return destination + "final_batch_csv/batch_0000001.csv"

    monkeypatch.setattr(pipeline, "process_recording", process)
    monkeypatch.setattr(pipeline, "publish", publish)
    assert pipeline.main(["--batch-csv", str(csv_path), "--destination", destination,
                          "--workers", "6", "--jobs", "16", "--raw-root", str(tmp_path / "raw"),
                          "--output-root", str(tmp_path / "converted"), "--report-root", str(tmp_path / "reports")]) == 0
    assert sorted(published) == sorted(sources)


def test_batch_pipeline_resumes_and_checks_remote_before_cleanup(tmp_path, monkeypatch):
    batch = "batch_0000001"
    raw_root, output_root, reports = (tmp_path / name for name in ("raw", "converted", "reports"))
    ids = ("186460", "186461")
    sources = {name: pipeline.SOURCE + f"场景/任务/jysc007/{name}/" for name in ids}
    destination = "ks3://test-bucket/publish/"
    group = destination + "l1_study_room_organize_task_1600x900_30fps_2views/"
    targets = {name: group + f"l1_study_room_organize_desk-{name}/" for name in ids}
    final_csv = destination + f"final_batch_csv/{batch}.csv"
    csv_root = tmp_path / "batches"
    csv_root.mkdir()
    (csv_root / f"{batch}.csv").write_text("目标路径\n" + "\n".join(sources.values()) + "\n", encoding="utf-8")
    args = ["--batch-id", "1", "--csv-root", str(csv_root), "--destination", destination,
            "--raw-root", str(raw_root), "--output-root", str(output_root), "--report-root", str(reports)]
    events = []
    objects = {}

    class Client:
        def __init__(self, *args):
            events.append(("client", None))
            self.corrupt_csv = False

        def upload_directory(self, local, target, *, recursive_copy):
            name = local.name
            assert recursive_copy and target == targets[name]
            assert (local / pipeline.RAW_ANNOTATION).is_file() and (local / pipeline.ANNOTATION).is_file()
            events.append(("upload", name))
            sizes = file_sizes(local)
            objects.update({target + path: (local / path).read_bytes() for path in sizes})
            return dict(destination_uri=target, file_sizes=sizes)

        def copy(self, source, target):
            if source.startswith("ks3://"):
                Path(target).write_bytes(b"wrong CSV" if self.corrupt_csv else objects[source])
            else:
                objects[target] = Path(source).read_bytes()

        def objects(self, target):
            events.append(("remote-check", target))
            return [dict(uri=uri, size=len(content)) for uri, content in objects.items() if uri.startswith(target)]

    client = Client()
    events.clear()
    monkeypatch.setattr(pipeline, "KS3", lambda *args: events.append(("client", None)) or client)
    monkeypatch.setattr(pipeline, "qwen_settings", lambda model: None)

    class Downloader:
        def __init__(self, path, *args):
            self.path = path

        def download(self, source):
            name = source.rstrip("/").rsplit("/", 1)[1]
            path = self.path / name
            if path.exists():
                return
            events.append(("download", name))
            path.mkdir(parents=True)
            (path / "data.mcap").write_bytes(b"mcap")
            (path / "annotation.json").write_text("{}")
            (path / RECEIPT).write_text(json.dumps(dict(source=source, files=file_sizes(path))))

    fail_annotation = True

    def run_stage(command, log, *, cwd):
        name, stage, *_ = log.stem.split("_")
        dataset = output_root / batch / name
        events.append((stage, name))
        if stage == "convert":
            assert "--translation-model" not in command
            meta = dataset / "meta"
            meta.mkdir(parents=True)
            features = {key: {"dtype": "video", "shape": [900, 1600, 3], "fps": 30}
                        for key in pipeline.STEREO_KEYS}
            (meta / "info.json").write_text(json.dumps(dict(features=features)))
            raw_json = raw_root / batch / name / "annotation.json"
            annotation = dataset / pipeline.RAW_ANNOTATION
            annotation.parent.mkdir()
            annotation.write_text(json.dumps(dict(
                source=dict(file=str(raw_json), sha256=sha256(raw_json.read_bytes()).hexdigest()),
                annotation_provenance={"provider": "zhiyujishi"},
            )))
        elif stage == "load":
            assert command[-2:] == ["--mode", "sampled"]
            assert not (dataset / pipeline.ANNOTATION).exists()
        else:
            assert command[command.index("--data") + 1].endswith(f"/{pipeline.STEREO_KEYS[0]}/episode_000000.mp4")
            assert command[command.index("--output") + 1] == str(dataset / pipeline.ANNOTATION)
            assert command.count("--retry-once") == 1
            if name == ids[1] and fail_annotation:
                raise RuntimeError("mock Argus failure")
            (dataset / pipeline.ANNOTATION).write_text(json.dumps(dict(
                scene_classification={"area": "study_room"}, common_task_name="organize_task", task_name="organize desk",
            )))

    monkeypatch.setattr(pipeline, "KS3Downloader", Downloader)
    monkeypatch.setattr(pipeline, "run_logged_command", run_stage)

    assert pipeline.main([*args, "--dry-run", "--delete-local"]) == 0
    assert not events and not any(path.exists() for path in (raw_root, output_root, reports))

    assert pipeline.main([*args, "--keep-local"]) == 1
    assert events == [("client", None), ("download", ids[0]), ("convert", ids[0]), ("load", ids[0]),
                      ("annotate", ids[0]), ("upload", ids[0]), ("download", ids[1]), ("convert", ids[1]),
                      ("load", ids[1]), ("annotate", ids[1])]
    assert list(csv.reader(io.StringIO(objects[final_csv].decode("utf-8-sig"))))[1:] == [
        [sources[ids[0]], targets[ids[0]]]
    ]
    second_record_path = reports / batch / f"{ids[1]}.json"
    failure = json.loads(second_record_path.read_text())["failure"]
    assert failure["stage"] == "annotate"
    events.clear()
    assert pipeline.main(args) == 1
    assert events == [("client", None)]

    info_path = output_root / batch / ids[1] / "meta/info.json"
    info_bytes = info_path.read_bytes()
    info = json.loads(info_bytes)
    info["features"][pipeline.STEREO_KEYS[0]]["shape"] = [1180, 1920, 3]
    info_path.write_text(json.dumps(info))
    events.clear()
    assert pipeline.main([*args, "--retry-annotation"]) == 1
    assert events == [("client", None)]
    failure = json.loads(second_record_path.read_text())["failure"]
    assert failure["stage"] == "load" and "1600x900" in failure["error"]
    assert json.loads(info_path.read_text()) == info
    info_path.write_bytes(info_bytes)

    fail_annotation = False
    events.clear()
    client.corrupt_csv = True
    assert pipeline.main([*args, "--retry-annotation", "--delete-local"]) == 1
    assert events == [("client", None), ("annotate", ids[1]), ("upload", ids[1])]
    assert all((root / batch / name).exists() for root in (raw_root, output_root) for name in ids)
    assert list(csv.reader(io.StringIO(objects[final_csv].decode("utf-8-sig"))))[1:] == [
        [sources[name], targets[name]] for name in ids
    ]

    client.corrupt_csv = False
    published = objects[final_csv]
    record_path = reports / batch / f"{ids[0]}.json"
    record_bytes = record_path.read_bytes()
    for legacy_target in (group + f"{ids[0]}/", targets[ids[0]].replace("1600x900", "1920x1180")):
        record = json.loads(record_bytes)
        record["upload"]["destination_uri"] = legacy_target
        record_path.write_text(json.dumps(record))
        events.clear()
        assert pipeline.main([*args, "--delete-local"]) == 1
        assert events == [("client", None)]
        assert json.loads(record_path.read_text()) == record
        assert objects[final_csv] == published
        assert all((root / batch / name).exists() for root in (raw_root, output_root) for name in ids)
    record_path.write_bytes(record_bytes)

    bad_key = targets[ids[1]] + "meta/info.json"
    content = objects.pop(bad_key)
    assert pipeline.main([*args, "--delete-local"]) == 1
    assert not (output_root / batch / ids[0]).exists()
    assert (raw_root / batch / ids[1]).exists() and (output_root / batch / ids[1]).exists()
    objects[bad_key] = content
    assert pipeline.main([*args, "--delete-local"]) == 0
    assert not any((root / batch / name).exists() for root in (raw_root, output_root) for name in ids)


def test_zhiyujishi_repair_sample_updates_digest_and_rejects_tampered(tmp_path, monkeypatch):
    import hashlib
    import pytest
    from humancoin_datasets.upload_data.base import publication as pub

    sample = tmp_path / "batch_0000001" / "episode"
    ann = sample / pipeline.ANNOTATION
    ann.parent.mkdir(parents=True)
    ann.write_text(json.dumps(dict(task_name=None, task_description="The person folds a shirt.",
                                   common_task_name="fold_task", scene_classification={"area": "bedroom"})))
    meta = sample / "meta"
    meta.mkdir()
    (meta / "info.json").write_text("{}")
    (meta / "episodes.jsonl").write_text('{"episode_index":0,"tasks":[""]}\n')
    (meta / "tasks.jsonl").write_text('{"task_index":0,"task":""}\n')

    original = ann.read_bytes()
    report = tmp_path / "reports"
    record = report / "batch_0000001" / "episode.json"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"annotation_sha256": hashlib.sha256(original).hexdigest(),
                                  "identity": {"converted": str(sample)}}))
    monkeypatch.setattr(pub, "generate_task_name", lambda data, model: "fold shirt")
    assert pipeline.repair_sample(sample, report / "ep", "qwen", record_path=record) == "repaired"
    assert json.loads(ann.read_text())["task_name"] == "fold shirt"
    assert json.loads(record.read_text())["annotation_sha256"] == hashlib.sha256(ann.read_bytes()).hexdigest()

    # Tampered digest blocks repair
    bad_sample = tmp_path / "batch_0000001" / "tampered"
    bad_ann = bad_sample / pipeline.ANNOTATION
    bad_ann.parent.mkdir(parents=True)
    bad_ann.write_text(json.dumps(dict(task_name=None, task_description="The person folds a shirt.")))
    bad_record = report / "batch_0000001" / "tampered.json"
    bad_record.write_text(json.dumps({"annotation_sha256": "changed", "identity": {"converted": str(bad_sample)}}))
    with pytest.raises(ValueError, match="Verified Argus result changed"):
        pipeline.repair_sample(bad_sample, report / "bad_ep", "qwen", record_path=bad_record)
