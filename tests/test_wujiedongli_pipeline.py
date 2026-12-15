import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from humancoin_datasets.download_data_gpu.base.batch import read_mapping
from humancoin_datasets.upload_data.wujiedongli import run
from scripts.wujiedongli import pipeline
from format_convert.wujiedongli import convert_wujiedongli as converter


@pytest.mark.parametrize(("failure", "resume"), [
    (None, False), ("load", False), ("annotation", False), ("upload", False), ("all", False), ("upload", True), (None, True),
])
def test_pipeline_publishes_one_row_per_episode_before_cleanup(tmp_path, monkeypatch, failure, resume):
    batch = "batch_0000002"
    args = SimpleNamespace(raw_root=tmp_path / "raw", output_root=tmp_path / "output",
                           report_root=tmp_path / "report", ffmpeg="ffmpeg", model="qwen3.7-plus", sample_fps=1,
                           cap=0, workers=2, jobs=1, ks3_tool=None, ks3_config=None,
                           destination=run.DESTINATION, delete_local=True)
    source = run.SOURCE + "task-129/"
    raw = args.raw_root / batch / "episodes/task-129"
    converted = args.output_root / batch
    first_episode = converted / "task-129-episode_000000"
    existing = run.DESTINATION + (
        "l1_study_room_organize_task_1920x1080_30fps_2views/l1_study_room_organize_desk_task-129_episode_000000/"
    )
    published = {first_episode.name: {existing: {}}} if resume else {}
    processed_indices = [1] if resume else [0, 1]
    objects = {}
    loaded, annotated, uploaded = [], [], []
    rows = [{"episode_index": index, "length": 2} for index in range(2)]
    metadata = {"meta/info.json", "meta/episodes_stats.jsonl", "meta/tasks.jsonl",
                "meta/episodes/chunk-000/file-000.parquet"}
    media = [{"data/shared.parquet", f"videos/episode-{index}"} for index in range(2)]
    downloaded = set()

    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    def read_task_metadata(path):
        assert path == raw and downloaded == metadata
        return {}, rows, {}, {}

    def convert_episode(source, sample, info, row, stats, tasks, *, ffmpeg):
        index = row["episode_index"]
        assert source == raw and sample.parent == converted and processed_indices[len(uploaded)] == index
        assert downloaded == metadata.union(*(media[i] for i in processed_indices if i <= index))
        features = {key: dict(dtype="video", shape=[1080, 1920, 3], fps=30) for key in pipeline.STEREO_KEYS}
        write(sample / "meta/info.json", dict(codebase_version="v2.1", total_episodes=1, features=features))
        write(sample / "meta/episodes.jsonl", dict(episode_index=0))

    def stage(command, log_path, *, cwd):
        if command[1] == "-m":
            assert command[2] == "humancoin_datasets.upload_data.readme_upload.check_load"
            assert command[-2:] == ["--mode", "sampled"]
            sample = Path(command[command.index("--dataset") + 1])
            assert (sample / "meta/info.json").is_file() and sample not in annotated
            if failure == "load" and sample != first_episode:
                raise RuntimeError("HumanCoin failed to load the dataset")
            loaded.append(sample)
        else:
            assert command[1] == str(pipeline.ARGUS)
            assert command[-3:] == ["--cap", "0", "--retry-once"]
            annotation = Path(command[command.index("--output") + 1])
            assert annotation.parent.parent == loaded[-1] and len(loaded) == len(uploaded) + 1
            if failure == "annotation" and annotation.parent.parent.name == "task-129-episode_000001":
                raise RuntimeError("Argus failed")
            annotated.append(annotation.parent.parent)
            area = "study_room" if annotation.parent.parent == first_episode else "retail_store"
            write(annotation, dict(scene_classification={"area": area}, common_task_name="organize_task",
                                   task_name="organize desk"))

    class Client:
        def objects(self, uri):
            assert uri == source
            return [{"uri": source + path, "size": 1}
                    for path in metadata.union(*media, {"unrelated-object"})]

        def download(self, item, target):
            relative = item["source_uri"].removeprefix(source)
            assert relative in metadata | media[processed_indices[len(uploaded)]]
            assert relative not in downloaded
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x")
            downloaded.add(relative)

        def upload_directory(self, sample, target, **kwargs):
            assert raw.is_dir() and first_episode.is_dir() == (not resume)
            assert sample == annotated[-1]
            if failure == "all" or (failure == "upload" and sample != first_episode):
                raise RuntimeError("KS3 upload verification failed")
            uploaded.append(sample)
            sizes = pipeline.file_sizes(sample)
            return {"files": len(sizes), "file_sizes": sizes}

        def copy(self, source, target):
            assert raw.is_dir() and first_episode.is_dir() == (not resume)
            if source.startswith("ks3://"):
                Path(target).write_bytes(objects[source])
            else:
                objects[target] = Path(source).read_bytes()

    monkeypatch.setattr(converter, "read_task_metadata", read_task_metadata)
    monkeypatch.setattr(converter, "episode_files", lambda info, row: sorted(media[row["episode_index"]]))
    monkeypatch.setattr(converter, "convert_downloaded_episode", convert_episode)
    monkeypatch.setattr(pipeline, "run_logged_command", stage)
    if resume:
        def reuse(sample, candidates, info, row, downloads, args):
            assert sample == first_episode and candidates == published[sample.name]
            assert row["episode_index"] == 0 and downloaded == metadata
            return existing

        monkeypatch.setattr(pipeline, "reuse_published_episode", reuse)
    csv_path = args.output_root / "final_batch_csv" / f"{batch}.csv"
    if failure:
        with pytest.raises(RuntimeError, match="1 of 1 tasks failed"):
            pipeline.run_batch(batch, [source], args, Client(), published)
        assert raw.is_dir() and first_episode.is_dir() == (not resume)
        if failure == "all":
            assert not objects and not csv_path.exists()
            return
        assert [row["final_path"] for row in read_mapping(csv_path, args.destination)] == [existing]
        assert objects == {args.destination + f"final_batch_csv/{batch}.csv": csv_path.read_bytes()}
        return

    pipeline.run_batch(batch, [source], args, Client(), published)
    assert not raw.exists() and not list(converted.glob("task-*"))
    rows = read_mapping(csv_path, args.destination)
    assert [row["original_path"] for row in rows] == [source, source]
    assert {row["local_name"] for row in rows} == {
        "l1_study_room_organize_desk_task-129_episode_000000",
        "l1_retail_store_organize_desk_task-129_episode_000001",
    }
    assert objects == {args.destination + f"final_batch_csv/{batch}.csv": csv_path.read_bytes()}


def test_explicit_ffmpeg_available_to_child_processes(tmp_path, monkeypatch):
    ffmpeg = tmp_path / "ffmpeg"
    ffmpeg.write_text("#!/bin/sh\nexit 0\n")
    ffmpeg.chmod(0o755)
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setattr(pipeline, "KS3", lambda *args: None)
    monkeypatch.setattr(pipeline, "batch_sources", lambda *args: [])
    monkeypatch.setattr(pipeline, "run_batch", lambda *args: None)
    assert pipeline.main(["--batch-id", "1", "--ks3-tool", str(ffmpeg),
                          "--ks3-config", str(ffmpeg), "--ffmpeg", str(ffmpeg)]) == 0
    assert pipeline.shutil.which("ffmpeg") == str(ffmpeg)


def test_cached_episode_only_checks_present_raw_files(tmp_path):
    class Client:
        def objects(self, source):
            return [dict(uri=source + path, size=1) for path in ("existing", "missing", "partial")]

        def download(self, item, target):
            assert target.name in ("existing", "partial")
            target.write_bytes(b"x")

    (tmp_path / "existing").write_bytes(b"x")
    (tmp_path / "partial.part").write_bytes(b"x")
    downloads = pipeline.EpisodeDownloads("ks3://bucket/task/", tmp_path, Client())
    with pipeline.ThreadPoolExecutor(1) as pool:
        downloads.download(["existing", "missing", "partial"], pool, existing_only=True)
    assert downloads.downloaded == {"existing": 1, "partial": 1}


def test_multiple_outputs_are_only_allowed_for_task_sources(tmp_path):
    source = "ks3://example/recording/"
    targets = [run.DESTINATION + name for name in ("first/", "second/")]
    with pytest.raises(ValueError, match="Conflicting"):
        pipeline.publish([(source, target) for target in targets], "1", run.DESTINATION, tmp_path, None)
    csv_path = tmp_path / "mapping.csv"
    csv_path.write_text("原始数据路径,最终数据路径\n" + "".join(f"{source},{target}\n" for target in targets))
    with pytest.raises(ValueError, match="Duplicate source"):
        read_mapping(csv_path, run.DESTINATION)
