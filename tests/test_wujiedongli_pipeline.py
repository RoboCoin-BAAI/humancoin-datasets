import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from humancoin_datasets.upload_data.wujiedongli import run
from humancoin_datasets.upload_data.wujiedongli.run import read_mapping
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

    def convert_episode(source, sample, info, row, stats, tasks, *, ffmpeg, encode_threads=4):
        index = row["episode_index"]
        assert source == raw and sample.parent == converted and processed_indices[len(uploaded)] == index
        assert downloaded == metadata.union(*(media[i] for i in processed_indices if i <= index))
        features = {key: dict(dtype="video", shape=[1080, 1920, 3], fps=30,
                              info=dict(converter.RGB_INFO_METADATA)) for key in pipeline.STEREO_KEYS}
        write(sample / "meta/info.json", dict(codebase_version="v2.1", total_episodes=1, features=features))
        write(sample / "meta/episodes.jsonl", dict(episode_index=0, tasks=[""]))
        write(sample / "meta/tasks.jsonl", dict(task_index=0, task=""))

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
            assert raw.is_dir()
            assert sample == annotated[-1]
            if failure == "all" or (failure == "upload" and sample != first_episode):
                raise RuntimeError("KS3 upload verification failed")
            uploaded.append(sample)
            sizes = pipeline.file_sizes(sample)
            return {"files": len(sizes), "file_sizes": sizes}

        def copy(self, source, target):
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
        assert raw.is_dir()
        if failure == "all":
            assert first_episode.is_dir() == (not resume)
            assert not objects and not csv_path.exists()
            return
        # Completed episode 0 is deleted immediately upon verified upload while failing episode 1 stays local.
        assert not first_episode.exists()
        assert (converted / "task-129-episode_000001").is_dir()
        assert not (raw / "videos/episode-0").exists()
        assert (raw / "data/shared.parquet").is_file()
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


@pytest.mark.parametrize(("rgb_spec_ok", "rgb_size_matches_source", "depth_size_ok", "expect_reuse"), [
    (True, False, True, True),   # New unified encoding with different RGB byte size
    (False, True, True, True),   # Existing historical copy-encoded episode reused as-is
    (False, False, True, False), # Neither unified spec nor matching source size
    (True, False, False, False), # Depth size mismatch
])
def test_reuse_published_episode_accepts_new_and_legacy_published(
        tmp_path, rgb_spec_ok, rgb_size_matches_source, depth_size_ok, expect_reuse):
    uri = run.DESTINATION + (
        "l1_study_room_organize_task_1920x1080_30fps_2views/l1_study_room_organize_desk_task-129_episode_000000/"
    )
    source_info = {
        "fps": 30.0,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "source_episode_metadata": {
            "0": {"camera_calibration": {"ego_std": {"common_calibration": {"cam0": {}, "cam1": {}}}}},
        },
    }
    row = {
        "episode_index": 0,
        "length": 10,
        "data/chunk_index": 0,
        "data/file_index": 0,
        f"videos/{converter.SOURCE_LEFT}/chunk_index": 0,
        f"videos/{converter.SOURCE_LEFT}/file_index": 0,
        f"videos/{converter.SOURCE_RIGHT}/chunk_index": 0,
        f"videos/{converter.SOURCE_RIGHT}/file_index": 0,
        f"depths/{converter.SOURCE_DEPTH}/path": "depths/observation.depth.left/chunk-000/episode-000000.mp4",
        f"sensors/{converter.IMU}/path": "sensors/observation.imu/chunk-000/episode-000000.csv",
    }
    rgb_info = dict(converter.RGB_INFO_METADATA) if rgb_spec_ok else {"video.codec": "h264", "video.pix_fmt": "yuv420p"}
    remote_payloads = {
        "meta/info.json": json.dumps({
            "codebase_version": "v2.1",
            "total_episodes": 1,
            "total_frames": 10,
            "fps": 30.0,
            "features": {
                converter.LEFT: {"dtype": "video", "shape": [1080, 1920, 3], "fps": 30.0, "info": rgb_info},
                converter.RIGHT: {"dtype": "video", "shape": [1080, 1920, 3], "fps": 30.0, "info": rgb_info},
            },
        }).encode(),
        "meta/episodes.jsonl": (json.dumps({"episode_index": 0, "length": 10}) + "\n").encode(),
        pipeline.ANNOTATION: json.dumps({
            "scene_classification": {"area": "study_room"},
            "common_task_name": "organize_task",
            "task_name": "organize desk",
        }).encode(),
        converter.DATASET_MANIFEST: json.dumps({"dataset_name": "task-129"}).encode(),
    }

    class Client:
        def download(self, item, target):
            relative = item["source_uri"].removeprefix(uri)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(remote_payloads[relative])

    index = converter.OUTPUT_EPISODE
    video_path = converter.layout.DEFAULT_VIDEO_PATH
    data_path = converter.layout.DEFAULT_DATA_PATH
    left_key = video_path.format(**index, video_key=converter.LEFT)
    right_key = video_path.format(**index, video_key=converter.RIGHT)
    depth_key = video_path.format(**index, video_key=converter.DEPTH)
    required = {
        left_key, right_key, depth_key, pipeline.ANNOTATION, converter.CAMCHAIN_PATH,
        converter.DATASET_MANIFEST, converter.SOURCE_CALIBRATION_PATH, "meta/info.json",
        "meta/episodes.jsonl", "meta/episodes_stats.jsonl", "meta/tasks.jsonl",
        converter.layout.DEFAULT_INDEX_PATH.format(**index),
        *(data_path.format(**index, feature_key=key)
          for key in (*converter.CAMERA_CLOCKS, *converter.MOTIONS, converter.IMU)),
    }
    objects = {key: {"uri": uri + key, "size": 100} for key in required}
    objects[left_key]["size"] = 999 if rgb_size_matches_source else 555
    objects[right_key]["size"] = 999 if rgb_size_matches_source else 566
    objects[depth_key]["size"] = 777 if depth_size_ok else 888
    downloads = SimpleNamespace(
        client=Client(),
        directory=tmp_path / "task-129",
        objects={
            "videos/observation.images.left_rgb/chunk-000/file-000.mp4": {"size": 999},
            "videos/observation.images.right_rgb/chunk-000/file-000.mp4": {"size": 999},
            "depths/observation.depth.left/chunk-000/episode-000000.mp4": {"size": 777},
        },
    )
    args = SimpleNamespace(destination=run.DESTINATION)
    result = pipeline.reuse_published_episode(
        tmp_path / "task-129-episode_000000", {uri: objects}, source_info, row, downloads, args
    )
    assert result == (uri if expect_reuse else None)


def test_process_task_keeps_cached_local_episode_without_reencoding(tmp_path, monkeypatch):
    source = run.SOURCE + "task-129/"
    raw_batch = tmp_path / "raw/episodes"
    output = tmp_path / "output/batch_0000003"
    report = tmp_path / "report/batch_0000003"
    report.mkdir(parents=True)
    episode = output / "task-129-episode_000000"
    (episode / "meta").mkdir(parents=True)
    (episode / "annotation").mkdir(parents=True)
    (episode / "meta/episodes.jsonl").write_text(json.dumps({"episode_index": 0, "length": 5}) + "\n")
    (episode / "meta/info.json").write_text(json.dumps({
        "codebase_version": "v2.1", "total_episodes": 1, "total_frames": 5,
        "features": {key: {"dtype": "video", "shape": [1080, 1920, 3], "fps": 30} for key in pipeline.STEREO_KEYS},
    }))
    (episode / pipeline.ANNOTATION).write_text(json.dumps({
        "scene_classification": {"area": "office"}, "common_task_name": "organize_task", "task_name": "pick cup",
    }))

    upgraded = []

    class Client:
        def objects(self, uri):
            return [{"uri": source + path, "size": 1}
                    for path in ("meta/info.json", "meta/episodes_stats.jsonl", "meta/tasks.jsonl",
                                 "meta/episodes/chunk-000/file-000.parquet", "data/shared.parquet")]

        def download(self, item, target):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x")

        def upload_directory(self, sample, target, **kwargs):
            sizes = pipeline.file_sizes(sample)
            return {"files": len(sizes), "file_sizes": sizes}

    monkeypatch.setattr(converter, "read_task_metadata",
                        lambda path: ({}, [{"episode_index": 0, "length": 5}], {}, {}))
    monkeypatch.setattr(converter, "episode_files", lambda info, row: ["data/shared.parquet"])
    monkeypatch.setattr(converter, "encode_rgb_video",
                        lambda *args, **kwargs: upgraded.append((args, kwargs)))
    monkeypatch.setattr(pipeline, "run_logged_command", lambda *args, **kwargs: None)

    args = SimpleNamespace(ffmpeg=sys.executable, encode_threads=2, model="qwen3.7-plus", sample_fps=1,
                           cap=0, jobs=1, destination=run.DESTINATION, delete_local=True)
    uploaded = {}
    pipeline.process_task(source, raw_batch, output, report, args, Client(), {}, uploaded)
    assert upgraded == []
    assert episode in uploaded
    assert not episode.exists() and not (raw_batch / "task-129").exists()


def test_resume_ks3_skips_even_when_local_dir_exists_and_cleans_up(tmp_path, monkeypatch):
    batch = "batch_0000003"
    args = SimpleNamespace(raw_root=tmp_path / "raw", output_root=tmp_path / "output",
                           report_root=tmp_path / "report", ffmpeg=sys.executable, encode_threads=2,
                           model="qwen3.7-plus", sample_fps=1, cap=0, workers=1, jobs=1,
                           ks3_tool=None, ks3_config=None, destination=run.DESTINATION, delete_local=True)
    source = run.SOURCE + "task-129/"
    raw = args.raw_root / batch / "episodes/task-129"
    converted = args.output_root / batch
    episode = converted / "task-129-episode_000000"
    (episode / "meta").mkdir(parents=True)
    (episode / "meta/info.json").write_text("{}")
    (raw / "data").mkdir(parents=True)
    (raw / "data/shared.parquet").write_bytes(b"x")
    existing = run.DESTINATION + (
        "l1_study_room_organize_task_1920x1080_30fps_2views/l1_study_room_organize_desk_task-129_episode_000000/"
    )
    published = {episode.name: {existing: {}}}
    stages_called = []
    objects = {}

    class Client:
        def objects(self, uri):
            return [{"uri": source + path, "size": 1}
                    for path in ("meta/info.json", "meta/episodes_stats.jsonl", "meta/tasks.jsonl",
                                 "meta/episodes/chunk-000/file-000.parquet", "data/shared.parquet")]

        def download(self, item, target):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x")

        def upload_directory(self, *a, **kw):
            raise AssertionError("Should not re-upload already published KS3 episode")

        def copy(self, src, dst):
            if src.startswith("ks3://"):
                Path(dst).write_bytes(objects[src])
            else:
                objects[dst] = Path(src).read_bytes()

    monkeypatch.setattr(converter, "read_task_metadata",
                        lambda path: ({}, [{"episode_index": 0, "length": 5}], {}, {}))
    monkeypatch.setattr(converter, "episode_files", lambda info, row: ["data/shared.parquet"])
    monkeypatch.setattr(pipeline, "reuse_published_episode", lambda *a, **kw: existing)
    monkeypatch.setattr(pipeline, "run_logged_command", lambda *a, **kw: stages_called.append(a))

    pipeline.run_batch(batch, [source], args, Client(), published)
    assert stages_called == []
    assert not episode.exists() and not raw.exists()
    csv_path = args.output_root / "final_batch_csv" / f"{batch}.csv"
    assert [row["final_path"] for row in read_mapping(csv_path, args.destination)] == [existing]


def test_reuse_published_prefers_concrete_over_other_task_and_migrates_solo_other_task(tmp_path, monkeypatch):
    other_uri = run.DESTINATION + (
        "l1_office_organize_task_1920x1080_30fps_2views/l1_office_other_task_task-129_episode_000000/"
    )
    concrete_uri = run.DESTINATION + (
        "l1_office_organize_task_1920x1080_30fps_2views/l1_office_arrange_cord_task-129_episode_000000/"
    )
    source_info = {
        "fps": 30.0,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "source_episode_metadata": {
            "0": {"camera_calibration": {"ego_std": {"common_calibration": {"cam0": {}, "cam1": {}}}}},
        },
    }
    row = {
        "episode_index": 0, "length": 10, "data/chunk_index": 0, "data/file_index": 0,
        f"videos/{converter.SOURCE_LEFT}/chunk_index": 0, f"videos/{converter.SOURCE_LEFT}/file_index": 0,
        f"videos/{converter.SOURCE_RIGHT}/chunk_index": 0, f"videos/{converter.SOURCE_RIGHT}/file_index": 0,
        f"depths/{converter.SOURCE_DEPTH}/path": "depths/observation.depth.left/chunk-000/episode-000000.mp4",
        f"sensors/{converter.IMU}/path": "sensors/observation.imu/chunk-000/episode-000000.csv",
    }
    def payloads_for(task_name):
        return {
            "meta/info.json": json.dumps({
                "codebase_version": "v2.1", "total_episodes": 1, "total_frames": 10, "fps": 30.0,
                "features": {
                    converter.LEFT: {"dtype": "video", "shape": [1080, 1920, 3], "fps": 30.0,
                                     "info": {"video.codec": "h264", "video.pix_fmt": "yuv420p"}},
                    converter.RIGHT: {"dtype": "video", "shape": [1080, 1920, 3], "fps": 30.0,
                                      "info": {"video.codec": "h264", "video.pix_fmt": "yuv420p"}},
                },
            }).encode(),
            "meta/episodes.jsonl": (json.dumps({"episode_index": 0, "length": 10}) + "\n").encode(),
            pipeline.ANNOTATION: json.dumps({
                "scene_classification": {"area": "office"},
                "common_task_name": "organize_task",
                "task_name": task_name,
            }).encode(),
            converter.DATASET_MANIFEST: json.dumps({"dataset_name": "task-129"}).encode(),
        }

    store = {other_uri: payloads_for(None), concrete_uri: payloads_for("arrange cord")}

    class Client:
        def download(self, item, target):
            for base, mapping in store.items():
                if item["source_uri"].startswith(base):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(mapping[item["source_uri"].removeprefix(base)])
                    return
            raise KeyError(item["source_uri"])

    index = converter.OUTPUT_EPISODE
    vp = converter.layout.DEFAULT_VIDEO_PATH
    dp = converter.layout.DEFAULT_DATA_PATH
    left_k = vp.format(**index, video_key=converter.LEFT)
    right_k = vp.format(**index, video_key=converter.RIGHT)
    depth_k = vp.format(**index, video_key=converter.DEPTH)
    required = {
        left_k, right_k, depth_k, pipeline.ANNOTATION, converter.CAMCHAIN_PATH,
        converter.DATASET_MANIFEST, converter.SOURCE_CALIBRATION_PATH, "meta/info.json",
        "meta/episodes.jsonl", "meta/episodes_stats.jsonl", "meta/tasks.jsonl",
        converter.layout.DEFAULT_INDEX_PATH.format(**index),
        *(dp.format(**index, feature_key=key) for key in (*converter.CAMERA_CLOCKS, *converter.MOTIONS, converter.IMU)),
    }
    def make_objects(base):
        objs = {k: {"uri": base + k, "size": 100} for k in required}
        objs[left_k]["size"] = 999
        objs[right_k]["size"] = 999
        objs[depth_k]["size"] = 777
        return objs

    downloads = SimpleNamespace(
        client=Client(), source=run.SOURCE + "task-129/", directory=tmp_path / "task-129",
        objects={
            "videos/observation.images.left_rgb/chunk-000/file-000.mp4": {"size": 999},
            "videos/observation.images.right_rgb/chunk-000/file-000.mp4": {"size": 999},
            "depths/observation.depth.left/chunk-000/episode-000000.mp4": {"size": 777},
        },
    )
    args = SimpleNamespace(destination=run.DESTINATION, output_root=tmp_path, model="qwen3.7-plus")
    target = tmp_path / "batch_0000003/task-129-episode_000000"

    # Case 1: Both concrete and other_task exist -> automatically picks concrete without error
    picked = pipeline.reuse_published_episode(
        target, {other_uri: make_objects(other_uri), concrete_uri: make_objects(concrete_uri)},
        source_info, row, downloads, args,
    )
    assert picked == concrete_uri

    # Case 2: Only other_task exists -> refused for reuse so normal pipeline reprocesses it
    picked2 = pipeline.reuse_published_episode(
        target, {other_uri: make_objects(other_uri)}, source_info, row, downloads, args,
    )
    assert picked2 is None


def test_remove_raw_task_ignores_interrupted_part_temp_files(tmp_path):
    raw = tmp_path / "task-1648"
    (raw / "meta").mkdir(parents=True)
    (raw / "meta/info.json").write_bytes(b"abc")
    (raw / "depths").mkdir(parents=True)
    (raw / "depths/episode-000006.mp4.part.temp").write_bytes(b"partial")
    (raw / "depths/episode-000007.mp4.part").write_bytes(b"partial2")
    source = run.SOURCE + "task-1648/"
    (raw / pipeline.RECEIPT).write_text(json.dumps({"source": source, "files": {"meta/info.json": 3}}))
    pipeline._remove_raw_task(raw, source, SimpleNamespace(downloaded={"meta/info.json": 3}))
    assert not raw.exists()


def test_repair_sample_normalizes_and_retries_with_relaxed_verb_fallback(tmp_path, monkeypatch):
    from io import BytesIO
    from humancoin_datasets.upload_data.base import publication as pub

    def make_sample(root, name=None):
        sample = root / "batch_0000001" / "episode"
        path = sample / pub.ANNOTATION
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(dict(task_name=name, task_description="The person folds a shirt.",
                                        common_task_name="fold_task", scene_classification={"area": "bedroom"})))
        meta = sample / "meta"
        meta.mkdir()
        (meta / "info.json").write_text("{}")
        (meta / "episodes.jsonl").write_text('{"episode_index":0,"tasks":[""]}\n')
        (meta / "tasks.jsonl").write_text('{"task_index":0,"task":""}\n')
        return sample

    monkeypatch.setattr(pub, "_qwen_settings", lambda model: ("test", "https://example.invalid", "DashScope"))

    sample1 = make_sample(tmp_path / "case1", None)
    responses1 = iter(['{"task_name":"rearranging grey shirts"}'])
    monkeypatch.setattr(
        pub.urllib.request, "urlopen",
        lambda req, timeout: BytesIO(json.dumps({"choices": [{"message": {"content": next(responses1)}}]}).encode()),
    )
    assert pub.repair_sample(sample1, tmp_path / "report1", "qwen", allow_relaxed_verb=True) == "repaired"
    assert json.loads((sample1 / pub.ANNOTATION).read_text())["task_name"] == "arrange shirt"
    assert json.loads(next((tmp_path / "report1").rglob("result.json")).read_text())["tier"] == "v3_strict"

    sample2 = make_sample(tmp_path / "case2", None)
    responses2 = iter(['{"task_name":"shuffle cards"}', '{"task_name":"sort cards"}'])
    monkeypatch.setattr(
        pub.urllib.request, "urlopen",
        lambda req, timeout: BytesIO(json.dumps({"choices": [{"message": {"content": next(responses2)}}]}).encode()),
    )
    assert pub.repair_sample(sample2, tmp_path / "report2", "qwen", allow_relaxed_verb=True) == "repaired"
    assert json.loads((sample2 / pub.ANNOTATION).read_text())["task_name"] == "sort card"
    res2 = json.loads(next((tmp_path / "report2").rglob("result.json")).read_text())
    assert res2["tier"] == "v3_strict" and res2["raw_outputs"] == ["shuffle cards", "sort cards"]

    sample3 = make_sample(tmp_path / "case3", None)
    responses3 = iter(['{"task_name":"shuffle cards"}', '{"task_name":"shuffle playing cards"}'])
    monkeypatch.setattr(
        pub.urllib.request, "urlopen",
        lambda req, timeout: BytesIO(json.dumps({"choices": [{"message": {"content": next(responses3)}}]}).encode()),
    )
    assert pub.repair_sample(sample3, tmp_path / "report3", "qwen", allow_relaxed_verb=True) == "repaired"
    assert json.loads((sample3 / pub.ANNOTATION).read_text())["task_name"] == "shuffle playing card"
    assert json.loads(next((tmp_path / "report3").rglob("result.json")).read_text())["tier"] == "relaxed_verb"
    assert pub.repair_sample(sample3, tmp_path / "report3", "qwen", allow_relaxed_verb=True) == "valid"

    sample4 = make_sample(tmp_path / "case4", None)
    responses4 = iter(['{"task_name":"other task"}', '{"task_name":"other task"}'])
    monkeypatch.setattr(
        pub.urllib.request, "urlopen",
        lambda req, timeout: BytesIO(json.dumps({"choices": [{"message": {"content": next(responses4)}}]}).encode()),
    )
    with pytest.raises(ValueError, match="Task name repair failed"):
        pub.repair_sample(sample4, tmp_path / "report4", "qwen", allow_relaxed_verb=True)
