"""Download, convert, validate, annotate and publish Wujiedongli batches."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import fcntl
import math
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO))

from humancoin_datasets.annotation_tasks import sync_task
from humancoin_datasets.common.processes import run_logged_command
from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.base.run import read_batch
from humancoin_datasets.download_data.downloader import RECEIPT
from humancoin_datasets.download_data.wujiedongli.episodes import EpisodeDownloads
from humancoin_datasets.download_data.wujiedongli.inventory import SOURCE, TASK
from humancoin_datasets.upload_data.base.cleanup import file_sizes
from humancoin_datasets.upload_data.base.publication import (
    ANNOTATION, STEREO_KEYS, PipelineKS3 as KS3, read_metadata, repair_sample,
)
from humancoin_datasets.upload_data.ks3 import prefix
from humancoin_datasets.upload_data.wujiedongli.run import DESTINATION, FLAT_EPISODE, plan_episode, publish


sys.path.insert(0, str(REPO / "third_party/Multi-Frequency-LeRobot"))
ARGUS = REPO / "third_party/argus/review/base/run.py"
DEFAULT_ROOT = Path.home() / "data/wujiedongli_humancoin"


def batch_sources(batch, local_csv, client):
    if local_csv is not None:
        sources = read_batch(local_csv)
    else:
        uri = f"{SOURCE}batch_csv/{batch}.csv"
        matches = [item for item in client.objects(uri) if item["uri"] == uri]
        if len(matches) != 1:
            raise ValueError(f"Expected one batch CSV: {uri}")
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / f"{batch}.csv"
            client.download(dict(matches[0], source_uri=uri), path)
            sources = read_batch(path)
    for source in sources:
        if not source.startswith(SOURCE) or not TASK.fullmatch(source[len(SOURCE):-1]):
            raise ValueError(f"Expected a Wujiedongli task directory under {SOURCE}: {source}")
    return sources


def published_episodes(destination, client):
    pattern = re.compile(r"([^/]+/l1_[^/]+_(task-\d+)_(episode_\d{6,})/)(.+)")
    episodes = {}
    for item in client.objects(destination):
        uri = item["uri"]
        if not uri.startswith(destination) or uri.endswith("/") or item["size"] <= 0:
            continue
        match = pattern.fullmatch(uri[len(destination):])
        if match:
            folder, task, episode, path = match.groups()
            candidates = episodes.setdefault(f"{task}-{episode}", {})
            candidates.setdefault(destination + folder, {})[path] = item
    return episodes


def reuse_published_episode(target, candidates, source_info, row, downloads, args):
    from format_convert.wujiedongli import convert_wujiedongli as converter

    index = converter.OUTPUT_EPISODE
    video_path = converter.layout.DEFAULT_VIDEO_PATH
    data_path = converter.layout.DEFAULT_DATA_PATH
    _, left, right, depth, _ = converter.episode_files(source_info, row)
    remote_videos = {
        video_path.format(**index, video_key=key): path
        for key, path in ((converter.LEFT, left), (converter.RIGHT, right), (converter.DEPTH, depth))
    }
    depth_remote_key = video_path.format(**index, video_key=converter.DEPTH)
    required = {
        *remote_videos, ANNOTATION, converter.CAMCHAIN_PATH, converter.DATASET_MANIFEST,
        converter.SOURCE_CALIBRATION_PATH, "meta/info.json", "meta/episodes.jsonl",
        "meta/episodes_stats.jsonl", "meta/tasks.jsonl",
        converter.layout.DEFAULT_INDEX_PATH.format(**index),
        *(data_path.format(**index, feature_key=key)
          for key in (*converter.CAMERA_CLOCKS, *converter.MOTIONS, converter.IMU)),
    }
    calibration = source_info["source_episode_metadata"][str(row["episode_index"])]["camera_calibration"]
    stereo = calibration["ego_std"]["common_calibration"]
    if all("T_cam_imu" in stereo[camera] for camera in ("cam0", "cam1")):
        required.add(converter.IMUCAM_PATH)
    matches = []
    for uri, objects in candidates.items():
        if (not required <= objects.keys()
                or objects[depth_remote_key]["size"] != downloads.objects[depth]["size"]
                or any(objects[key]["size"] <= 0 for key in remote_videos)):
            continue
        with TemporaryDirectory() as temporary:
            sample = Path(temporary) / target.name
            for relative in ("meta/info.json", "meta/episodes.jsonl", ANNOTATION, converter.DATASET_MANIFEST):
                item = objects[relative]
                downloads.client.download(dict(item, source_uri=item["uri"]), sample / relative)
            info = read_metadata(sample / "meta/info.json")
            metadata = read_metadata(sample / "meta/episodes.jsonl")
            manifest = read_metadata(sample / converter.DATASET_MANIFEST)
            rgb_ok = (converter.rgb_info_matches_spec(info)
                      or all(objects[key]["size"] == downloads.objects[path]["size"]
                             for key, path in remote_videos.items()))
            if not (rgb_ok and info.get("total_frames") == metadata.get("length") == row["length"]
                    and info.get("fps") == source_info["fps"]
                    and manifest.get("dataset_name") == downloads.directory.name):
                continue
            try:
                expected, _ = plan_episode(sample, args.destination)
            except ValueError:
                continue
            if uri == expected:
                matches.append(uri)
    if len(matches) > 1:
        raise ValueError(f"Multiple complete KS3 versions for {target.name}: {', '.join(matches)}")
    return next(iter(matches), None)


def _remove_episode_dir(episode, expected_sizes=None):
    if not episode.exists():
        return
    if episode.is_symlink() or episode.resolve() != episode:
        raise ValueError(f"Unsafe converted episode directory: {episode}")
    if expected_sizes is not None:
        if not expected_sizes or file_sizes(episode) != expected_sizes:
            raise ValueError(f"Converted files differ from the upload receipt: {episode}")
    shutil.rmtree(episode)


def _remove_raw_files(raw, paths, downloads):
    for relative in paths:
        path = raw / relative
        if path.is_symlink() or not path.resolve().is_relative_to(raw.resolve()):
            raise ValueError(f"Unsafe raw file path: {path}")
        path.unlink(missing_ok=True)
        path.with_name(path.name + ".part").unlink(missing_ok=True)
        path.with_name(path.name + ".part.temp").unlink(missing_ok=True)
        downloads.downloaded.pop(relative, None)


def _remove_raw_task(raw, source, downloads):
    if not raw.exists():
        return
    if raw.is_symlink() or raw.resolve() != raw:
        raise ValueError(f"Unsafe raw task directory: {raw}")
    for pattern in ("*.part", "*.part.temp"):
        for stray in raw.rglob(pattern):
            if stray.is_file() and not stray.is_symlink() and stray.resolve().is_relative_to(raw.resolve()):
                stray.unlink(missing_ok=True)
    receipt = raw / RECEIPT
    download = read_metadata(receipt)
    if download.get("source") != source or file_sizes(raw, exclude=receipt) != download.get("files"):
        raise ValueError(f"Raw files differ from the download receipt: {raw}")
    shutil.rmtree(raw)


def process_task(source, raw_batch, output, report, args, client, published, uploaded):
    from format_convert.wujiedongli import convert_wujiedongli as converter

    task = source.rstrip("/").rsplit("/", 1)[-1]
    raw = raw_batch / task
    downloads = EpisodeDownloads(source, raw, client)

    def process_episode(episode):
        run_logged_command([sys.executable, "-m", "humancoin_datasets.upload_data.readme_upload.check_load",
                            "--dataset", str(episode), "--mode", "sampled"],
                           report / f"{episode.name}_load.log", cwd=REPO)
        video = episode / f"videos/chunk-000/{STEREO_KEYS[0]}/episode_000000.mp4"
        annotation_path = episode / ANNOTATION
        if not annotation_path.is_file():
            run_logged_command([sys.executable, str(ARGUS), "--data", str(video), "--output", str(annotation_path),
                                "--model", args.model, "--sample-fps", str(args.sample_fps), "--cap", str(args.cap),
                                "--retry-once"],
                               report / f"{episode.name}_annotate.log", cwd=REPO)
        repair_sample(episode, report / episode.name, args.model, allow_relaxed_verb=True)
        sync_task(episode)
        target, _ = plan_episode(episode, args.destination)
        receipt = client.upload_directory(episode, target, recursive_copy=True, exclude=("annotation/argus",))
        if args.delete_local:
            _remove_episode_dir(episode, receipt["file_sizes"])
            uploaded[episode] = (target, None)
        else:
            uploaded[episode] = (target, receipt)

    ffmpeg = shutil.which(args.ffmpeg)
    encode_threads = getattr(args, "encode_threads", converter.DEFAULT_ENCODE_THREADS)
    with ThreadPoolExecutor(max_workers=min(args.jobs, 5)) as pool:
        downloads.download_metadata(pool)
        info, episodes, stats, tasks = converter.read_task_metadata(raw)
        targets = [output / f"{task}-episode_{row['episode_index']:06d}" for row in episodes]
        if set(output.glob(f"{task}-episode_*")) - set(targets):
            raise ValueError(f"Unexpected converted episodes for {task}: {output}")
        episode_paths = [converter.episode_files(info, row) for row in episodes]
        last_use = {}
        for idx, paths in enumerate(episode_paths):
            for relative in paths:
                last_use[relative] = idx
        for idx, (row, target, paths) in enumerate(zip(episodes, targets, episode_paths)):
            if target.is_symlink():
                raise ValueError(f"Unsafe episode directory: {target}")
            releasable_raw = [relative for relative in paths if last_use[relative] <= idx]
            candidates = published.get(target.name)
            if candidates:
                uri = reuse_published_episode(target, candidates, info, row, downloads, args)
                if uri:
                    if args.delete_local:
                        _remove_episode_dir(target)
                        _remove_raw_files(raw, releasable_raw, downloads)
                        uploaded[target] = (uri, None)
                    else:
                        local_receipt = {"file_sizes": file_sizes(target)} if target.exists() else None
                        uploaded[target] = (uri, local_receipt)
                    continue
            cached = converter.reuse_episode(target, row["length"])
            if cached and args.delete_local:
                # Include existing raw files in the cleanup receipt without downloading cached video again.
                downloads.download(paths, pool, existing_only=True)
            else:
                downloads.download(paths, pool)
            if not cached:
                converter.convert_downloaded_episode(raw, target, info, row, stats, tasks, ffmpeg=ffmpeg,
                                                     encode_threads=encode_threads)
            process_episode(target)
            if args.delete_local:
                _remove_raw_files(raw, releasable_raw, downloads)
        downloads.save_receipt()
        if args.delete_local:
            _remove_raw_task(raw, source, downloads)


def cleanup_batch(sources, raw, receipts):
    raw_tasks = []
    for source in sources:
        task = raw / source.rstrip("/").rsplit("/", 1)[-1]
        if task.resolve() != task:
            raise ValueError(f"Unsafe raw task directory: {task}")
        receipt = task / RECEIPT
        download = read_metadata(receipt)
        if download.get("source") != source or file_sizes(task, exclude=receipt) != download.get("files"):
            raise ValueError(f"Raw files differ from the download receipt: {task}")
        raw_tasks.append(task)

    for episode, receipt in receipts:
        expected = receipt["file_sizes"]
        if episode.resolve() != episode or not expected or file_sizes(episode) != expected:
            raise ValueError(f"Converted files differ from the upload receipt: {episode}")
    for episode, _ in receipts:
        shutil.rmtree(episode)
    for task in raw_tasks:
        shutil.rmtree(task)


def run_batch(batch, sources, args, client, published=None):
    raw, output, report = (root / batch for root in (args.raw_root, args.output_root, args.report_root))
    if any(path.resolve() != path for path in (raw, output, report)):
        raise ValueError(f"Unsafe batch directory: {batch}")
    report.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for directory in (output, raw):
            directory.mkdir(parents=True, exist_ok=True)
            lock_path = directory / ".wujiedongli.lock"
            if lock_path.is_symlink():
                raise ValueError(f"Unsafe batch lock: {lock_path}")
            lock = locks.enter_context(lock_path.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        names = {source.rstrip("/").rsplit("/", 1)[-1] for source in sources}
        for entry in output.glob("task-*"):
            match = FLAT_EPISODE.fullmatch(entry.name)
            if match is None or match[1] not in names:
                raise ValueError(f"Unexpected conversion directory: {entry}")
        episode_raw = raw / "episodes"
        rows, receipts, failures = [], [], 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = {}
            for source in sources:
                # Keep verified episodes even if a later episode in this task fails.
                uploaded = {}
                future = pool.submit(process_task, source, episode_raw, output, report, args, client,
                                     published or {}, uploaded)
                pending[future] = source, uploaded
            for future in as_completed(pending):
                source, uploaded = pending[future]
                try:
                    future.result()
                except (OSError, ValueError, RuntimeError, KeyError) as error:
                    failures += 1
                    print(f"Failed {source}: {error}", file=sys.stderr, flush=True)
                for episode, (target, receipt) in uploaded.items():
                    rows.append((source, target))
                    if receipt is not None:
                        receipts.append((episode, receipt))
        if not failures:
            remaining = set(output.glob("task-*"))
            expected = set() if args.delete_local else {sample for sample, _ in receipts}
            if remaining != expected:
                raise ValueError(f"Converted episodes do not match the source batch: {output}")
        if rows:
            publish(rows, batch, args.destination, args.output_root / "final_batch_csv", client)
        if failures:
            raise RuntimeError(f"{failures} of {len(sources)} tasks failed; published {len(rows)} episodes")
        if args.delete_local and receipts:
            cleanup_batch(sources, episode_raw, receipts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", type=batch_name)
    parser.add_argument("--start-batch", type=int)
    parser.add_argument("--end-batch", type=int)
    parser.add_argument("--batch-csv", type=Path, help="Use a local source CSV for one batch")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--raw-root", type=Path, help="Defaults to OUTPUT_ROOT/raw")
    parser.add_argument("--report-root", type=Path, help="Defaults to OUTPUT_ROOT/pipeline")
    parser.add_argument("--destination", default=DESTINATION)
    deployed_tool = Path("/opt/ks3/ks3util-2.18")
    parser.add_argument("--ks3-tool", type=Path,
                        default=deployed_tool if deployed_tool.is_file() else shutil.which("ks3util"))
    parser.add_argument("--ks3-config", type=Path, default=next((path for path in (
        Path("/opt/ks3/ks3util-config-team"), Path.home() / "ks3/ks3util-config-pwm",
    ) if path.is_file()), Path.home() / ".ks3utilconfig"))
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--encode-threads", type=int, default=4,
                        help="libx264 threads per ffmpeg RGB encoding process (default: 4)")
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument("--sample-fps", type=float, default=1)
    parser.add_argument("--cap", type=float, default=0, help="Argus spending limit per episode in USD; 0 disables it")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent tasks within each batch")
    parser.add_argument("--jobs", type=int, default=8, help="Concurrent KS3 objects per episode, up to five")
    parser.add_argument("--dry-run", action="store_true", help="Preview task sources without processing them")
    parser.add_argument("--resume-ks3", action="store_true", help="Reuse complete episodes already published to KS3")
    retention = parser.add_mutually_exclusive_group()
    retention.add_argument("--keep-local", dest="delete_local", action="store_false")
    retention.add_argument("--delete-local", action="store_true", help="Remove verified raw and converted tasks")
    parser.set_defaults(delete_local=False)
    args = parser.parse_args(argv)

    if args.batch_id and args.start_batch is None and args.end_batch is None:
        batches = [args.batch_id]
    elif (args.batch_id is None and args.batch_csv is None and args.start_batch is not None
          and args.end_batch is not None and 1 <= args.start_batch <= args.end_batch):
        batches = [batch_name(str(index)) for index in range(args.start_batch, args.end_batch + 1)]
    else:
        parser.error("Specify --batch-id or an inclusive --start-batch/--end-batch range")
    if (args.workers < 1 or not 1 <= args.jobs <= 10000 or args.encode_threads < 1
            or not math.isfinite(args.sample_fps) or args.sample_fps <= 0
            or not math.isfinite(args.cap) or args.cap < 0
            or not args.model.startswith(("qwen", "dashscope/"))):
        parser.error("Invalid workers, jobs, encode-threads, Argus sampling rate, cap or model")
    try:
        args.destination = prefix(args.destination)
    except ValueError as error:
        parser.error(str(error))
    args.output_root = args.output_root.expanduser().resolve()
    args.raw_root = (args.raw_root or args.output_root / "raw").expanduser().resolve()
    args.report_root = (args.report_root or args.output_root / "pipeline").expanduser().resolve()
    if not args.dry_run:
        ffmpeg = shutil.which(args.ffmpeg)
        if not ffmpeg:
            parser.error(f"FFmpeg executable not found: {args.ffmpeg}")
        # The NVIDIA converter invokes ffmpeg by name from its own working directory.
        args.ffmpeg = str(Path(ffmpeg).absolute())
        os.environ["PATH"] = os.pathsep.join([str(Path(args.ffmpeg).parent), *os.get_exec_path()])
    if args.dry_run and args.batch_csv:
        client = None
    else:
        if args.ks3_tool is None or not args.ks3_config.expanduser().is_file():
            parser.error("Provide a KS3 tool and configuration with --ks3-tool and --ks3-config")
        args.ks3_tool = args.ks3_tool.expanduser().resolve()
        args.ks3_config = args.ks3_config.expanduser().resolve()
        client = KS3(args.ks3_tool, args.ks3_config)

    try:
        published = published_episodes(args.destination, client) if args.resume_ks3 and client is not None else {}
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Could not read existing KS3 episodes: {error}\n")

    failed = False
    for batch in batches:
        try:
            paths = [root / batch for root in (args.raw_root, args.output_root, args.report_root)]
            if any(left.is_relative_to(right) for i, left in enumerate(paths)
                   for j, right in enumerate(paths) if i != j):
                raise ValueError("Raw, converted and report batch directories must be separate")
            local_csv = args.batch_csv.expanduser() if args.batch_csv else None
            sources = batch_sources(batch, local_csv, client)
            if local_csv and not args.dry_run and set(sources) != set(batch_sources(batch, None, client)):
                raise ValueError(f"Local CSV differs from the KS3 batch manifest: {local_csv}")
            print(f"{batch}: {len(sources)} tasks", flush=True)
            if args.dry_run:
                for source in sources:
                    print(source, flush=True)
            else:
                run_batch(batch, sources, args, client, published)
        except (OSError, RuntimeError, ValueError) as error:
            failed = True
            print(f"Failed {batch}: {error}", file=sys.stderr, flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
