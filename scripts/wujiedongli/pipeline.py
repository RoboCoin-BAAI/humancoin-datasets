"""Download, convert, validate, annotate and publish Wujiedongli batches."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import fcntl
import math
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO))

from humancoin_datasets.common.processes import run_logged_command
from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.base.run import read_batch
from humancoin_datasets.download_data.downloader import RECEIPT, KS3Downloader
from humancoin_datasets.download_data.wujiedongli.inventory import SOURCE, TASK
from humancoin_datasets.upload_data.base.cleanup import file_sizes
from humancoin_datasets.upload_data.jingdong.final_batches import publish
from humancoin_datasets.upload_data.ks3 import KS3, prefix
from humancoin_datasets.upload_data.wujiedongli.run import (
    ANNOTATION, DESTINATION, FLAT_EPISODE, STEREO_KEYS, plan_episode, read_metadata, upload_episode,
)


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


def convert_task(raw, output, *, ffmpeg, on_episode):
    from format_convert.wujiedongli.convert_wujiedongli import convert

    return convert(raw, output, ffmpeg=ffmpeg, resume=True, on_episode=on_episode)


def process_task(source, output, report, downloader, args, client):
    task = source.rstrip("/").rsplit("/", 1)[-1]
    raw = downloader.download(source).path
    print(f"{task}: converting {raw}", flush=True)
    count = read_metadata(raw / "meta/info.json")["total_episodes"]
    if type(count) is not int or count < 1:
        raise ValueError(f"Invalid episode count: {raw}")
    episodes = {output / f"{task}-episode_{index:06d}" for index in range(count)}
    if set(output.glob(f"{task}-episode_*")) - episodes:
        raise ValueError(f"Unexpected converted episodes for {task}: {output}")
    uploaded = {}

    def process_episode(episode):
        if episode not in episodes or episode in uploaded or episode.is_symlink() or not episode.is_dir():
            raise ValueError(f"Expected a converted episode directory: {episode}")
        print(f"{episode.name}: checking HumanCoin load", flush=True)
        run_logged_command([sys.executable, "-m", "humancoin_datasets.upload_data.readme_upload.check_load",
                            "--dataset", str(episode), "--mode", "sampled"],
                           report / f"{episode.name}_load.log", cwd=REPO)
        video = episode / f"videos/chunk-000/{STEREO_KEYS[0]}/episode_000000.mp4"
        print(f"{episode.name}: annotating or validating existing annotation", flush=True)
        run_logged_command([sys.executable, str(ARGUS), "--data", str(video), "--output", str(episode / ANNOTATION),
                            "--model", args.model, "--sample-fps", str(args.sample_fps), "--cap", str(args.cap),
                            "--retry-once"],
                           report / f"{episode.name}_annotate.log", cwd=REPO)
        item = plan_episode(episode, args.destination)
        uploaded[episode] = (item[2], upload_episode(item, client))

    _, failed = convert_task(raw, output, ffmpeg=shutil.which(args.ffmpeg), on_episode=process_episode)
    if failed or set(uploaded) != episodes:
        raise RuntimeError(f"{task}: verified {len(uploaded)} of {count} episodes")
    return uploaded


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


def run_batch(batch, sources, args, client):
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
        downloader = KS3Downloader(raw, args.ks3_tool, args.ks3_config, args.jobs)
        rows, receipts, failures = [], [], 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = {pool.submit(process_task, source, output, report, downloader, args, client): source
                       for source in sources}
            for future in as_completed(pending):
                source = pending[future]
                try:
                    uploaded = future.result()
                except (OSError, ValueError, RuntimeError, KeyError) as error:
                    failures += 1
                    print(f"Failed {source}: {error}", file=sys.stderr, flush=True)
                else:
                    for episode, (target, receipt) in uploaded.items():
                        rows.append((source, target))
                        receipts.append((episode, receipt))
        if failures:
            raise RuntimeError(f"{failures} of {len(sources)} tasks failed; batch CSV was not published")
        if {sample for sample, _ in receipts} != set(output.glob("task-*")):
            raise ValueError(f"Converted episodes do not match the source batch: {output}")
        publish(rows, batch, args.destination, args.output_root / "final_batch_csv", client)
        if args.delete_local:
            cleanup_batch(sources, raw, receipts)
            print(f"{batch}: removed verified local task directories", flush=True)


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
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument("--sample-fps", type=float, default=1)
    parser.add_argument("--cap", type=float, default=0, help="Argus spending limit per episode in USD; 0 disables it")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent tasks within each batch")
    parser.add_argument("--jobs", type=int, default=8, help="Concurrent KS3 download transfers per task")
    parser.add_argument("--dry-run", action="store_true", help="Preview task sources without processing them")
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
    if (args.workers < 1 or not 1 <= args.jobs <= 10000 or not math.isfinite(args.sample_fps)
            or args.sample_fps <= 0 or not math.isfinite(args.cap) or args.cap < 0
            or not args.model.startswith(("qwen", "dashscope/"))):
        parser.error("Invalid workers, jobs, Argus sampling rate, cap or model")
    try:
        args.destination = prefix(args.destination)
    except ValueError as error:
        parser.error(str(error))
    args.output_root = args.output_root.expanduser().resolve()
    args.raw_root = (args.raw_root or args.output_root / "raw").expanduser().resolve()
    args.report_root = (args.report_root or args.output_root / "pipeline").expanduser().resolve()
    if not args.dry_run and shutil.which(args.ffmpeg) is None:
        parser.error(f"FFmpeg executable not found: {args.ffmpeg}")
    if args.dry_run and args.batch_csv:
        client = None
    else:
        if args.ks3_tool is None or not args.ks3_config.expanduser().is_file():
            parser.error("Provide a KS3 tool and configuration with --ks3-tool and --ks3-config")
        args.ks3_tool = args.ks3_tool.expanduser().resolve()
        args.ks3_config = args.ks3_config.expanduser().resolve()
        client = KS3(args.ks3_tool, args.ks3_config)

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
                run_batch(batch, sources, args, client)
        except (OSError, RuntimeError, ValueError) as error:
            failed = True
            print(f"Failed {batch}: {error}", file=sys.stderr, flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
