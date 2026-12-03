"""Process a Tashizhineng KS3 batch and optionally remove verified local copies."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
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

from humancoin_datasets.common.processes import run_logged_command
from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.base.run import read_batch
from humancoin_datasets.download_data.downloader import KS3Downloader, RECEIPT
from humancoin_datasets.download_data.tashizhineng.inventory import SOURCE
from humancoin_datasets.upload_data.jingdong.final_batches import publish
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix
from humancoin_datasets.upload_data.tashizhineng.run import chest_video_keys, plan as upload_plan

DESTINATION = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/tashizhineng/tashizhineng_humancoin/"


def batch_sources(args, client):
    if args.batch_csv:
        paths = read_batch(args.batch_csv.expanduser())
    else:
        uri = f"{args.source}batch_csv/{args.batch_id}.csv"
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / f"{args.batch_id}.csv"
            client.copy(uri, path)
            sizes = [item["size"] for item in client.objects(uri) if item["uri"] == uri]
            if sizes != [path.stat().st_size]:
                raise ValueError(f"KS3 batch CSV size verification failed: {uri}")
            paths = read_batch(path)
    for source in paths:
        if not re.fullmatch(r"worldcode_[A-Za-z0-9_.-]+/", source.removeprefix(args.source)):
            raise ValueError(f"Expected a worldcode_ sample directly under {args.source}: {source}")
    return paths


def file_sizes(directory, exclude=None):
    files = {}
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Refusing to clean up a directory with a symlink: {path}")
        if path.is_file() and path != exclude:
            files[path.relative_to(directory).as_posix()] = path.stat().st_size
    return files


def cleanup(raw, converted, source, receipt, client):
    for directory in (raw, converted):
        if directory.resolve() != directory or (directory.exists() and not directory.is_dir()):
            raise ValueError(f"Unsafe cleanup directory: {directory}")
    if not raw.exists() and not converted.exists():
        return
    destination = receipt["destination_uri"]
    expected = receipt["file_sizes"]
    if not expected:
        raise ValueError("Cleanup requires a verified upload receipt")
    remote = {item["uri"]: item["size"] for item in client.objects(destination)}
    if any(remote.get(destination + name) != size for name, size in expected.items()):
        raise ValueError(f"Upload no longer matches its receipt: {destination}")
    if converted.exists() and file_sizes(converted) != expected:
        raise ValueError(f"Converted files changed since upload: {converted}")
    if raw.exists():
        path = raw / RECEIPT
        if path.is_symlink():
            raise ValueError(f"Download receipt must not be a symlink: {path}")
        download = json.loads(path.read_text(encoding="utf-8"))
        if download["source"] != source or file_sizes(raw, exclude=path) != download["files"]:
            raise ValueError(f"Raw files changed since download: {raw}")
    for directory in (raw, converted):
        if directory.exists():
            shutil.rmtree(directory)


def process_sample(source, args, client, report):
    print(f"Processing {source}", flush=True)
    name = source.rstrip("/").rsplit("/", 1)[-1]
    raw = args.raw_root / args.batch_id / name
    converted = args.output_root / args.batch_id / name
    for path in (raw, converted):
        if path.resolve() != path or (path.exists() and not path.is_dir()):
            raise ValueError(f"Expected a regular work directory: {path}")
    record_path = report / f"{name}.json"
    if record_path.is_symlink():
        raise ValueError(f"Pipeline record must not be a symlink: {record_path}")
    identity = dict(source=source, raw=str(raw), converted=str(converted), destination=args.destination,
                    model=args.model, sample_fps=args.sample_fps, translation_unit=args.translation_unit)
    if record_path.exists():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record.get("identity") != identity:
            raise ValueError(f"Pipeline settings changed for {name}; use a new report root")
    else:
        if converted.exists():
            raise ValueError(f"Existing converted directory has no pipeline record: {converted}")
        record = {"identity": identity}
        atomic_json(record_path, record)

    if "upload" not in record:
        KS3Downloader(raw.parent, args.ks3_tool, args.ks3_config, args.jobs).download(source)
        metadata = converted / "meta/info.json"
        if not metadata.is_file():
            run_logged_command([args.python, str(REPO / "third_party/Multi-Frequency-LeRobot/format_convert/"
                                 "tashizhineng/convert_tashizhineng.py"), "--source", str(raw),
                                "--output-dir", str(converted), "--ffmpeg", args.ffmpeg,
                                "--translation-unit", args.translation_unit], report / f"{name}_convert.log", cwd=REPO)
        left_camera, _ = chest_video_keys(json.loads(metadata.read_text(encoding="utf-8")))
        run_logged_command([args.python, str(REPO / "third_party/argus/review/base/run.py"),
                            "--data", str(converted / f"videos/chunk-000/{left_camera}/episode_000000.mp4"),
                            "--output", str(converted / "annotation/episode_000000_structured.json"),
                            "--model", args.model, "--sample-fps", str(args.sample_fps), "--cap", "0"],
                           report / f"{name}_annotate.log", cwd=REPO)
        _, destination, _, _ = upload_plan(converted, args.destination)[0]
        run_logged_command([args.python, "-m", "humancoin_datasets.upload_data.readme_upload.check_load",
                            "--dataset", str(converted), "--mode", "sampled"], report / f"{name}_load.log", cwd=REPO)
        record["upload"] = client.upload_directory(converted, destination, recursive_copy=True)
        atomic_json(record_path, record)
    return record


def run_batch(args, client):
    sources = batch_sources(args, client)
    if args.dry_run:
        for source in sources:
            sample = source.rstrip("/").rsplit("/", 1)[-1]
            print(f"{source} -> {args.destination}l1_<area>_<common_task_name>_<width>x<height>_<fps>fps_<views>views/{sample}/")
        return 0

    report = args.report_root / args.batch_id
    if report.resolve() != report or (report / ".lock").is_symlink():
        raise ValueError(f"Unsafe pipeline report directory: {report}")
    report.mkdir(parents=True, exist_ok=True)
    with (report / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records, failed = [], []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process_sample, source, args, client, report): source for source in sources}
            for future in as_completed(futures):
                source = futures[future]
                try:
                    records.append(future.result())
                except (OSError, RuntimeError, ValueError, KeyError) as error:
                    failed.append(dict(source=source, error=str(error)))
                    print(f"Failed {source}: {error}", file=sys.stderr, flush=True)
        rows = [(record["identity"]["source"], record["upload"]["destination_uri"]) for record in records]
        if rows:
            try:
                publish(rows, args.batch_id, args.destination, args.report_root / "final_batch_csv", client)
            except (OSError, RuntimeError, ValueError) as error:
                failed.append(dict(stage="final_batch_csv", error=str(error)))
                print(f"Failed to publish final batch CSV: {error}", file=sys.stderr, flush=True)
            else:
                if args.delete_local:
                    for record in records:
                        identity = record["identity"]
                        try:
                            cleanup(Path(identity["raw"]), Path(identity["converted"]),
                                    identity["source"], record["upload"], client)
                        except (OSError, RuntimeError, ValueError, KeyError) as error:
                            failed.append(dict(source=identity["source"], stage="cleanup", error=str(error)))
                            print(f"Cleanup failed for {identity['source']}: {error}", file=sys.stderr, flush=True)
        atomic_json(report / "summary.json", dict(batch=args.batch_id, uploaded=len(rows), failed=failed))
    return int(bool(failed))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", type=batch_name)
    parser.add_argument("--start-batch", type=int, help="First batch in an inclusive range")
    parser.add_argument("--end-batch", type=int, help="Last batch in an inclusive range")
    parser.add_argument("--batch-csv", type=Path, help="Use a local CSV instead of downloading the batch CSV")
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--destination", default=os.environ.get("TASHIZHINENG_KS3_DESTINATION") or DESTINATION,
                        help="KS3 publish root; defaults to the tashizhineng_humancoin prefix")
    parser.add_argument("--raw-root", type=Path, default=Path.home() / "data/tashizhineng")
    parser.add_argument("--output-root", type=Path, default=Path.home() / "data/tashizhineng_humancoin")
    parser.add_argument("--report-root", type=Path, default=Path.home() / "data/tashizhineng_pipeline")
    parser.add_argument("--ks3-tool", type=Path, default=Path("/opt/ks3/ks3util-2.18"))
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--translation-unit", choices=("m", "mm"), default="m")
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument("--sample-fps", type=float, default=1)
    parser.add_argument("--jobs", type=int, default=64, help="KS3 download jobs per sample")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent samples per batch")
    parser.add_argument("--dry-run", action="store_true", help="Read the batch CSV and print sources without processing")
    retention = parser.add_mutually_exclusive_group()
    retention.add_argument("--delete-local", action="store_true", help="Delete sample directories after verified upload")
    retention.add_argument("--keep-local", dest="delete_local", action="store_false", help="Keep sample directories (default)")
    parser.set_defaults(delete_local=False)
    args = parser.parse_args(argv)
    if args.start_batch is None and args.end_batch is None:
        if args.batch_id is None:
            parser.error("Specify --batch-id or both --start-batch and --end-batch")
        batches = [args.batch_id]
    else:
        if args.batch_id is not None or args.start_batch is None or args.end_batch is None:
            parser.error("Use --start-batch and --end-batch together without --batch-id")
        if not 1 <= args.start_batch <= args.end_batch:
            parser.error("Require 1 <= start-batch <= end-batch")
        batches = [batch_name(str(number)) for number in range(args.start_batch, args.end_batch + 1)]
    if args.batch_csv and len(batches) != 1:
        parser.error("A local --batch-csv can only be used for one batch")
    if not args.destination:
        parser.error("Set --destination or TASHIZHINENG_KS3_DESTINATION")
    if not 1 <= args.jobs <= 10000 or args.workers < 1 or not math.isfinite(args.sample_fps) or args.sample_fps <= 0:
        parser.error("jobs must be in [1, 10000]; workers and sample-fps must be positive")
    for key in ("raw_root", "output_root", "report_root", "ks3_tool", "ks3_config"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    roots = (args.raw_root, args.output_root, args.report_root)
    if any(left.is_relative_to(right) for i, left in enumerate(roots) for j, right in enumerate(roots) if i != j):
        parser.error("Raw, converted and report roots must be separate")
    try:
        args.source, args.destination = prefix(args.source), prefix(args.destination)
    except ValueError as error:
        parser.error(str(error))
    client = KS3(args.ks3_tool, args.ks3_config)

    failed = []
    for args.batch_id in batches:
        print(f"=== {args.batch_id} ===", flush=True)
        try:
            status = run_batch(args, client)
        except (OSError, RuntimeError, ValueError) as error:
            print(f"Failed {args.batch_id}: {error}", file=sys.stderr, flush=True)
            status = 1
        if status:
            failed.append(args.batch_id)
    print(f"Batches with errors: {failed}", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
