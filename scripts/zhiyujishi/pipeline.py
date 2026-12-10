"""Process Zhiyujishi batches and optionally remove verified local copies."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO))

from humancoin_datasets.common.processes import run_logged_command
from humancoin_datasets.common.zhiyujishi_crop import RESOLUTION
from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.base.run import read_batch
from humancoin_datasets.download_data.downloader import KS3Downloader, session_source
from humancoin_datasets.download_data.zhiyujishi.inventory import REQUIRED_FILES, SOURCE
from humancoin_datasets.upload_data.base.cleanup import cleanup
from humancoin_datasets.upload_data.jingdong.final_batches import publish
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix
from humancoin_datasets.upload_data.zhiyujishi.run import (
    DESTINATION, FINAL_ANNOTATION, IMUCAM_PATH, OLD_GROUP, RAW_ANNOTATION, STEREO_KEYS,
    plan as upload_plan, read_metadata, resized_group, resolution_receipt_uri,
)
from third_party.argus.review.qwen_endpoint import settings as qwen_settings


CONVERTER = REPO / "third_party/Multi-Frequency-LeRobot/format_convert/zhiyujishi/convert_zhiyujishi.py"
ARGUS = REPO / "third_party/argus/review/base/run.py"


def batch_sources(csv_path):
    recordings = [session_source(source) for source in read_batch(csv_path)]
    for source, name in recordings:
        if not source.startswith(SOURCE) or not name.isascii() or not name.isdecimal():
            raise ValueError(f"Expected a Zhiyujishi recording under {SOURCE}: {source}")
    return recordings


def load_batch_sources(csv_path, client):
    try:
        return batch_sources(csv_path)
    except FileNotFoundError:
        if client is None:
            raise

    uri = f"{SOURCE}batch_csv/{csv_path.name}"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Fetching batch CSV: {uri}", flush=True)
    with TemporaryDirectory(dir=csv_path.parent) as temporary:
        downloaded = Path(temporary) / csv_path.name
        client.copy(uri, str(downloaded))
        sizes = [item["size"] for item in client.objects(uri) if item["uri"] == uri]
        if sizes != [downloaded.stat().st_size]:
            raise ValueError(f"KS3 batch CSV size verification failed: {uri}")
        recordings = batch_sources(downloaded)
        try:
            csv_path.hardlink_to(downloaded)
        except FileExistsError:
            return batch_sources(csv_path)
    return recordings


def migrated_upload(receipt, name, client):
    old_uri = receipt["destination_uri"]
    root, group, dataset = old_uri.rstrip("/").rsplit("/", 2)
    if OLD_GROUP.fullmatch(group):
        root += "/"
        marker = resolution_receipt_uri(root, name)
        if not any(item["uri"] == marker for item in client.objects(marker)):
            raise ValueError(f"Upload still requires 1600x900 migration: {old_uri}")
        with TemporaryDirectory() as work:
            local = Path(work) / "receipt.json"
            client.copy(marker, str(local))
            migrated = read_metadata(local)
        if "upload" not in migrated:
            raise ValueError(f"1600x900 migration has not finished: {old_uri}")
        old_sizes = {path: value[0] for path, value in migrated["source_objects"].items()}
        migrated_uri = migrated["source_uri"]
        upload = migrated["upload"]
        target = upload["destination_uri"]
        destination_group = resized_group(group)
        if (not migrated_uri.startswith(root + group + "/")
                or not migrated_uri.endswith(f"-{name}/")
                or (dataset != name and migrated_uri != old_uri)
                or any(old_sizes.get(path) != size for path, size in receipt["file_sizes"].items())
                or target != root + destination_group + "/" + migrated_uri.rstrip("/").rsplit("/", 1)[1] + "/"):
            raise ValueError(f"1600x900 migration receipt does not match the previous upload: {old_uri}")
        objects = {item["uri"].removeprefix(target): [item["size"], item["etag"]]
                   for item in client.objects(target) if item["uri"].startswith(target) and not item["uri"].endswith("/")}
        if (objects != migrated["target_objects"]
                or {path: value[0] for path, value in objects.items()} != upload["file_sizes"]):
            raise ValueError(f"1600x900 publication differs from its receipt: {target}")
        return upload
    if not old_uri.endswith(f"/{name}/"):
        return receipt
    group = old_uri.removesuffix(f"{name}/")
    candidates = {}
    for item in client.objects(group):
        relative = item["uri"].removeprefix(group)
        dataset, _, path = relative.partition("/")
        renamed = dataset.startswith("l1_") and dataset.endswith(f"-{name}")
        if (renamed or dataset == name) and path and not path.endswith("/"):
            candidates.setdefault(dataset, {})[path] = item["size"]
    expected = receipt["file_sizes"]
    if IMUCAM_PATH not in expected:
        for files in candidates.values():
            files.pop(IMUCAM_PATH, None)
    legacy = candidates.pop(name, {})
    targets = [group + dataset + "/" for dataset, files in candidates.items() if files == expected]
    if not targets and expected and legacy == expected:
        return receipt
    if len(targets) != 1:
        raise ValueError(f"Expected one verified renamed upload for {old_uri}; check migrate_upload_names.py")
    return dict(receipt, destination_uri=targets[0])


def process_recording(source, name, batch, args, client, report):
    raw = args.raw_root / batch / name
    converted = args.output_root / batch / name
    for path in (raw, converted):
        if path.resolve() != path or (path.exists() and not path.is_dir()):
            raise ValueError(f"Expected a regular work directory: {path}")
    record_path = report / f"{name}.json"
    identity = dict(source=source, raw=str(raw), converted=str(converted), destination=args.destination,
                    ffmpeg=args.ffmpeg, model=args.model, sample_fps=args.sample_fps)
    if record_path.exists() or record_path.is_symlink():
        record = read_metadata(record_path)
        if record.get("identity") != identity:
            raise ValueError(f"Pipeline settings changed for {name}: {record_path}")
    else:
        if converted.exists():
            raise ValueError(f"Existing converted directory has no pipeline record: {converted}")
        record = {"identity": identity}
        atomic_json(record_path, record)
    if "upload" in record:
        receipt = migrated_upload(record["upload"], name, client)
        if receipt != record["upload"]:
            group = record["upload"]["destination_uri"].rstrip("/").rsplit("/", 2)[-2]
            if OLD_GROUP.fullmatch(group) and converted.is_dir():
                from scripts.zhiyujishi.crop_existing import migrate_local

                migrate_local(converted, args.ffmpeg)
            record["upload"] = receipt
            atomic_json(record_path, record)
        print(f"{name}: reusing verified upload", flush=True)
        return record

    stage = "download"
    print(f"{name}: download or verify local source", flush=True)
    try:
        KS3Downloader(raw.parent, args.ks3_tool, args.ks3_config, args.jobs).download(source)
        for required in REQUIRED_FILES:
            path = raw / required
            if path.is_symlink() or not path.is_file() or path.stat().st_size <= 0:
                raise ValueError(f"Missing or invalid source file: {path}")

        stage = "convert"
        if not (converted / "meta/info.json").is_file():
            run_logged_command([sys.executable, str(CONVERTER), "--source", str(raw), "--output-dir",
                                str(converted), "--ffmpeg", args.ffmpeg], report / f"{name}_convert.log", cwd=REPO)
        evidence = read_metadata(converted / RAW_ANNOTATION)
        source_annotation = raw / "annotation.json"
        if evidence.get("source") != dict(file=str(source_annotation),
                                          sha256=sha256(source_annotation.read_bytes()).hexdigest()):
            raise ValueError(f"Converted supplier annotation does not match the download: {converted}")

        stage = "load"
        info = read_metadata(converted / "meta/info.json")
        if any(info["features"][key]["shape"] != [RESOLUTION[1], RESOLUTION[0], 3] for key in STEREO_KEYS):
            from scripts.zhiyujishi.crop_existing import migrate_local

            if migrate_local(converted, args.ffmpeg):
                record["load_checked"] = True
                atomic_json(record_path, record)
        if not record.get("load_checked"):
            run_logged_command([sys.executable, "-m", "humancoin_datasets.upload_data.readme_upload.check_load",
                                "--dataset", str(converted), "--mode", "sampled"],
                               report / f"{name}_load.log", cwd=REPO)
            record["load_checked"] = True
            atomic_json(record_path, record)

        stage = "annotate"
        annotation = converted / FINAL_ANNOTATION
        if annotation.parent.is_symlink() or annotation.is_symlink():
            raise ValueError(f"Annotation must not be a symlink: {annotation}")
        annotation_digest = record.get("annotation_sha256")
        if not annotation.is_file() or annotation_digest is None:
            attempts = record.get("annotation_attempts", 0)
            if not annotation.is_file():
                if attempts and not args.retry_annotation:
                    raise ValueError("Prior Argus attempt has no final output; inspect the log before using --retry-annotation")
                qwen_settings(args.model)
                attempts += 1
                record["annotation_attempts"] = attempts
                atomic_json(record_path, record)
                log_suffix = str(attempts)
            else:
                # The adapter validates and syncs an existing result without another model call.
                log_suffix = "verify"
            video = converted / f"videos/chunk-000/{STEREO_KEYS[0]}/episode_000000.mp4"
            run_logged_command([sys.executable, str(ARGUS), "--data", str(video), "--output", str(annotation),
                                "--model", args.model, "--sample-fps", str(args.sample_fps), "--cap", "0", "--retry-once"],
                               report / f"{name}_annotate_{log_suffix}.log", cwd=REPO)
            record["annotation_sha256"] = sha256(annotation.read_bytes()).hexdigest()
            atomic_json(record_path, record)
        elif sha256(annotation.read_bytes()).hexdigest() != annotation_digest:
            raise ValueError(f"Verified Argus result changed: {annotation}")

        stage = "upload"
        (_, target, _, _), = upload_plan(converted, args.destination)
        record["upload"] = client.upload_directory(converted, target, recursive_copy=True)
        record.pop("failure", None)
        atomic_json(record_path, record)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        record.pop("upload", None)
        record["failure"] = dict(stage=stage, error=str(error))
        atomic_json(record_path, record)
        raise RuntimeError(f"{stage}: {error}") from error
    return record


def run_batch(batch, recordings, args, client):
    report = args.report_root / batch
    output_batch = args.output_root / batch
    lock_path = output_batch / ".zhiyujishi.lock"
    if report.resolve() != report or output_batch.resolve() != output_batch or lock_path.is_symlink():
        raise ValueError(f"Unsafe batch directory: {batch}")
    output_batch.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = dict(destination=args.destination, sources=sorted(source for source, _ in recordings))
        batch_record = report / "batch.json"
        if batch_record.exists() or batch_record.is_symlink():
            if read_metadata(batch_record) != identity:
                raise ValueError(f"Batch sources or destination changed: {batch_record}")
        else:
            atomic_json(batch_record, identity)

        records, failures = [], []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = {pool.submit(process_recording, source, name, batch, args, client, report): (source, name)
                       for source, name in recordings}
            for future in as_completed(pending):
                source, name = pending[future]
                try:
                    records.append(future.result())
                except (OSError, RuntimeError, ValueError, KeyError) as error:
                    failures.append(dict(source=source, error=str(error)))
                    print(f"Failed {name}: {error}", file=sys.stderr, flush=True)

        rows = [(record["identity"]["source"], record["upload"]["destination_uri"]) for record in records]
        final_csv = None
        if rows:
            try:
                final_csv = publish(rows, batch, args.destination, args.report_root / "final_batch_csv", client)
            except (OSError, RuntimeError, ValueError) as error:
                failures.append(dict(stage="final_batch_csv", error=str(error)))
                print(f"Failed final CSV: {error}", file=sys.stderr, flush=True)

        if final_csv and args.delete_local:
            for record in records:
                local = record["identity"]
                try:
                    cleanup(Path(local["raw"]), Path(local["converted"]), local["source"], record["upload"], client)
                except (OSError, RuntimeError, ValueError, KeyError) as error:
                    failures.append(dict(source=local["source"], stage="cleanup", error=str(error)))
                    print(f"Failed cleanup for {local['source']}: {error}", file=sys.stderr, flush=True)
        atomic_json(report / "summary.json", dict(batch=batch, total=len(recordings), uploaded=len(rows),
                                                 final_batch_csv=final_csv, failed=failures))
    return not failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", type=batch_name)
    parser.add_argument("--start-batch", type=int)
    parser.add_argument("--end-batch", type=int)
    parser.add_argument("--batch-csv", type=Path, help="Local CSV for a single batch")
    parser.add_argument("--csv-root", type=Path, default=Path.home() / "data/zhiyujishi/batches",
                        help="Cache for batch CSVs downloaded from KS3 during real runs")
    parser.add_argument("--raw-root", type=Path, default=Path.home() / "data/zhiyujishi")
    parser.add_argument("--output-root", type=Path, default=Path.home() / "data/zhiyujishi_humancoin")
    parser.add_argument("--report-root", type=Path, default=Path.home() / "data/zhiyujishi_pipeline")
    parser.add_argument("--destination", default=os.environ.get("ZHIYUJISHI_KS3_DESTINATION") or DESTINATION,
                        help="KS3 publication root; defaults to the zhiyujishi_humancoin prefix")
    parser.add_argument("--ks3-tool", type=Path, default=Path("/opt/ks3/ks3util-2.18"))
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument("--sample-fps", type=float, default=1)
    parser.add_argument("--workers", type=int, default=1, help="Recordings processed concurrently within a batch")
    parser.add_argument("--jobs", type=int, default=8, help="Concurrent KS3 downloads per recording")
    parser.add_argument("--retry-annotation", action="store_true", help="Retry an Argus attempt with no final output")
    parser.add_argument("--dry-run", action="store_true", help="Preview local CSV entries without processing them")
    retention = parser.add_mutually_exclusive_group()
    retention.add_argument("--keep-local", dest="delete_local", action="store_false")
    retention.add_argument("--delete-local", action="store_true", help="Delete local data after both KS3 checks pass")
    parser.set_defaults(delete_local=False)
    args = parser.parse_args(argv)

    if args.start_batch is not None or args.end_batch is not None:
        if (args.batch_id or args.batch_csv or args.start_batch is None or args.end_batch is None
                or not 1 <= args.start_batch <= args.end_batch):
            parser.error("Use an inclusive positive --start-batch/--end-batch range by itself")
        batches = [batch_name(str(number)) for number in range(args.start_batch, args.end_batch + 1)]
    elif args.batch_id:
        batches = [args.batch_id]
    elif args.batch_csv:
        try:
            batches = [batch_name(args.batch_csv.stem)]
        except argparse.ArgumentTypeError:
            parser.error("Provide --batch-id when the CSV filename does not contain a batch ID")
    else:
        parser.error("Specify --batch-id, --batch-csv, or a batch range")
    if (not args.model.startswith(("qwen", "dashscope/")) or not math.isfinite(args.sample_fps)
            or args.sample_fps <= 0 or args.workers < 1 or not 1 <= args.jobs <= 10000):
        parser.error("Expected a Qwen model, positive sample FPS and --workers, and --jobs between 1 and 10000")
    try:
        args.destination = prefix(args.destination)
    except ValueError as error:
        parser.error(str(error))
    for key in ("raw_root", "output_root", "report_root"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    roots = (args.raw_root, args.output_root, args.report_root)
    if any(left.is_relative_to(right) for i, left in enumerate(roots) for j, right in enumerate(roots) if i != j):
        parser.error("Raw, converted and report roots must be separate")

    client = None if args.dry_run else KS3(args.ks3_tool.expanduser(), args.ks3_config.expanduser())
    failed = False
    for batch in batches:
        csv_path = (args.batch_csv or args.csv_root / f"{batch}.csv").expanduser()
        try:
            recordings = load_batch_sources(csv_path, None if args.batch_csv else client)
            print(f"{batch}: {len(recordings)} recordings from {csv_path}", flush=True)
            if args.dry_run:
                for source, name in recordings:
                    print(f"{source} -> {args.destination}l1_<area>_<common_task_name>_<width>x<height>_<fps>fps_<views>views/l1_<area>_<task_name>-{name}/")
            elif not run_batch(batch, recordings, args, client):
                failed = True
        except (OSError, RuntimeError, ValueError) as error:
            failed = True
            print(f"Failed {batch}: {error}", file=sys.stderr, flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
