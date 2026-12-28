"""Download, convert, validate, annotate and publish PRT batches."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
import csv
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
from humancoin_datasets.download_data.prt.run import (
    CHUNK_PATH, LEGACY_RECEIPT, RECEIPT, SOURCE, download_chunk, fetch_batch, prepare_calibrations, read_chunks,
)
from humancoin_datasets.upload_data.base.cleanup import file_sizes
from humancoin_datasets.upload_data.base.publication import (
    ANNOTATION, STEREO_KEYS, PipelineKS3 as KS3, read_metadata, repair_sample,
)
from humancoin_datasets.upload_data.jingdong.final_batches import publish
from humancoin_datasets.upload_data.ks3 import atomic_json, prefix
from humancoin_datasets.upload_data.prt.run import (
    AUDIO_PATH, DESTINATION, UPLOAD_EXCLUDE, check_resolution, plan_sample,
)
from third_party.argus.review.qwen_endpoint import settings as qwen_settings


CONVERTER = REPO / "third_party/Multi-Frequency-LeRobot/format_convert/prt/convert_prt.py"
ARGUS = REPO / "third_party/argus/review/base/run.py"
LEFT_VIDEO = f"videos/chunk-000/{STEREO_KEYS[0]}/episode_000000.mp4"


class ChunkProcessingError(RuntimeError):
    def __init__(self, stage, error):
        super().__init__(str(error))
        self.stage = stage


@contextmanager
def chunk_stage(stage, *, recover=True):
    try:
        yield
    except (RuntimeError, ValueError) as error:
        if not recover:
            raise
        raise ChunkProcessingError(stage, error) from error


def relative_chunk(source):
    return Path(source[len(SOURCE):-1])


def published_row(receipt_path, client):
    if not receipt_path.is_file() or receipt_path.is_symlink():
        return None
    record = read_metadata(receipt_path)
    receipt, destination = record["receipt"], record["receipt"]["destination_uri"]
    if AUDIO_PATH not in receipt["file_sizes"]:
        raise ValueError(f"Published dataset has no archived source audio: {destination}")
    remote = {item["uri"]: item["size"] for item in client.objects(destination)}
    if any(remote.get(destination + name) != size for name, size in receipt["file_sizes"].items()):
        raise ValueError(f"Published dataset no longer matches its receipt: {destination}")
    return record["source"], destination


def cleanup_chunk(source, raw, sample, receipt):
    directories = []
    if raw.exists():
        if raw.resolve() != raw or not raw.is_dir():
            raise ValueError(f"Unsafe cleanup directory: {raw}")
        download_path = raw / RECEIPT
        if not download_path.exists():
            download_path = raw / LEGACY_RECEIPT
        download = read_metadata(download_path)
        calibration = read_metadata(raw / "calibrations/source.json")
        local_raw = file_sizes(raw, exclude=download_path)
        local_raw.pop("calibrations/source.json")
        if (download.get("source") != source or calibration.get("source_uri") != source
                or not download.get("files") or download["files"] != local_raw):
            raise ValueError(f"Raw files differ from the download receipt: {raw}")
        directories.append(raw)
    if sample.exists():
        if sample.resolve() != sample or not sample.is_dir():
            raise ValueError(f"Unsafe cleanup directory: {sample}")
        uploaded = {name: size for name, size in file_sizes(sample).items()
                    if not any(name == item.rstrip("/") or name.startswith(item.rstrip("/") + "/")
                               for item in UPLOAD_EXCLUDE)}
        if not receipt.get("file_sizes") or uploaded != receipt["file_sizes"]:
            raise ValueError(f"Converted files differ from the upload receipt: {sample}")
        directories.append(sample)
    for directory in directories:
        shutil.rmtree(directory)


def process_chunk(source, raw_batch, output_batch, report, args, client, calibration):
    if not CHUNK_PATH.fullmatch(source):
        raise ValueError(f"Invalid PRT source: {source}")
    relative = relative_chunk(source)
    raw, sample = raw_batch / relative, output_batch / relative
    for path in (raw, sample, report / relative):
        if path.resolve() != path:
            raise ValueError(f"Unsafe PRT chunk path: {path}")
    logs = report / relative
    receipt_path = logs / "published.json"
    row = published_row(receipt_path, client)
    if row is not None:
        if row[0] != source or not row[1].startswith(args.destination):
            raise ValueError(f"Upload receipt does not match the current source or destination: {receipt_path}")
        return row
    marker = logs / "failed.json"
    if args.delete_local and (marker.exists() or marker.is_symlink()):
        failure = read_metadata(marker)
        if failure.get("source") != source:
            raise ValueError(f"Failure marker does not match the current source: {marker}")
        raise ChunkProcessingError(failure["stage"], failure["error"])
    with chunk_stage("download", recover=args.delete_local):
        download_chunk(source, raw_batch, args.ks3_tool, args.ks3_config, args.jobs, calibration,
                       keep_failed_download=not args.delete_local)
    if sample.exists():
        audio = sample / AUDIO_PATH
        if audio.is_symlink() or not audio.is_file() or audio.stat().st_size <= 0:
            raise ValueError(f"Existing conversion has no archived source audio: {sample}")
        import av

        info = read_metadata(sample / "meta/info.json")
        with av.open(str(raw / "vst_left/vst_left_video.mp4")) as container:
            stream = container.streams.video[0]
            frames = stream.frames or sum(1 for _ in container.decode(stream))
        if frames <= 0 or frames != info.get("total_frames"):
            raise ValueError(f"Existing conversion does not contain all {frames} source frames: {sample}")
    else:
        with chunk_stage("convert"):
            run_logged_command([sys.executable, str(CONVERTER), "--source", str(raw),
                                "--output-dir", str(sample), "--ffmpeg", args.ffmpeg],
                               logs / "convert.log", cwd=REPO)
    # Retain incompatible cached conversions for migration, even in delete mode.
    check_resolution(read_metadata(sample / "meta/info.json"))
    with chunk_stage("load", recover=args.delete_local):
        run_logged_command([sys.executable, "-m", "humancoin_datasets.upload_data.readme_upload.check_load",
                            "--dataset", str(sample), "--mode", "sampled"], logs / "load.log", cwd=REPO)
    annotation = sample / ANNOTATION
    if annotation.parent.is_symlink() or annotation.is_symlink():
        raise ValueError(f"Unsafe annotation path: {annotation}")
    reused_annotation = annotation.is_file()
    if not reused_annotation:
        qwen_settings(args.model)
    else:
        with chunk_stage("validate"):
            repair_sample(sample, logs, args.model)
    with chunk_stage("annotate", recover=args.delete_local):
        run_logged_command([sys.executable, str(ARGUS), "--data", str(sample / LEFT_VIDEO),
                            "--output", str(annotation), "--model", args.model,
                            "--sample-fps", str(args.sample_fps), "--cap", str(args.cap), "--retry-once"],
                           logs / "annotate.log", cwd=REPO)
    identity = relative.as_posix().replace("/", "_")
    with chunk_stage("validate"):
        if not reused_annotation:
            repair_sample(sample, logs, args.model)
        target = plan_sample(sample, identity, args.destination)
    with chunk_stage("upload", recover=args.delete_local):
        receipt = client.upload_directory(sample, target, recursive_copy=True, exclude=UPLOAD_EXCLUDE)
    atomic_json(receipt_path, {"source": source, "receipt": receipt})
    return source, target


def cleanup_failed_chunk(source, raw, sample, logs, error):
    for path in (raw, sample, logs):
        if path.resolve() != path or (path.exists() and not path.is_dir()):
            raise ValueError(f"Unsafe failed chunk path: {path}")
    marker = logs / "failed.json"
    if not marker.exists():
        details = {"source": source, "stage": error.stage, "error": str(error)[-4096:]}
        stage_log = logs / f"{error.stage}.log"
        if stage_log.is_file() and not stage_log.is_symlink():
            with stage_log.open("rb") as stream:
                stream.seek(max(0, stage_log.stat().st_size - 2048))
                details["log_tail"] = stream.read(2048).decode("utf-8", errors="replace")
        atomic_json(marker, details)
    for directory in (raw, sample):
        if directory.is_dir():
            shutil.rmtree(directory)
    for name in ("convert.log", "load.log", "annotate.log"):
        (logs / name).unlink(missing_ok=True)


def run_batch(batch, sources, args, client):
    raw, output, report = (root / batch for root in (args.raw_root, args.output_root, args.report_root))
    paths = (raw, output, report)
    if (any(path.resolve() != path for path in paths)
            or any(left.is_relative_to(right) for i, left in enumerate(paths) for j, right in enumerate(paths) if i != j)):
        raise ValueError("Raw, converted and report batch directories must be separate and free of symlinks")
    with ExitStack() as locks:
        for directory in sorted(paths):
            directory.mkdir(parents=True, exist_ok=True)
            lock_path = directory / ".prt_pipeline.lock"
            if lock_path.is_symlink():
                raise ValueError(f"Unsafe batch lock: {lock_path}")
            lock = locks.enter_context(lock_path.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        calibrations = prepare_calibrations(sources, raw, client)
        rows, failed = [], 0
        stop_scheduling = False
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            remaining = iter(sources)
            pending = {}

            def submit_next():
                source = next(remaining, None)
                if source is not None:
                    pending[pool.submit(process_chunk, source, raw, output, report, args, client,
                                        calibrations[source[len(SOURCE):].split("/", 2)[1]])] = source

            for _ in range(args.workers):
                submit_next()
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    source = pending.pop(future)
                    try:
                        rows.append(future.result())
                        if args.delete_local:
                            relative = relative_chunk(source)
                            receipt = read_metadata(report / relative / "published.json")["receipt"]
                            cleanup_chunk(source, raw / relative, output / relative, receipt)
                    except Exception as error:
                        failed += 1
                        if isinstance(error, ChunkProcessingError):
                            if args.delete_local:
                                relative = relative_chunk(source)
                                try:
                                    cleanup_failed_chunk(source, raw / relative, output / relative,
                                                         report / relative, error)
                                except (OSError, ValueError) as cleanup_error:
                                    stop_scheduling = True
                                    print(f"Failed to clean up {source}: {cleanup_error}", file=sys.stderr, flush=True)
                        else:
                            stop_scheduling = True
                        print(f"Failed {source}: {error}", file=sys.stderr, flush=True)
                if not stop_scheduling:
                    for _ in range(args.workers - len(pending)):
                        submit_next()
        if not failed and {source for source, _ in rows} != set(sources):
            raise ValueError(f"Published chunks do not match the source batch: {output}")
        if rows:
            publish(rows, batch, args.destination, args.output_root / "final_batch_csv", client)
            print(f"{batch}: published {len(rows)} of {len(sources)} chunks", flush=True)
        if failed:
            summary = f"{failed} of {len(sources)} chunks failed; see {report}"
            if stop_scheduling:
                raise RuntimeError(summary)
            print(f"Failed {batch}: {summary}; continuing to the next batch", file=sys.stderr, flush=True)
            return failed
        return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--batch-id", type=batch_name)
    mode.add_argument("--start-batch", type=int)
    parser.add_argument("--end-batch", type=int)
    parser.add_argument("--batch-csv", type=Path, help="Local source manifest for an offline --dry-run")
    parser.add_argument("--raw-root", type=Path, default=Path.home() / "data/prt")
    parser.add_argument("--output-root", type=Path, default=Path.home() / "data/prt_humancoin")
    parser.add_argument("--report-root", type=Path, help="Defaults to OUTPUT_ROOT/pipeline")
    parser.add_argument("--destination", default=DESTINATION)
    deployed_tool = Path("/opt/ks3/ks3util-2.18")
    parser.add_argument("--ks3-tool", type=Path, default=deployed_tool if deployed_tool.is_file() else shutil.which("ks3util"))
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    parser.add_argument("--ffmpeg", default="/opt/ego/bin/ffmpeg" if Path("/opt/ego/bin/ffmpeg").is_file() else "ffmpeg")
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument("--sample-fps", type=float, default=1)
    parser.add_argument("--cap", type=float, default=0)
    parser.add_argument("--workers", type=int, default=1, help="Concurrent conversions and annotations within each batch")
    parser.add_argument("--jobs", type=int, default=16, help="Concurrent KS3 file transfers for each chunk download")
    retention = parser.add_mutually_exclusive_group()
    retention.add_argument("--keep-local", dest="delete_local", action="store_false")
    retention.add_argument("--delete-local", action="store_true")
    parser.set_defaults(delete_local=False)
    parser.add_argument("--dry-run", action="store_true", help="List source chunks without processing them")
    args = parser.parse_args(argv)

    if args.batch_id and args.end_batch is None:
        batches = [args.batch_id]
    elif args.start_batch is not None and args.end_batch is not None and 1 <= args.start_batch <= args.end_batch:
        batches = [batch_name(str(index)) for index in range(args.start_batch, args.end_batch + 1)]
    else:
        parser.error("Specify --batch-id or an inclusive --start-batch/--end-batch range")
    if args.batch_csv and not (args.dry_run and args.batch_id):
        parser.error("--batch-csv requires --dry-run and --batch-id")
    if (args.workers < 1 or not 1 <= args.jobs <= 10000 or not math.isfinite(args.sample_fps)
            or args.sample_fps <= 0 or not math.isfinite(args.cap) or args.cap < 0
            or not args.model.startswith(("qwen", "dashscope/"))):
        parser.error("Invalid workers, jobs, annotation sampling rate, cap or model")
    try:
        args.destination = prefix(args.destination)
    except ValueError as error:
        parser.error(str(error))
    args.raw_root = args.raw_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    args.report_root = (args.report_root or args.output_root / "pipeline").expanduser().resolve()
    if not args.dry_run and shutil.which(args.ffmpeg) is None:
        parser.error(f"FFmpeg executable not found: {args.ffmpeg}")
    client = None
    if not args.batch_csv:
        if args.ks3_tool is None or not args.ks3_config.expanduser().is_file():
            parser.error("Provide a KS3 tool and configuration with --ks3-tool and --ks3-config")
        args.ks3_tool = args.ks3_tool.expanduser().resolve()
        args.ks3_config = args.ks3_config.expanduser().resolve()
        client = KS3(args.ks3_tool, args.ks3_config)

    failed = []
    for batch in batches:
        try:
            with TemporaryDirectory(prefix="prt-pipeline-") as temporary:
                sources = (read_chunks(args.batch_csv.expanduser()) if args.batch_csv
                           else fetch_batch(client, batch, Path(temporary) / f"{batch}.csv"))
            print(f"{batch}: {len(sources)} chunks", flush=True)
            if args.dry_run:
                for source in sources:
                    print(source, flush=True)
            elif run_batch(batch, sources, args, client):
                failed.append(batch)
        except (OSError, RuntimeError, ValueError, KeyError, csv.Error) as error:
            failed.append(batch)
            print(f"Failed {batch}: {error}", file=sys.stderr, flush=True)
            break
    if failed:
        print(f"Batches with errors: {', '.join(failed)}", file=sys.stderr, flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
