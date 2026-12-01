"""Process a Maiqingzhineng batch with per-session stage records and upload gating.

A batch CSV lists session directories. Each session contains one or more
``stereo_1920x1200-*`` clips. Stages run in order for a session, and clips
inside that session stay sequential:

download, convert, load, quality, annotate, upload.

``quality`` is recorded as not configured. Upload groups each clip by the
annotated area and common task, then removes the local session only after
every clip upload has been size-checked.
"""

import argparse
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.base.run import read_batch
from humancoin_datasets.download_data.maiqingzhineng.inventory import SESSION_NAME
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix
from humancoin_datasets.upload_data.maiqingzhineng.run import CLIP_NAME, plan as upload_plan

STAGES = ("download", "convert", "load", "quality", "annotate", "upload")
LEFT_VIDEO = Path("videos/chunk-000/observation.images.head_left_rectified/episode_000000.mp4")
ANNOTATION = Path("annotation/episode_000000_structured.json")


def now():
    return datetime.now(timezone.utc).isoformat()


def command(arguments, stream=None):
    subprocess.run([str(value) for value in arguments], cwd=REPO, check=True,
                   stdout=stream, stderr=subprocess.STDOUT if stream else None)


@contextmanager
def batch_lock(path):
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def session_name(uri):
    name = uri.rstrip("/").rsplit("/", 1)[-1]
    if not SESSION_NAME.fullmatch(name):
        raise ValueError(f"Expected a Maiqingzhineng session directory: {uri}")
    return name


def session_clips(raw):
    if not raw.is_dir():
        raise ValueError(f"Downloaded session does not exist: {raw}")
    clips = sorted(path for path in raw.iterdir()
                   if path.is_dir() and not path.is_symlink() and CLIP_NAME.fullmatch(path.name))
    if not clips:
        raise ValueError(f"Downloaded session contains no stereo clips: {raw}")
    return clips


def clip_dataset(converted_session, clip):
    return converted_session / clip.name


def stage_complete(stage, raw, converted_session, clips):
    if stage == "download":
        return (raw / ".ks3_download.json").is_file()
    if stage == "convert":
        return all((clip_dataset(converted_session, clip) / "meta/info.json").is_file() for clip in clips)
    if stage == "annotate":
        return all((clip_dataset(converted_session, clip) / ANNOTATION).is_file() for clip in clips)
    return False


def cleanup_session(raw, converted_session, args, record, record_path):
    """Remove only this session's raw and converted directories after verified upload."""
    if record["stages"]["upload"].get("status") != "done":
        raise ValueError("Cleanup requires a verified upload")
    targets = ((raw, args.raw_root / args.batch_id),
               (converted_session, args.output_root / args.batch_id))
    for path, batch in targets:
        if path.is_symlink() or path.resolve().parent != batch.resolve():
            raise ValueError(f"Unsafe session cleanup path: {path}")
        if path.name != record["session"]:
            raise ValueError(f"Cleanup session mismatch: {path}")
    record["cleanup"] = dict(status="running", started_at=now())
    atomic_json(record_path, record)
    for path, _ in targets:
        if path.exists():
            shutil.rmtree(path)
    record["cleanup"].update(status="done", finished_at=now())
    atomic_json(record_path, record)


def run_logged_stage(stage, args, raw, converted_session, clips, stream):
    from humancoin_datasets.upload_data.readme_upload.check_load import validate_dataset_load

    if stage == "convert":
        for clip in clips:
            target = clip_dataset(converted_session, clip)
            if (target / "meta/info.json").is_file():
                print(f"REUSE {clip.name}: convert", file=stream, flush=True)
                continue
            print(f"{clip.name}: convert", file=stream, flush=True)
            command([args.python, REPO / "third_party/Multi-Frequency-LeRobot/format_convert/maiqingzhineng/convert_maiqingzhineng.py",
                     "--source", clip, "--output-dir", target, "--ffprobe", args.ffprobe], stream)
        return None
    if stage == "load":
        for clip in clips:
            target = clip_dataset(converted_session, clip)
            print(f"{clip.name}: load", file=stream, flush=True)
            validate_dataset_load(target, "HumanCOIN/" + clip.name,
                                  json.loads((target / "meta/info.json").read_text(encoding="utf-8")))
        return None
    if stage == "annotate":
        for clip in clips:
            target = clip_dataset(converted_session, clip)
            annotation = target / ANNOTATION
            if annotation.is_file():
                print(f"REUSE {clip.name}: annotate", file=stream, flush=True)
                continue
            print(f"{clip.name}: annotate", file=stream, flush=True)
            command([args.python, REPO / "third_party/argus/review/base/run.py",
                     "--data", target / LEFT_VIDEO, "--output", annotation,
                     "--model", args.model, "--sample-fps", args.sample_fps, "--cap", "0"], stream)
        return None
    raise ValueError(f"No logged command for {stage}")


def process_session(uri, args, client, report):
    from humancoin_datasets.download_data.downloader import KS3Downloader

    name = session_name(uri)
    raw = args.raw_root / args.batch_id / name
    converted_session = args.output_root / args.batch_id / name
    record_path = report / (name + ".json")
    identity = dict(source=uri, raw=str(raw), output=str(converted_session),
                    destination=args.destination, model=args.model, sample_fps=args.sample_fps)
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else dict(
        session=name, identity=identity, identity_hash=identity_hash,
        stages={stage: {"status": "pending"} for stage in STAGES})
    if record.get("identity_hash") != identity_hash:
        previous_identity = dict(record.get("identity", {}))
        previous_identity["destination"] = identity["destination"]
        if previous_identity != identity:
            raise ValueError(f"Existing pipeline record has different settings: {record_path}")
        record.update(identity=identity, identity_hash=identity_hash, status="pending")
        record["stages"]["upload"] = dict(status="pending", reason="destination_changed")
        atomic_json(record_path, record)
    if record["stages"]["upload"].get("status") == "done":
        if args.delete_local:
            cleanup_session(raw, converted_session, args, record, record_path)
        record["status"] = "done"
        atomic_json(record_path, record)
        print(f"REUSE {name}: already uploaded", flush=True)
        return record
    downloader = KS3Downloader(raw.parent, args.ks3_tool, args.ks3_config, args.jobs)
    record["status"] = "running"
    for stage in STAGES:
        previous = record["stages"][stage]
        if stage == "quality":
            record["stages"][stage] = dict(status="not_configured")
            atomic_json(record_path, record)
            continue
        clips = [] if stage == "download" else session_clips(raw)
        if stage_complete(stage, raw, converted_session, clips):
            record["stages"][stage] = dict(
                previous, status="done", reused=True, completion_basis="existing_artifact",
                clips=[clip.name for clip in clips])
            atomic_json(record_path, record)
            print(f"REUSE {name}: {stage}", flush=True)
            continue
        record["stages"][stage] = dict(status="running", started_at=now(),
                                      attempts=previous.get("attempts", 0) + 1,
                                      clips=[clip.name for clip in clips])
        atomic_json(record_path, record)
        print(f"{name}: {stage}", flush=True)
        log = report / (name + "_" + stage + ".log")
        try:
            if stage == "download":
                downloader.download(uri)
            elif stage == "upload":
                uploaded = []
                for clip in clips:
                    target = clip_dataset(converted_session, clip)
                    destination = upload_plan(target, args.destination)[0]["destination"]
                    uploaded.append(client.upload_directory(
                        target, destination, recursive_copy=True, exclude=("annotation/argus",)))
                record["stages"][stage]["result"] = uploaded
            else:
                with log.open("a", encoding="utf-8") as stream:
                    run_logged_stage(stage, args, raw, converted_session, clips, stream)
            record["stages"][stage].update(status="done", finished_at=now())
        except Exception as error:
            record["stages"][stage].update(status="failed", finished_at=now(),
                                          error=str(error), log=str(log) if log.exists() else None)
            record["status"] = "failed"
            atomic_json(record_path, record)
            print(f"FAILED {name}: {stage}: {error}", flush=True)
            return record
        atomic_json(record_path, record)
    record.update(status="done", finished_at=now())
    atomic_json(record_path, record)
    if args.delete_local:
        cleanup_session(raw, converted_session, args, record, record_path)
    return record


def default_tool():
    server = Path("/opt/ks3/ks3util-2.18")
    return server if server.is_file() else Path.home() / "Documents/ks3_internal/ks3util-2.18"


def default_config():
    server = Path("/opt/ks3/ks3util-config-team")
    return server if server.is_file() else Path.home() / "Documents/ks3_internal/ks3util-config-pwm"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True, type=batch_name)
    parser.add_argument("--source", default="ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/maiqingzhineng/")
    parser.add_argument("--destination",
                        default="ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/maiqingzhineng/maiqingzhineng_humancoin/")
    parser.add_argument("--raw-root", type=Path, default=Path.home() / "data/maiqingzhineng")
    parser.add_argument("--output-root", type=Path, default=Path.home() / "data/maiqingzhineng_humancoin")
    parser.add_argument("--report-root", type=Path, default=Path.home() / "data/maiqingzhineng_pipeline")
    parser.add_argument("--ks3-tool", type=Path, default=default_tool())
    parser.add_argument("--ks3-config", type=Path, default=default_config())
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument("--sample-fps", type=float, default=1)
    parser.add_argument("--jobs", type=int, default=64)
    parser.add_argument("--workers", type=int, default=1,
                        help="Concurrent sessions; clips and stages within a session remain sequential")
    cleanup = parser.add_mutually_exclusive_group()
    cleanup.add_argument("--delete-local", dest="delete_local", action="store_true",
                         help="Delete local session data after verified upload (default)")
    cleanup.add_argument("--keep-local", dest="delete_local", action="store_false",
                         help="Keep local session data after upload")
    parser.set_defaults(delete_local=True)
    parser.add_argument("--prepare-batches", action="store_true",
                        help="Generate and upload missing batch inventories before processing")
    args = parser.parse_args(argv)
    if args.jobs < 1 or args.workers < 1 or not math.isfinite(args.sample_fps) or args.sample_fps <= 0:
        parser.error("jobs, workers and sample-fps must be positive")
    for name in ("raw_root", "output_root", "report_root", "ks3_tool", "ks3_config"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.source, args.destination = prefix(args.source), prefix(args.destination)
    report = args.report_root / args.batch_id
    with batch_lock(report / ".lock"):
        client = KS3(args.ks3_tool, args.ks3_config)
        if args.prepare_batches:
            batches = args.raw_root / "batches"
            if not (batches / "inventory.json").exists():
                command([args.python, "-m", "humancoin_datasets.download_data.maiqingzhineng.inventory",
                         "--source", args.source, "--ks3-tool", args.ks3_tool, "--ks3-config", args.ks3_config,
                         "--output-dir", batches])
            command([args.python, "-m", "humancoin_datasets.upload_data.base.upload_batches",
                     "--csv-dir", batches, "--destination", args.source,
                     "--ks3-tool", args.ks3_tool, "--ks3-config", args.ks3_config])
        with tempfile.TemporaryDirectory(dir=report) as temporary:
            csv = Path(temporary) / (args.batch_id + ".csv")
            uri = args.source + "batch_csv/" + csv.name
            client.copy(uri, str(csv))
            matches = [item for item in client.objects(uri) if item["uri"] == uri]
            if len(matches) != 1 or matches[0]["size"] != csv.stat().st_size:
                raise ValueError("Batch CSV size verification failed")
            paths = read_batch(csv)
            csv.replace(report / csv.name)
        results = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process_session, uri, args, client, report): uri for uri in paths}
            for future in as_completed(futures):
                uri = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    label = uri.rstrip("/").rsplit("/", 1)[-1]
                    if not SESSION_NAME.fullmatch(label):
                        label = hashlib.sha256(uri.encode()).hexdigest()[:16]
                    result = dict(session=label, status="failed", error=str(error))
                    atomic_json(report / (label + "_error.json"), result)
                results.append(result)
                atomic_json(report / "summary.json", dict(
                    batch=args.batch_id, total=len(paths), processed=len(results),
                    done=sum(result.get("status") == "done" for result in results), results=results))
        return int(any(result.get("status") != "done" for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
