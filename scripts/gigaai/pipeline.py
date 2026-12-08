"""Process a GigaAI batch with per-clip stage records and upload gating.

A batch CSV lists ``{recording}_{window}.mcap`` files. Each clip is stored as
one mcap under the batch directory. Stages run in order for one clip:

download, convert, load, quality, annotate, upload.

``quality`` is recorded as not configured. Convert undistorts both head cameras
and blurs faces while encoding the rectified ``episode_000000.mp4`` files, so
the dataset never keeps a clear copy. A fixed border polygon covers the
operator's partial face on every frame, and YOLO only adds faces outside that
polygon. Annotation samples the left rectified video at one frame per second.
Upload groups the clip by area, common task, resolution, the top-level integer
fps and view count, then removes that clip's local mcap and converted directory
only after its upload has been size-checked. When the batch finishes, successful
clips are written to ``final_batch_csv/batch_XXXXXXX.csv`` and uploaded under
the destination root.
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
from humancoin_datasets.download_data.gigaai.download import download_clip, read_clip_batch
from humancoin_datasets.download_data.gigaai.inventory import (
    DESTINATION, SOURCE, local_directory_name)
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix
from humancoin_datasets.upload_data.gigaai.final_batches import from_records, publish
from humancoin_datasets.upload_data.gigaai.run import UPLOAD_EXCLUDE, plan as upload_plan
from humancoin_datasets.annotation_tasks import sync_task

STAGES = ("download", "convert", "load", "quality", "annotate", "upload")
LEFT_VIDEO = Path("videos/chunk-000/observation.images.head_left_rectified/episode_000000.mp4")
ANNOTATION = Path("annotation/episode_000000_structured.json")
PRIVACY_MASK = Path("calibrations/privacy_mask.json")


def now():
    return datetime.now(timezone.utc).isoformat()


def command(arguments, stream=None, env=None):
    subprocess.run([str(value) for value in arguments], cwd=REPO, check=True,
                   stdout=stream, stderr=subprocess.STDOUT if stream else None, env=env)


@contextmanager
def batch_lock(path):
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def clip_identity(uri):
    name = local_directory_name(uri)
    if name is None:
        raise ValueError(f"Expected a GigaAI clip: {uri}")
    return name


def stage_complete(stage, raw, converted):
    if stage == "download":
        return raw.is_file() and not raw.is_symlink() and raw.stat().st_size > 0
    if stage == "convert":
        return (converted / "meta/info.json").is_file() and (converted / PRIVACY_MASK).is_file()
    if stage == "annotate":
        return (converted / ANNOTATION).is_file()
    return False


def cleanup_clip(raw, converted, args, record, record_path):
    """Remove only this clip's mcap and converted directory after verified upload."""
    if record["stages"]["upload"].get("status") != "done":
        raise ValueError("Cleanup requires a verified upload")
    raw_batch = args.raw_root / args.batch_id
    converted_batch = args.output_root / args.batch_id
    if raw.is_symlink() or raw.resolve().parent != raw_batch.resolve():
        raise ValueError(f"Unsafe clip cleanup path: {raw}")
    if raw.name != record["local_name"] + ".mcap":
        raise ValueError(f"Cleanup clip mismatch: {raw}")
    if converted.is_symlink() or converted.resolve().parent != converted_batch.resolve():
        raise ValueError(f"Unsafe clip cleanup path: {converted}")
    if converted.name != record["local_name"]:
        raise ValueError(f"Cleanup clip mismatch: {converted}")
    record["cleanup"] = dict(status="running", started_at=now())
    atomic_json(record_path, record)
    if raw.exists():
        raw.unlink()
    if converted.exists():
        shutil.rmtree(converted)
    record["cleanup"].update(status="done", finished_at=now())
    atomic_json(record_path, record)


def blur_clip(converted, args):
    """Blur an already-converted clip that was written before privacy entered convert."""
    from humancoin_datasets.video_privacy_blur.batch import sha256, write_json
    from humancoin_datasets.video_privacy_blur.gigaai_mask import MASK_PARAMETERS, mask_clip
    config = dict(MASK_PARAMETERS, face_weights=str(args.face_weights),
                  weights_sha256=sha256(args.face_weights), device=args.blur_device,
                  threads=args.blur_threads, ffmpeg=args.ffmpeg, ffprobe=args.ffprobe,
                  regions={})
    videos = mask_clip(converted, args.blur_state, config)
    write_json(converted / PRIVACY_MASK, dict(
        status="complete", source="post_convert", device=args.blur_device,
        face_weights=str(args.face_weights), videos=videos))
    return videos


def run_logged_stage(stage, args, raw, converted, stream):
    from humancoin_datasets.upload_data.readme_upload.check_load import validate_dataset_load

    name = converted.name
    if stage == "convert":
        if (converted / "meta/info.json").is_file() and (converted / PRIVACY_MASK).is_file():
            print(f"REUSE {name}: convert", file=stream, flush=True)
            return None
        if (converted / "meta/info.json").is_file():
            print(f"{name}: privacy on existing convert", file=stream, flush=True)
            return blur_clip(converted, args)
        print(f"{name}: convert with privacy", file=stream, flush=True)
        env = None
        if args.blur_device == "cuda":
            import os
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = args.blur_gpu
        command([args.python, REPO / "third_party/Multi-Frequency-LeRobot/format_convert/gigaai/convert_gigaai.py",
                 "--source", raw, "--output-dir", converted.parent,
                 "--ffprobe", args.ffprobe, "--ffmpeg", args.ffmpeg,
                 "--face-weights", args.face_weights,
                 "--blur-device", args.blur_device, "--blur-threads", args.blur_threads],
                stream, env=env)
        return None
    if stage == "load":
        print(f"{name}: load", file=stream, flush=True)
        validate_dataset_load(converted, "HumanCOIN/" + name,
                              json.loads((converted / "meta/info.json").read_text(encoding="utf-8")),
                              mode="quick")
        return None
    if stage == "annotate":
        annotation = converted / ANNOTATION
        if annotation.is_file():
            print(f"REUSE {name}: annotate", file=stream, flush=True)
        else:
            print(f"{name}: annotate", file=stream, flush=True)
            command([args.python, REPO / "third_party/argus/review/base/run.py",
                     "--data", converted / LEFT_VIDEO, "--output", annotation,
                     "--model", args.model, "--sample-fps", format(args.sample_fps, "g"),
                     "--cap", "0"], stream)
        sync_task(converted)
        return None
    raise ValueError(f"No logged command for {stage}")


def process_clip(uri, args, client, report):
    clip = clip_identity(uri)
    raw = args.raw_root / args.batch_id / f"{clip}.mcap"
    converted = args.output_root / args.batch_id / clip
    record_path = report / (clip + ".json")
    identity = dict(source=uri, raw=str(raw), output=str(converted),
                    destination=args.destination, model=args.model, sample_fps=args.sample_fps,
                    blur_device=args.blur_device, face_weights=str(args.face_weights))
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else dict(
        clip=clip, local_name=clip, identity=identity, identity_hash=identity_hash,
        stages={stage: {"status": "pending"} for stage in STAGES})
    for stage in STAGES:
        record.setdefault("stages", {}).setdefault(stage, {"status": "pending"})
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
            cleanup_clip(raw, converted, args, record, record_path)
        record["status"] = "done"
        atomic_json(record_path, record)
        print(f"REUSE {clip}: already uploaded", flush=True)
        return record
    record["status"] = "running"
    for stage in STAGES:
        previous = record["stages"][stage]
        if stage == "quality":
            record["stages"][stage] = dict(status="not_configured")
            atomic_json(record_path, record)
            continue
        if stage_complete(stage, raw, converted):
            record["stages"][stage] = dict(
                previous, status="done", reused=True, completion_basis="existing_artifact", clip=clip)
            atomic_json(record_path, record)
            print(f"REUSE {clip}: {stage}", flush=True)
            continue
        record["stages"][stage] = dict(status="running", started_at=now(),
                                      attempts=previous.get("attempts", 0) + 1, clip=clip)
        atomic_json(record_path, record)
        print(f"{clip}: {stage}", flush=True)
        log = report / (clip + "_" + stage + ".log")
        try:
            if stage == "download":
                raw.parent.mkdir(parents=True, exist_ok=True)
                download_clip(uri, raw.parent, client)
            elif stage == "upload":
                sync_task(converted)
                destination = upload_plan(converted, args.destination)[0]["destination"]
                record["stages"][stage]["result"] = client.upload_directory(
                    converted, destination, recursive_copy=True, exclude=UPLOAD_EXCLUDE)
            else:
                with log.open("a", encoding="utf-8") as stream:
                    result = run_logged_stage(stage, args, raw, converted, stream)
                    if stage == "convert" and result is not None:
                        record["stages"][stage]["videos"] = result
            record["stages"][stage].update(status="done", finished_at=now())
        except Exception as error:
            record["stages"][stage].update(status="failed", finished_at=now(),
                                          error=str(error), log=str(log) if log.exists() else None)
            record["status"] = "failed"
            atomic_json(record_path, record)
            print(f"FAILED {clip}: {stage}: {error}", flush=True)
            return record
        atomic_json(record_path, record)
    record.update(status="done", finished_at=now())
    atomic_json(record_path, record)
    if args.delete_local:
        cleanup_clip(raw, converted, args, record, record_path)
    return record


def run_batch(paths, args, client, report):
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_clip, uri, args, client, report): uri for uri in paths}
        for future in as_completed(futures):
            uri = futures[future]
            try:
                result = future.result()
            except Exception as error:
                try:
                    clip = clip_identity(uri)
                    result = dict(clip=clip, status="failed", error=str(error))
                    label = clip
                except ValueError:
                    label = hashlib.sha256(uri.encode()).hexdigest()[:16]
                    result = dict(clip=label, status="failed", error=str(error))
                atomic_json(report / (label + "_error.json"), result)
            results.append(result)
            atomic_json(report / "summary.json", dict(
                batch=args.batch_id, total=len(paths), processed=len(results),
                done=sum(item.get("status") == "done" for item in results), results=results))
    return results


def default_tool():
    server = Path("/opt/ks3/ks3util-2.18")
    return server if server.is_file() else Path.home() / "Documents/ks3_internal/ks3util-2.18"


def default_config():
    server = Path("/opt/ks3/ks3util-config-team")
    return server if server.is_file() else Path.home() / "Documents/ks3_internal/ks3util-config-pwm"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True, type=batch_name)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--destination", default=DESTINATION)
    parser.add_argument("--raw-root", type=Path, default=Path.home() / "data/gigaai")
    parser.add_argument("--output-root", type=Path, default=Path.home() / "data/gigaai_humancoin")
    parser.add_argument("--report-root", type=Path, default=Path.home() / "data/gigaai_pipeline")
    parser.add_argument("--ks3-tool", type=Path, default=default_tool())
    parser.add_argument("--ks3-config", type=Path, default=default_config())
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument("--sample-fps", type=float, default=1)
    parser.add_argument("--face-weights", type=Path, default=REPO / "conf/models/yolov8n-face.pt")
    parser.add_argument("--blur-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--blur-threads", type=int, default=8)
    parser.add_argument("--blur-gpu", default="0",
                        help="CUDA_VISIBLE_DEVICES value when --blur-device cuda")
    parser.add_argument("--workers", type=int, default=1,
                        help="Concurrent clips; stages within each clip remain sequential")
    cleanup = parser.add_mutually_exclusive_group()
    cleanup.add_argument("--delete-local", dest="delete_local", action="store_true",
                         help="Delete local clip data after verified upload (default)")
    cleanup.add_argument("--keep-local", dest="delete_local", action="store_false",
                         help="Keep local clip data after upload")
    parser.set_defaults(delete_local=True)
    parser.add_argument("--prepare-batches", action="store_true",
                        help="Generate and upload missing batch inventories before processing")
    args = parser.parse_args(argv)
    if (args.workers < 1 or args.blur_threads < 1 or not math.isfinite(args.sample_fps)
            or args.sample_fps <= 0):
        parser.error("workers, blur-threads, and sample-fps must be positive")
    if args.blur_device == "cuda" and not args.blur_gpu.strip():
        parser.error("blur-gpu is required when blur-device is cuda")
    for name in ("raw_root", "output_root", "report_root", "ks3_tool", "ks3_config", "face_weights"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if not args.face_weights.is_file():
        parser.error(f"Face weights not found: {args.face_weights}")
    args.source, args.destination = prefix(args.source), prefix(args.destination)
    report = args.report_root / args.batch_id
    with batch_lock(report / ".lock"):
        client = KS3(args.ks3_tool, args.ks3_config)
        if args.prepare_batches:
            batches = args.raw_root / "batches"
            if not (batches / "inventory.json").exists():
                command([args.python, "-m", "humancoin_datasets.download_data.gigaai.inventory",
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
            paths = read_clip_batch(csv)
            csv.replace(report / csv.name)
        from humancoin_datasets.video_privacy_blur.batch import directory_lock
        args.blur_state = report / "privacy_blur"
        args.blur_state.mkdir(parents=True, exist_ok=True)
        with directory_lock(args.blur_state / "lock") as lock_fd:
            args.blur_lock_fd = lock_fd
            results = run_batch(paths, args, client, report)
        rows = from_records(report)
        if rows:
            publish(rows, args.batch_id, args.destination,
                    args.report_root / "final_batch_csv", client)
        return int(any(result.get("status") != "done" for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
