"""Process a wuxihuazhi batch with per-episode stage records and upload gating.

A batch CSV lists ``cloud-packages/{task}/{artifact}/episode_XXXXXX/``
directories. Each episode is stored as ``{raw-root}/{batch}/{task}_episode_XXXXXX/``
and converted to ``{output-root}/{batch}/{task}_episode_XXXXXX/``. Stages run
in order for one episode:

download, convert, load, quality, annotate, upload.

Download fetches only the converter inputs. Convert undistorts and
stereo-rectifies both views and, unless ``--no-blur``, blurs faces in each
rectified frame before its only encode (one pass instead of a separate
decode/re-encode stage). ``quality`` is recorded as not configured. Annotation
samples the left rectified video. Upload groups the episode by area, common
task, resolution, the top-level integer fps and view count, then removes that
episode's local raw and converted directories only after its upload has been
size-checked. When the batch finishes, successful episodes are written to
``final_batch_csv/batch_XXXXXXX.csv`` and uploaded under the destination root.
``--start-batch/--end-batch`` keeps one worker pool across that inclusive
range, so a finished episode can start the next batch immediately.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from humancoin_datasets.annotation_tasks import sync_task
from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.wuxihuazhi.download import download_episode, read_episode_batch
from humancoin_datasets.download_data.wuxihuazhi.inventory import (
    DESTINATION, SOURCE, default_config, default_tool, local_directory_name)
from humancoin_datasets.upload_data.gigaai.final_batches import publish
from humancoin_datasets.upload_data.ks3 import atomic_json, prefix
from humancoin_datasets.upload_data.wuxihuazhi.ks3 import WuxihuazhiKS3 as KS3
from humancoin_datasets.upload_data.wuxihuazhi.run import UPLOAD_EXCLUDE, from_records, plan as upload_plan
from humancoin_datasets.video_privacy_blur.batch import sha256

STAGES = ("download", "convert", "load", "quality", "annotate", "upload")
CONVERT = REPO / "third_party/Multi-Frequency-LeRobot/format_convert/wuxihuazhi/convert_wuxihuazhi.py"
LEFT_VIDEO = Path("videos/chunk-000/observation.images.head_left_rectified/episode_000000.mp4")
ANNOTATION = Path("annotation/episode_000000_structured.json")
CAMERAS = ("observation.images.head_left_rectified", "observation.images.head_right_rectified")


def now():
    return datetime.now(timezone.utc).isoformat()


def command(arguments, stream=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(REPO), env.get("PYTHONPATH"))))
    subprocess.run([str(value) for value in arguments], cwd=REPO, check=True, env=env,
                   stdout=stream, stderr=subprocess.STDOUT if stream else None)


@contextmanager
def batch_lock(path):
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


@contextmanager
def batch_locks(report_root, batch_ids):
    with ExitStack() as stack:
        for batch_id in batch_ids:
            stack.enter_context(batch_lock(report_root / batch_id / ".lock"))
        yield


def cpu_quota():
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    if cpu_max.is_file():
        quota, period = cpu_max.read_text(encoding="utf-8").split()
        if quota != "max" and period.isdigit() and int(period) > 0:
            return max(1, int(quota) // int(period))
    quota_path = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    period_path = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if quota_path.is_file() and period_path.is_file():
        quota, period = int(quota_path.read_text()), int(period_path.read_text())
        if quota > 0 and period > 0:
            return max(1, quota // period)
    return max(1, os.cpu_count() or 1)


def bind_batch(args, batch_id):
    bound = argparse.Namespace(**vars(args))
    bound.batch_id = batch_id
    return bound


def episode_identity(uri):
    name = local_directory_name(uri)
    if name is None:
        raise ValueError(f"Expected a wuxihuazhi episode directory: {uri}")
    return name


def converted_complete(converted, weights_sha256):
    """``meta/info.json`` appears only after a finished conversion; blur must match the request."""
    info_path = converted / "meta/info.json"
    if not info_path.is_file():
        return False
    features = json.loads(info_path.read_text(encoding="utf-8"))["features"]
    blurred = [features[key]["info"].get("privacy_blur", {}).get("weights_sha256") for key in CAMERAS]
    if blurred != [weights_sha256] * len(CAMERAS):
        raise ValueError(f"Existing conversion does not match the blur setting; remove it: {converted}")
    return True


def stage_complete(stage, converted, args):
    if stage == "convert":
        return converted_complete(converted, args.weights_sha256)
    if stage == "annotate":
        return (converted / ANNOTATION).is_file()
    return False


def remove_episode_directory(path, batch_root, name):
    if path.is_symlink() or path.resolve().parent != batch_root.resolve() or path.name != name:
        raise ValueError(f"Unsafe episode cleanup path: {path}")
    if path.exists():
        shutil.rmtree(path)


def cleanup_episode(raw, converted, args, record, record_path):
    """Remove only this episode's raw and converted directories after verified upload."""
    if record["stages"]["upload"].get("status") != "done":
        raise ValueError("Cleanup requires a verified upload")
    record["cleanup"] = dict(status="running", started_at=now())
    atomic_json(record_path, record)
    remove_episode_directory(raw, args.raw_root / args.batch_id, record["episode"])
    remove_episode_directory(converted, args.output_root / args.batch_id, record["episode"])
    record["cleanup"].update(status="done", finished_at=now())
    atomic_json(record_path, record)


def run_logged_stage(stage, args, raw, converted, stream):
    from humancoin_datasets.upload_data.readme_upload.check_load import validate_dataset_load

    name = converted.name
    if stage == "convert":
        print(f"{name}: convert", file=stream, flush=True)
        arguments = [args.python, CONVERT, "--source", raw, "--output-dir", converted,
                     "--ffprobe", args.ffprobe, "--ffmpeg", args.ffmpeg,
                     "--threads", args.convert_threads]
        if args.face_weights is not None:
            arguments += ["--face-weights", args.face_weights, "--blur-device", args.blur_device,
                          "--blur-threads", args.blur_threads]
        command(arguments, stream)
        return
    if stage == "load":
        print(f"{name}: load", file=stream, flush=True)
        validate_dataset_load(converted, "HumanCOIN/" + name,
                              json.loads((converted / "meta/info.json").read_text(encoding="utf-8")),
                              mode="quick")
        return
    if stage == "annotate":
        print(f"{name}: annotate", file=stream, flush=True)
        annotate = [args.python, REPO / "scripts/wuxihuazhi/annotate.py",
                    "--data", converted / LEFT_VIDEO, "--output", converted / ANNOTATION,
                    "--model", args.model, "--sample-fps", format(args.sample_fps, "g"), "--cap", "0"]
        if args.retry_once:
            annotate.append("--retry-once")
        command(annotate, stream)
        sync_task(converted)
        return
    raise ValueError(f"No logged command for {stage}")


def process_episode(uri, args, client, report):
    episode = episode_identity(uri)
    raw = args.raw_root / args.batch_id / episode
    converted = args.output_root / args.batch_id / episode
    record_path = report / (episode + ".json")
    identity = dict(source=uri, raw=str(raw), output=str(converted), destination=args.destination,
                    model=args.model, sample_fps=args.sample_fps, retry_once=bool(args.retry_once),
                    face_weights_sha256=args.weights_sha256)
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else dict(
        episode=episode, identity=identity, identity_hash=identity_hash,
        stages={stage: {"status": "pending"} for stage in STAGES})
    if record.get("identity_hash") != identity_hash:
        previous = dict(record.get("identity", {}), destination=identity["destination"])
        if previous != identity:
            raise ValueError(f"Existing pipeline record has different settings: {record_path}")
        record.update(identity=identity, identity_hash=identity_hash, status="pending")
        record["stages"]["upload"] = dict(status="pending", reason="destination_changed")
        atomic_json(record_path, record)
    if record["stages"]["upload"].get("status") == "done":
        if args.delete_local:
            cleanup_episode(raw, converted, args, record, record_path)
        record["status"] = "done"
        atomic_json(record_path, record)
        print(f"REUSE {episode}: already uploaded", flush=True)
        return record
    record["status"] = "running"
    for stage in STAGES:
        previous = record["stages"][stage]
        if stage == "quality":
            record["stages"][stage] = dict(status="not_configured")
            atomic_json(record_path, record)
            continue
        log = report / (episode + "_" + stage + ".log")
        try:
            if stage_complete(stage, converted, args):
                record["stages"][stage] = dict(previous, status="done", reused=True,
                                              completion_basis="existing_artifact")
                atomic_json(record_path, record)
                print(f"REUSE {episode}: {stage}", flush=True)
                continue
            record["stages"][stage] = dict(status="running", started_at=now(),
                                          attempts=previous.get("attempts", 0) + 1)
            atomic_json(record_path, record)
            print(f"{episode}: {stage}", flush=True)
            if stage == "download":
                _, size = download_episode(uri, raw.parent, client)
                record["stages"][stage]["bytes"] = size
            elif stage == "convert" and converted.exists():
                raise ValueError(f"Unfinished conversion left at {converted}; remove it and rerun")
            elif stage == "upload":
                sync_task(converted)
                record["stages"][stage]["result"] = client.upload_directory(
                    converted, upload_plan(converted, args.destination), recursive_copy=True,
                    exclude=UPLOAD_EXCLUDE)
            if stage in ("convert", "load", "annotate"):
                with log.open("a", encoding="utf-8") as stream:
                    run_logged_stage(stage, args, raw, converted, stream)
            record["stages"][stage].update(status="done", finished_at=now())
        except Exception as error:
            record["stages"][stage].update(status="failed", finished_at=now(), error=str(error),
                                          log=str(log) if log.exists() else None)
            record["status"] = "failed"
            atomic_json(record_path, record)
            print(f"FAILED {episode}: {stage}: {error}", flush=True)
            return record
        atomic_json(record_path, record)
    record.update(status="done", finished_at=now())
    atomic_json(record_path, record)
    if args.delete_local:
        cleanup_episode(raw, converted, args, record, record_path)
    return record


def run_batch(paths, args, client, report):
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_episode, uri, args, client, report): uri for uri in paths}
        for future in as_completed(futures):
            uri = futures[future]
            try:
                result = future.result()
            except Exception as error:
                label = local_directory_name(uri) or hashlib.sha256(uri.encode()).hexdigest()[:16]
                result = dict(episode=label, status="failed", error=str(error))
                atomic_json(report / (label + "_error.json"), result)
            results.append(result)
            atomic_json(report / "summary.json", dict(
                batch=args.batch_id, total=len(paths), processed=len(results),
                done=sum(item.get("status") == "done" for item in results), results=results))
    return results


def fetch_batch_csv(args, client, report):
    report.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=report) as temporary:
        csv = Path(temporary) / (args.batch_id + ".csv")
        uri = args.source + "batch_csv/" + csv.name
        client.copy(uri, str(csv))
        matches = [item for item in client.objects(uri) if item["uri"] == uri]
        if len(matches) != 1 or matches[0]["size"] != csv.stat().st_size:
            raise ValueError("Batch CSV size verification failed")
        paths = read_episode_batch(csv)
        csv.replace(report / csv.name)
    return paths


def prepare_batches(args):
    batches = args.raw_root / "batches"
    if not (batches / "inventory.json").exists():
        command([args.python, "-m", "humancoin_datasets.download_data.wuxihuazhi.inventory",
                 "--source", args.source, "--ks3-tool", args.ks3_tool, "--ks3-config", args.ks3_config,
                 "--output-dir", batches])
    command([args.python, "-m", "humancoin_datasets.upload_data.base.upload_batches",
             "--csv-dir", batches, "--destination", args.source,
             "--ks3-tool", args.ks3_tool, "--ks3-config", args.ks3_config])


def finish_batch(batch_id, results, args, client, report):
    rows = from_records(report)
    if rows:
        publish(rows, batch_id, args.destination, args.report_root / "final_batch_csv", client)
    return int(any(result.get("status") != "done" for result in results))


def run_range(batch_ids, args, client):
    jobs = []
    reports = {}
    failed = []
    for batch_id in batch_ids:
        report = args.report_root / batch_id
        bound = bind_batch(args, batch_id)
        try:
            paths = fetch_batch_csv(bound, client, report)
        except Exception as error:
            print(f"FAILED {batch_id}: fetch: {error}", flush=True)
            failed.append(batch_id)
            continue
        reports[batch_id] = dict(report=report, paths=paths, results=[], remaining=len(paths))
        jobs.extend((batch_id, uri) for uri in paths)
    if jobs:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            for batch_id, uri in jobs:
                bound = bind_batch(args, batch_id)
                futures[pool.submit(process_episode, uri, bound, client, reports[batch_id]["report"])] = (
                    batch_id, uri)
            for future in as_completed(futures):
                batch_id, uri = futures[future]
                report = reports[batch_id]["report"]
                try:
                    result = future.result()
                except Exception as error:
                    label = local_directory_name(uri) or hashlib.sha256(uri.encode()).hexdigest()[:16]
                    result = dict(episode=label, status="failed", error=str(error))
                    atomic_json(report / (label + "_error.json"), result)
                state = reports[batch_id]
                state["results"].append(result)
                state["remaining"] -= 1
                atomic_json(report / "summary.json", dict(
                    batch=batch_id, total=len(state["paths"]), processed=len(state["results"]),
                    done=sum(item.get("status") == "done" for item in state["results"]),
                    results=state["results"]))
                if state["remaining"] == 0:
                    if finish_batch(batch_id, state["results"], args, client, report):
                        failed.append(batch_id)
                    print(f"=== {batch_id}: done ===", flush=True)
    print(f"Batches with errors: {failed}", flush=True)
    return int(bool(failed))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--batch-id", type=batch_name)
    selection.add_argument("--start-batch", type=int)
    parser.add_argument("--end-batch", type=int)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--destination", default=DESTINATION)
    parser.add_argument("--raw-root", type=Path, default=Path.home() / "data/wuxihuazhi")
    parser.add_argument("--output-root", type=Path, default=Path.home() / "data/wuxihuazhi_humancoin")
    parser.add_argument("--report-root", type=Path, default=Path.home() / "data/wuxihuazhi_pipeline")
    parser.add_argument("--ks3-tool", type=Path, default=default_tool())
    parser.add_argument("--ks3-config", type=Path, default=default_config())
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--face-weights", type=Path, default=REPO / "conf/models/yolov8n-face.pt")
    parser.add_argument("--no-blur", action="store_true", help="Convert without face blur")
    parser.add_argument("--blur-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--blur-threads", type=int, default=4)
    parser.add_argument("--convert-threads", type=int, default=0,
                        help="Threads per convert process; 0 splits the CPU quota across workers")
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument("--sample-fps", type=float, default=1)
    parser.add_argument("--retry-once", action="store_true",
                        help="Retry a failed paid annotation once, reusing run_final labels when they exist")
    parser.add_argument("--workers", type=int, default=1,
                        help="Concurrent episodes; stages within each episode remain sequential")
    cleanup = parser.add_mutually_exclusive_group()
    cleanup.add_argument("--delete-local", dest="delete_local", action="store_true",
                         help="Delete local episode data after verified upload (default)")
    cleanup.add_argument("--keep-local", dest="delete_local", action="store_false",
                         help="Keep local episode data after upload")
    parser.set_defaults(delete_local=True)
    parser.add_argument("--prepare-batches", action="store_true",
                        help="Generate and upload missing batch inventories before processing")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.blur_threads < 1 or args.convert_threads < 0 or not math.isfinite(args.sample_fps) or args.sample_fps <= 0:
        parser.error("workers, blur-threads and sample-fps must be positive; convert-threads must be >= 0")
    if args.start_batch is not None:
        if args.end_batch is None or not 1 <= args.start_batch <= args.end_batch:
            parser.error("Require 1 <= --start-batch <= --end-batch")
        batch_ids = [batch_name(str(index)) for index in range(args.start_batch, args.end_batch + 1)]
    else:
        if args.end_batch is not None:
            parser.error("--end-batch requires --start-batch")
        batch_ids = [args.batch_id]
    for name in ("raw_root", "output_root", "report_root", "ks3_tool", "ks3_config"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.no_blur:
        args.face_weights = args.weights_sha256 = None
    else:
        args.face_weights = args.face_weights.expanduser().resolve(strict=True)
        args.weights_sha256 = sha256(args.face_weights)
    args.source, args.destination = prefix(args.source), prefix(args.destination)
    if args.convert_threads == 0:
        args.convert_threads = max(1, cpu_quota() // args.workers)
    client = KS3(args.ks3_tool, args.ks3_config)
    if args.start_batch is not None:
        with batch_locks(args.report_root, batch_ids):
            if args.prepare_batches:
                prepare_batches(args)
            return run_range(batch_ids, args, client)
    args.batch_id = batch_ids[0]
    report = args.report_root / args.batch_id
    with batch_lock(report / ".lock"):
        if args.prepare_batches:
            prepare_batches(args)
        paths = fetch_batch_csv(args, client, report)
        results = run_batch(paths, args, client, report)
        return finish_batch(args.batch_id, results, args, client, report)


if __name__ == "__main__":
    raise SystemExit(main())
