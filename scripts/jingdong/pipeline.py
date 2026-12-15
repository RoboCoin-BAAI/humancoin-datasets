"""Process a Jingdong batch with per-instance stage records and upload gating."""

import argparse
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import shutil
import sys
from threading import Lock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.base.run import read_batch
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix
from humancoin_datasets.upload_data.jingdong.run import plan as upload_plan
from humancoin_datasets.upload_data.jingdong.tasks import sync_task
from humancoin_datasets.upload_data.jingdong.final_batches import publish, from_records

STAGES = ("download", "convert", "load", "quality", "annotate", "upload")


def cleanup_instance(raw, converted, args, record, record_path):
    """Remove only this instance's directories after verified upload."""
    if record["stages"]["upload"].get("status") != "done":
        raise ValueError("Cleanup requires a verified upload")
    targets = ((raw, args.raw_root / args.batch_id),
               (converted, args.output_root / args.batch_id))
    for path, batch in targets:
        if path.is_symlink() or path.resolve().parent != batch.resolve():
            raise ValueError(f"Unsafe instance cleanup path: {path}")
        if path.name != record["instance"]:
            raise ValueError(f"Cleanup instance mismatch: {path}")
    record["cleanup"] = dict(status="running", started_at=now())
    atomic_json(record_path, record)
    for path, _ in targets:
        if path.exists():
            shutil.rmtree(path)
    record["cleanup"].update(status="done", finished_at=now())
    atomic_json(record_path, record)


def now():
    return datetime.now(timezone.utc).isoformat()


def command(arguments):
    subprocess.run([str(value) for value in arguments], cwd=REPO, check=True)


@contextmanager
def batch_lock(path):
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def process_instance(uri, args, client, report):
    from humancoin_datasets.download_data.downloader import KS3Downloader
    from humancoin_datasets.upload_data.readme_upload.check_load import validate_dataset_load

    name = uri.rstrip("/").rsplit("/", 1)[-1]
    import re
    if not re.fullmatch(args.episode_pattern, name):
        raise ValueError(f"Unexpected {args.dataset} episode directory: {uri}")
    if args.dataset == "zhangyudongli" and uri != args.source + "episodes/" + name + "/":
        raise ValueError(f"Unexpected Zhangyudongli source prefix: {uri}")
    raw = args.raw_root / args.batch_id / name
    converted = args.output_root / args.batch_id / name
    annotation = converted / "annotation/episode_000000_structured.json"
    record_path = report / (name + ".json")
    identity = dict(source=uri, raw=str(raw), output=str(converted),
                    destination=args.destination, model=args.model, sample_fps=args.sample_fps)
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    record = json.loads(record_path.read_text()) if record_path.exists() else dict(
        instance=name, identity=identity, identity_hash=identity_hash,
        stages={stage: {"status": "pending"} for stage in args.stages})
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
            cleanup_instance(raw, converted, args, record, record_path)
        record["status"] = "done"
        atomic_json(record_path, record)
        print(f"REUSE {name}: already uploaded", flush=True)
        return record
    downloader = KS3Downloader(raw.parent, args.ks3_tool, args.ks3_config, args.jobs)
    actions = {
        "download": lambda: downloader.download(uri),
        "load": lambda: validate_dataset_load(
            converted, "HumanCOIN/" + name,
            json.loads((converted / "meta/info.json").read_text())),
        "upload": lambda: client.upload_directory(
            converted, upload_plan(converted, args.destination,
                                   episode_pattern=args.episode_pattern)[0]["destination"],
            recursive_copy=True, exclude=args.upload_exclude),
    }
    artifacts = {
        "download": raw / ".ks3_download.json",
        "convert": converted / "meta/info.json",
        "annotate": annotation,
    }
    record["status"] = "running"
    if args.dataset == "zhangyudongli":
        # Let the downloader verify the receipt belongs to this delivery.
        artifacts.pop("download")
    for stage in args.stages:
        previous = record["stages"].get(stage, {})
        if stage == "quality":
            record["stages"][stage] = dict(status="not_configured")
            atomic_json(record_path, record)
            continue
        if stage in artifacts and artifacts[stage].is_file():
            record["stages"][stage] = dict(
                previous, status="done", reused=True,
                completion_basis="existing_artifact", artifact=str(artifacts[stage]))
            atomic_json(record_path, record)
            print(f"REUSE {name}: {stage}", flush=True)
            continue
        if stage == "vio" and previous.get("status") == "done" and all(
                (converted / "data/chunk-000/episode_000000" / f"{key}.parquet").is_file()
                for key in ("observation.relative_head_pose", "observation.relative_head_pose_status")):
            print(f"REUSE {name}: vio", flush=True)
            continue
        record["stages"][stage] = dict(status="running", started_at=now(),
                                      attempts=previous.get("attempts", 0) + 1)
        atomic_json(record_path, record)
        print(f"{name}: {stage}", flush=True)
        log = report / (name + "_" + stage + ".log")
        try:
            if stage == "upload":
                sync_task(converted)
            # Keep subprocess diagnostics per instance, including errors before model dispatch.
            if stage in ("convert", "annotate", "vio", "blur"):
                with log.open("a", encoding="utf-8") as stream:
                    run_logged_stage(stage, args, raw, converted, annotation, stream)
            else:
                result = actions[stage]()
                if stage == "upload":
                    record["stages"][stage]["result"] = result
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
        cleanup_instance(raw, converted, args, record, record_path)
    return record


def run_logged_stage(stage, args, raw, converted, annotation, stream):
    if stage == "convert":
        converter = REPO / "third_party/Multi-Frequency-LeRobot/format_convert" / args.dataset / f"convert_{args.dataset}.py"
        values = [args.python, converter,
                  "--source", raw, "--output-dir", converted, "--ffmpeg", args.ffmpeg]
    elif stage == "vio":
        values = [args.python, "-m", "humancoin_datasets.lerobot_vio.zhangyudongli.run",
                  "--source", converted, "--openvins-root", args.openvins_root,
                  "--stereo-tolerance-s", "0.001", "--time-offset-mode", "estimate",
                  "--timing-bootstrap", "auto", "--init-mode", "dynamic-then-static"]
    elif stage == "blur":
        values = [args.python, "-m", "humancoin_datasets.video_privacy_blur.base",
                  "--root", converted, "--device", "cpu", "--weights", args.blur_weights,
                  "--state-dir", args.report_root / args.batch_id / "privacy_blur" / converted.name,
                  "--threads", args.blur_threads, "--conf", args.blur_conf]
        # Let other instances convert while limiting face blur to one CPU job.
        env = os.environ.copy()
        ffmpeg = shutil.which(args.ffmpeg)
        if ffmpeg:
            env["PATH"] = str(Path(ffmpeg).absolute().parent) + os.pathsep + env.get("PATH", "")
        with args.blur_lock:
            subprocess.run([str(value) for value in values], cwd=REPO, check=True,
                           stdout=stream, stderr=subprocess.STDOUT, env=env)
        return
    else:
        values = [args.python, REPO / "third_party/argus/review/base/run.py",
                  "--data", converted / "videos/chunk-000/observation.images.head_left_rectified/episode_000000.mp4",
                  "--output", annotation, "--model", args.model,
                  "--sample-fps", args.sample_fps, "--cap", "0"]
        if args.dataset == "zhangyudongli":
            values.append("--retry-once")
    subprocess.run([str(value) for value in values], cwd=REPO, check=True,
                   stdout=stream, stderr=subprocess.STDOUT)


def main(argv=None, *, dataset="jingdong"):
    parser = argparse.ArgumentParser(description=f"Process one {dataset} batch with per-episode stage records.")
    zhangyudongli = dataset == "zhangyudongli"
    root = f"ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/{dataset}/"
    parser.add_argument("--batch-id", required=True, type=batch_name)
    parser.add_argument("--source", default=root + ("synapx_dataset_v1/" if zhangyudongli else ""))
    parser.add_argument("--destination", default=root + f"{dataset}_humancoin/")
    parser.add_argument("--raw-root", type=Path, default=Path.home() / "data" / dataset)
    parser.add_argument("--output-root", type=Path, default=Path.home() / "data" / f"{dataset}_humancoin")
    parser.add_argument("--report-root", type=Path, default=Path.home() / "data" / f"{dataset}_pipeline")
    if zhangyudongli:
        parser.add_argument("--openvins-root", type=Path, default=REPO / "third_party/open_vins")
        parser.add_argument("--blur-weights", type=Path, default=REPO / "conf/models/yolov8n-face.pt")
        parser.add_argument("--blur-threads", type=int, default=8)
        parser.add_argument("--blur-conf", type=float, default=.75,
                            help="Minimum face detection confidence (default: 0.75)")
    parser.add_argument("--ks3-tool", type=Path, default=Path("/opt/ks3/ks3util-2.18"))
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--ffmpeg", default="/opt/ego/bin/ffmpeg")
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument("--sample-fps", type=float, default=1)
    parser.add_argument("--jobs", type=int, default=64)
    parser.add_argument("--workers", type=int, default=1,
                        help="Concurrent instances; stages within each instance remain sequential")
    cleanup = parser.add_mutually_exclusive_group()
    cleanup.add_argument("--delete-local", dest="delete_local", action="store_true",
                         help="Delete local instance data after verified upload")
    cleanup.add_argument("--keep-local", dest="delete_local", action="store_false",
                         help="Keep local instance data after upload")
    parser.set_defaults(delete_local=not zhangyudongli)
    parser.add_argument("--prepare-batches", action="store_true",
                        help="Generate and upload missing batch inventories before processing")
    args = parser.parse_args(argv)
    args.dataset = dataset
    args.episode_pattern = r"[0-9]+" if zhangyudongli else r"instance-[A-Za-z0-9]+"
    args.stages = ("download", "convert", "load", "annotate", "vio", "blur", "upload") if zhangyudongli else STAGES
    if zhangyudongli:
        args.blur_weights = args.blur_weights.expanduser().resolve()
        if not .25 <= args.blur_conf <= 1:
            parser.error("--blur-conf must be between 0.25 and 1")
        if args.blur_threads < 1 or not args.blur_weights.is_file():
            parser.error("Face blur requires positive --blur-threads and an existing --blur-weights file")
        args.blur_lock = Lock()
    args.upload_exclude = ("annotation/argus", "vio", "vio_zupt", "vio_raw", "vio_raw_zupt") if zhangyudongli else ("annotation/argus",)
    if args.jobs < 1 or args.workers < 1 or not math.isfinite(args.sample_fps) or args.sample_fps <= 0:
        parser.error("jobs, workers and sample-fps must be positive")
    for name in ("raw_root", "output_root", "report_root"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.source, args.destination = prefix(args.source), prefix(args.destination)
    report = args.report_root / args.batch_id
    with batch_lock(report / ".lock"):
        client = KS3(args.ks3_tool, args.ks3_config)
        if args.prepare_batches:
            batches = args.raw_root / "batches"
            if not (batches / "inventory.json").exists():
                command([args.python, "-m", f"humancoin_datasets.download_data.{dataset}.inventory",
                         "--ks3-tool", args.ks3_tool, "--ks3-config", args.ks3_config,
                         "--output-dir", batches])
            command([args.python, "-m", "humancoin_datasets.upload_data.base.upload_batches",
                     "--csv-dir", batches, "--destination", args.source,
                     "--ks3-tool", args.ks3_tool, "--ks3-config", args.ks3_config])
        import tempfile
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
            futures = {pool.submit(process_instance, uri, args, client, report): uri for uri in paths}
            for future in as_completed(futures):
                uri = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    result = dict(instance=uri.rstrip("/").rsplit("/", 1)[-1],
                                  status="failed", error=str(error))
                    atomic_json(report / (result["instance"] + "_error.json"), result)
                results.append(result)
                atomic_json(report / "summary.json", dict(
                    batch=args.batch_id, total=len(paths), processed=len(results),
                    done=sum(r["status"] == "done" for r in results), results=results))
        rows = from_records(report, "[0-9]*.json" if zhangyudongli else "instance-*.json")
        if rows:
            publish(rows, args.batch_id, args.destination,
                    args.report_root / "final_batch_csv", client)
        return int(any(result["status"] != "done" for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
