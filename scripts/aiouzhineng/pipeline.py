"""Process an aiouszhineng batch one episode at a time.

Download, then convert the whole episode. Conversion keeps every decoded frame.
Head-trajectory estimation uses Basalt stereo+IMU. It re-estimates the stereo
extrinsic from the raw mcap, re-rectifies that window, then runs basalt_vio
with IMU. This is the path that stayed metric on episode_00001. The load check, face blur,
structured annotation, and classified upload run only after that trajectory step.
A trajectory quality failure is recorded and does not stop later stages; a
trajectory that produces no pose still stops the episode. Local raw data and
converted segments are deleted only after the upload is verified.
Annotation reads DASHSCOPE_API_KEY and DASHSCOPE_BASE_URL from the environment,
or from ~/.config/aiouzhineng/annotate.env when the environment does not set them.
"""

import argparse
import csv
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import shutil
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.base.run import read_batch
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix
from humancoin_datasets.upload_data.aiou.run import plan as upload_plan

STAGES = ("download", "convert", "vio", "load", "quality", "blur", "annotate", "upload")
EPISODE = re.compile(
    r"episode_[0-9]{5}_[0-9]{4}_[0-9]{2}_[0-9]{2}_[0-9]{2}_[0-9]{2}_[0-9]{2}"
)
VIDEO = Path("videos/chunk-000/observation.images.head_left_rectified/episode_000000.mp4")
ANNOTATION = Path("annotation/episode_000000_structured.json")


def segment_dirs(batch_output, name):
    pattern = re.compile(re.escape(name) + r"_[0-9]+")

    def collect(root):
        if not root.is_dir():
            return []
        found = [path for path in root.iterdir() if path.is_dir() and pattern.fullmatch(path.name)]
        return sorted(found, key=lambda path: int(path.name.rsplit("_", 1)[-1]))

    return collect(batch_output / name) or collect(batch_output)


def cleanup_episode(raw, segments, args, record, record_path):
    """Remove only this episode's raw directory and converted segments after verified upload."""
    if record["stages"]["upload"].get("status") != "done":
        raise ValueError("Cleanup requires a verified upload")
    batch_raw = args.raw_root / args.batch_id
    batch_output = args.output_root / args.batch_id
    episode_output = batch_output / record["episode"]
    nested = bool(segments) and all(path.resolve().parent == episode_output.resolve() for path in segments)
    targets = [raw, episode_output] if nested else [raw, *segments]
    for path in targets:
        if path.is_symlink():
            raise ValueError(f"Unsafe episode cleanup path: {path}")
        parent = batch_raw if path == raw else batch_output
        if path.resolve().parent != parent.resolve():
            raise ValueError(f"Unsafe episode cleanup path: {path}")
    if raw.name != record["episode"]:
        raise ValueError(f"Cleanup episode mismatch: {raw}")
    record["cleanup"] = dict(status="running", started_at=now())
    atomic_json(record_path, record)
    for path in targets:
        if path.exists():
            shutil.rmtree(path)
    record["cleanup"].update(status="done", finished_at=now())
    atomic_json(record_path, record)


def now():
    return datetime.now(timezone.utc).isoformat()


def failure_text(error, log):
    """Prefer the converter's own Failed line over the subprocess exit status."""
    if log.is_file():
        lines = [line.strip() for line in log.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
        noted = [line for line in lines if line.startswith("Failed ") or line.startswith("ERROR ")]
        if noted:
            return noted[-1]
    return str(error)


def skipped_row(batch, result):
    if result.get("status") == "done":
        return None
    failure = result.get("failure") or {}
    stage = failure.get("stage")
    error = failure.get("error") or result.get("error")
    for name, info in result.get("stages", {}).items():
        if info.get("status") == "failed":
            stage = stage or name
            error = error or info.get("error")
            break
    if not error:
        return None
    return dict(batch=batch, episode=result.get("episode"), stage=stage or "pipeline",
                error=error, source=result.get("identity", {}).get("source"), time=now())


def completed_rows(paths, results):
    """One row per uploaded segment. An episode with no upload keeps its original path."""
    by_episode = {result.get("episode"): result for result in results}
    rows = []
    for source in paths:
        name = source.rstrip("/").rsplit("/", 1)[-1]
        upload = ((by_episode.get(name) or {}).get("stages") or {}).get("upload") or {}
        destinations = [prefix(item["destination_uri"]) for item in upload.get("result") or []
                        if item.get("destination_uri")]
        source = prefix(source)
        rows.extend((source, destination) for destination in destinations)
        if not destinations:
            rows.append((source, ""))
    return rows


def write_completed_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["原始数据路径", "上传路径"])
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def publish_completed_csv(client, report, batch_id, source_root, paths, results):
    local = report / (batch_id + "_completed.csv")
    rows = completed_rows(paths, results)
    write_completed_csv(local, rows)
    uri = source_root + "batch_csv_completed/" + batch_id + ".csv"
    client.copy(str(local), uri)
    matches = [item for item in client.objects(uri) if item["uri"] == uri]
    if len(matches) != 1 or matches[0]["size"] != local.stat().st_size:
        raise RuntimeError("Completed batch CSV size verification failed: " + uri)
    print(f"Completed CSV verified: {uri} ({len(rows)} rows)", flush=True)
    return uri


def append_error(report_root, row):
    path = Path(report_root) / "errors.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


@contextmanager
def batch_lock(path):
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def process_episode(uri, args, client, report):
    from humancoin_datasets.download_data.downloader import KS3Downloader
    from humancoin_datasets.upload_data.readme_upload.check_load import validate_dataset_load

    name = uri.rstrip("/").rsplit("/", 1)[-1]
    if not EPISODE.fullmatch(name):
        raise ValueError(f"Expected an aiouszhineng episode directory: {uri}")
    raw = args.raw_root / args.batch_id / name
    batch_output = args.output_root / args.batch_id
    record_path = report / (name + ".json")
    identity = dict(source=uri, raw=str(raw), output=str(batch_output),
                    destination=args.destination, model=args.model, sample_fps=args.sample_fps)
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    record = json.loads(record_path.read_text()) if record_path.exists() else dict(
        episode=name, identity=identity, identity_hash=identity_hash,
        stages={stage: {"status": "pending"} for stage in STAGES})
    for stage in STAGES:
        record["stages"].setdefault(stage, {"status": "pending"})
    if record.get("identity_hash") != identity_hash:
        previous_identity = dict(record.get("identity", {}))
        previous_identity["destination"] = identity["destination"]
        if previous_identity != identity:
            raise ValueError(f"Existing pipeline record has different settings: {record_path}")
        record.update(identity=identity, identity_hash=identity_hash, status="pending")
        record["stages"]["upload"] = dict(status="pending", reason="destination_changed")
        atomic_json(record_path, record)
    segments = segment_dirs(batch_output, name) if batch_output.is_dir() else []
    if record["stages"]["upload"].get("status") == "done":
        if args.delete_local:
            cleanup_episode(raw, segments, args, record, record_path)
        record["status"] = "done"
        atomic_json(record_path, record)
        print(f"REUSE {name}: already uploaded", flush=True)
        return record
    downloader = KS3Downloader(raw.parent, args.ks3_tool, args.ks3_config, args.jobs)

    def run_convert():
        batch_output.mkdir(parents=True, exist_ok=True)
        present = segment_dirs(batch_output, name)
        if present:
            raise ValueError(f"Incomplete converted segments: {present[0]}")
        run_logged_stage("convert", args, raw, report / (name + "_convert.log"))
        converted = segment_dirs(batch_output, name)
        if not converted or any(not (path / "meta/info.json").is_file() for path in converted):
            raise ValueError(f"Convert produced no complete segments: {name}")
        return converted

    def run_load(converted):
        for segment in converted:
            info = json.loads((segment / "meta/info.json").read_text(encoding="utf-8"))
            validate_dataset_load(segment, "HumanCOIN/" + segment.name, info)

    def fail(stage, error, log, segment=None):
        message = failure_text(error, log)
        if segment is not None:
            message = f"{segment.name}: {message}"
        record["stages"][stage].update(
            status="failed", finished_at=now(), error=message,
            log=str(log) if log.is_file() else None)
        if segment is not None:
            record["stages"][stage]["segment"] = segment.name
        record.update(status="skipped", failure=dict(stage=stage, error=message))
        atomic_json(record_path, record)
        print(f"SKIP {name}: {stage}: {message}", flush=True)
        return record

    def publish_segments(converted):
        """Blur, annotate, and upload one segment before starting the next.

        Head trajectory has already been estimated for every segment.
        """
        upload_prev = record["stages"]["upload"]
        done_names = [item for item in upload_prev.get("segments_done") or [] if isinstance(item, str)]
        results = list(upload_prev.get("result") or [])
        for stage in ("blur", "annotate", "upload"):
            previous = record["stages"][stage]
            record["stages"][stage] = dict(
                status="running", started_at=now(), attempts=previous.get("attempts", 0) + 1,
                **({"segments_done": done_names, "result": results} if stage == "upload" else {}))
        atomic_json(record_path, record)
        uploaded = set(done_names)
        logs = {stage: report / (name + "_" + stage + ".log") for stage in ("blur", "annotate", "upload")}
        for segment in converted:
            step = "blur"
            try:
                if segment.name in uploaded:
                    continue
                print(f"{name}: blur {segment.name}", flush=True)
                run_logged_stage("blur", args, raw, logs["blur"], segment)
                step = "annotate"
                if not (segment / ANNOTATION).is_file():
                    print(f"{name}: annotate {segment.name}", flush=True)
                    run_logged_stage("annotate", args, raw, logs["annotate"], segment)
                    if not (segment / ANNOTATION).is_file():
                        raise ValueError(f"Annotate produced no annotation: {segment.name}")
                step = "upload"
                print(f"{name}: upload {segment.name}", flush=True)
                ready, rejected = upload_plan(segment, args.destination)
                if rejected or len(ready) != 1:
                    message = rejected[0]["error"] if rejected else "Upload plan did not return one segment"
                    print(f"ERROR {segment}: {message}", flush=True)
                    raise ValueError(message)
                results.append(client.upload_directory(
                    segment, ready[0]["destination"], recursive_copy=True,
                    exclude=("annotation/argus",)))
                uploaded.add(segment.name)
                done_names = [path.name for path in converted if path.name in uploaded]
                record["stages"]["upload"].update(segments_done=done_names, result=results)
                atomic_json(record_path, record)
            except Exception as error:
                return fail(step, error, logs[step], segment)
        finished = now()
        names = [path.name for path in converted]
        for stage in ("blur", "annotate"):
            record["stages"][stage].update(status="done", finished_at=finished, segments=names)
        record["stages"]["upload"].update(
            status="done", finished_at=finished, result=results, segments_done=names)
        atomic_json(record_path, record)
        return None

    record["status"] = "running"
    converted = [path for path in segments if (path / "meta/info.json").is_file()]
    for stage in STAGES:
        previous = record["stages"][stage]
        if stage == "quality":
            record["stages"][stage] = dict(status="not_configured")
            atomic_json(record_path, record)
            continue
        if stage == "download" and (raw / ".ks3_download.json").is_file():
            record["stages"][stage] = dict(
                previous, status="done", reused=True,
                completion_basis="existing_artifact", artifact=str(raw / ".ks3_download.json"))
            atomic_json(record_path, record)
            print(f"REUSE {name}: {stage}", flush=True)
            continue
        if stage == "convert" and converted and len(converted) == len(segments):
            record["stages"][stage] = dict(
                previous, status="done", reused=True, completion_basis="existing_artifact",
                segments=[path.name for path in converted])
            atomic_json(record_path, record)
            print(f"REUSE {name}: {stage}", flush=True)
            continue
        if stage == "vio" and converted and all(published_vio(path) is not None for path in converted):
            existing = [published_vio(path) for path in converted]
            failures = [dict(segment=path.name, reasons=item.get("reasons") or [])
                        for path, item in zip(converted, existing)
                        if item.get("status") == "failed_quality"]
            reused = dict(previous, status="done", reused=True, completion_basis="existing_artifact",
                          segments=[path.name for path in converted])
            if failures:
                reused["quality_failures"] = failures
            record["stages"][stage] = reused
            atomic_json(record_path, record)
            print(f"REUSE {name}: {stage}", flush=True)
            continue
        if stage in ("blur", "annotate", "upload"):
            continue
        record["stages"][stage] = dict(status="running", started_at=now(),
                                      attempts=previous.get("attempts", 0) + 1)
        atomic_json(record_path, record)
        print(f"{name}: {stage}", flush=True)
        log = report / (name + "_" + stage + ".log")
        try:
            if stage == "download":
                downloader.download(uri)
            elif stage == "convert":
                converted = run_convert()
                record["stages"][stage]["segments"] = [path.name for path in converted]
            elif stage == "vio":
                if not converted:
                    raise ValueError(f"Convert produced no complete segments: {name}")
                failures = []
                for segment in converted:
                    print(f"{name}: vio {segment.name}", flush=True)
                    vio_result = run_logged_stage("vio", args, raw, log, segment)
                    if vio_result and vio_result.get("status") == "failed_quality":
                        failures.append(dict(segment=segment.name,
                                              reasons=vio_result.get("reasons") or []))
                        print(f"{name}: vio quality failed, continue {segment.name}", flush=True)
                record["stages"][stage]["segments"] = [path.name for path in converted]
                if failures:
                    record["stages"][stage]["quality_failures"] = failures
            elif stage == "load":
                run_load(converted)
            record["stages"][stage].update(status="done", finished_at=now())
        except Exception as error:
            return fail(stage, error, log)
        atomic_json(record_path, record)
    if not converted:
        raise ValueError(f"Convert produced no complete segments: {name}")
    failed = publish_segments(converted)
    if failed is not None:
        return failed
    record.update(status="done", finished_at=now())
    atomic_json(record_path, record)
    if args.delete_local:
        cleanup_episode(raw, converted, args, record, record_path)
    return record


def published_vio(segment):
    """Return a finished trajectory result when the pose has already been published."""
    pose = segment / "data/chunk-000/episode_000000/observation.relative_head_pose.parquet"
    selection_path = segment / "vio/chunk-000/episode_000000/fallback_selection.json"
    if not pose.is_file() or not selection_path.is_file():
        return None
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    attempts = [item for item in selection.get("attempts") or [] if isinstance(item, dict)]
    if not attempts or attempts[-1].get("status") not in ("done", "failed_quality"):
        return None
    quality = attempts[-1].get("quality") or {}
    return dict(status=attempts[-1]["status"], reasons=list(quality.get("reasons") or []),
                reused=True)


def vio_log_result(log, segment):
    """Read the last trajectory result for this segment from the stage log."""
    found = None
    prefix = str(segment)
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        episode = item.get("episode")
        if isinstance(episode, str) and episode.startswith(prefix) and item.get("status"):
            quality = item.get("quality") or {}
            found = dict(status=item["status"], reasons=list(quality.get("reasons") or []),
                         error=item.get("error"))
    return found


def annotation_credentials():
    """Resolve the Qwen endpoint without storing it in the repository."""
    names = ("DASHSCOPE_API_KEY", "DASHSCOPE_BASE_URL")
    values = {name: os.environ.get(name, "").strip() for name in names}
    path = Path.home() / ".config/aiouzhineng/annotate.env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip().strip("'\"" )
            if key in values and not values[key]:
                values[key] = value
    missing = [name for name in names if not values[name]]
    if missing:
        raise ValueError("Set " + " and ".join(missing) + f", or write them to {path}")
    return values


def run_logged_stage(stage, args, source, log, segment=None):
    log.parent.mkdir(parents=True, exist_ok=True)
    if stage == "convert":
        values = [args.python, REPO / "third_party/Multi-Frequency-LeRobot/format_convert/aiou/convert_aiou.py",
                  "--source", source, "--output-dir", args.output_root / args.batch_id, "--ffmpeg", args.ffmpeg]
    elif stage == "blur":
        values = [args.python, "-m", "humancoin_datasets.video_privacy_blur.base",
                  "--root", segment, "--device", args.blur_device, "--weights", args.face_weights,
                  "--state-dir", args.report_root / "privacy_blur", "--threads", args.blur_threads]
    elif stage == "vio":
        existing = published_vio(segment)
        if existing is not None:
            print(f"REUSE {segment.name}: vio {existing['status']}", flush=True)
            return existing
        # Keep Kalibr yamls available for other tools; Basalt also reads cam_imu from them.
        sys.path.insert(0, str(REPO / "third_party/Multi-Frequency-LeRobot"))
        from format_convert.aiou.convert_aiou import ensure_vio_calibration
        ensure_vio_calibration(segment, source)
        work = args.report_root / "basalt_work" / args.batch_id / segment.name
        values = [args.python, "-m", "humancoin_datasets.lerobot_basalt_vio.run_segment",
                  "--segment", segment, "--out", work, "--publish-segment", segment,
                  "--raw-mcap", source / "dataset.mcap", "--threads", args.basalt_threads]
    else:
        values = [args.python, REPO / "third_party/argus/review/base/run.py",
                  "--data", segment / VIDEO, "--output", segment / ANNOTATION,
                  "--model", args.model, "--sample-fps", args.sample_fps, "--cap", "0"]
    environment = None
    if stage == "annotate":
        environment = os.environ.copy()
        environment.pop("XMSXB_API_KEY", None)
        environment.update(args.annotation_env)
    with log.open("a", encoding="utf-8") as stream:
        completed = subprocess.run([str(value) for value in values], cwd=REPO, env=environment,
                                   stdout=stream, stderr=subprocess.STDOUT)
    if stage != "vio":
        if completed.returncode:
            raise subprocess.CalledProcessError(completed.returncode, values)
        return None
    result = vio_log_result(log, segment)
    if result and result["status"] == "failed_quality":
        return result
    if completed.returncode == 2:
        # Basalt published a pose but marked the track unstable.
        return result or dict(status="failed_quality", reasons=["basalt_unstable"])
    if completed.returncode:
        message = (result or {}).get("error") or f"VIO exited {completed.returncode}"
        raise RuntimeError(message)
    return result or dict(status="done", reasons=[])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True, type=batch_name)
    parser.add_argument("--source", default="ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/aiouzhineng/")
    parser.add_argument("--destination", default="ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/aiouzhineng/aiouzhineng_humancoin/")
    parser.add_argument("--raw-root", type=Path, default=Path.home() / "data/aiouzhineng")
    parser.add_argument("--output-root", type=Path, default=Path.home() / "data/aiouzhineng_humancoin")
    parser.add_argument("--report-root", type=Path, default=Path.home() / "data/aiouzhineng_pipeline")
    parser.add_argument("--ks3-tool", type=Path, default=Path.home() / ".config/ks3/ks3util")
    parser.add_argument("--ks3-config", type=Path, default=Path.home() / ".config/ks3/config")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--ffmpeg", default="/usr/bin/ffmpeg")
    parser.add_argument("--face-weights", type=Path, default=Path.home() / "data/models/yolov8n-face.pt")
    parser.add_argument("--blur-device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--blur-threads", type=int, default=4)
    parser.add_argument("--openvins-root", type=Path, default=REPO / "third_party/open_vins")
    parser.add_argument("--basalt-threads", type=int, default=8)
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument("--sample-fps", type=float, default=1)
    parser.add_argument("--jobs", type=int, default=64)
    parser.add_argument("--workers", type=int, default=1,
                        help="Concurrent episodes. Each episode is converted and tracked, then checked, annotated, and uploaded one segment at a time")
    parser.add_argument("--limit", type=int, help="Process only the first N episodes of this batch")
    cleanup = parser.add_mutually_exclusive_group()
    cleanup.add_argument("--delete-local", dest="delete_local", action="store_true",
                         help="Delete this episode's local raw data and converted segments after verified upload")
    cleanup.add_argument("--keep-local", dest="delete_local", action="store_false",
                         help="Keep local episode data after upload (default)")
    parser.set_defaults(delete_local=False)
    args = parser.parse_args(argv)
    if (args.jobs < 1 or args.workers < 1 or args.blur_threads < 1 or args.basalt_threads < 1 or (args.limit is not None and args.limit < 1)
            or not math.isfinite(args.sample_fps) or args.sample_fps <= 0):
        parser.error("jobs, workers, blur-threads, limit and sample-fps must be positive")
    args.face_weights = args.face_weights.expanduser()
    args.openvins_root = args.openvins_root.expanduser()
    for name in ("raw_root", "output_root", "report_root"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.source, args.destination = prefix(args.source), prefix(args.destination)
    try:
        args.annotation_env = annotation_credentials()
    except ValueError as error:
        parser.error(str(error))
    report = args.report_root / args.batch_id
    with batch_lock(report / ".lock"):
        client = KS3(args.ks3_tool, args.ks3_config)
        import tempfile
        with tempfile.TemporaryDirectory(dir=report) as temporary:
            csv = Path(temporary) / (args.batch_id + ".csv")
            uri = args.source + "batch_csv/" + csv.name
            client.copy(uri, str(csv))
            matches = [item for item in client.objects(uri) if item["uri"] == uri]
            if len(matches) != 1 or matches[0]["size"] != csv.stat().st_size:
                raise ValueError("Batch CSV size verification failed")
            paths = read_batch(csv)
            if args.limit is not None:
                paths = paths[:args.limit]
            csv.replace(report / csv.name)
        results = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process_episode, uri, args, client, report): uri for uri in paths}
            for future in as_completed(futures):
                uri = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    result = dict(episode=uri.rstrip("/").rsplit("/", 1)[-1],
                                  status="skipped", failure=dict(stage="pipeline", error=str(error)),
                                  error=str(error))
                    atomic_json(report / (result["episode"] + "_error.json"), result)
                    print(f'SKIP {result["episode"]}: pipeline: {error}', flush=True)
                row = skipped_row(args.batch_id, result)
                if row:
                    append_error(args.report_root, row)
                results.append(result)
                atomic_json(report / "summary.json", dict(
                    batch=args.batch_id, total=len(paths), processed=len(results),
                    done=sum(r["status"] == "done" for r in results),
                    skipped=sum(r["status"] != "done" for r in results), results=results))
        skipped = sum(result["status"] != "done" for result in results)
        if skipped:
            print(f"Skipped {skipped} episodes. Recorded in {args.report_root / 'errors.jsonl'}", flush=True)
        try:
            publish_completed_csv(client, report, args.batch_id, args.source, paths, results)
        except Exception as error:
            print(f"Completed CSV upload failed: {error}", flush=True)
            return 1
        return int(bool(skipped))


if __name__ == "__main__":
    raise SystemExit(main())
