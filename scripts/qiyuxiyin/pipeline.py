"""Process a qiyuxiyin batch with per-unit stage records and upload gating.

A batch CSV lists delivered unit directories (``dataset.tar.part-*``). Each unit
is stored under the batch directory. Stages run in order for one unit:

download, convert, load, quality, annotate, vio, upload.

``quality`` is recorded as not configured. Convert unpacks the unit and writes
one HumanCOIN directory per source episode (``{unit}`` or
``{unit}__episode_XXXXXX``), then replaces the supplier camera-IMU record in
``calibrations/cameras.json`` with the fitted per-device values (``cam_imu.py``). Annotation samples each left rectified video at
one frame per second. ``vio`` runs Basalt (``basalt_vio.py``, work files in
``--vio-root``) and publishes ``observation.relative_head_pose(+_status)`` into
each episode that passes the L1 trajectory checks; a Basalt crash fails the
unit. Upload publishes only the episodes that have both head-pose files; the
others are listed under ``skipped_no_pose``, are not uploaded and do not appear
in the final CSV. A unit without any such episode is recorded as ``skipped``
and its local data is kept. Upload publishes those episodes for that unit,
then removes the local raw unit and converted episode directories only after
all episode uploads have been size-checked. When the batch finishes,
successful episodes are written to ``final_batch_csv/batch_XXXXXXX.csv``.
One original unit URI may map to many final episode paths.
"""

import argparse
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cam_imu import patch_episode as patch_cam_imu

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.downloader import KS3Downloader
from humancoin_datasets.download_data.gigaai.inventory import default_config, default_tool
from humancoin_datasets.download_data.qiyuxiyin.download import (
    download_dataset, read_clip_batch, require_archive_parts)
from humancoin_datasets.download_data.qiyuxiyin.inventory import (
    DESTINATION, SOURCE, local_directory_name)
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix
from humancoin_datasets.upload_data.qiyuxiyin.final_batches import from_records, publish
from humancoin_datasets.upload_data.qiyuxiyin.run import (
    UPLOAD_EXCLUDE, plan as upload_plan, unit_id_from_dataset_name)
from humancoin_datasets.annotation_tasks import sync_task

STAGES = ("download", "convert", "load", "quality", "annotate", "vio", "upload")
LEFT_VIDEO = Path("videos/chunk-000/observation.images.head_left_rectified/episode_000000.mp4")
ANNOTATION = Path("annotation/episode_000000_structured.json")
CONVERT = REPO / "third_party/Multi-Frequency-LeRobot/format_convert/qiyuxiyin/convert_qiyuxiyin.py"
BASALT_VIO = Path(__file__).resolve().with_name("basalt_vio.py")
SKIPPED_EPISODES = ".skipped"
HEAD_POSE_FILES = ("observation.relative_head_pose.parquet", "observation.relative_head_pose_status.parquet")


def has_head_pose(episode):
    data = Path(episode) / "data/chunk-000/episode_000000"
    return all((data / name).is_file() for name in HEAD_POSE_FILES)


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


def unit_identity(uri):
    name = local_directory_name(uri)
    if name is None:
        raise ValueError(f"Expected a qiyuxiyin unit: {uri}")
    return name


def expected_episode_names(unit_id, count):
    if count == 1:
        return [unit_id]
    return [f"{unit_id}__episode_{index:06d}" for index in range(count)]


def episode_dirs(output_batch, unit_id):
    """Converted episode directories that belong to one delivered unit."""
    output_batch = Path(output_batch)
    exact = output_batch / unit_id
    found = []
    if exact.is_dir() and (exact / "meta/info.json").is_file():
        found.append(exact)
    prefix_name = unit_id + "__episode_"
    for path in sorted(output_batch.iterdir()) if output_batch.is_dir() else []:
        if not path.is_dir() or path.name.startswith("."):
            continue
        if path.name.startswith(prefix_name) and (path / "meta/info.json").is_file():
            found.append(path)
    return found


def skipped_markers(output_batch, unit_id):
    """Converter records for this unit's episodes left out for an out-of-range camera rate."""
    names = set(expected_episode_names(unit_id, 1))
    markers = []
    for path in sorted((Path(output_batch) / SKIPPED_EPISODES).glob(unit_id + "*.json")):
        name = path.name[:-len(".json")]
        if name in names or name.startswith(unit_id + "__episode_"):
            markers.append(path)
    return markers


def source_episode_count(raw):
    info = raw / "dataset" / "meta" / "info.json"
    if not info.is_file():
        return None
    count = int(json.loads(info.read_text(encoding="utf-8"))["total_episodes"])
    if count < 1:
        raise ValueError(f"No episodes in {info}")
    return count


def stage_complete(stage, raw, output_batch, unit_id):
    if stage == "download":
        try:
            require_archive_parts(raw)
            return True
        except (RuntimeError, OSError):
            # Missing directories raise FileNotFoundError from Path.iterdir(); treat
            # as incomplete so the download stage can fetch the unit.
            return False
    if stage == "convert":
        count = source_episode_count(raw)
        if count is None:
            return False
        names = expected_episode_names(unit_id, count)
        skipped = {path.name[:-len(".json")] for path in skipped_markers(output_batch, unit_id)}
        return all(name in skipped or (output_batch / name / "meta/info.json").is_file() for name in names)
    if stage == "annotate":
        episodes = episode_dirs(output_batch, unit_id)
        count = source_episode_count(raw)
        if count is None or len(episodes) != count - len(skipped_markers(output_batch, unit_id)):
            return False
        return all((episode / ANNOTATION).is_file() for episode in episodes)
    return False


def cleanup_unit(raw, output_batch, unit_id, args, record, record_path):
    """Remove only this unit's raw directory and converted episode directories."""
    if record["stages"]["upload"].get("status") != "done":
        raise ValueError("Cleanup requires a verified upload")
    raw_batch = args.raw_root / args.batch_id
    converted_batch = args.output_root / args.batch_id
    if raw.is_symlink() or raw.resolve().parent != raw_batch.resolve():
        raise ValueError(f"Unsafe unit cleanup path: {raw}")
    if raw.name != unit_id:
        raise ValueError(f"Cleanup unit mismatch: {raw}")
    if output_batch.is_symlink() or output_batch.resolve() != converted_batch.resolve():
        raise ValueError(f"Unsafe converted batch path: {output_batch}")
    episodes = episode_dirs(output_batch, unit_id)
    for episode in episodes:
        if episode.is_symlink() or episode.resolve().parent != converted_batch.resolve():
            raise ValueError(f"Unsafe episode cleanup path: {episode}")
        if unit_id_from_dataset_name(episode.name) != unit_id:
            raise ValueError(f"Cleanup episode mismatch: {episode}")
    record["cleanup"] = dict(status="running", started_at=now())
    atomic_json(record_path, record)
    if raw.exists():
        shutil.rmtree(raw)
    for episode in episodes:
        if episode.exists():
            shutil.rmtree(episode)
    for marker in skipped_markers(output_batch, unit_id):
        marker.unlink()
    record["cleanup"].update(status="done", finished_at=now(),
                             removed_episodes=[path.name for path in episodes])
    atomic_json(record_path, record)


def run_logged_stage(stage, args, raw, output_batch, unit_id, stream):
    from humancoin_datasets.upload_data.readme_upload.check_load import validate_dataset_load

    if stage == "convert":
        if stage_complete("convert", raw, output_batch, unit_id):
            print(f"REUSE {unit_id}: convert", file=stream, flush=True)
        else:
            print(f"{unit_id}: convert", file=stream, flush=True)
            output_batch.mkdir(parents=True, exist_ok=True)
            command([args.python, CONVERT, "--source", raw, "--output-dir", output_batch,
                     "--ffprobe", args.ffprobe, "--ffmpeg", args.ffmpeg], stream)
        # The converter copies the supplier cam_imu record, which is wrong on every device.
        for episode in episode_dirs(output_batch, unit_id):
            if patch_cam_imu(episode):
                print(f"{episode.name}: fitted cam_imu written", file=stream, flush=True)
        skipped = [json.loads(path.read_text(encoding="utf-8")) for path in skipped_markers(output_batch, unit_id)]
        if skipped:
            print(f"{unit_id}: convert skipped {len(skipped)} episode(s) with an out-of-range camera rate",
                  flush=True)
            return dict(skipped_episodes=[dict(name=Path(item["output"]).name, reason=item["skipped"],
                                               error=item.get("error")) for item in skipped])
        return None
    if stage == "load":
        episodes = episode_dirs(output_batch, unit_id)
        if not episodes:
            raise ValueError(f"No converted episodes for {unit_id}")
        print(f"{unit_id}: load ({len(episodes)} episodes)", file=stream, flush=True)
        for episode in episodes:
            validate_dataset_load(
                episode, "HumanCOIN/" + episode.name,
                json.loads((episode / "meta/info.json").read_text(encoding="utf-8")),
                mode="quick")
        return None
    if stage == "annotate":
        episodes = episode_dirs(output_batch, unit_id)
        if not episodes:
            raise ValueError(f"No converted episodes for {unit_id}")
        for episode in episodes:
            annotation = episode / ANNOTATION
            if annotation.is_file():
                print(f"REUSE {episode.name}: annotate", file=stream, flush=True)
            else:
                print(f"{episode.name}: annotate", file=stream, flush=True)
                annotate = [args.python, REPO / "third_party/argus/review/base/run.py",
                            "--data", episode / LEFT_VIDEO, "--output", annotation,
                            "--model", args.model, "--sample-fps", format(args.sample_fps, "g"),
                            "--cap", "0"]
                if args.retry_once:
                    annotate.append("--retry-once")
                command(annotate, stream)
            sync_task(episode)
        return None
    if stage == "vio":
        return run_vio(args, output_batch, unit_id, stream)
    raise ValueError(f"No logged command for {stage}")


def run_vio(args, output_batch, unit_id, stream):
    from publish_vio import publish

    episodes = episode_dirs(output_batch, unit_id)
    if not episodes:
        raise ValueError(f"No converted episodes for {unit_id}")
    # basalt_vio.py reuses any work directory with summary.json; a crashed run must be redone.
    for episode in episodes:
        summary_path = args.vio_root / episode.name / "summary.json"
        if summary_path.is_file() and json.loads(summary_path.read_text(encoding="utf-8")).get("returncode") != 0:
            shutil.rmtree(summary_path.parent)
    print(f"{unit_id}: vio ({len(episodes)} episodes, Basalt)", file=stream, flush=True)
    arguments = [args.python, "-u", BASALT_VIO, "--output-root", args.vio_root, "--basalt-root", args.basalt_root,
                 "--workers", args.vio_workers, "--threads", args.vio_threads]
    for episode in episodes:
        arguments += ["--episode", episode]
    # Exit code 1 only means some episode did not complete; per-episode summaries decide below.
    subprocess.run([str(value) for value in arguments], cwd=REPO, check=False,
                   stdout=stream, stderr=subprocess.STDOUT)
    problems, counts = [], {}
    for episode in episodes:
        work = args.vio_root / episode.name
        if not (work / "summary.json").is_file():
            problems.append(f"{episode.name}: no Basalt summary")
            continue
        summary = json.loads((work / "summary.json").read_text(encoding="utf-8"))
        if summary.get("returncode") != 0:
            problems.append(f"{episode.name}: basalt_vio returncode {summary.get('returncode')}")
            continue
        if summary.get("status") != "complete":
            status = "not_initialized"
        else:
            status = publish(episode, work)["status"]
        counts[status] = counts.get(status, 0) + 1
        print(f"{episode.name}: vio {status}", file=stream, flush=True)
    if problems:
        raise RuntimeError("; ".join(problems))
    return counts


def process_unit(uri, args, client, report):
    unit = unit_identity(uri)
    raw = args.raw_root / args.batch_id / unit
    output_batch = args.output_root / args.batch_id
    record_path = report / (unit + ".json")
    identity = dict(source=uri, raw=str(raw), output=str(output_batch),
                    destination=args.destination, model=args.model, sample_fps=args.sample_fps,
                    retry_once=bool(args.retry_once), jobs=int(args.jobs))
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else dict(
        unit=unit, local_name=unit, identity=identity, identity_hash=identity_hash,
        stages={stage: {"status": "pending"} for stage in STAGES})
    for stage in STAGES:
        record.setdefault("stages", {}).setdefault(stage, {"status": "pending"})
    if record.get("identity_hash") != identity_hash:
        previous_identity = dict(record.get("identity", {}))
        previous_identity["destination"] = identity["destination"]
        previous_identity.setdefault("retry_once", False)
        previous_identity.setdefault("jobs", identity["jobs"])
        if previous_identity != identity:
            raise ValueError(f"Existing pipeline record has different settings: {record_path}")
        record.update(identity=identity, identity_hash=identity_hash, status="pending")
        record["stages"]["upload"] = dict(status="pending", reason="destination_changed")
        atomic_json(record_path, record)
    if record["stages"]["upload"].get("status") == "done":
        if args.delete_local and raw.exists():
            cleanup_unit(raw, output_batch, unit, args, record, record_path)
        record["status"] = "done"
        atomic_json(record_path, record)
        print(f"REUSE {unit}: already uploaded", flush=True)
        return record
    record["status"] = "running"
    for stage in STAGES:
        previous = record["stages"][stage]
        if stage == "quality":
            record["stages"][stage] = dict(status="not_configured")
            atomic_json(record_path, record)
            continue
        if stage_complete(stage, raw, output_batch, unit):
            if stage == "convert":
                try:
                    for episode in episode_dirs(output_batch, unit):
                        patch_cam_imu(episode)
                except (OSError, ValueError) as error:
                    record["stages"][stage] = dict(status="failed", finished_at=now(), error=str(error), unit=unit)
                    record["status"] = "failed"
                    atomic_json(record_path, record)
                    print(f"FAILED {unit}: {stage}: {error}", flush=True)
                    return record
            record["stages"][stage] = dict(
                previous, status="done", reused=True, completion_basis="existing_artifact", unit=unit)
            atomic_json(record_path, record)
            print(f"REUSE {unit}: {stage}", flush=True)
            continue
        record["stages"][stage] = dict(status="running", started_at=now(),
                                      attempts=previous.get("attempts", 0) + 1, unit=unit)
        atomic_json(record_path, record)
        print(f"{unit}: {stage}", flush=True)
        log = report / (unit + "_" + stage + ".log")
        try:
            if stage == "download":
                raw.parent.mkdir(parents=True, exist_ok=True)
                downloader = KS3Downloader(raw.parent, args.ks3_tool, args.ks3_config, args.jobs)
                download_dataset(uri, downloader, client)
            elif stage == "upload":
                episodes = episode_dirs(output_batch, unit)
                if not episodes:
                    raise ValueError(f"No converted episodes for {unit}")
                posed = [episode for episode in episodes if has_head_pose(episode)]
                skipped = [episode.name for episode in episodes if episode not in posed]
                if not posed:
                    record["stages"][stage].update(status="skipped_no_pose", finished_at=now(),
                                                   result=dict(episodes=[], skipped_no_pose=skipped))
                    record.update(status="skipped", finished_at=now())
                    atomic_json(record_path, record)
                    print(f"SKIP {unit}: upload (no episode has a head pose; local data kept)", flush=True)
                    return record
                uploaded = []
                for episode in posed:
                    sync_task(episode)
                    destination = upload_plan(episode, args.destination)[0]["destination"]
                    result = client.upload_directory(
                        episode, destination, recursive_copy=True, exclude=UPLOAD_EXCLUDE)
                    # upload_directory already returns destination_uri; keep local path only.
                    uploaded.append(dict(result, local=str(episode)))
                record["stages"][stage]["result"] = dict(episodes=uploaded, skipped_no_pose=skipped)
                if skipped:
                    print(f"{unit}: upload skipped {len(skipped)} episode(s) without a head pose", flush=True)
            else:
                with log.open("a", encoding="utf-8") as stream:
                    result = run_logged_stage(stage, args, raw, output_batch, unit, stream)
                if result:
                    record["stages"][stage]["result"] = result
            record["stages"][stage].update(status="done", finished_at=now())
        except Exception as error:
            record["stages"][stage].update(status="failed", finished_at=now(),
                                          error=str(error), log=str(log) if log.exists() else None)
            record["status"] = "failed"
            atomic_json(record_path, record)
            print(f"FAILED {unit}: {stage}: {error}", flush=True)
            return record
        atomic_json(record_path, record)
    record.update(status="done", finished_at=now())
    atomic_json(record_path, record)
    if args.delete_local:
        cleanup_unit(raw, output_batch, unit, args, record, record_path)
    return record


def run_batch(paths, args, client, report):
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_unit, uri, args, client, report): uri for uri in paths}
        for future in as_completed(futures):
            uri = futures[future]
            try:
                result = future.result()
            except Exception as error:
                try:
                    unit = unit_identity(uri)
                    result = dict(unit=unit, status="failed", error=str(error))
                    label = unit
                except ValueError:
                    label = hashlib.sha256(uri.encode()).hexdigest()[:16]
                    result = dict(unit=label, status="failed", error=str(error))
                atomic_json(report / (label + "_error.json"), result)
            results.append(result)
            atomic_json(report / "summary.json", dict(
                batch=args.batch_id, total=len(paths), processed=len(results),
                done=sum(item.get("status") == "done" for item in results), results=results))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True, type=batch_name)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument("--destination", default=DESTINATION)
    parser.add_argument("--raw-root", type=Path, default=Path.home() / "data/qiyuxiyin")
    parser.add_argument("--output-root", type=Path, default=Path.home() / "data/qiyuxiyin_humancoin")
    parser.add_argument("--report-root", type=Path, default=Path.home() / "data/qiyuxiyin_pipeline")
    parser.add_argument("--ks3-tool", type=Path, default=default_tool())
    parser.add_argument("--ks3-config", type=Path, default=default_config())
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument("--sample-fps", type=float, default=1)
    parser.add_argument("--retry-once", action="store_true",
                        help="Pass through to Argus Base: retry a failed paid annotation once")
    parser.add_argument("--workers", type=int, default=1,
                        help="Concurrent units; stages within each unit remain sequential")
    parser.add_argument("--jobs", type=int, default=64,
                        help="KS3 download jobs for each unit archive")
    parser.add_argument("--vio-root", type=Path, default=Path.home() / "data/qiyuxiyin_basalt",
                        help="Basalt work directories (kept after --delete-local)")
    parser.add_argument("--basalt-root", type=Path, default=Path.home() / "Documents/basalt")
    parser.add_argument("--vio-workers", type=int, default=2, help="Basalt episodes in parallel per unit")
    parser.add_argument("--vio-threads", type=int, default=4, help="Threads per Basalt run")
    cleanup = parser.add_mutually_exclusive_group()
    cleanup.add_argument("--delete-local", dest="delete_local", action="store_true",
                         help="Delete local unit data after verified upload (default)")
    cleanup.add_argument("--keep-local", dest="delete_local", action="store_false",
                         help="Keep local unit data after upload")
    parser.set_defaults(delete_local=True)
    args = parser.parse_args(argv)
    if args.workers < 1 or args.jobs < 1 or not math.isfinite(args.sample_fps) or args.sample_fps <= 0:
        parser.error("workers, jobs and sample-fps must be positive")
    if args.vio_workers < 1 or args.vio_threads < 1:
        parser.error("vio-workers and vio-threads must be positive")
    for name in ("raw_root", "output_root", "report_root", "ks3_tool", "ks3_config", "vio_root", "basalt_root"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    from basalt_vio import find_binary
    if find_binary(args.basalt_root) is None:
        parser.error(f"basalt_vio not found under {args.basalt_root}; build Basalt first")
    args.source, args.destination = prefix(args.source), prefix(args.destination)
    report = args.report_root / args.batch_id
    with batch_lock(report / ".lock"):
        client = KS3(args.ks3_tool, args.ks3_config)
        with tempfile.TemporaryDirectory(dir=report) as temporary:
            csv_path = Path(temporary) / (args.batch_id + ".csv")
            uri = args.source + "batch_csv/" + csv_path.name
            client.copy(uri, str(csv_path))
            matches = [item for item in client.objects(uri) if item["uri"] == uri]
            if len(matches) != 1 or matches[0]["size"] != csv_path.stat().st_size:
                raise ValueError("Batch CSV size verification failed")
            paths = read_clip_batch(csv_path)
            csv_path.replace(report / csv_path.name)
        results = run_batch(paths, args, client, report)
        rows = from_records(report)
        if rows:
            publish(rows, args.batch_id, args.destination,
                    args.report_root / "final_batch_csv", client)
        return int(any(result.get("status") not in ("done", "skipped") for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
