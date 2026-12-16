"""Process a Mayi batch with per-episode stage records.

Mayi source on KS3 is one LeRobot v3.0 dataset. Batch CSVs list logical shard URIs
under ``.../mayi/episode_shards/episode_NNNNNNN/``. Each unit downloads the needed
files from the dataset root into a shared local mirror, converts one episode into
aiou-style ``episode_NNNNNNN_K`` segments (120 s / 30 s tail), then
load (spot-check first/middle/last) → annotate → upload one segment at a time.

Does not modify aiouzhineng or jingdong pipelines.
"""

from __future__ import annotations

import argparse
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
from humancoin_datasets.download_data.mayi.run import download_episode_files, episode_index_from_uri
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix
from humancoin_datasets.upload_data.mayi.run import plan as upload_plan
from humancoin_datasets.upload_data.mayi.tasks import sync_task
from humancoin_datasets.upload_data.mayi.final_batches import publish, from_records

STAGES = ("download", "convert", "load", "annotate", "upload")
VIDEO = Path("videos/chunk-000/observation.images.head_left_rectified/episode_000000.mp4")
ANNOTATION = Path("annotation/episode_000000_structured.json")
SEGMENT = re.compile(r"episode_[0-9]{7}_[0-9]+")
SOURCE_DEFAULT = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/mayi/"


def now():
    return datetime.now(timezone.utc).isoformat()


def segment_dirs(converted):
    if not converted.is_dir():
        return []
    found = [path for path in converted.iterdir()
             if path.is_dir() and SEGMENT.fullmatch(path.name)
             and (path / "meta/info.json").is_file()]
    return sorted(found, key=lambda path: int(path.name.rsplit("_", 1)[-1]))


def sample_segments(segments):
    """Spot-check first / middle / last segment (deduped, order preserved)."""
    if not segments:
        return []
    if len(segments) <= 3:
        return list(segments)
    picks = (0, len(segments) // 2, len(segments) - 1)
    seen = set()
    chosen = []
    for index in picks:
        if index in seen:
            continue
        seen.add(index)
        chosen.append(segments[index])
    return chosen


def cleanup_episode(raw, converted, args, record, record_path):
    if record["stages"]["upload"].get("status") != "done":
        raise ValueError("Cleanup requires a verified upload")
    targets = ((raw, args.raw_root / args.batch_id),
               (converted, args.output_root / args.batch_id))
    for path, batch in targets:
        if path.is_symlink() or path.resolve().parent != batch.resolve():
            raise ValueError(f"Unsafe episode cleanup path: {path}")
        if path.name != record["episode"]:
            raise ValueError(f"Cleanup episode mismatch: {path}")
    record["cleanup"] = dict(status="running", started_at=now())
    atomic_json(record_path, record)
    for path, _ in targets:
        if path.exists():
            shutil.rmtree(path)
    record["cleanup"].update(status="done", finished_at=now())
    atomic_json(record_path, record)


@contextmanager
def batch_lock(path):
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def annotation_credentials():
    names = ("DASHSCOPE_API_KEY", "DASHSCOPE_BASE_URL")
    values = {name: os.environ.get(name, "").strip() for name in names}
    path = Path.home() / ".config/mayi/annotate.env"
    fallback = Path.home() / ".config/aiouzhineng/annotate.env"
    for candidate in (path, fallback):
        if not candidate.is_file():
            continue
        for line in candidate.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip().strip("'\"")
            if key in values and not values[key]:
                values[key] = value
    missing = [name for name in names if not values[name]]
    if missing:
        raise ValueError("Set " + " and ".join(missing) +
                         f", or write them to {path} (or {fallback})")
    return values


def run_convert(args, converted, episode_index, stream):
    # convert_mayi writes temps under converted.parent; ensure batch dir exists.
    Path(converted).parent.mkdir(parents=True, exist_ok=True)
    values = [args.python,
              REPO / "third_party/Multi-Frequency-LeRobot/format_convert/mayi/convert_mayi.py",
              "--source", args.source_cache, "--output-dir", converted,
              "--episode-index", episode_index, "--ffmpeg", args.ffmpeg]
    subprocess.run([str(value) for value in values], cwd=REPO, check=True,
                   stdout=stream, stderr=subprocess.STDOUT)


def run_annotate(args, segment, stream):
    values = [args.python, REPO / "third_party/argus/review/base/run.py",
              "--data", segment / VIDEO, "--output", segment / ANNOTATION,
              "--model", args.model, "--sample-fps", args.sample_fps, "--cap", "0",
              "--retry-once"]
    environment = os.environ.copy()
    environment.pop("XMSXB_API_KEY", None)
    environment.update(args.annotation_env)
    subprocess.run([str(value) for value in values], cwd=REPO, check=True, env=environment,
                   stdout=stream, stderr=subprocess.STDOUT)


def process_episode(uri, args, client, report):
    from humancoin_datasets.upload_data.readme_upload.check_load import validate_dataset_load

    name = uri.rstrip("/").rsplit("/", 1)[-1]
    episode_index = episode_index_from_uri(uri)
    raw = args.raw_root / args.batch_id / name
    converted = args.output_root / args.batch_id / name
    record_path = report / (name + ".json")
    identity = dict(source=uri, raw=str(raw), output=str(converted),
                    destination=args.destination, model=args.model, sample_fps=args.sample_fps,
                    dataset_source=args.dataset_source)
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
    if record["stages"]["upload"].get("status") == "done":
        if args.delete_local:
            cleanup_episode(raw, converted, args, record, record_path)
        record["status"] = "done"
        atomic_json(record_path, record)
        print(f"REUSE {name}: already uploaded", flush=True)
        return record

    segments = segment_dirs(converted)
    record["status"] = "running"

    def mark_done(stage, **extra):
        record["stages"][stage].update(status="done", finished_at=now(), **extra)
        atomic_json(record_path, record)

    def mark_failed(stage, error, log=None):
        record["stages"][stage].update(
            status="failed", finished_at=now(), error=str(error),
            log=str(log) if log and Path(log).exists() else None)
        record.update(status="skipped", failure=dict(stage=stage, error=str(error)))
        atomic_json(record_path, record)
        print(f"SKIP {name}: {stage}: {error}", flush=True)

    # download
    previous = record["stages"]["download"]
    if (raw / ".ks3_download.json").is_file() and previous.get("status") == "done":
        print(f"REUSE {name}: download", flush=True)
    elif (raw / ".ks3_download.json").is_file():
        record["stages"]["download"] = dict(
            previous, status="done", reused=True,
            completion_basis="existing_artifact", artifact=str(raw / ".ks3_download.json"))
        atomic_json(record_path, record)
        print(f"REUSE {name}: download", flush=True)
    else:
        record["stages"]["download"] = dict(status="running", started_at=now(),
                                            attempts=previous.get("attempts", 0) + 1)
        atomic_json(record_path, record)
        print(f"{name}: download", flush=True)
        try:
            download_episode_files(args, episode_index, raw)
            mark_done("download")
        except Exception as error:
            mark_failed("download", error)
            return record

    # convert
    previous = record["stages"]["convert"]
    segments = segment_dirs(converted)
    if segments and previous.get("status") == "done":
        print(f"REUSE {name}: convert ({len(segments)} segments)", flush=True)
    elif segments:
        record["stages"]["convert"] = dict(
            previous, status="done", reused=True,
            completion_basis="existing_artifact",
            segments=[path.name for path in segments])
        atomic_json(record_path, record)
        print(f"REUSE {name}: convert ({len(segments)} segments)", flush=True)
    else:
        record["stages"]["convert"] = dict(status="running", started_at=now(),
                                           attempts=previous.get("attempts", 0) + 1)
        atomic_json(record_path, record)
        print(f"{name}: convert", flush=True)
        log = report / (name + "_convert.log")
        try:
            # Interrupted runs can leave an empty episode_* dir and block retry.
            if converted.exists() and not segment_dirs(converted):
                print(f"{name}: remove incomplete convert output {converted}", flush=True)
                shutil.rmtree(converted, ignore_errors=True)
            if converted.exists():
                raise ValueError(f"Incomplete convert output exists: {converted}")
            with log.open("a", encoding="utf-8") as stream:
                run_convert(args, converted, episode_index, stream)
            segments = segment_dirs(converted)
            if not segments:
                raise ValueError(f"Convert produced no complete segments: {name}")
            mark_done("convert", segments=[path.name for path in segments])
        except Exception as error:
            if converted.exists() and not segment_dirs(converted):
                shutil.rmtree(converted, ignore_errors=True)
            mark_failed("convert", error, log)
            return record

    segments = segment_dirs(converted)
    if not segments:
        mark_failed("convert", f"Convert produced no complete segments: {name}")
        return record

    # load: spot-check first / middle / last segment (not every segment)
    previous = record["stages"]["load"]
    if previous.get("status") == "done":
        print(f"REUSE {name}: load", flush=True)
    else:
        checked = sample_segments(segments)
        record["stages"]["load"] = dict(status="running", started_at=now(),
                                        attempts=previous.get("attempts", 0) + 1)
        atomic_json(record_path, record)
        print(f"{name}: load spot-check {len(checked)}/{len(segments)} "
              f"({', '.join(path.name for path in checked)})", flush=True)
        try:
            for segment in checked:
                info = json.loads((segment / "meta/info.json").read_text(encoding="utf-8"))
                validate_dataset_load(segment, "HumanCOIN/" + segment.name, info,
                                     mode="sampled")
            mark_done("load",
                      segments=[path.name for path in segments],
                      checked=[path.name for path in checked],
                      mode="sampled")
        except Exception as error:
            mark_failed("load", error)
            return record

    # annotate + upload one segment at a time (like aiou)
    upload_prev = record["stages"]["upload"]
    done_names = [item for item in upload_prev.get("segments_done") or [] if isinstance(item, str)]
    uploaded = set(done_names)
    results = list(upload_prev.get("result") or [])
    annotate_log = report / (name + "_annotate.log")
    if record["stages"]["annotate"].get("status") != "done" or upload_prev.get("status") != "done":
        record["stages"]["annotate"] = dict(
            status="running", started_at=record["stages"]["annotate"].get("started_at") or now(),
            attempts=record["stages"]["annotate"].get("attempts", 0) + (
                0 if record["stages"]["annotate"].get("status") == "running" else 1))
        record["stages"]["upload"] = dict(
            status="running", started_at=upload_prev.get("started_at") or now(),
            attempts=upload_prev.get("attempts", 0) + (
                0 if upload_prev.get("status") == "running" else 1),
            segments_done=done_names, result=results)
        atomic_json(record_path, record)

    for segment in segments:
        try:
            if segment.name not in uploaded and not (segment / ANNOTATION).is_file():
                print(f"{name}: annotate {segment.name}", flush=True)
                with annotate_log.open("a", encoding="utf-8") as stream:
                    run_annotate(args, segment, stream)
                if not (segment / ANNOTATION).is_file():
                    raise ValueError(f"Annotate produced no annotation: {segment.name}")
            if segment.name in uploaded:
                continue
            print(f"{name}: upload {segment.name}", flush=True)
            sync_task(segment)
            ready = upload_plan(segment, args.destination)
            if len(ready) != 1:
                raise ValueError(f"Upload plan did not return one segment: {segment.name}")
            result = client.upload_directory(
                segment, ready[0]["destination"], recursive_copy=True,
                exclude=("annotation/argus",))
            results.append(dict(segment=segment.name, **result))
            uploaded.add(segment.name)
            done_names = sorted(uploaded, key=lambda item: int(item.rsplit("_", 1)[-1]))
            record["stages"]["upload"].update(segments_done=done_names, result=results)
            atomic_json(record_path, record)
        except Exception as error:
            stage = "annotate" if not (segment / ANNOTATION).is_file() else "upload"
            mark_failed(stage, f"{segment.name}: {error}",
                        annotate_log if stage == "annotate" else None)
            return record

    finished = now()
    names = [path.name for path in segments]
    record["stages"]["annotate"].update(status="done", finished_at=finished, segments=names)
    record["stages"]["upload"].update(
        status="done", finished_at=finished, result=results, segments_done=names)
    record.update(status="done", finished_at=finished)
    atomic_json(record_path, record)
    if args.delete_local:
        cleanup_episode(raw, converted, args, record, record_path)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True, type=batch_name)
    parser.add_argument("--source", default=SOURCE_DEFAULT + "batch_csv/",
                        help="KS3 prefix that contains batch_XXXXXXX.csv")
    parser.add_argument("--dataset-source", default=SOURCE_DEFAULT,
                        help="Mayi LeRobot dataset root on KS3")
    parser.add_argument("--destination",
                        default="ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/mayi/mayi_humancoin/")
    parser.add_argument("--raw-root", type=Path, default=Path.home() / "data/mayi")
    parser.add_argument("--output-root", type=Path, default=Path.home() / "data/mayi_humancoin")
    parser.add_argument("--report-root", type=Path, default=Path.home() / "data/mayi_pipeline")
    parser.add_argument("--source-cache", type=Path, default=Path.home() / "data/mayi/source",
                        help="Shared local mirror of the Mayi dataset root")
    def first_existing(*candidates: Path) -> Path | None:
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def default_python():
        found = first_existing(
            Path("/opt/ego/bin/python"),
            Path.home() / "anaconda3/envs/ego/bin/python",
            Path(sys.executable),
        )
        return str(found or sys.executable)

    def default_ffmpeg():
        found = first_existing(Path("/opt/ego/bin/ffmpeg"), Path("/usr/bin/ffmpeg"))
        if found is not None:
            return str(found)
        which = shutil.which("ffmpeg")
        return which or "/opt/ego/bin/ffmpeg"

    def default_ks3_tool():
        return first_existing(
            Path("/opt/ks3/ks3util-2.18"),
            Path.home() / ".config/ks3/ks3util",
        ) or Path("/opt/ks3/ks3util-2.18")

    def default_ks3_config():
        return first_existing(
            Path("/opt/ks3/ks3util-config-team"),
            Path.home() / ".config/ks3/config",
        ) or Path("/opt/ks3/ks3util-config-team")

    parser.add_argument("--ks3-tool", type=Path, default=default_ks3_tool(),
                        help="ks3util binary (prefers /opt/ks3 on job machines)")
    parser.add_argument("--ks3-config", type=Path, default=default_ks3_config(),
                        help="ks3util config (prefers /opt/ks3 on job machines)")
    parser.add_argument(
        "--python",
        default=default_python(),
        help="Python for convert/annotate subprocesses (prefers /opt/ego/bin/python)")
    parser.add_argument(
        "--ffmpeg",
        default=default_ffmpeg(),
        help="ffmpeg binary (prefers /opt/ego/bin/ffmpeg on job machines)")
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument("--sample-fps", type=float, default=1)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Process only the first N episodes of this batch")
    cleanup = parser.add_mutually_exclusive_group()
    cleanup.add_argument("--delete-local", dest="delete_local", action="store_true",
                         help="Delete local episode data after verified upload (default)")
    cleanup.add_argument("--keep-local", dest="delete_local", action="store_false",
                         help="Keep local episode data after upload")
    parser.set_defaults(delete_local=True)
    parser.add_argument("--prepare-batches", action="store_true",
                        help="Generate and upload missing batch inventories before processing")
    args = parser.parse_args(argv)
    if (args.jobs < 1 or args.workers < 1
            or (args.limit is not None and args.limit < 1)
            or not math.isfinite(args.sample_fps) or args.sample_fps <= 0):
        parser.error("jobs, workers, limit and sample-fps must be positive")
    for name in ("raw_root", "output_root", "report_root", "source_cache"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.ks3_tool = args.ks3_tool.expanduser()
    args.ks3_config = args.ks3_config.expanduser()
    args.ffmpeg = str(Path(args.ffmpeg).expanduser())
    if not Path(args.ffmpeg).is_file():
        parser.error(
            f"ffmpeg not found: {args.ffmpeg} "
            "(job machines use /opt/ego/bin/ffmpeg; do not pass /usr/bin/ffmpeg)")
    if not args.ks3_tool.is_file():
        parser.error(
            f"ks3util not found: {args.ks3_tool} "
            "(job machines use /opt/ks3/ks3util-2.18)")
    if not args.ks3_config.is_file():
        parser.error(
            f"ks3 config not found: {args.ks3_config} "
            "(job machines use /opt/ks3/ks3util-config-team)")
    print(
        f"Mayi tools: python={args.python} ffmpeg={args.ffmpeg} "
        f"ks3-tool={args.ks3_tool} ks3-config={args.ks3_config}",
        flush=True)
    args.source = prefix(args.source)
    args.destination = prefix(args.destination)
    args.dataset_source = prefix(args.dataset_source)
    try:
        args.annotation_env = annotation_credentials()
    except ValueError as error:
        parser.error(str(error))
    report = args.report_root / args.batch_id
    with batch_lock(report / ".lock"):
        client = KS3(args.ks3_tool, args.ks3_config)
        if args.prepare_batches:
            batches = args.raw_root / "batches"
            if not (batches / "inventory.json").exists():
                subprocess.run(
                    [args.python, "-m", "humancoin_datasets.download_data.mayi.inventory",
                     "--source", args.dataset_source, "--ks3-tool", args.ks3_tool,
                     "--ks3-config", args.ks3_config, "--output-dir", batches],
                    cwd=REPO, check=True)
            subprocess.run(
                [args.python, "-m", "humancoin_datasets.upload_data.base.upload_batches",
                 "--csv-dir", batches, "--destination", args.dataset_source,
                 "--ks3-tool", args.ks3_tool, "--ks3-config", args.ks3_config],
                cwd=REPO, check=True)
        import tempfile
        with tempfile.TemporaryDirectory(dir=report) as temporary:
            csv = Path(temporary) / (args.batch_id + ".csv")
            uri = args.source + csv.name
            if not args.source.endswith("batch_csv/"):
                uri = prefix(args.dataset_source) + "batch_csv/" + csv.name
            client.copy(uri, str(csv))
            matches = [item for item in client.objects(uri) if item["uri"] == uri]
            if len(matches) != 1 or matches[0]["size"] != csv.stat().st_size:
                raise ValueError("Batch CSV size verification failed")
            paths = read_batch(csv)
            csv.replace(report / csv.name)
        if args.limit is not None:
            paths = paths[: args.limit]
        results = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process_episode, uri, args, client, report): uri for uri in paths}
            for future in as_completed(futures):
                uri = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    result = dict(episode=uri.rstrip("/").rsplit("/", 1)[-1],
                                  status="failed", error=str(error))
                    atomic_json(report / (result["episode"] + "_error.json"), result)
                results.append(result)
                atomic_json(report / "summary.json", dict(
                    batch=args.batch_id, total=len(paths), processed=len(results),
                    done=sum(r.get("status") == "done" for r in results), results=results))
        rows = from_records(report)
        if rows:
            publish(rows, args.batch_id, args.destination,
                    args.report_root / "final_batch_csv", client)
        return int(any(result.get("status") != "done" for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
