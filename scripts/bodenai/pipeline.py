"""Process a BodenAI batch with per-session stage records.

Batch CSVs list full session directory URIs under
``ks3://.../BodenAI/batch*/stereo_*/<session>/``. Each unit downloads the
session, converts into ``{session}_K`` segments (120 s / 30 s tail), then
load → annotate → upload one segment at a time.

Upload keeps the Mayi group
``l1_{area}_{common_task_name}_{WxH}_{fps}_{views}/`` and leaf prefix
``l1_{area}_{taskname}_``, but replaces ``episode_0000000_K`` with
``{session}_K``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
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

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.base.run import read_batch
from humancoin_datasets.download_data.BodenAI.run import download_session, session_name_from_uri
from humancoin_datasets.upload_data.bodenai.final_batches import from_records, publish
from humancoin_datasets.upload_data.bodenai.tasks import sync_task
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix
from humancoin_datasets.upload_data.bodenai.run import plan as upload_plan

STAGES = ("download", "convert", "load", "annotate", "upload")
VIDEO = Path("videos/chunk-000/observation.images.head_left_rectified/episode_000000.mp4")
ANNOTATION = Path("annotation/episode_000000_structured.json")
SOURCE_DEFAULT = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/BodenAI/"
CONVERT = REPO / "third_party/Multi-Frequency-LeRobot/format_convert/bodenai/convert_bodenai.py"


def now():
    return datetime.now(timezone.utc).isoformat()


CONVERT_COMPLETE = ".convert_complete.json"


def conversion_complete(converted, segments):
    """True only when the convert manifest names exactly the segments on disk."""
    path = converted / CONVERT_COMPLETE
    if not path.is_file() or not segments:
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    names = data.get("segments") if isinstance(data, dict) else None
    if (not isinstance(names, list) or data.get("session") != converted.name
            or data.get("count") != len(segments)
            or any(not isinstance(name, str) for name in names)
            or len(names) != len(set(names))):
        return False
    return set(names) == {segment.name for segment in segments}


def recorded_convert_matches(previous, segments):
    """Trust a finished convert record that was not inferred from a partial dir."""
    names = [segment.name for segment in segments]
    return (bool(names)
            and previous.get("status") == "done"
            and previous.get("completion_basis") != "existing_artifact"
            and previous.get("segments") == names)


def discard_convert_output(converted, args, session):
    batch = (args.output_root / args.batch_id).resolve()
    if converted.is_symlink():
        raise ValueError(f"Unsafe convert cleanup path: {converted}")
    if not converted.exists():
        return
    if converted.resolve().parent != batch or converted.name != session:
        raise ValueError(f"Unsafe convert cleanup path: {converted}")
    shutil.rmtree(converted)


def segment_dirs(converted):
    """Segments are ``{session}_{n}`` under the converted session directory."""
    if not converted.is_dir():
        return []
    prefix = converted.name + "_"
    found = []
    for path in converted.iterdir():
        if not path.is_dir() or not (path / "meta/info.json").is_file():
            continue
        if not path.name.startswith(prefix):
            continue
        suffix = path.name[len(prefix):]
        if not suffix.isdigit() or int(suffix) < 1:
            continue
        found.append(path)
    return sorted(found, key=lambda path: int(path.name.rsplit("_", 1)[-1]))


def sample_segments(segments):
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


def cleanup_session(raw, converted, args, record, record_path, *, require_upload=True):
    """Delete local raw/converted trees for a session.

    Success path requires verified upload. Failure path passes
    ``require_upload=False`` so skipped sessions do not keep filling disk.
    """
    if require_upload and record["stages"]["upload"].get("status") != "done":
        raise ValueError("Cleanup requires a verified upload")
    targets = ((raw, args.raw_root / args.batch_id),
               (converted, args.output_root / args.batch_id))
    for path, batch in targets:
        if path.is_symlink() or path.resolve().parent != batch.resolve():
            raise ValueError(f"Unsafe session cleanup path: {path}")
        if path.name != record["episode"]:
            raise ValueError(f"Cleanup session mismatch: {path}")
    record["cleanup"] = dict(
        status="running", started_at=now(),
        reason="upload_done" if require_upload else "failed_or_skipped")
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
    candidates = (
        Path.home() / ".config/bodenai/annotate.env",
        Path.home() / ".config/mayi/annotate.env",
        Path.home() / ".config/aiouzhineng/annotate.env",
    )
    for candidate in candidates:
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
        raise ValueError(
            "Set " + " and ".join(missing) +
            f", or write them to {candidates[0]} (or mayi/aiouzhineng annotate.env)")
    return values


def run_convert(args, raw, converted, stream):
    values = [args.python, CONVERT,
              "--source", raw, "--output-dir", converted, "--ffmpeg", args.ffmpeg]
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


def abort_session(name, raw, converted, record_path, args, error):
    """Mark an escaped failure skipped and delete its local data."""
    record = None
    if record_path.is_file():
        try:
            loaded = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            loaded = None
        if isinstance(loaded, dict):
            record = loaded
    if record is None:
        record = dict(episode=name, stages={stage: {"status": "pending"} for stage in STAGES})
    record["episode"] = name
    stages = record.get("stages")
    if not isinstance(stages, dict):
        stages = {}
        record["stages"] = stages
    upload_done = (stages.get("upload") or {}).get("status") == "done"
    if upload_done:
        record["status"] = "done"
        record["cleanup_error"] = str(error)
        atomic_json(record_path, record)
        print(f"CLEANUP {name}: upload already done; retry local delete: {error}", flush=True)
    else:
        stage = "pipeline"
        for candidate in STAGES:
            if (stages.get(candidate) or {}).get("status") == "running":
                stage = candidate
                break
        if stage in STAGES:
            current = stages.get(stage)
            if not isinstance(current, dict):
                current = {}
                stages[stage] = current
            current.update(status="failed", finished_at=now(), error=str(error))
        record.update(status="skipped", failure=dict(stage=stage, error=str(error)))
        atomic_json(record_path, record)
        print(f"SKIP {name}: {stage}: {error}", flush=True)
    if args.delete_local:
        try:
            cleanup_session(raw, converted, args, record, record_path,
                            require_upload=upload_done)
            print(f"CLEANUP {name}: removed local raw/converted", flush=True)
        except Exception as cleanup_error:
            print(f"CLEANUP {name}: failed: {cleanup_error}", flush=True)
    return record


def process_session(uri, args, client, report):
    name = session_name_from_uri(uri)
    raw = args.raw_root / args.batch_id / name
    converted = args.output_root / args.batch_id / name
    record_path = report / (name + ".json")
    try:
        return _run_session(uri, args, client, report)
    except Exception as error:
        return abort_session(name, raw, converted, record_path, args, error)


def _run_session(uri, args, client, report):
    from humancoin_datasets.upload_data.readme_upload.check_load import validate_dataset_load

    name = session_name_from_uri(uri)
    raw = args.raw_root / args.batch_id / name
    converted = args.output_root / args.batch_id / name
    record_path = report / (name + ".json")
    identity = dict(source=prefix(uri), raw=str(raw), output=str(converted),
                    destination=args.destination, model=args.model, sample_fps=args.sample_fps,
                    dataset_source=args.dataset_source)
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    record = json.loads(record_path.read_text()) if record_path.exists() else dict(
        episode=name, identity=identity, identity_hash=identity_hash,
        stages={stage: {"status": "pending"} for stage in STAGES})
    for stage in STAGES:
        record["stages"].setdefault(stage, {"status": "pending"})
    if args.rerun:
        # These sessions are upload=done only because several of them shared
        # one episode_* object. Reusing that record would keep the wrong bytes.
        for stage in ("load", "annotate", "upload"):
            record["stages"][stage] = {"status": "pending", "rerun": True}
        record["status"] = "pending"
        record.pop("failure", None)
        atomic_json(record_path, record)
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
            cleanup_session(raw, converted, args, record, record_path)
        record["status"] = "done"
        atomic_json(record_path, record)
        print(f"REUSE {name}: already uploaded", flush=True)
        return record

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
        if args.delete_local:
            try:
                cleanup_session(raw, converted, args, record, record_path,
                                require_upload=False)
                print(f"CLEANUP {name}: removed local raw/converted after failure",
                      flush=True)
            except Exception as cleanup_error:
                print(f"CLEANUP {name}: failed: {cleanup_error}", flush=True)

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
            download_session(args, uri, raw)
            mark_done("download")
        except Exception as error:
            mark_failed("download", error)
            return record

    previous = record["stages"]["convert"]
    segments = segment_dirs(converted)
    complete = (conversion_complete(converted, segments)
                or recorded_convert_matches(previous, segments))
    if complete and previous.get("status") == "done":
        print(f"REUSE {name}: convert ({len(segments)} segments)", flush=True)
    elif complete:
        record["stages"]["convert"] = dict(
            previous, status="done", reused=True,
            completion_basis="convert_complete",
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
            if converted.exists():
                print(f"{name}: discard incomplete convert output", flush=True)
                discard_convert_output(converted, args, name)
            with log.open("a", encoding="utf-8") as stream:
                run_convert(args, raw, converted, stream)
            segments = segment_dirs(converted)
            if not conversion_complete(converted, segments):
                raise ValueError(f"Convert finished without a complete manifest: {name}")
            mark_done("convert", segments=[path.name for path in segments])
        except Exception as error:
            mark_failed("convert", error, log)
            return record

    segments = segment_dirs(converted)
    if not conversion_complete(converted, segments) and not recorded_convert_matches(
            record["stages"]["convert"], segments):
        mark_failed("convert", f"Convert produced no complete segments: {name}")
        return record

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
                exclude=("annotation/argus",), force=args.rerun)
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
        cleanup_session(raw, converted, args, record, record_path)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True, type=batch_name)
    parser.add_argument("--source", default=SOURCE_DEFAULT + "batch_csv/",
                        help="KS3 prefix that contains batch_XXXXXXX.csv")
    parser.add_argument("--dataset-source", default=SOURCE_DEFAULT,
                        help="BodenAI KS3 root")
    parser.add_argument("--destination",
                        default=SOURCE_DEFAULT + "bodenai_humancoin/")
    parser.add_argument("--raw-root", type=Path, default=Path.home() / "data/BodenAI")
    parser.add_argument("--output-root", type=Path, default=Path.home() / "data/BodenAI_humancoin")
    parser.add_argument("--report-root", type=Path, default=Path.home() / "data/BodenAI_pipeline")
    parser.add_argument(
        "--ks3-tool", type=Path,
        default=Path("/opt/ks3/ks3util-2.18")
        if Path("/opt/ks3/ks3util-2.18").is_file()
        else Path.home() / ".config/ks3/ks3util")
    parser.add_argument(
        "--ks3-config", type=Path,
        default=Path("/opt/ks3/ks3util-config-team")
        if Path("/opt/ks3/ks3util-config-team").is_file()
        else Path.home() / ".config/ks3/config")
    _default_python = (
        "/opt/ego/bin/python" if Path("/opt/ego/bin/python").is_file()
        else str(Path.home() / "anaconda3/envs/ego/bin/python")
        if (Path.home() / "anaconda3/envs/ego/bin/python").is_file()
        else sys.executable
    )
    parser.add_argument(
        "--python",
        default=_default_python,
        help="Python for convert/annotate subprocesses")
    parser.add_argument(
        "--ffmpeg",
        default="/opt/ego/bin/ffmpeg" if Path("/opt/ego/bin/ffmpeg").is_file()
        else "/usr/bin/ffmpeg")
    parser.add_argument("--model", default="qwen3.7-plus")
    parser.add_argument("--sample-fps", type=float, default=1)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Process only the first N sessions of this batch")
    parser.add_argument("--only-sources", type=Path,
                        help="Process only session URIs listed in this file")
    parser.add_argument("--expect-count", type=int,
                        help="Fail the batch unless --only-sources matches this many URIs")
    parser.add_argument("--rerun", action="store_true",
                        help="Reprocess listed sessions even when upload is already done")
    cleanup = parser.add_mutually_exclusive_group()
    cleanup.add_argument("--delete-local", dest="delete_local", action="store_true",
                         help="Delete local session data after upload and after failure (default)")
    cleanup.add_argument("--keep-local", dest="delete_local", action="store_false",
                         help="Keep local session data after upload")
    parser.set_defaults(delete_local=True)
    parser.add_argument("--prepare-batches", action="store_true",
                        help="Generate and upload missing batch inventories before processing")
    args = parser.parse_args(argv)
    if (args.jobs < 1 or args.workers < 1
            or (args.limit is not None and args.limit < 1)
            or (args.expect_count is not None and args.expect_count < 1)
            or not math.isfinite(args.sample_fps) or args.sample_fps <= 0):
        parser.error("jobs, workers, limit and sample-fps must be positive")
    if args.rerun and args.only_sources is None:
        parser.error("--rerun requires --only-sources so completed sessions are not reset")
    if args.only_sources is not None:
        args.only_sources = args.only_sources.expanduser().resolve()
        if not args.only_sources.is_file():
            parser.error(f"--only-sources is not a file: {args.only_sources}")
    for name in ("raw_root", "output_root", "report_root"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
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
                    [args.python, "-m", "humancoin_datasets.download_data.BodenAI.inventory",
                     "--source", args.dataset_source, "--ks3-tool", args.ks3_tool,
                     "--ks3-config", args.ks3_config, "--output-dir", batches],
                    cwd=REPO, check=True)
            subprocess.run(
                [args.python, "-m", "humancoin_datasets.upload_data.base.upload_batches",
                 "--csv-dir", batches, "--destination", args.dataset_source,
                 "--ks3-tool", args.ks3_tool, "--ks3-config", args.ks3_config],
                cwd=REPO, check=True)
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
        if args.only_sources is not None:
            wanted = {prefix(line.strip()) for line in args.only_sources.read_text(encoding="utf-8").splitlines() if line.strip()}
            paths = [item for item in paths if prefix(item) in wanted]
            print(f"{args.batch_id}: {len(paths)} sessions selected for processing", flush=True)
            if args.expect_count is not None and len(paths) != args.expect_count:
                raise ValueError(
                    f"{args.batch_id}: expected {args.expect_count} listed sessions, matched {len(paths)}")
        if args.limit is not None:
            paths = paths[: args.limit]
        results = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process_session, uri, args, client, report): uri for uri in paths}
            for future in as_completed(futures):
                uri = futures[future]
                try:
                    result = future.result()
                except Exception as error:
                    name = session_name_from_uri(uri)
                    result = abort_session(
                        name, args.raw_root / args.batch_id / name,
                        args.output_root / args.batch_id / name,
                        report / (name + ".json"), args, error)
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
