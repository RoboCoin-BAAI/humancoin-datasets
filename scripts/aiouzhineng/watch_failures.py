"""Watch a running Aiou batch and clean up after a recorded failure.

The pipeline already writes each skipped episode to
``<report-root>/errors.jsonl`` and to ``batch_*/episode_*.json``
(``identity.source`` is the original KS3 path). This process polls those
records and then:

- convert failed: delete the downloaded raw directory and this episode's
  unfinished convert output
- VIO failed (the episode was skipped): delete raw data, converted segments,
  and Basalt work directories
- annotate failed: delete segment prefixes already uploaded for this episode

It does not take the pipeline lock and does not touch an episode that is
still running.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import sys
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix


EPISODE = re.compile(
    r"episode_[0-9]{5}_[0-9]{4}_[0-9]{2}_[0-9]{2}_[0-9]{2}_[0-9]{2}_[0-9]{2}"
)
SEGMENT = re.compile(EPISODE.pattern + r"_[0-9]+")


def now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def log(message):
    print(f"{now()} {message}", flush=True)


def failed_stage(record):
    failure = record.get("failure") or {}
    stage = failure.get("stage")
    if stage in ("convert", "vio", "annotate"):
        return stage
    for name in ("convert", "vio", "annotate"):
        if (record.get("stages") or {}).get(name, {}).get("status") == "failed":
            return name
    return stage or ""


def remove_local(path, roots, episode):
    """Delete one episode path that stays inside a configured root."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError(f"Refusing symlink: {path}")
    if not path.exists():
        return False
    resolved = path.resolve()
    if resolved in roots or not any(root == resolved or root in resolved.parents for root in roots):
        raise ValueError(f"Refusing path outside episode roots: {resolved}")
    name = resolved.name
    if episode not in name and not name.startswith("." + episode):
        raise ValueError(f"Refusing path that is not this episode: {resolved}")
    shutil.rmtree(resolved)
    return True


def local_targets(args, episode, stage):
    raw_root = (args.raw_root / args.batch_id).resolve()
    output_root = (args.output_root / args.batch_id).resolve()
    work_root = (args.report_root / "basalt_work" / args.batch_id).resolve()
    targets = [raw_root / episode]
    if stage == "convert":
        targets.append(output_root / episode)
    elif stage == "vio":
        targets.append(output_root / episode)
    else:
        return [], []
    roots = [path for path in (raw_root, output_root, work_root) if path.is_dir() or path == raw_root]
    for root in (output_root, work_root):
        if not root.is_dir():
            continue
        for path in root.iterdir():
            name = path.name
            hidden = name.startswith("." + episode)
            segment = SEGMENT.fullmatch(name) is not None and name.startswith(episode + "_")
            work = stage == "vio" and name.startswith(episode)
            if hidden or segment or work:
                targets.append(path)
    # Unique, children before parents so a missing parent is harmless.
    ordered = []
    seen = set()
    for path in sorted(targets, key=lambda item: len(item.as_posix()), reverse=True):
        key = str(path)
        if key not in seen:
            seen.add(key)
            ordered.append(path)
    return ordered, roots


def uploaded_uris(record, destination, episode):
    root = prefix(destination)
    found = []
    upload = (record.get("stages") or {}).get("upload") or {}
    for item in upload.get("result") or []:
        if not isinstance(item, dict):
            continue
        uri = item.get("destination_uri") or item.get("destination")
        if not isinstance(uri, str) or not uri:
            continue
        uri = prefix(uri)
        if uri == root or not uri.startswith(root) or episode not in uri:
            raise ValueError(f"Refusing KS3 cleanup outside this episode: {uri}")
        found.append(uri)
    return found


def remove_remote(client, uri):
    client._run(["rm", "-r", "-f", uri])
    try:
        left = [item for item in client.objects(uri) if item["uri"].startswith(uri)]
    except RuntimeError as error:
        text = str(error)
        if "NoSuch" in text or "404" in text or "not exist" in text.lower():
            return
        raise
    if left:
        raise RuntimeError(f"KS3 prefix still has {len(left)} objects: {uri}")


def cleanup_record(args, record):
    episode = record.get("episode") or ""
    if not EPISODE.fullmatch(episode):
        raise ValueError(f"Unexpected episode name: {episode}")
    stage = failed_stage(record)
    source = (record.get("identity") or {}).get("source") or ""
    error = (record.get("failure") or {}).get("error") or ""
    entry = dict(time=now(), batch=args.batch_id, episode=episode, source=source,
                 stage=stage, error=error, removed_local=[], removed_remote=[])
    if stage in ("convert", "vio"):
        targets, roots = local_targets(args, episode, stage)
        for path in targets:
            if remove_local(path, roots, episode):
                entry["removed_local"].append(str(path))
    elif stage == "annotate":
        client = KS3(args.ks3_tool, args.ks3_config)
        for uri in uploaded_uris(record, args.destination, episode):
            log(f"remove remote {uri}")
            remove_remote(client, uri)
            entry["removed_remote"].append(uri)
    else:
        entry["action"] = "record-only"
    entry["action"] = entry.get("action") or {
        "convert": "delete-download-and-partial-convert",
        "vio": "delete-raw-and-converted",
        "annotate": "delete-uploaded",
    }.get(stage, "record-only")
    return entry


def handle(args, path, record):
    marker = path.with_name(path.stem + ".failure_cleanup.json")
    if marker.is_file():
        return None
    if record.get("status") != "skipped":
        return None
    stage = failed_stage(record)
    if stage in ("convert", "vio", "annotate"):
        entry = cleanup_record(args, record)
    else:
        episode = record.get("episode") or ""
        if not EPISODE.fullmatch(episode):
            raise ValueError(f"Unexpected episode name: {episode}")
        entry = dict(time=now(), batch=args.batch_id, episode=episode,
                     source=(record.get("identity") or {}).get("source") or "",
                     stage=stage, error=(record.get("failure") or {}).get("error") or "",
                     action="record-only", removed_local=[], removed_remote=[])
    names = args.report_root / "failed_episodes.jsonl"
    names.parent.mkdir(parents=True, exist_ok=True)
    with names.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    atomic_json(marker, entry)
    log(f"{entry['action']} {entry['episode']} source={entry['source'] or '-'}")
    return entry


def scan(args):
    report = args.report_root / args.batch_id
    if not report.is_dir():
        return 0
    acted = 0
    for path in sorted(report.glob("episode_*.json")):
        if path.name.endswith(".failure_cleanup.json"):
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            log(f"skip unreadable {path.name}: {error}")
            continue
        try:
            if handle(args, path, record):
                acted += 1
        except Exception as error:
            log(f"cleanup failed {path.name}: {error}")
    return acted


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True, type=batch_name)
    parser.add_argument("--raw-root", type=Path, default=Path.home() / "data/aiouzhineng")
    parser.add_argument("--output-root", type=Path, default=Path.home() / "data/aiouzhineng_humancoin")
    parser.add_argument("--report-root", type=Path, default=Path.home() / "data/aiouzhineng_pipeline")
    parser.add_argument("--destination",
                        default="ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/aiouzhineng/aiouzhineng_humancoin/")
    parser.add_argument("--ks3-tool", type=Path, default=Path.home() / ".config/ks3/ks3util")
    parser.add_argument("--ks3-config", type=Path, default=Path.home() / ".config/ks3/config")
    parser.add_argument("--interval", type=float, default=20)
    parser.add_argument("--once", action="store_true", help="Scan one time and exit")
    args = parser.parse_args(argv)
    if args.interval <= 0:
        parser.error("--interval must be positive")
    for name in ("raw_root", "output_root", "report_root"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.destination = prefix(args.destination)
    lock_path = args.report_root / "failure_watch.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    import fcntl
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another failure watcher holds {lock_path}")
        log(f"watching {args.report_root / args.batch_id}")
        while True:
            scan(args)
            if args.once:
                return 0
            time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
