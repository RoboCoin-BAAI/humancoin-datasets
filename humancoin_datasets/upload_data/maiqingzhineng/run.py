"""Upload processed Maiqingzhineng clips grouped by area and common task.

``--batch-dir`` may be one clip directory, or a batch whose children are
``{session}_{clip}`` directories. Each clip is published at
``{destination}/l1_{area}_{common_task_name}_{width}x{height}_{fps}fps_{views}views/l1_{area}_{task_name}_{session}_{clip}/``.
Resolution and the left-video check come from
``observation.images.head_left_rectified``. The ``fps`` in that directory is the top-level value in ``meta/info.json``.
Conversion writes that value as 30. ``views`` counts video features.
The clip directory is one flat folder, not ``{session}/{clip}``.
After the batch upload, successful clips are recorded in
``final_batch_csv/batch_XXXXXXX.csv``: the original clip URI comes from that
batch's inventory CSV, and the final URI is the published dataset.
"""

import argparse
import json
import math
from pathlib import Path
import re
import tempfile

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.maiqingzhineng.download import read_clip_batch
from humancoin_datasets.download_data.maiqingzhineng.inventory import (
    CLIP_NAME, SESSION_NAME, local_directory_name, split_local_directory_name)
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix
from humancoin_datasets.upload_data.maiqingzhineng.check_load import validate_dataset_load
from humancoin_datasets.upload_data.maiqingzhineng.final_batches import publish
from humancoin_datasets.annotation_tasks import sync_task


SOURCE = "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/maiqingzhineng/"


LABEL = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*\Z")
CAMERA = "observation.images.head_left_rectified"
UPLOAD_EXCLUDE = ("annotation/argus", "calibrations/source_geometry.json")


def default_tool():
    server = Path("/opt/ks3/ks3util-2.18")
    return server if server.is_file() else Path.home() / "Documents/ks3_internal/ks3util-2.18"


def default_config():
    server = Path("/opt/ks3/ks3util-config-team")
    return server if server.is_file() else Path.home() / "Documents/ks3_internal/ks3util-config-pwm"


def clip_directories(session):
    if session.is_symlink():
        raise ValueError(f"Session must not be a symlink: {session}")
    clips = []
    for path in session.iterdir():
        if not CLIP_NAME.fullmatch(path.name):
            continue
        if path.is_symlink() or not path.is_dir():
            raise ValueError(f"Clip must be a real directory: {path}")
        clips.append(path)
    return sorted(clips)


def dataset_identity(dataset):
    flat = split_local_directory_name(dataset.name)
    if flat:
        return flat
    session = dataset.parent.name
    if CLIP_NAME.fullmatch(dataset.name) and SESSION_NAME.fullmatch(session):
        return session, dataset.name
    raise ValueError(f"Refusing to publish an unexpected dataset path: {dataset}")


def datasets(batch):
    batch = Path(batch)
    if (batch / "meta/info.json").is_file():
        if batch.is_symlink():
            raise ValueError(f"Dataset must not be a symlink: {batch}")
        return [batch]
    if SESSION_NAME.fullmatch(batch.name):
        clips = clip_directories(batch)
        if not clips:
            raise ValueError(f"Session contains no stereo clips: {batch}")
        return clips
    flat, sessions = [], []
    for path in sorted(batch.iterdir()):
        if not path.is_dir() or path.name.startswith("."):
            continue
        if path.is_symlink():
            raise ValueError(f"Dataset must not be a symlink: {path}")
        if split_local_directory_name(path.name) and (path / "meta/info.json").is_file():
            flat.append(path)
        elif SESSION_NAME.fullmatch(path.name):
            sessions.append(path)
    if flat and sessions:
        raise ValueError(f"Batch mixes flat clips and session directories: {batch}")
    if flat:
        return flat
    found = []
    for session in sessions:
        clips = clip_directories(session)
        if not clips:
            raise ValueError(f"Session contains no stereo clips: {session}")
        found.extend(clips)
    if not found:
        raise ValueError(f"No Maiqingzhineng datasets found: {batch}")
    return found


def published_fps(info):
    """Top-level dataset fps written by conversion. Maiqing clips use 30."""
    fps = info.get("fps")
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps < 1:
        raise ValueError(f"Invalid top-level fps: {fps}")
    return int(fps)


def plan(batch, destination):
    batch = Path(batch).expanduser().resolve()
    destination = prefix(destination)
    items = []
    for dataset in datasets(batch):
        annotation = dataset / "annotation/episode_000000_structured.json"
        labels = json.loads(annotation.read_text(encoding="utf-8"))
        area = labels["scene_classification"]["area"]
        task = labels["common_task_name"]
        for value in (area, task):
            if not isinstance(value, str) or not LABEL.fullmatch(value):
                raise ValueError(f"Invalid area or common_task_name in {annotation}")
        if not task.endswith("_task"):
            raise ValueError(f"Expected a common_task_name ending in _task: {annotation}")
        session, clip = dataset_identity(dataset)
        info = json.loads((dataset / "meta/info.json").read_text(encoding="utf-8"))
        camera = info["features"][CAMERA]
        shape = camera.get("shape", [])
        camera_fps = camera.get("fps", info.get("fps"))
        if (camera.get("dtype") != "video" or len(shape) != 3
                or any(type(value) is not int or value <= 0 for value in shape[:2])
                or type(camera_fps) not in (int, float) or not math.isfinite(camera_fps) or camera_fps <= 0):
            raise ValueError(f"Invalid left video specification: {dataset}")
        height, width = shape[:2]
        views = sum(feature.get("dtype") == "video" for feature in info["features"].values())
        name = labels.get("task_name")
        if name is None:
            name = "other_task"
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Invalid task_name in {annotation}")
        name = re.sub(r"[\s-]+", "_", name.strip().lower())
        if not LABEL.fullmatch(name):
            raise ValueError(f"Unsafe task_name for directory in {annotation}")
        group = f"l1_{area}_{task}_{width}x{height}_{published_fps(info)}fps_{views}views"
        instance = f"l1_{area}_{name}_{session}_{clip}"
        items.append(dict(local=str(dataset), destination=destination + group + "/"
                          + instance + "/", info=info))
    return items


def batch_id_for(batch_dir, explicit):
    inferred = batch_dir.name if batch_dir.name.startswith("batch_") else batch_dir.parent.name
    return batch_name(explicit or inferred)


def inventory_sources(client, source, batch):
    """Map ``{session}_{clip}`` to the original clip URI listed for this batch."""
    uri = prefix(source) + "batch_csv/" + batch + ".csv"
    with tempfile.TemporaryDirectory() as temporary:
        downloaded = Path(temporary) / (batch + ".csv")
        client.copy(uri, str(downloaded))
        matches = [item for item in client.objects(uri) if item["uri"] == uri]
        if len(matches) != 1 or matches[0]["size"] != downloaded.stat().st_size:
            raise RuntimeError("Batch CSV size verification failed")
        paths = read_clip_batch(downloaded)
    mapping = {}
    for source_uri in paths:
        name = local_directory_name(source_uri)
        if name in mapping:
            raise ValueError(f"Duplicate clip in batch CSV: {name}")
        mapping[name] = source_uri
    return mapping


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path)
    parser.add_argument("--destination", required=True, help="KS3 publication root")
    parser.add_argument("--source", default=SOURCE,
                        help="Original KS3 root containing batch_csv/")
    parser.add_argument("--batch-id", help="Batch ID when batch-dir is not named batch_XXXXXXX")
    parser.add_argument("--ks3-tool", type=Path, default=default_tool())
    parser.add_argument("--ks3-config", type=Path, default=default_config())
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        batch = batch_id_for(args.batch_dir, args.batch_id)
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))
    # Build the whole batch plan before any remote writes.
    items = plan(args.batch_dir, args.destination)
    for item in items:
        print(f'{item["local"]} -> {item["destination"]}', flush=True)
    if args.dry_run:
        return 0
    client = KS3(args.ks3_tool, args.ks3_config)
    report_path = args.batch_dir.expanduser().resolve().with_name(args.batch_dir.name + "_upload.json")
    previous = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    results = [row for row in previous.get("results", [])
               if row.get("status") == "done" and row.get("destination", "").startswith(prefix(args.destination))]
    failed = 0
    for item in items:
        local = Path(item["local"])
        result = dict(local=str(local), destination=item["destination"])
        try:
            sync_task(local)
            item["info"] = json.loads((local / "meta/info.json").read_text(encoding="utf-8"))
            validate_dataset_load(local, "HumanCOIN/" + local.name, item["info"])
            result.update(client.upload_directory(local, item["destination"], recursive_copy=True,
                                                  exclude=UPLOAD_EXCLUDE))
            result["status"] = "done"
        except Exception as error:
            failed += 1
            result.update(status="failed", error=str(error))
        if result["status"] == "done":
            results = [row for row in results if row["local"] != result["local"]]
        elif any(row["local"] == result["local"] and row["status"] == "done" for row in results):
            # A later failed retry does not invalidate an earlier verified upload.
            atomic_json(report_path, dict(results=results, failed=failed, total=len(items)))
            print(json.dumps(result, ensure_ascii=False), flush=True)
            continue
        results.append(result)
        atomic_json(report_path, dict(results=results, failed=failed, total=len(items)))
        print(json.dumps(result, ensure_ascii=False), flush=True)
    done = [row for row in results if row.get("status") == "done"]
    if done:
        mapping = inventory_sources(client, args.source, batch)
        rows = []
        for row in done:
            session, clip = dataset_identity(Path(row["local"]))
            name = session + "_" + clip
            if name not in mapping:
                raise ValueError(f"Uploaded clip is not in {batch}: {name}")
            rows.append((mapping[name], row["destination"]))
        publish(rows, batch, args.destination, report_path.parent / "final_batch_csv", client)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
