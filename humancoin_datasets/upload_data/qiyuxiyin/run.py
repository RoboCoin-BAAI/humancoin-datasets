"""Upload processed qiyuxiyin episodes grouped by area and common task.

``--batch-dir`` may be one converted episode directory, or a batch whose
children are converted episode folders. Conversion writes either
``{unit_id}`` (single-episode units) or ``{unit_id}__episode_XXXXXX``.

Each episode is published at
``{destination}/l1_{area}_{common_task_name}_{width}x{height}_{fps}fps_{views}views/l1_{area}_{task_name}_{local_name}/``.
Resolution comes from ``observation.images.head_left_rectified``. The ``fps``
in that directory is the integer top-level value in ``meta/info.json``.

After upload, ``final_batch_csv/batch_XXXXXXX.csv`` maps each published
episode back to its original unit URI from that batch's inventory CSV. One
original unit URI may appear on multiple rows.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import tempfile

from humancoin_datasets.annotation_tasks import sync_task
from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.gigaai.inventory import default_config, default_tool
from humancoin_datasets.download_data.qiyuxiyin.download import read_clip_batch
from humancoin_datasets.download_data.qiyuxiyin.inventory import (
    DESTINATION,
    SOURCE,
    UNIT_NAME,
    local_directory_name,
)
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix
from humancoin_datasets.upload_data.qiyuxiyin.final_batches import publish
from humancoin_datasets.upload_data.readme_upload.check_load import validate_dataset_load


LABEL = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*\Z")
EPISODE_DATASET = re.compile(
    r"(recording_primary_box-[A-Za-z0-9_-]+__master-\d+)(?:__episode_(\d{6}))?\Z")
CAMERA = "observation.images.head_left_rectified"
UPLOAD_EXCLUDE = ("annotation/argus",)


def unit_id_from_dataset_name(name):
    """Recover the delivered unit id from a converted episode folder name."""
    match = EPISODE_DATASET.fullmatch(str(name))
    if not match:
        raise ValueError(f"Not a qiyuxiyin converted dataset name: {name}")
    return match.group(1)


def is_converted_dataset_name(name):
    return EPISODE_DATASET.fullmatch(str(name)) is not None


def datasets(batch):
    batch = Path(batch)
    if (batch / "meta/info.json").is_file():
        if batch.is_symlink() or not is_converted_dataset_name(batch.name):
            raise ValueError(f"Refusing to publish an unexpected dataset path: {batch}")
        return [batch]
    found = []
    for path in sorted(batch.iterdir()):
        if not path.is_dir() or path.name.startswith("."):
            continue
        if path.is_symlink():
            raise ValueError(f"Dataset must not be a symlink: {path}")
        if is_converted_dataset_name(path.name) and (path / "meta/info.json").is_file():
            found.append(path)
    if not found:
        raise ValueError(f"No qiyuxiyin datasets found: {batch}")
    return found


def published_fps(info):
    """Integer top-level fps written by conversion."""
    fps = info.get("fps")
    if isinstance(fps, bool) or type(fps) not in (int, float) or not math.isfinite(fps) or fps < 1:
        raise ValueError(f"Invalid top-level fps: {fps}")
    if abs(fps - round(fps)) > 1e-6:
        raise ValueError(f"Top-level fps must already be an integer: {fps}")
    return int(round(fps))


def plan(batch, destination):
    batch = Path(batch).expanduser().resolve()
    destination = prefix(destination)
    items = []
    for dataset in datasets(batch):
        annotation = dataset / "annotation/episode_000000_structured.json"
        if not annotation.is_file():
            raise ValueError(f"Missing structured annotation for upload: {annotation}")
        labels = json.loads(annotation.read_text(encoding="utf-8"))
        area = labels["scene_classification"]["area"]
        task = labels["common_task_name"]
        for value in (area, task):
            if not isinstance(value, str) or not LABEL.fullmatch(value):
                raise ValueError(f"Invalid area or common_task_name in {annotation}")
        if not task.endswith("_task"):
            raise ValueError(f"Expected a common_task_name ending in _task: {annotation}")
        if not is_converted_dataset_name(dataset.name):
            raise ValueError(f"Refusing to publish an unexpected dataset path: {dataset}")
        if not UNIT_NAME.fullmatch(unit_id_from_dataset_name(dataset.name)):
            raise ValueError(f"Converted dataset is missing a unit id: {dataset.name}")
        info = json.loads((dataset / "meta/info.json").read_text(encoding="utf-8"))
        camera = info["features"][CAMERA]
        shape = camera.get("shape", [])
        camera_fps = camera.get("fps", info.get("fps"))
        if (camera.get("dtype") != "video" or len(shape) != 3
                or any(type(value) is not int or value <= 0 for value in shape[:2])
                or type(camera_fps) not in (int, float) or not math.isfinite(camera_fps) or camera_fps <= 0):
            raise ValueError(f"Invalid head video specification: {dataset}")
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
        instance = f"l1_{area}_{name}_{dataset.name}"
        items.append(dict(
            local=str(dataset),
            destination=destination + group + "/" + instance + "/",
            unit_id=unit_id_from_dataset_name(dataset.name),
            info=info,
        ))
    return items


def batch_id_for(batch_dir, explicit):
    inferred = batch_dir.name if batch_dir.name.startswith("batch_") else batch_dir.parent.name
    return batch_name(explicit or inferred)


def inventory_sources(client, source, batch):
    """Map a delivered unit id to the original KS3 URI listed for this batch."""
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
        if name is None:
            raise ValueError(f"Inventory row is not a qiyuxiyin unit: {source_uri}")
        if name in mapping:
            raise ValueError(f"Duplicate unit in batch CSV: {name}")
        mapping[name] = source_uri if source_uri.endswith("/") else source_uri.rstrip("/") + "/"
    return mapping


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path)
    parser.add_argument("--destination", default=DESTINATION, help="KS3 publication root")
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
        result = dict(local=str(local), destination=item["destination"], unit_id=item["unit_id"])
        try:
            sync_task(local)
            item["info"] = json.loads((local / "meta/info.json").read_text(encoding="utf-8"))
            validate_dataset_load(local, "HumanCOIN/" + local.name, item["info"])
            result.update(client.upload_directory(local, item["destination"], recursive_copy=True,
                                                  exclude=UPLOAD_EXCLUDE))
            result["status"] = "done"
        except Exception as error:  # noqa: BLE001 - per-dataset upload continues after failures
            failed += 1
            result.update(status="failed", error=str(error))
        if result["status"] == "done":
            results = [row for row in results if row["local"] != result["local"]]
        elif any(row["local"] == result["local"] and row["status"] == "done" for row in results):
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
            unit = row.get("unit_id") or unit_id_from_dataset_name(Path(row["local"]).name)
            if unit not in mapping:
                raise ValueError(f"Uploaded episode unit is not in the batch inventory: {unit}")
            rows.append((mapping[unit], row["destination"]))
        publish(rows, batch, args.destination, report_path.parent / "final_batch_csv", client)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
