"""Upload converted aiouszhineng episodes grouped by area, task, resolution, fps, and views."""

import argparse
import json
import math
from pathlib import Path
import re

from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix
from humancoin_datasets.upload_data.readme_upload.check_load import validate_dataset_load

EPISODE = re.compile(
    r"episode_[0-9]{5}_[0-9]{4}_[0-9]{2}_[0-9]{2}_[0-9]{2}_[0-9]{2}_[0-9]{2}(?:_[0-9]+)?"
)


def _sort_key(path):
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name))


def sessions_in(batch):
    if (batch / "meta/info.json").is_file():
        return [batch]
    found = []
    for path in batch.iterdir():
        if not path.is_dir() or not EPISODE.fullmatch(path.name):
            continue
        if (path / "meta/info.json").is_file():
            found.append(path)
            continue
        found.extend(child for child in path.iterdir()
                     if child.is_dir() and EPISODE.fullmatch(child.name)
                     and (child / "meta/info.json").is_file())
    if not found:
        raise ValueError(f"No episode directories found: {batch}")
    return sorted(found, key=_sort_key)


def _classify(session, destination):
    """Return one upload item, or an error for this segment alone."""
    if session.is_symlink():
        return None, f"Dataset must not be a symlink: {session}"
    annotation = session / "annotation/episode_000000_structured.json"
    if not annotation.is_file():
        return None, f"Missing classified annotation: {annotation}"
    labels = json.loads(annotation.read_text(encoding="utf-8"))
    area = (labels.get("scene_classification") or {}).get("area")
    task = labels.get("common_task_name")
    for value in (area, task):
        if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", value):
            return None, f"Invalid area or common_task_name in {annotation}"
    if not task.endswith("_task"):
        return None, f"Expected a common_task_name ending in _task: {annotation}"
    # Same fallback as main Jingdong upload: Argus may leave task_name null.
    name = labels.get("task_name")
    if name is None:
        name = "other_task"
    if not isinstance(name, str) or not name.strip():
        return None, f"Invalid task_name in {annotation}"
    name = re.sub(r"[\s-]+", "_", name.strip().lower())
    if not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", name):
        return None, f"Unsafe task_name for directory in {annotation}"
    info_path = session / "meta/info.json"
    if not info_path.is_file():
        return None, f"Missing converted dataset: {info_path}"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    features = info.get("features", {})
    camera = features.get("observation.images.head_left_rectified")
    if not isinstance(camera, dict):
        return None, f"Missing rectified left video feature: {session}"
    shape = camera.get("shape", [])
    fps = camera.get("fps", info.get("fps"))
    if (camera.get("dtype") != "video" or len(shape) != 3
            or any(type(value) is not int or value <= 0 for value in shape[:2])
            or type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0):
        return None, f"Invalid rectified left video specification: {session}"
    views = sum(isinstance(feature, dict) and feature.get("dtype") == "video" and "depth" not in key.lower()
                for key, feature in features.items())
    if views < 1:
        return None, f"No color video views: {session}"
    height, width = shape[:2]
    group = f"l1_{area}_{task}_{width}x{height}_{fps:g}fps_{views}views"
    leaf = f"l1_{area}_{name}_{session.name}"
    item = dict(local=str(session), destination=destination + group + "/" + leaf + "/", info=info)
    return item, None


def plan(batch, destination):
    batch = Path(batch).expanduser().resolve()
    destination = prefix(destination)
    items, errors = [], []
    for session in sessions_in(batch):
        item, error = _classify(session, destination)
        if error:
            errors.append(dict(local=str(session), error=error))
        else:
            items.append(item)
    return items, errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path)
    parser.add_argument("--destination", required=True, help="KS3 publication root")
    parser.add_argument("--ks3-tool", type=Path, default=Path("/opt/ks3/ks3util-2.18"))
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    items, errors = plan(args.batch_dir, args.destination)
    for item in items:
        print(f'{item["local"]} -> {item["destination"]}', flush=True)
    for error in errors:
        print(f'ERROR {error["local"]}: {error["error"]}', flush=True)
    if args.dry_run:
        return int(bool(errors))
    client = KS3(args.ks3_tool, args.ks3_config)
    report_path = args.batch_dir.expanduser().resolve().with_name(args.batch_dir.name + "_upload.json")
    results = [dict(local=error["local"], status="failed", error=error["error"]) for error in errors]
    failed = len(errors)
    for item in items:
        local = Path(item["local"])
        result = dict(local=str(local), destination=item["destination"])
        try:
            validate_dataset_load(local, "HumanCOIN/" + local.name, item["info"])
            result.update(client.upload_directory(local, item["destination"], recursive_copy=True,
                                                  exclude=("annotation/argus", "vio", "vio_zupt",
                                                           "vio_raw", "vio_raw_zupt")))
            result["status"] = "done"
        except Exception as error:
            failed += 1
            result.update(status="failed", error=str(error))
        results.append(result)
        atomic_json(report_path, dict(results=results, failed=failed, total=len(items) + len(errors)))
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
