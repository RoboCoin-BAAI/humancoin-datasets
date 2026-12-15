"""Upload a processed BodenAI batch grouped by area and common_task_name.

Keeps the Mayi-style group
``l1_{area}_{common_task_name}_{WxH}_{fps}_{views}/`` and leaf prefix
``l1_{area}_{taskname}_``, but the trailing id is the original BodenAI
session segment name ``{session}_N`` (not ``episode_0000000_N``).
Default publication root is under BodenAI/.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.upload_data.bodenai.tasks import sync_task
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix
from humancoin_datasets.upload_data.readme_upload.check_load import validate_dataset_load


SOURCE_PREFIX_DEFAULT = (
    "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/BodenAI/"
)
DESTINATION_DEFAULT = (
    "ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/BodenAI/bodenai_humancoin/"
)
LABEL = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")
SESSION_SEGMENT = re.compile(r"[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*_[0-9]+")


def _sort_key(path: Path):
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name))


def sessions_in(batch):
    """Yield segment directories: either the path itself or ``{session}_N`` children."""
    batch = Path(batch).expanduser().resolve()
    if (batch / "meta/info.json").is_file():
        return [batch]
    found = []
    for path in sorted(batch.iterdir(), key=_sort_key):
        if not path.is_dir() or not (path / "meta/info.json").is_file():
            continue
        if SESSION_SEGMENT.fullmatch(path.name):
            found.append(path)
    if not found:
        raise ValueError(f"No BodenAI segment directories found: {batch}")
    return found


def plan(batch, destination):
    """Plan uploads with group + ``l1_{area}_{taskname}_{session}_N`` leaf."""
    destination = prefix(destination)
    items = []
    for session in sessions_in(batch):
        if session.is_symlink():
            raise ValueError(f"Dataset must not be a symlink: {session}")
        if not SESSION_SEGMENT.fullmatch(session.name):
            raise ValueError(f"Invalid BodenAI segment name: {session.name}")
        annotation = session / "annotation/episode_000000_structured.json"
        labels = json.loads(annotation.read_text(encoding="utf-8"))
        area = labels["scene_classification"]["area"]
        task = labels["common_task_name"]
        for value in (area, task):
            if not isinstance(value, str) or not LABEL.fullmatch(value):
                raise ValueError(f"Invalid area or common_task_name in {annotation}")
        if not task.endswith("_task"):
            raise ValueError(f"Expected a common_task_name ending in _task: {annotation}")
        info = json.loads((session / "meta/info.json").read_text(encoding="utf-8"))
        camera = info["features"]["observation.images.head_left_rectified"]
        shape = camera.get("shape", [])
        fps = camera.get("fps", info.get("fps"))
        if (camera.get("dtype") != "video" or len(shape) != 3
                or any(type(value) is not int or value <= 0 for value in shape[:2])
                or type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0):
            raise ValueError(f"Invalid rectified left video specification: {session}")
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
        group = f"l1_{area}_{task}_{width}x{height}_{fps:g}fps_{views}views"
        leaf = f"l1_{area}_{name}_{session.name}"
        items.append(dict(
            local=str(session),
            destination=destination + group + "/" + leaf + "/",
            info=info,
        ))
    return items


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path)
    parser.add_argument("--destination", default=DESTINATION_DEFAULT,
                        help="KS3 publication root")
    parser.add_argument("--ks3-tool", type=Path, default=Path.home() / ".config/ks3/ks3util")
    parser.add_argument("--ks3-config", type=Path, default=Path.home() / ".config/ks3/config")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--batch-id", help="Batch ID when batch-dir is not named batch_XXXXXXX")
    parser.add_argument("--source-prefix", default=SOURCE_PREFIX_DEFAULT,
                        help="Logical source root recorded in the final path CSV")
    args = parser.parse_args(argv)

    def infer_batch_id(path: Path) -> str | None:
        path = path.expanduser().resolve()
        for candidate in (path, *path.parents):
            name = candidate.name
            if name.startswith("batch_"):
                return name
        return None

    inferred = args.batch_id or infer_batch_id(args.batch_dir)
    if inferred is None:
        raise SystemExit(
            "Could not infer batch id from --batch-dir; pass --batch-id 1 "
            "(or rename the batch directory to batch_0000001 / batch_00001).")
    batch = batch_name(inferred)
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
    done = {row["local"] for row in results}
    for item in items:
        local = Path(item["local"])
        if str(local) in done:
            print(f"REUSE {local}", flush=True)
            continue
        try:
            sync_task(local)
            info = item["info"]
            validate_dataset_load(local, "HumanCOIN/" + local.name, info, mode="sampled")
            result = client.upload_directory(
                local, item["destination"], recursive_copy=True,
                exclude=("annotation/argus",))
            results.append(dict(status="done", local=str(local), batch=batch,
                                source_prefix=prefix(args.source_prefix), **result))
            atomic_json(report_path, dict(batch=batch, results=results))
            print(f"Uploaded {local} -> {item['destination']}", flush=True)
        except Exception as error:
            failed += 1
            results.append(dict(status="failed", local=str(local), batch=batch,
                                error=str(error)))
            atomic_json(report_path, dict(batch=batch, results=results))
            print(f"FAILED {local}: {error}", flush=True)
    print(f"Finished batch {batch}: {len(items) - failed} uploaded, {failed} failed.", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["plan", "sessions_in", "main"]
