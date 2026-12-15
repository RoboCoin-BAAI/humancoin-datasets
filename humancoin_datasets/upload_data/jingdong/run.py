"""Upload a processed batch grouped by area and common_task_name."""

import argparse
import json
import math
from pathlib import Path
import re

from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix
from humancoin_datasets.upload_data.readme_upload.check_load import validate_dataset_load
from humancoin_datasets.upload_data.jingdong.tasks import sync_task


def plan(batch, destination, *, episode_pattern=r"instance-[A-Za-z0-9]+"):
    batch = Path(batch).expanduser().resolve()
    destination = prefix(destination)
    sessions = ([batch] if (batch / "meta/info.json").is_file() else
                sorted(path for path in batch.iterdir()
                       if path.is_dir() and re.fullmatch(episode_pattern, path.name)))
    if not sessions:
        raise ValueError(f"No matching episode directories found: {batch}")
    items = []
    for session in sessions:
        if session.is_symlink():
            raise ValueError(f"Dataset must not be a symlink: {session}")
        annotation = session / "annotation/episode_000000_structured.json"
        labels = json.loads(annotation.read_text(encoding="utf-8"))
        area = labels["scene_classification"]["area"]
        task = labels["common_task_name"]
        for value in (area, task):
            if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", value):
                raise ValueError(f"Invalid area or common_task_name in {annotation}")
        if not task.endswith("_task"):
            raise ValueError(f"Expected a common_task_name ending in _task: {annotation}")
        if not re.fullmatch(episode_pattern, session.name):
            raise ValueError(f"Invalid instance name: {session.name}")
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
        if not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", name):
            raise ValueError(f"Unsafe task_name for directory in {annotation}")
        group = f"l1_{area}_{task}_{width}x{height}_{fps:g}fps_{views}views"
        instance = f"l1_{area}_{name}_{session.name}"
        items.append(dict(local=str(session), destination=destination + group +
                          "/" + instance + "/", info=info))
    return items


def main(argv=None, *, episode_pattern=r"instance-[A-Za-z0-9]+",
         source_prefix="ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/jingdong/202611/",
         exclude=("annotation/argus",)):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path)
    parser.add_argument("--destination", required=True, help="KS3 publication root")
    parser.add_argument("--ks3-tool", type=Path, default=Path("/opt/ks3/ks3util-2.18"))
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--batch-id", help="Batch ID when batch-dir is not named batch_XXXXXXX")
    parser.add_argument("--source-prefix", default=source_prefix,
                        help="Original instance root for the final path CSV")
    args = parser.parse_args(argv)
    from humancoin_datasets.download_data.base.batch import batch_name
    inferred = args.batch_dir.name if args.batch_dir.name.startswith('batch_') else args.batch_dir.parent.name
    batch = batch_name(args.batch_id or inferred)
    # Build the whole batch plan before any remote writes.
    items = plan(args.batch_dir, args.destination, episode_pattern=episode_pattern)
    for item in items:
        print(f'{item["local"]} -> {item["destination"]}', flush=True)
    if args.dry_run:
        return 0
    client = KS3(args.ks3_tool, args.ks3_config)
    report_path = args.batch_dir.expanduser().resolve().with_name(args.batch_dir.name + "_upload.json")
    previous = json.loads(report_path.read_text(encoding='utf-8')) if report_path.exists() else {}
    results = [row for row in previous.get('results', [])
               if row.get('status') == 'done' and row.get('destination', '').startswith(prefix(args.destination))]
    failed = 0
    for item in items:
        local = Path(item["local"])
        result = dict(local=str(local), destination=item["destination"])
        try:
            sync_task(local)
            item["info"] = json.loads((local / "meta/info.json").read_text(encoding="utf-8"))
            validate_dataset_load(local, "HumanCOIN/" + local.name, item["info"])
            result.update(client.upload_directory(local, item["destination"], recursive_copy=True,
                                                  exclude=exclude))
            result["status"] = "done"
        except Exception as error:
            failed += 1
            result.update(status="failed", error=str(error))
        if result['status'] == 'done':
            results = [row for row in results if row['local'] != result['local']]
        elif any(row['local'] == result['local'] and row['status'] == 'done' for row in results):
            # A later failed retry does not invalidate an earlier verified upload.
            atomic_json(report_path, dict(results=results, failed=failed, total=len(items)))
            print(json.dumps(result, ensure_ascii=False), flush=True)
            continue
        results.append(result)
        atomic_json(report_path, dict(results=results, failed=failed, total=len(items)))
        print(json.dumps(result, ensure_ascii=False), flush=True)
    from humancoin_datasets.upload_data.jingdong.final_batches import publish
    rows = [(prefix(args.source_prefix) + Path(row['local']).name + '/', row['destination'])
            for row in results if row['status'] == 'done']
    if rows:
        publish(rows, batch, args.destination, report_path.parent / 'final_batch_csv', client)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
