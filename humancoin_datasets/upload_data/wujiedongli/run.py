"""Group annotated Wujiedongli episodes and publish them to KS3 for GPU jobs."""

import argparse
import json
from pathlib import Path
import re
import sys

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.wujiedongli.inventory import SOURCE, TASK
from humancoin_datasets.upload_data.base.publication import is_group_label, publication_group
from humancoin_datasets.upload_data.jingdong.final_batches import publish
from humancoin_datasets.upload_data.ks3 import KS3, prefix
from humancoin_datasets.upload_data.readme_upload.check_load import validate_dataset_load


DESTINATION = SOURCE + "wujiedongli_humancoin/"
EPISODE = re.compile(r"episode_[0-9]{6,}")
FLAT_EPISODE = re.compile(rf"({TASK.pattern})-({EPISODE.pattern})")
STEREO_KEYS = ("observation.images.head_left_rectified", "observation.images.head_right_rectified")
ANNOTATION = "annotation/episode_000000_structured.json"


def read_metadata(path):
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or unsafe metadata file: {path}")
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a metadata object: {path}")
    return value


def converted_episodes(batch):
    for entry in sorted(batch.glob("task-*")):
        match = FLAT_EPISODE.fullmatch(entry.name)
        if match is None or entry.is_symlink() or not entry.is_dir():
            raise ValueError(f"Invalid conversion directory: {entry}")
        yield entry, match[1], match[2]


def plan(batch, destination):
    destination = prefix(destination)
    batch = Path(batch).expanduser()
    if batch.is_symlink() or not batch.is_dir():
        raise ValueError(f"Expected a local converted batch directory: {batch}")

    items, targets, sources = [], set(), set()
    for sample, task, episode in converted_episodes(batch.resolve()):
        index = int(episode.removeprefix("episode_"))
        if (task, index) in sources:
            raise ValueError(f"Duplicate converted episode: {task}/{episode}")
        sources.add((task, index))
        info = read_metadata(sample / "meta/info.json")
        source = read_metadata(sample / "meta/episodes.jsonl")
        if (info.get("codebase_version") != "v2.1" or info.get("total_episodes") != 1
                or source.get("episode_index") != 0):
            raise ValueError(f"Episode metadata disagrees with the converted path: {sample}")
        features = info.get("features")
        if not isinstance(features, dict) or not all(
            isinstance(features.get(key), dict) and features[key].get("dtype") == "video" for key in STEREO_KEYS
        ):
            raise ValueError(f"Expected both head camera videos: {sample}")
        labels = read_metadata(sample / ANNOTATION)
        scene = labels.get("scene_classification")
        area = scene.get("area") if isinstance(scene, dict) else None
        common_task = labels.get("common_task_name")
        if not is_group_label(area) or not is_group_label(common_task) or not common_task.endswith("_task"):
            raise ValueError(f"Invalid area or common_task_name: {sample / ANNOTATION}")
        task_name = labels.get("task_name")
        if task_name is None:
            task_name = "other_task"
        if isinstance(task_name, str):
            task_name = re.sub(r"[\s-]+", "_", task_name.strip().lower())
        if not is_group_label(task_name):
            raise ValueError(f"Invalid task_name: {sample / ANNOTATION}")
        group = publication_group(sample, info, STEREO_KEYS[0], area, common_task)
        name = f"l1_{area}_{task_name}_{task}_{episode}"
        target = prefix(f"{destination}{group}/{name}")
        if target in targets:
            raise ValueError(f"Duplicate upload destination: {target}")
        targets.add(target)
        items.append((sample, f"{SOURCE}{task}/", target, info, f"HumanCOIN/{name}"))
    if not items:
        raise ValueError(f"No converted episodes in {batch}")
    return items


def upload_batch(items, batch_id, destination, csv_directory, client, *, load_checked=False):
    rows, receipts = [], []
    for sample, source, target, info, repo_id in items:
        try:
            if not load_checked:
                validate_dataset_load(sample, repo_id, info, mode="sampled")
            receipt = client.upload_directory(sample, target, recursive_copy=True, exclude=("annotation/argus",))
            print(f"Verified {receipt['files']} files at {target}", flush=True)
            rows.append((source, target))
            receipts.append((sample, receipt))
        except (OSError, ValueError, RuntimeError) as error:
            print(f"Upload failed for {sample}: {error}", file=sys.stderr, flush=True)
    if len(rows) != len(items):
        raise RuntimeError(f"Uploaded {len(rows)} of {len(items)} episodes in {batch_id}")
    csv_uri = publish(rows, batch_id, destination, csv_directory, client)
    return csv_uri, receipts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path, help="Converted batch_XXXXXXX directory")
    parser.add_argument("--destination", default=DESTINATION, help="KS3 publication root")
    parser.add_argument("--ks3-tool", type=Path, default=Path("/opt/ks3/ks3util-2.18"))
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    parser.add_argument("--dry-run", action="store_true", help="Print the upload plan without contacting KS3")
    args = parser.parse_args(argv)

    try:
        batch = args.batch_dir.expanduser()
        batch_id = batch_name(batch.name)
        items = plan(batch, args.destination)
    except (OSError, ValueError, argparse.ArgumentTypeError) as error:
        parser.error(str(error))
    for sample, _, target, _, _ in items:
        print(f"{sample} -> {target}", flush=True)
    if args.dry_run:
        return 0

    client = KS3(args.ks3_tool, args.ks3_config)
    try:
        upload_batch(items, batch_id, args.destination, batch.resolve().parent / "final_batch_csv", client)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Batch publication failed: {error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
