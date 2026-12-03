"""Upload converted tashizhineng samples to KS3."""

import argparse
import json
import math
from pathlib import Path
import re
import sys

from humancoin_datasets.upload_data.ks3 import KS3, prefix
from humancoin_datasets.upload_data.readme_upload._common import repo_id_for
from humancoin_datasets.upload_data.readme_upload.check_load import validate_dataset_load


CHEST_VIDEOS = (
    "observation.images.left_chest_video_rectified",
    "observation.images.right_chest_video_rectified",
)


def chest_video_keys(info):
    features = info.get("features") if isinstance(info, dict) else None
    if isinstance(features, dict) and all(
        isinstance(features.get(key), dict) and features[key].get("dtype") == "video"
        for key in CHEST_VIDEOS
    ):
        return CHEST_VIDEOS
    raise ValueError("Expected converted chest videos in dataset metadata")


def publication_group(sample, info, area, common_task_name):
    left_camera, _ = chest_video_keys(info)
    annotation = sample / "annotation" / "episode_000000_structured.json"
    if annotation.parent.is_symlink() or annotation.is_symlink():
        raise ValueError(f"Annotation must not be a symlink: {annotation}")
    if annotation.is_file():
        labels = json.loads(annotation.read_text(encoding="utf-8"))
        scene = (labels.get("scene_classification") or {}) if isinstance(labels, dict) else None
        if not isinstance(scene, dict):
            raise ValueError(f"Invalid scene classification in {annotation}")
        area = scene.get("area") or area
        common_task_name = labels.get("common_task_name") or common_task_name
    for flag, value in (("--area", area), ("--common-task-name", common_task_name)):
        if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", value):
            raise ValueError(f"{sample.name}: provide a lowercase snake_case label in the annotation or {flag}")

    features = info["features"]
    camera = features[left_camera]
    shape = camera.get("shape")
    fps = camera.get("fps", info.get("fps"))
    if (not isinstance(shape, list) or len(shape) != 3
            or any(type(value) is not int or value <= 0 for value in shape[:2])
            or type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0):
        raise ValueError(f"Invalid rectified left video resolution or FPS: {sample}")
    height, width = shape[:2]
    views = sum(isinstance(spec, dict) and spec.get("dtype") == "video" and "depth" not in key.lower()
                for key, spec in features.items())
    return f"l1_{area}_{common_task_name}_{width}x{height}_{fps:g}fps_{views}views"


def plan(batch, destination, area=None, common_task_name=None):
    destination = prefix(destination)
    batch = batch.expanduser()
    if batch.is_symlink() or not batch.is_dir():
        raise ValueError(f"Expected a local dataset or batch directory: {batch}")
    batch = batch.resolve()
    samples = ([batch] if batch.name.startswith("worldcode_") else
               sorted(path for path in batch.glob("worldcode_*") if path.is_dir() or path.is_symlink()))
    if not samples:
        raise ValueError(f"No worldcode_ sample directories found: {batch}")

    items = []
    for sample in samples:
        metadata = sample / "meta" / "info.json"
        if sample.is_symlink() or metadata.parent.is_symlink() or metadata.is_symlink():
            raise ValueError(f"Dataset and metadata must not be symlinks: {sample}")
        info = json.loads(metadata.read_text(encoding="utf-8"))
        repo_id = repo_id_for(sample, "HumanCOIN", f"HumanCOIN/{sample.name}")
        group = publication_group(sample, info, area, common_task_name)
        items.append((sample, prefix(f"{destination}{group}/{sample.name}"), info, repo_id))
    return items


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path, help="Converted sample or batch directory")
    parser.add_argument("--destination", required=True, help="KS3 publication root")
    parser.add_argument("--area", help="Area to use when a sample annotation has no area")
    parser.add_argument("--common-task-name", help="Task name to use when a sample annotation has no common task name")
    parser.add_argument("--ks3-tool", type=Path, default=Path("/opt/ks3/ks3util-2.18"))
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    parser.add_argument("--dry-run", action="store_true", help="Print the upload plan without contacting KS3")
    args = parser.parse_args(argv)

    try:
        items = plan(args.batch_dir, args.destination, args.area, args.common_task_name)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for sample, destination, _, _ in items:
        print(f"{sample} -> {destination}", flush=True)
    if args.dry_run:
        return 0

    client = KS3(args.ks3_tool, args.ks3_config)
    failed = 0
    for sample, destination, info, repo_id in items:
        try:
            validate_dataset_load(sample, repo_id, info, mode='sampled')
            receipt = client.upload_directory(sample, destination, recursive_copy=True)
            print(f"Verified {receipt['files']} files at {receipt['destination_uri']}", flush=True)
        except (OSError, ValueError, RuntimeError) as error:
            print(f"Upload failed for {sample.name}: {error}", file=sys.stderr, flush=True)
            failed += 1
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
