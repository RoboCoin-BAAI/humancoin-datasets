"""Plan or upload converted Zhiyujishi datasets to KS3."""

import argparse
import json
from pathlib import Path
import sys

from humancoin_datasets.upload_data.base.publication import is_group_label, publication_group
from humancoin_datasets.upload_data.ks3 import KS3, prefix
from humancoin_datasets.upload_data.readme_upload._common import repo_id_for
from humancoin_datasets.upload_data.readme_upload.check_load import validate_dataset_load


STEREO_KEYS = ("observation.images.head_left_rectified", "observation.images.head_right_rectified")


def read_metadata(path):
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError(f"Metadata must not be a symlink: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def plan(batch, destination):
    destination = prefix(destination)
    batch = Path(batch).expanduser()
    if batch.is_symlink() or not batch.is_dir():
        raise ValueError(f"Expected a local dataset or batch directory: {batch}")
    batch = batch.resolve()
    samples = ([batch] if (batch / "meta/info.json").is_file() else
               sorted(path for path in batch.iterdir()
                      if not path.name.startswith(".") and (path / "meta/info.json").is_file()))
    if not samples:
        raise ValueError(f"No converted Zhiyujishi samples in {batch}")

    items, targets = [], set()
    for sample in samples:
        if sample.is_symlink():
            raise ValueError(f"Dataset must not be a symlink: {sample}")
        info = read_metadata(sample / "meta/info.json")
        features = info.get("features")
        if not isinstance(features, dict) or not all(
            isinstance(features.get(key), dict) and features[key].get("dtype") == "video" for key in STEREO_KEYS
        ):
            raise ValueError(f"Expected both rectified head videos: {sample}")

        raw_path = sample / "annotation/raw_episode_000000_structured.json"
        raw = read_metadata(raw_path)
        source = raw.get("source")
        origin = raw.get("annotation_provenance")
        if (not isinstance(origin, dict) or origin.get("provider") != "zhiyujishi"
                or not isinstance(source, dict) or not isinstance(source.get("file"), str)
                or Path(source["file"]).name != "annotation.json" or not Path(source["file"]).parent.name):
            raise ValueError(f"Expected a Zhiyujishi source annotation and recording ID: {raw_path}")
        recording_id = Path(source["file"]).parent.name
        repo_id = repo_id_for(sample, "HumanCOIN", f"HumanCOIN/{recording_id}")

        annotation = sample / "annotation/episode_000000_structured.json"
        labels = read_metadata(annotation) if annotation.exists() or annotation.is_symlink() else raw
        scene = labels.get("scene_classification")
        area = scene.get("area") if isinstance(scene, dict) else None
        task = labels.get("common_task_name")
        if not is_group_label(area) or not is_group_label(task) or not task.endswith("_task"):
            raise ValueError(f"Invalid area or common_task_name for {sample}")
        group = publication_group(sample, info, STEREO_KEYS[0], area, task)
        target = prefix(f"{destination}{group}/{recording_id}")
        if target in targets:
            raise ValueError(f"Duplicate upload target: {target}")
        targets.add(target)
        items.append((sample, target, info, repo_id))
    return items


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path, help="Converted recording or batch directory")
    parser.add_argument("--destination", required=True, help="KS3 publication root")
    parser.add_argument("--ks3-tool", type=Path, default=Path("/opt/ks3/ks3util-2.18"))
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    parser.add_argument("--dry-run", action="store_true", help="Print the upload plan without contacting KS3")
    args = parser.parse_args(argv)

    try:
        items = plan(args.batch_dir, args.destination)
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
            validate_dataset_load(sample, repo_id, info, mode="sampled")
            receipt = client.upload_directory(sample, destination, recursive_copy=True)
            print(f"Verified {receipt['files']} files at {receipt['destination_uri']}", flush=True)
        except (OSError, ValueError, RuntimeError) as error:
            print(f"Upload failed for {sample.name}: {error}", file=sys.stderr, flush=True)
            failed += 1
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
