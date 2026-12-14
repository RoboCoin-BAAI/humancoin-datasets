"""Group annotated PRT chunks and publish them to KS3 for GPU jobs."""

import argparse
import json
from pathlib import Path
import re
import sys

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.prt.inventory import CHUNK_NAME, SESSION_NAME, SOURCE
from humancoin_datasets.upload_data.base.publication import is_group_label, publication_group
from humancoin_datasets.upload_data.jingdong.final_batches import publish
from humancoin_datasets.upload_data.ks3 import KS3, prefix
from humancoin_datasets.upload_data.readme_upload.check_load import validate_dataset_load


DESTINATION = SOURCE + "prt_humancoin/"
STEREO_KEYS = ("observation.images.head_left_rectified", "observation.images.head_right_rectified")
ANNOTATION = "annotation/episode_000000_structured.json"
AUDIO_PATH = "audios/chunk-000/observation.headband_microphone/episode_000000.aac"
UPLOAD_EXCLUDE = ("annotation/argus",)
CHUNK_PATH = re.compile(rf"[0-9]{{8}}/[0-9]{{22}}/{SESSION_NAME.pattern}/{CHUNK_NAME.pattern}")
STANDALONE = re.compile(rf"session-{SESSION_NAME.pattern}-episode_[0-9]{{6,}}")


def read_metadata(path):
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or unsafe metadata file: {path}")
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def plan_sample(sample, identity, source, destination):
    destination = prefix(destination)
    audio = sample / AUDIO_PATH
    if audio.is_symlink() or not audio.is_file() or audio.stat().st_size <= 0:
        raise ValueError(f"Missing or invalid archived source audio: {audio}")
    info = read_metadata(sample / "meta/info.json")
    episode = read_metadata(sample / "meta/episodes.jsonl")
    if (info.get("codebase_version") != "v2.1" or info.get("total_episodes") != 1
            or episode.get("episode_index") != 0):
        raise ValueError(f"Expected a single PRT episode in v2.1 format: {sample}")
    features = info.get("features")
    if not isinstance(features, dict) or not all(
        isinstance(features.get(key), dict) and features[key].get("dtype") == "video" for key in STEREO_KEYS
    ):
        raise ValueError(f"Expected both rectified head videos: {sample}")
    left, right = (features[key] for key in STEREO_KEYS)
    if (left.get("shape") != right.get("shape")
            or left.get("fps", info.get("fps")) != right.get("fps", info.get("fps"))):
        raise ValueError(f"Left and right video resolution or FPS differ: {sample}")

    labels = read_metadata(sample / ANNOTATION)
    scene = labels.get("scene_classification")
    area = scene.get("area") if isinstance(scene, dict) else None
    common_task = labels.get("common_task_name")
    if not is_group_label(area) or not is_group_label(common_task) or not common_task.endswith("_task"):
        raise ValueError(f"Invalid area or common_task_name: {sample / ANNOTATION}")
    task = labels.get("task_name")
    task = re.sub(r"[\s-]+", "_", task.strip().lower()) if isinstance(task, str) else None
    if not is_group_label(task):
        raise ValueError(f"Invalid task_name: {sample / ANNOTATION}")
    group = publication_group(sample, info, STEREO_KEYS[0], area, common_task)
    name = f"l1_{area}_{task}_{identity}"
    target = prefix(f"{destination}{group}/{name}")
    return sample, source, target, info, f"HumanCOIN/{name}"


def plan(batch, destination):
    destination = prefix(destination)
    batch = Path(batch).expanduser()
    if batch.is_symlink() or not batch.is_dir():
        raise ValueError(f"Expected a local converted PRT directory: {batch}")
    batch = batch.resolve()
    if STANDALONE.fullmatch(batch.name):
        batch_id = None
        samples = [(batch, batch.name, None)]
    else:
        batch_id = batch_name(batch.name)
        samples = []
        for sample in sorted(batch.glob("*/*/*/chunk_*")):
            relative = sample.relative_to(batch).as_posix()
            if not CHUNK_PATH.fullmatch(relative):
                continue
            if not sample.is_dir() or any(path.is_symlink() for path in (sample, *sample.parents[:3])):
                raise ValueError(f"Invalid or unsafe PRT chunk directory: {sample}")
            samples.append((sample, relative.replace("/", "_"), SOURCE + relative + "/"))
    if not samples:
        raise ValueError(f"No converted PRT chunks in {batch}")
    return batch_id, [plan_sample(*sample, destination) for sample in samples]


def upload_batch(items, batch_id, destination, csv_directory, client):
    rows, receipts = [], {}
    for sample, source, target, info, repo_id in items:
        try:
            validate_dataset_load(sample, repo_id, info, mode="sampled")
            receipt = client.upload_directory(sample, target, recursive_copy=True, exclude=UPLOAD_EXCLUDE)
            print(f"Verified {receipt['files']} files at {target}", flush=True)
            rows.append((source, target))
            receipts[source] = receipt
        except (OSError, ValueError, RuntimeError) as error:
            print(f"Upload failed for {sample}: {error}", file=sys.stderr, flush=True)
    if batch_id is not None and rows:
        publish(rows, batch_id, destination, csv_directory, client)
    if len(rows) != len(items):
        raise RuntimeError(f"Uploaded {len(rows)} of {len(items)} PRT datasets")
    return receipts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path, help="Converted batch_XXXXXXX or standalone PRT dataset")
    parser.add_argument("--destination", default=DESTINATION, help="KS3 publication root")
    parser.add_argument("--ks3-tool", type=Path, default=Path("/opt/ks3/ks3util-2.18"))
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    parser.add_argument("--dry-run", action="store_true", help="Print the upload plan without contacting KS3")
    args = parser.parse_args(argv)

    try:
        batch_id, items = plan(args.batch_dir, args.destination)
    except (OSError, ValueError, argparse.ArgumentTypeError) as error:
        parser.error(str(error))
    for sample, _, target, _, _ in items:
        print(f"{sample} -> {target}", flush=True)
    if args.dry_run:
        return 0

    client = KS3(args.ks3_tool, args.ks3_config)
    try:
        csv_directory = args.batch_dir.expanduser().resolve().parent / "final_batch_csv"
        upload_batch(items, batch_id, args.destination, csv_directory, client)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"PRT publication failed: {error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
