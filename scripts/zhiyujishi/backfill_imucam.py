"""Add rectified IMU-camera calibration to published Zhiyujishi datasets."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib.util
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import yaml

from humancoin_datasets.upload_data.ks3 import KS3, prefix
from humancoin_datasets.upload_data.zhiyujishi.run import DESTINATION, IMUCAM_PATH, STEREO_KEYS
from scripts.zhiyujishi.migrate_upload_names import download_metadata, index
from scripts.zhiyujishi.pipeline import CONVERTER


SOURCE_FILES = ("calibrations/source_camera_calibration.json", "calibrations/rectify_params.yaml")


def backfill_one(client, dataset, files, generate, apply):
    if files.get(IMUCAM_PATH, (0,))[0] > 0:
        return "exists"
    if IMUCAM_PATH in files:
        raise ValueError("Existing YAML is empty")
    required = (*SOURCE_FILES, "meta/info.json",
                *(f"videos/chunk-000/{key}/episode_000000.mp4" for key in STEREO_KEYS))
    if any(files.get(path, (0,))[0] <= 0 for path in required):
        raise ValueError("Published dataset lacks a calibration input, info.json or a stereo video")
    with TemporaryDirectory() as temporary:
        work = Path(temporary)
        source, rectification = [work / Path(path).name for path in SOURCE_FILES]
        for relative, local in zip(SOURCE_FILES, (source, rectification)):
            download_metadata(client, dataset + relative, local, files[relative][0])
        chain = generate(source.read_bytes(), yaml.safe_load(rectification.read_text(encoding="utf-8")))
        if chain is None:
            return "missing_extrinsics"
        contents = yaml.safe_dump(chain, sort_keys=False).encode("utf-8")
        if not apply:
            return "ready"
        local = work / Path(IMUCAM_PATH).name
        local.write_bytes(contents)
        target = dataset + IMUCAM_PATH
        client._run(["cp", local, target, "-u", "--update-rule", "1", "-j", "1", "--parallel", "1"])
        readback = work / "readback.yaml"
        client.copy(target, str(readback))
        if readback.read_bytes() != contents:
            raise RuntimeError("YAML readback differs from generated calibration")
        return "verified"


def backfill(client, root, generate, *, recording_id, workers, apply):
    datasets, _ = index(client, root)
    selected = {}
    for dataset, files in datasets.items():
        name = dataset.rstrip("/").rsplit("/", 1)[-1]
        match = re.fullmatch(r"(?:l1_[a-z0-9_]+-)?([0-9]+)", name)
        if match and (recording_id is None or match[1] == recording_id):
            selected[dataset] = files
    if not selected:
        raise ValueError(f"No matching recordings under {root}")

    counts = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(backfill_one, client, dataset, files, generate, apply): dataset
                   for dataset, files in selected.items()}
        for future in as_completed(pending):
            dataset = pending[future]
            try:
                status = future.result()
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
                counts["failed"] += 1
                print(f"failed {dataset}: {error}", file=sys.stderr, flush=True)
                continue
            counts[status] += 1
            if status != "exists":
                print(f"{status} {dataset}", flush=True)
    print(f"total={len(selected)} ready={counts['ready']} verified={counts['verified']} "
          f"exists={counts['exists']} missing_extrinsics={counts['missing_extrinsics']} failed={counts['failed']}")
    return int(counts["failed"] > 0 or counts["missing_extrinsics"] > 0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", default=os.environ.get("ZHIYUJISHI_KS3_DESTINATION") or DESTINATION)
    parser.add_argument("--ks3-tool", default="/opt/ks3/ks3util-2.18")
    parser.add_argument("--ks3-config", type=Path, default=Path("/opt/ks3/ks3util-config-team"))
    parser.add_argument("--recording-id", help="Limit to a single original recording ID")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--apply", action="store_true", help="Upload and read back missing YAML files")
    args = parser.parse_args(argv)
    if args.workers < 1 or (args.recording_id is not None and not re.fullmatch(r"[0-9]+", args.recording_id)):
        parser.error("Expected positive workers and a numeric recording ID")

    spec = importlib.util.spec_from_file_location("zhiyujishi_converter", CONVERTER)
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    try:
        return backfill(KS3(args.ks3_tool, args.ks3_config.expanduser()), prefix(args.destination),
                        converter.imucam_chain, recording_id=args.recording_id, workers=args.workers, apply=args.apply)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
