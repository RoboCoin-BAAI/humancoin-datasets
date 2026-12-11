"""Rewrite ``calibrations/`` of already converted qiyuxiyin episodes in the current layout.

``cameras.json`` and ``dataset_manifest.json`` are rebuilt with
``convert_qiyuxiyin.cameras_document`` and ``manifest_document`` from the
unit's ``source-stereo_calibration.json`` and the episode's ``meta/info.json``.
The ``imu`` block (fitted by ``cam_imu.py``) and ``source_episode`` are kept.
With ``--upload`` both files are copied to the KS3 destination of every
uploaded episode whose remote copy differs, and the unit record's file sizes
are updated.

Example:
  python scripts/qiyuxiyin/backfill_calibrations.py --batch-id 1 --upload \
    --ks3-tool ~/Documents/ks3_internal/ks3util-2.18 \
    --ks3-config ~/Documents/ks3_internal/ks3util-config-pwm
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "third_party/Multi-Frequency-LeRobot"))

from format_convert.qiyuxiyin.convert_qiyuxiyin import (  # noqa: E402
    CAMERAS, cameras_document, manifest_document, video_entry)
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json  # noqa: E402

FILES = (Path("calibrations/cameras.json"), Path("calibrations/dataset_manifest.json"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def documents(episode):
    old_cameras, old_manifest = (read_json(episode / name) for name in FILES)
    source = Path(old_manifest["source_episode"])
    calibration = read_json(source / "source-stereo_calibration.json")
    cameras = cameras_document(calibration, int(old_cameras["image_rotation_deg"]), old_cameras["imu"])
    info = read_json(episode / "meta/info.json")
    videos = {}
    for side, key in CAMERAS.items():
        feature = info["features"][key]
        height, width = feature["shape"][:2]
        videos[side] = video_entry(key, feature["fps"], width, height, info["total_frames"],
                                   feature["info"]["video.codec"])
    manifest = manifest_document(episode.name, cameras, videos, source)
    return json.loads(json.dumps(cameras)), json.loads(json.dumps(manifest))


def backfill(episode):
    """Return True when either file was rewritten."""
    changed = False
    for name, document in zip(FILES, documents(episode)):
        if read_json(episode / name) != document:
            atomic_json(episode / name, document)
            changed = True
    return changed


def sync_uploaded(record_path, record, client):
    """Copy calibration files to KS3 where the remote size differs. Return copied count."""
    copied = 0
    for item in record["stages"]["upload"]["result"]["episodes"]:
        sizes = item.get("file_sizes")
        for name in FILES:
            local = Path(item["local"]) / name
            remote = item["destination_uri"] + name.as_posix()
            size = local.stat().st_size
            listed = [entry["size"] for entry in client.objects(remote) if entry["uri"] == remote]
            if listed != [size]:
                client.copy(str(local), remote)
                listed = [entry["size"] for entry in client.objects(remote) if entry["uri"] == remote]
                if listed != [size]:
                    raise RuntimeError(f"Remote size mismatch after copy: {remote} {listed} != {size}")
                copied += 1
                print("UPLOADED", remote, flush=True)
            if sizes is not None and sizes.get(name.as_posix()) != size:
                item["bytes"] = item.get("bytes", 0) - sizes.get(name.as_posix(), 0) + size
                sizes[name.as_posix()] = size
    atomic_json(record_path, record)
    return copied


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-id", type=int, required=True)
    parser.add_argument("--output-root", type=Path, default=Path.home() / "data/qiyuxiyin_humancoin")
    parser.add_argument("--report-root", type=Path, default=Path.home() / "data/qiyuxiyin_pipeline")
    parser.add_argument("--upload", action="store_true", help="copy changed calibration files to KS3")
    parser.add_argument("--ks3-tool", type=Path)
    parser.add_argument("--ks3-config", type=Path)
    args = parser.parse_args()
    if args.upload and not (args.ks3_tool and args.ks3_config):
        parser.error("--upload needs --ks3-tool and --ks3-config")
    batch = f"batch_{args.batch_id:07d}"

    episodes = sorted(path.parent.parent for path in (args.output_root / batch).glob("*/" + FILES[0].as_posix()))
    changed = sum(backfill(episode) for episode in episodes)
    print(f"local: {len(episodes)} episodes, {changed} rewritten", flush=True)
    if not args.upload:
        return
    client = KS3(args.ks3_tool.expanduser(), args.ks3_config.expanduser())
    copied = uploaded = 0
    for record_path in sorted((args.report_root / batch).glob("*.json")):
        if record_path.name == "summary.json" or record_path.name.endswith("_error.json"):
            continue
        record = read_json(record_path)
        if record.get("stages", {}).get("upload", {}).get("status") != "done":
            continue
        uploaded += len(record["stages"]["upload"]["result"]["episodes"])
        copied += sync_uploaded(record_path, record, client)
    print(f"ks3: {uploaded} uploaded episodes checked, {copied} files copied", flush=True)


if __name__ == "__main__":
    main()
