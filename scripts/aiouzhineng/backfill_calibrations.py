"""Upload missing calibrations/ for Aiou episodes already published without them.

Rebuilds the six calibration files from source device_meta.json plus the
published segment meta/IMU on KS3, then copies only calibrations/ to each
destination. Does not delete existing objects.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "third_party/Multi-Frequency-LeRobot"))

from format_convert.aiou.convert_aiou import (  # noqa: E402
    CAMERAS, LEFT_ID, RIGHT_ID, ensure_vio_calibration, write_json,
)
from format_convert.aiou.stereo import calibration  # noqa: E402
from humancoin_datasets.upload_data.ks3 import KS3, prefix  # noqa: E402


def ks3_get(client: KS3, uri: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    client.copy(uri, str(dest))
    if not dest.is_file() or dest.stat().st_size <= 0:
        raise RuntimeError(f"download failed: {uri}")


def write_base_calibrations(segment: Path, raw: Path, info: dict, imu_times: np.ndarray):
    stereo = calibration(raw)
    width, height = stereo["size"]
    fps = stereo["fps"]
    intrinsics = {}
    for side, projection in (("left", "P1"), ("right", "P2")):
        matrix = stereo["params"][projection]
        intrinsics[side] = dict(
            fx=float(matrix[0, 0]), fy=float(matrix[1, 1]),
            cx=float(matrix[0, 2]), cy=float(matrix[1, 2]),
            width=int(width), height=int(height))
    features = info.get("features") or {}
    frame_count = int(info.get("total_frames") or len(imu_times))
    manifest = dict(
        dataset_name=segment.name, sequence_name="episode_000000", reference_camera="left",
        videos={}, intrinsics=intrinsics, extrinsics={"baseline_m": stereo["baseline_m"]},
        camera_features={side: CAMERAS[sensor_id] for side, sensor_id in (("left", LEFT_ID), ("right", RIGHT_ID))},
        stereo_pair=["head_left_rectified", "head_right_rectified"],
        frame_policy="source_order", synchronization_checked=False,
        source_episode=str(segment / "data/chunk-000/episode_000000"))
    for side, sensor_id in (("left", LEFT_ID), ("right", RIGHT_ID)):
        key = CAMERAS[sensor_id]
        cam = features.get(key) or {}
        shape = cam.get("shape") or [height, width, 3]
        manifest["videos"][side] = dict(
            path=str(segment / f"videos/chunk-000/{key}/episode_000000.mp4"),
            fps=float(cam.get("fps") or fps), width=int(shape[1]), height=int(shape[0]),
            frame_count=frame_count)
    calib = segment / "calibrations"
    calib.mkdir(parents=True, exist_ok=True)
    write_json(calib / "dataset_manifest.json", manifest)
    (calib / "rectify_params.yaml").write_text(yaml.safe_dump(dict(
        **{key: value.tolist() for key, value in stereo["params"].items()},
        rectified={key: stereo["params"][key].tolist() for key in ("R1", "R2", "P1", "P2", "Q")},
        balance=stereo["balance"], resolution=list(stereo["size"]),
        input_crops=[[0, 0, *stereo["input_size"]], [0, 0, *stereo["input_size"]]],
        frame_policy="source_order",
        crop_roi=dict(zip(("x_min", "y_min", "x_max", "y_max"), stereo["output_roi"])),
        cameras={CAMERAS[sensor_id].removeprefix("observation.images."): dict(
            feature_key=CAMERAS[sensor_id], camera_model="pinhole", distortion_model="none",
            distortion_coeffs=[],
            intrinsics=[intrinsics[side][name] for name in ("fx", "fy", "cx", "cy")],
            resolution=list(stereo["size"]))
            for side, sensor_id in (("left", LEFT_ID), ("right", RIGHT_ID))},
        left_to_right=stereo["left_to_right"].tolist(),
        source_camera_features=[LEFT_ID, RIGHT_ID]), sort_keys=False), encoding="utf-8")
    t0 = float(imu_times[0]) if len(imu_times) else 0.0
    t1 = float(imu_times[-1]) if len(imu_times) else 0.0
    write_json(calib / "source_geometry.json", dict(
        source_video="equidistant head stereo extracted from mcap, then undistorted, rectified, and split",
        distortion_model="equidistant",
        rectification="L1 EquidistantCameraModel.stereo_rectify, balance 0, full-frame (no valid-region crop)",
        source_time_start_s=t0, source_time_end_s=t1,
        transform="X_right = R @ X_left + T",
        source_translation_unit="millimeters",
        left_sensor=LEFT_ID, right_sensor=RIGHT_ID,
        synchronization_checked=False,
        pinhole_replaced=stereo["pinhole_replaced"],
        source_intrinsics={side: matrix.tolist() for side, matrix in stereo["source_intrinsics"].items()},
        source_distortion={side: coeffs.tolist() for side, coeffs in stereo["source_distortion"].items()}))
    # IMU parquet path expected by ensure_vio_calibration
    imu_dir = segment / "data/chunk-000/episode_000000"
    imu_dir.mkdir(parents=True, exist_ok=True)
    ensure_vio_calibration(segment, raw)


def backfill_episode(client: KS3, record: dict, cache: Path, jobs: int):
    identity = record.get("identity") or {}
    source = prefix(identity["source"])
    episode = record["episode"]
    raw = cache / "raw" / episode
    raw.mkdir(parents=True, exist_ok=True)
    for name in ("device_meta.json", f"{episode}.json"):
        local = raw / name
        if not local.is_file():
            print(f"  get {source}{name}", flush=True)
            ks3_get(client, source + name, local)
    results = ((record.get("stages") or {}).get("upload") or {}).get("result") or []
    done = 0
    for item in results:
        dest = prefix(item.get("destination_uri") or item["destination"])
        leaf = dest.rstrip("/").rsplit("/", 1)[-1]
        work = cache / "segments" / leaf
        if (work / "calibrations/rectify_params.yaml").is_file() and (work / ".uploaded").is_file():
            print(f"  REUSE {leaf}", flush=True)
            done += 1
            continue
        work.mkdir(parents=True, exist_ok=True)
        info_uri = dest + "meta/info.json"
        imu_uri = dest + "data/chunk-000/episode_000000/observation.imu.parquet"
        info_path = work / "meta/info.json"
        imu_path = work / "data/chunk-000/episode_000000/observation.imu.parquet"
        print(f"  rebuild {leaf}", flush=True)
        ks3_get(client, info_uri, info_path)
        ks3_get(client, imu_uri, imu_path)
        info = json.loads(info_path.read_text(encoding="utf-8"))
        times = pq.read_table(imu_path, columns=["timestamp"])["timestamp"].to_numpy()
        # point work name like published leaf for dataset_name
        named = work
        if named.name != leaf:
            pass
        write_base_calibrations(named, raw, info, times)
        # upload only calibrations/
        local_cal = named / "calibrations"
        remote_cal = dest + "calibrations/"
        client._run(["-r", "-f", "-j", str(jobs), "cp", str(local_cal) + "/", remote_cal])
        # verify the six files exist
        needed = [
            "rectify_params.yaml", "source_geometry.json", "dataset_manifest.json",
            "camera_imu-camchain-imucam.yaml", "camera-camchain.yaml", "camera_imu-imu.yaml",
        ]
        listing = {item["uri"].rsplit("/", 1)[-1]: item["size"] for item in client.objects(remote_cal)
                   if item["uri"].startswith(remote_cal)}
        missing = [name for name in needed if name not in listing or listing[name] <= 0]
        if missing:
            raise RuntimeError(f"missing after upload {leaf}: {missing}")
        (work / ".uploaded").write_text(remote_cal + "\n", encoding="utf-8")
        done += 1
        print(f"  uploaded calibrations -> {remote_cal}", flush=True)
    return done


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", default="batch_0000001")
    parser.add_argument("--report-root", type=Path, default=Path.home() / "data/aiouzhineng_pipeline")
    parser.add_argument("--cache", type=Path, default=Path.home() / "data/aiouzhineng_calib_backfill")
    parser.add_argument("--ks3-tool", type=Path, default=Path.home() / ".config/ks3/ks3util")
    parser.add_argument("--ks3-config", type=Path, default=Path.home() / ".config/ks3/config")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    report = args.report_root.expanduser().resolve() / args.batch_id
    cache = args.cache.expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    client = KS3(args.ks3_tool, args.ks3_config)
    records = []
    for path in sorted(report.glob("episode_*.json")):
        if path.name.endswith(".failure_cleanup.json"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        upload = (data.get("stages") or {}).get("upload") or {}
        if upload.get("status") == "done" and upload.get("result"):
            records.append(data)
    if args.limit is not None:
        records = records[: args.limit]
    print(f"backfill {len(records)} uploaded episodes", flush=True)
    total = 0
    for index, record in enumerate(records, 1):
        print(f"[{index}/{len(records)}] {record['episode']}", flush=True)
        total += backfill_episode(client, record, cache, args.jobs)
    print(f"Finished calibrations for {total} segments", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
