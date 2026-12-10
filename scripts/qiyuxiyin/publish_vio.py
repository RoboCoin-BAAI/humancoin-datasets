"""Publish qiyuxiyin VIO trajectories as LeRobot head-pose features.

Reads ``{vio_root}/{episode}/run/trajectory/trajectory.npz`` from ``vio.py`` and
writes into the converted episode with the shared L1 VIO writer:

  data/chunk-000/episode_000000/observation.relative_head_pose.parquet
  data/chunk-000/episode_000000/observation.relative_head_pose_status.parquet
  meta/info.json, meta/episodes_stats.jsonl
  vio/chunk-000/episode_000000/{report.json, trajectory.npz}

The pose is ``T_first_valid_imu_current_imu`` (meters, Hamilton xyzw), one row
per head_left frame; frames without a pose are NaN with a status code. The
trajectory has no dataset-wide world frame, so ``observation.head_pose`` is not
used. Trajectories failing the L1 plausibility checks are skipped unless
``--include-failed`` is given; they are then published with
``quality_status=failed``.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
from uuid import uuid4

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cam_imu
from humancoin_datasets.lerobot_stereo_rectification.L1.compute import publish_files
from humancoin_datasets.lerobot_vio.L1.quality import check_trajectory
from humancoin_datasets.lerobot_vio.L1.storage import FEATURE, stage_features

DATA = Path("data/chunk-000/episode_000000")
OUTPUT = Path("vio/chunk-000/episode_000000")
CAMERA = "observation.images.head_left_rectified"


def publish(episode, vio_dir, include_failed=False):
    episode = Path(episode).resolve()
    trajectory = vio_dir / "run/trajectory"
    with np.load(trajectory / "trajectory.npz", allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    left_timestamps = episode / DATA / (CAMERA + ".parquet")
    quality = check_trajectory(arrays, pq.read_table(left_timestamps)["timestamp"].to_pylist())
    if quality["status"] == "failed" and not include_failed:
        return dict(episode=episode.name, status="skipped_quality", reasons=quality["reasons"])
    report = json.loads((trajectory / "run_report.json").read_text(encoding="utf-8"))
    if report.get("status") != "complete" or not report.get("initialized"):
        raise ValueError(f"OpenVINS did not initialize: {trajectory}")
    manifest = json.loads((vio_dir / "run_manifest.json").read_text(encoding="utf-8"))
    report.update(source_session=str(episode), source_episode=str(episode / DATA), input_mode="qiyuxiyin_center_pinhole",
                  camera_mode=manifest["camera_mode"], primary_camera=CAMERA,
                  cam_imu_source=manifest.get("cam_imu_source"), T_imu_camera0=manifest["T_imu_camera0"],
                  timeshift_cam_imu_s=manifest["timeshift_cam_imu_s"],
                  timestamp_source="LeRobot sensor parquet timestamp, seconds",
                  quality_status=quality["status"], quality=quality)

    plan = dict(session=episode, episode=episode / DATA, left_timestamps=left_timestamps, source_camera=CAMERA)
    staging = episode / f".vio-publish-{uuid4().hex}"
    staging.mkdir()
    try:
        metadata = stage_features(plan, arrays, staging, quality)
        metadata.update(published_to_lerobot=True, producer="scripts/qiyuxiyin/vio.py",
                        recording_device=cam_imu.device_of(episode.name),
                        cam_imu_source=manifest.get("cam_imu_source"), report=(OUTPUT / "report.json").as_posix())
        info_path = staging / "meta/info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        info["features"][FEATURE].setdefault("provenance_by_episode", {})[DATA.as_posix()] = metadata
        info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        output = staging / OUTPUT
        output.mkdir(parents=True)
        report["lerobot"] = metadata
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        arrays["quality_status"] = np.array(quality["status"])
        np.savez_compressed(output / "trajectory.npz", **arrays)
        publish_files(staging, episode)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return dict(episode=episode.name, status="published", quality_status=quality["status"],
                valid_ratio=round(quality["valid_ratio"], 3), max_speed_m_s=round(quality["max_speed_m_s"], 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episode", action="append", type=Path, required=True,
                        help="Converted episode, or a batch directory of episodes; repeatable")
    parser.add_argument("--vio-root", type=Path, default=Path.home() / "data/qiyuxiyin_vio")
    parser.add_argument("--include-failed", action="store_true",
                        help="Also publish trajectories that fail the plausibility checks")
    args = parser.parse_args()
    from vio import expand_episodes
    failed = 0
    for episode in expand_episodes(args.episode):
        if not (args.vio_root.expanduser() / episode.name / "summary.json").is_file():
            print(json.dumps(dict(episode=episode.name, status="no_vio_run"), ensure_ascii=False), flush=True)
            continue
        try:
            result = publish(episode, args.vio_root.expanduser() / episode.name, args.include_failed)
        except (OSError, ValueError, KeyError) as error:
            failed += 1
            result = dict(episode=episode.name, status="failed", error=str(error))
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
