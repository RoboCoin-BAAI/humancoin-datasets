"""Publish qiyuxiyin VIO trajectories as LeRobot head-pose features.

Reads ``{vio_root}/{episode}/run/trajectory/trajectory.npz`` from ``vio.py`` or
``basalt_vio.py`` and writes into the converted episode with the shared L1 VIO
writer:

  data/chunk-000/episode_000000/observation.relative_head_pose.parquet
  data/chunk-000/episode_000000/observation.relative_head_pose_status.parquet
  meta/info.json, meta/episodes_stats.jsonl

The run report and the published trajectory stay outside the dataset in
``{vio_root}/{episode}/published/{report.json, trajectory.npz}``; a ``vio/``
folder left in the episode by an earlier publish is removed.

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
# Written by earlier versions inside the episode; now removed on publish.
LEGACY_OUTPUT = Path("vio/chunk-000/episode_000000")
LEGACY_FILES = {"report.json", "trajectory.npz"}
PUBLISHED = Path("published")
CAMERA = "observation.images.head_left_rectified"
# run_manifest.json "backend" -> (feature source, producer script)
BACKENDS = {"openvins": ("OpenVINS", "scripts/qiyuxiyin/vio.py"),
            "basalt": ("Basalt", "scripts/qiyuxiyin/basalt_vio.py")}
STAGE_SOURCE = "OpenVINS"


def remove_legacy_output(episode):
    """Delete vio/chunk-000/episode_000000/{report.json, trajectory.npz} and the then-empty folders."""
    legacy = episode / LEGACY_OUTPUT
    if not legacy.is_dir():
        return
    for name in LEGACY_FILES:
        (legacy / name).unlink(missing_ok=True)
    for folder in (legacy, legacy.parent, legacy.parent.parent):
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()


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
    manifest = json.loads((vio_dir / "run_manifest.json").read_text(encoding="utf-8"))
    backend = manifest.get("backend", "openvins")
    if backend not in BACKENDS:
        raise ValueError(f"Unknown VIO backend {backend!r}: {vio_dir}")
    source_name, producer = BACKENDS[backend]
    if report.get("status") != "complete" or not report.get("initialized"):
        raise ValueError(f"{source_name} did not initialize: {trajectory}")
    report.update(source_session=str(episode), source_episode=str(episode / DATA), input_mode="qiyuxiyin_center_pinhole",
                  camera_mode=manifest["camera_mode"], primary_camera=CAMERA,
                  cam_imu_source=manifest.get("cam_imu_source"), T_imu_camera0=manifest["T_imu_camera0"],
                  timeshift_cam_imu_s=manifest["timeshift_cam_imu_s"],
                  timestamp_source="LeRobot sensor parquet timestamp, seconds",
                  quality_status=quality["status"], quality=quality)

    token = uuid4().hex
    staging = episode / f".vio-publish-{token}"
    # stage_features fixes the feature source to "OpenVINS" and rejects a differing existing
    # definition, so it reads a copy of meta/ with that field normalized; the staged
    # definition then gets the real estimator.
    shadow = episode / f".vio-session-{token}"
    staging.mkdir()
    try:
        (shadow / "meta").mkdir(parents=True)
        info = json.loads((episode / "meta/info.json").read_text(encoding="utf-8"))
        if FEATURE in info["features"]:
            info["features"][FEATURE]["source"] = STAGE_SOURCE
        (shadow / "meta/info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        if (episode / "meta/episodes_stats.jsonl").is_file():
            shutil.copy2(episode / "meta/episodes_stats.jsonl", shadow / "meta/episodes_stats.jsonl")
        plan = dict(session=shadow, episode=shadow / DATA, left_timestamps=left_timestamps, source_camera=CAMERA)
        metadata = stage_features(plan, arrays, staging, quality)
        metadata.update(published_to_lerobot=True, producer=producer, estimator=source_name,
                        recording_device=cam_imu.device_of(episode.name),
                        cam_imu_source=manifest.get("cam_imu_source"),
                        report=str(vio_dir.resolve() / PUBLISHED / "report.json"))
        info_path = staging / "meta/info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        info["features"][FEATURE]["source"] = source_name
        info["features"][FEATURE].setdefault("provenance_by_episode", {})[DATA.as_posix()] = metadata
        info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        publish_files(staging, episode)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(shadow, ignore_errors=True)
    output = vio_dir / PUBLISHED
    output.mkdir(parents=True, exist_ok=True)
    report["lerobot"] = metadata
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    arrays["quality_status"] = np.array(quality["status"])
    np.savez_compressed(output / "trajectory.npz", **arrays)
    remove_legacy_output(episode)
    return dict(episode=episode.name, status="published", estimator=source_name, quality_status=quality["status"],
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
