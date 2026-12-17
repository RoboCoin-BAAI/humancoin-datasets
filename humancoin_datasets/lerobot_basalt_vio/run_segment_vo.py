#!/usr/bin/env python3
"""Re-rectify one aiouzhineng segment and run Basalt stereo pure-vision (no IMU).

Same preparation as run_segment.py (extrinsic re-estimate + EuRoC export), but:
  - basalt_vio --use-imu 0
  - default config is euroc_config_vo.json
  - published provenance marks estimator=basalt-vo

Stereo baseline in the calibration keeps the track approximately metric; without
IMU the scale/gravity aiding is weaker. Treat this as a fallback after Basalt+IMU.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import yaml

# Prefer repo-relative imports over machine-specific hardcodes.
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "third_party" / "Multi-Frequency-LeRobot"))

from humancoin_datasets.lerobot_basalt_vio import run_segment as base  # noqa: E402

HOME = Path.home()
BASALT_BIN = Path(os.environ.get("BASALT_BIN", str(HOME / "software/basalt/bin/basalt_vio")))
BASALT_LIB = Path(os.environ.get("BASALT_LIB", str(HOME / "software/basalt/lib")))
BASE_CONFIG = Path(
    os.environ.get(
        "BASALT_VO_CONFIG",
        str(HOME / "software/basalt/etc/basalt/euroc_config_vo.json"),
    )
)
RAW_ROOT = Path(os.environ.get("AIOU_RAW_ROOT", str(HOME / "data/aiouzhineng")))


def publish_relative_head_pose_vo(segment, traj_path, quality):
    """Same LeRobot publish as IMU path, with basalt-vo provenance."""
    report = base.publish_relative_head_pose(segment, traj_path, quality)
    report_dir = segment / "vio/chunk-000/episode_000000"
    report_dir.mkdir(parents=True, exist_ok=True)
    report = dict(report)
    report.update(estimator="basalt-vo", use_imu=False)
    (report_dir / "basalt_vo_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    selection = dict(
        policy="basalt-vo",
        selected_mode="basalt-vo",
        attempts=[
            dict(
                mode="basalt-vo",
                status=report["status"],
                quality=dict(
                    status="passed" if quality["stable"] else "failed",
                    reasons=[] if quality["stable"] else ["basalt_vo_unstable"],
                    **{
                        k: quality[k]
                        for k in (
                            "path_length_m",
                            "max_distance_from_start_m",
                            "max_step_m",
                            "max_speed_m_s",
                            "pose_count",
                            "frame_count",
                            "valid_ratio",
                        )
                    },
                ),
            )
        ],
    )
    (report_dir / "fallback_selection.json").write_text(
        json.dumps(selection, indent=2) + "\n", encoding="utf-8"
    )
    info_path = segment / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    feature = info["features"].get("observation.relative_head_pose")
    if isinstance(feature, dict):
        feature = dict(feature)
        feature["source"] = "Basalt stereo VO (no IMU)"
        feature["frame_convention"] = "T_first_valid_basalt_vo_current"
        info["features"]["observation.relative_head_pose"] = feature
        info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segment", required=True, type=Path, help="aiou segment dir, e.g. ..._2")
    ap.add_argument("--out", required=True, type=Path, help="output dir for this segment")
    ap.add_argument("--raw-mcap", type=Path, default=None, help="default: RAW_ROOT/<episode>/dataset.mcap")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = whole segment")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument(
        "--publish-segment",
        type=Path,
        default=None,
        help="Write observation.relative_head_pose into this LeRobot segment",
    )
    ap.add_argument(
        "--keep-euroc-images",
        action="store_true",
        help="Keep mav0 camera images after Basalt finishes (default: delete them)",
    )
    ap.add_argument(
        "--from-rectified",
        action="store_true",
        help="Use the converted rectified mp4 and its static calibration.",
    )
    ap.add_argument(
        "--reuse-euroc",
        type=Path,
        default=None,
        help="Reuse images already exported by the IMU attempt instead of decoding again.",
    )
    ap.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Basalt VO config JSON (default: euroc_config_vo.json)",
    )
    args = ap.parse_args()

    if not BASALT_BIN.is_file():
        raise FileNotFoundError(f"basalt_vio not found: {BASALT_BIN}")
    config_path = (args.config or BASE_CONFIG).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Basalt VO config not found: {config_path}")

    seg = args.segment.expanduser().resolve()
    raw_mcap = args.raw_mcap
    if raw_mcap is None:
        episode_name = seg.parent.name if seg.parent.name.startswith("episode_") else seg.name.rsplit("_", 1)[0]
        candidates = [
            RAW_ROOT / episode_name / "dataset.mcap",
            RAW_ROOT / "batch_0000001" / episode_name / "dataset.mcap",
        ]
        batch = os.environ.get("AIOU_RAW_BATCH")
        if batch:
            candidates.insert(0, Path(batch) / episode_name / "dataset.mcap")
        raw_mcap = next((path for path in candidates if path.is_file()), candidates[0])
    raw_mcap = Path(raw_mcap).expanduser().resolve()

    pq_dir = seg / base.PARQUET_DIR
    cam_ts = pq.read_table(pq_dir / "observation.images.head_left_rectified.parquet")["timestamp"].to_numpy()
    imu_tbl = pq.read_table(pq_dir / "observation.imu.parquet")
    imu_ts = imu_tbl["timestamp"].to_numpy()
    n = len(cam_ts) if args.max_frames <= 0 else min(len(cam_ts), args.max_frames)
    cam_ts = cam_ts[:n]
    t_lo = float(cam_ts[0]) - base.WINDOW_PAD_S
    t_hi = float(cam_ts[-1]) + base.WINDOW_PAD_S
    if args.reuse_euroc and base.euroc_ready(args.reuse_euroc):
        out = args.reuse_euroc.expanduser().resolve()
        print(f"[{seg.name}] reuse euroc images {out}", flush=True)
    elif args.from_rectified:
        out = args.out.expanduser().resolve()
        n = base.export_from_rectified_videos(seg, out, cam_ts, imu_tbl)
    else:
        if not raw_mcap.is_file():
            raise FileNotFoundError(f"raw mcap not found: {raw_mcap}")
        out = args.out.expanduser().resolve()
        n = base.export_one_pass(seg, out, cam_ts, imu_tbl, raw_mcap, t_lo, t_hi)

    cfg = json.loads(config_path.read_text())["value0"]
    cfg["config.optical_flow_levels"] = 6
    cfg["config.optical_flow_max_iterations"] = 10
    cfg["config.optical_flow_detection_grid_size"] = 45
    cfg["config.optical_flow_epipolar_error"] = 0.005
    cfg["config.vio_obs_std_dev"] = 1.5
    cfg["config.vio_min_triangulation_dist"] = 0.03
    (out / "vio_config.json").write_text(json.dumps({"value0": cfg}, indent=4) + "\n", encoding="utf-8")

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{BASALT_LIB}:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = [
        str(BASALT_BIN),
        "--dataset-path",
        str(out),
        "--cam-calib",
        str(out / "basalt_calib.json"),
        "--dataset-type",
        "euroc",
        "--config-path",
        str(out / "vio_config.json"),
        "--show-gui",
        "0",
        "--use-imu",
        "0",
        "--num-threads",
        str(args.threads),
        "--save-trajectory",
        "tum",
    ]
    log = out / "basalt_vo_console.log"
    t_vio = time.time()
    with log.open("w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=out, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    print(f"  basalt_vio VO returncode={rc} in {time.time() - t_vio:.1f}s (log: {log})")

    traj = out / "trajectory.txt"
    if rc != 0 or not traj.exists() or traj.stat().st_size == 0:
        print(f"RESULT {seg.name}: FAILED (basalt-vo rc={rc})")
        return 1
    d = np.loadtxt(traj)
    if d.ndim == 1:
        d = d.reshape(1, -1)
    t, pos = d[:, 0], d[:, 1:4]
    steps = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    dt = np.maximum(np.diff(t), 1e-6)
    spd = steps / dt
    max_dist = float(np.linalg.norm(pos - pos[0], axis=1).max())
    big = int((steps > 1.0).sum())
    stable = (len(d) >= 0.95 * n) and steps.max() < 1.0 and max_dist < 50.0
    print(f"  poses={len(d)}/{n} ({len(d) / n:.1%}) dur={t[-1] - t[0]:.2f}s")
    print(
        f"  path={steps.sum():.2f} m  max_dist_from_start={max_dist:.2f} m  "
        f"net={np.linalg.norm(pos[-1] - pos[0]):.2f} m"
    )
    print(
        f"  max_step={steps.max():.3f} m  p99_step={np.percentile(steps, 99):.4f} m  "
        f"max_speed={spd.max():.2f} m/s  steps>1m={big}"
    )
    print(f"RESULT {seg.name}: {'STABLE' if stable else 'DIVERGED/UNSTABLE'} (basalt-vo)")
    quality = dict(
        stable=bool(stable),
        path_length_m=float(steps.sum()),
        max_distance_from_start_m=float(max_dist),
        max_step_m=float(steps.max()),
        max_speed_m_s=float(spd.max()),
        pose_count=int(len(d)),
        frame_count=int(n),
        valid_ratio=float(len(d) / max(n, 1)),
        net_displacement_m=float(np.linalg.norm(pos[-1] - pos[0])),
    )
    publish_target = (args.publish_segment or seg).expanduser().resolve()
    report = publish_relative_head_pose_vo(publish_target, traj, quality)
    print(
        json.dumps(
            dict(episode=str(publish_target), status=report["status"], quality=quality, estimator="basalt-vo"),
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not args.keep_euroc_images:
        base.clear_euroc_images(out)
        if args.reuse_euroc:
            base.clear_euroc_images(args.reuse_euroc)
    return 0 if stable else 2


if __name__ == "__main__":
    raise SystemExit(main())
