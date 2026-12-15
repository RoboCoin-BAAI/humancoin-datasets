"""Fitted camera-IMU rotation and time shift for each qiyuxiyin device.

The supplier ``cam_imu`` record (``rotation_only_v1``) does not match the data on
any device: speed correlation 0.03-0.48 and residuals 16-28 deg/s. These values
come from ``check_cam_imu.py`` (visual rotation vs gyro) on converted episodes.
Convention (Kalibr): ``omega_cam = R_cam_imu @ omega_imu`` and
``t_imu = t_cam + timeshift_cam_imu_s``. The camera is the published
``head_left`` view. No translation is estimated.

``python scripts/qiyuxiyin/cam_imu.py --root ~/data/qiyuxiyin_humancoin`` rewrites
the ``imu`` block of every converted ``calibrations/cameras.json`` under root.
The supplier values stay under ``imu.supplier``.
"""

import argparse
import json
from pathlib import Path
import re

import numpy as np

CAMERA = "observation.images.head_left_rectified"
SOURCE = "fitted: visual rotation vs gyro (scripts/qiyuxiyin/check_cam_imu.py)"
DEVICE = re.compile(r"recording_[a-z_]+-\d{8}-(?P<device>[0-9a-f]{4})_")
DEVICES = {
    "d6e1": dict(
        R_cam_imu=[[0.999908, -0.011252, 0.007593], [0.010032, 0.989365, 0.145108], [-0.009145, -0.145018, 0.989387]],
        timeshift_cam_imu_s=0.0096, episodes=10, intervals=2299,
        residual_median_deg_s=4.4, speed_correlation=0.938,
        note="Published head_left is physically the right camera on this device; eyes_swapped is left unchanged "
             "and R_cam_imu refers to the published head_left view."),
    "213d": dict(
        R_cam_imu=[[0.992504, -0.116882, -0.035703], [0.122161, 0.957334, 0.261893], [0.003569, -0.264291, 0.964436]],
        timeshift_cam_imu_s=0.0074, episodes=1, intervals=368,
        residual_median_deg_s=4.12, speed_correlation=0.898,
        note="Low confidence: one episode; differs from the other devices by about 9.5 degrees."),
    "217e": dict(
        R_cam_imu=[[0.998954, 0.002185, 0.045675], [-0.00992, 0.985428, 0.169806], [-0.044638, -0.170081, 0.984418]],
        timeshift_cam_imu_s=0.0086, episodes=16, intervals=2646,
        residual_median_deg_s=3.92, speed_correlation=0.971),
    "c049": dict(
        R_cam_imu=[[0.999997, -0.00239, -0.000217], [0.002393, 0.987023, 0.16056], [-0.000169, -0.16056, 0.987026]],
        timeshift_cam_imu_s=0.0074, episodes=10, intervals=2938,
        residual_median_deg_s=4.12, speed_correlation=0.985),
    "f37b": dict(
        R_cam_imu=[[0.999119, -0.031631, 0.027583], [0.027862, 0.991421, 0.127705], [-0.031385, -0.126824, 0.991429]],
        timeshift_cam_imu_s=0.0052, episodes=13, intervals=466,
        residual_median_deg_s=4.56, speed_correlation=0.897),
}


def device_of(name):
    match = DEVICE.search(name)
    if match is None:
        raise ValueError(f"No qiyuxiyin device id in {name}")
    return match.group("device")


def rotation(device):
    """Nearest orthonormal matrix to the rounded stored rotation."""
    if device not in DEVICES:
        raise ValueError(f"No fitted camera-IMU calibration for device {device}")
    u, _, vt = np.linalg.svd(np.asarray(DEVICES[device]["R_cam_imu"], dtype=np.float64))
    return u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt


def calibration(device):
    return dict(R_cam_imu=rotation(device).tolist(), timeshift_cam_imu_s=DEVICES[device]["timeshift_cam_imu_s"])


def fitted_imu(imu, device):
    """Return the ``imu`` block with fitted values; idempotent."""
    if device not in DEVICES:
        raise ValueError(f"No fitted camera-IMU calibration for device {device}")
    fit = DEVICES[device]
    supplier = imu.get("supplier") or {key: imu.get(key) for key in
                                       ("R_cam_imu", "timeshift_cam_imu_s", "translation_estimated", "quality_pass")}
    block = dict(
        device=imu.get("device"), scale_source=imu.get("scale_source"), camera=CAMERA,
        convention="omega_cam = R_cam_imu @ omega_imu; t_imu = t_cam + timeshift_cam_imu_s",
        R_cam_imu=rotation(device).tolist(), timeshift_cam_imu_s=fit["timeshift_cam_imu_s"],
        t_cam_imu_m=None, translation_estimated=False, source=SOURCE,
        fit=dict(recording_device=device, episodes=fit["episodes"], intervals=fit["intervals"],
                 residual_median_deg_s=fit["residual_median_deg_s"], speed_correlation=fit["speed_correlation"]),
        supplier=dict(supplier, rejected="does not match the gyro: speed correlation <0.5, residual >15 deg/s"))
    if "note" in fit:
        block["note"] = fit["note"]
    return block


def patch_episode(episode):
    """Rewrite ``calibrations/cameras.json``; returns True when it changed."""
    path = Path(episode) / "calibrations/cameras.json"
    cameras = json.loads(path.read_text(encoding="utf-8"))
    imu = fitted_imu(cameras.get("imu") or {}, device_of(Path(episode).name))
    if cameras.get("imu") == imu:
        return False
    cameras["imu"] = imu
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(cameras, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, action="append", required=True,
                        help="Converted episode directory or a directory containing them; repeatable")
    args = parser.parse_args()
    counts = dict(updated=0, unchanged=0, failed=0)
    for root in args.root:
        root = root.expanduser().resolve()
        found = [root] if (root / "calibrations/cameras.json").is_file() else sorted(
            path.parents[1] for path in root.glob("**/calibrations/cameras.json"))
        for episode in found:
            try:
                counts["updated" if patch_episode(episode) else "unchanged"] += 1
            except (OSError, ValueError) as error:
                counts["failed"] += 1
                print(f"FAILED {episode}: {error}", flush=True)
    print(json.dumps(counts), flush=True)
    return int(counts["failed"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
