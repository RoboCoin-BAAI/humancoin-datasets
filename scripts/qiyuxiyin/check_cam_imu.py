"""Check the supplier camera-IMU rotation and time shift on converted qiyuxiyin episodes.

The left video gives the camera rotation between consecutive frames: corners are
tracked with optical flow, undistorted with the published Brown model, and a
pure rotation is fitted to the bearing pairs with RANSAC. Divided by the frame
interval this is the camera angular velocity. The gyroscope is averaged over the
same interval after shifting it by ``d`` seconds.

``d`` follows the Kalibr convention ``t_imu = t_cam + timeshift_cam_imu``. It is
found by correlating the angular speed magnitudes, which does not depend on the
rotation. ``R_cam_imu`` (``omega_cam = R_cam_imu @ omega_imu``) is then fitted
with a trimmed Kabsch solve. Both are compared with the supplier record in
``calibrations/cameras.json``.

Only features near the principal point are used, where the supplier lens model
is closest to correct. A camera scale away from 1 in the report means the
visual angular speed is biased by the camera model; it does not affect the
fitted rotation or time shift.

Example:
  python scripts/qiyuxiyin/check_cam_imu.py \\
    --episode "$HOME/data/qiyuxiyin_humancoin/batch_0000001/EPISODE_A" \\
    --episode "$HOME/data/qiyuxiyin_humancoin/batch_0000001/EPISODE_B" \\
    --output-dir "$HOME/data/qiyuxiyin_cam_imu_check"
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

LEFT = "observation.images.head_left_rectified"
VIDEO = Path("videos/chunk-000") / LEFT / "episode_000000.mp4"
DATA = Path("data/chunk-000/episode_000000")


def load_episode(episode):
    cameras = json.loads((episode / "calibrations/cameras.json").read_text(encoding="utf-8"))
    frames = np.asarray(pq.read_table(episode / DATA / (LEFT + ".parquet"))["timestamp"], dtype=np.float64)
    imu = pq.read_table(episode / DATA / "observation.imu.parquet")
    imu_times = np.asarray(imu["timestamp"], dtype=np.float64)
    gyro = np.column_stack([np.asarray(imu[name], dtype=np.float64) for name in ("gx", "gy", "gz")])
    return cameras, frames, imu_times, gyro


def fit_rotation(first, second):
    """Rotation R with second ~ R @ first for unit bearing rows."""
    rotation, _ = Rotation.align_vectors(second, first)
    return rotation.as_matrix()


def ransac_rotation(first, second, threshold_rad, iterations, rng):
    count = len(first)
    best = None
    for _ in range(iterations):
        pick = rng.choice(count, 2, replace=False)
        if abs(float(first[pick[0]] @ first[pick[1]])) > 0.9999:
            continue
        rotation = fit_rotation(first[pick], second[pick])
        error = np.arccos(np.clip(np.sum((first @ rotation.T) * second, axis=1), -1, 1))
        inliers = error < threshold_rad
        if best is None or inliers.sum() > best.sum():
            best = inliers
    if best is None or best.sum() < 3:
        return None, 0
    rotation = fit_rotation(first[best], second[best])
    return rotation, int(best.sum())


def bearings(points, matrix, distortion):
    normalized = cv2.undistortPoints(points.reshape(-1, 1, 2), matrix, distortion).reshape(-1, 2)
    rays = np.column_stack([normalized, np.ones(len(normalized))])
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def visual_angular_velocity(episode, camera, frames, args, rng):
    """Camera angular velocity (rad/s, camera frame) for each frame interval."""
    scale = args.scale
    matrix = np.array([[camera["fx"], 0, camera["cx"]], [0, camera["fy"], camera["cy"]], [0, 0, 1]],
                      dtype=np.float64)
    distortion = np.asarray(camera["distortion_coeffs"], dtype=np.float64)
    capture = cv2.VideoCapture(str(episode / VIDEO))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {episode / VIDEO}")
    width, height = int(camera["width"] * scale), int(camera["height"] * scale)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(mask, (int(camera["cx"] * scale), int(camera["cy"] * scale)),
               int(args.center_radius_px * scale), 255, -1)
    limit = len(frames) if args.max_seconds <= 0 else int(np.searchsorted(frames, frames[0] + args.max_seconds))
    rows = []
    previous = None
    index = 0
    try:
        while index < limit:
            ok, image = capture.read()
            if not ok:
                break
            gray = cv2.cvtColor(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY)
            if previous is not None:
                corners = cv2.goodFeaturesToTrack(previous, args.max_corners, 0.01, 8 * scale + 4, mask=mask)
                if corners is not None and len(corners) >= args.min_tracks:
                    forward, status, _ = cv2.calcOpticalFlowPyrLK(previous, gray, corners, None,
                                                                  winSize=(21, 21), maxLevel=3)
                    backward, back_status, _ = cv2.calcOpticalFlowPyrLK(gray, previous, forward, None,
                                                                        winSize=(21, 21), maxLevel=3)
                    good = ((status.ravel() == 1) & (back_status.ravel() == 1)
                            & (np.linalg.norm((backward - corners).reshape(-1, 2), axis=1) < 0.5))
                    if good.sum() >= args.min_tracks:
                        first = bearings(corners.reshape(-1, 2)[good] / scale, matrix, distortion)
                        second = bearings(forward.reshape(-1, 2)[good] / scale, matrix, distortion)
                        rotation, inliers = ransac_rotation(
                            first, second, math.radians(args.inlier_deg), args.ransac_iterations, rng)
                        if rotation is not None and inliers >= args.min_tracks \
                                and inliers / good.sum() >= args.min_inlier_ratio:
                            dt = frames[index] - frames[index - 1]
                            # Bearings rotate by R21; the camera itself turns by R21^T.
                            omega = Rotation.from_matrix(rotation.T).as_rotvec() / dt
                            rows.append((frames[index - 1], frames[index], *omega, inliers / good.sum()))
            previous = gray
            index += 1
    finally:
        capture.release()
    if len(rows) < 20:
        raise RuntimeError(f"Only {len(rows)} usable frame intervals in {episode.name}")
    rows = np.asarray(rows, dtype=np.float64)
    return rows[:, 0], rows[:, 1], rows[:, 2:5], rows[:, 5]


class GyroIntegral:
    """Mean gyroscope rate over arbitrary intervals via a cumulative integral."""

    def __init__(self, times, gyro):
        self.times = times
        increments = 0.5 * (gyro[1:] + gyro[:-1]) * np.diff(times)[:, None]
        self.cumulative = np.vstack([np.zeros(3), np.cumsum(increments, axis=0)])

    def mean(self, start, end):
        values = np.column_stack([np.interp(start, self.times, self.cumulative[:, axis]) for axis in range(3)])
        later = np.column_stack([np.interp(end, self.times, self.cumulative[:, axis]) for axis in range(3)])
        return (later - values) / (end - start)[:, None]

    def covers(self, start, end):
        return (start >= self.times[0]) & (end <= self.times[-1])


def magnitude_correlation(samples, shift):
    camera, gyro_speed = [], []
    for start, end, omega, integral in samples:
        valid = integral.covers(start + shift, end + shift)
        if valid.sum() < 10:
            continue
        camera.append(np.linalg.norm(omega[valid], axis=1))
        gyro_speed.append(np.linalg.norm(integral.mean(start[valid] + shift, end[valid] + shift), axis=1))
    if not camera:
        return float("nan"), 0
    camera, gyro_speed = np.concatenate(camera), np.concatenate(gyro_speed)
    if camera.std() == 0 or gyro_speed.std() == 0:
        return float("nan"), len(camera)
    return float(np.corrcoef(camera, gyro_speed)[0, 1]), len(camera)


def search_shift(samples, limit, step):
    shifts = np.arange(-limit, limit + step / 2, step)
    scores = np.array([magnitude_correlation(samples, shift)[0] for shift in shifts])
    best = int(np.nanargmax(scores))
    fine = np.arange(shifts[best] - step, shifts[best] + step + 1e-9, step / 10)
    fine_scores = np.array([magnitude_correlation(samples, shift)[0] for shift in fine])
    choice = int(np.nanargmax(fine_scores))
    return float(fine[choice]), float(fine_scores[choice]), shifts, scores


def paired(samples, shift, min_speed):
    camera, gyro = [], []
    for start, end, omega, integral in samples:
        valid = integral.covers(start + shift, end + shift)
        camera.append(omega[valid])
        gyro.append(integral.mean(start[valid] + shift, end[valid] + shift))
    camera, gyro = np.concatenate(camera), np.concatenate(gyro)
    moving = np.linalg.norm(camera, axis=1) >= min_speed
    return camera[moving], gyro[moving]


def fit_cam_imu(camera, gyro, trim):
    """R_cam_imu, gyro bias and camera scale with camera ~ s * R @ (gyro - bias)."""
    keep = np.ones(len(camera), dtype=bool)
    bias = np.zeros(3)
    for _ in range(4):
        rotation = fit_rotation(gyro[keep] - bias, camera[keep])
        bias = np.mean(gyro[keep] - camera[keep] @ rotation, axis=0)
        predicted = (gyro - bias) @ rotation.T
        residual = np.linalg.norm(camera - predicted, axis=1)
        keep = residual <= np.quantile(residual, 1 - trim)
    predicted = (gyro - bias) @ rotation.T
    scale = float(np.sum(camera[keep] * predicted[keep]) / np.sum(predicted[keep] ** 2))
    return rotation, bias, scale


def residual_stats(camera, gyro, rotation, bias):
    residual = np.degrees(np.linalg.norm(camera - (gyro - bias) @ rotation.T, axis=1))
    speed = np.degrees(np.linalg.norm(camera, axis=1))
    return dict(median_deg_s=float(np.median(residual)), p90_deg_s=float(np.quantile(residual, 0.9)),
                relative_median=float(np.median(residual / np.maximum(speed, 1e-9))),
                axis_correlation=[float(np.corrcoef(camera[:, axis], ((gyro - bias) @ rotation.T)[:, axis])[0, 1])
                                  for axis in range(3)])


def angle_between(first, second):
    return float(np.degrees(Rotation.from_matrix(first @ second.T).magnitude()))


def plot(path, samples, shift, rotation, bias, shifts, scores, supplier_shift):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    start, end, omega, integral = samples[0]
    valid = integral.covers(start + shift, end + shift)
    middle = 0.5 * (start[valid] + end[valid])
    predicted = (integral.mean(start[valid] + shift, end[valid] + shift) - bias) @ rotation.T
    figure, axes = plt.subplots(4, 1, figsize=(12, 11))
    axes[0].plot(shifts, scores)
    axes[0].axvline(shift, color="g", label=f"estimated {shift:+.3f}s")
    axes[0].axvline(supplier_shift, color="r", linestyle="--", label=f"supplier {supplier_shift:+.3f}s")
    axes[0].set_xlabel("timeshift_cam_imu (s)")
    axes[0].set_ylabel("speed correlation")
    axes[0].legend()
    for axis, name in enumerate("xyz"):
        axes[axis + 1].plot(middle, np.degrees(omega[valid, axis]), label="camera (visual)")
        axes[axis + 1].plot(middle, np.degrees(predicted[:, axis]), label="R_cam_imu @ gyro (estimated)", alpha=0.8)
        axes[axis + 1].set_ylabel(f"omega_{name} deg/s")
        axes[axis + 1].legend(loc="upper right")
    axes[-1].set_xlabel("episode time (s)")
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episode", action="append", type=Path, required=True,
                        help="Converted episode directory; repeat for several episodes")
    parser.add_argument("--output-dir", type=Path, default=Path.home() / "data/qiyuxiyin_cam_imu_check")
    parser.add_argument("--scale", type=float, default=0.5, help="Image downscale for tracking")
    parser.add_argument("--center-radius-px", type=float, default=520,
                        help="Use features within this full-resolution radius of the principal point")
    parser.add_argument("--max-corners", type=int, default=400)
    parser.add_argument("--min-tracks", type=int, default=30)
    parser.add_argument("--min-inlier-ratio", type=float, default=0.6)
    parser.add_argument("--inlier-deg", type=float, default=0.15)
    parser.add_argument("--ransac-iterations", type=int, default=100)
    parser.add_argument("--max-seconds", type=float, default=0, help="Limit per episode; 0 uses all frames")
    parser.add_argument("--shift-limit", type=float, default=1.5)
    parser.add_argument("--shift-step", type=float, default=0.002)
    parser.add_argument("--min-speed-deg", type=float, default=10.0,
                        help="Intervals slower than this are not used to fit the rotation")
    parser.add_argument("--trim", type=float, default=0.2)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples, supplier = [], None
    for episode in args.episode:
        episode = episode.expanduser().resolve()
        cameras, frames, imu_times, gyro = load_episode(episode)
        imu = cameras["imu"]
        record = (np.asarray(imu["R_cam_imu"], dtype=np.float64), float(imu["timeshift_cam_imu_s"]))
        if supplier is None:
            supplier = record
        elif not (np.allclose(supplier[0], record[0]) and supplier[1] == record[1]):
            raise ValueError("Episodes carry different supplier camera-IMU records; check them separately")
        print(f"{episode.name}: tracking {len(frames)} frames", flush=True)
        start, end, omega, ratio = visual_angular_velocity(episode, cameras["cameras"]["left"], frames, args, rng)
        print(f"  {len(start)} usable intervals, median inlier ratio {np.median(ratio):.2f}", flush=True)
        samples.append((start, end, omega, GyroIntegral(imu_times, gyro)))

    supplier_rotation, supplier_shift = supplier
    shift, peak, shifts, scores = search_shift(samples, args.shift_limit, args.shift_step)
    min_speed = math.radians(args.min_speed_deg)
    camera, gyro = paired(samples, shift, min_speed)
    rotation, bias, scale = fit_cam_imu(camera, gyro, args.trim)
    estimated = residual_stats(camera, gyro, rotation, bias)

    supplier_checks = {}
    for label, candidate in (("supplier_shift", supplier_shift), ("negated_supplier_shift", -supplier_shift),
                             ("estimated_shift", shift)):
        pair_camera, pair_gyro = paired(samples, candidate, min_speed)
        supplier_checks[label] = dict(
            shift_s=candidate, speed_correlation=magnitude_correlation(samples, candidate)[0],
            intervals=len(pair_camera),
            supplier_rotation=residual_stats(pair_camera, pair_gyro, supplier_rotation, bias))
    zero_correlation = magnitude_correlation(samples, 0.0)[0]

    report = dict(
        episodes=[str(path) for path in args.episode],
        convention="t_imu = t_cam + timeshift_cam_imu; omega_cam = R_cam_imu @ omega_imu",
        intervals_used=len(camera),
        estimated=dict(
            timeshift_cam_imu_s=shift, speed_correlation=peak, speed_correlation_at_zero=zero_correlation,
            R_cam_imu=rotation.tolist(),
            rpy_deg_roll_pitch_yaw=Rotation.from_matrix(rotation).as_euler("xyz", degrees=True).tolist(),
            gyro_bias_deg_s=np.degrees(bias).tolist(), camera_scale=scale, residual=estimated),
        supplier=dict(
            timeshift_cam_imu_s=supplier_shift, R_cam_imu=supplier_rotation.tolist(),
            rpy_deg_roll_pitch_yaw=Rotation.from_matrix(supplier_rotation).as_euler("xyz", degrees=True).tolist(),
            checks=supplier_checks),
        rotation_difference_deg=angle_between(rotation, supplier_rotation),
        timeshift_difference_s=shift - supplier_shift,
    )
    report_path = args.output_dir / "cam_imu_check.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    plot_path = args.output_dir / "cam_imu_check.png"
    plot(plot_path, samples, shift, rotation, bias, shifts, scores, supplier_shift)

    print(f"\nIntervals used for the rotation fit: {len(camera)}")
    print(f"Estimated timeshift_cam_imu: {shift:+.4f} s (speed correlation {peak:.3f}; "
          f"at 0 s {zero_correlation:.3f})")
    print(f"Supplier  timeshift_cam_imu: {supplier_shift:+.4f} s (speed correlation "
          f"{supplier_checks['supplier_shift']['speed_correlation']:.3f})")
    print(f"Estimated R_cam_imu residual: median {estimated['median_deg_s']:.2f} deg/s, "
          f"p90 {estimated['p90_deg_s']:.2f} deg/s, axis correlation "
          f"{[round(value, 3) for value in estimated['axis_correlation']]}")
    print(f"Supplier  R_cam_imu residual (at estimated shift): "
          f"median {supplier_checks['estimated_shift']['supplier_rotation']['median_deg_s']:.2f} deg/s")
    print(f"Rotation difference estimated vs supplier: {report['rotation_difference_deg']:.2f} deg")
    print(f"Camera scale (visual / gyro speed): {scale:.3f}")
    print(f"Report: {report_path}\nPlot: {plot_path}")


if __name__ == "__main__":
    main()
