"""Run OpenVINS head-pose estimation on converted qiyuxiyin episodes.

The published ``head_left`` camera is cam0, the primary camera: trajectory
frame indices and ``T_world_camera`` refer to that video. ``head_right`` is
cam1 unless ``--mono`` is given.

The supplier camera-IMU record is not used; it disagrees with the recordings on
every device (``scripts/qiyuxiyin/check_cam_imu.py``). ``R_cam_imu`` and
``timeshift_cam_imu`` default to the fitted values for the episode's device in
``cam_imu.py``; ``--cam-imu-report`` overrides them. The camera-IMU translation
was never calibrated and starts at zero. OpenVINS refines the extrinsics and
time offset online.

Stereo geometry is the supplier ``stereo_extrinsics`` with
``X_head_right = R @ X_head_left + T`` (millimeters), the convention that
matches the published views. On device d6e1 ``head_left`` sits physically to
the right of ``head_right`` (positive ``T`` x); the other devices are normal.

The supplier Brown model only holds near the principal point, so VIO reads
temporary grayscale copies undistorted to a central pinhole view
(``--width``/``--height``/``--focal``). Published videos are not modified.

Outputs per episode go to ``{output_root}/{episode}/``. The trajectory is
``run/trajectory/trajectory.npz`` (``openvins.frame_aligned.v2``);
``summary.json`` and ``trajectory.png`` are a quick sanity check, not an
accuracy validation.

Example:
  python scripts/qiyuxiyin/vio.py \\
    --episode "$HOME/data/qiyuxiyin_humancoin/batch_0000001/EPISODE"
"""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cam_imu
from humancoin_datasets.vio.calibration import _estimator_config, _write_opencv_yaml
from humancoin_datasets.vio.session import prepare_session

PLOT_LOCK = threading.Lock()
CAMERAS = {"left": "observation.images.head_left_rectified", "right": "observation.images.head_right_rectified"}
DATA = Path("data/chunk-000/episode_000000")
# ICM42688 has no Allan calibration here; EuRoC-level noise is a deliberately loose prior.
IMU_NOISE = dict(accelerometer_noise_density=2.0e-3, accelerometer_random_walk=3.0e-3,
                 gyroscope_noise_density=1.6968e-4, gyroscope_random_walk=1.9393e-5)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rigid(rotation, translation):
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return transform


def stereo_extrinsics(episode, override):
    """T_right_left with X_right = R X_left + T, in meters."""
    if override is not None:
        path = Path(override).expanduser()
    else:
        source = Path(read_json(episode / "calibrations/dataset_manifest.json")["source_episode"])
        path = source / "source-stereo_calibration.json"
    if not path.is_file():
        raise FileNotFoundError(f"Stereo calibration not found: {path}; pass --stereo-calibration")
    stereo = read_json(path)["stereo_extrinsics"]
    rotation = np.asarray(stereo["R"], dtype=np.float64)
    translation = np.asarray(stereo["T"], dtype=np.float64) / 1000.0
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ValueError(f"Unexpected stereo_extrinsics in {path}")
    return rigid(rotation, translation), path


def undistort_video(source, target, camera, new_matrix, size, ffmpeg):
    """Grayscale central pinhole view for VIO only. Returns the frame count."""
    matrix = np.array([[camera["fx"], 0, camera["cx"]], [0, camera["fy"], camera["cy"]], [0, 0, 1]], dtype=np.float64)
    distortion = np.asarray(camera["distortion_coeffs"], dtype=np.float64)
    map_x, map_y = cv2.initUndistortRectifyMap(matrix, distortion, None, new_matrix, size, cv2.CV_32FC1)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {source}")
    rate = capture.get(cv2.CAP_PROP_FPS) or 30
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray",
               "-s", f"{size[0]}x{size[1]}", "-r", f"{rate:.6f}", "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "12", "-bf", "0", "-pix_fmt", "yuv420p", str(target)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            process.stdin.write(cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR).tobytes())
            count += 1
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {target}")
    except BaseException:
        process.kill()
        process.wait()
        raise
    finally:
        capture.release()
    return count


def write_session(episode, session, frame_count):
    """Session layout read by humancoin_datasets.vio.session.prepare_session."""
    timestamps = {}
    for side, key in CAMERAS.items():
        values = np.asarray(pq.read_table(episode / DATA / (key + ".parquet"))["timestamp"], dtype=np.float64)
        if len(values) != frame_count:
            raise ValueError(f"{side} has {len(values)} timestamps but {frame_count} video frames")
        timestamps[side] = values
    if not np.array_equal(timestamps["left"], timestamps["right"]):
        raise ValueError("Left and right frame timestamps differ")
    (session / "timestamps").mkdir(parents=True, exist_ok=True)
    for side, values in timestamps.items():
        (session / "timestamps" / f"{side}_timestamps.txt").write_text(
            "".join(f"{index} {value:.9f}\n" for index, value in enumerate(values)), encoding="utf-8")
    imu = pq.read_table(episode / DATA / "observation.imu.parquet")
    columns = {name: np.asarray(imu[name], dtype=np.float64) for name in ("timestamp", "gx", "gy", "gz", "ax", "ay", "az")}
    (session / "imu").mkdir(parents=True, exist_ok=True)
    with (session / "imu/imu0.csv").open("w", encoding="utf-8") as handle:
        handle.write("timestamp,angular_velocity_x,angular_velocity_y,angular_velocity_z,"
                     "linear_acceleration_x,linear_acceleration_y,linear_acceleration_z\n")
        for row in zip(*(columns[name] for name in ("timestamp", "gx", "gy", "gz", "ax", "ay", "az"))):
            handle.write(f"{row[0]:.9f}," + ",".join(f"{value:.9g}" for value in row[1:]) + "\n")
    imu_rate = (len(columns["timestamp"]) - 1) / float(columns["timestamp"][-1] - columns["timestamp"][0])
    return imu_rate


def write_configs(config, args, new_matrix, size, transform_cam0_imu, transform_right_left, imu_rate, shift):
    mono = args.mono
    intrinsics = [float(new_matrix[0, 0]), float(new_matrix[1, 1]), float(new_matrix[0, 2]), float(new_matrix[1, 2])]
    transforms = [transform_cam0_imu] if mono else [transform_cam0_imu, transform_right_left @ transform_cam0_imu]
    cameras = {}
    for index, transform_cam_imu in enumerate(transforms):
        cameras[f"cam{index}"] = dict(
            T_imu_cam=np.linalg.inv(transform_cam_imu).tolist(),
            cam_overlaps=[] if mono else [1 - index],
            camera_model="pinhole", distortion_coeffs=[0.0, 0.0, 0.0, 0.0], distortion_model="radtan",
            intrinsics=intrinsics, resolution=[int(size[0]), int(size[1])],
            rostopic=f"/roboego_vio/cam{index}/image_raw", timeshift_cam_imu=float(shift))
    identity = np.eye(3).tolist()
    imu = dict(T_i_b=np.eye(4).tolist(), **IMU_NOISE, rostopic="/roboego_vio/imu", time_offset=0.0,
               update_rate=float(round(imu_rate)), model="kalibr", Tw=identity, R_IMUtoGYRO=identity,
               Ta=identity, R_IMUtoACC=identity, Tg=np.zeros((3, 3)).tolist())
    config.mkdir(parents=True, exist_ok=True)
    _write_opencv_yaml(config / "kalibr_imucam_chain.yaml", cameras)
    _write_opencv_yaml(config / "kalibr_imu_chain.yaml", {"imu0": imu})
    estimator = _estimator_config(config.parent / "run", downsample_cameras=False)
    estimator.update(
        max_cameras=1 if mono else 2, use_stereo=not mono,
        calib_cam_extrinsics=bool(args.calib_extrinsics), calib_cam_timeoffset=True,
        track_frequency=30.1, init_window_time=float(args.init_window_time), init_dyn_use=True,
        try_zupt=bool(args.zupt), use_mask=False)
    _write_opencv_yaml(config / "estimator_config.yaml", estimator)
    return config / "estimator_config.yaml", np.linalg.inv(transform_cam0_imu)


def summarize(run, episode_dir, shift):
    trajectory = run / "trajectory"
    report = read_json(trajectory / "run_report.json") if (trajectory / "run_report.json").is_file() else {}
    offline = report.get("offline", {})
    summary = dict(status=report.get("status"), pose_count=report.get("pose_count", 0),
                   configured_time_offset_s=shift,
                   bootstrap=offline.get("timing_bootstrap"),
                   initial_time_offset_s=offline.get("initial_time_offset_s"),
                   final_time_offset_s=offline.get("final_time_offset_s"))
    npz_path = trajectory / "trajectory.npz"
    if not npz_path.is_file():
        return summary
    data = np.load(npz_path)
    valid = data["status"] == "valid"
    summary.update(frames=int(len(valid)), valid_frames=int(valid.sum()),
                   valid_ratio=float(valid.mean()) if len(valid) else 0.0)
    if valid.sum() >= 2:
        times = data["timestamp_camera"][valid]
        positions = data["T_world_camera"][valid][:, :3, 3]
        steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        speeds = steps / np.maximum(np.diff(times), 1e-6)
        first_valid = int(np.argmax(valid))
        summary.update(first_valid_frame=first_valid, first_valid_time_s=float(data["timestamp_camera"][first_valid]),
                       path_length_m=float(steps.sum()),
                       start_to_end_m=float(np.linalg.norm(positions[-1] - positions[0])),
                       extent_m=(positions.max(0) - positions.min(0)).tolist(),
                       median_speed_m_s=float(np.median(speeds)), p99_speed_m_s=float(np.quantile(speeds, 0.99)),
                       max_speed_m_s=float(speeds.max()))
        with PLOT_LOCK:
            plot_trajectory(episode_dir / "trajectory.png", times, positions, data["T_world_camera"][valid])
    return summary


def plot_trajectory(path, times, positions, poses):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    relative = positions - positions[0]
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].plot(relative[:, 0], relative[:, 1])
    axes[0].scatter(relative[0, 0], relative[0, 1], color="g", label="start")
    axes[0].scatter(relative[-1, 0], relative[-1, 1], color="r", label="end")
    axes[0].set_aspect("equal", adjustable="datalim")
    axes[0].set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    axes[0].set_title("head_left camera, top view (world z up)")
    axes[0].legend()
    for axis, name in enumerate("xyz"):
        axes[1].plot(times, relative[:, axis], label=name)
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("position from start (m)")
    axes[1].legend()
    optical_axis = poses[:, :3, 2]
    pitch = np.degrees(np.arcsin(np.clip(optical_axis[:, 2], -1, 1)))
    yaw = np.degrees(np.unwrap(np.arctan2(optical_axis[:, 1], optical_axis[:, 0])))
    axes[2].plot(times, pitch, label="optical-axis elevation")
    axes[2].plot(times, yaw - yaw[0], label="heading change")
    axes[2].set_xlabel("time (s)")
    axes[2].set_ylabel("degrees")
    axes[2].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)


def process(episode, args, calibration):
    episode = episode.expanduser().resolve()
    work = args.output_root.expanduser().resolve() / episode.name
    if work.exists():
        if not args.overwrite and (work / "summary.json").is_file():
            print(f"REUSE {episode.name}", flush=True)
            return dict(read_json(work / "summary.json"), reused=True)
        # No summary.json: an interrupted run, redo it.
        shutil.rmtree(work)
    work.mkdir(parents=True)
    cameras = read_json(episode / "calibrations/cameras.json")["cameras"]
    size = (int(args.width), int(args.height))
    new_matrix = np.array([[args.focal, 0, (size[0] - 1) / 2], [0, args.focal, (size[1] - 1) / 2], [0, 0, 1]],
                          dtype=np.float64)
    transform_right_left, stereo_path = stereo_extrinsics(episode, args.stereo_calibration)

    counts = {}
    sides = ("left",) if args.mono else ("left", "right")
    for side in sides:
        source = episode / "videos/chunk-000" / CAMERAS[side] / "episode_000000.mp4"
        print(f"[{episode.name}] undistort {side}", flush=True)
        counts[side] = undistort_video(source, work / "videos" / f"{side}.mp4", cameras[side], new_matrix, size,
                                       args.ffmpeg)
    if len(set(counts.values())) != 1:
        raise ValueError(f"Left/right frame counts differ: {counts}")
    session = work / "session"
    imu_rate = write_session(episode, session, counts["left"])
    prepared = prepare_session(session, work / "input", tolerance_s=0.001)

    rotation = np.asarray(calibration["R_cam_imu"], dtype=np.float64)
    shift = float(calibration["timeshift_cam_imu_s"])
    estimator_path, transform_imu_cam0 = write_configs(
        work / "config", args, new_matrix, size, rigid(rotation, np.zeros(3)), transform_right_left, imu_rate, shift)
    left_video = work / "videos/left.mp4"
    manifest = dict(
        schema_version="1.0", input_mode="qiyuxiyin_center_pinhole", session_dir=str(episode),
        output_dir=str(work / "run"), estimator_config_path=str(estimator_path),
        videos={"left": {"path": str(left_video)},
                "right": {"path": str(left_video if args.mono else work / "videos/right.mp4")}},
        stereo_pairs_path=str(prepared.stereo_pairs_path), imu_clean_path=str(prepared.imu_clean_path),
        T_imu_camera0=transform_imu_cam0.tolist(), timeshift_cam_imu_s=shift,
        camera_mode="mono" if args.mono else "stereo", primary_camera=CAMERAS["left"],
        cam_imu_source=str(args.cam_imu_report) if args.cam_imu_report else "cam_imu.py " + cam_imu.device_of(episode.name),
        stereo_calibration=str(stereo_path))
    manifest_path = work / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if args.prepare_only:
        print(f"[{episode.name}] prepared {manifest_path}", flush=True)
        return dict(episode=episode.name, status="prepared")

    (work / "run").mkdir()
    command = [args.python, "-m", "ov_offline.run", "--binary", str(args.binary), "--manifest", str(manifest_path),
               "--time-offset-mode", "estimate", "--timing-bootstrap", args.timing_bootstrap]
    if args.duration_s:
        command.extend(["--duration_s", str(args.duration_s)])
    environment = dict(os.environ, PYTHONPATH=str(args.openvins_root) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    print(f"[{episode.name}] OpenVINS ({manifest['camera_mode']}, primary=head_left)", flush=True)
    with (work / "openvins_console.log").open("w") as log:
        code = subprocess.run(command, cwd=args.openvins_root, env=environment, stdout=log,
                              stderr=subprocess.STDOUT).returncode
    summary = dict(episode=episode.name, returncode=code, camera_mode=manifest["camera_mode"],
                   **summarize(work / "run", work, shift))
    (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if not args.keep_videos:
        shutil.rmtree(work / "videos", ignore_errors=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episode", action="append", type=Path, required=True,
                        help="Converted episode, or a batch directory of episodes; repeatable")
    parser.add_argument("--workers", type=int, default=1, help="Episodes processed in parallel")
    parser.add_argument("--publish", action="store_true",
                        help="Write passing trajectories into the episode as observation.relative_head_pose")
    parser.add_argument("--output-root", type=Path, default=Path.home() / "data/qiyuxiyin_vio")
    parser.add_argument("--cam-imu-report", type=Path,
                        help="check_cam_imu.py report providing R_cam_imu and timeshift_cam_imu; "
                             "default: the fitted values for the episode's device in cam_imu.py")
    parser.add_argument("--stereo-calibration", type=Path,
                        help="source-stereo_calibration.json when the raw unit is no longer local")
    parser.add_argument("--openvins-root", type=Path, default=Path.home() / "Documents/open_vins")
    parser.add_argument("--binary", type=Path, help="Default: {openvins-root}/ov_msckf/build-release/openvins_offline_native")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    parser.add_argument("--mono", action="store_true", help="head_left only")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=600)
    parser.add_argument("--focal", type=float, default=480.0,
                        help="Pinhole focal length of the VIO view; 960x600 at 480 px covers +/-45 x 32 degrees")
    parser.add_argument("--calib-extrinsics", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--timing-bootstrap", choices=("auto", "off"), default="auto")
    parser.add_argument("--init-window-time", type=float, default=2.0)
    parser.add_argument("--zupt", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--duration-s", type=float)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--keep-videos", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Rerun episodes that already have summary.json")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.publish and (args.prepare_only or args.mono):
        parser.error("--publish needs a full stereo run")

    args.openvins_root = args.openvins_root.expanduser().resolve()
    args.binary = (args.binary or args.openvins_root / "ov_msckf/build-release/openvins_offline_native").expanduser()
    if not args.prepare_only and not args.binary.is_file():
        parser.error(f"OpenVINS offline binary not found: {args.binary}")
    report = None
    if args.cam_imu_report is not None:
        estimated = read_json(args.cam_imu_report.expanduser())["estimated"]
        report = dict(R_cam_imu=estimated["R_cam_imu"], timeshift_cam_imu_s=estimated["timeshift_cam_imu_s"])
        if not math.isfinite(report["timeshift_cam_imu_s"]):
            parser.error("Camera-IMU report has no finite time shift")

    try:
        episodes = expand_episodes(args.episode)
    except ValueError as error:
        parser.error(str(error))
    print(f"{len(episodes)} episodes, workers={args.workers}", flush=True)

    def run(episode):
        try:
            result = process(episode, args, report or cam_imu.calibration(cam_imu.device_of(episode.name)))
            if args.publish and result.get("status") == "complete":
                from publish_vio import publish
                result["publish"] = publish(episode, args.output_root.expanduser().resolve() / episode.name)["status"]
            return result
        except Exception as error:
            print(f"FAILED {episode.name}: {error}", flush=True)
            return dict(episode=episode.name, status="failed", error=str(error))

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run, episode) for episode in episodes]):
            result = future.result()
            results.append(result)
            brief = {key: result.get(key) for key in
                     ("episode", "status", "valid_ratio", "max_speed_m_s", "reused", "publish", "error")
                     if result.get(key) is not None}
            print(f"[{len(results)}/{len(episodes)}] " + json.dumps(brief, ensure_ascii=False), flush=True)
    counts = {}
    for result in results:
        key = result.get("status") if result.get("status") in ("complete", "prepared", "failed") else "not_initialized"
        counts[key] = counts.get(key, 0) + 1
    for result in results:
        if "publish" in result:
            counts["publish_" + result["publish"]] = counts.get("publish_" + result["publish"], 0) + 1
    print(json.dumps(dict(episodes=len(episodes), **counts)), flush=True)
    return int(any(item.get("status") not in ("complete", "prepared") for item in results))


def expand_episodes(paths):
    """Episode directories, expanding any batch directory to its converted episodes."""
    episodes = []
    for path in paths:
        path = path.expanduser().resolve()
        if (path / "meta/info.json").is_file():
            episodes.append(path)
            continue
        found = sorted(child for child in path.iterdir()
                       if (child / "meta/info.json").is_file() and (child / "calibrations/cameras.json").is_file()) \
            if path.is_dir() else []
        if not found:
            raise ValueError(f"No converted episodes in {path}")
        episodes.extend(found)
    return list(dict.fromkeys(episodes))


if __name__ == "__main__":
    raise SystemExit(main())
