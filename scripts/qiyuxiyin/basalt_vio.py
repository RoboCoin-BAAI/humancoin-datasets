"""Run Basalt VIO on converted qiyuxiyin episodes.

Same inputs as ``vio.py`` (OpenVINS): head_left is cam0, both views are
undistorted to the same central pinhole view, and ``R_cam_imu`` and the time
shift are the fitted per-device values from ``cam_imu.py``. The camera-IMU
translation is zero. Basalt does not estimate or apply a camera time offset,
so image timestamps are written in the IMU clock (``t_cam + timeshift``).

Each episode is written as a temporary EuRoC dataset (PNG frames, IMU CSV) and
processed with ``basalt_vio --dataset-type euroc``. The Basalt trajectory
(``T_world_imu`` per frame) is converted to the frame-aligned ``trajectory.npz``
layout used by the OpenVINS offline export, so ``summary.json``,
``trajectory.png``, ``preview_vio_rrd.py --vio-dir`` and the L1 plausibility
checks work unchanged.

Outputs go to ``{output_root}/{episode}/`` (default ``~/data/qiyuxiyin_basalt``).

Example:
  python scripts/qiyuxiyin/basalt_vio.py \\
    --episode "$HOME/data/qiyuxiyin_humancoin/batch_0000001" --workers 4
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cam_imu
import vio

# Basalt reads IMU timestamps as unsigned integers; episode times start near 0 s.
CLOCK_OFFSET_NS = 1_000_000_000_000
# EuRoC-level noise as in vio.py; the ICM42688 has no Allan calibration here.
IMU_NOISE = dict(accel_noise_std=[2.0e-3] * 3, gyro_noise_std=[1.6968e-4] * 3,
                 accel_bias_std=[3.0e-3] * 3, gyro_bias_std=[1.9393e-5] * 3)


def pose_json(transform):
    qx, qy, qz, qw = Rotation.from_matrix(transform[:3, :3]).as_quat()
    px, py, pz = transform[:3, 3]
    return dict(px=float(px), py=float(py), pz=float(pz), qx=float(qx), qy=float(qy), qz=float(qz), qw=float(qw))


def write_frames(source, folder, names, camera, new_matrix, size):
    """Undistorted grayscale PNG per frame, named by IMU-clock nanoseconds."""
    matrix = np.array([[camera["fx"], 0, camera["cx"]], [0, camera["fy"], camera["cy"]], [0, 0, 1]], dtype=np.float64)
    distortion = np.asarray(camera["distortion_coeffs"], dtype=np.float64)
    map_x, map_y = cv2.initUndistortRectifyMap(matrix, distortion, None, new_matrix, size, cv2.CV_32FC1)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {source}")
    (folder / "data").mkdir(parents=True, exist_ok=True)
    count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if count >= len(names):
                raise ValueError(f"{source} has more frames than timestamps")
            gray = cv2.remap(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), map_x, map_y, cv2.INTER_LINEAR)
            cv2.imwrite(str(folder / "data" / f"{names[count]}.png"), gray, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            count += 1
    finally:
        capture.release()
    if count != len(names):
        raise ValueError(f"{source} has {count} frames but {len(names)} timestamps")
    (folder / "data.csv").write_text("#timestamp [ns],filename\n" + "".join(
        f"{name},{name}.png\n" for name in names), encoding="utf-8")


def write_imu(episode, folder):
    imu = pq.read_table(episode / vio.DATA / "observation.imu.parquet")
    columns = [np.asarray(imu[name], dtype=np.float64) for name in ("timestamp", "gx", "gy", "gz", "ax", "ay", "az")]
    stamps = np.round(columns[0] * 1e9).astype(np.int64) + CLOCK_OFFSET_NS
    if (np.diff(stamps) <= 0).any():
        raise ValueError("IMU timestamps are not strictly increasing")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "data.csv").open("w", encoding="utf-8") as handle:
        handle.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
                     "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n")
        for stamp, *values in zip(stamps, *columns[1:]):
            handle.write(f"{stamp}," + ",".join(f"{value:.9g}" for value in values) + "\n")
    return (len(stamps) - 1) / ((stamps[-1] - stamps[0]) * 1e-9)


def write_calibration(path, new_matrix, size, transforms_cam_imu, imu_rate, vignette):
    intrinsics = dict(fx=float(new_matrix[0, 0]), fy=float(new_matrix[1, 1]),
                      cx=float(new_matrix[0, 2]), cy=float(new_matrix[1, 2]))
    calibration = dict(
        T_imu_cam=[pose_json(np.linalg.inv(transform)) for transform in transforms_cam_imu],
        intrinsics=[dict(camera_type="pinhole", intrinsics=intrinsics) for _ in transforms_cam_imu],
        resolution=[[int(size[0]), int(size[1])] for _ in transforms_cam_imu],
        calib_accel_bias=[0.0] * 9, calib_gyro_bias=[0.0] * 12, imu_update_rate=float(round(imu_rate)),
        **IMU_NOISE, cam_time_offset_ns=0, vignette=vignette[:len(transforms_cam_imu)])
    path.write_text(json.dumps({"value0": calibration}, indent=2) + "\n", encoding="utf-8")


def frame_aligned(trajectory_csv, frame_times, image_ns, shift, transform_imu_cam0, stereo):
    """Basalt T_world_imu rows mapped back to video frames; frames without a pose are NaN."""
    count = len(frame_times)
    index_of = {int(stamp): index for index, stamp in enumerate(image_ns)}
    world_imu = np.full((count, 4, 4), np.nan)
    rows = np.loadtxt(trajectory_csv, delimiter=",", comments="#", ndmin=2) if trajectory_csv.is_file() else np.zeros((0, 8))
    for stamp, px, py, pz, qw, qx, qy, qz in rows:
        index = index_of.get(int(round(stamp)))
        if index is None:
            continue
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        transform[:3, 3] = [px, py, pz]
        world_imu[index] = transform
    valid = np.isfinite(world_imu).all(axis=(1, 2))
    world_camera = np.full_like(world_imu, np.nan)
    world_camera[valid] = world_imu[valid] @ transform_imu_cam0
    camera_times = np.asarray(frame_times, dtype=np.float64)
    return dict(
        # Same layout as the OpenVINS offline export, so L1 checks and tools apply.
        schema_version=np.array("openvins.frame_aligned.v2"), producer=np.array("basalt"),
        quality_status=np.array("not_validated"),
        frame_index=np.arange(count), right_frame_index=np.arange(count) if stereo else np.full(count, -1),
        timestamp_camera=camera_times, timestamp_imu=np.where(valid, camera_times + shift, np.nan),
        status=np.where(valid, "valid", "not_estimated"), T_world_imu=world_imu, T_world_camera=world_camera)


def process(episode, args, calibration, vignette):
    episode = episode.expanduser().resolve()
    work = args.output_root.expanduser().resolve() / episode.name
    if work.exists():
        if not args.overwrite and (work / "summary.json").is_file():
            print(f"REUSE {episode.name}", flush=True)
            return dict(vio.read_json(work / "summary.json"), reused=True)
        shutil.rmtree(work)
    work.mkdir(parents=True)
    cameras = vio.read_json(episode / "calibrations/cameras.json")["cameras"]
    size = (int(args.width), int(args.height))
    new_matrix = np.array([[args.focal, 0, (size[0] - 1) / 2], [0, args.focal, (size[1] - 1) / 2], [0, 0, 1]],
                          dtype=np.float64)
    transform_right_left, stereo_path = vio.stereo_extrinsics(episode, args.stereo_calibration)
    rotation = np.asarray(calibration["R_cam_imu"], dtype=np.float64)
    shift = float(calibration["timeshift_cam_imu_s"])
    transform_cam0_imu = vio.rigid(rotation, np.zeros(3))
    transforms = [transform_cam0_imu] if args.mono else [transform_cam0_imu, transform_right_left @ transform_cam0_imu]

    frame_times = np.asarray(pq.read_table(episode / vio.DATA / (vio.CAMERAS["left"] + ".parquet"))["timestamp"],
                             dtype=np.float64)
    if not args.mono:
        right_times = np.asarray(pq.read_table(episode / vio.DATA / (vio.CAMERAS["right"] + ".parquet"))["timestamp"],
                                 dtype=np.float64)
        if not np.array_equal(frame_times, right_times):
            raise ValueError("Left and right frame timestamps differ")
    image_ns = np.round((frame_times + shift) * 1e9).astype(np.int64) + CLOCK_OFFSET_NS
    if (np.diff(image_ns) <= 0).any():
        raise ValueError("Frame timestamps are not strictly increasing")

    dataset = work / "dataset/mav0"
    imu_rate = write_imu(episode, dataset / "imu0")
    for index, side in enumerate(["left"] if args.mono else ["left", "right"]):
        print(f"[{episode.name}] frames {side}", flush=True)
        write_frames(episode / "videos/chunk-000" / vio.CAMERAS[side] / "episode_000000.mp4",
                     dataset / f"cam{index}", image_ns, cameras[side], new_matrix, size)
    write_calibration(work / "basalt_calib.json", new_matrix, size, transforms, imu_rate, vignette)
    shutil.copy2(args.config, work / "basalt_config.json")
    manifest = dict(
        schema_version="1.0", backend="basalt", input_mode="qiyuxiyin_center_pinhole", session_dir=str(episode),
        T_imu_camera0=np.linalg.inv(transform_cam0_imu).tolist(), timeshift_cam_imu_s=shift,
        camera_mode="mono" if args.mono else "stereo", primary_camera=vio.CAMERAS["left"],
        cam_imu_source=str(args.cam_imu_report) if args.cam_imu_report else "cam_imu.py " + cam_imu.device_of(episode.name),
        stereo_calibration=str(stereo_path), basalt_config=str(args.config), clock_offset_ns=CLOCK_OFFSET_NS)
    (work / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    trajectory = work / "run/trajectory"
    trajectory.mkdir(parents=True)
    command = [str(args.binary), "--dataset-path", str(work / "dataset"), "--dataset-type", "euroc",
               "--cam-calib", str(work / "basalt_calib.json"), "--config-path", str(work / "basalt_config.json"),
               "--show-gui", "0", "--save-trajectory", "euroc", "--use-imu", "1",
               "--num-threads", str(args.threads)]
    print(f"[{episode.name}] Basalt ({manifest['camera_mode']}, primary=head_left)", flush=True)
    with (work / "basalt_console.log").open("w") as log:
        try:
            code = subprocess.run(command, cwd=trajectory, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=args.timeout_s).returncode
        except subprocess.TimeoutExpired:
            code = -1
            log.write(f"\nTIMEOUT after {args.timeout_s} s\n")
    arrays = frame_aligned(trajectory / "trajectory.csv", frame_times, image_ns, shift,
                           np.linalg.inv(transform_cam0_imu), not args.mono)
    np.savez_compressed(trajectory / "trajectory.npz", **arrays)
    poses = int((arrays["status"] == "valid").sum())
    report = dict(schema_version="roboego.vio.offline.v1", backend="basalt", returncode=code,
                  status="complete" if code == 0 and poses else "failed", initialized=bool(poses), pose_count=poses)
    (trajectory / "run_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = dict(episode=episode.name, returncode=code, backend="basalt", camera_mode=manifest["camera_mode"],
                   **vio.summarize(work / "run", work, shift))
    (work / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if not args.keep_images:
        shutil.rmtree(work / "dataset", ignore_errors=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episode", action="append", type=Path, required=True,
                        help="Converted episode, or a batch directory of episodes; repeatable")
    parser.add_argument("--output-root", type=Path, default=Path.home() / "data/qiyuxiyin_basalt")
    parser.add_argument("--basalt-root", type=Path, default=Path.home() / "Documents/basalt")
    parser.add_argument("--binary", type=Path, help="Default: basalt_vio from the build tree or ~/.local/bin")
    parser.add_argument("--config", type=Path, help="Default: {basalt-root}/data/euroc_config.json")
    parser.add_argument("--cam-imu-report", type=Path,
                        help="check_cam_imu.py report; default: the fitted values for the episode's device")
    parser.add_argument("--stereo-calibration", type=Path,
                        help="source-stereo_calibration.json when the raw unit is no longer local")
    parser.add_argument("--mono", action="store_true", help="head_left only")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=600)
    parser.add_argument("--focal", type=float, default=480.0)
    parser.add_argument("--workers", type=int, default=1, help="Episodes processed in parallel")
    parser.add_argument("--threads", type=int, default=8, help="Basalt threads per episode")
    parser.add_argument("--timeout-s", type=float, default=1800)
    parser.add_argument("--keep-images", action="store_true", help="Keep the temporary EuRoC PNG dataset")
    parser.add_argument("--overwrite", action="store_true", help="Rerun episodes that already have summary.json")
    args = parser.parse_args()
    if args.workers < 1 or args.threads < 1:
        parser.error("--workers and --threads must be >= 1")

    root = args.basalt_root.expanduser().resolve()
    candidates = [args.binary] if args.binary else [
        root / "build/release/basalt_vio", root / "build/relwithdebinfo/basalt_vio", Path.home() / ".local/bin/basalt_vio"]
    args.binary = next((path.expanduser() for path in candidates if path and path.expanduser().is_file()), None)
    if args.binary is None:
        parser.error("basalt_vio not found; build basalt or pass --binary")
    args.config = (args.config or root / "data/euroc_config.json").expanduser().resolve()
    vignette = vio.read_json(root / "data/euroc_ds_calib.json")["value0"]["vignette"]
    report = None
    if args.cam_imu_report is not None:
        estimated = vio.read_json(args.cam_imu_report.expanduser())["estimated"]
        report = dict(R_cam_imu=estimated["R_cam_imu"], timeshift_cam_imu_s=estimated["timeshift_cam_imu_s"])
        if not math.isfinite(report["timeshift_cam_imu_s"]):
            parser.error("Camera-IMU report has no finite time shift")
    try:
        episodes = vio.expand_episodes(args.episode)
    except ValueError as error:
        parser.error(str(error))
    print(f"{len(episodes)} episodes, workers={args.workers}, binary={args.binary}", flush=True)

    def run(episode):
        try:
            return process(episode, args, report or cam_imu.calibration(cam_imu.device_of(episode.name)), vignette)
        except Exception as error:
            print(f"FAILED {episode.name}: {error}", flush=True)
            return dict(episode=episode.name, status="failed", error=str(error))

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run, episode) for episode in episodes]):
            result = future.result()
            results.append(result)
            brief = {key: result.get(key) for key in
                     ("episode", "status", "valid_ratio", "max_speed_m_s", "reused", "error")
                     if result.get(key) is not None}
            print(f"[{len(results)}/{len(episodes)}] " + json.dumps(brief, ensure_ascii=False), flush=True)
    counts = {}
    for result in results:
        counts[result.get("status") or "unknown"] = counts.get(result.get("status") or "unknown", 0) + 1
    print(json.dumps(dict(episodes=len(episodes), **counts)), flush=True)
    return int(any(item.get("status") != "complete" for item in results))


if __name__ == "__main__":
    raise SystemExit(main())
