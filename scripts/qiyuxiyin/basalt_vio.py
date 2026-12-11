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
import time

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cam_imu
import vio

# Basalt reads IMU timestamps as unsigned integers; episode times start near 0 s.
CLOCK_OFFSET_NS = 1_000_000_000_000
# Continuous-time densities (Basalt multiplies the white noise by sqrt(rate)). No Allan calibration
# exists for the ICM42688; these match the noise seen in the quietest second of head-mounted
# recordings. The EuRoC values (as in vio.py) were ~10x too small and made 2 of 4 test episodes diverge.
IMU_NOISE = dict(accel_noise_std=2.0e-2, gyro_noise_std=2.0e-3, accel_bias_std=1.0e-3, gyro_bias_std=1.0e-4)
# Applied on top of --config. More and denser keyframes keep fast head rotations constrained;
# vio_max_states other than 3 trips a landmark assertion in Basalt.
DEFAULT_BASALT_ROOT = Path.home() / "Documents/basalt"
DEFAULT_OUTPUT_ROOT = Path.home() / "data/qiyuxiyin_basalt"
CONFIG_OVERRIDES = {"config.vio_max_kfs": 10, "config.vio_new_kf_keypoints_thresh": 0.8,
                    "config.vio_min_frames_after_kf": 3}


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


def write_calibration(path, new_matrix, size, transforms_cam_imu, imu_rate, noise, vignette):
    intrinsics = dict(fx=float(new_matrix[0, 0]), fy=float(new_matrix[1, 1]),
                      cx=float(new_matrix[0, 2]), cy=float(new_matrix[1, 2]))
    calibration = dict(
        T_imu_cam=[pose_json(np.linalg.inv(transform)) for transform in transforms_cam_imu],
        intrinsics=[dict(camera_type="pinhole", intrinsics=intrinsics) for _ in transforms_cam_imu],
        resolution=[[int(size[0]), int(size[1])] for _ in transforms_cam_imu],
        calib_accel_bias=[0.0] * 9, calib_gyro_bias=[0.0] * 12, imu_update_rate=float(round(imu_rate)),
        **{key: [float(value)] * 3 for key, value in noise.items()},
        cam_time_offset_ns=0, vignette=vignette[:len(transforms_cam_imu)])
    path.write_text(json.dumps({"value0": calibration}, indent=2) + "\n", encoding="utf-8")


def write_config(path, source, overrides):
    config = vio.read_json(source)
    for key, value in overrides.items():
        config["value0"][key] = value
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def parse_override(text):
    """KEY=VALUE for the Basalt config; VALUE is JSON (numbers, true/false) or a bare string."""
    key, separator, value = text.partition("=")
    if not separator or not key:
        raise argparse.ArgumentTypeError(f"Expected KEY=VALUE, got {text!r}")
    key = key if key.startswith("config.") else "config." + key
    try:
        return key, json.loads(value)
    except json.JSONDecodeError:
        return key, value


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


def find_binary(basalt_root=DEFAULT_BASALT_ROOT, binary=None):
    root = Path(basalt_root).expanduser()
    candidates = [Path(binary)] if binary else [
        root / "build/release/basalt_vio", root / "build/relwithdebinfo/basalt_vio", Path.home() / ".local/bin/basalt_vio"]
    return next((path.expanduser() for path in candidates if path.expanduser().is_file()), None)


def run_basalt(command, cwd, log, log_path, timeout_s, exit_grace_s=10.0):
    """Return code, or None on timeout. basalt_vio sometimes hangs in thread teardown after
    writing the trajectory; such a run is killed and counted as successful."""
    process = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
    start = time.monotonic()
    saved_at = None
    while True:
        try:
            return process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass
        now = time.monotonic()
        if saved_at is None and "Saved trajectory in" in log_path.read_text(errors="replace")[-4000:]:
            saved_at = now
        if saved_at is not None and now - saved_at > exit_grace_s:
            process.kill()
            process.wait()
            log.write(f"\nKILLED: basalt_vio did not exit {exit_grace_s:g} s after saving the trajectory\n")
            return 0
        if now - start > timeout_s:
            process.kill()
            process.wait()
            return None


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

    sides = ["left"] if args.mono else ["left", "right"]
    dataset_root = args.image_cache.expanduser().resolve() / episode.name if args.image_cache else work / "dataset"
    dataset = dataset_root / "mav0"
    # The cached PNGs depend on the frame timestamps (time shift) and the undistorted view.
    key = dict(shift=shift, width=size[0], height=size[1], focal=float(args.focal), clock_offset_ns=CLOCK_OFFSET_NS)
    cached = args.image_cache and (dataset_root / "cache_key.json").is_file() and vio.read_json(
        dataset_root / "cache_key.json") == key and all(
        (dataset / f"cam{index}/data.csv").is_file() for index in range(len(sides)))
    if not cached:
        shutil.rmtree(dataset_root, ignore_errors=True)
    imu_rate = write_imu(episode, dataset / "imu0")
    for index, side in enumerate(sides):
        if cached:
            continue
        print(f"[{episode.name}] frames {side}", flush=True)
        write_frames(episode / "videos/chunk-000" / vio.CAMERAS[side] / "episode_000000.mp4",
                     dataset / f"cam{index}", image_ns, cameras[side], new_matrix, size)
    if args.image_cache and not cached:
        (dataset_root / "cache_key.json").write_text(json.dumps(key) + "\n", encoding="utf-8")
    write_calibration(work / "basalt_calib.json", new_matrix, size, transforms, imu_rate, args.noise, vignette)
    write_config(work / "basalt_config.json", args.config, args.overrides)
    manifest = dict(
        schema_version="1.0", backend="basalt", input_mode="qiyuxiyin_center_pinhole", session_dir=str(episode),
        T_imu_camera0=np.linalg.inv(transform_cam0_imu).tolist(), timeshift_cam_imu_s=shift,
        camera_mode="mono" if args.mono else "stereo", primary_camera=vio.CAMERAS["left"],
        cam_imu_source=str(args.cam_imu_report) if args.cam_imu_report else "cam_imu.py " + cam_imu.device_of(episode.name),
        stereo_calibration=str(stereo_path), basalt_config=str(args.config), config_overrides=args.overrides,
        imu_noise=args.noise, clock_offset_ns=CLOCK_OFFSET_NS)
    (work / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    trajectory = work / "run/trajectory"
    trajectory.mkdir(parents=True)
    command = [str(args.binary), "--dataset-path", str(dataset_root), "--dataset-type", "euroc",
               "--cam-calib", str(work / "basalt_calib.json"), "--config-path", str(work / "basalt_config.json"),
               "--show-gui", "0", "--save-trajectory", "euroc", "--use-imu", "1",
               "--use-double", "1" if args.use_double else "0", "--num-threads", str(args.threads)]
    print(f"[{episode.name}] Basalt ({manifest['camera_mode']}, primary=head_left)", flush=True)
    # basalt_vio occasionally aborts in IMU preintegration on a corrupted (t_ns=0) sample under
    # heavy load; the same input succeeds when rerun, so crashes (not timeouts) are retried.
    for attempt in range(args.retries + 1):
        (trajectory / "trajectory.csv").unlink(missing_ok=True)
        with (work / "basalt_console.log").open("a" if attempt else "w") as log:
            if attempt:
                log.write(f"\nRETRY {attempt} after returncode {code}\n")
                log.flush()
            code = run_basalt(command, trajectory, log, work / "basalt_console.log", args.timeout_s)
            if code is None:
                code = -1
                log.write(f"\nTIMEOUT after {args.timeout_s} s\n")
                break
        if code == 0:
            break
    manifest["attempts"] = attempt + 1
    (work / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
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
    if not args.keep_images and not args.image_cache:
        shutil.rmtree(dataset_root, ignore_errors=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episode", action="append", type=Path, required=True,
                        help="Converted episode, or a batch directory of episodes; repeatable")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--basalt-root", type=Path, default=DEFAULT_BASALT_ROOT)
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
    parser.add_argument("--retries", type=int, default=2, help="Reruns after a basalt_vio crash")
    parser.add_argument("--use-double", action="store_true", help="Double-precision estimator (default float)")
    parser.add_argument("--publish", action="store_true",
                        help="Write observation.relative_head_pose(+_status) into each episode (publish_vio.py); "
                             "trajectories failing the L1 checks are skipped")
    parser.add_argument("--keep-images", action="store_true", help="Keep the temporary EuRoC PNG dataset")
    parser.add_argument("--overwrite", action="store_true", help="Rerun episodes that already have summary.json")
    parser.add_argument("--image-cache", type=Path,
                        help="Keep the EuRoC PNG datasets here and reuse them across runs (parameter sweeps); "
                             "fill it once before running several sweeps against it in parallel")
    for name, default in IMU_NOISE.items():
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=default,
                            help=f"Continuous-time density (default {default:g})")
    parser.add_argument("--set", dest="overrides", action="append", type=parse_override, default=[],
                        metavar="KEY=VALUE",
                        help=f"Basalt config override on top of {CONFIG_OVERRIDES}; repeatable")
    args = parser.parse_args()
    if args.workers < 1 or args.threads < 1:
        parser.error("--workers and --threads must be >= 1")
    args.noise = {name: getattr(args, name) for name in IMU_NOISE}
    args.overrides = {**CONFIG_OVERRIDES, **dict(args.overrides)}

    root = args.basalt_root.expanduser().resolve()
    args.binary = find_binary(root, args.binary)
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
            result = process(episode, args, report or cam_imu.calibration(cam_imu.device_of(episode.name)), vignette)
        except Exception as error:
            print(f"FAILED {episode.name}: {error}", flush=True)
            return dict(episode=episode.name, status="failed", error=str(error))
        if args.publish and result.get("status") == "complete":
            from publish_vio import publish
            try:
                result["publish"] = publish(episode, args.output_root.expanduser().resolve() / episode.name)["status"]
            except (OSError, ValueError, KeyError) as error:
                result["publish"] = "failed"
                print(f"PUBLISH FAILED {episode.name}: {error}", flush=True)
        return result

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
        counts[result.get("status") or "unknown"] = counts.get(result.get("status") or "unknown", 0) + 1
        if "publish" in result:
            counts["publish_" + result["publish"]] = counts.get("publish_" + result["publish"], 0) + 1
    print(json.dumps(dict(episodes=len(episodes), **counts)), flush=True)
    return int(any(item.get("status") != "complete" for item in results))


if __name__ == "__main__":
    raise SystemExit(main())
