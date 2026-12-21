"""Convert one wuxihuazhi episode directory into a HumanCoin dataset.

A source episode is ``cloud-packages/{task_id}/{artifact}/episode_XXXXXX/``.
``rgb.mp4`` is a side-by-side 3840x1200 HEVC pair. Each eye is cropped to
1920x1200, undistorted as Kannala-Brandt with the first four
``radialDistortion`` coefficients, and stereo-rectified.

The supplier marks distortion order and ``T_I_C`` as unverified. The supplier
camera frame is OpenCV rotated -90 deg about the optical axis
(``x_cv = y_s``, ``y_cv = -x_s``); this was confirmed by hand projection and by
the image-based essential matrix (right camera on +x_cv). After converting to
OpenCV axes, ``cv2.fisheye.stereoRectify`` gives ``R1``/``R2``, and
``P1``/``P2`` are replaced by a shared centered virtual pinhole. Views are
``observation.images.head_left_rectified`` and
``observation.images.head_right_rectified``.

Hand points come from ``derived_v1/hand_tracking_21kp_v1.csv``. The top-level
``hand_tracking_21kp.csv`` maps OpenXR joints off by one: its finger ``MCP``
is the metacarpal base about 2 cm from the wrist and the real tip is dropped.
The v1 table takes OpenXR joints 7-10 per finger (MCP..TIP), as MediaPipe
expects. They use head pose as ``T_W_I`` and left RGB ``T_I_C``, then
left-multiply ``R1``. Inactive hands are zeros. IMU keeps its own clock.

With ``--face-weights``, faces are blurred in each rectified frame before its
only encode, using the detector and parameters of ``video_privacy_blur.base``;
each video feature records them under ``info.privacy_blur``.

``audio.m4a`` is decoded to PCM16 and stored as
``audios/chunk-000/observation.headband_microphone/episode_000000.wav`` with
an index parquet of fixed one-frame chunks (``sample_rate / top fps``
samples). ``derived/audio_timing.json`` gives the first sample's boottime and
the valid sample count; trailing AAC padding is dropped. An episode without
``audio.m4a`` has no audio feature.

Example:
  python format_convert/wuxihuazhi/convert_wuxihuazhi.py \\
    --source "$HOME/data/wuxihuazhi/probe/143424_episode_000001" \\
    --output-dir "$HOME/data/wuxihuazhi_humancoin/probe/143424_episode_000001"
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import wave

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from format_convert.field_naming import (
    HAND_LANDMARK_NAMES,
    MOTION_FEATURES,
    image_feature,
)
spec = importlib.util.spec_from_file_location("mf_layout", REPO / "src/mf_lerobot/utils.py")
layout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout)

CAMERAS = {
    "left": image_feature("head_left_rectified"),
    "right": image_feature("head_right_rectified"),
}
HAND_POINTS = {
    "left": "observation.raw_hand_left_points",
    "right": "observation.raw_hand_right_points",
}
HAND_TABLE = "derived_v1/hand_tracking_21kp_v1.csv"
MAX_BEHIND_CAMERA_RATIO = 0.05
SOURCE_JOINTS = (
    "WRIST",
    "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP",
    "INDEX_MCP", "INDEX_PIP", "INDEX_DIP", "INDEX_TIP",
    "MIDDLE_MCP", "MIDDLE_PIP", "MIDDLE_DIP", "MIDDLE_TIP",
    "RING_MCP", "RING_PIP", "RING_DIP", "RING_TIP",
    "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP",
)
POSE_NAMES = ["x", "y", "z", "qx", "qy", "qz", "qw"]
POINT_NAMES = [f"{joint}_{axis}" for joint in HAND_LANDMARK_NAMES for axis in ("x", "y", "z")]
IMU_NAMES = ["ax", "ay", "az", "gx", "gy", "gz"]
IMU_RATE_TOLERANCE = 0.01
IMU_MAX_GAP_PERIODS = 1.5
IMU_MAX_OFFSET_PERIODS = 0.6
IMU_MAX_TRIMMED_SAMPLES = 8
EYE_WIDTH = 1920
EYE_HEIGHT = 1200
AUDIO_KEY = "observation.headband_microphone"
AUDIO_PATH = "audios/chunk-{episode_chunk:03d}/{audio_key}/episode_{episode_index:06d}.wav"
# p_supplier = SUPPLIER_FROM_OPENCV @ p_opencv  (x_cv = y_s, y_cv = -x_s, z shared)
SUPPLIER_FROM_OPENCV = np.array(
    [[0.0, -1.0, 0.0],
     [1.0, 0.0, 0.0],
     [0.0, 0.0, 1.0]], dtype=np.float64)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_numeric(path, timestamps, values, names):
    columns = {"timestamp": pa.array(timestamps),
               "episode_index": pa.array(np.zeros(len(timestamps), dtype=np.int64))}
    for index, name in enumerate(names):
        columns[name] = pa.array(values[:, index])
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path)


def stats_of(array, count):
    values = np.asarray(array, dtype=np.float64)
    return dict(min=values.min(0).tolist(), max=values.max(0).tolist(),
                mean=values.mean(0).tolist(), std=values.std(0).tolist(), count=[count])


def nominal_fps(value):
    fps = float(value)
    if not math.isfinite(fps) or abs(fps - 30) >= 1:
        raise ValueError(f"Expected a measured rate near 30 fps, got {value}")
    return 30


def cpu_quota():
    """Return the process CPU budget, preferring the cgroup quota over host nproc."""
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    if cpu_max.is_file():
        quota, period = cpu_max.read_text(encoding="utf-8").split()
        if quota != "max" and period.isdigit() and int(period) > 0:
            return max(1, int(quota) // int(period))
    quota_path = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    period_path = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if quota_path.is_file() and period_path.is_file():
        quota, period = int(quota_path.read_text()), int(period_path.read_text())
        if quota > 0 and period > 0:
            return max(1, quota // period)
    return max(1, os.cpu_count() or 1)


def default_convert_threads():
    return max(1, min(4, cpu_quota()))


def configure_threads(threads):
    threads = max(1, int(threads))
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(threads)
    cv2.setNumThreads(threads)
    return threads


def video_description(path, ffprobe):
    """Read stream headers only. Frame counts come from timestamps and the encode loop."""
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,codec_name,pix_fmt,avg_frame_rate",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"ffprobe failed for {path}")
    stream = json.loads(result.stdout)["streams"][0]
    numerator, denominator = stream["avg_frame_rate"].split("/")
    return dict(width=int(stream["width"]), height=int(stream["height"]),
                codec=stream["codec_name"], pix_fmt=stream["pix_fmt"],
                fps=float(numerator) / float(denominator))


def decode_sbs_frames(source_video, ffmpeg, threads):
    """Yield BGR side-by-side frames from ffmpeg, without an extra OpenCV decode pass."""
    width, height = EYE_WIDTH * 2, EYE_HEIGHT
    frame_bytes = width * height * 3
    log = tempfile.NamedTemporaryFile(prefix="wuxihuazhi-decode-", suffix=".log", delete=False)
    log_path = Path(log.name)
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-threads", str(max(1, int(threads))),
        "-i", str(source_video), "-an", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-fps_mode", "passthrough", "pipe:1",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log)
    try:
        while True:
            buffer = process.stdout.read(frame_bytes)
            if not buffer:
                break
            if len(buffer) != frame_bytes:
                raise ValueError(f"Truncated raw frame from {source_video}")
            yield np.frombuffer(buffer, dtype=np.uint8).reshape(height, width, 3).copy()
        log.flush()
        stderr = log_path.read_text(errors="replace")
        if process.wait() != 0:
            raise RuntimeError(stderr.strip() or f"ffmpeg decode failed for {source_video}")
    except BaseException:
        if process.poll() is None:
            process.kill()
            process.wait()
        raise
    finally:
        if process.stdout:
            process.stdout.close()
        log.close()
        log_path.unlink(missing_ok=True)


def pose_to_matrix(pose):
    pose = np.asarray(pose, dtype=np.float64)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    matrix[:3, 3] = pose[:3]
    return matrix


def matrix_to_pose(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    pose = np.empty(7, dtype=np.float64)
    pose[:3] = matrix[:3, 3]
    pose[3:] = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return pose


def read_csv_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_rgb_timestamps(source):
    rows = read_csv_rows(source / "derived/rgb_timestamps.csv")
    if not rows:
        raise ValueError("No RGB timestamps")
    count = len(rows)
    indices = [int(row["frame_index"]) for row in rows]
    if indices != list(range(count)):
        raise ValueError("RGB frame indices must be consecutive from zero")
    boot = np.asarray([int(row["boottime_ns"]) for row in rows], dtype=np.int64)
    pts = np.asarray([int(row["pts_ns"]) for row in rows], dtype=np.int64)
    timestamps = (boot - boot[0]) / 1e9
    if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError("RGB timestamps must be finite and strictly increasing")
    return count, timestamps.astype(np.float64), boot, pts


def load_head_pose(source, count, boot):
    rows = read_csv_rows(source / "head_pose.csv")
    if len(rows) != count:
        raise ValueError(f"Head pose has {len(rows)} rows, expected {count}")
    poses = np.zeros((count, 7), dtype=np.float64)
    for index, row in enumerate(rows):
        stamp = int(row["timestamp_ns"])
        if abs(stamp - int(boot[index])) > 1:
            raise ValueError(f"Head pose timestamp mismatch at frame {index}")
        poses[index] = [
            float(row["pos_x"]), float(row["pos_y"]), float(row["pos_z"]),
            float(row["quat_x"]), float(row["quat_y"]), float(row["quat_z"]), float(row["quat_w"]),
        ]
    if not np.isfinite(poses).all():
        raise ValueError("Head pose has non-finite values")
    origin = pose_to_matrix(poses[0])
    relative = np.zeros_like(poses)
    for index, pose in enumerate(poses):
        relative[index] = matrix_to_pose(np.linalg.inv(origin) @ pose_to_matrix(pose))
    return poses.astype(np.float32), relative.astype(np.float32)


def camera_matrix(camera):
    intrinsics = camera["intrinsics"]
    return np.array(
        [[intrinsics["focalX"], 0.0, intrinsics["centerX"]],
         [0.0, intrinsics["focalY"], intrinsics["centerY"]],
         [0.0, 0.0, 1.0]], dtype=np.float64)


def distortion_coeffs(camera):
    coeffs = [float(value) for value in camera["intrinsics"]["radialDistortion"]]
    if len(coeffs) < 4:
        raise ValueError("Expected at least four radialDistortion coefficients")
    return np.asarray(coeffs[:4], dtype=np.float64).reshape(4, 1)


def load_camera_params(source):
    cameras = json.loads((source / "camera_params_rgb.json").read_text(encoding="utf-8"))["cameras"]
    by_eye = {camera["eye"]: camera for camera in cameras}
    if set(by_eye) != {"left", "right"}:
        raise ValueError("Expected left and right RGB cameras")
    for eye, camera in by_eye.items():
        if int(camera["width"]) != EYE_WIDTH or int(camera["height"]) != EYE_HEIGHT:
            raise ValueError(f"{eye} camera resolution is not {EYE_WIDTH}x{EYE_HEIGHT}")
    return by_eye


def imu_from_opencv_camera(camera):
    """``T_I_C`` with the camera axes converted to OpenCV (x right, y down, z forward)."""
    rotation = Rotation.from_quat(camera["extrinsics"]["rotation"]).as_matrix()
    position = np.asarray(camera["extrinsics"]["position"], dtype=np.float64)
    return rotation @ SUPPLIER_FROM_OPENCV, position


def left_to_right_extrinsic(cameras):
    """OpenCV left-to-right pose (``x_r = R x_l + T``) from supplier ``T_I_C``."""
    rotations = {}
    translations = {}
    for eye, camera in cameras.items():
        rotations[eye], translations[eye] = imu_from_opencv_camera(camera)
    rotation = rotations["right"].T @ rotations["left"]
    translation = rotations["right"].T @ (translations["left"] - translations["right"])
    return rotation, translation.reshape(3, 1)


def rectify_geometry(cameras):
    """Kannala-Brandt stereo rectification with a centered virtual pinhole.

    OpenCV ``R1``/``R2`` come from ``fisheye.stereoRectify`` on OpenCV-axis
    extrinsics; ``P1``/``P2`` are replaced by a shared centered projection with
    the mean source focal length.
    """
    size = (EYE_WIDTH, EYE_HEIGHT)
    matrices = {eye: camera_matrix(camera) for eye, camera in cameras.items()}
    distortions = {eye: distortion_coeffs(camera) for eye, camera in cameras.items()}
    rotation, translation = left_to_right_extrinsic(cameras)
    candidates = (
        (rotation, translation),
        (rotation.T, (-rotation.T @ translation.ravel()).reshape(3, 1)),
    )
    chosen = None
    for opencv_rotation, opencv_translation in candidates:
        r1, r2, default_p1, default_p2, _ = cv2.fisheye.stereoRectify(
            matrices["left"], distortions["left"], matrices["right"], distortions["right"],
            size, opencv_rotation, opencv_translation, flags=0, balance=0.0, fov_scale=1.0,
            newImageSize=size)
        if default_p2[0, 3] < 0 and abs(default_p2[1, 3]) <= 1e-6:
            chosen = (opencv_rotation, opencv_translation, r1, r2, default_p1, default_p2)
            break
    if chosen is None:
        raise ValueError("Stereo rectification is not horizontal positive-disparity")
    opencv_rotation, opencv_translation, r1, r2, default_p1, default_p2 = chosen
    baseline = float(np.linalg.norm(translation))
    if baseline <= 0:
        raise ValueError("Stereo baseline must be positive")
    focal = float(np.mean([
        matrices["left"][0, 0], matrices["left"][1, 1],
        matrices["right"][0, 0], matrices["right"][1, 1],
    ]))
    cx = EYE_WIDTH / 2.0
    cy = EYE_HEIGHT / 2.0
    p1 = np.array([[focal, 0.0, cx, 0.0],
                   [0.0, focal, cy, 0.0],
                   [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
    p2 = np.array([[focal, 0.0, cx, -focal * baseline],
                   [0.0, focal, cy, 0.0],
                   [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
    q = np.array([[1.0, 0.0, 0.0, -cx],
                  [0.0, 1.0, 0.0, -cy],
                  [0.0, 0.0, 0.0, focal],
                  [0.0, 0.0, -1.0 / baseline, 0.0]], dtype=np.float64)
    maps = {
        "left": cv2.fisheye.initUndistortRectifyMap(
            matrices["left"], distortions["left"], r1, p1, size, cv2.CV_32FC1),
        "right": cv2.fisheye.initUndistortRectifyMap(
            matrices["right"], distortions["right"], r2, p2, size, cv2.CV_32FC1),
    }
    return dict(
        maps=maps, R1=r1, R2=r2, P1=p1, P2=p2, Q=q,
        baseline_m=baseline, focal=focal,
        source_matrices=matrices, source_distortions=distortions,
        left_to_right_rotation=rotation, left_to_right_translation=translation,
        opencv_rotation=opencv_rotation, opencv_translation=opencv_translation,
        default_principal_point=(float(default_p1[0, 2]), float(default_p1[1, 2])),
    )


def transform_hands(rows, count, boot, head_pose, cameras, rectify_rotation):
    """World joints -> left RGB camera -> rectified left camera.

    A hand with any joint at or behind the rectified camera plane is stored as inactive; more
    than ``MAX_BEHIND_CAMERA_RATIO`` of a hand's active frames suggests bad extrinsics and fails.
    """
    left = cameras["left"]
    imu_from_camera, camera_in_imu = imu_from_opencv_camera(left)
    points = {side: np.zeros((count, 21, 3), dtype=np.float64) for side in HAND_POINTS}
    active_counts = {side: 0 for side in HAND_POINTS}
    behind_counts = {side: 0 for side in HAND_POINTS}
    seen = {side: np.zeros(count, dtype=bool) for side in HAND_POINTS}
    if len(rows) != count * 2:
        raise ValueError(f"Hand table has {len(rows)} rows, expected {count * 2}")
    for row in rows:
        index = int(row["frame_number"])
        side = row["side"]
        if side not in HAND_POINTS or not 0 <= index < count:
            raise ValueError(f"Unexpected hand row: frame={index} side={side}")
        if seen[side][index]:
            raise ValueError(f"Duplicate {side} hand at frame {index}")
        seen[side][index] = True
        stamp = int(row["timestamp_ns"])
        if abs(stamp - int(boot[index])) > 1:
            raise ValueError(f"{side} hand timestamp mismatch at frame {index}")
        if row["active"] != "1":
            continue
        world = np.empty((21, 3), dtype=np.float64)
        for joint_index, name in enumerate(SOURCE_JOINTS):
            world[joint_index] = [
                float(row[f"{name}_x"]), float(row[f"{name}_y"]), float(row[f"{name}_z"]),
            ]
        if not np.isfinite(world).all():
            raise ValueError(f"Non-finite {side} hand at frame {index}")
        head_t = head_pose[index, :3]
        head_r = Rotation.from_quat(head_pose[index, 3:]).as_matrix()
        imu = (head_r.T @ (world - head_t).T).T
        camera = (imu_from_camera.T @ (imu - camera_in_imu).T).T
        rectified = (rectify_rotation @ camera.T).T
        if np.any(rectified[:, 2] <= 0):
            behind_counts[side] += 1
            continue
        points[side][index] = rectified
        active_counts[side] += 1
    for side in HAND_POINTS:
        if not seen[side].all():
            raise ValueError(f"Missing {side} hand rows")
        tracked = active_counts[side] + behind_counts[side]
        if behind_counts[side] > MAX_BEHIND_CAMERA_RATIO * tracked:
            raise ValueError(f"{side} hand is behind the rectified left camera in "
                             f"{behind_counts[side]} of {tracked} active frames")
    return ({side: values.astype(np.float32) for side, values in points.items()},
            active_counts, behind_counts)


def imu_stream(rows, name):
    stamps = np.asarray([int(row["timestamp_ns"]) for row in rows], dtype=np.int64)
    if np.any(np.diff(stamps) <= 0):
        raise ValueError(f"{name} timestamps must be strictly increasing")
    values = np.asarray([[float(row["x"]), float(row["y"]), float(row["z"])] for row in rows],
                        dtype=np.float64)
    return stamps, values


def align_gyro(accel_stamps, gyro_stamps, gyro_values):
    """Resample gyro onto accel stamps when the sensors sample on offset clocks.

    Some devices interleave accel and gyro half a period apart, or jitter by a few
    hundred nanoseconds. Both streams must still be continuous at the same rate.
    """
    if len(accel_stamps) < 2 or len(gyro_stamps) < 2:
        raise ValueError("Accel and gyro timestamps differ")
    period = float(np.median(np.diff(accel_stamps)))
    gyro_period = float(np.median(np.diff(gyro_stamps)))
    if abs(gyro_period - period) > IMU_RATE_TOLERANCE * period:
        raise ValueError(f"Accel and gyro rates differ: {1e9 / period:.1f} vs {1e9 / gyro_period:.1f} Hz")
    for stamps, name in ((accel_stamps, "Accel"), (gyro_stamps, "Gyro")):
        if np.diff(stamps).max() > IMU_MAX_GAP_PERIODS * period:
            raise ValueError(f"{name} has a sample gap")
    keep = (accel_stamps >= gyro_stamps[0]) & (accel_stamps <= gyro_stamps[-1])
    if keep.sum() < 2 or (~keep).sum() > IMU_MAX_TRIMMED_SAMPLES:
        raise ValueError("Accel and gyro timestamps differ")
    stamps = accel_stamps[keep]
    right = np.searchsorted(gyro_stamps, stamps).clip(1, len(gyro_stamps) - 1)
    nearest = np.minimum(np.abs(gyro_stamps[right] - stamps), np.abs(stamps - gyro_stamps[right - 1]))
    if nearest.max() > IMU_MAX_OFFSET_PERIODS * period:
        raise ValueError(f"Accel and gyro timestamps differ by {nearest.max() / 1e6:.3f} ms")
    values = np.column_stack([np.interp(stamps, gyro_stamps, gyro_values[:, axis]) for axis in range(3)])
    return keep, values


def load_imu(source):
    accel = read_csv_rows(source / "accel.csv")
    gyro = read_csv_rows(source / "gyro.csv")
    if not accel or not gyro:
        raise ValueError("Missing IMU CSV")
    stamps, accel_values = imu_stream(accel, "Accel")
    gyro_stamps, gyro_values = imu_stream(gyro, "Gyro")
    if len(stamps) != len(gyro_stamps) or np.any(stamps != gyro_stamps):
        keep, gyro_values = align_gyro(stamps, gyro_stamps, gyro_values)
        stamps, accel_values = stamps[keep], accel_values[keep]
    values = np.hstack([accel_values, gyro_values])
    if not np.isfinite(values).all():
        raise ValueError("IMU has non-finite values")
    times = (stamps - stamps[0]) / 1e9
    duration = float(times[-1] - times[0]) if len(times) > 1 else 0.0
    rate = (len(times) - 1) / duration if duration > 0 else 0.0
    return times.astype(np.float64), values.astype(np.float32), rate


def load_audio(source, boot0, fps, ffmpeg):
    """Decode ``audio.m4a`` to int16 ``(samples, channels)`` aligned to the dataset clock.

    Returns ``None`` when the episode has no audio.
    """
    if not (source / "audio.m4a").is_file():
        return None
    timing = json.loads((source / "derived/audio_timing.json").read_text(encoding="utf-8"))
    rate, channels = int(timing["sample_rate"]), int(timing["channels"])
    # Some packages claim more valid samples than the re-encoded AAC holds; never read codec padding.
    valid = min(int(timing["valid_samples"]),
                int(timing.get("output_playable_samples", timing["valid_samples"])))
    if rate <= 0 or channels <= 0 or valid <= 0:
        raise ValueError(f"Invalid audio timing: {timing}")
    result = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(source / "audio.m4a"), "-f", "s16le",
         "-acodec", "pcm_s16le", "-ac", str(channels), "-ar", str(rate), "-"],
        capture_output=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Audio decode failed: {result.stderr.decode(errors='replace')}")
    samples = np.frombuffer(result.stdout, dtype="<i2").reshape(-1, channels)
    if len(samples) < valid:
        raise ValueError(f"Decoded {len(samples)} audio samples, audio_timing.json has {valid} valid")
    samples = samples[:valid]
    chunk = int(round(rate / fps))
    starts = np.arange(0, valid, chunk, dtype=np.int64)
    counts = np.minimum(chunk, valid - starts)
    origin = (int(timing["first_sample_boottime_ns"]) - int(boot0)) / 1e9
    return dict(samples=samples, rate=rate, channels=channels, chunk=chunk,
                timestamps=origin + starts / rate, counts=counts, origin_s=origin,
                clock_source=timing.get("clock_source"), processing_mode=timing.get("processing_mode"))


def write_audio(root, audio):
    """WAV plus the per-chunk index parquet in the HumanCOIN audio layout."""
    wav_path = root / AUDIO_PATH.format(episode_chunk=0, audio_key=AUDIO_KEY, episode_index=0)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(audio["channels"])
        handle.setsampwidth(2)
        handle.setframerate(audio["rate"])
        handle.writeframes(np.ascontiguousarray(audio["samples"]).tobytes())
    count = len(audio["counts"])
    pq.write_table(pa.table({
        "timestamp": pa.array(audio["timestamps"], type=pa.float64()),
        "episode_index": pa.array(np.zeros(count, dtype=np.int64)),
        "num_samples": pa.array(audio["counts"], type=pa.int64()),
    }), root / "data/chunk-000/episode_000000" / (AUDIO_KEY + ".parquet"))
    values = audio["samples"].astype(np.float32) / 32768.0
    stats = dict(min=values.min(0).tolist(), max=values.max(0).tolist(),
                 mean=values.mean(0).tolist(), std=values.std(0).tolist(), count=[len(values)])
    shape = [audio["chunk"]] if audio["channels"] == 1 else [audio["chunk"], audio["channels"]]
    names = ["samples"] if audio["channels"] == 1 else ["samples", "channels"]
    feature = dict(
        dtype="audio", shape=shape, names=names, sample_rate=audio["rate"],
        channels=audio["channels"], chunk_samples=audio["chunk"], sample_format="pcm_s16le",
        source_feature="audio.m4a", timing_source="derived/audio_timing.json",
        note=(f"first sample at boottime of audio_timing.first_sample_boottime_ns "
              f"({audio['origin_s']:+.6f} s on the dataset clock); supplier clock_source "
              f"{audio['clock_source']}, {audio['processing_mode']} AAC; hardware sync unverified"))
    return feature, stats


def privacy_config(face_weights, device="auto", threads=4):
    """Same detector and blur parameters as ``video_privacy_blur.base``."""
    from humancoin_datasets.video_privacy_blur.batch import sha256
    weights = Path(face_weights).expanduser().resolve(strict=True)
    return dict(face_weights=str(weights), weights_sha256=sha256(weights), device=device,
                threads=threads, conf=0.35, imgsz=960, scale=1.35, blur_strength=1.0,
                method="gaussian", nms_iou=0.5)


def face_blurrer(config):
    """Return ``blur(frame) -> boxes`` that blurs detected faces in place."""
    import torch
    from humancoin_datasets.video_privacy_blur.blur_ops import gaussian_inplace
    from humancoin_datasets.video_privacy_blur.detectors import FaceDetectorYOLO
    from humancoin_datasets.video_privacy_blur.utils import choose_device, expand_box, nms_merge

    torch.set_num_threads(config["threads"])
    detector = FaceDetectorYOLO(config["face_weights"], choose_device(config["device"]),
                                config["conf"], config["imgsz"])

    def blur(frame):
        height, width = frame.shape[:2]
        boxes = nms_merge(detector(frame), iou_thresh=config["nms_iou"])
        for box in boxes:
            gaussian_inplace(frame, *expand_box(*box, config["scale"], width, height),
                             config["blur_strength"])
        return len(boxes)

    return blur


def write_rectified_videos(source_video, targets, maps, count, fps, ffmpeg, blur=None, threads=1):
    """Return face boxes blurred per eye (zeros without ``blur``)."""
    threads = max(1, int(threads))
    processes = {}
    logs = {}
    try:
        for eye, target in targets.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            height, width = maps[eye][0].shape
            command = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
                "-r", f"{fps:.8f}", "-i", "pipe:0",
                "-an", "-c:v", "libx264", "-threads", str(threads),
                "-preset", "veryfast", "-crf", "18",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target),
            ]
            logs[eye] = target.with_suffix(".encode.log")
            processes[eye] = subprocess.Popen(
                command, stdin=subprocess.PIPE, stderr=logs[eye].open("wb"))
        frames = 0
        boxes = {eye: 0 for eye in targets}
        for frame in decode_sbs_frames(source_video, ffmpeg, threads):
            if frame.shape[0] != EYE_HEIGHT or frame.shape[1] != EYE_WIDTH * 2:
                raise ValueError(f"Unexpected SBS frame shape: {frame.shape}")
            eyes = {"left": frame[:, :EYE_WIDTH], "right": frame[:, EYE_WIDTH:]}
            for eye, image in eyes.items():
                rectified = cv2.remap(
                    image, maps[eye][0], maps[eye][1], cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT)
                if blur is not None:
                    boxes[eye] += blur(rectified)
                processes[eye].stdin.write(rectified.tobytes())
            frames += 1
            if frames == 1 or frames % 300 == 0:
                print(f"[rectify] {frames}", flush=True)
        for eye, process in processes.items():
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError(
                    f"{eye} encoder failed: {logs[eye].read_text(errors='replace')}")
            logs[eye].unlink(missing_ok=True)
        if frames != count:
            raise ValueError(f"Video frame count {frames} differs from data {count}")
        return boxes
    except BaseException:
        for process in processes.values():
            process.kill()
            process.wait()
        raise


def convert(source, output, ffprobe="ffprobe", ffmpeg="ffmpeg", privacy=None, threads=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    if not (source / "rgb.mp4").is_file():
        raise ValueError(f"Not a wuxihuazhi episode directory: {source}")
    layout_info = json.loads((source / "layout.json").read_text(encoding="utf-8"))
    if layout_info.get("profile") != "ego-open-dataset-v1":
        raise ValueError(f"Unexpected layout profile: {layout_info.get('profile')}")
    meta = json.loads((source / "meta.json").read_text(encoding="utf-8"))
    task = json.loads((source / "task.json").read_text(encoding="utf-8"))
    threads = configure_threads(default_convert_threads() if threads is None else threads)
    rgb = video_description(source / "rgb.mp4", ffprobe)
    if rgb["width"] != EYE_WIDTH * 2 or rgb["height"] != EYE_HEIGHT:
        raise ValueError(
            f"Expected side-by-side {EYE_WIDTH * 2}x{EYE_HEIGHT}, got {rgb['width']}x{rgb['height']}")
    measured_fps = rgb["fps"]
    top_fps = nominal_fps(measured_fps)
    count, timestamps, boot, pts_ns = load_rgb_timestamps(source)
    head_pose, relative_head = load_head_pose(source, count, boot)
    cameras = load_camera_params(source)
    geometry = rectify_geometry(cameras)
    hand_rows = read_csv_rows(source / HAND_TABLE)
    hands, active_counts, behind_counts = transform_hands(
        hand_rows, count, boot, head_pose, cameras, geometry["R1"])
    imu_times, imu_values, imu_rate = load_imu(source)
    audio = load_audio(source, boot[0], top_fps, ffmpeg)

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
    try:
        data = stage / "data/chunk-000/episode_000000"
        data.mkdir(parents=True)
        features, stats = {}, {}
        targets = {
            eye: stage / layout.DEFAULT_VIDEO_PATH.format(
                episode_chunk=0, episode_index=0, video_key=key)
            for eye, key in CAMERAS.items()
        }
        blur = face_blurrer(privacy) if privacy is not None else None
        face_boxes = write_rectified_videos(
            source / "rgb.mp4", targets, geometry["maps"], count, measured_fps, ffmpeg, blur, threads)
        for eye, key in CAMERAS.items():
            probed = video_description(targets[eye], ffprobe)
            if (probed["width"] != EYE_WIDTH or probed["height"] != EYE_HEIGHT
                    or abs(probed["fps"] - measured_fps) > 1e-3):
                raise ValueError(f"{eye} rectified video does not match the source clock: {probed}")
            projection = geometry["P1"] if eye == "left" else geometry["P2"]
            features[key] = dict(
                dtype="video", shape=[EYE_HEIGHT, EYE_WIDTH, 3],
                names=["height", "width", "channel"], fps=measured_fps,
                info={"video.codec": probed["codec"], "video.pix_fmt": probed["pix_fmt"],
                      "undistorted": True, "rectified": True, "delivered_views": 2,
                      "camera_model": "pinhole", "distortion_model": "none",
                      "source_model": "kannala_brandt",
                      "source_coefficient_order": "k1,k2,k3,k4",
                      "rectified_fx": float(projection[0, 0]),
                      "rectified_fy": float(projection[1, 1]),
                      "rectified_cx": float(projection[0, 2]),
                      "rectified_cy": float(projection[1, 2]),
                      "note": ("OpenCV R1/R2 with centered virtual P; supplier distortion "
                               "order and T_I_C remain unverified")})
            if privacy is not None:
                features[key]["info"]["privacy_blur"] = dict(
                    {name: privacy[name] for name in (
                        "method", "conf", "imgsz", "scale", "blur_strength", "nms_iou",
                        "weights_sha256")},
                    detector=Path(privacy["face_weights"]).name, face_boxes=face_boxes[eye])
            pq.write_table(pa.table({"timestamp": pa.array(timestamps),
                                     "episode_index": pa.array(np.zeros(count, dtype=np.int64))}),
                           data / (key + ".parquet"))

        numeric = []
        for side in HAND_POINTS:
            numeric.append((HAND_POINTS[side], hands[side].reshape(count, 63), POINT_NAMES, dict(
                coordinate_frame="rectified_left_camera", unit="meters",
                point_order=HAND_LANDMARK_NAMES, producer="wuxihuazhi",
                source_feature=HAND_TABLE,
                image_feature=CAMERAS["left"],
                coordinate_policy=(
                    "p_I = R_WI^T (p_W - t_WI); p_C = R_IC^T (p_I - t_IC); "
                    "X_rectified = R1 @ X_left_camera"),
                note=("inactive hands are zeros, including frames with a joint at or behind "
                      "the rectified camera plane; supplier T_I_C unverified"),
                active_frames=active_counts[side],
                behind_camera_frames_dropped=behind_counts[side])))
        numeric.append((MOTION_FEATURES["relative_head_pose"], relative_head, POSE_NAMES, dict(
            quaternion_order="xyzw", coordinate_frame="head_at_frame_0",
            source_feature="head_pose.csv")))
        numeric.append((MOTION_FEATURES["head_pose"], head_pose, POSE_NAMES, dict(
            quaternion_order="xyzw", coordinate_frame="supplier_world",
            source_feature="head_pose.csv",
            note="treated as T_W_I for the unverified hand transform")))
        numeric.append(("observation.source.rgb_timestamp_ns",
                        pts_ns.reshape(count, 1).astype(np.int64), ["timestamp_ns"], dict(
                            source_feature="derived/rgb_timestamps.csv", unit="nanoseconds")))
        numeric.append(("observation.source.boottime_ns",
                        boot.reshape(count, 1).astype(np.int64), ["timestamp_ns"], dict(
                            source_feature="derived/rgb_timestamps.csv", unit="nanoseconds")))
        for key, values, names, extra in numeric:
            write_numeric(data / (key + ".parquet"), timestamps, values, names)
            features[key] = dict(dtype=str(values.dtype), shape=[len(names)], names=names,
                                 fps=measured_fps, **extra)
            stats[key] = stats_of(values, count)

        write_numeric(data / (MOTION_FEATURES["imu"] + ".parquet"), imu_times, imu_values, IMU_NAMES)
        features[MOTION_FEATURES["imu"]] = dict(
            dtype=str(imu_values.dtype), shape=[6], names=IMU_NAMES, fps=imu_rate,
            sample_order="ax,ay,az,gx,gy,gz", unit="m/s^2 and rad/s",
            producer="wuxihuazhi", source_feature="accel.csv+gyro.csv")
        stats[MOTION_FEATURES["imu"]] = stats_of(imu_values, len(imu_times))
        if audio is not None:
            features[AUDIO_KEY], stats[AUDIO_KEY] = write_audio(stage, audio)

        index = dict(timestamp=pa.array(timestamps),
                     episode_index=pa.array(np.zeros(count, dtype=np.int64)),
                     frame_index=pa.array(np.arange(count)), index=pa.array(np.arange(count)),
                     task_index=pa.array(np.zeros(count, dtype=np.int64)))
        pq.write_table(pa.table(index), data / "master_index.parquet")
        converted = layout.create_empty_dataset_info(
            top_fps, {**features, **layout.DEFAULT_FEATURES},
            master_feature=CAMERAS["left"], robot_type="ego")
        converted.update(total_episodes=1, total_frames=count, total_tasks=1, total_videos=2,
                         splits={"train": "0:1"}, codebase_version="v2.1", audio_path=AUDIO_PATH)
        write_json(stage / "meta/info.json", converted)
        (stage / "meta/episodes.jsonl").write_text(
            json.dumps(dict(episode_index=0, tasks=[""], length=count), ensure_ascii=False) + "\n",
            encoding="utf-8")
        (stage / "meta/tasks.jsonl").write_text(
            json.dumps(dict(task_index=0, task=""), ensure_ascii=False) + "\n", encoding="utf-8")
        (stage / "meta/episodes_stats.jsonl").write_text(
            json.dumps(dict(episode_index=0, stats=jsonable(stats)), allow_nan=False) + "\n",
            encoding="utf-8")

        write_json(stage / "calibrations/cameras.json", {
            "note": ("source RGB Kannala-Brandt coeffs and T_I_C; supplier marks both "
                     "as unverified"),
            "cameras": cameras,
            "rectified": {
                eye: dict(
                    model="pinhole",
                    fx=float(geometry["P1" if eye == "left" else "P2"][0, 0]),
                    fy=float(geometry["P1" if eye == "left" else "P2"][1, 1]),
                    cx=float(geometry["P1" if eye == "left" else "P2"][0, 2]),
                    cy=float(geometry["P1" if eye == "left" else "P2"][1, 2]),
                    distortion_coeffs=[],
                    source_model="kannala_brandt",
                    source_distortion_coeffs=geometry["source_distortions"][eye].reshape(-1).tolist(),
                    source_coefficient_order="k1,k2,k3,k4",
                    rectification_rotation=geometry["R1" if eye == "left" else "R2"].tolist(),
                )
                for eye in ("left", "right")
            },
            "hand_transform": {
                "head_pose": "T_W_I",
                "left_rgb_extrinsic": "T_I_C from camera_params_rgb.json",
                "rectification": "X_rectified = R1 @ X_left_camera",
                "verified": False,
            },
        })
        write_json(stage / "calibrations/dataset_manifest.json", {
            "dataset_name": output.name,
            "sequence_name": "episode_000000",
            "reference_camera": "left",
            "camera_features": dict(CAMERAS),
            "stereo_pair": [CAMERAS["left"], CAMERAS["right"]],
            "extrinsics": {"baseline_m": geometry["baseline_m"]},
            "frame_policy": "source_order",
            "synchronization_checked": False,
            "undistorted": True,
            "rectified": True,
        })
        write_json(stage / "calibrations/rectify_params.yaml", {
            "pipeline": ("cv2.fisheye.stereoRectify R1/R2 + centered virtual P1/P2; "
                         "supplier distortion order unverified"),
            "balance": 0.0,
            "resolution": [EYE_WIDTH, EYE_HEIGHT],
            "baseline_m": geometry["baseline_m"],
            "default_opencv_principal_point": list(geometry["default_principal_point"]),
            "R1": geometry["R1"].tolist(),
            "R2": geometry["R2"].tolist(),
            "P1": geometry["P1"].tolist(),
            "P2": geometry["P2"].tolist(),
            "Q": geometry["Q"].tolist(),
            "left_to_right": np.block([
                [geometry["left_to_right_rotation"], geometry["left_to_right_translation"]],
                [np.zeros((1, 3)), np.ones((1, 1))],
            ]).tolist(),
            "source_cameras": {
                "model": "kannala_brandt",
                "coefficient_order": "k1,k2,k3,k4",
                "K_left": geometry["source_matrices"]["left"].tolist(),
                "D_left": geometry["source_distortions"]["left"].reshape(-1).tolist(),
                "K_right": geometry["source_matrices"]["right"].tolist(),
                "D_right": geometry["source_distortions"]["right"].reshape(-1).tolist(),
            },
        })
        display = task.get("display") or {}
        product = task.get("product_metadata") or {}
        write_json(stage / "annotation/raw_episode_000000_structured.json", dict(
            schema_version="1.0",
            episode_dir=str(output / "data/chunk-000/episode_000000"),
            source=dict(file=str(source), meta_status=meta.get("status")),
            task_description=display.get("instructions") or display.get("title"),
            task_name=None,
            subtask=[],
            scene_classification=dict(
                category=product.get("scene_level_1") or "unknown",
                area=product.get("scene_level_2") or "unknown",
                original_description=display.get("scene_label") or display.get("title")),
            annotation_provenance=dict(
                provider="wuxihuazhi",
                collection_task_id=product.get("collection_task_id") or meta.get("task_id"),
                item_index=meta.get("item_index"),
                supplier_title=display.get("title"),
                active_hand_frames=active_counts,
                behind_camera_hand_frames_dropped=behind_counts,
                imu_samples=len(imu_times),
                audio_samples=None if audio is None else len(audio["samples"]),
                note=("Kannala-Brandt undistortion and stereo rectification with centered "
                      "virtual P; supplier calib/undistort remain unverified"))))
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return dict(
        output=str(output), frames=count, measured_fps=measured_fps, top_fps=top_fps,
        baseline_m=geometry["baseline_m"],
        active_hand_frames=active_counts, behind_camera_hand_frames_dropped=behind_counts,
        imu_samples=len(imu_times),
        audio_samples=None if audio is None else len(audio["samples"]),
        meta_status=meta.get("status"), features=len(features),
        face_boxes=face_boxes if privacy is not None else None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--face-weights", type=Path,
                        help="Blur faces in both rectified views before they are encoded")
    parser.add_argument("--blur-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--blur-threads", type=int, default=4)
    parser.add_argument("--threads", type=int, default=0,
                        help="Decode/encode/OpenCV threads; 0 chooses from the CPU quota")
    args = parser.parse_args(argv)
    if args.blur_threads < 1 or args.threads < 0:
        parser.error("blur-threads must be positive and threads must be >= 0")
    source = args.source.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    privacy = (privacy_config(args.face_weights, args.blur_device, args.blur_threads)
               if args.face_weights is not None else None)
    threads = args.threads or default_convert_threads()
    print(json.dumps(convert(source, output, args.ffprobe, args.ffmpeg, privacy, threads),
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
