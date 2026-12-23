#!/usr/bin/env python3
"""Re-rectify one aiouzhineng segment from raw mcap and run Basalt stereo+IMU VIO.

The mcap window is decoded once. A few frames from that pass re-estimate the
stereo extrinsic; the cached frames are then remapped and written for Basalt.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
import yaml
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from scipy.spatial.transform import Rotation

sys.path.insert(0, "/home/zy/humancoin-datasets")
sys.path.insert(0, "/home/zy/humancoin-datasets/third_party/Multi-Frequency-LeRobot")
from format_convert.aiou.stereo import (  # noqa: E402
    CANONICAL_RECTIFIED_SIZE,
    _usable_rectified_pinhole,
    crop_maps_to_fixed,
)
from humancoin_datasets.lerobot_stereo_rectification.L1.compute import crop_output_maps  # noqa: E402
from humancoin_datasets.stereo_rectification.equidistant import EquidistantCameraModel  # noqa: E402

HOME = Path.home()
BASALT_BIN = Path(__import__("os").environ.get("BASALT_BIN", str(HOME / "software/basalt/bin/basalt_vio")))
BASALT_LIB = Path(__import__("os").environ.get("BASALT_LIB", str(HOME / "software/basalt/lib")))
BASE_CONFIG = Path(__import__("os").environ.get("BASALT_CONFIG", str(HOME / "software/basalt/etc/basalt/euroc_config.json")))
RAW_ROOT = Path(__import__("os").environ.get("AIOU_RAW_ROOT", str(HOME / "data/aiouzhineng")))
LEFT_TOPIC = "/sensor/EgoCentric_Camera_0/image/compressed"
RIGHT_TOPIC = "/sensor/EgoCentric_Camera_1/image/compressed"
PARQUET_DIR = "data/chunk-000/episode_000000"
N_SAMPLES = 8
WINDOW_PAD_S = 0.01


def stream_pairs(mcap_path, t_lo, t_hi, stop_after_k=None):
    """Yield (k, left_gray, right_gray) for the k-th stereo pair inside [t_lo, t_hi].

    Every message is decoded (H.264 needs its references); only frames whose
    message stamp is inside the window are counted.

    Stops once both cameras are past ``t_hi``, or after yielding ``stop_after_k``
    (inclusive) when that is set. Callers used to keep decoding the rest of a
    multi-GB mcap after the segment window, which wasted many minutes per segment.
    """
    decoders = {0: av.CodecContext.create("h264", "r"), 1: av.CodecContext.create("h264", "r")}
    counts = {0: 0, 1: 0}
    pending = {0: {}, 1: {}}
    next_k = 0
    past_hi = {0: False, 1: False}
    with mcap_path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for _, channel, _, msg in reader.iter_decoded_messages(topics=[LEFT_TOPIC, RIGHT_TOPIC]):
            cam = 0 if channel.topic == LEFT_TOPIC else 1
            ts = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if ts > t_hi:
                past_hi[cam] = True
            for frame in decoders[cam].decode(av.Packet(bytes(msg.data))):
                if not (t_lo <= ts <= t_hi):
                    continue
                k = counts[cam]
                counts[cam] += 1
                pending[cam][k] = frame.to_ndarray(format="gray")
            while next_k in pending[0] and next_k in pending[1]:
                yielded = next_k
                yield yielded, pending[0].pop(yielded), pending[1].pop(yielded)
                next_k += 1
                if stop_after_k is not None and yielded >= stop_after_k:
                    return
            if past_hi[0] and past_hi[1]:
                return


def estimate_from_samples(samples, K0, D0, K1, D1, baseline):
    sift = cv2.SIFT_create(4000)
    matcher = cv2.BFMatcher()
    p0, p1 = [], []
    for left, right in samples:
        k0, d0 = sift.detectAndCompute(left, None)
        k1, d1 = sift.detectAndCompute(right, None)
        good = [m for m, nb in matcher.knnMatch(d0, d1, k=2) if m.distance < 0.65 * nb.distance]
        p0 += [k0[m.queryIdx].pt for m in good]
        p1 += [k1[m.trainIdx].pt for m in good]
    p0, p1 = np.array(p0, float), np.array(p1, float)
    u0 = cv2.fisheye.undistortPoints(p0.reshape(-1, 1, 2), K0, D0).reshape(-1, 2)
    u1 = cv2.fisheye.undistortPoints(p1.reshape(-1, 1, 2), K1, D1).reshape(-1, 2)
    E, mask = cv2.findEssentialMat(u0, u1, np.eye(3), method=cv2.RANSAC, prob=0.9999, threshold=0.001)
    _, R, t_unit, _ = cv2.recoverPose(E, u0, u1, np.eye(3), mask=mask)
    T = t_unit.ravel() * baseline
    if T[0] > 0:
        T = -T
    return R, T, len(p0), int(mask.sum())


def estimate_extrinsic(mcap_path, t_lo, t_hi, n, K0, D0, K1, D1, baseline):
    sample_ks = set(np.linspace(0, n - 1, N_SAMPLES).astype(int).tolist())
    last_k = max(sample_ks)
    samples = []
    for k, left, right in stream_pairs(mcap_path, t_lo, t_hi, stop_after_k=last_k):
        if k in sample_ks:
            samples.append((left.copy(), right.copy()))
        if k >= last_k:
            break
    return estimate_from_samples(samples, K0, D0, K1, D1, baseline)


def rectify(K0, D0, K1, D1, R, T, size):
    m0 = EquidistantCameraModel(K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2], *D0)
    m1 = EquidistantCameraModel(K1[0, 0], K1[1, 1], K1[0, 2], K1[1, 2], *D1)
    params = EquidistantCameraModel.stereo_rectify(m0, m1, size, R, T, balance=0.0)
    params, replaced = _usable_rectified_pinhole(params, size, K0, K1, T.reshape(3, 1))
    maps = [m.generate_stereo_remap(params[f"R{i}"], params[f"P{i}"], *size)
            for i, m in enumerate((m0, m1), 1)]
    maps, params, size, _roi = crop_output_maps(maps, params, size)
    maps, params, size, _roi = crop_maps_to_fixed(
        maps, params, size, _roi, CANONICAL_RECTIFIED_SIZE)
    return params, maps, size, replaced


def to_pose(T):
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    return {"px": float(T[0, 3]), "py": float(T[1, 3]), "pz": float(T[2, 3]),
            "qx": float(q[0]), "qy": float(q[1]), "qz": float(q[2]), "qw": float(q[3])}


def rectified_videos(seg):
    """Converted stereo already rectified by the dataset converter."""
    root = Path(seg) / "videos/chunk-000"
    left = root / "observation.images.head_left_rectified/episode_000000.mp4"
    right = root / "observation.images.head_right_rectified/episode_000000.mp4"
    if left.is_file() and right.is_file():
        return left, right
    return None


def _extract_jpg(video, dest, count):
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
         "-frames:v", str(count), "-start_number", "0", "-q:v", "3",
         str(dest / "%06d.jpg")],
        check=True,
    )
    written = len(list(dest.glob("*.jpg")))
    if written != count:
        raise RuntimeError(f"ffmpeg wrote {written} frames from {video}, expected {count}")


def export_from_rectified_videos(seg, out, cam_ts, imu_tbl):
    """Build a Basalt EuRoC folder from converted rectified mp4s.

    Skips the raw mcap decode, extrinsic re-estimate, and remap. Those steps
    were decoding the same multi-GB recording twice per segment.
    """
    videos = rectified_videos(seg)
    if videos is None:
        return None
    from concurrent.futures import ThreadPoolExecutor

    left, right = videos
    rect = yaml.safe_load((seg / "calibrations/rectify_params.yaml").read_text())
    kalibr = yaml.safe_load((seg / "calibrations/camera_imu-camchain-imucam.yaml").read_text())
    n = len(cam_ts)
    imu_ts = imu_tbl["timestamp"].to_numpy()
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    cam0_dir = out / "mav0/cam0/data"
    cam1_dir = out / "mav0/cam1/data"
    imu_dir = out / "mav0/imu0"
    imu_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(f"[{Path(seg).name}] fast export from rectified mp4", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_extract_jpg, left, cam0_dir, n),
                   pool.submit(_extract_jpg, right, cam1_dir, n)]
        for future in futures:
            future.result()
    t_base = min(float(cam_ts[0]), float(imu_ts[0]))
    cam_ns = np.round((cam_ts - t_base) * 1e9).astype(np.int64) + 1_000_000_000
    for i in range(1, len(cam_ns)):
        if cam_ns[i] <= cam_ns[i - 1]:
            cam_ns[i] = cam_ns[i - 1] + 1
    names = [f"{i:06d}.jpg" for i in range(n)]
    for cam_idx in (0, 1):
        lines = ["#timestamp [ns],filename"] + [f"{int(ns)},{name}" for ns, name in zip(cam_ns, names)]
        (out / f"mav0/cam{cam_idx}/data.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ax, ay, az = imu_tbl["ax"].to_numpy(), imu_tbl["ay"].to_numpy(), imu_tbl["az"].to_numpy()
    gx, gy, gz = imu_tbl["gx"].to_numpy(), imu_tbl["gy"].to_numpy(), imu_tbl["gz"].to_numpy()
    imu_ns = np.round((imu_ts - t_base) * 1e9).astype(np.int64) + 1_000_000_000
    imu_lines = ["#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
                 "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]"]
    last_ns = -1
    for i, ns in enumerate(imu_ns):
        ns = int(ns)
        if ns <= last_ns:
            continue
        last_ns = ns
        imu_lines.append(f"{ns},{gx[i]:.9f},{gy[i]:.9f},{gz[i]:.9f},{ax[i]:.9f},{ay[i]:.9f},{az[i]:.9f}")
    (imu_dir / "data.csv").write_text("\n".join(imu_lines) + "\n", encoding="utf-8")
    imu_span = (imu_ns[-1] - imu_ns[0]) / 1e9
    imu_rate = len(imu_lines) / imu_span if imu_span > 0 else 120.0
    P1, P2 = np.array(rect["P1"], float), np.array(rect["P2"], float)
    R1 = np.array(rect["R1"], float)
    L2R = np.array(rect["left_to_right"], float)
    width, height = (int(v) for v in rect["resolution"])
    T_cam0_raw_imu = np.array(kalibr["cam0"]["T_cam_imu"], float)
    R1_4 = np.eye(4)
    R1_4[:3, :3] = R1
    T_imu_cam0 = np.linalg.inv(R1_4 @ T_cam0_raw_imu)
    T_imu_cam1 = T_imu_cam0 @ np.linalg.inv(L2R)
    calib = {"value0": {
        "T_imu_cam": [to_pose(T_imu_cam0), to_pose(T_imu_cam1)],
        "intrinsics": [
            {"camera_type": "pinhole", "intrinsics": {"fx": P1[0, 0], "fy": P1[1, 1], "cx": P1[0, 2], "cy": P1[1, 2]}},
            {"camera_type": "pinhole", "intrinsics": {"fx": P2[0, 0], "fy": P2[1, 1], "cx": P2[0, 2], "cy": P2[1, 2]}},
        ],
        "resolution": [[width, height], [width, height]],
        "vignette": [],
        "calib_accel_bias": [0.0] * 9,
        "calib_gyro_bias": [0.0] * 12,
        "imu_update_rate": float(imu_rate),
        "accel_noise_std": [0.05, 0.05, 0.05],
        "gyro_noise_std": [0.005, 0.005, 0.005],
        "accel_bias_std": [0.005, 0.005, 0.005],
        "gyro_bias_std": [0.0005, 0.0005, 0.0005],
        "cam_time_offset_ns": 0,
    }}
    (out / "basalt_calib.json").write_text(json.dumps(calib, indent=4) + "\n", encoding="utf-8")
    print(f"  exported {n} rectified pairs in {time.time() - started:.1f}s size={width}x{height}", flush=True)
    return n


def euroc_ready(path):
    """True when a previous attempt already left Basalt images and calibration."""
    path = Path(path)
    cam = path / "mav0/cam0/data"
    if not (path / "mav0/cam0/data.csv").is_file() or not (path / "basalt_calib.json").is_file() or not cam.is_dir():
        return False
    return sum(1 for item in cam.iterdir() if item.suffix.lower() in {".jpg", ".jpeg", ".png"}) >= 10


def _write_basalt_calib(out, cam_ts, imu_tbl, P1, P2, R1, L2R, width, height, kalibr):
    imu_ts = imu_tbl["timestamp"].to_numpy()
    t_base = min(float(cam_ts[0]), float(imu_ts[0]))
    cam_ns = np.round((cam_ts - t_base) * 1e9).astype(np.int64) + 1_000_000_000
    for i in range(1, len(cam_ns)):
        if cam_ns[i] <= cam_ns[i - 1]:
            cam_ns[i] = cam_ns[i - 1] + 1
    names = [f"{i:06d}.jpg" for i in range(len(cam_ts))]
    for cam_idx in (0, 1):
        lines = ["#timestamp [ns],filename"] + [f"{int(ns)},{name}" for ns, name in zip(cam_ns, names)]
        (out / f"mav0/cam{cam_idx}/data.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ax, ay, az = imu_tbl["ax"].to_numpy(), imu_tbl["ay"].to_numpy(), imu_tbl["az"].to_numpy()
    gx, gy, gz = imu_tbl["gx"].to_numpy(), imu_tbl["gy"].to_numpy(), imu_tbl["gz"].to_numpy()
    imu_dir = out / "mav0/imu0"
    imu_dir.mkdir(parents=True, exist_ok=True)
    imu_ns = np.round((imu_ts - t_base) * 1e9).astype(np.int64) + 1_000_000_000
    imu_lines = ["#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
                 "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]"]
    last_ns = -1
    for i, ns in enumerate(imu_ns):
        ns = int(ns)
        if ns <= last_ns:
            continue
        last_ns = ns
        imu_lines.append(f"{ns},{gx[i]:.9f},{gy[i]:.9f},{gz[i]:.9f},{ax[i]:.9f},{ay[i]:.9f},{az[i]:.9f}")
    (imu_dir / "data.csv").write_text("\n".join(imu_lines) + "\n", encoding="utf-8")
    imu_span = (float(imu_ns[-1]) - float(imu_ns[0])) / 1e9
    imu_rate = (len(imu_lines) - 1) / imu_span if imu_span > 0 else 120.0
    T_cam0_raw_imu = np.array(kalibr["cam0"]["T_cam_imu"], float)
    R1_4 = np.eye(4)
    R1_4[:3, :3] = np.array(R1, float)
    T_imu_cam0 = np.linalg.inv(R1_4 @ T_cam0_raw_imu)
    T_imu_cam1 = T_imu_cam0 @ np.linalg.inv(np.array(L2R, float))
    P1, P2 = np.array(P1, float), np.array(P2, float)
    calib = {"value0": {
        "T_imu_cam": [to_pose(T_imu_cam0), to_pose(T_imu_cam1)],
        "intrinsics": [
            {"camera_type": "pinhole", "intrinsics": {"fx": P1[0, 0], "fy": P1[1, 1], "cx": P1[0, 2], "cy": P1[1, 2]}},
            {"camera_type": "pinhole", "intrinsics": {"fx": P2[0, 0], "fy": P2[1, 1], "cx": P2[0, 2], "cy": P2[1, 2]}},
        ],
        "resolution": [[int(width), int(height)], [int(width), int(height)]],
        "vignette": [],
        "calib_accel_bias": [0.0] * 9,
        "calib_gyro_bias": [0.0] * 12,
        "imu_update_rate": float(imu_rate),
        "accel_noise_std": [0.05, 0.05, 0.05],
        "gyro_noise_std": [0.005, 0.005, 0.005],
        "accel_bias_std": [0.005, 0.005, 0.005],
        "gyro_bias_std": [0.0005, 0.0005, 0.0005],
        "cam_time_offset_ns": 0,
    }}
    (out / "basalt_calib.json").write_text(json.dumps(calib, indent=4) + "\n", encoding="utf-8")


def export_one_pass(seg, out, cam_ts, imu_tbl, raw_mcap, t_lo, t_hi):
    """Decode the segment once, re-estimate the stereo extrinsic, then rectify.

    Frames are cached as a raw memmap during that single mcap read. Extrinsic
    samples come from the same frames, so nothing is decoded a second time.
    """
    from concurrent.futures import ThreadPoolExecutor

    geom = json.loads((seg / "calibrations/source_geometry.json").read_text())
    rect_old = yaml.safe_load((seg / "calibrations/rectify_params.yaml").read_text())
    kalibr = yaml.safe_load((seg / "calibrations/camera_imu-camchain-imucam.yaml").read_text())
    K0 = np.array(geom["source_intrinsics"]["left"], float)
    K1 = np.array(geom["source_intrinsics"]["right"], float)
    D0 = np.array(geom["source_distortion"]["left"], float)
    D1 = np.array(geom["source_distortion"]["right"], float)
    L2R_old = np.array(rect_old["left_to_right"], float)
    baseline = float(np.linalg.norm(L2R_old[:3, 3]))
    n = len(cam_ts)
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    sample_ks = set(np.linspace(0, n - 1, N_SAMPLES).astype(int).tolist())
    samples = []
    raw0 = raw1 = None
    cache_paths = []
    written = 0
    height = width = None
    started = time.time()
    print(f"[{Path(seg).name}] one-pass mcap decode + re-estimate", flush=True)
    try:
        for k, left, right in stream_pairs(raw_mcap, t_lo, t_hi, stop_after_k=n - 1):
            if raw0 is None:
                height, width = int(left.shape[0]), int(left.shape[1])
                cache_paths = [out / "_cache_cam0.u8", out / "_cache_cam1.u8"]
                raw0 = np.memmap(cache_paths[0], dtype=np.uint8, mode="w+", shape=(n, height, width))
                raw1 = np.memmap(cache_paths[1], dtype=np.uint8, mode="w+", shape=(n, height, width))
            if left.shape[:2] != (height, width) or right.shape[:2] != (height, width):
                raise RuntimeError(f"frame {k} size changed")
            raw0[k] = left
            raw1[k] = right
            if k in sample_ks:
                samples.append((left.copy(), right.copy()))
            written += 1
            if written % 500 == 0:
                print(f"  decoded {written}/{n}", flush=True)
            if written >= n:
                break
        if written != n:
            raise RuntimeError(f"decoded {written} stereo pairs, expected {n}")
        raw0.flush()
        raw1.flush()
        print(f"  decoded {n} pairs in {time.time() - started:.1f}s", flush=True)
        R, T, n_match, n_inlier = estimate_from_samples(samples, K0, D0, K1, D1, baseline)
        r_old = cv2.Rodrigues(L2R_old[:3, :3])[0].ravel()
        r_new = cv2.Rodrigues(R)[0].ravel()
        print(f"  extrinsic from {n_match} matches ({n_inlier} inliers)")
        print(f"  rot deg old={np.round(np.degrees(r_old), 3)} new={np.round(np.degrees(r_new), 3)}")
        print(f"  T old={np.round(L2R_old[:3, 3], 5)} new={np.round(T, 5)}")
        params, maps, out_size, replaced = rectify(K0, D0, K1, D1, R, np.asarray(T, float).reshape(3, 1), (width, height))
        ow, oh = int(out_size[0]), int(out_size[1])
        print(f"  rectify out={ow}x{oh} pinhole_replaced={replaced} fx={params['P1'][0, 0]:.2f}")
        cam0_dir = out / "mav0/cam0/data"
        cam1_dir = out / "mav0/cam1/data"
        cam0_dir.mkdir(parents=True, exist_ok=True)
        cam1_dir.mkdir(parents=True, exist_ok=True)
        jpeg = [int(cv2.IMWRITE_JPEG_QUALITY), 90]
        names = [f"{i:06d}.jpg" for i in range(n)]

        def save_pair(index):
            left_rect = cv2.remap(np.array(raw0[index]), maps[0][0], maps[0][1], cv2.INTER_LINEAR)
            right_rect = cv2.remap(np.array(raw1[index]), maps[1][0], maps[1][1], cv2.INTER_LINEAR)
            cv2.imwrite(str(cam0_dir / names[index]), left_rect, jpeg)
            cv2.imwrite(str(cam1_dir / names[index]), right_rect, jpeg)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(save_pair, range(n), chunksize=8))
        L2R = np.eye(4)
        L2R[:3, :3] = R
        L2R[:3, 3] = np.asarray(T, float).reshape(3)
        _write_basalt_calib(out, cam_ts, imu_tbl, params["P1"], params["P2"], params["R1"], L2R, ow, oh, kalibr)
        print(f"  one-pass export finished in {time.time() - started:.1f}s", flush=True)
        return n
    finally:
        del raw0, raw1
        for path in cache_paths:
            path.unlink(missing_ok=True)


def clear_euroc_images(out):
    for cam in ("cam0", "cam1"):
        image_dir = Path(out) / f"mav0/{cam}/data"
        if not image_dir.is_dir():
            continue
        for path in image_dir.iterdir():
            if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                path.unlink()


def orb_dy_check(left_png, right_png):
    a = cv2.imread(str(left_png), cv2.IMREAD_GRAYSCALE)
    b = cv2.imread(str(right_png), cv2.IMREAD_GRAYSCALE)
    orb = cv2.ORB_create(2000)
    k0, d0 = orb.detectAndCompute(a, None)
    k1, d1 = orb.detectAndCompute(b, None)
    ms = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d0, d1), key=lambda m: m.distance)[:200]
    if not ms:
        return "no matches"
    q0 = np.array([k0[m.queryIdx].pt for m in ms])
    q1 = np.array([k1[m.trainIdx].pt for m in ms])
    dy = q0[:, 1] - q1[:, 1]
    return f"dy p50={np.median(dy):.2f}px, |dy|<5px={(np.abs(dy) < 5).sum()}/{len(dy)}"




def publish_relative_head_pose(segment, traj_path, quality):
    """Write Basalt TUM poses into the LeRobot multi-frequency layout."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    feature = "observation.relative_head_pose"
    status_feature = "observation.relative_head_pose_status"
    names = ["x", "y", "z", "qx", "qy", "qz", "qw"]
    status_codes = {
        "valid": 0,
        "initializing": 1,
        "imu_unavailable": 2,
        "state_not_advanced": 3,
        "invalid_state": 4,
        "not_processed": 5,
        "not_requested": 6,
        "no_stereo_pair": 7,
        "not_estimated": 8,
    }
    left = pq.read_table(segment / "data/chunk-000/episode_000000/observation.images.head_left_rectified.parquet")
    times = left["timestamp"].to_numpy()
    episode_index = left["episode_index"]
    traj = np.loadtxt(traj_path)
    if traj.ndim == 1:
        traj = traj.reshape(1, -1)
    traj_t = traj[:, 0]
    traj_pos = traj[:, 1:4]
    traj_quat = traj[:, 4:8]  # xyzw
    # EuRoC export shifted camera time by +1.0 s relative to (cam_ts - t_base).
    cam_rel = times - float(times[0]) + 1.0
    values = np.full((len(times), 7), np.nan)
    statuses = np.full(len(times), status_codes["not_estimated"], dtype=np.int64)
    matched = []
    for index, stamp in enumerate(cam_rel):
        j = int(np.argmin(np.abs(traj_t - stamp)))
        if abs(traj_t[j] - stamp) > 0.05:
            continue
        matched.append((index, j))
        statuses[index] = status_codes["valid"]
    if not matched:
        raise ValueError("No Basalt poses aligned to camera timestamps")
    origin_pos = traj_pos[matched[0][1]].copy()
    origin_q = traj_quat[matched[0][1]].copy()
    # Relative translation in the first-pose frame; keep absolute quaternion delta.
    from scipy.spatial.transform import Rotation
    origin_R = Rotation.from_quat(origin_q)
    previous = None
    for index, j in matched:
        rel_t = origin_R.inv().apply(traj_pos[j] - origin_pos)
        rel_q = (origin_R.inv() * Rotation.from_quat(traj_quat[j])).as_quat()
        if previous is not None and np.dot(previous, rel_q) < 0:
            rel_q = -rel_q
        previous = rel_q
        values[index] = [*rel_t, *rel_q]
    data = segment / "data/chunk-000/episode_000000"
    data.mkdir(parents=True, exist_ok=True)
    base = dict(timestamp=pa.array(times, type=pa.float64()), episode_index=episode_index)
    pq.write_table(
        pa.table({**base, **{name: pa.array(values[:, i], type=pa.float64()) for i, name in enumerate(names)}}),
        data / f"{feature}.parquet")
    pq.write_table(
        pa.table({**base, "status": pa.array(statuses, type=pa.int64())}),
        data / f"{status_feature}.parquet")
    info_path = segment / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    feature_spec = dict(
        dtype="float64", shape=[7], names=names, fps=info["fps"],
        frame_convention="T_first_valid_basalt_current", translation_unit="m",
        quaternion_convention="Hamilton xyzw", source="Basalt stereo+IMU",
        invalid_value="NaN", reference="per-episode first valid Basalt pose")
    status_spec = dict(dtype="int64", shape=[1], names=["status"], fps=info["fps"], status_codes=status_codes)
    info["features"][feature] = feature_spec
    info["features"][status_feature] = status_spec
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    stats_path = segment / "meta/episodes_stats.jsonl"
    records = [json.loads(line) for line in stats_path.read_text(encoding="utf-8").splitlines() if line.strip()] if stats_path.exists() else []
    episode = int(episode_index[0].as_py())
    record = next((row for row in records if row.get("episode_index") == episode), None)
    if record is None:
        record = dict(episode_index=episode, stats={})
        records.append(record)
    valid = statuses == status_codes["valid"]
    def statistics(v):
        return dict(min=v.min(axis=0).tolist(), max=v.max(axis=0).tolist(),
                    mean=v.mean(axis=0).tolist(), std=v.std(axis=0).tolist(), count=[len(v)])
    record.setdefault("stats", {})
    record["stats"][feature] = statistics(values[valid])
    record["stats"][status_feature] = statistics(statuses[:, None])
    stats_path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in records), encoding="utf-8")
    report_dir = segment / "vio/chunk-000/episode_000000"
    report_dir.mkdir(parents=True, exist_ok=True)
    report = dict(
        estimator="basalt", use_imu=True, status="done" if quality["stable"] else "failed_quality",
        quality=quality, poses_matched=int(valid.sum()), frame_count=int(len(times)))
    (report_dir / "basalt_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    # Compatibility with the pipeline reuse helper that looks for OpenVINS selection files.
    selection = dict(policy="basalt-imu", selected_mode="basalt-imu", attempts=[dict(
        mode="basalt-imu", status=report["status"], quality=dict(
            status="passed" if quality["stable"] else "failed",
            reasons=[] if quality["stable"] else ["basalt_unstable"],
            **{k: quality[k] for k in (
                "path_length_m", "max_distance_from_start_m", "max_step_m", "max_speed_m_s",
                "pose_count", "frame_count", "valid_ratio")}
        ))])
    (report_dir / "fallback_selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segment", required=True, type=Path, help="aiou segment dir, e.g. ..._2")
    ap.add_argument("--out", required=True, type=Path, help="output dir for this segment")
    ap.add_argument("--raw-mcap", type=Path, default=None, help="default: RAW_ROOT/<episode>/dataset.mcap")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = whole segment")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--publish-segment", type=Path, default=None,
                    help="Write observation.relative_head_pose into this LeRobot segment")
    ap.add_argument("--keep-euroc-images", action="store_true",
                    help="Keep mav0 camera images after Basalt finishes (default: delete them)")
    ap.add_argument("--from-rectified", action="store_true",
                    help="Use the converted rectified mp4 and its static calibration. Default re-estimates the extrinsic from one mcap decode.")
    args = ap.parse_args()

    seg = args.segment
    raw_mcap = args.raw_mcap
    if raw_mcap is None:
        # segment: .../<episode>/<episode>_N  or legacy flat .../<episode>_N
        episode_name = seg.parent.name if seg.parent.name.startswith("episode_") else seg.name.rsplit("_", 1)[0]
        candidates = [
            RAW_ROOT / episode_name / "dataset.mcap",
            RAW_ROOT / "batch_0000001" / episode_name / "dataset.mcap",
        ]
        # Prefer an explicit --raw-root batch folder if provided via env AIOU_RAW_BATCH.
        batch = __import__("os").environ.get("AIOU_RAW_BATCH")
        if batch:
            candidates.insert(0, Path(batch) / episode_name / "dataset.mcap")
        raw_mcap = next((path for path in candidates if path.is_file()), candidates[0])
    pq_dir = seg / PARQUET_DIR
    cam_ts = pq.read_table(pq_dir / "observation.images.head_left_rectified.parquet")["timestamp"].to_numpy()
    imu_tbl = pq.read_table(pq_dir / "observation.imu.parquet")
    n = len(cam_ts) if args.max_frames <= 0 else min(len(cam_ts), args.max_frames)
    cam_ts = cam_ts[:n]
    t_lo = float(cam_ts[0]) - WINDOW_PAD_S
    t_hi = float(cam_ts[-1]) + WINDOW_PAD_S
    raw_mcap = Path(raw_mcap)
    if args.from_rectified:
        if rectified_videos(seg) is None:
            raise FileNotFoundError(f"rectified videos missing: {seg}")
        n = export_from_rectified_videos(seg, args.out, cam_ts, imu_tbl)
    else:
        if not raw_mcap.is_file():
            raise FileNotFoundError(f"raw mcap not found: {raw_mcap}")
        n = export_one_pass(seg, args.out, cam_ts, imu_tbl, raw_mcap, t_lo, t_hi)
    return _finish_basalt(seg, args.out, n, args, use_imu="1", log_name="basalt_console.log", tag="")


def _finish_basalt(seg, out, n, args, *, use_imu, log_name, tag):
    out = Path(out)
    cfg = json.loads(BASE_CONFIG.read_text())["value0"]
    cfg["config.optical_flow_levels"] = 6
    cfg["config.optical_flow_max_iterations"] = 10
    cfg["config.optical_flow_detection_grid_size"] = 45
    cfg["config.optical_flow_epipolar_error"] = 0.005
    cfg["config.vio_obs_std_dev"] = 1.5
    cfg["config.vio_min_triangulation_dist"] = 0.03
    (out / "vio_config.json").write_text(json.dumps({"value0": cfg}, indent=4) + "\n", encoding="utf-8")

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{BASALT_LIB}:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = [str(BASALT_BIN), "--dataset-path", str(out), "--cam-calib", str(out / "basalt_calib.json"),
           "--dataset-type", "euroc", "--config-path", str(out / "vio_config.json"),
           "--show-gui", "0", "--use-imu", str(use_imu), "--num-threads", str(args.threads),
           "--save-trajectory", "tum"]
    log = out / log_name
    t_vio = time.time()
    with log.open("w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=out, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    print(f"  basalt_vio returncode={rc} in {time.time() - t_vio:.1f}s (log: {log})")

    traj = out / "trajectory.txt"
    if rc != 0 or not traj.exists() or traj.stat().st_size == 0:
        print(f"RESULT {seg.name}: FAILED (basalt rc={rc})")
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
    print(f"  path={steps.sum():.2f} m  max_dist_from_start={max_dist:.2f} m  net={np.linalg.norm(pos[-1] - pos[0]):.2f} m")
    print(f"  max_step={steps.max():.3f} m  p99_step={np.percentile(steps, 99):.4f} m  max_speed={spd.max():.2f} m/s  steps>1m={big}")
    print(f"RESULT {seg.name}: {'STABLE' if stable else 'DIVERGED/UNSTABLE'}")
    quality = dict(
        stable=bool(stable), path_length_m=float(steps.sum()),
        max_distance_from_start_m=float(max_dist), max_step_m=float(steps.max()),
        max_speed_m_s=float(spd.max()), pose_count=int(len(d)), frame_count=int(n),
        valid_ratio=float(len(d) / max(n, 1)), net_displacement_m=float(np.linalg.norm(pos[-1] - pos[0])))
    publish_target = args.publish_segment or seg
    report = publish_relative_head_pose(publish_target, traj, quality)
    print(json.dumps(dict(episode=str(publish_target), status=report["status"], quality=quality), ensure_ascii=False), flush=True)
    if not args.keep_euroc_images and stable:
        clear_euroc_images(out)
    return 0 if stable else 2


if __name__ == "__main__":
    raise SystemExit(main())
