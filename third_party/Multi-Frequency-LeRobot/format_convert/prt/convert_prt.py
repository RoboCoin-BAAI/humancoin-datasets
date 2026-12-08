"""Convert PRT chunks to HumanCOIN with undistorted, rectified color stereo."""

import argparse
from fractions import Fraction
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import mkdtemp
import xml.etree.ElementTree as ET

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from format_convert.field_naming import MOTION_FEATURES, image_feature

spec = importlib.util.spec_from_file_location("prt_layout", ROOT / "src/mf_lerobot/utils.py")
layout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout)
EPISODE = dict(episode_chunk=0, episode_index=0)
CAMERAS = {side: image_feature(f"head_{side}_rectified") for side in ("left", "right")}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_calibration(chunk):
    directory = chunk / "calibrations"
    source = json.loads((directory / "source.json").read_text(encoding="utf-8"))
    device = source["device_id"]
    if (not re.fullmatch(r"[0-9]{22}", device)
            or source.get("selected_video_streams") != ["vst_left", "vst_right"]
            or not source["source_uri"].rstrip("/").endswith(
                f"/{device}/{json.loads((chunk / 'chunk_timestamps.json').read_text())['parent_session_id']}/{chunk.name}")):
        raise ValueError("Chunk source, device and selected stereo streams do not agree")
    if "calibration_sha256" in source:
        digest = source["calibration_sha256"]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid archived calibration SHA-256")
        if len(chunk.parents) < 5 or not re.fullmatch(r"batch_[0-9]{7,}", chunk.parents[3].name):
            raise ValueError("Archived calibration needs the original batch directory layout")
        raw_root = chunk.parents[4]
        archive = (raw_root.parent if raw_root.name == "raw" else raw_root) / "calibration_archive"
        path = archive / device / f"{digest}.xml"
        if archive.is_symlink() or path.parent.is_symlink():
            raise ValueError(f"Calibration archive cannot use symbolic links: {path}")
    else:
        if source.get("calibration_path") != f"{device}.xml":
            raise ValueError("Invalid legacy calibration path")
        path = directory / f"{device}.xml"
    if path.is_symlink():
        raise ValueError("Calibration XML must be a regular file")
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if "calibration_sha256" in source and digest != source["calibration_sha256"]:
        raise ValueError(f"Archived calibration SHA-256 mismatch: {path}")
    root = ET.fromstring(raw)
    if root.tag != "DeviceConfiguration":
        raise ValueError("Expected a DeviceConfiguration calibration XML")
    cameras = []
    for side in CAMERAS:
        entries = [c for c in root.findall("Camera") if c.get("name") == f"rgb-{side}"]
        if len(entries) != 1:
            raise ValueError(f"Expected exactly one rgb-{side} calibration")
        calibration, rig = entries[0].find("Calibration"), entries[0].find("Rig")
        if calibration is None or rig is None or calibration.get("model") != "FISHEYE_4_PARAMETERS":
            raise ValueError(f"Unsupported rgb-{side} camera model")
        size = tuple(int(v) for v in calibration.attrib["size"].split())
        fx, fy = map(float, calibration.attrib["focal_length"].split())
        cx, cy = map(float, calibration.attrib["principal_point"].split())
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
        d = np.array([float(v) for v in calibration.attrib["radial_distortion"].split()])
        r = np.array([float(v) for v in rig.attrib["rowMajorRotationMat"].split()]).reshape(3, 3)
        t = np.array([float(v) for v in rig.attrib["translation"].split()])
        if (len(size) != 2 or min(size) <= 0 or size[0] % 2 or min(fx, fy) <= 0
                or not all(np.isfinite(v).all() for v in (k, d, r, t))
                or len(d) < 4 or np.any(d[4:] != 0) or t.shape != (3,)
                or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(r), 1, atol=1e-5)):
            raise ValueError(f"Invalid rgb-{side} calibration")
        cameras.append((k, d[:4], r, t, size))
    if cameras[0][4] != cameras[1][4]:
        raise ValueError("Left/right calibrated image dimensions differ")
    return cameras, device, digest


def stereo_geometry(cameras):
    k1, d1, left_r, left_t, size = cameras[0]
    k2, d2, right_r, right_t, _ = cameras[1]
    # Rig maps the common reference into each camera; verified on source stereo images.
    rotation = right_r @ left_r.T
    translation = right_t - rotation @ left_t
    if np.linalg.norm(translation) <= 1e-9:
        raise ValueError("Stereo baseline is zero")
    r1, r2, p1, p2, q = cv2.fisheye.stereoRectify(
        k1, d1, k2, d2, size, rotation, translation.reshape(3, 1),
        flags=cv2.CALIB_ZERO_DISPARITY, newImageSize=size, balance=0.,
    )
    if (not all(np.isfinite(v).all() for v in (r1, r2, p1, p2, q))
            or p1[0, 0] <= 0 or p2[0, 3] >= 0 or abs(p2[1, 3]) > 1e-6
            or not np.allclose(r2 @ rotation, r1, atol=1e-5)):
        raise ValueError("Expected horizontal stereo with positive disparity")
    maps = [cv2.fisheye.initUndistortRectifyMap(k, d, r, p, size, cv2.CV_32FC1)
            for (k, d, _, _, _), r, p in zip(cameras, (r1, r2), (p1, p2))]
    width, height = size
    valid = [(x >= 2) & (x < width - 2) & (y >= 2) & (y < height - 2) for x, y in maps]
    rows = np.flatnonzero((valid[0] & valid[1]).all(axis=1))
    if len(rows) < 2 or np.any(np.diff(rows) != 1):
        raise ValueError("No contiguous common valid crop spanning the image width")
    top, bottom = int(rows[0]), int(rows[0]) + len(rows) - len(rows) % 2
    p1[1, 2] -= top
    p2[1, 2] -= top
    q[1, 3] += top
    maps = [cv2.convertMaps(x[top:bottom], y[top:bottom], cv2.CV_16SC2) for x, y in maps]
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, translation
    params = dict(R1=r1.tolist(), R2=r2.tolist(), P1=p1.tolist(), P2=p2.tolist(), Q=q.tolist(),
                  left_to_right=transform.tolist(), crop_roi=[0, top, width, bottom],
                  source_resolution=list(size), resolution=[width, bottom - top], balance=0.,
                  rig_convention="p_camera = R_rig @ p_reference + t_rig",
                  convention_status="inferred from XML and checked against stereo image correspondences")
    return params, maps


def read_video_timing(path):
    pts, metadata_pts, timestamps = [], [], []
    with av.open(str(path)) as container:
        if len(container.streams.video) != 1 or len(container.streams.data) != 1:
            raise ValueError(f"Expected one video and one capture timestamp track: {path}")
        video = container.streams.video[0]
        size = (video.width, video.height)
        if video.codec_context.has_b_frames:
            raise ValueError("Reordered video needs an explicit display-order timestamp mapping")
        for packet in container.demux():
            if not packet.size:
                continue
            if packet.pts is None:
                raise ValueError(f"Missing packet PTS: {path}")
            if packet.stream.type == "video":
                pts.append(float(packet.pts * packet.time_base))
            elif packet.stream.type == "data":
                payload = bytes(packet)
                if len(payload) != 8:
                    raise ValueError("Expected 8-byte big-endian capture timestamps in MP4 metadata")
                metadata_pts.append(float(packet.pts * packet.time_base))
                timestamps.append(int.from_bytes(payload, "big"))
    if (len(timestamps) == len(pts) + 1 and len(pts) > 1
            and abs(timestamps[1] - timestamps[0]) <= 1000):
        # shortcut: this exporter adds one startup entry; reject other layouts until their timing is documented.
        timestamps = timestamps[1:]
    if (not pts or len(timestamps) != len(pts) or np.any(np.diff(pts) <= 0)
            or np.any(np.diff(metadata_pts) <= 0)
            or np.any(np.diff(timestamps) <= 0)
            or not np.allclose(metadata_pts[:len(pts)], pts, atol=.00025, rtol=0)):
        raise ValueError(f"Cannot associate each video frame with one capture timestamp: {path}")
    timestamps = np.asarray(timestamps, dtype=np.int64)
    elapsed = (timestamps - timestamps[0]) / 1e9
    drift = float(np.max(np.abs(elapsed - (np.asarray(pts) - pts[0]))))
    if drift > .5 * float(np.median(np.diff(pts))):
        raise ValueError(f"Capture timestamps disagree with video elapsed time: {drift:.6f}s")
    return timestamps, size


def verify_stereo(paths, cameras, params, count):
    sift = cv2.SIFT_create(nfeatures=5000)
    checks = []
    for frame_index in sorted({0, count // 2, count - 1}):
        descriptors, points = [], []
        for path in paths:
            capture = cv2.VideoCapture(str(path))
            try:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, image = capture.read()
            finally:
                capture.release()
            if not ok:
                raise ValueError(f"Cannot decode stereo sample {frame_index}: {path}")
            gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None, fx=.5, fy=.5)
            keypoints, descriptor = sift.detectAndCompute(gray, None)
            points.append(keypoints)
            descriptors.append(descriptor)
        if any(d is None for d in descriptors):
            continue
        matches = cv2.BFMatcher().knnMatch(*descriptors, k=2)
        good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < .7 * pair[1].distance]
        if len(good) < 30:
            continue
        pixels = [np.array([points[i][m.queryIdx if i == 0 else m.trainIdx].pt for m in good],
                           dtype=float).reshape(-1, 1, 2) * 2 for i in (0, 1)]
        normalized = [cv2.fisheye.undistortPoints(p, k, d).reshape(-1, 2)
                      for p, (k, d, _, _, _) in zip(pixels, cameras)]
        _, mask = cv2.findEssentialMat(*normalized, np.eye(3), method=cv2.RANSAC, prob=.999, threshold=.002)
        if mask is None or mask.sum() < 20:
            continue
        uv = [cv2.fisheye.undistortPoints(p, k, d, R=np.array(params[f"R{i}"]),
                                        P=np.array(params[f"P{i}"])).reshape(-1, 2)
              for i, (p, (k, d, _, _, _)) in enumerate(zip(pixels, cameras), 1)]
        keep = mask.ravel().astype(bool)
        error = np.abs(uv[0][keep, 1] - uv[1][keep, 1])
        median, p95 = map(float, np.percentile(error, [50, 95]))
        positive = float(np.mean(uv[0][keep, 0] > uv[1][keep, 0]))
        if median > 3 or p95 > 8 or positive < .9:
            raise ValueError(f"Stereo calibration check failed at frame {frame_index}: "
                             f"vertical median={median:.2f}px, p95={p95:.2f}px, positive disparity={positive:.2%}")
        checks.append(dict(frame_index=frame_index, matches=int(keep.sum()), vertical_median_px=median,
                           vertical_p95_px=p95, positive_disparity_fraction=positive))
    if not checks:
        raise ValueError("Insufficient image correspondences to verify stereo calibration")
    return checks


def write_video(source, target, maps, source_size, size, count, fps, ffmpeg):
    target.parent.mkdir(parents=True)
    width, height = size
    command = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
               "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(Fraction(str(fps))),
               "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "4", "-preset", "veryfast",
               "-crf", "18", "-bf", "0", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)]
    written = 0
    with av.open(str(source)) as container, subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for frame in container.decode(video=0):
                image = frame.to_ndarray(format="bgr24")
                if image.shape[:2] != source_size[::-1]:
                    raise ValueError("Video dimensions do not match the device calibration")
                encoder.stdin.write(cv2.remap(image, *maps, cv2.INTER_LINEAR).tobytes())
                written += 1
                if written % 300 == 0:
                    print(f"{source.parent.name}: {written}/{count} frames", flush=True)
                if written == count:
                    break
            encoder.stdin.close()
        except BaseException:
            encoder.kill()
            raise
        if encoder.wait() or written != count:
            raise RuntimeError(f"Incomplete video conversion: {target} ({written}/{count})")
    with av.open(str(target)) as container:
        stream = container.streams.video[0]
        if stream.frames != count or (stream.width, stream.height) != size:
            raise ValueError(f"Output video frame count or dimensions differ: {target}")
        return dict(frame_count=count, width=width, height=height, fps=fps,
                    codec=stream.codec_context.name, pix_fmt=stream.codec_context.pix_fmt)


def write_parquet(stage, key, seconds, values=None, names=()):
    table = dict(timestamp=pa.array(seconds, type=pa.float64()),
                 episode_index=pa.array(np.zeros(len(seconds), dtype=np.int64)))
    if values is not None:
        table.update({name: pa.array(values[:, i], type=pa.float32()) for i, name in enumerate(names)})
    path = stage / layout.DEFAULT_DATA_PATH.format(**EPISODE, feature_key=key)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(table), path, compression="snappy")


def write_sensors(chunk, stage, origin, last, preview):
    features, stats = {}, {}
    chunk_info = json.loads((chunk / "chunk_timestamps.json").read_text())
    clock_start, clock_end = (chunk_info[name] * 1000 for name in ("start_timestamp_xrtime", "end_timestamp_xrtime"))
    sources = {
        "imu/imu_data.jsonl": (MOTION_FEATURES["imu"], ["ax", "ay", "az", "gx", "gy", "gz"],
                                ["ax", "ay", "az", "gx", "gy", "gz"]),
        "slam/poses.jsonl": (MOTION_FEATURES["head_pose"], ["px", "py", "pz", "qx", "qy", "qz", "qw"],
                             ["x", "y", "z", "qx", "qy", "qz", "qw"]),
    }

    def add(key, times, values, names, **metadata):
        if not times:
            raise ValueError(f"No usable source samples: {key}")
        times, values = np.asarray(times, dtype=np.int64), np.asarray(values, dtype=np.float32)
        if (np.any(np.diff(times) <= 0) or not np.isfinite(values).all()
                or times[0] < clock_start or times[-1] > clock_end):
            raise ValueError(f"Invalid or non-increasing source samples: {key}")
        if preview:
            keep = (times >= origin) & (times <= last)
            times, values = times[keep], values[keep]
        if not len(times):
            raise ValueError(f"No sensor samples inside preview range: {key}")
        seconds = (times - origin) / 1e9
        features[key] = dict(dtype="float32", shape=[len(names)], names=names,
                             fps=float((len(times) - 1) / (seconds[-1] - seconds[0])) if len(times) > 1 else 0.,
                             coordinate_policy="unchanged supplier values; source frame and units unverified", **metadata)
        write_parquet(stage, key, seconds, values, names)
        stats[key] = {label: calc(values.astype(float), axis=0).tolist()
                      for label, calc in (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std))}
        stats[key]["count"] = [len(times)]

    for relative, (key, columns, names) in sources.items():
        rows = [json.loads(line) for line in (chunk / relative).read_text().splitlines() if line.strip()]
        if any(type(row["t"]) is not int for row in rows):
            raise ValueError(f"Expected integer microsecond timestamps: {relative}")
        add(key, [row["t"] * 1000 for row in rows], [[row[c] for c in columns] for row in rows], names,
            source_file=relative, rectification_transform_applied=False)

    hand_path = chunk / "hand_tracking/hand_keypoints.jsonl"
    rows = [json.loads(line) for line in hand_path.read_text().splitlines() if line.strip()]
    if any(type(row["t"]) is not int for row in rows):
        raise ValueError("Expected integer microsecond hand timestamps")
    for side in CAMERAS:
        samples = [row[side] for row in rows]
        if any(type(sample["detected"]) is not bool or not isinstance(sample["keypoints"], list) for sample in samples):
            raise ValueError(f"Invalid {side} hand records")
        if any(sample["detected"] or sample["keypoints"] for sample in samples):
            add(f"observation.raw_hand_{side}_detected", [row["t"] * 1000 for row in rows],
                [[int(sample["detected"])] for sample in samples], ["detected"],
                source_file=str(hand_path.relative_to(chunk)))
    return features, stats


def convert(chunk, output, *, ffmpeg="ffmpeg", fps=30., task="", max_frames=None):
    chunk, output = Path(chunk).resolve(), Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    if output.resolve().is_relative_to(chunk) or chunk.is_relative_to(output.resolve()):
        raise ValueError("Output must be separate from the raw chunk")
    if not np.isfinite(fps) or fps <= 0 or (max_frames is not None and max_frames < 2):
        raise ValueError("FPS must be positive; --max-frames must be at least 2")
    cameras, device, calibration_digest = read_calibration(chunk)
    params, maps = stereo_geometry(cameras)
    params.update(calibration_device_id=device, calibration_sha256=calibration_digest)
    paths = [chunk / f"vst_{side}/vst_{side}_video.mp4" for side in CAMERAS]
    timing = [read_video_timing(path) for path in paths]
    if not np.array_equal(timing[0][0], timing[1][0]) or any(item[1] != cameras[0][4] for item in timing):
        raise ValueError("Left/right video capture timestamps or calibrated dimensions differ")
    times = timing[0][0][:max_frames]
    if len(times) < 2:
        raise ValueError("Expected at least two stereo frames")
    chunk_info = json.loads((chunk / "chunk_timestamps.json").read_text())
    if (times[0] < chunk_info["start_timestamp_xrtime"] * 1000
            or times[-1] > chunk_info["end_timestamp_xrtime"] * 1000):
        raise ValueError("MP4 nanosecond capture times are outside the chunk microsecond clock range")
    verify_stereo(paths, cameras, params, len(times))
    origin, last = int(times[0]), int(times[-1])
    seconds, size = (times - origin) / 1e9, tuple(params["resolution"])
    baseline = -params["P2"][0][3] / params["P2"][0][0]
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(mkdtemp(prefix=f".{output.name}.partial-", dir=output.parent))
    try:
        features, stats = write_sensors(chunk, stage, origin, last, max_frames is not None)
        for i, (side, path, remap) in enumerate(zip(CAMERAS, paths, maps), 1):
            key = CAMERAS[side]
            relative = layout.DEFAULT_VIDEO_PATH.format(**EPISODE, video_key=key)
            print(f"Writing {side}: {len(times)} rectified frames at {size[0]}x{size[1]}", flush=True)
            video = write_video(path, stage / relative, remap, cameras[0][4], size, len(times), fps, ffmpeg)
            p = params[f"P{i}"]
            intrinsics = dict(fx=p[0][0], fy=p[1][1], cx=p[0][2], cy=p[1][2])
            features[key] = dict(dtype="video", shape=[size[1], size[0], 3], names=["h", "w", "c"], fps=fps,
                camera_model="pinhole", distortion_model="none", intrinsics=list(intrinsics.values()),
                source_camera=f"rgb-{side}",
                info={"video.fps": fps, "video.codec": video["codec"], "video.pix_fmt": video["pix_fmt"],
                      "video.width": size[0], "video.height": size[1], "video.channels": 3,
                      "video.is_depth_map": False, "has_audio": False})
            write_parquet(stage, key, seconds)
        indices, zeros = np.arange(len(times), dtype=np.int64), np.zeros(len(times), dtype=np.int64)
        pq.write_table(pa.table(dict(timestamp=seconds, frame_index=indices, episode_index=zeros,
                                    index=indices, task_index=zeros)), stage / layout.DEFAULT_INDEX_PATH.format(**EPISODE))
        info = layout.create_empty_dataset_info(fps, {**features, **layout.DEFAULT_FEATURES},
                                                master_feature=CAMERAS["left"], robot_type="human_ego")
        info.update(codebase_version="v2.1", total_episodes=1, total_frames=len(times), total_tasks=1,
                    total_videos=2, splits={"train": "0:1"})
        write_json(stage / "meta/info.json", info)
        for name, row in (("episodes", dict(episode_index=0, tasks=[task], length=len(times))),
                          ("tasks", dict(task_index=0, task=task)),
                          ("episodes_stats", dict(episode_index=0, stats=stats))):
            (stage / f"meta/{name}.jsonl").write_text(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        directory = stage / "calibrations"
        directory.mkdir()
        (directory / "rectify_params.yaml").write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite: {output}")
        stage.rename(output)
    except BaseException:
        print(f"Incomplete output retained: {stage}", file=sys.stderr, flush=True)
        raise
    return dict(output=str(output), frame_pairs=len(times), rectified_resolution=list(size), baseline_m=baseline)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Downloaded batch, session or single chunk directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--fps", type=float, default=30., help="Nominal output video playback FPS")
    parser.add_argument("--task", default="", help="Task text, otherwise empty until annotation")
    parser.add_argument("--max-frames", type=int, help="Preview only: convert the first N frames")
    args = parser.parse_args(argv)
    ffmpeg = shutil.which(args.ffmpeg)
    if not ffmpeg:
        parser.error(f"FFmpeg executable not found: {args.ffmpeg}")
    source, output = args.source.expanduser().resolve(), args.output_dir.expanduser().absolute()
    if not source.is_dir():
        parser.error(f"Source directory does not exist: {source}")
    if output.resolve().is_relative_to(source) or source.is_relative_to(output.resolve()):
        parser.error("Output must be separate from the source tree")
    single = (source / "chunk_timestamps.json").is_file()
    chunks = [source] if single else sorted(p for p in source.rglob("chunk_*")
                                            if re.fullmatch(r"chunk_[0-9]+", p.name) and p.is_dir() and not p.is_symlink()
                                            and not any(part.startswith(".") for part in p.relative_to(source).parts))
    if not chunks:
        parser.error(f"No chunk directories found: {source}")
    cv2.setNumThreads(4)
    failed = 0
    for chunk in chunks:
        target = output if single else output / chunk.relative_to(source)
        try:
            result = convert(chunk, target, ffmpeg=ffmpeg, fps=args.fps, task=args.task, max_frames=args.max_frames)
        except Exception as error:
            print(f"Failed {chunk}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            failed += 1
        else:
            print(json.dumps(result, ensure_ascii=False), flush=True)
    print(f"Summary: {len(chunks) - failed} succeeded, {failed} failed", file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
