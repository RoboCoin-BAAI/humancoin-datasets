"""Convert a tashizhineng episode or batch into per-feature HumanCOIN datasets."""

import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import logging
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


CHEST = {
    "lf_chest_fisheye": "observation.images.head_left_rectified",
    "rf_chest_fisheye": "observation.images.head_right_rectified",
}
HANDS = {
    "ldl_hand_fisheye": "observation.images.wrist_left",
    "ldr_hand_fisheye": "observation.images.wrist_left_secondary",
    "rdl_hand_fisheye": "observation.images.wrist_right",
    "rdr_hand_fisheye": "observation.images.wrist_right_secondary",
}
CAMERAS = {**CHEST, **HANDS}
MASTER_SCHEMA = pa.schema([
    ("timestamp", pa.float64()),
    ("episode_index", pa.int64()),
    ("frame_index", pa.int64()),
    ("index", pa.int64()),
    ("task_index", pa.int64()),
])
IMAGE_DIMENSIONS = ["height", "width", "channel"]
HAND_POINTS = ["base", "palm"] + [
    f"{finger}{joint}"
    for finger in ("thumb", "index", "middle", "ring", "pinky")
    for joint in ("1", "2", "3", "_tip")
]
VIDEO_PATH = "videos/chunk-000/{key}/episode_000000.mp4"
EPISODE_PATH = "data/chunk-000/episode_000000"
logger = logging.getLogger(__name__)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_raw_hand_points(dataset, features, fps):
    data, meta = dataset / EPISODE_PATH, dataset / "meta"
    state_key = "observation.state"
    state = pq.read_table(data / f"{state_key}.parquet")
    stats_path = meta / "stats.json"
    episode_stats_path = meta / "episodes_stats.jsonl"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    episode_stats = json.loads(episode_stats_path.read_text(encoding="utf-8"))
    dimensions = [(point, axis) for point in HAND_POINTS for axis in "xyz"]
    names = [f"{point}_{axis}" for point, axis in dimensions]
    for side in ("left", "right"):
        key = f"observation.raw_hand_{side}_points"
        source_names = [f"{side}_skeleton.{point}.{axis}" for point, axis in dimensions]
        missing = [name for name in source_names if name not in state.column_names]
        if missing:
            raise ValueError(f"Missing source columns for {key}: {', '.join(missing)}")
        points = state.select(["timestamp", "episode_index", *source_names])
        points = points.rename_columns(["timestamp", "episode_index", *names])
        values = np.column_stack([points[name].to_numpy() for name in names])
        target = data / f"{key}.parquet"
        pq.write_table(points, target)
        if not pq.read_table(target).equals(points):
            raise ValueError(f"Parquet round-trip failed for {key}")
        features[key] = {
            "dtype": values.dtype.name, "shape": [len(names)], "names": names,
            "fps": float(fps), "coordinate_frame": f"source_{side}_hand_local",
            "coordinate_unit": "unverified", "producer": "tashizhineng",
            "source_feature": state_key, "point_order": HAND_POINTS,
        }
        hand_stats = {
            "min": values.min(axis=0).tolist(), "max": values.max(axis=0).tolist(),
            "mean": values.mean(axis=0, dtype=np.float64).tolist(),
            "std": values.std(axis=0, dtype=np.float64).tolist(), "count": [len(points)],
        }
        stats[key] = episode_stats["stats"][key] = hand_stats
        logger.info("Validated %s: %s rows, %s points per row", key, len(points), len(HAND_POINTS))
    write_json(stats_path, stats)
    episode_stats_path.write_text(json.dumps(episode_stats, ensure_ascii=False, allow_nan=False) + "\n",
                                  encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.digest()


def stereo(calibration, size):
    cameras = [calibration[name] for name in CHEST]
    if any(c["camera_model"] != "fisheye" or (c["width"], c["height"]) != size for c in cameras):
        raise ValueError("Chest camera calibration model or size differs from the tested profile")
    intrinsics = [np.asarray(camera["intrinsic"]) for camera in cameras]
    distortion = [np.asarray(camera["distortion"]) for camera in cameras]
    if cameras[1]["parent_frame"] != cameras[0]["parent_frame"] or not np.allclose(cameras[0]["extrinsic"], np.eye(4)):
        raise ValueError("Expected both chest cameras to reference the left camera")
    # shortcut: inferred transform and fixed lens profile, confirm supplier convention before batch conversion.
    transform = np.linalg.inv(np.asarray(cameras[1]["extrinsic"]))
    rotation, translation = transform[:3, :3], transform[:3, 3]
    r1, r2, *_ = cv2.fisheye.stereoRectify(
        intrinsics[0], distortion[0], intrinsics[1], distortion[1], size,
        rotation, translation, flags=cv2.CALIB_ZERO_DISPARITY,
    )
    tx = (r2 @ translation)[0]
    if not np.isfinite(tx) or tx >= 0 or not np.allclose((r2 @ translation)[1:], 0, atol=1e-8):
        raise ValueError("Expected positive-disparity horizontal stereo")
    width, height = size
    f, cx, cy = 550.0, (width - 1) / 2, (height - 1) / 2
    p1 = np.array([[f, 0, cx, 0], [0, f, cy, 0], [0, 0, 1, 0]])
    p2 = p1.copy()
    p2[0, 3] = f * tx
    q = np.array([[1, 0, 0, -cx], [0, 1, 0, -cy], [0, 0, 0, f], [0, 0, -1 / tx, 0]])
    valid, maps = [], []
    for k, d, r, p in zip(intrinsics, distortion, (r1, r2), (p1, p2)):
        x, y = cv2.fisheye.initUndistortRectifyMap(k, d, r, p, size, cv2.CV_32FC1)
        valid.append(np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x < width - 1)
                     & (y >= 0) & (y < height - 1))
        maps.append(cv2.convertMaps(x, y, cv2.CV_16SC2))
    coverage = float(np.mean(valid[0] & valid[1]))
    if coverage < 0.99:
        raise ValueError(f"Common remap coverage too low: {coverage:.3%}")
    params = {key: value.tolist() for key, value in zip(("R1", "R2", "P1", "P2", "Q"), (r1, r2, p1, p2, q))}
    params.update(baseline_source_units=float(-tx), common_valid_pixel_fraction=coverage,
                  source_left_to_right=transform.tolist(), translation_units_status="not confirmed",
                  extrinsic_direction_status="inverse supported by one sample; provider unconfirmed")
    logger.info("Rectification: fx=%s, common valid output=%.3f%%, baseline=%.8f source units", f, 100 * coverage, -tx)
    return maps, params


def rectify_video(source, output, maps, size, fps, count, ffmpeg):
    width, height = size
    reader = cv2.VideoCapture(str(source))
    try:
        if not reader.isOpened():
            raise ValueError(f"Could not open {source}")
        command = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
                   "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
                   "-an", "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "18",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
        with tempfile.TemporaryFile() as errors, subprocess.Popen(
            command, stdin=subprocess.PIPE, stderr=errors,
        ) as encoder:
            frames = 0
            try:
                while True:
                    ok, image = reader.read()
                    if not ok:
                        break
                    if image.shape[:2] != (height, width):
                        raise ValueError(f"Unexpected frame size in {source}")
                    encoder.stdin.write(cv2.remap(image, *maps, cv2.INTER_LINEAR).tobytes())
                    frames += 1
                    if frames % 400 == 0:
                        logger.info("%s: %s/%s frames", source.parent.name, frames, count)
                encoder.stdin.close()
                if encoder.wait() != 0 or frames != count:
                    raise RuntimeError(f"Encoding failed or frame count differs: {source} ({frames}/{count})")
            except BaseException as error:
                encoder.kill()
                encoder.wait()
                errors.seek(0)
                diagnostic = errors.read().decode("utf-8", errors="replace").strip()
                if diagnostic and isinstance(error, Exception):
                    logger.error("FFmpeg diagnostics for %s:\n%s", source, diagnostic)
                raise
    finally:
        reader.release()


def verify_video(path, size, fps, count, ffprobe="ffprobe"):
    streams = json.loads(subprocess.check_output([
        ffprobe, "-v", "error", "-show_entries",
        "stream=codec_type,codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames", "-of", "json", str(path),
    ], stderr=subprocess.STDOUT))["streams"]
    probe = next(stream for stream in streams if stream["codec_type"] == "video")
    if (probe["width"], probe["height"]) != size or probe["avg_frame_rate"] != f"{fps}/1" or int(probe["nb_frames"]) != count:
        raise ValueError(f"Invalid video dimensions, FPS or frame count: {path}")
    reader = cv2.VideoCapture(str(path))
    try:
        for frame in (0, count // 2, count - 1):
            reader.set(cv2.CAP_PROP_POS_FRAMES, frame)
            if not reader.read()[0]:
                raise ValueError(f"Cannot decode frame {frame} in {path}")
    finally:
        reader.release()
    return {"video.width": size[0], "video.height": size[1], "video.codec": probe["codec_name"],
            "video.pix_fmt": probe["pix_fmt"], "video.fps": fps, "video.channels": 3,
            "video.is_depth_map": False, "has_audio": any(s["codec_type"] == "audio" for s in streams)}


def camera_feature(raw, spec, video_info):
    feature = {**spec, "names": IMAGE_DIMENSIONS, "info": video_info,
               "fps": video_info["video.fps"], "source_camera": raw,
               "camera_model": "rectified_pinhole" if raw in CHEST else "source_fisheye"}
    feature.pop("video_info", None)
    return feature


def write_calibration(source, stage, output, calibration, params, size, fps, count, translation_unit):
    cal = stage / "calibrations"
    for primary, secondary in (("ldl_hand_fisheye", "ldr_hand_fisheye"), ("rdl_hand_fisheye", "rdr_hand_fisheye")):
        if (calibration[primary]["parent_frame"] != calibration[secondary]["parent_frame"]
                or not np.allclose(calibration[primary]["extrinsic"], np.eye(4))):
            raise ValueError(f"Expected {primary} to anchor the source wrist pair")
    scale = {"m": 1.0, "mm": 0.001}[translation_unit]
    rectified = {key: deepcopy(params[key]) for key in ("R1", "R2", "P1", "P2", "Q")}
    rectified["P2"][0][3] *= scale
    rectified["Q"][3][2] /= scale
    left_to_right = np.asarray(params["source_left_to_right"]).copy()
    left_to_right[:3, 3] *= scale
    baseline_m = -rectified["P2"][0][3] / rectified["P2"][0][0]
    if not np.isfinite(baseline_m) or baseline_m <= 0:
        raise ValueError("Expected a positive metric baseline")

    sides = dict(zip(("left", "right"), CHEST.values()))
    intrinsics, videos = {}, {}
    for side, projection in zip(sides, ("P1", "P2")):
        matrix = rectified[projection]
        intrinsics[side] = dict(fx=matrix[0][0], fy=matrix[1][1], cx=matrix[0][2], cy=matrix[1][2])
        videos[side] = dict(path=str(output / VIDEO_PATH.format(key=sides[side])), fps=fps,
                            width=size[0], height=size[1], frame_count=count)
    unit_status = "sample conversion setting; supplier convention unverified"
    write_json(cal / "source_camera_calibration.json", calibration)
    write_json(cal / "rectify_params.yaml", rectified)
    write_json(cal / "dataset_manifest.json", {
        "dataset_name": source.name, "sequence_name": "episode_000000", "reference_camera": "left",
        "videos": videos, "intrinsics": intrinsics, "extrinsics": {"baseline_m": baseline_m},
        "camera_features": sides, "stereo_pair": [key.rsplit(".", 1)[-1] for key in sides.values()],
        "frame_policy": "source_order", "synchronization_checked": False,
        "source_episode": str(output / EPISODE_PATH),
    })
    write_json(cal / "source_geometry.json", {
        "source_camera_calibration": "calibrations/source_camera_calibration.json",
        "source_translation_unit": translation_unit, "translation_units_status": unit_status,
        "source_stereo_transform": "inverse of the right camera's stored extrinsic",
        "extrinsic_direction_status": params["extrinsic_direction_status"],
        "source_left_to_right": params["source_left_to_right"],
        "left_to_right_m": left_to_right.tolist(),
        "baseline_source_units": params["baseline_source_units"],
        "common_valid_pixel_fraction": params["common_valid_pixel_fraction"],
        "timestamp_provenance": "source shared frame timestamps; independent camera clocks not present",
        "wrist_primary_basis": "identity extrinsic in each source wrist pair",
        "source_camera_to_feature": CAMERAS,
    })
    logger.info("Calibration manifest: metric baseline=%.8f m (%s)", baseline_m, unit_status)


def convert(source, output, translation_unit, ffmpeg="ffmpeg", ffprobe="ffprobe"):
    if output.exists() or output.is_symlink() or source in output.parents or output in source.parents:
        raise ValueError("Output must be a new directory separate from the source")
    source_meta = source / "meta"
    info = json.loads((source_meta / "info.json").read_text())
    count, fps = info["total_frames"], info["fps"]
    if info["total_episodes"] != 1 or fps != 30:
        raise ValueError("Expected one 30 FPS episode")
    table = pq.read_table(source / "data/chunk-000/episode_000000.parquet")
    ts = table["timestamp"].to_numpy()
    if (len(ts) != count or not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0)
            or not np.array_equal(table["frame_index"].to_numpy(), np.arange(count))
            or np.any(table["episode_index"].to_numpy() != 0)):
        raise ValueError("Source timeline failed validation")
    size = (1920, 1536)
    calibration = json.loads((source_meta / "camera_calibration.json").read_text())
    maps, params = stereo(calibration, size)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tashizhineng-", dir=output.parent) as temporary:
        stage = Path(temporary) / "episode"
        data = stage / EPISODE_PATH
        data.mkdir(parents=True)
        meta, cal = stage / "meta", stage / "calibrations"
        meta.mkdir()
        cal.mkdir()
        master = table.select(MASTER_SCHEMA.names).cast(MASTER_SCHEMA)
        pq.write_table(master, data / "master_index.parquet")
        common = {key: master[key] for key in ("timestamp", "episode_index")}
        features = {field.name: {**info["features"][field.name], "dtype": str(field.type).replace("double", "float64")}
                    for field in MASTER_SCHEMA}
        for key in ("observation.state", "action", "timestamp_unix_ns"):
            spec = deepcopy(info["features"][key])
            names = spec.get("names") or ["dim_0"]
            columns = dict(common)
            values = table[key].combine_chunks()
            if pa.types.is_fixed_size_list(values.type):
                vector = values.values.to_numpy().reshape(count, -1)
                if len(set(names)) != vector.shape[1] or not np.isfinite(vector).all():
                    raise ValueError(f"Invalid source values or dimension names: {key}")
                columns.update({name: vector[:, i] for i, name in enumerate(names)})
            else:
                columns[names[0]] = values
            if key != "timestamp_unix_ns":
                spec["coordinate_frame"] = "supplier convention; unverified"
            features[key] = spec
            target = data / f"{key}.parquet"
            pq.write_table(pa.table(columns), target)
            loaded = pq.read_table(target)
            if not loaded.equals(pa.table(columns)):
                raise ValueError(f"Parquet round-trip failed for {key}")

        for name in ("episodes.jsonl", "tasks.jsonl", "episodes_stats.jsonl", "source_info.json", "stats.json"):
            shutil.copy2(source_meta / name, meta / name)
        write_raw_hand_points(stage, features, fps)

        for index, (raw, key) in enumerate(CAMERAS.items()):
            raw_path = source / VIDEO_PATH.format(key=raw)
            video = stage / VIDEO_PATH.format(key=key)
            video.parent.mkdir(parents=True)
            if raw in CHEST:
                rectify_video(raw_path, video, maps[index], size, fps, count, ffmpeg)
            else:
                shutil.copy2(raw_path, video)
                if sha256(raw_path) != sha256(video):
                    raise ValueError(f"Hand video copy failed SHA-256 verification: {raw}")
            video_info = verify_video(video, size, fps, count, ffprobe)
            features[key] = camera_feature(raw, info["features"][raw], video_info)
            pq.write_table(pa.table(common), data / f"{key}.parquet")
            logger.info("Validated %s: %s frames, first/middle/last decode OK", key, count)

        info.update(features=features, master_feature=next(iter(CHEST.values())),
                    data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}/{feature_key}.parquet",
                    index_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}/master_index.parquet",
                    data_files_size_in_mb=100, video_files_size_in_mb=200)
        write_json(meta / "info.json", info)
        write_calibration(source, stage, output, calibration, params, size, fps, count, translation_unit)
        if not pq.read_table(data / "master_index.parquet").equals(master):
            raise ValueError("Master index differs from source")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
    logger.info("Finished: %s", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg", help="Path to FFmpeg (default: ffmpeg on PATH)")
    parser.add_argument("--translation-unit", choices=("m", "mm"),
                        help="Unit of source calibration translations (default: sample assumption of meters)")
    args = parser.parse_args()
    log_dir = Path.home() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=f"tashizhineng-convert-{datetime.now():%Y%m%d-%H%M%S}-",
                                     suffix=".log", dir=log_dir, delete=False) as log:
        log_path = log.name
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")])
    logger.info("Log: %s", log_path)

    source, output = args.source.expanduser().resolve(), args.output_dir.expanduser().absolute()
    resolved_output = output.resolve()
    if (not source.is_dir() or source == resolved_output or source in resolved_output.parents
            or resolved_output in source.parents):
        logger.error("Source must be an existing directory separate from the output: %s -> %s", source, output)
        return 1
    ffmpeg = shutil.which(args.ffmpeg)
    ffprobe = (shutil.which(str(Path(ffmpeg).with_name("ffprobe"))) if ffmpeg else None) or shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        logger.error("Could not locate executable FFmpeg (%s) or ffprobe", args.ffmpeg)
        return 1
    if (source / "meta/info.json").is_file():
        jobs = [(source, output)]
    else:
        if output.is_symlink() or (output.exists() and not output.is_dir()):
            logger.error("Batch output must be a directory: %s", output)
            return 1
        jobs = [(path, output / path.name) for path in sorted(source.glob("worldcode_*"))
                if path.is_dir() and not path.is_symlink()]
    if not jobs:
        logger.error("No worldcode_ sample directories found under %s", source)
        return 1
    translation_unit = args.translation_unit or "m"
    if args.translation_unit is None:
        logger.warning("Using the sample's meter assumption; confirm the supplier unit before production conversion")
    logger.info("Converting %s sample(s): %s -> %s, translation unit=%s", len(jobs), source, output, translation_unit)
    cv2.setNumThreads(4)
    failed = 0
    for index, (sample, target) in enumerate(jobs, 1):
        logger.info("[%s/%s] %s", index, len(jobs), sample.name)
        try:
            convert(sample, target, translation_unit, ffmpeg, ffprobe)
        except Exception as error:
            failed += 1
            if isinstance(error, subprocess.CalledProcessError) and error.output:
                logger.error("Subprocess diagnostics: %s", error.output.decode("utf-8", errors="replace").strip())
            logger.exception("Failed %s", sample)
    logger.info("Batch summary: %s succeeded, %s failed", len(jobs) - failed, failed)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())