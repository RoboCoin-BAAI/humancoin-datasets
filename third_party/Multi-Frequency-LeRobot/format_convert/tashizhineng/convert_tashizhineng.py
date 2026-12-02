"""Convert a tashizhineng episode or batch into per-feature HumanCOIN datasets."""

import argparse
from copy import deepcopy
from datetime import datetime
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from format_convert.field_naming import HAND_LANDMARK_NAMES


CHEST = {
    "lf_chest_fisheye": "observation.images.left_chest_video_rectified",
    "rf_chest_fisheye": "observation.images.right_chest_video_rectified",
}
WRIST_CAMERAS = {
    "ldl_hand_fisheye": "left_wrist_camera_ldl",
    "ldr_hand_fisheye": "left_wrist_camera_ldr",
    "rdl_hand_fisheye": "right_wrist_camera_rdl",
    "rdr_hand_fisheye": "right_wrist_camera_rdr",
}
WRIST_VIDEOS = {camera: f"observation.images.{name}_video" for camera, name in WRIST_CAMERAS.items()}
MASTER_SCHEMA = pa.schema([
    ("timestamp", pa.float64()),
    ("episode_index", pa.int64()),
    ("frame_index", pa.int64()),
    ("index", pa.int64()),
    ("task_index", pa.int64()),
])
IMAGE_DIMENSIONS = ["height", "width", "channels"]
POSE_DIMENSIONS = ["x", "y", "z", "qx", "qy", "qz", "qw"]
HAND_POINTS = dict(zip(HAND_LANDMARK_NAMES, ["base"] + [
    f"{finger}{joint}"
    for finger in ("thumb", "index", "middle", "ring", "pinky")
    for joint in ("1", "2", "3", "_tip")
], strict=True))
VIDEO_PATH = "videos/chunk-000/{key}/episode_000000.mp4"
EPISODE_PATH = "data/chunk-000/episode_000000"
INFO_FIELDS = (
    "codebase_version", "robot_type", "master_feature", "fps", "total_episodes", "total_frames",
    "total_tasks", "total_videos", "total_chunks", "chunks_size", "data_files_size_in_mb",
    "video_files_size_in_mb", "splits", "data_path", "index_path", "video_path",
)
INDEX_INFO_FIELDS = ("timestamp", "frame_index", "episode_index", "index", "task_index")
VIDEO_INFO_FIELDS = (
    "video.fps", "video.codec", "video.pix_fmt", "video.width", "video.height",
    "video.channels", "video.is_depth_map", "has_audio",
)
logger = logging.getLogger(__name__)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def format_dataset_info(info):
    ordered = {key: info[key] for key in INFO_FIELDS if key in info}
    ordered.update({key: value for key, value in info.items() if key not in ordered and key != "features"})
    ordered["fps"] = float(info["fps"])

    features = info["features"]
    ordered_features = {}
    for key, spec in features.items():
        if spec["dtype"] != "video":
            continue
        video_info = {field: spec["info"][field] for field in VIDEO_INFO_FIELDS}
        video_info["video.fps"] = float(video_info["video.fps"])
        ordered_features[key] = dict(dtype="video", shape=spec["shape"], names=IMAGE_DIMENSIONS,
                                     fps=video_info["video.fps"], info=video_info, source_camera=spec["source_camera"])
    for side in ("left", "right"):
        key = f"observation.{side}_hand_points"
        ordered_features[key] = features[key]
    ordered_features.update({key: spec for key, spec in features.items()
                             if key not in ordered_features and key not in INDEX_INFO_FIELDS})
    ordered_features.update({key: features[key] for key in INDEX_INFO_FIELDS})
    ordered["features"] = ordered_features
    return ordered


def write_checked_table(path, table):
    pq.write_table(table, path)
    if not pq.read_table(path).equals(table):
        raise ValueError(f"Parquet round-trip failed for {path}")


def write_observations(data, table, state_names, timeline, features, fps):
    state_key = "observation.state"
    state = table[state_key].combine_chunks()
    if not pa.types.is_fixed_size_list(state.type) or state.null_count:
        raise ValueError(f"Expected a non-null fixed-size vector for {state_key}")
    source_indices = {name: index for index, name in enumerate(state_names)}
    if len(source_indices) != len(state_names) or len(state_names) != state.type.list_size:
        raise ValueError(f"Invalid source dimension names for {state_key}")
    vector = state.flatten().to_numpy().reshape(len(state), state.type.list_size)
    if not np.isfinite(vector).all():
        raise ValueError(f"Non-finite source values in {state_key}")

    camera_poses = {
        camera: f"{side}_chest_camera_pose"
        for side, camera in zip(("left", "right"), CHEST, strict=True)
    }
    camera_poses.update({camera: f"{name}_pose" for camera, name in WRIST_CAMERAS.items()})
    groups = {}
    for camera, pose_name in camera_poses.items():
        columns = [f"{camera}.{dimension}" for dimension in POSE_DIMENSIONS]
        if {name for name in state_names if name.startswith(f"{camera}.")} != set(columns):
            raise ValueError(f"Expected seven {camera} pose coordinates in {state_key}")
        groups[f"observation.{pose_name}"] = (columns, POSE_DIMENSIONS, {
            "coordinate_frame": "supplier convention; unverified",
            "source_camera": camera,
            "quaternion_order": "xyzw",
            "rectification_transform_applied": False,
        })

    dimensions = [(name, source, axis) for name, source in HAND_POINTS.items() for axis in "xyz"]
    names = [f"{name}_{axis}" for name, _, axis in dimensions]
    for side in ("left", "right"):
        columns = [f"{side}_skeleton.{source}.{axis}" for _, source, axis in dimensions]
        groups[f"observation.{side}_hand_points"] = (columns, names, {
            "coordinate_frame": f"source_{side}_hand_local",
            "coordinate_unit": "unverified",
            "producer": "tashizhineng",
            "point_order": HAND_LANDMARK_NAMES,
        })

    stats = {}
    for key, (columns, names, metadata) in groups.items():
        missing = [name for name in columns if name not in source_indices]
        if missing:
            raise ValueError(f"Missing source columns for {key}: {', '.join(missing)}")
        values = vector[:, [source_indices[name] for name in columns]]
        output_columns = {name: values[:, index] for index, name in enumerate(names)}
        write_checked_table(data / f"{key}.parquet", pa.table({**timeline, **output_columns}))
        features[key] = dict(dtype=values.dtype.name, shape=[len(names)], names=names, fps=float(fps),
                             source_feature=state_key, **metadata)
        stats[key] = {
            "min": values.min(axis=0).tolist(), "max": values.max(axis=0).tolist(),
            "mean": values.mean(axis=0, dtype=np.float64).tolist(),
            "std": values.std(axis=0, dtype=np.float64).tolist(), "count": [len(values)],
        }
        logger.info("Validated %s: %s rows, %s dimensions", key, len(values), len(names))
    return stats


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
    if (probe["width"], probe["height"]) != size or probe["avg_frame_rate"] != f"{fps:g}/1" or int(probe["nb_frames"]) != count:
        raise ValueError(f"Invalid video dimensions, FPS or frame count: {path}")
    reader = cv2.VideoCapture(str(path))
    try:
        for frame in (0, count // 2, count - 1):
            reader.set(cv2.CAP_PROP_POS_FRAMES, frame)
            if not reader.read()[0]:
                raise ValueError(f"Cannot decode frame {frame} in {path}")
    finally:
        reader.release()
    return {"video.fps": fps, "video.codec": probe["codec_name"], "video.pix_fmt": probe["pix_fmt"],
            "video.width": probe["width"], "video.height": probe["height"], "video.channels": 3,
            "video.is_depth_map": False, "has_audio": any(s["codec_type"] == "audio" for s in streams)}


def write_calibration(source, stage, output, calibration, params, size, fps, count, translation_unit):
    cal = stage / "calibrations"
    scale = {"m": 1.0, "mm": 0.001}[translation_unit]
    rectified = {key: deepcopy(params[key]) for key in ("R1", "R2", "P1", "P2", "Q")}
    rectified["P2"][0][3] *= scale
    rectified["Q"][3][2] /= scale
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
        "calibration_source": {
            "translation_unit": translation_unit,
            "translation_units_status": unit_status,
            "left_to_right_convention": "inverse of stored right camera extrinsic; supplier unconfirmed",
        },
    })
    logger.info("Calibration manifest: metric baseline=%.8f m (%s)", baseline_m, unit_status)


def convert(source, output, translation_unit, ffmpeg="ffmpeg", ffprobe="ffprobe"):
    if output.exists() or output.is_symlink() or source in output.parents or output in source.parents:
        raise ValueError("Output must be a new directory separate from the source")
    source_meta = source / "meta"
    info = json.loads((source_meta / "info.json").read_text())
    count, fps = info["total_frames"], info["fps"]
    if info["total_episodes"] != 1 or fps != 30 or count <= 0:
        raise ValueError("Expected one nonempty 30 FPS episode")
    episode = json.loads((source_meta / "episodes.jsonl").read_text(encoding="utf-8"))
    episode["tasks"] = [""]
    table = pq.read_table(source / "data/chunk-000/episode_000000.parquet",
                          columns=[*MASTER_SCHEMA.names, "observation.state"])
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
        task_index = MASTER_SCHEMA.get_field_index("task_index")
        master = master.set_column(task_index, MASTER_SCHEMA.field(task_index),
                                   pa.array(np.zeros(count, dtype=np.int64)))
        write_checked_table(data / "master_index.parquet", master)
        common = {key: master[key] for key in ("timestamp", "episode_index")}
        features = {field.name: {**info["features"][field.name], "dtype": str(field.type).replace("double", "float64")}
                    for field in MASTER_SCHEMA}
        stats = write_observations(data, table, info["features"]["observation.state"]["names"], common, features, fps)

        (meta / "episodes.jsonl").write_text(json.dumps(episode, ensure_ascii=False, allow_nan=False) + "\n",
                                             encoding="utf-8")
        (meta / "tasks.jsonl").write_text('{"task_index":0,"task":""}\n', encoding="utf-8")
        (meta / "episodes_stats.jsonl").write_text(
            json.dumps({"episode_index": 0, "stats": stats}, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
        )

        camera_features = {**CHEST, **WRIST_VIDEOS}
        chest_maps = dict(zip(CHEST, maps, strict=True))
        for raw, key in camera_features.items():
            raw_path = source / VIDEO_PATH.format(key=raw)
            video = stage / VIDEO_PATH.format(key=key)
            video.parent.mkdir(parents=True)
            if raw in chest_maps:
                width, height = size
                rectify_video(raw_path, video, chest_maps[raw], size, fps, count, ffmpeg)
            else:
                height, width, _ = info["features"][raw]["shape"]
                shutil.copy2(raw_path, video)
            video_info = verify_video(video, (width, height), fps, count, ffprobe)
            features[key] = dict(dtype="video", shape=[height, width, 3], info=video_info, source_camera=raw)
            pq.write_table(pa.table(common), data / f"{key}.parquet")
            logger.info("Validated %s: %s frames, first/middle/last decode OK", key, count)

        info.update(features=features, master_feature=next(iter(CHEST.values())), total_tasks=1,
                    robot_type="gloves", total_videos=len(camera_features),
                    data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}/{feature_key}.parquet",
                    index_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}/master_index.parquet",
                    data_files_size_in_mb=100, video_files_size_in_mb=200)
        write_json(meta / "info.json", format_dataset_info(info))
        write_calibration(source, stage, output, calibration, params, size, fps, count, translation_unit)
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
