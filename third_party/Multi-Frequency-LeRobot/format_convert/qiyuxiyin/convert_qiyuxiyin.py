"""Convert downloaded qiyuxiyin units into HumanCoin datasets.

``--source`` is a download batch, one downloaded unit, or an already unpacked
LeRobot directory. A retained unit is ``dataset.tar.part-*``; a reused pilot
is one ``.tar``. Parts are concatenated and unpacked into that unit's
``dataset/`` directory. An unpack that already contains ``meta/info.json`` is
reused. ``audit.tar.gz`` is not read.

Each episode becomes one HumanCoin dataset. An episode whose output already
has ``meta/info.json`` is left in place. The delivered views stay the
supplier's 1920x1200 frames. Their Brown coefficients do not match this
fisheye: remapping with them pulls the lens circle into the picture and bends
edges that were already usable, so the pixels are not undistorted or
stereo-rectified. A declared 180 degree turn is still applied. Repeated
exposures are dropped so the published timestamps stay on the camera clock
and keep increasing. The top-level ``fps`` is 30 when the measured camera
rate is within 1 fps of 30. Camera features and the table ``timestamp`` keep
the measured clock.

The head IMU is an ICM42688. A full ``source-meta.json`` records the capture
default ``+/-4g / +/-1000dps``. A derived container omits that block and says
the Nori layout is documented, so it uses the same default. Counts are scaled
with the datasheet sensitivity (8192 LSB/g and 32.8 LSB per deg/s), then the
median acceleration must sit near one gravity. Any other device string is
rejected. The supplier calibration is copied onto the published cameras
without being applied to the pixels. ``calibrations/source_geometry.json`` is
not written: the cam-IMU record is rotation and time shift only.

Example:
  python format_convert/qiyuxiyin/convert_qiyuxiyin.py \\
    --source "$HOME/data/qiyuxiyin/batch_0000001" \\
    --output-dir "$HOME/data/qiyuxiyin_humancoin/batch_0000001"
"""

import argparse
import importlib.util
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
DATASET_REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(DATASET_REPO))
from format_convert.field_naming import MOTION_FEATURES, image_feature
from humancoin_datasets.download_data.qiyuxiyin.download import require_archive_parts
from humancoin_datasets.download_data.qiyuxiyin.inventory import PILOT_NAME, UNIT_NAME

spec = importlib.util.spec_from_file_location("mf_layout", REPO / "src/mf_lerobot/utils.py")
layout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout)

CAMERAS = {
    "left": image_feature("head_left_rectified"),
    "right": image_feature("head_right_rectified"),
}
SOURCE_VIDEO = {"left": "observation.images.left", "right": "observation.images.right"}
IMU_NAMES = ["ax", "ay", "az", "gx", "gy", "gz"]
ACCEL_LSB_PER_G = 8192.0
GYRO_LSB_PER_DPS = 32.8
GRAVITY_M_S2 = 9.80665
DEVICE_SCALE = ("ICM42688", "+/-4g", "+/-1000dps")
DOCUMENTED_DEVICE = "ICM42688 (6-axis, default +/-4g / +/-1000dps)"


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


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def nominal_fps(value):
    """Qiyuxiyin clips are 30 fps recordings. The top-level field is that nominal rate."""
    fps = float(value)
    if not math.isfinite(fps) or abs(fps - 30) >= 1:
        raise ValueError(f"Expected a measured rate near 30 fps, got {value}")
    return 30


def flat_column(table, name, dtype):
    if name not in table.column_names:
        raise ValueError(f"Missing column {name}")
    flat = []
    for value in table[name].to_pylist():
        if isinstance(value, list):
            if len(value) != 1:
                raise ValueError(f"{name} is not a scalar column")
            value = value[0]
        flat.append(value)
    if dtype is bool:
        return np.asarray(flat, dtype=bool)
    array = np.asarray(flat, dtype=dtype)
    if dtype is not object and not np.isfinite(array).all():
        raise ValueError(f"Non-finite values in {name}")
    return array


def kept_capture_times(camera_us, duplicate):
    """Drop repeated exposures and return indices, relative seconds, rate, and origin."""
    camera_us = np.asarray(camera_us, dtype=np.int64)
    duplicate = np.asarray(duplicate, dtype=bool)
    if camera_us.ndim != 1 or duplicate.shape != camera_us.shape or len(camera_us) < 2:
        raise ValueError("Capture timeline is too short")
    keep = []
    for index, repeated in enumerate(duplicate):
        if repeated:
            if index == 0 or int(camera_us[index]) != int(camera_us[index - 1]):
                raise ValueError("Repeated exposure does not copy the previous capture time")
            continue
        keep.append(index)
    if len(keep) < 2:
        raise ValueError("Fewer than two unique exposures")
    times = camera_us[np.asarray(keep, dtype=np.int64)]
    if np.any(np.diff(times) <= 0):
        raise ValueError("Capture times are not strictly increasing")
    origin = int(times[0])
    span = int(times[-1]) - origin
    relative = (times.astype(np.float64) - origin) / 1_000_000
    rate = (len(times) - 1) * 1_000_000 / span
    return keep, relative, rate, origin, span


def require_icm42688(device):
    text = str(device)
    if any(part not in text for part in DEVICE_SCALE):
        raise ValueError(f"IMU scale is not the documented ICM42688 +/-4g +/-1000dps: {device}")


def imu_device_text(source_meta):
    """Return the scale string and where it came from."""
    device = (source_meta.get("imu") or {}).get("device")
    if device:
        return str(device), "source-meta.json"
    derivation = str(source_meta.get("derivation") or "")
    if source_meta.get("derived_container_description") is True and "Nori" in derivation:
        return DOCUMENTED_DEVICE, "derived Nori layout; delivery ICM42688 +/-4g +/-1000dps default"
    raise ValueError("IMU device scale is not in source-meta.json")


def swapped_extrinsics(rotation, translation):
    """Extrinsics that map the old right camera into the old left camera."""
    rotation = np.asarray(rotation, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64).reshape(3, 1)
    swapped_rotation = rotation.T
    return swapped_rotation, -swapped_rotation @ translation


def scale_imu(raw):
    """Convert ICM42688 counts to m/s^2 and rad/s using the documented full-scale."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 6 or not np.isfinite(raw).all():
        raise ValueError("IMU raw values must be finite 6-vectors")
    scaled = np.empty(raw.shape, dtype=np.float32)
    scaled[:, :3] = raw[:, :3] / ACCEL_LSB_PER_G * GRAVITY_M_S2
    scaled[:, 3:] = raw[:, 3:] / GYRO_LSB_PER_DPS * (np.pi / 180.0)
    return scaled


def require_gravity(values):
    magnitude = float(np.median(np.linalg.norm(values[:, :3].astype(np.float64), axis=1)))
    if not 8.0 <= magnitude <= 12.0:
        raise ValueError(
            f"IMU acceleration median {magnitude:.3f} m/s^2 is not near gravity "
            "with the ICM42688 +/-4g scale")
    return magnitude


def dedupe_imu(times_us, raw):
    """Collapse identical overlapping samples. Conflicting values at one time fail."""
    times_us = np.asarray(times_us, dtype=np.int64)
    raw = np.asarray(raw)
    if len(times_us) < 2 or raw.shape != (len(times_us), 6):
        raise ValueError("IMU timeline is too short")
    order = np.argsort(times_us, kind="mergesort")
    times_us = times_us[order]
    raw = np.asarray(raw)[order]
    kept_times, kept_values = [], []
    index = 0
    while index < len(times_us):
        end = index + 1
        while end < len(times_us) and times_us[end] == times_us[index]:
            end += 1
        block = raw[index:end]
        if not np.all(block == block[0]):
            raise ValueError(f"Conflicting IMU samples at {int(times_us[index])} us")
        kept_times.append(int(times_us[index]))
        kept_values.append(block[0])
        index = end
    times = np.asarray(kept_times, dtype=np.int64)
    values = np.vstack(kept_values)
    if np.any(np.diff(times) <= 0):
        raise ValueError("IMU timestamps are not strictly increasing")
    return times, values


def agreed_rotation(calibration, source_meta):
    flip = calibration["camera"]["flip_180"]
    if flip is True:
        expected = 180
    elif flip is False:
        expected = 0
    else:
        raise ValueError("camera.flip_180 must be boolean")
    geo = int(calibration["recording_geometry"]["rotation_deg"])
    fmt = int(source_meta["format"]["rotation_deg"])
    if geo != expected or fmt != expected:
        raise ValueError(f"Rotation flags disagree: flip_180={flip}, geometry={geo}, format={fmt}")
    return expected


def rotate_intrinsics_180(matrix, width, height):
    rotated = np.array(matrix, dtype=np.float64, copy=True)
    rotated[0, 2] = (width - 1) - rotated[0, 2]
    rotated[1, 2] = (height - 1) - rotated[1, 2]
    return rotated


def baseline_m(projection):
    """Supplier P2 translation is millimeters. Return a positive baseline in meters."""
    fx = float(projection[0, 0])
    tx = float(projection[0, 3])
    if fx <= 0 or tx >= 0:
        raise ValueError("Rectification is not positive-disparity horizontal stereo")
    return -tx / fx / 1000.0


def _matrix(fx, fy, cx, cy):
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def _distortion(camera, name):
    coeffs = np.asarray(camera["dist"], dtype=np.float64)
    if coeffs.shape != (5,) or not np.isfinite(coeffs).all():
        raise ValueError(f"{name} distortion is not five finite Brown coefficients")
    return coeffs


def dataset_directories(source):
    source = Path(source)
    if (source / "meta/info.json").is_file():
        return [source]
    if not source.is_dir():
        raise ValueError(f"Source is not a dataset directory: {source}")
    found = []
    for child in sorted(path for path in source.iterdir() if path.is_dir()):
        if (child / "meta/info.json").is_file():
            found.append(child)
        elif (child / child.name / "meta/info.json").is_file():
            found.append(child / child.name)
    if not found:
        raise ValueError(f"No qiyuxiyin dataset under {source}")
    return found


def unpacked_root(directory, name):
    """Return the LeRobot root already present for this unit, if it is complete."""
    directory = Path(directory)
    candidates = (
        directory / "meta/info.json",
        directory / name / "meta/info.json",
        directory / "dataset" / name / "meta/info.json",
    )
    roots = []
    for info in candidates:
        root = info.parent.parent
        if info.is_file() and root.name == name and root not in roots:
            roots.append(root)
    if len(roots) == 1:
        return roots[0]
    return None


def is_download_unit(path):
    """A downloaded unit is a part archive, a pilot tar, or its unpack directory."""
    path = Path(path)
    if not path.is_dir() or path.name.startswith("."):
        return False
    pilot = path / f"{path.name}.tar"
    return bool(
        unpacked_root(path, path.name) is not None
        or (UNIT_NAME.fullmatch(path.name) and any(path.glob("dataset.tar.part-*")))
        or (PILOT_NAME.fullmatch(pilot.name) and pilot.is_file())
    )


class _Concat(io.RawIOBase):
    """Read split tar parts as one byte stream."""

    def __init__(self, paths):
        self._handles = [Path(path).open("rb") for path in paths]
        self._index = 0

    def readable(self):
        return True

    def readinto(self, buffer):
        while self._index < len(self._handles):
            count = self._handles[self._index].readinto(buffer)
            if count:
                return count
            self._handles[self._index].close()
            self._index += 1
        return 0

    def close(self):
        for handle in self._handles[self._index:]:
            handle.close()
        super().close()


def _extract(archive, destination):
    stream = _Concat(archive) if isinstance(archive, list) else None
    if stream is None:
        tar = tarfile.open(archive, mode="r:")
    else:
        tar = tarfile.open(fileobj=stream, mode="r|")
    try:
        tar.extractall(destination, filter="data")
    finally:
        tar.close()
        if stream is not None:
            stream.close()


def materialize_unit(unit):
    """Unpack one downloaded unit into ``dataset/`` and return its LeRobot root."""
    unit = Path(unit)
    existing = unpacked_root(unit, unit.name)
    if existing is not None:
        return existing
    destination = unit / "dataset"
    if destination.exists():
        raise ValueError(f"Extracted dataset is incomplete: {destination}")
    pilot = unit / f"{unit.name}.tar"
    if pilot.is_file():
        if not PILOT_NAME.fullmatch(pilot.name):
            raise ValueError(f"Not a qiyuxiyin pilot tar: {pilot}")
        archive = pilot
    else:
        require_archive_parts(unit)
        archive = sorted(
            (item for item in unit.iterdir() if item.is_file() and item.name.startswith("dataset.tar.part-")),
            key=lambda item: item.name)
    destination.mkdir()
    try:
        _extract(archive, destination)
        root = unpacked_root(unit, unit.name)
        if root is None:
            raise ValueError(f"Archive does not contain {unit.name}/meta/info.json")
        return root
    except BaseException:
        shutil.rmtree(destination, ignore_errors=True)
        raise


def conversion_sources(source):
    """One batch yields each downloaded unit. An unpacked dataset stays one source."""
    source = Path(source)
    if source.is_file():
        return [source]
    if (source / "meta/info.json").is_file() or is_download_unit(source):
        return [source]
    if not source.is_dir():
        raise ValueError(f"Source is not a dataset directory: {source}")
    units = [child for child in sorted(source.iterdir()) if is_download_unit(child)]
    if units:
        return units
    return dataset_directories(source)


def open_source(source):
    """Return the LeRobot directory for one conversion source."""
    source = Path(source)
    if source.is_file():
        if not PILOT_NAME.fullmatch(source.name) or source.parent.name != source.stem:
            raise ValueError(f"Pilot tar must stay in its session directory: {source}")
        return materialize_unit(source.parent)
    if is_download_unit(source):
        return materialize_unit(source)
    if (source / "meta/info.json").is_file():
        return source
    raise ValueError(f"No qiyuxiyin dataset under {source}")


def output_name(unit_name, episode_index, episode_count):
    if episode_count == 1:
        return unit_name
    return f"{unit_name}__episode_{episode_index:06d}"


def stats_of(array, count):
    values = np.asarray(array, dtype=np.float64)
    return dict(min=values.min(0).tolist(), max=values.max(0).tolist(),
                mean=values.mean(0).tolist(), std=values.std(0).tolist(), count=[count])


def write_numeric(path, timestamps, values, names):
    columns = {"timestamp": pa.array(np.asarray(timestamps, dtype=np.float64)),
               "episode_index": pa.array(np.zeros(len(timestamps), dtype=np.int64))}
    for index, name in enumerate(names):
        columns[name] = pa.array(values[:, index])
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path)


def video_description(path, ffprobe):
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames,width,height,codec_name,pix_fmt,avg_frame_rate",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"ffprobe failed for {path}")
    stream = json.loads(result.stdout)["streams"][0]
    numerator, denominator = stream["avg_frame_rate"].split("/")
    return dict(frames=int(stream["nb_read_frames"]), width=int(stream["width"]),
                height=int(stream["height"]), codec=stream["codec_name"], pix_fmt=stream["pix_fmt"],
                fps=float(numerator) / float(denominator))


def episode_imu(dataset, source_frames, origin_us):
    table = pq.read_table(dataset / "native_imu_samples.parquet")
    frames = flat_column(table, "source_video_frame", np.int64)
    selected = np.isin(frames, np.asarray(source_frames, dtype=np.int64))
    if int(selected.sum()) < 2:
        raise ValueError("Episode has fewer than two native IMU samples")
    times = flat_column(table, "camera_sample_us", np.int64)[selected]
    raw = np.column_stack([flat_column(table, name, np.float64)[selected]
                           for name in ("ax_raw", "ay_raw", "az_raw", "gx_raw", "gy_raw", "gz_raw")])
    times, raw = dedupe_imu(times, raw)
    values = scale_imu(raw)
    require_gravity(values)
    relative = (times.astype(np.float64) - int(origin_us)) / 1_000_000
    if np.any(np.diff(relative) <= 0):
        raise ValueError("IMU timestamps are not strictly increasing")
    rate = (len(relative) - 1) / float(relative[-1] - relative[0])
    return relative, values, rate


def source_frame_size(calibration):
    width, height = (int(value) for value in calibration["image_size"])
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise ValueError(f"Calibration image size must be positive and even: {width}x{height}")
    return width, height


def encode_checked(source, keep, target, count, decoded_count, rate, source_size, ffmpeg, rotation):
    """Copy kept frames. A declared half turn is the only geometric change."""
    width, height = source_size
    if rotation not in (0, 180):
        raise ValueError(f"Image rotation must be 0 or 180 degrees: {rotation}")
    target.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {source}")
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
               "-r", rate, "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", "18", "-bf", "0", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", "-fps_mode", "cfr", str(target)]
    log = target.with_suffix(".encode.log")
    keep_at = set(keep)
    try:
        with log.open("wb") as errors:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
            try:
                index = written = 0
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if (frame.shape[1], frame.shape[0]) != source_size:
                        raise ValueError(
                            f"Video frame is {frame.shape[1]}x{frame.shape[0]}, "
                            f"calibration is {source_size[0]}x{source_size[1]}")
                    if index in keep_at:
                        if rotation == 180:
                            frame = cv2.rotate(frame, cv2.ROTATE_180)
                        process.stdin.write(np.ascontiguousarray(frame).tobytes())
                        written += 1
                        if written == 1 or written % 300 == 0:
                            print(f"[{target.parent.name}] {written}", flush=True)
                    index += 1
                process.stdin.close()
                if process.wait() != 0:
                    raise RuntimeError(f"Video encoder failed: {log.read_text(errors='replace')}")
                if written != count or index != decoded_count:
                    raise ValueError(
                        f"Encoded {written} of {count} kept frames from {index} decoded, "
                        f"table has {decoded_count}")
            except BaseException:
                process.kill()
                process.wait()
                raise
    finally:
        capture.release()
        log.unlink(missing_ok=True)


def delivered_camera(side, calibration, rotation):
    """Publish the supplier Brown model. The output pixels are still in that frame."""
    camera = calibration[f"{side}_intrinsics"]
    width, height = source_frame_size(calibration)
    matrix = _matrix(camera["fx"], camera["fy"], camera["cx"], camera["cy"])
    if rotation == 180:
        matrix = rotate_intrinsics_180(matrix, width, height)
    record = dict(
        model="brown_conrady", coefficient_order="k1,k2,p1,p2,k3",
        fx=float(matrix[0, 0]), fy=float(matrix[1, 1]),
        cx=float(matrix[0, 2]), cy=float(matrix[1, 2]),
        width=width, height=height,
        distortion_coeffs=_distortion(camera, side).tolist(),
        undistorted=False, rectified=False)
    if side == "right":
        baseline_mm = float(calibration["stereo_extrinsics"]["baseline_mm"])
        if not math.isfinite(baseline_mm) or baseline_mm <= 0:
            raise ValueError("Stereo baseline is not a positive millimeter length")
        record["baseline_m"] = baseline_mm / 1000.0
    return record


def load_episode(dataset, info, episode_index):
    chunk = episode_index // int(info["chunks_size"])
    data_path = dataset / info["data_path"].format(episode_chunk=chunk, episode_index=episode_index)
    table = pq.read_table(data_path)
    length = table.num_rows
    if length < 2:
        raise ValueError(f"Episode {episode_index} has fewer than two frames")
    episodes = flat_column(table, "episode_index", np.int64)
    if set(episodes.tolist()) != {episode_index}:
        raise ValueError(f"Episode {episode_index} rows do not match the file")
    camera_us = flat_column(table, "source.camera_time_us", np.int64)
    duplicate = flat_column(table, "source.duplicate_exposure", bool)
    source_frames = flat_column(table, "source.frame_index", np.int64)
    keep, timestamps, rate, origin, span = kept_capture_times(camera_us, duplicate)
    keep = np.asarray(keep, dtype=np.int64)
    videos = {}
    for side, key in SOURCE_VIDEO.items():
        videos[side] = dataset / info["video_path"].format(
            episode_chunk=chunk, episode_index=episode_index, video_key=key)
        if not videos[side].is_file():
            raise ValueError(f"Missing {side} video: {videos[side]}")
    return dict(
        table_rows=length, keep=keep, timestamps=timestamps, rate=rate, origin=origin, span=span,
        camera_us=camera_us[keep], source_frames=source_frames, videos=videos,
        dropped=int(length - len(keep)))


def convert_episode(dataset, info, calibration, source_meta, episode_index, output, ffmpeg, ffprobe):
    output = Path(output)
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    if dataset == output or dataset in output.parents or output in dataset.parents:
        raise ValueError("Source and output directories must be disjoint")
    device, scale_source = imu_device_text(source_meta)
    require_icm42688(device)
    if not calibration.get("quality_pass"):
        raise ValueError("Stereo calibration did not pass the supplier quality check")
    recording = load_episode(dataset, info, episode_index)
    rotation = agreed_rotation(calibration, source_meta)
    if rotation not in (0, 180):
        raise ValueError(f"Image rotation must be 0 or 180 degrees: {rotation}")
    size = source_frame_size(calibration)
    imu_times, imu_values, imu_rate = episode_imu(dataset, recording["source_frames"], recording["origin"])
    count = len(recording["keep"])
    rate = recording["rate"]
    span = int(recording["span"])
    if span <= 0:
        raise ValueError("Episode capture span is empty")
    rate_arg = f"{(count - 1) * 1_000_000}/{span}"
    timestamps = recording["timestamps"]
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
    try:
        data = stage / "data/chunk-000/episode_000000"
        data.mkdir(parents=True)
        features, stats = {}, {}
        for side, key in CAMERAS.items():
            target = stage / layout.DEFAULT_VIDEO_PATH.format(episode_chunk=0, episode_index=0, video_key=key)
            encode_checked(recording["videos"][side], recording["keep"], target, count,
                           recording["table_rows"], rate_arg, size, ffmpeg, rotation)
            probed = video_description(target, ffprobe)
            if (probed["frames"] != count or probed["width"] != size[0] or probed["height"] != size[1]
                    or abs(probed["fps"] - rate) / rate > 1e-4):
                raise ValueError(f"{side} video does not match the camera clock: {probed}")
            features[key] = dict(
                dtype="video", shape=[probed["height"], probed["width"], 3],
                names=["height", "width", "channel"], fps=rate,
                info={"video.codec": probed["codec"], "video.pix_fmt": probed["pix_fmt"],
                      "undistorted": False, "rectified": False, "delivered_views": 2,
                      "camera_model": "brown_conrady", "distortion_model": "brown_conrady"})
            pq.write_table(pa.table({"timestamp": pa.array(timestamps),
                                     "episode_index": pa.array(np.zeros(count, dtype=np.int64))}),
                           data / (key + ".parquet"))
        kept_frames = recording["source_frames"][recording["keep"]].astype(np.int64).reshape(count, 1)
        absolute_ns = (recording["camera_us"].astype(np.int64) * 1000).reshape(count, 1)
        numeric = [
            ("observation.source.rgb_timestamp_ns", absolute_ns, ["timestamp_ns"], dict(
                source_feature="source.camera_time_us", unit="nanoseconds",
                note="unwrapped camera exposure clock")),
            ("observation.source.frame_index", kept_frames, ["frame_index"], dict(
                source_feature="source.frame_index",
                note="frame ordinal in the untouched source master")),
        ]
        for key, values, names, extra in numeric:
            write_numeric(data / (key + ".parquet"), timestamps, values, names)
            features[key] = dict(dtype=str(values.dtype), shape=[len(names)], names=names, fps=rate, **extra)
            stats[key] = stats_of(values, count)
        write_numeric(data / (MOTION_FEATURES["imu"] + ".parquet"), imu_times, imu_values, IMU_NAMES)
        features[MOTION_FEATURES["imu"]] = dict(
            dtype="float32", shape=[6], names=list(IMU_NAMES), fps=imu_rate,
            producer="qiyuxiyin", source_feature="native_imu_samples.parquet",
            layout="ax, ay, az, gx, gy, gz",
            units={"acceleration": "m/s^2", "angular_velocity": "rad/s"},
            scale=dict(device="ICM42688", accelerometer="8192 LSB/g", gyroscope="32.8 LSB/(deg/s)",
                       ranges="+/-4g / +/-1000dps", gravity_m_s2=GRAVITY_M_S2,
                       source=scale_source))
        stats[MOTION_FEATURES["imu"]] = stats_of(imu_values, len(imu_times))
        index = dict(timestamp=pa.array(timestamps), episode_index=pa.array(np.zeros(count, dtype=np.int64)),
                     frame_index=pa.array(np.arange(count)), index=pa.array(np.arange(count)),
                     task_index=pa.array(np.zeros(count, dtype=np.int64)))
        pq.write_table(pa.table(index), data / "master_index.parquet")
        converted = layout.create_empty_dataset_info(
            nominal_fps(rate), {**features, **layout.DEFAULT_FEATURES},
            master_feature=CAMERAS["left"], robot_type="egocentric_stereo_imu")
        converted.update(total_episodes=1, total_frames=count, total_tasks=1, total_videos=2,
                         splits={"train": "0:1"}, codebase_version="v2.1")
        write_json(stage / "meta/info.json", converted)
        (stage / "meta/episodes.jsonl").write_text(
            json.dumps(dict(episode_index=0, tasks=[""], length=count), ensure_ascii=False) + "\n",
            encoding="utf-8")
        (stage / "meta/tasks.jsonl").write_text(
            json.dumps(dict(task_index=0, task=""), ensure_ascii=False) + "\n", encoding="utf-8")
        (stage / "meta/episodes_stats.jsonl").write_text(
            json.dumps(dict(episode_index=0, stats=jsonable(stats)), allow_nan=False) + "\n",
            encoding="utf-8")
        stored = {side: delivered_camera(side, calibration, rotation) for side in ("left", "right")}
        cam_imu = calibration.get("cam_imu") or {}
        write_json(stage / "calibrations/cameras.json", dict(
            cameras=stored, image_rotation_deg=rotation, eyes_swapped=False,
            geometry="none",
            imu=dict(device=device, scale_source=scale_source,
                     R_cam_imu=cam_imu.get("R_cam_imu"),
                     timeshift_cam_imu_s=cam_imu.get("timeshift_cam_imu_s"),
                     translation_estimated=False,
                     quality_pass=cam_imu.get("quality_pass"))))
        write_json(stage / "calibrations/dataset_manifest.json", dict(
            dataset_name=output.name, sequence_name="episode_000000", reference_camera="left",
            intrinsics={side: {name: stored[side][name] for name in ("fx", "fy", "cx", "cy")}
                        for side in ("left", "right")},
            extrinsics={"baseline_m": stored["right"]["baseline_m"]},
            camera_features=dict(CAMERAS),
            stereo_pair=["head_left_rectified", "head_right_rectified"],
            frame_policy="source_order", eyes_swapped=False, geometry="none",
            source_episode=str(dataset)))
        supplier_task = ""
        tasks_path = dataset / "meta/tasks.jsonl"
        if tasks_path.is_file():
            task_row = json.loads(tasks_path.read_text(encoding="utf-8").splitlines()[0])
            supplier_task = str(task_row.get("task") or "")
        write_json(stage / "annotation/raw_episode_000000_structured.json", dict(
            schema_version="1.0", episode_dir=str(output / "data/chunk-000/episode_000000"),
            source=dict(file=str(dataset), episode_index=episode_index),
            task_description=supplier_task or None, task_name=None, subtask=[],
            scene_classification=dict(category="unknown", area="unknown",
                                      original_description=supplier_task or None),
            annotation_provenance=dict(
                provider="qiyuxiyin", unit_id=dataset.name, source_episode_index=episode_index,
                dropped_repeated_exposures=recording["dropped"], imu_samples=len(imu_times),
                eyes_swapped=False, geometry="none", imu_scale_source=scale_source,
                timeline="timestamp is the camera exposure clock, zeroed at the first kept frame")))
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return dict(output=str(output), frames=count, dropped_repeated_exposures=recording["dropped"],
                imu_samples=len(imu_times), fps=rate, resolution=list(size))


def convert_unit(dataset, output_dir, ffmpeg, ffprobe):
    dataset = Path(dataset).resolve()
    info = read_json(dataset / "meta/info.json")
    calibration = read_json(dataset / "source-stereo_calibration.json")
    source_meta = read_json(dataset / "source-meta.json")
    count = int(info["total_episodes"])
    if count < 1:
        raise ValueError(f"No episodes in {dataset}")
    results = []
    for episode_index in range(count):
        name = output_name(dataset.name, episode_index, count)
        output = Path(output_dir) / name
        if (output / "meta/info.json").is_file():
            results.append(dict(output=str(output.resolve()), reused=True))
            continue
        results.append(convert_episode(
            dataset, info, calibration, source_meta, episode_index,
            output, ffmpeg, ffprobe))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args(argv)
    units = conversion_sources(args.source.expanduser().resolve())
    output_dir = args.output_dir.expanduser().resolve()
    failed = 0
    for unit in units:
        try:
            dataset = open_source(unit)
            for result in convert_unit(dataset, output_dir, args.ffmpeg, args.ffprobe):
                print(json.dumps(result, ensure_ascii=False), flush=True)
        except Exception as error:
            failed += 1
            print(f"Failed {unit.name}: {error}", file=sys.stderr, flush=True)
            if len(units) == 1:
                raise
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
