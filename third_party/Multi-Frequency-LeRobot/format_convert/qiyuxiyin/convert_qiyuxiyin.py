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
and keep increasing. The top-level ``fps`` is the measured camera rate,
which must lie in [27.5, 31), rounded half up. An episode outside that band
is not converted: ``{output-dir}/.skipped/{name}.json`` records it and the
other episodes of the unit continue; a unit fails only when every episode
is skipped. Camera features and the table ``timestamp`` keep
the measured clock.

The head IMU is an ICM42688. A full ``source-meta.json`` records the capture
default ``+/-4g / +/-1000dps``. A derived container omits that block and says
the Nori layout is documented, so it uses the same default. Counts are scaled
with the datasheet sensitivity (8192 LSB/g and 32.8 LSB per deg/s), then the
median acceleration must sit near one gravity. Any other device string is
rejected. The supplier calibration is copied onto the published cameras
without being applied to the pixels. ``calibrations/cameras.json`` follows the
maiqingzhineng stereo layout (``T_left_right`` with ``p_left = T_left_right @
p_right``, meters) and adds the Brown distortion per camera, ``T_right_left``
and the rectification R1/R2/P1/P2/Q. ``calibrations/dataset_manifest.json``
lists the videos, intrinsics and extrinsics as the shared L1 tools read them. ``calibrations/source_geometry.json`` is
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
SKIPPED_DIR = ".skipped"
IMU_NAMES = ["ax", "ay", "az", "gx", "gy", "gz"]
ROBOT_TYPE = "ego"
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


class RateOutOfRange(ValueError):
    """The measured camera rate is outside the accepted band; the episode is skipped."""


def nominal_fps(value):
    """Qiyuxiyin clips are 30 fps recordings; dropped frames pull some to 27.5-30.

    The top-level field is the measured rate in [27.5, 31) rounded half up.
    Conversions made before this rule recorded [29, 29.5) as 30.
    """
    fps = float(value)
    if math.isfinite(fps) and 27.5 <= fps < 31:
        return math.floor(fps + 0.5)
    raise RateOutOfRange(f"Expected a measured rate near 30 fps, got {value}")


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
    """Drop repeated exposures and return indices, relative seconds, rate, and origin.

    An episode cut from a longer recording can open on a repeat of an exposure
    outside the episode, so leading repeats are dropped without a comparison.
    """
    camera_us = np.asarray(camera_us, dtype=np.int64)
    duplicate = np.asarray(duplicate, dtype=bool)
    if camera_us.ndim != 1 or duplicate.shape != camera_us.shape or len(camera_us) < 2:
        raise ValueError("Capture timeline is too short")
    keep = []
    for index, repeated in enumerate(duplicate):
        if repeated:
            if not keep:
                continue
            if int(camera_us[index]) != int(camera_us[index - 1]):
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
    return record


def _rigid(rotation, translation):
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def _supplier_matrix(block, name, shape):
    matrix = np.asarray(block[name], dtype=np.float64)
    if matrix.shape != shape or not np.isfinite(matrix).all():
        raise ValueError(f"Supplier {name} is not a finite {shape} matrix")
    return matrix


def delivered_stereo(calibration, rotation):
    """Supplier stereo extrinsics and rectification in the delivered pixel frame, meters.

    Supplier ``T``, ``P2`` and ``Q`` are millimeters. A 180 degree turn rotates
    each camera about its optical axis and flips the pixel grid, so the
    rotations, translations and projections are expressed in the turned frames.
    """
    stereo, rect = calibration["stereo_extrinsics"], calibration["rectification"]
    rotation_rl = _supplier_matrix(stereo, "R", (3, 3))
    translation_rl = _supplier_matrix(stereo, "T", (3,)) / 1000.0
    r1, r2 = (_supplier_matrix(rect, name, (3, 3)) for name in ("R1", "R2"))
    p1, p2 = (_supplier_matrix(rect, name, (3, 4)) for name in ("P1", "P2"))
    q = _supplier_matrix(rect, "Q", (4, 4))
    p1[:, 3] /= 1000.0
    p2[:, 3] /= 1000.0
    q[3, 2:] *= 1000.0
    width, height = source_frame_size(calibration)
    if rotation == 180:
        turn = np.diag([-1.0, -1.0, 1.0])
        pixels = np.array([[-1.0, 0, width - 1], [0, -1.0, height - 1], [0, 0, 1.0]])
        rotation_rl, translation_rl = turn @ rotation_rl @ turn, turn @ translation_rl
        r1, r2 = turn @ r1 @ turn, turn @ r2 @ turn
        turn4 = np.diag([-1.0, -1.0, 1.0, 1.0])
        p1, p2 = pixels @ p1 @ turn4, pixels @ p2 @ turn4
        disparity = np.array([[-1.0, 0, 0, width - 1], [0, -1.0, 0, height - 1], [0, 0, -1.0, 0], [0, 0, 0, 1.0]])
        q = turn4 @ q @ disparity
    baseline = float(np.linalg.norm(translation_rl))
    if not math.isfinite(baseline) or baseline <= 0:
        raise ValueError("Stereo baseline is not a positive length")
    right_left = _rigid(rotation_rl, translation_rl)
    return dict(
        T_left_right=np.linalg.inv(right_left).tolist(), T_right_left=right_left.tolist(),
        baseline_m=baseline,
        rectification=dict(
            applied=False, image_size=[width, height], translation_unit="meters",
            R1=r1.tolist(), R2=r2.tolist(), P1=p1.tolist(), P2=p2.tolist(), Q=q.tolist(),
            note="cv2.initUndistortRectifyMap(K, distortion_coeffs, R1/R2, P1/P2, image_size) "
                 "for left/right; the delivered pixels are not rectified"),
        supplier_quality=dict(
            reprojection_error_px=stereo.get("reprojection_error"),
            epipolar_y_median_px=stereo.get("epipolar_y_median_px"),
            epipolar_y_p90_px=stereo.get("epipolar_y_p90_px")))


def cameras_document(calibration, rotation, imu):
    """``calibrations/cameras.json`` in the maiqingzhineng stereo layout, keeping the Brown model."""
    stereo = delivered_stereo(calibration, rotation)
    return dict(
        schema="qiyuxiyin/lerobot-stereo-cameras", schema_version=1,
        primary_camera="left", coordinate_reference="left_camera",
        extrinsic_convention="p_left = T_left_right @ p_right; p_right = T_right_left @ p_left",
        translation_unit="meter",
        camera_video_keys=dict(CAMERAS),
        cameras={side: delivered_camera(side, calibration, rotation) for side in ("left", "right")},
        T_left_right=stereo["T_left_right"], T_right_left=stereo["T_right_left"],
        baseline_m=stereo["baseline_m"],
        rectification=stereo["rectification"], supplier_quality=stereo["supplier_quality"],
        intrinsics_provenance="supplier source-stereo_calibration.json left/right intrinsics, Brown-Conrady; "
                              "the delivered pixels are neither undistorted nor rectified",
        image_rotation_deg=rotation, eyes_swapped=False, geometry="none", imu=imu)


def video_entry(key, fps, width, height, frame_count, codec):
    """Manifest video record. The path is relative to the dataset root."""
    return dict(path=layout.DEFAULT_VIDEO_PATH.format(episode_chunk=0, episode_index=0, video_key=key),
                fps=float(fps), width=int(width), height=int(height),
                frame_count=int(frame_count), codec=codec)


def manifest_document(name, cameras, videos, source_episode):
    """``calibrations/dataset_manifest.json``; ``source_episode`` is the unpacked supplier episode."""
    intrinsics = {}
    for side in ("left", "right"):
        camera = cameras["cameras"][side]
        intrinsics[side] = {key: camera[key] for key in (
            "fx", "fy", "cx", "cy", "width", "height", "model", "coefficient_order", "distortion_coeffs")}
    return dict(
        dataset_name=name, sequence_name="episode_000000", reference_camera="left",
        videos=videos, intrinsics=intrinsics,
        extrinsics=dict(T_left_right=cameras["T_left_right"], T_right_left=cameras["T_right_left"],
                        convention=cameras["extrinsic_convention"], baseline_m=cameras["baseline_m"]),
        camera_features=dict(CAMERAS), stereo_pair=["head_left_rectified", "head_right_rectified"],
        frame_policy="source_order", synchronization_checked=False,
        eyes_swapped=False, geometry="none", source_episode=str(source_episode))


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
    nominal_fps(recording["rate"])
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
        features, stats, video_records = {}, {}, {}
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
            video_records[side] = video_entry(key, rate, probed["width"], probed["height"], count, probed["codec"])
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
            master_feature=CAMERAS["left"], robot_type=ROBOT_TYPE)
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
        cam_imu = calibration.get("cam_imu") or {}
        cameras = cameras_document(calibration, rotation, imu=dict(
            device=device, scale_source=scale_source,
            R_cam_imu=cam_imu.get("R_cam_imu"),
            timeshift_cam_imu_s=cam_imu.get("timeshift_cam_imu_s"),
            translation_estimated=False,
            quality_pass=cam_imu.get("quality_pass")))
        write_json(stage / "calibrations/cameras.json", cameras)
        write_json(stage / "calibrations/dataset_manifest.json",
                   manifest_document(output.name, cameras, video_records, dataset))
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
        marker = Path(output_dir) / SKIPPED_DIR / (name + ".json")
        if (output / "meta/info.json").is_file():
            results.append(dict(output=str(output.resolve()), reused=True))
            continue
        if marker.is_file():
            results.append(read_json(marker))
            continue
        try:
            results.append(convert_episode(
                dataset, info, calibration, source_meta, episode_index,
                output, ffmpeg, ffprobe))
        except RateOutOfRange as error:
            skipped = dict(output=str(output.resolve()), skipped="measured_fps_out_of_range",
                           source_episode_index=episode_index, error=str(error))
            write_json(marker, skipped)
            results.append(skipped)
    if all("skipped" in result for result in results):
        raise ValueError(f"Every episode of {dataset.name} was skipped")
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
