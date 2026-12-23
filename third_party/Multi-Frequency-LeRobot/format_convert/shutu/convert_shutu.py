"""Convert one Shutu clip into a HumanCoin dataset.

A clip is one id directory containing ``{id}_data.hdf5`` and ``{id}_video.mp4``.
The hdf5 schema is ``unified-hand`` version 3: one distorted head view, both
hands, and English action segments. A frame that falls outside those segments
keeps its timestamp and takes the adjacent action: frames before the first
action use that action, frames after the last action use that action, and a
gap between actions uses the earlier one. The supplier start and end times
stay as recorded. Those segments are written in the annotation file.
``meta/tasks.jsonl`` and ``meta/episodes.jsonl`` keep one empty task. Undistortion
follows the camera class. Version 4 with lens ``HS-X7-650`` and the shared Brown
calibration is warped with ``k1=-0.08`` and the other coefficients at zero.
Brown clips at version 1, 2, or 3 with no lens name keep the hdf5 coefficients.
A 1280x720 clip with no version and the shared Brown calibration scaled by 2/3
keeps that clip's intrinsics and the same five coefficients. Kannala-Brandt
clips use those four coefficients with fisheye ``balance=0``.
Every class keeps the supplier focal-length ratio and ``R=I``, then crops edges
the way the L1 rectifier does. Any other Brown clip with no version, a different
lens, or a different calibration is rejected. This is monocular undistortion, not
stereo rectification. A measured
rate within 1 fps of 30 is written as 30 at the top level; the camera feature
keeps the measured rate, and the table timestamps stay on the source clock.

The delivered file is one view, so it is published as
``observation.images.head_left_rectified``. ``observation.raw_hand_*_points``
stores each frame's 3D joints in that undistorted camera. The virtual camera
is not rotated. HS-X7-650 observed joints keep the supplier depth and move
onto the ray of the ``k1=-0.08`` image; the other classes keep the supplier
camera point. A hand frame with
``observation_mask`` 0 keeps the supplier joint coordinates, including an
origin placeholder for a hand that has not entered the image. An observed
joint must stay in front of the camera. Hand confidence is
checked and is not written. Each hand's MANO parameters are written
as the 157-d ``observation.hand_left_mano`` and ``observation.hand_right_mano``
vectors: camera-frame translation, global rotation, 15 joint rotations, and
betas. Source axis-angle rotations are stored as row-major matrices.

A converted directory drops leading hyphens from the clip id.
``--1m0t0rS5qYzqldK9QLOw`` is written as ``1m0t0rS5qYzqldK9QLOw``. The source
directory and its hdf5 and mp4 names stay unchanged.

Example:
  python format_convert/shutu/convert_shutu.py \\
    --source "$HOME/data/shutu/--1m0t0rS5qYzqldK9QLOw" \\
    --output-dir "$HOME/data/shutu_humancoin/1m0t0rS5qYzqldK9QLOw"
"""

import argparse
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
DATASET_REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(DATASET_REPO))
from humancoin_datasets.download_data.shutu.inventory import published_directory_name
from humancoin_datasets.stereo_rectification.rectify_video import (
    compute_valid_crop_roi, crop_remap_maps,
)
from format_convert.field_naming import (
    HAND_FEATURES,
    HAND_LANDMARK_NAMES,
    MOTION_FEATURES,
    image_feature,
)
spec = importlib.util.spec_from_file_location("mf_layout", REPO / "src/mf_lerobot/utils.py")
layout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout)

CAMERA = image_feature("head_left_rectified")
HAND_POINTS = {
    "left": "observation.raw_hand_left_points",
    "right": "observation.raw_hand_right_points",
}
HAND_MANO = {
    "left": HAND_FEATURES["left_mano"],
    "right": HAND_FEATURES["right_mano"],
}
MANO_NAMES = (
    [f"global_transl_{axis}" for axis in ("x", "y", "z")]
    + [f"global_orient_{row}{column}" for row in range(3) for column in range(3)]
    + [f"hand_pose_{joint:02d}_{row}{column}" for joint in range(15) for row in range(3) for column in range(3)]
    + [f"beta_{index:02d}" for index in range(10)]
)
SOURCE_JOINTS = (
    "wrist",
    "thumb_1", "thumb_2", "thumb_3", "thumb_tip",
    "index_1", "index_2", "index_3", "index_tip",
    "middle_1", "middle_2", "middle_3", "middle_tip",
    "ring_1", "ring_2", "ring_3", "ring_tip",
    "little_1", "little_2", "little_3", "little_tip",
)
POSE_NAMES = ["x", "y", "z", "qx", "qy", "qz", "qw"]
POINT_NAMES = [f"{joint}_{axis}" for joint in HAND_LANDMARK_NAMES for axis in ("x", "y", "z")]
SHARED_BROWN_MATRIX = np.array(
    [[1071.7867431640625, 0.0, 1012.5692138671875],
     [0.0, 1082.3328857421875, 540.7603759765625],
     [0.0, 0.0, 1.0]], dtype=np.float64)
SHARED_BROWN_DISTORTION = np.array(
    [-0.3555000126361847, 0.09454499930143356, 0.001892999978736043, -0.001415999955497682, 0.0],
    dtype=np.float64)
HS_X7_DISTORTION = np.array([-0.08, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
SUPPLIER_HAND_POLICY = "X_new = R @ X_camera; R = I, so XYZ matches the supplier camera point"
HS_X7_HAND_POLICY = (
    "Observed joints keep the supplier depth. Their ray is the supplier point "
    "projected with the hdf5 coefficients and undistorted with k1=-0.08. "
    "Unobserved frames keep the supplier coordinates. The hand was not re-estimated.")
HS_X7_PROVENANCE = (
    "monocular OpenCV Brown-Conrady undistortion for HS-X7-650 version 4: "
    "k1=-0.08 and k2=p1=p2=k3=0, supplier focal lengths, R=I, then the L1 "
    "95 percent valid-edge crop; not stereo rectification. "
    "source_distortion_coeffs keeps the hdf5 coefficients. Observed hand points "
    "keep the supplier depth and move onto the k1=-0.08 ray; they were not re-estimated. "
    "Unobserved frames keep the supplier coordinates.")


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


def text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def nominal_fps(value):
    """Shutu clips are 30 fps recordings. The top-level field is that nominal rate."""
    fps = float(value)
    if not math.isfinite(fps) or abs(fps - 30) >= 1:
        raise ValueError(f"Expected a measured rate near 30 fps, got {value}")
    return 30


def video_description(path, ffprobe):
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames,width,height,codec_name,pix_fmt,avg_frame_rate",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"ffprobe failed for {path}")
    stream = json.loads(result.stdout)["streams"][0]
    rate = stream["avg_frame_rate"]
    numerator, denominator = rate.split("/")
    return dict(frames=int(stream["nb_read_frames"]), width=int(stream["width"]),
                height=int(stream["height"]), codec=stream["codec_name"], pix_fmt=stream["pix_fmt"],
                fps=float(numerator) / float(denominator))


def video_comment(path, ffprobe):
    """Read the mp4 comment. Lens and firmware live here, not in the hdf5."""
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format_tags=comment", "-of", "json", str(path)],
        capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"ffprobe failed for {path}")
    tags = (json.loads(result.stdout).get("format") or {}).get("tags") or {}
    raw = tags.get("comment")
    if not raw:
        return {}
    try:
        comment = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"Video comment is not JSON: {path}") from error
    if not isinstance(comment, dict):
        raise ValueError(f"Video comment is not a JSON object: {path}")
    return comment


def comment_version(comment):
    if "synapath_version" not in comment or comment["synapath_version"] is None:
        return None
    value = comment["synapath_version"]
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise ValueError(f"Unexpected synapath_version: {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Unexpected synapath_version: {value!r}") from error


def comment_lens(comment):
    lens = comment.get("synapath_lens_type")
    if lens is None:
        return None
    if not isinstance(lens, str):
        raise ValueError(f"Unexpected synapath_lens_type: {lens!r}")
    if lens.strip() in ("", "null"):
        return None
    return lens.strip()


def undistort_choice(model, order, matrix, distortion, comment, size):
    """Pick the warp for one camera class. Unknown Brown clips are rejected."""
    matrix = np.asarray(matrix, dtype=np.float64)
    distortion = np.asarray(distortion, dtype=np.float64).reshape(-1)
    version = comment_version(comment or {})
    lens = comment_lens(comment or {})
    if model == "opencv_brown_conrady" and order == "k1,k2,p1,p2,k3":
        if distortion.shape != (5,):
            raise ValueError("Brown-Conrady distortion is not five coefficients")
        if version == 4 and lens == "HS-X7-650":
            if size != (1920, 1080) or not (
                    np.allclose(matrix, SHARED_BROWN_MATRIX) and np.allclose(distortion, SHARED_BROWN_DISTORTION)):
                raise ValueError("HS-X7-650 version 4 does not use the shared 1920x1080 Brown calibration")
            return dict(
                kind="hs_x7_650", model="opencv_brown_conrady", applied=HS_X7_DISTORTION.copy(),
                order="k1,k2,p1,p2,k3", provenance=HS_X7_PROVENANCE)
        if version in (1, 2, 3) and lens is None:
            return dict(
                kind="brown_supplier", model="opencv_brown_conrady", applied=distortion.copy(),
                order="k1,k2,p1,p2,k3",
                provenance=("monocular OpenCV Brown-Conrady undistortion with the supplier "
                            "focal lengths and coefficients, R=I, then the L1 95 percent valid-edge crop; "
                            "not stereo rectification"))
        scaled = SHARED_BROWN_MATRIX.copy()
        scaled[0] *= 1280 / 1920
        scaled[1] *= 720 / 1080
        scaled[2, 2] = 1
        if (version is None and lens is None and size == (1280, 720)
                and np.allclose(matrix, scaled) and np.allclose(distortion, SHARED_BROWN_DISTORTION)):
            return dict(
                kind="brown_720", model="opencv_brown_conrady", applied=distortion.copy(),
                order="k1,k2,p1,p2,k3",
                provenance=("monocular OpenCV Brown-Conrady undistortion for the 1280x720 shared Brown "
                            "calibration: this clip's focal lengths and the hdf5 five coefficients, R=I, "
                            "then the L1 95 percent valid-edge crop; not stereo rectification"))
        raise ValueError(f"Brown clip has no undistortion class: version={version!r} lens={lens!r}")
    if model == "opencv_kannala_brandt" and order == "k1,k2,k3,k4":
        if distortion.shape != (4,):
            raise ValueError("Kannala-Brandt distortion is not four coefficients")
        return dict(
            kind="kannala_brandt", model="opencv_kannala_brandt", applied=distortion.copy(),
            order="k1,k2,k3,k4",
            provenance=("monocular OpenCV Kannala-Brandt undistortion with the supplier coefficients, "
                        "fisheye balance=0, R=I, then the L1 95 percent valid-edge crop; "
                        "not stereo rectification"))
    raise ValueError(f"Unexpected distortion model: {model} {order}")


def crop_valid_edges(map_x, map_y, matrix, size):
    """Crop with the L1 95 percent rule and shift the principal point."""
    matrix = np.asarray(matrix, dtype=np.float64).copy()
    width, height = size
    x0, y0, x1, y1 = compute_valid_crop_roi(map_x, map_y, width, height)
    cropped_width, cropped_height = x1 - x0, y1 - y0
    cropped_width -= cropped_width % 2
    cropped_height -= cropped_height % 2
    if cropped_width < 2 or cropped_height < 2:
        raise ValueError(f"Undistortion has no usable image: {(x0, y0, x1, y1)}")
    maps = crop_remap_maps(map_x, map_y, (x0, y0, x0 + cropped_width, y0 + cropped_height))
    matrix[0, 2] -= x0
    matrix[1, 2] -= y0
    return matrix, maps


def valid_pinhole(matrix, distortion, size, coefficients):
    matrix = np.asarray(matrix, dtype=np.float64)
    distortion = np.asarray(distortion, dtype=np.float64).reshape(-1)
    width, height = size
    return (matrix.shape == (3, 3) and distortion.shape == (coefficients,) and width >= 2 and height >= 2
            and width % 2 == 0 and height % 2 == 0 and matrix[0, 0] > 0 and matrix[1, 1] > 0
            and 0 < matrix[0, 2] < width and 0 < matrix[1, 2] < height
            and np.isfinite(matrix).all() and np.isfinite(distortion).all())


def undistort_geometry(matrix, distortion, size):
    """Remove Brown-Conrady distortion without changing the focal-length ratio.

    The remap uses the supplier pinhole and ``R = I``. Rows and columns that
    sample outside the source are then cropped with the L1 valid-region rule:
    a line stays when at least 95 percent of it lands inside the source, and
    the cropped width and height stay even. The principal point shifts by that
    crop. ``fx`` and ``fy`` stay at the supplier values.
    """
    matrix = np.asarray(matrix, dtype=np.float64).copy()
    distortion = np.asarray(distortion, dtype=np.float64).reshape(-1)
    if not valid_pinhole(matrix, distortion, size, 5):
        raise ValueError("Invalid Brown-Conrady calibration for undistortion")
    map_x, map_y = cv2.initUndistortRectifyMap(
        matrix, distortion, np.eye(3), matrix, size, cv2.CV_32FC1)
    return crop_valid_edges(map_x, map_y, matrix, size)


def undistort_kannala(matrix, distortion, size):
    """Remove Kannala-Brandt distortion with fisheye balance 0, then the L1 crop.

    ``balance=0`` chooses a new pinhole that keeps the focal-length ratio and
    drops the source area that would fall outside the frame. ``R`` stays ``I``.
    """
    matrix = np.asarray(matrix, dtype=np.float64).copy()
    distortion = np.asarray(distortion, dtype=np.float64).reshape(4, 1)
    if not valid_pinhole(matrix, distortion, size, 4):
        raise ValueError("Invalid Kannala-Brandt calibration for undistortion")
    new_matrix = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        matrix, distortion, size, np.eye(3), balance=0)
    if not valid_pinhole(new_matrix, distortion, size, 4):
        raise ValueError("Kannala-Brandt undistortion produced an invalid pinhole")
    map_x, map_y = cv2.fisheye.initUndistortRectifyMap(
        matrix, distortion, np.eye(3), new_matrix, size, cv2.CV_32FC1)
    return crop_valid_edges(map_x, map_y, new_matrix, size)


def undistorted_hand_points(points_cam, observed):
    """Return 3D joints in the undistorted camera. R=I, so XYZ is unchanged.

    ``observation_mask`` 0 keeps the supplier coordinates. Those frames may be
    the origin when the hand has not been observed. An observed joint must stay
    in front of the camera.
    """
    points = np.asarray(points_cam, dtype=np.float64)
    observed = np.asarray(observed)
    if (points.ndim != 3 or points.shape[1:] != (21, 3)
            or observed.shape != (len(points),) or not np.isin(observed, (0, 1)).all()):
        raise ValueError("Hand points are not 21 xyz joints in one camera")
    if not np.isfinite(points).all():
        raise ValueError("Hand joint coordinates are not finite")
    visible = observed == 1
    if np.any(points[visible, :, 2] <= 0):
        raise ValueError("Undistorted hand points must stay in front of the camera")
    return points.astype(np.float32)


def hand_points_on_applied_rays(points, observed, source_matrix, source_distortion,
                                applied_distortion, published_matrix):
    """Move observed joints onto the applied undistortion ray. Depth stays.

    Each observed joint is projected with the supplier coefficients, then
    placed at the pixel produced by undistorting that source pixel with the
    coefficients that warped the video. Unobserved frames stay unchanged.
    """
    base = undistorted_hand_points(points, observed)
    observed = np.asarray(observed)
    visible = observed == 1
    if not np.any(visible):
        return base
    source_matrix = np.asarray(source_matrix, dtype=np.float64)
    published_matrix = np.asarray(published_matrix, dtype=np.float64)
    source_distortion = np.asarray(source_distortion, dtype=np.float64).reshape(-1)
    applied_distortion = np.asarray(applied_distortion, dtype=np.float64).reshape(-1)
    xyz = np.asarray(base[visible], dtype=np.float64).reshape(-1, 3)
    zeros = np.zeros(3, dtype=np.float64)
    source, _ = cv2.projectPoints(xyz, zeros, zeros, source_matrix, source_distortion)
    mapped = cv2.undistortPoints(
        source, source_matrix, applied_distortion, P=published_matrix).reshape(-1, 2)
    if not np.isfinite(mapped).all():
        raise ValueError("Applied undistortion did not produce finite hand pixels")
    pixels = np.concatenate([mapped, np.ones((len(mapped), 1), dtype=np.float64)], axis=1)
    rays = np.linalg.solve(published_matrix, pixels.T).T
    updated = rays * xyz[:, 2:3]
    updated[:, 2] = xyz[:, 2]
    if np.any(updated[:, 2] <= 0) or not np.isfinite(updated).all():
        raise ValueError("Undistorted hand points must stay in front of the camera")
    out = np.array(base, dtype=np.float32, copy=True)
    out[visible] = updated.reshape(-1, 21, 3).astype(np.float32)
    return out


def write_undistorted_video(source, target, maps, source_size, count, fps, ffmpeg):
    height, width = maps[0].shape
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {source}")
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
               "-r", f"{fps:.12f}", "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(target)]
    log = target.with_suffix(".encode.log")
    try:
        with log.open("wb") as errors:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
            try:
                frames = 0
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if (frame.shape[1], frame.shape[0]) != tuple(source_size):
                        raise ValueError("Video resolution does not match the calibration image")
                    process.stdin.write(cv2.remap(frame, *maps, cv2.INTER_LINEAR).tobytes())
                    frames += 1
                process.stdin.close()
                if process.wait() != 0:
                    raise RuntimeError(f"Video encoder failed: {log.read_text(errors='replace')}")
                if frames != count:
                    raise ValueError(f"Video frame count {frames} differs from data {count}")
            except BaseException:
                process.kill()
                process.wait()
                raise
    finally:
        capture.release()
    log.unlink()


def require_video_clock(path, ffprobe, count, fps):
    """The re-encoded frame clock must stay within half a frame of the measured rate."""
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "frame=best_effort_timestamp_time", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"ffprobe failed for {path}")
    times = [float(line.strip().strip(",")) for line in result.stdout.splitlines() if line.strip()]
    if len(times) != count:
        raise ValueError(f"Encoded video has {len(times)} packets, data has {count}")
    tolerance = 0.5 / fps
    for index in (0, count // 2, count - 1):
        if abs(times[index] - index / fps) > tolerance:
            raise ValueError(f"Frame {index} is {times[index]} s, expected {index / fps}")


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


def require_strings(values, expected, name):
    found = tuple(text(value) for value in values)
    if found != expected:
        raise ValueError(f"{name} is {found}, expected {expected}")
    return found


def load_clip(clip):
    clip = Path(clip)
    data_path = clip / f"{clip.name}_data.hdf5"
    video_path = clip / f"{clip.name}_video.mp4"
    if not data_path.is_file() or not video_path.is_file():
        raise ValueError(f"Expected {clip.name}_data.hdf5 and {clip.name}_video.mp4 in {clip}")
    with h5py.File(data_path, "r") as handle:
        if text(handle.attrs["format"]) != "unified-hand" or int(handle.attrs["schema_version"]) != 3:
            raise ValueError(f"Unsupported Shutu schema in {data_path}")
        if text(handle.attrs["camera_coordinates"]) != "opencv_right_down_forward":
            raise ValueError("Camera coordinates are not OpenCV right-down-forward")
        if text(handle.attrs["camera_pose_convention"]) != "world_to_camera":
            raise ValueError("Camera poses are not world-to-camera")
        if text(handle.attrs["units"]) != "meters":
            raise ValueError("Hand units are not meters")
        require_strings(handle["hands/sides"][:], ("left", "right"), "hand sides")
        require_strings(handle["hands/joint_names"][:], SOURCE_JOINTS, "joint names")
        timestamps = np.asarray(handle["frames/timestamps_s"], dtype=np.float64)
        indices = np.asarray(handle["frames/index"], dtype=np.int64)
        poses = np.asarray(handle["camera/poses_w2c"], dtype=np.float64)
        intrinsics = np.asarray(handle["camera/intrinsics"], dtype=np.float64)
        distortion = np.asarray(handle["camera/distortion_coefficients"], dtype=np.float64)
        joints_cam = np.asarray(handle["hands/joints_cam_m"], dtype=np.float64)
        valid = np.asarray(handle["camera/valid_mask"], dtype=np.uint8)
        observed = np.asarray(handle["hands/observation_mask"], dtype=np.uint8)
        confidence = np.asarray(handle["hands/confidence"], dtype=np.float64)
        transl = np.asarray(handle["hands/mano/transl_cam_m"], dtype=np.float64)
        orient = np.asarray(handle["hands/mano/global_orient_cam_axis_angle"], dtype=np.float64)
        pose = np.asarray(handle["hands/mano/hand_pose_axis_angle"], dtype=np.float64)
        betas = np.asarray(handle["hands/mano/betas"], dtype=np.float64)
        if text(handle.attrs["mano_model_convention"]) != "MANO_RIGHT_mirrored_x_for_left":
            raise ValueError("Unexpected MANO model convention")
        starts = np.asarray(handle["semantics/actions/start_sec"], dtype=np.float64)
        ends = np.asarray(handle["semantics/actions/end_sec"], dtype=np.float64)
        labels = [text(value).strip() for value in handle["semantics/actions/action/en"][:]]
        description = text(handle["semantics/description/en"][()])
        distortion_model = text(handle["camera/distortion_model"][()])
        coefficient_order = text(handle["camera/distortion_coefficients"].attrs["coefficient_order"])
    count = len(timestamps)
    if count < 2 or indices.tolist() != list(range(count)):
        raise ValueError("Frame index is not a contiguous timeline starting at zero")
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("Frame timestamps must be strictly increasing")
    low_confidence_hand_frames = retained_hand_frames(valid, observed, confidence, joints_cam)
    mano = mano_parameters(transl, orient, pose, betas)
    if poses.shape != (count, 4, 4):
        raise ValueError("Unexpected pose or hand-point shape")
    if not np.allclose(intrinsics, intrinsics[0]) or not np.allclose(distortion, distortion[0]):
        raise ValueError("Intrinsics or distortion change within the clip")
    distortion = distortion[0].astype(np.float64)
    if distortion.ndim != 1 or distortion.shape[0] not in (4, 5) or not np.isfinite(distortion).all():
        raise ValueError("Distortion coefficients are not a finite 4- or 5-vector")
    if len(labels) != len(starts) or len(labels) != len(ends) or not labels or any(not label for label in labels):
        raise ValueError("Action labels do not match their time ranges")
    camera_to_world = np.linalg.inv(poses)
    relative = np.einsum("ab,tbc->tac", np.linalg.inv(camera_to_world[0]), camera_to_world)
    rotation = Rotation.from_matrix(relative[:, :3, :3])
    if np.max(np.abs(rotation.magnitude())) > math.pi:
        raise ValueError("Relative head rotation is outside one turn")
    quaternion = rotation.as_quat()
    head = np.concatenate([relative[:, :3, 3], quaternion], axis=1)
    if np.linalg.norm(head[0, :3]) > 1e-6 or abs(float(np.dot(head[0, 3:], [0, 0, 0, 1]))) < 0.999:
        raise ValueError("Frame 0 is not the clip head-pose origin")
    measured_fps = (count - 1) / float(timestamps[-1] - timestamps[0])
    assigned, adjacent = task_ids(timestamps, starts, ends)
    return dict(
        count=count, timestamps=timestamps, measured_fps=measured_fps, video=video_path,
        head=head.astype(np.float32), points=joints_cam.astype(np.float32), observed=observed,
        intrinsics=intrinsics[0], distortion=distortion,
        distortion_model=distortion_model, coefficient_order=coefficient_order,
        labels=labels, description=description.strip(),
        task_ids=assigned, adjacent_action_frames=adjacent,
        low_confidence_hand_frames=low_confidence_hand_frames,
        mano=mano)


def mano_parameters(transl, orient, pose, betas):
    """Expand supplier axis-angle MANO into the 157-d matrix layout."""
    count = len(transl)
    if (transl.shape != (count, 2, 3) or orient.shape != (count, 2, 3)
            or pose.shape != (count, 2, 15, 3) or betas.shape != (count, 2, 10)):
        raise ValueError("MANO parameter shape is not the supplier layout")
    if not all(np.isfinite(array).all() for array in (transl, orient, pose, betas)):
        raise ValueError("MANO parameters are not finite")
    global_orient = Rotation.from_rotvec(orient.reshape(-1, 3)).as_matrix().reshape(count, 2, 9)
    hand_pose = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(count, 2, 135)
    values = np.concatenate([transl, global_orient, hand_pose, betas], axis=-1)
    if values.shape[-1] != len(MANO_NAMES):
        raise ValueError("MANO vector is not 157-d")
    return values.astype(np.float32)


def retained_hand_frames(valid, observed, confidence, joints):
    """Keep supplier hand points. ``observation_mask`` 0 marks lower confidence."""
    count = joints.shape[0]
    if valid.shape != (count,) or not np.all(valid == 1):
        raise ValueError("Camera observations contain invalid frames")
    if observed.shape != (count, 2) or not np.isin(observed, (0, 1)).all():
        raise ValueError("Hand observation mask has an unexpected shape or value")
    if (confidence.shape != (count, 2) or not np.isfinite(confidence).all()
            or np.any((confidence < 0) | (confidence > 1))):
        raise ValueError("Hand confidence is missing or outside 0 to 1")
    if joints.shape != (count, 2, 21, 3) or not np.isfinite(joints).all():
        raise ValueError("Hand joint coordinates are not finite")
    return int(np.count_nonzero(observed == 0))


def task_ids(timestamps, starts, ends):
    """Assign every frame to an action. Returns ids and the number of frames filled from a neighbor."""
    timestamps = np.asarray(timestamps, dtype=np.float64)
    starts = np.asarray(starts, dtype=np.float64)
    ends = np.asarray(ends, dtype=np.float64)
    if starts.shape != ends.shape or starts.ndim != 1 or len(starts) == 0:
        raise ValueError("Action time range is invalid")
    if np.any(~np.isfinite(starts) | ~np.isfinite(ends) | (ends <= starts)):
        raise ValueError("Action time range is invalid")
    order = np.argsort(starts, kind="mergesort")
    assigned = np.full(len(timestamps), -1, dtype=np.int64)
    last = int(order[-1])
    for index in range(len(starts)):
        start, end = float(starts[index]), float(ends[index])
        upper = np.nextafter(end, math.inf) if index == last else end
        hits = (timestamps >= start) & (timestamps < upper)
        if np.any(assigned[hits] >= 0):
            raise ValueError("Action time ranges overlap")
        assigned[hits] = index
    missing = assigned < 0
    filled = int(np.count_nonzero(missing))
    if filled:
        first = int(order[0])
        sorted_ends = ends[order]
        for position in np.flatnonzero(missing):
            time = float(timestamps[position])
            if time < float(starts[first]):
                assigned[position] = first
            elif time >= float(ends[last]):
                assigned[position] = last
            else:
                previous = np.flatnonzero(sorted_ends <= time)
                assigned[position] = int(order[previous[-1]]) if len(previous) else first
    if np.any(assigned < 0):
        raise ValueError("Some frames fall outside the action time ranges")
    return assigned, filled


def task_segments(task_ids_array, timestamps, tasks, fps):
    segments = []
    start = 0
    count = len(task_ids_array)
    for index in range(1, count + 1):
        if index != count and task_ids_array[index] == task_ids_array[start]:
            continue
        end_s = float(timestamps[index]) if index < count else float(timestamps[-1]) + 1.0 / fps
        segments.append(dict(
            start_s=float(timestamps[start]), end_s=end_s, arm=None,
            action=[], object=None, destination=None, spatial_relation=None,
            contribution=None, progress=None, hands_visible=None, hands_wearing=None,
            text=tasks[int(task_ids_array[start])]))
        start = index
    return segments


def convert(clip, output, ffprobe="ffprobe", ffmpeg="ffmpeg"):
    clip, output = Path(clip).resolve(), Path(output).resolve()
    if clip == output or clip in output.parents or output in clip.parents:
        raise ValueError("Source and output directories must be disjoint")
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    recording = load_clip(clip)
    count = recording["count"]
    timestamps = recording["timestamps"]
    measured_fps = recording["measured_fps"]
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
    try:
        data = stage / "data/chunk-000/episode_000000"
        data.mkdir(parents=True)
        target = stage / layout.DEFAULT_VIDEO_PATH.format(episode_chunk=0, episode_index=0, video_key=CAMERA)
        target.parent.mkdir(parents=True, exist_ok=True)
        comment = video_comment(recording["video"], ffprobe)
        source_probe = video_description(recording["video"], ffprobe)
        if source_probe["frames"] != count:
            raise ValueError(f"Video has {source_probe['frames']} frames, data has {count}")
        source_size = (source_probe["width"], source_probe["height"])
        choice = undistort_choice(
            recording["distortion_model"], recording["coefficient_order"],
            recording["intrinsics"], recording["distortion"], comment, source_size)
        if choice["kind"] == "kannala_brandt":
            new_matrix, maps = undistort_kannala(recording["intrinsics"], choice["applied"], source_size)
        else:
            new_matrix, maps = undistort_geometry(recording["intrinsics"], choice["applied"], source_size)
        output_size = (maps[0].shape[1], maps[0].shape[0])
        write_undistorted_video(recording["video"], target, maps, source_size, count, measured_fps, ffmpeg)
        probed = video_description(target, ffprobe)
        if (probed["frames"] != count or probed["width"] != output_size[0] or probed["height"] != output_size[1]
                or abs(probed["fps"] - measured_fps) / measured_fps > 1e-4):
            raise ValueError(f"Undistorted video clock or shape does not match the source: {probed}")
        camera_fps = float(probed["fps"])
        require_video_clock(target, ffprobe, count, camera_fps)
        feature = dict(
            dtype="video", shape=[probed["height"], probed["width"], 3], names=["height", "width", "channel"],
            fps=camera_fps, info={"video.codec": probed["codec"], "video.pix_fmt": probed["pix_fmt"],
                                  "undistorted": True, "rectified": False, "delivered_views": 1,
                                  "undistort_class": choice["kind"],
                                  "camera_model": "pinhole", "distortion_model": "none"})
        pq.write_table(pa.table({"timestamp": pa.array(timestamps),
                                 "episode_index": pa.array(np.zeros(count, dtype=np.int64))}),
                       data / (CAMERA + ".parquet"))
        features = {CAMERA: feature}
        stats = {}
        numeric = []
        for side, index in (("left", 0), ("right", 1)):
            camera_points = recording["points"][:, index]
            observed = recording["observed"][:, index]
            if choice["kind"] == "hs_x7_650":
                values = hand_points_on_applied_rays(
                    camera_points, observed, recording["intrinsics"], recording["distortion"],
                    choice["applied"], new_matrix)
                policy = HS_X7_HAND_POLICY
            else:
                values = undistorted_hand_points(camera_points, observed)
                policy = SUPPLIER_HAND_POLICY
            values = values.reshape(count, 63)
            numeric.append((HAND_POINTS[side], values, POINT_NAMES, dict(
                coordinate_frame="undistorted_camera", unit="meters",
                point_order=HAND_LANDMARK_NAMES, producer="shutu",
                source_feature=f"hands.joints_cam_m[{side}]",
                coordinate_policy=policy,
                image_feature=CAMERA,
                note="observation_mask 0 keeps the supplier coordinates, including an origin placeholder")))
            numeric.append((HAND_MANO[side], recording["mano"][:, index], MANO_NAMES, dict(
                producer="shutu", coordinate_frame="per_frame_camera", unit="meters",
                rotation="row_major_matrix", source_rotation="axis_angle",
                layout="global_transl(3), global_orient(9), hand_pose(135), betas(10)",
                model_convention="MANO_RIGHT_mirrored_x_for_left",
                source_feature=(
                    "hands/mano/transl_cam_m, global_orient_cam_axis_angle, "
                    f"hand_pose_axis_angle, betas[{side}]"))))
        numeric.append((MOTION_FEATURES["relative_head_pose"], recording["head"], POSE_NAMES, dict(
            quaternion_order="xyzw", coordinate_frame="original_camera_at_frame_0",
            source_feature="camera.poses_w2c",
            alignment="clip origin only; not a dataset-wide world frame")))
        rgb_time = np.round(timestamps * 1e9).reshape(count, 1).astype(np.int64)
        numeric.append(("observation.source.rgb_timestamp_ns", rgb_time, ["timestamp_ns"], dict(
            source_feature="frames.timestamps_s", unit="nanoseconds")))
        for key, values, names, extra in numeric:
            write_numeric(data / (key + ".parquet"), timestamps, values, names)
            features[key] = dict(dtype=str(values.dtype), shape=[len(names)], names=names,
                                 fps=measured_fps, **extra)
            stats[key] = stats_of(values, count)
        index = dict(timestamp=pa.array(timestamps), episode_index=pa.array(np.zeros(count, dtype=np.int64)),
                     frame_index=pa.array(np.arange(count)), index=pa.array(np.arange(count)),
                     task_index=pa.array(np.zeros(count, dtype=np.int64)))
        pq.write_table(pa.table(index), data / "master_index.parquet")
        converted = layout.create_empty_dataset_info(
            nominal_fps(measured_fps), {**features, **layout.DEFAULT_FEATURES},
            master_feature=CAMERA, robot_type="ego")
        converted.update(total_episodes=1, total_frames=count, total_tasks=1,
                         total_videos=1, splits={"train": "0:1"}, codebase_version="v2.1")
        write_json(stage / "meta/info.json", converted)
        episode = dict(episode_index=0, tasks=[""], length=count)
        (stage / "meta/episodes.jsonl").write_text(json.dumps(episode, ensure_ascii=False) + "\n", encoding="utf-8")
        (stage / "meta/tasks.jsonl").write_text(
            json.dumps(dict(task_index=0, task=""), ensure_ascii=False) + "\n", encoding="utf-8")
        (stage / "meta/episodes_stats.jsonl").write_text(
            json.dumps(dict(episode_index=0, stats=jsonable(stats)), allow_nan=False) + "\n", encoding="utf-8")
        segments = task_segments(recording["task_ids"], timestamps, recording["labels"], measured_fps)
        source_matrix = recording["intrinsics"]
        camera = dict(
            model="pinhole", fx=float(new_matrix[0, 0]), fy=float(new_matrix[1, 1]),
            cx=float(new_matrix[0, 2]), cy=float(new_matrix[1, 2]),
            width=probed["width"], height=probed["height"], distortion_coeffs=[],
            undistort_class=choice["kind"],
            source_model=recording["distortion_model"],
            source_fx=float(source_matrix[0, 0]), source_fy=float(source_matrix[1, 1]),
            source_cx=float(source_matrix[0, 2]), source_cy=float(source_matrix[1, 2]),
            source_distortion_coeffs=recording["distortion"].tolist(),
            source_coefficient_order=recording["coefficient_order"],
            applied_model=choice["model"],
            applied_distortion_coeffs=choice["applied"].tolist(),
            applied_coefficient_order=choice["order"])
        cameras = dict(
            intrinsics_provenance=choice["provenance"],
            cameras={"left": camera}, coordinate_frame="opencv_right_down_forward",
            pose_convention="world_to_camera")
        write_json(stage / "calibrations/cameras.json", cameras)
        write_json(stage / "calibrations/dataset_manifest.json", dict(
            dataset_name=clip.name, sequence_name="episode_000000", reference_camera="left",
            videos={"left": dict(
                path=str(output / layout.DEFAULT_VIDEO_PATH.format(
                    episode_chunk=0, episode_index=0, video_key=CAMERA)),
                fps=camera_fps, width=probed["width"], height=probed["height"],
                frame_count=count, codec=probed["codec"])},
            intrinsics={"left": {key: camera[key] for key in ("fx", "fy", "cx", "cy", "width", "height", "model")}},
            camera_features={"left": CAMERA}, stereo_pair=[], frame_policy="source_order",
            synchronization_checked=False, source_episode=str(output / "data/chunk-000/episode_000000")))
        write_json(stage / "annotation/raw_episode_000000_structured.json", dict(
            schema_version="1.0", episode_dir=str(output / "data/chunk-000/episode_000000"),
            source=dict(file=str(clip / f"{clip.name}_data.hdf5")),
            timesteps_s=sorted({time for row in segments for time in (row["start_s"], row["end_s"])}),
            task_description=recording["description"] or None, task_name=None, subtask=segments,
            scene_classification=dict(category="unknown", area="unknown", original_description=recording["description"]),
            annotation_provenance=dict(
                provider="shutu", action_extraction="source English action text preserved",
                adjacent_action_frames=recording["adjacent_action_frames"],
                low_confidence_hand_frames=recording["low_confidence_hand_frames"],
                timeline=("frames.timestamps_s remain the capture times; the undistorted video is "
                          "re-encoded on that measured rate. Supplier start_sec and end_sec are "
                          "unchanged. Frames outside those ranges take the adjacent action: "
                          "leading frames use the first action, trailing frames use the last action, "
                          "and an interior gap uses the previous action."))))
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return dict(output=str(output), frames=count, tasks=len(recording["labels"]),
                features=len(features), undistort_class=choice["kind"])


def output_directory(output_dir, relative):
    """Place one clip, removing a leading hyphen prefix from the folder name."""
    if relative is None:
        if output_dir.name.startswith("-"):
            return output_dir.with_name(published_directory_name(output_dir.name))
        return output_dir
    return output_dir / published_directory_name(relative)


def conversion_jobs(source):
    if (source / f"{source.name}_data.hdf5").is_file():
        return [(source, None)]
    jobs = []
    if source.is_dir():
        for child in sorted(source.iterdir()):
            if child.is_dir() and not child.name.startswith(".") and (child / f"{child.name}_data.hdf5").is_file():
                jobs.append((child, child.name))
    if not jobs:
        raise ValueError(f"No Shutu clips found in {source}")
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    jobs = conversion_jobs(args.source.resolve())
    single = len(jobs) == 1 and jobs[0][1] is None
    failed = 0
    for clip, relative in jobs:
        output = output_directory(args.output_dir, relative)
        try:
            print(json.dumps(convert(clip, output, args.ffprobe, args.ffmpeg), ensure_ascii=False), flush=True)
        except Exception as error:
            failed += 1
            print(f"Failed {clip}: {error}", file=sys.stderr, flush=True)
            if single:
                raise
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
