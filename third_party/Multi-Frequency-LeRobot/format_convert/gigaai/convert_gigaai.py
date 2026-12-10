"""Convert one GigaAI episode mcap into a HumanCoin dataset.

A clip is one ``{recording}_{window}.mcap``. It carries two Kannala-Brandt
fisheye views, 21-joint hands in a trajectory world, and a head pose.
Kannala-Brandt is the equidistant model used by the L1 stereo rectifier.
Both views are undistorted and stereo-rectified with the OpenCV fisheye
rotations, rendered directly at the fixed ``OUTPUT_SIZE`` with the principal
point at the image center and the smallest focal length that keeps every
pixel inside both source images, so every clip publishes the same resolution.
A clip fails if that horizontal FOV is outside ``HORIZONTAL_FOV_DEG`` or if
more than ``DARK_FRACTION_MAX`` of a view stays black in every sampled frame
(lens vignette). They are published
as ``observation.images.head_left_rectified`` and
``observation.images.head_right_rectified``. Hand points are transformed into
that frame's rectified left camera. An invalid hand keeps a zero placeholder
so the timeline stays aligned with the video. IMU samples stay on their own
clock and are written as ``observation.imu``. The supplier world poses are
saved as ``observation.head_pose`` and ``observation.head_left_camera_pose``.
The rigid head-to-left-camera transform and the IMU-to-left-camera extrinsic
(``t_cam0_imu`` from ``/calibration/imu``) are written once in
``calibrations/source_geometry.json``. Stereo calibration uses
``calibrations/dataset_manifest.json`` and ``calibrations/rectify_params.yaml``.
``meta/tasks.jsonl`` keeps one empty task. Scene and task labels stay in
the annotation file.

Example:
  python format_convert/gigaai/convert_gigaai.py \\
    --source "$HOME/data/gigaai/019eb623-e8ff-7ea1-9de0-f8f818d59fd9_0143-0213.mcap" \\
    --output-dir "$HOME/data/gigaai_humancoin"
"""

import argparse
import base64
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
DATASET_REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(DATASET_REPO))
from format_convert.field_naming import HAND_LANDMARK_NAMES, MOTION_FEATURES, image_feature
from format_convert.jianzhi.convert_jianzhi_mcap import DynamicProtobufDecoder, iter_h264_frames
from humancoin_datasets.stereo_rectification.equidistant import EquidistantCameraModel
spec = importlib.util.spec_from_file_location("mf_layout", REPO / "src/mf_lerobot/utils.py")
layout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout)

FPS = 30.0
PERIOD_NS = 1_000_000_000 / FPS
OUTPUT_SIZE = (1920, 1166)
# Known GigaAI rigs fit at 132.7-136.2 degrees horizontally.
HORIZONTAL_FOV_DEG = (100.0, 150.0)
# A pixel black in every sampled frame is lens vignette, not scene; known rigs stay near 0.02%.
DARK_LEVEL = 8
DARK_FRACTION_MAX = 0.01
DARK_SAMPLE_EVERY = 30
CAMERAS = {"left": image_feature("head_left_rectified"), "right": image_feature("head_right_rectified")}
CAMERA_TOPICS = {"left": "/cam0/video", "right": "/cam1/video"}
INFO_TOPICS = {"left": "/cam0/camera_info", "right": "/cam1/camera_info"}
HAND_POINTS = {
    "left": "observation.raw_hand_left_points",
    "right": "observation.raw_hand_right_points",
}
HAND_TOPICS = {"left": "/hands/left", "right": "/hands/right"}
POSE_NAMES = ["x", "y", "z", "qx", "qy", "qz", "qw"]
CAM_LEFT_POSE = "observation.head_left_camera_pose"
POINT_NAMES = [f"{joint}_{axis}" for joint in HAND_LANDMARK_NAMES for axis in ("x", "y", "z")]
IMU_NAMES = ["ax", "ay", "az", "gx", "gy", "gz"]
IMU_TOPIC = "/imu"
IMU_CALIBRATION_TOPIC = "/calibration/imu"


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


def frame_index(log_time):
    index = int(round(log_time / PERIOD_NS))
    if abs(log_time - index * PERIOD_NS) > 2:
        raise ValueError(f"Timestamp {log_time} ns is not on the 30 fps grid")
    return index


def pose_matrix(translation, quaternion_xyzw):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(quaternion_xyzw).as_matrix()
    matrix[:3, 3] = translation
    return matrix


def matrix_to_pose(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    pose = np.empty(7, dtype=np.float64)
    pose[:3] = matrix[:3, 3]
    pose[3:] = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return pose


def pose_to_matrix(pose):
    pose = np.asarray(pose, dtype=np.float64)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    matrix[:3, 3] = pose[:3]
    return matrix


def rig_pose_tables(frames, count):
    """World poses of the head and left camera, plus their rigid extrinsic.

    ``frames`` maps a video index to ``child -> (parent, 4x4)`` before any
    held-pose fill. A missing pose stays zero. The head-to-camera extrinsic is
    repeated on every frame, including a frame whose transform was absent.
    """
    camera = np.zeros((count, 7), dtype=np.float64)
    head = np.zeros((count, 7), dtype=np.float64)
    camera_present = np.zeros(count, dtype=bool)
    head_present = np.zeros(count, dtype=bool)
    for index, poses in frames.items():
        if not 0 <= index < count:
            raise ValueError(f"Pose frame {index} is outside 0..{count - 1}")
        for child, values, present in (
                ("cam0", camera, camera_present), ("head", head, head_present)):
            if child not in poses:
                continue
            parent, matrix = poses[child]
            if parent != "world":
                raise ValueError(f"{child} is not a child of world")
            values[index] = matrix_to_pose(matrix)
            present[index] = True
    both = np.flatnonzero(camera_present & head_present)
    if len(both) == 0:
        raise ValueError("No frame has both a head pose and a left-camera pose")
    extrinsic = None
    for index in both:
        head_from_camera = np.linalg.inv(pose_to_matrix(head[index])) @ pose_to_matrix(camera[index])
        if extrinsic is None:
            extrinsic = head_from_camera
        elif not np.allclose(extrinsic, head_from_camera, atol=1e-5):
            raise ValueError("Head to left-camera extrinsic changes within the episode")
    repeated = np.repeat(matrix_to_pose(extrinsic)[None, :], count, axis=0)
    missing = [int(index) for index in sorted(
        set(np.flatnonzero(~camera_present)).union(np.flatnonzero(~head_present)))]
    return (camera.astype(np.float32), head.astype(np.float32), repeated.astype(np.float32), missing)


def transform_points(points, world_from_camera):
    camera_from_world = np.linalg.inv(world_from_camera)
    homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    return (camera_from_world @ homogeneous.T).T[:, :3]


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


# Protobuf omits zero-valued fields, so an identity rotation decodes as {"w": 1.0}.
def vec3(value):
    return [float(value.get(axis, 0.0)) for axis in "xyz"]


def quat_xyzw(value):
    return [float(value.get(axis, 0.0)) for axis in "xyzw"]


def imu_sample(decoded, log_time):
    """One IMU row on the mcap clock: acceleration, then angular velocity.

    Protobuf omits a component whose value is zero, so a missing axis is 0.
    """
    accel = decoded["linear_acceleration_m_s2"]
    gyro = decoded["angular_velocity_rad_s"]
    values = [float(accel.get(axis, 0.0)) for axis in "xyz"] + [float(gyro.get(axis, 0.0)) for axis in "xyz"]
    stamp = decoded.get("timestamp_ns")
    if stamp is not None and abs(int(stamp) - int(log_time)) > 1_000_000:
        raise ValueError(f"IMU timestamp {stamp} ns disagrees with log time {log_time}")
    return log_time / 1e9, values


def imu_to_cam_left(decoded):
    """Rigid IMU-to-left-camera extrinsic from ``/calibration/imu`` ``t_cam0_imu``.

    Supplier frames are ``parent=cam0`` and ``child=imu0``, so a point in the IMU
    frame maps into the left camera as ``p_cam0 = T @ p_imu``.
    """
    transform = decoded.get("t_cam0_imu")
    if not isinstance(transform, dict):
        raise ValueError("IMU calibration is missing t_cam0_imu")
    parent = transform.get("parent_frame")
    child = transform.get("child_frame")
    if parent != "cam0" or child != "imu0":
        raise ValueError(f"Unexpected IMU extrinsic frames: {parent} -> {child}")
    pose = transform.get("pose") or {}
    values = np.asarray(
        vec3(pose.get("position_m") or {}) + quat_xyzw(pose.get("orientation") or {}), dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("IMU extrinsic pose is not finite")
    if abs(np.linalg.norm(values[3:]) - 1.0) > 1e-3:
        raise ValueError("IMU extrinsic orientation is not a unit quaternion")
    matrix = pose_to_matrix(values)
    return dict(
        quaternion_order="xyzw", coordinate_frame="cam_left", child_frame="imu",
        transform="p_cam_left = T @ p_imu",
        source_feature="/calibration/imu t_cam0_imu", translation_unit="m",
        parent_frame=parent, source_child_frame=child,
        imu_id=decoded.get("imu_id"), rate_hz=decoded.get("rate_hz"),
        time_offset_ns=decoded.get("time_offset_ns"),
        calibration_source=decoded.get("calibration_source"),
        **{name: float(value) for name, value in zip(POSE_NAMES, values)},
        matrix=matrix.tolist())


def load_imu(path):
    """Read ``/imu`` without decoding the video."""
    decoder = DynamicProtobufDecoder()
    samples = []
    with Path(path).open("rb") as stream:
        from mcap.reader import make_reader
        for schema, channel, message in make_reader(stream).iter_messages(topics=[IMU_TOPIC]):
            samples.append(imu_sample(decoder.decode(schema, message.data), message.log_time))
    return imu_table(samples)


def imu_table(samples):
    """Return timestamps, values, and the measured rate. Empty input stays empty."""
    if not samples:
        return None
    times = np.asarray([sample[0] for sample in samples], dtype=np.float64)
    values = np.asarray([sample[1] for sample in samples], dtype=np.float64)
    if (times.ndim != 1 or values.shape != (len(times), 6) or not np.isfinite(times).all()
            or not np.isfinite(values).all() or np.any(np.diff(times) <= 0)):
        raise ValueError("IMU samples are not finite and strictly increasing")
    rate = (len(times) - 1) / float(times[-1] - times[0])
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError(f"Invalid IMU rate: {rate}")
    return times, values.astype(np.float32), float(rate)


def imu_spec(rate):
    return dict(
        dtype="float32", shape=[len(IMU_NAMES)], names=list(IMU_NAMES), fps=rate,
        producer="gigaai", source_feature=IMU_TOPIC,
        layout="ax, ay, az, gx, gy, gz",
        units={"acceleration": "m/s^2", "angular_velocity": "rad/s"})


def load_episode(path):
    decoder = DynamicProtobufDecoder()
    videos = {side: {} for side in CAMERAS}
    hands = {side: {} for side in HAND_POINTS}
    head = {}
    cameras = {}
    stereo = {}
    imu = []
    imu_extrinsics = []
    meta = None
    with Path(path).open("rb") as stream:
        from mcap.reader import make_reader
        for schema, channel, message in make_reader(stream).iter_messages():
            topic = channel.topic
            if topic not in set(CAMERA_TOPICS.values()) | set(INFO_TOPICS.values()) | set(HAND_TOPICS.values()) | {
                    "/tf", "/episode/meta", IMU_TOPIC, IMU_CALIBRATION_TOPIC}:
                continue
            decoded = decoder.decode(schema, message.data)
            if topic == IMU_TOPIC:
                imu.append(imu_sample(decoded, message.log_time))
                continue
            if topic == IMU_CALIBRATION_TOPIC:
                imu_extrinsics.append(imu_to_cam_left(decoded))
                continue
            index = frame_index(message.log_time) if topic != "/episode/meta" and topic not in INFO_TOPICS.values() else None
            if topic == "/episode/meta":
                meta = decoded
            elif topic in INFO_TOPICS.values():
                side = next(name for name, item in INFO_TOPICS.items() if item == topic)
                cameras[side] = decoded
            elif topic in CAMERA_TOPICS.values():
                side = next(name for name, item in CAMERA_TOPICS.items() if item == topic)
                videos[side][index] = base64.b64decode(decoded["data"])
            elif topic in HAND_TOPICS.values():
                side = next(name for name, item in HAND_TOPICS.items() if item == topic)
                joints = decoded.get("joint_positions_m") or []
                hands[side][index] = (joints, decoded.get("validity"))
            elif topic == "/tf":
                poses = {}
                for transform in decoded["transforms"]:
                    poses[transform["child_frame_id"]] = (
                        transform["parent_frame_id"],
                        pose_matrix(vec3(transform["translation"]), quat_xyzw(transform["rotation"])))
                head[index] = poses
                stereo[index] = poses.get("cam1")
    if meta is None or set(cameras) != set(CAMERAS):
        raise ValueError(f"Episode meta or camera calibration is missing: {path}")
    count = int(meta["num_frames"])
    if abs(float(meta["fps"]) - FPS) > 1e-6:
        raise ValueError(f"Expected 30 fps, got {meta.get('fps')}")
    if count < 2:
        raise ValueError("Episode has too few frames")
    imu_table_values = imu_table(imu)
    if imu_table_values is not None and not imu_extrinsics:
        raise ValueError(f"IMU samples are present but {IMU_CALIBRATION_TOPIC} is missing")
    if not imu_extrinsics:
        imu_extrinsic = None
    else:
        imu_extrinsic = imu_extrinsics[0]
        for item in imu_extrinsics[1:]:
            if not np.allclose(item["matrix"], imu_extrinsic["matrix"], atol=1e-8):
                raise ValueError("IMU to left-camera extrinsic changes within the episode")
    return meta, count, videos, hands, head, cameras, stereo, imu_table_values, imu_extrinsic


def assemble(meta, count, videos, hands, head, cameras, stereo):
    timestamps = np.arange(count, dtype=np.float64) / FPS
    raw_frames = {index: dict(poses) for index, poses in head.items()}
    cam_left, head_trajectory, head_extrinsic, missing_rig_frames = rig_pose_tables(raw_frames, count)
    points = {}
    invalid = {}
    held_pose_frames = 0
    last_pose = None
    for index in range(count):
        poses = head[index]
        if "cam0" in poses and "head" in poses and "cam1" in poses:
            last_pose = poses
        elif last_pose is None:
            raise ValueError(f"Frame {index} has no head or camera transform")
        else:
            head[index] = last_pose
            held_pose_frames += 1
    for side in HAND_POINTS:
        values = np.zeros((count, 21, 3), dtype=np.float64)
        missed = 0
        for index in range(count):
            if index not in videos["left"] or index not in videos["right"] or index not in head or index not in hands[side]:
                raise ValueError(f"Frame {index} is missing video, transform, or a hand message")
            joints, validity = hands[side][index]
            if validity == "VALIDITY_VALID":
                if len(joints) != 21:
                    raise ValueError(f"{side} hand frame {index} does not have 21 joints")
                parent, world_from_camera = head[index]["cam0"]
                if parent != "world":
                    raise ValueError("cam0 is not a child of world")
                values[index] = transform_points(np.array([vec3(joint) for joint in joints]), world_from_camera)
            elif validity == "VALIDITY_INVALID" and not joints:
                missed += 1
            else:
                raise ValueError(f"Unexpected {side} hand validity at frame {index}: {validity}")
        if not np.isfinite(values).all():
            raise ValueError(f"{side} hand points are not finite")
        visible = np.ones(count, dtype=bool)
        visible[np.all(values == 0, axis=(1, 2))] = False
        if np.any(values[visible, :, 2] <= 0):
            raise ValueError(f"{side} hand points must stay in front of the left camera")
        points[side] = values.astype(np.float32)
        invalid[side] = missed
    pose = np.zeros((count, 7), dtype=np.float64)
    origin = None
    extrinsics = None
    for index in range(count):
        parent, world_from_head = head[index]["head"]
        if parent != "world":
            raise ValueError("head is not a child of world")
        cam_parent, cam1 = head[index]["cam1"]
        if cam_parent != "cam0":
            raise ValueError("cam1 is not a child of cam0")
        if extrinsics is None:
            extrinsics = cam1
        elif not np.allclose(extrinsics, cam1, atol=1e-8):
            raise ValueError("cam0 to cam1 extrinsic changes within the episode")
        if origin is None:
            origin = world_from_head
        relative = np.linalg.inv(origin) @ world_from_head
        pose[index, :3] = relative[:3, 3]
        pose[index, 3:] = Rotation.from_matrix(relative[:3, :3]).as_quat()
    packets = {}
    for side in CAMERAS:
        packets[side] = [videos[side][index] for index in range(count)]
    labels = {item["key"]: item["value"] for item in meta.get("labels", [])}
    return dict(timestamps=timestamps, points=points, invalid=invalid, held_pose_frames=held_pose_frames,
                pose=pose.astype(np.float32), cam_left_pose=cam_left, head_trajectory=head_trajectory,
                head_extrinsic=head_extrinsic, missing_rig_frames=missing_rig_frames,
                packets=packets, cameras=cameras, extrinsics=extrinsics,
                labels=labels, meta=meta)


def source_calibration(decoded):
    matrix = np.array(decoded["K"], dtype=np.float64).reshape(3, 3)
    distortion = [float(value) for value in decoded["D"]]
    width, height = int(decoded["width"]), int(decoded["height"])
    if (decoded.get("distortion_model") != "kannala_brandt" or len(distortion) != 4
            or width < 2 or height < 2 or matrix[0, 0] <= 0 or matrix[1, 1] <= 0):
        raise ValueError(f"Expected Kannala-Brandt with four coefficients, got {decoded.get('distortion_model')}")
    return matrix, distortion, (width, height)


def centered_projection(params, focal, target=OUTPUT_SIZE):
    """Rectified P1/P2/Q with the principal point at the image center and one focal length."""
    width, height = int(target[0]), int(target[1])
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    baseline = params["P2"][0, 3] / params["P2"][0, 0]
    params = {key: np.asarray(value, dtype=np.float64).copy() for key, value in params.items()}
    for key, tx in (("P1", 0.0), ("P2", focal * baseline)):
        params[key] = np.array([[focal, 0.0, cx, tx], [0.0, focal, cy, 0.0], [0.0, 0.0, 1.0, 0.0]])
    params["Q"] = np.array([[1.0, 0.0, 0.0, -cx], [0.0, 1.0, 0.0, -cy],
                            [0.0, 0.0, 0.0, focal], [0.0, 0.0, -1.0 / baseline, 0.0]])
    return params


def maps_inside_source(maps, size, margin=2):
    width, height = size
    return all(bool(((map_x >= margin) & (map_x < width - margin)
                     & (map_y >= margin) & (map_y < height - margin)).all()) for map_x, map_y in maps)


def fit_centered_rectification(models, params, size, target=OUTPUT_SIZE, iterations=40):
    """Smallest focal length whose full ``target`` frame samples only source pixels in both views.

    OpenCV's fisheye ``balance=0`` estimate is unstable for these near-180-degree
    lenses: edge rays fold behind the camera and the principal point can land far
    outside the image, so only its rotations R1/R2 are kept.
    """
    width, height = int(target[0]), int(target[1])
    if width % 2 or height % 2 or width <= 0 or height <= 0:
        raise ValueError(f"Output size must be positive even numbers: {target}")

    def build(focal):
        fitted = centered_projection(params, focal, target)
        maps = [model.generate_stereo_remap(fitted[f"R{index}"], fitted[f"P{index}"], width, height)
                for index, model in enumerate(models, 1)]
        return fitted, maps

    low, high = 1.0, float(max(model.K[0, 0] for model in models))
    while not maps_inside_source(build(high)[1], size):
        low, high = high, high * 2.0
        if high > 1e5:
            raise ValueError(f"No focal length fits {width}x{height} inside the source views")
    for _ in range(iterations):
        middle = (low + high) / 2.0
        if maps_inside_source(build(middle)[1], size):
            high = middle
        else:
            low = middle
        if high - low < 0.01:
            break
    return build(high)


def rectify_geometry(cameras, extrinsics):
    """Undistort and stereo-rectify with the L1 equidistant path, balance 0."""
    models, size = [], None
    sources = {}
    for side in ("left", "right"):
        matrix, distortion, camera_size = source_calibration(cameras[side])
        if size is None:
            size = camera_size
        elif size != camera_size:
            raise ValueError("Stereo calibration resolutions differ")
        models.append(EquidistantCameraModel(
            matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2], *distortion))
        sources[side] = (matrix, distortion)
    # Foxglove cam0->cam1 maps a right-camera point into the left camera.
    # OpenCV expects the transform that maps a left-camera point into the right camera.
    left_to_right = np.linalg.inv(extrinsics)
    rotation = np.ascontiguousarray(left_to_right[:3, :3])
    translation = np.ascontiguousarray(left_to_right[:3, 3].reshape(3, 1))
    params = EquidistantCameraModel.stereo_rectify(
        models[0], models[1], size, rotation, translation, balance=0.0)
    if params["P1"][0, 0] <= 0 or params["P2"][0, 3] >= 0 or abs(params["P2"][1, 3]) > 1e-6:
        raise ValueError("Rectification is not positive-disparity horizontal stereo")
    params, maps = fit_centered_rectification(models, params, size, OUTPUT_SIZE)
    check_horizontal_fov(params["P1"][0, 0], OUTPUT_SIZE[0])
    return maps, params, OUTPUT_SIZE, (0, 0, *OUTPUT_SIZE), sources


def check_horizontal_fov(focal, width, limits=HORIZONTAL_FOV_DEG):
    fov = math.degrees(2.0 * math.atan(width / 2.0 / focal))
    if not limits[0] <= fov <= limits[1]:
        raise ValueError(
            f"Rectified horizontal FOV {fov:.1f} deg (focal {focal:.1f}) is outside "
            f"{limits[0]:g}-{limits[1]:g} deg; check the camera calibration")
    return fov


def check_vignette(peak, name, level=DARK_LEVEL, limit=DARK_FRACTION_MAX):
    """Reject output whose pixels stay black in every sampled frame."""
    fraction = float(np.mean(peak <= level))
    if fraction > limit:
        raise ValueError(
            f"{name}: {fraction:.2%} of pixels are black in every sampled frame "
            f"(limit {limit:.0%}); the output reaches outside the lens image circle")
    return fraction


def rectified_camera(params, side, source, size):
    matrix, distortion = source
    projection = params["P1"] if side == "left" else params["P2"]
    record = dict(
        model="pinhole", fx=float(projection[0, 0]), fy=float(projection[1, 1]),
        cx=float(projection[0, 2]), cy=float(projection[1, 2]),
        width=size[0], height=size[1], distortion_coeffs=[],
        source_model="kannala_brandt",
        source_fx=float(matrix[0, 0]), source_fy=float(matrix[1, 1]),
        source_cx=float(matrix[0, 2]), source_cy=float(matrix[1, 2]),
        source_distortion_coeffs=distortion, source_coefficient_order="k1,k2,k3,k4",
        rectification_rotation=params["R1" if side == "left" else "R2"].tolist())
    if side == "right":
        record["baseline_m"] = float(-params["P2"][0, 3] / params["P2"][0, 0])
    return record


def source_matrix(camera):
    return [[camera["source_fx"], 0.0, camera["source_cx"]],
            [0.0, camera["source_fy"], camera["source_cy"]],
            [0.0, 0.0, 1.0]]


def calibration_documents(dataset_name, dataset_dir, cameras, params, size, roi, frame_count, fps, head_pose,
                          left_to_right=None, imu_extrinsic=None):
    """L1/Jingdong calibration files. Head and IMU extrinsics are rigid poses."""
    head_pose = np.asarray(head_pose, dtype=np.float64).reshape(-1, 7)[0]
    projection = np.asarray(params["P2"], dtype=np.float64)
    baseline = float(-projection[0, 3] / projection[0, 0])
    intrinsics = {}
    videos = {}
    rectified = {}
    for side, key in CAMERAS.items():
        camera = cameras[side]
        intrinsics[side] = {name: float(camera[name]) for name in ("fx", "fy", "cx", "cy")}
        videos[side] = dict(
            path=str(Path(dataset_dir) / layout.DEFAULT_VIDEO_PATH.format(
                episode_chunk=0, episode_index=0, video_key=key)),
            fps=float(fps), width=int(size[0]), height=int(size[1]), frame_count=int(frame_count))
        rectified[f"head_{side}_rectified"] = dict(
            feature_key=key, camera_model="pinhole", distortion_model="none", distortion_coeffs=[],
            intrinsics=[intrinsics[side][name] for name in ("fx", "fy", "cx", "cy")],
            resolution=list(size))
    manifest = dict(
        dataset_name=dataset_name, sequence_name="episode_000000", reference_camera="left",
        videos=videos, intrinsics=intrinsics, extrinsics={"baseline_m": baseline},
        camera_features=dict(CAMERAS), stereo_pair=["head_left_rectified", "head_right_rectified"],
        frame_policy="source_order", synchronization_checked=False,
        source_episode=str(Path(dataset_dir) / "data/chunk-000/episode_000000"))
    geometry = dict(
        head_to_cam_left=dict(
            quaternion_order="xyzw", coordinate_frame="head", child_frame="cam_left",
            transform="p_head = T @ p_cam_left",
            source_feature="inv(world->head) @ (world->cam0)", translation_unit="m",
            **{name: float(value) for name, value in zip(POSE_NAMES, head_pose)}),
        raw_hand_points_frame="rectified left camera")
    head_to_cam_left = dict(geometry["head_to_cam_left"])
    head_to_cam_left["matrix"] = pose_to_matrix(head_pose).tolist()
    if imu_extrinsic is not None:
        geometry["imu_to_cam_left"] = {
            key: value for key, value in imu_extrinsic.items() if key != "matrix"}
        imu_to_cam = dict(imu_extrinsic)
    else:
        imu_to_cam = None
    rectify = dict(
        R1=np.asarray(params["R1"]).tolist(), R2=np.asarray(params["R2"]).tolist(),
        P1=np.asarray(params["P1"]).tolist(), P2=np.asarray(params["P2"]).tolist(),
        Q=np.asarray(params["Q"]).tolist(), balance=0.0, resolution=list(size),
        frame_policy="source_order",
        crop_roi=dict(zip(("x_min", "y_min", "x_max", "y_max"), roi)),
        cameras=rectified,
        source_cameras=dict(
            model="kannala_brandt", coefficient_order="k1,k2,k3,k4",
            K_left=source_matrix(cameras["left"]), D_left=list(cameras["left"]["source_distortion_coeffs"]),
            K_right=source_matrix(cameras["right"]), D_right=list(cameras["right"]["source_distortion_coeffs"])))
    if left_to_right is not None:
        rectify["left_to_right"] = np.asarray(left_to_right, dtype=np.float64).tolist()
    rectify["head_to_cam_left"] = head_to_cam_left
    if imu_to_cam is not None:
        rectify["imu_to_cam_left"] = imu_to_cam
    return manifest, geometry, rectify


def write_rectified_video(packets, maps, target, count, ffmpeg):
    height, width = maps[0].shape
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
               "-r", f"{FPS:.8f}", "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(target)]
    log = target.with_suffix(".encode.log")
    with log.open("wb") as errors:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
        try:
            frames, peak = 0, None
            for frame in iter_h264_frames(packets):
                image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                rectified = cv2.remap(image, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                process.stdin.write(rectified.tobytes())
                if frames % DARK_SAMPLE_EVERY == 0:
                    gray = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)[::4, ::4]
                    peak = gray if peak is None else np.maximum(peak, gray)
                frames += 1
                if frames == 1 or frames % 300 == 0:
                    print(f"[{target.parent.name}] {frames}", flush=True)
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError(f"Video encoder failed: {log.read_text(errors='replace')}")
            if frames != count:
                raise ValueError(f"Video frame count {frames} differs from data {count}")
        except BaseException:
            process.kill()
            process.wait()
            raise
    log.unlink(missing_ok=True)
    return peak


def convert(source, output, ffprobe="ffprobe", ffmpeg="ffmpeg"):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    meta, count, videos, hands, head, cameras, stereo, imu, imu_extrinsic = load_episode(source)
    recording = assemble(meta, count, videos, hands, head, cameras, stereo)
    maps, params, size, roi, sources = rectify_geometry(recording["cameras"], recording["extrinsics"])
    rotation = params["R1"]
    for side in HAND_POINTS:
        values = recording["points"][side].astype(np.float64)
        visible = ~np.all(np.isclose(values, 0), axis=(1, 2))
        values = np.einsum("ab,nkb->nka", rotation, values)
        if np.any(values[visible, :, 2] <= 0):
            raise ValueError(f"{side} hand points must stay in front of the rectified left camera")
        recording["points"][side] = values.astype(np.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
    try:
        data = stage / "data/chunk-000/episode_000000"
        data.mkdir(parents=True)
        timestamps = recording["timestamps"]
        features, stats = {}, {}
        for side, key in CAMERAS.items():
            target = stage / layout.DEFAULT_VIDEO_PATH.format(episode_chunk=0, episode_index=0, video_key=key)
            peak = write_rectified_video(
                recording["packets"][side], maps[{"left": 0, "right": 1}[side]], target, count, ffmpeg)
            check_vignette(peak, f"{side} rectified video")
            probed = video_description(target, ffprobe)
            if (probed["frames"] != count or probed["width"] != size[0] or probed["height"] != size[1]
                    or abs(probed["fps"] - FPS) > 1e-3):
                raise ValueError(f"{side} video does not match the rectified clock: {probed}")
            features[key] = dict(
                dtype="video", shape=[probed["height"], probed["width"], 3],
                names=["height", "width", "channel"], fps=FPS,
                info={"video.codec": probed["codec"], "video.pix_fmt": probed["pix_fmt"],
                      "undistorted": True, "rectified": True, "delivered_views": 2,
                      "camera_model": "pinhole", "distortion_model": "none"})
            pq.write_table(pa.table({"timestamp": pa.array(timestamps),
                                     "episode_index": pa.array(np.zeros(count, dtype=np.int64))}),
                           data / (key + ".parquet"))
        numeric = []
        for side in HAND_POINTS:
            numeric.append((HAND_POINTS[side], recording["points"][side].reshape(count, 63), POINT_NAMES, dict(
                coordinate_frame="rectified_left_camera", unit="meters",
                point_order=HAND_LANDMARK_NAMES, producer="gigaai",
                source_feature=HAND_TOPICS[side],
                image_feature=CAMERAS["left"],
                coordinate_policy="X_rectified = R1 @ X_left_camera",
                note="VALIDITY_INVALID keeps a zero placeholder")))
        numeric.append((MOTION_FEATURES["relative_head_pose"], recording["pose"], POSE_NAMES, dict(
            quaternion_order="xyzw", coordinate_frame="head_at_frame_0",
            source_feature="/tf world->head",
            alignment="episode origin only; the supplier world is not gravity aligned")))
        missing_rig = recording["missing_rig_frames"]
        numeric.append((CAM_LEFT_POSE, recording["cam_left_pose"], POSE_NAMES, dict(
            quaternion_order="xyzw", coordinate_frame="world", producer="gigaai",
            source_feature="/tf world->cam0", missing_frames=missing_rig,
            note="left camera pose in the supplier world; a missing frame is zeros")))
        numeric.append((MOTION_FEATURES["head_pose"], recording["head_trajectory"], POSE_NAMES, dict(
            quaternion_order="xyzw", coordinate_frame="world", producer="gigaai",
            source_feature="/tf world->head", missing_frames=missing_rig,
            note="head trajectory in the supplier world; a missing frame is zeros")))
        rgb_time = np.round(timestamps * 1e9).reshape(count, 1).astype(np.int64)
        numeric.append(("observation.source.rgb_timestamp_ns", rgb_time, ["timestamp_ns"], dict(
            source_feature="mcap log_time", unit="nanoseconds")))
        for key, values, names, extra in numeric:
            write_numeric(data / (key + ".parquet"), timestamps, values, names)
            features[key] = dict(dtype=str(values.dtype), shape=[len(names)], names=names, fps=FPS, **extra)
            stats[key] = stats_of(values, count)
        if imu is not None:
            imu_times, imu_values, imu_rate = imu
            write_numeric(data / (MOTION_FEATURES["imu"] + ".parquet"), imu_times, imu_values, IMU_NAMES)
            features[MOTION_FEATURES["imu"]] = imu_spec(imu_rate)
            stats[MOTION_FEATURES["imu"]] = stats_of(imu_values, len(imu_times))
        index = dict(timestamp=pa.array(timestamps), episode_index=pa.array(np.zeros(count, dtype=np.int64)),
                     frame_index=pa.array(np.arange(count)), index=pa.array(np.arange(count)),
                     task_index=pa.array(np.zeros(count, dtype=np.int64)))
        pq.write_table(pa.table(index), data / "master_index.parquet")
        converted = layout.create_empty_dataset_info(FPS, {**features, **layout.DEFAULT_FEATURES},
                                                     master_feature=CAMERAS["left"], robot_type="ego")
        converted.update(total_episodes=1, total_frames=count, total_tasks=1, total_videos=2,
                         splits={"train": "0:1"}, codebase_version="v2.1")
        write_json(stage / "meta/info.json", converted)
        (stage / "meta/episodes.jsonl").write_text(
            json.dumps(dict(episode_index=0, tasks=[""], length=count), ensure_ascii=False) + "\n", encoding="utf-8")
        (stage / "meta/tasks.jsonl").write_text(
            json.dumps(dict(task_index=0, task=""), ensure_ascii=False) + "\n", encoding="utf-8")
        (stage / "meta/episodes_stats.jsonl").write_text(
            json.dumps(dict(episode_index=0, stats=jsonable(stats)), allow_nan=False) + "\n", encoding="utf-8")
        stored = {side: rectified_camera(params, side, sources[side], size) for side in ("left", "right")}
        manifest, geometry, rectify = calibration_documents(
            output.name, output, stored, params, size, roi, count, FPS, recording["head_extrinsic"],
            left_to_right=np.linalg.inv(recording["extrinsics"]), imu_extrinsic=imu_extrinsic)
        write_json(stage / "calibrations/dataset_manifest.json", manifest)
        write_json(stage / "calibrations/source_geometry.json", geometry)
        write_json(stage / "calibrations/rectify_params.yaml", rectify)
        labels = recording["labels"]
        write_json(stage / "annotation/raw_episode_000000_structured.json", dict(
            schema_version="1.0", episode_dir=str(output / "data/chunk-000/episode_000000"),
            source=dict(file=str(source)),
            task_description=labels.get("task"), task_name=None, subtask=[],
            scene_classification=dict(category="unknown", area=labels.get("scene", "unknown"),
                                      original_description=labels.get("task")),
            annotation_provenance=dict(
                provider="gigaai", episode_id=meta.get("episode_id"),
                source_recording_id=meta.get("source_recording_id"),
                source_window=meta.get("source_window"),
                source_start_sec=meta.get("source_start_sec"),
                invalid_hand_frames=recording["invalid"],
                held_pose_frames=recording["held_pose_frames"],
                imu_samples=0 if imu is None else len(imu[0]),
                timeline="log_time is a 30 fps grid starting at zero; supplier world is not gravity aligned")))
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return dict(output=str(output), frames=count, invalid_hand_frames=recording["invalid"],
                held_pose_frames=recording["held_pose_frames"],
                imu_samples=0 if imu is None else len(imu[0]), features=len(features))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    source = args.source.expanduser().resolve()
    clips = [source] if source.is_file() else sorted(source.glob("*.mcap"))
    if not clips:
        raise SystemExit(f"No mcap files in {source}")
    failed = 0
    for clip in clips:
        output = args.output_dir.expanduser().resolve() / clip.stem
        try:
            print(json.dumps(convert(clip, output, args.ffprobe, args.ffmpeg), ensure_ascii=False), flush=True)
        except Exception as error:
            failed += 1
            print(f"Failed {clip.name}: {error}", file=sys.stderr, flush=True)
            if len(clips) == 1:
                raise
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
