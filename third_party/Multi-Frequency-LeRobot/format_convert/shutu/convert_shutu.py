"""Convert one Shutu clip into a HumanCoin dataset.

A clip is one id directory containing ``{id}_data.hdf5`` and ``{id}_video.mp4``.
The hdf5 schema is ``unified-hand`` version 3: one distorted head view, both
hands, and English action segments. Conversion removes that Brown-Conrady
distortion with ``alpha=0`` and the same optical axes, then re-encodes the
video. This is monocular undistortion, not stereo rectification. Only the
top-level dataset fps is reduced to an integer; the camera feature keeps the
measured rate, and the table timestamps stay on the source clock.

The delivered file is one view, so it is published as
``observation.images.head_left``. Hand points stay in the first camera frame
because the virtual camera is not rotated. The provider MANO block is not
written as ``observation.hand_*_mano``.

Example:
  python format_convert/shutu/convert_shutu.py \\
    --source "$HOME/data/shutu/--1m0t0rS5qYzqldK9QLOw" \\
    --output-dir "$HOME/data/shutu_humancoin/--1m0t0rS5qYzqldK9QLOw"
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
sys.path.insert(0, str(REPO))
from format_convert.field_naming import (
    HAND_LANDMARK_NAMES,
    MOTION_FEATURES,
    image_feature,
)
spec = importlib.util.spec_from_file_location("mf_layout", REPO / "src/mf_lerobot/utils.py")
layout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout)

CAMERA = image_feature("head_left")
HAND_POINTS = {
    "left": "observation.raw_hand_left_points",
    "right": "observation.raw_hand_right_points",
}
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


def integer_fps(value):
    """Drop the fractional part of a measured rate such as 30.0124."""
    fps = float(value)
    if not math.isfinite(fps) or fps < 1:
        raise ValueError(f"Invalid fps: {value}")
    return int(fps)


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


def undistort_geometry(matrix, distortion, size):
    """Monocular Brown-Conrady removal. The optical axes stay put."""
    matrix = np.asarray(matrix, dtype=np.float64)
    distortion = np.asarray(distortion, dtype=np.float64).reshape(-1)
    width, height = size
    if (matrix.shape != (3, 3) or distortion.shape != (5,) or width < 2 or height < 2
            or width % 2 or height % 2 or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
            or not (0 < matrix[0, 2] < width) or not (0 < matrix[1, 2] < height)
            or not np.isfinite(matrix).all() or not np.isfinite(distortion).all()):
        raise ValueError("Invalid Brown-Conrady calibration for undistortion")
    new_matrix, roi = cv2.getOptimalNewCameraMatrix(matrix, distortion, size, 0, size)
    x, y, roi_width, roi_height = roi
    if x != 0 or y != 0 or roi_width < width - 2 or roi_height < height - 2:
        raise ValueError(f"Undistortion would leave a large invalid border: {roi}")
    maps = cv2.initUndistortRectifyMap(
        matrix, distortion, np.eye(3), new_matrix, size, cv2.CV_32FC1)
    return new_matrix, maps


def write_undistorted_video(source, target, maps, size, count, fps, ffmpeg):
    width, height = size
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
                    if frame.shape[1] != width or frame.shape[0] != height:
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
    if not np.all(valid == 1) or observed.shape != (count, 2) or not np.all(observed == 1):
        raise ValueError("Camera or hand observations contain invalid frames")
    if poses.shape != (count, 4, 4) or joints_cam.shape != (count, 2, 21, 3):
        raise ValueError("Unexpected pose or hand-point shape")
    if not np.allclose(intrinsics, intrinsics[0]) or not np.allclose(distortion, distortion[0]):
        raise ValueError("Intrinsics or distortion change within the clip")
    if distortion_model != "opencv_brown_conrady" or coefficient_order != "k1,k2,p1,p2,k3":
        raise ValueError(f"Unexpected distortion model: {distortion_model} {coefficient_order}")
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
    to_origin = np.einsum("ab,tbc->tac", poses[0], np.linalg.inv(poses))
    homogeneous = np.concatenate([joints_cam, np.ones(joints_cam.shape[:-1] + (1,))], axis=-1)
    points = np.einsum("tab,thjb->thja", to_origin, homogeneous)[..., :3].astype(np.float32)
    measured_fps = (count - 1) / float(timestamps[-1] - timestamps[0])
    return dict(
        count=count, timestamps=timestamps, measured_fps=measured_fps, video=video_path,
        head=head.astype(np.float32), points=points, intrinsics=intrinsics[0],
        distortion=distortion[0].astype(np.float64), labels=labels, description=description.strip(),
        task_ids=task_ids(timestamps, starts, ends))


def task_ids(timestamps, starts, ends):
    assigned = np.full(len(timestamps), -1, dtype=np.int64)
    last = len(starts) - 1
    for index, (start, end) in enumerate(zip(starts, ends)):
        if not np.isfinite(start) or not np.isfinite(end) or end <= start:
            raise ValueError("Action time range is invalid")
        upper = np.nextafter(float(end), math.inf) if index == last else float(end)
        hits = (timestamps >= float(start)) & (timestamps < upper)
        if np.any(assigned[hits] >= 0):
            raise ValueError("Action time ranges overlap")
        assigned[hits] = index
    if np.any(assigned < 0):
        raise ValueError("Some frames fall outside the action time ranges")
    return assigned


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
        source_probe = video_description(recording["video"], ffprobe)
        if source_probe["frames"] != count:
            raise ValueError(f"Video has {source_probe['frames']} frames, data has {count}")
        size = (source_probe["width"], source_probe["height"])
        new_matrix, maps = undistort_geometry(recording["intrinsics"], recording["distortion"], size)
        write_undistorted_video(recording["video"], target, maps, size, count, measured_fps, ffmpeg)
        probed = video_description(target, ffprobe)
        if (probed["frames"] != count or probed["width"] != size[0] or probed["height"] != size[1]
                or abs(probed["fps"] - measured_fps) / measured_fps > 1e-4):
            raise ValueError(f"Undistorted video clock or shape does not match the source: {probed}")
        camera_fps = float(probed["fps"])
        require_video_clock(target, ffprobe, count, camera_fps)
        feature = dict(
            dtype="video", shape=[probed["height"], probed["width"], 3], names=["height", "width", "channel"],
            fps=camera_fps, info={"video.codec": probed["codec"], "video.pix_fmt": probed["pix_fmt"],
                                  "undistorted": True, "rectified": False, "delivered_views": 1,
                                  "camera_model": "pinhole", "distortion_model": "none"})
        pq.write_table(pa.table({"timestamp": pa.array(timestamps),
                                 "episode_index": pa.array(np.zeros(count, dtype=np.int64))}),
                       data / (CAMERA + ".parquet"))
        features = {CAMERA: feature}
        stats = {}
        numeric = []
        for side, index in (("left", 0), ("right", 1)):
            values = recording["points"][:, index].reshape(count, 63)
            numeric.append((HAND_POINTS[side], values, POINT_NAMES, dict(
                coordinate_frame="original_camera_at_frame_0", unit="meters",
                point_order=HAND_LANDMARK_NAMES, producer="shutu",
                source_feature=f"hands.joints_cam_m[{side}]")))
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
        task_index = recording["task_ids"]
        index = dict(timestamp=pa.array(timestamps), episode_index=pa.array(np.zeros(count, dtype=np.int64)),
                     frame_index=pa.array(np.arange(count)), index=pa.array(np.arange(count)),
                     task_index=pa.array(task_index))
        pq.write_table(pa.table(index), data / "master_index.parquet")
        converted = layout.create_empty_dataset_info(
            integer_fps(measured_fps), {**features, **layout.DEFAULT_FEATURES},
            master_feature=CAMERA, robot_type="ego")
        converted.update(total_episodes=1, total_frames=count, total_tasks=len(recording["labels"]),
                         total_videos=1, splits={"train": "0:1"}, codebase_version="v2.1")
        write_json(stage / "meta/info.json", converted)
        episode = dict(episode_index=0, tasks=recording["labels"], length=count)
        (stage / "meta/episodes.jsonl").write_text(json.dumps(episode, ensure_ascii=False) + "\n", encoding="utf-8")
        (stage / "meta/tasks.jsonl").write_text("".join(
            json.dumps(dict(task_index=index, task=label), ensure_ascii=False) + "\n"
            for index, label in enumerate(recording["labels"])), encoding="utf-8")
        (stage / "meta/episodes_stats.jsonl").write_text(
            json.dumps(dict(episode_index=0, stats=jsonable(stats)), allow_nan=False) + "\n", encoding="utf-8")
        segments = task_segments(task_index, timestamps, recording["labels"], measured_fps)
        source_matrix = recording["intrinsics"]
        camera = dict(
            model="pinhole", fx=float(new_matrix[0, 0]), fy=float(new_matrix[1, 1]),
            cx=float(new_matrix[0, 2]), cy=float(new_matrix[1, 2]),
            width=probed["width"], height=probed["height"], distortion_coeffs=[],
            source_model="opencv_brown_conrady",
            source_fx=float(source_matrix[0, 0]), source_fy=float(source_matrix[1, 1]),
            source_cx=float(source_matrix[0, 2]), source_cy=float(source_matrix[1, 2]),
            source_distortion_coeffs=recording["distortion"].tolist(),
            source_coefficient_order="k1,k2,p1,p2,k3")
        cameras = dict(
            intrinsics_provenance=("monocular OpenCV Brown-Conrady undistortion, alpha=0, R=I; "
                                   "not stereo rectification"),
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
                timeline=("frames.timestamps_s remain the capture times; the undistorted video is "
                          "re-encoded on that measured rate"))))
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return dict(output=str(output), frames=count, tasks=len(recording["labels"]), features=len(features))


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
        output = args.output_dir if relative is None else args.output_dir / relative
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
