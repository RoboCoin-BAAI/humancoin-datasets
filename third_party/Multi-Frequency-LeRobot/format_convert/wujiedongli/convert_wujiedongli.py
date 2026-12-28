"""Export each Wujiedongli episode as a compact HumanCOIN v2.1 dataset."""

import argparse
from contextlib import ExitStack
import errno
from functools import lru_cache
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

import av
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parents[1]))
from format_convert.field_naming import HAND_LANDMARK_NAMES, MOTION_FEATURES
from humancoin_datasets.common.rgb_video import RGB_ARGS

layout_spec = importlib.util.spec_from_file_location("wujiedongli_layout", ROOT / "src/mf_lerobot/utils.py")
layout = importlib.util.module_from_spec(layout_spec)
layout_spec.loader.exec_module(layout)

SOURCE_LEFT = "observation.images.left_rgb"
SOURCE_RIGHT = "observation.images.right_rgb"
LEFT = "observation.images.head_left_rectified"
RIGHT = "observation.images.head_right_rectified"
SOURCE_RGB = {LEFT: SOURCE_LEFT, RIGHT: SOURCE_RIGHT}
SOURCE_DEPTH = "observation.depth.left"
DEPTH = "observation.images.depth_head_left_rectified"
RGB_ENCODING_SPEC = {
    "codec": "h264",
    "encoder": "libx264",
    "crf": 18,
    "gop": 30,
    "b_frames": 0,
    "preset": "fast",
    "pix_fmt": "yuv420p",
}
RGB_INFO_METADATA = {
    "video.codec": RGB_ENCODING_SPEC["codec"],
    "video.pix_fmt": RGB_ENCODING_SPEC["pix_fmt"],
    "video.encoder": RGB_ENCODING_SPEC["encoder"],
    "video.crf": RGB_ENCODING_SPEC["crf"],
    "video.gop": RGB_ENCODING_SPEC["gop"],
    "video.b_frames": RGB_ENCODING_SPEC["b_frames"],
    "video.preset": RGB_ENCODING_SPEC["preset"],
}
DEFAULT_ENCODE_THREADS = 4
CAMERA_CLOCKS = {LEFT: "left_rgb_timestamp", RIGHT: "right_rgb_timestamp", DEPTH: "depth_timestamp"}
IMU = MOTION_FEATURES["imu"]
POSE = "observation.head_left_camera_pose"
MOTIONS = {
    POSE: "head_pose",
    **{f"observation.raw_hand_{side}_points": f"observation.hand_keypoints_3d_camera.{side}"
       for side in ("left", "right")},
}
IMU_COLUMNS = {f"{short}{axis}": f"{sensor}_{axis}_{unit}"
               for short, sensor, unit in (("a", "accel", "mps2"), ("g", "gyro", "radps")) for axis in "xyz"}
CAMCHAIN_PATH = "calibrations/camera-camchain.yaml"
IMUCAM_PATH = "calibrations/camera_imu-camchain-imucam.yaml"
SOURCE_CALIBRATION_PATH = "calibrations/source_camera_calibration.json"
DATASET_MANIFEST = "calibrations/dataset_manifest.json"
OUTPUT_EPISODE = dict(episode_chunk=0, episode_index=0)
NVIDIA_SCRIPT = Path(__file__).with_name("nvidia") / "convert_v3_to_v2.py"
NVIDIA_DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
NVIDIA_VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
CALIBRATION_COLUMNS = (
    "left_intrinsics", "right_intrinsics", "left_distortion", "right_distortion",
    "left_extrinsics_w2c", "right_extrinsics_w2c", "right_extrinsics_left2right", "stereo_baseline_m",
    "depth_intrinsics", "depth_extrinsics_w2c", "depth_scale",
)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def source_file(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing or unsafe source file: {relative}")
    return path


def stage_input(source, target):
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        target.hardlink_to(source)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copy2(source, target)


def run_nvidia_conversion(source, workspace, info, episodes, tasks, *, subset=False):
    # NVIDIA replaces the local dataset directory in place. Only give it paths in this workspace.
    staged = workspace / "dataset"
    meta = staged / "meta"
    meta.mkdir(parents=True)
    staged_info = json.loads(json.dumps(info))
    imu_feature = staged_info["features"].get(IMU)
    if imu_feature is not None:
        imu_feature.setdefault("shape", [len(IMU_COLUMNS)])
    if subset:
        staged_info.update(total_episodes=len(episodes), total_frames=sum(row["length"] for row in episodes))
        episode_index = meta / "episodes/chunk-000/file-000.parquet"
        episode_index.parent.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(episodes), episode_index)
    else:
        for path in (source / "meta/episodes").glob("chunk-*/file-*.parquet"):
            relative = path.relative_to(source)
            stage_input(source_file(source, relative), staged / relative)
    (meta / "info.json").write_text(json.dumps(staged_info), encoding="utf-8")
    task_path = "meta/tasks.parquet"
    if (source / task_path).is_file():
        stage_input(source_file(source, task_path), staged / task_path)
    else:
        pq.write_table(pa.table({"task_index": list(tasks), "task": list(tasks.values())}), staged / task_path)

    for episode in episodes:
        indices = dict(chunk_index=episode["data/chunk_index"], file_index=episode["data/file_index"])
        data = source_file(source, info["data_path"].format(**indices))
        target = staged / NVIDIA_DATA_PATH.format(**indices)
        if subset:
            target.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pq.read_table(data, filters=[("episode_index", "=", episode["episode_index"])]), target)
        else:
            stage_input(data, target)
        for key in SOURCE_RGB.values():
            prefix = f"videos/{key}"
            indices = dict(video_key=key, chunk_index=episode[f"{prefix}/chunk_index"],
                           file_index=episode[f"{prefix}/file_index"])
            stage_input(source_file(source, info["video_path"].format(**indices)),
                        staged / NVIDIA_VIDEO_PATH.format(**indices))

    environment_python = NVIDIA_SCRIPT.parent / ".venv/bin/python"
    python = os.environ.get("WUJIEDONGLI_NVIDIA_PYTHON") or (
        str(environment_python) if environment_python.is_file() else sys.executable
    )
    command = [python, str(NVIDIA_SCRIPT), "--repo-id", staged.name, "--root", str(workspace)]
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"NVIDIA v3.0 to v2.1 conversion failed with {python} (exit {error.returncode})") from error

    converted = json.loads((staged / "meta/info.json").read_text(encoding="utf-8"))
    if (converted["codebase_version"] != "v2.1" or converted["total_episodes"] != len(episodes)
            or converted["total_frames"] != staged_info["total_frames"]):
        raise ValueError("NVIDIA output version or dataset counts disagree with the source")
    return staged, converted


def clock(table, key):
    seconds = table[key].to_numpy()
    if not np.isfinite(seconds).all() or np.any(np.diff(seconds) <= 0):
        raise ValueError(f"Invalid source clock: {key}")
    return seconds


def write_motion(directory, key, common, column, names):
    values = column.combine_chunks()
    if pc.any(pc.not_equal(pc.list_value_length(values), len(names))).as_py():
        raise ValueError(f"Unexpected vector width for {key}")
    fields = {name: pc.list_element(values, i) for i, name in enumerate(names)}
    pq.write_table(pa.table({**common, **fields}), directory / f"{key}.parquet")


def summary(values):
    stats = {key: np.atleast_1d(calc(values, axis=0)).tolist() for key, calc in
             (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std))}
    return dict(stats, count=[len(values)])


def write_imu(source, directory, episode):
    path = source_file(source, episode["sensors/observation.imu/path"])
    raw_names = ("timestamp", *IMU_COLUMNS.values())
    schema = {name: pa.float64() for name in raw_names}
    schema["episode_index"] = pa.int64()
    stream = pacsv.read_csv(path, convert_options=pacsv.ConvertOptions(
        include_columns=list(schema), column_types=schema))
    if (not len(stream) or np.any(stream["episode_index"].to_numpy() != episode["episode_index"])
            or len(stream) != episode["sensors/observation.imu/to_index"] - episode["sensors/observation.imu/from_index"]):
        raise ValueError(f"Unexpected IMU rows: {path}")
    clock(stream, "timestamp")
    axes = {key: stream[column] for key, column in IMU_COLUMNS.items()}
    values = np.column_stack([axes[key].to_numpy() for key in axes])
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite IMU measurements: {path}")
    pq.write_table(pa.table({"timestamp": stream["timestamp"],
                             "episode_index": np.zeros(len(stream), dtype=np.int64), **axes}),
                   directory / f"{IMU}.parquet")
    return summary(values)


def write_calibration(stage, info, table, ep):
    source_calibration = info["source_episode_metadata"][str(ep)]["camera_calibration"]
    source = source_calibration["ego_std"]["common_calibration"]
    camera_fields = ("camera_model", "distortion_model", "intrinsics", "distortion_coeffs", "resolution",
                     "T_cn_cnm1", "cam_overlaps", "rostopic")
    imu_fields = ("T_cam_imu", "timeshift_cam_imu")
    fixed = {}
    for key in CALIBRATION_COLUMNS:
        values = np.asarray(table[key].to_pylist(), dtype=np.float64)
        if not np.isfinite(values).all() or not np.all(values == values[0]):
            raise ValueError(f"Calibration field {key} is invalid or changes within episode {ep}")
        fixed[key] = values[0].tolist()
    camchain = {
        cam: {**{name: source[cam][name] for name in camera_fields if name in source[cam]}, "video_feature": feature}
        for cam, feature in (("cam0", LEFT), ("cam1", RIGHT))
    }
    stereo = np.asarray(fixed["right_extrinsics_left2right"]).reshape(4, 4)
    camchain["cam1"].setdefault("T_cn_cnm1", stereo.tolist())
    path = stage / CAMCHAIN_PATH
    path.parent.mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump(camchain, sort_keys=False), encoding="utf-8")
    if all("T_cam_imu" in source[cam] for cam in camchain):
        imucam = {}
        transforms = []
        for cam, camera in camchain.items():
            imu = {name: source[cam][name] for name in imu_fields if name in source[cam]}
            transform = np.asarray(imu["T_cam_imu"], dtype=float)
            if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                    or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-6)):
                raise ValueError(f"Invalid {cam}.T_cam_imu for episode {ep}")
            rotation = transform[:3, :3]
            if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
                    or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6)):
                raise ValueError(f"Invalid {cam}.T_cam_imu rotation for episode {ep}")
            offset = imu.get("timeshift_cam_imu")
            if "timeshift_cam_imu" in imu and (type(offset) not in (int, float) or not np.isfinite(offset)):
                raise ValueError(f"Invalid {cam}.timeshift_cam_imu for episode {ep}")
            transforms.append(transform)
            imucam[cam] = {**camera, **imu}
        left_imu, right_imu = transforms
        if (not np.allclose(camchain["cam1"]["T_cn_cnm1"], stereo, atol=1e-6)
                or not np.allclose(stereo @ left_imu, right_imu, atol=1e-6)):
            raise ValueError(f"Stereo and IMU extrinsics disagree for episode {ep}")
        (stage / IMUCAM_PATH).write_text(yaml.safe_dump(imucam, sort_keys=False), encoding="utf-8")
    (stage / SOURCE_CALIBRATION_PATH).write_text(
        json.dumps(source_calibration, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return fixed


def write_dataset_manifest(stage, info, source_task, calibration):
    camera_features = {"left": LEFT, "right": RIGHT, "depth": DEPTH}
    videos, intrinsics = {}, {}
    for side, feature in camera_features.items():
        spec = info["features"][feature]
        height, width, _ = spec["shape"]
        videos[side] = dict(path=info["video_path"].format(**OUTPUT_EPISODE, video_key=feature),
                            timestamp_path=info["data_path"].format(**OUTPUT_EPISODE, feature_key=feature),
                            fps=spec["fps"], width=width, height=height, frame_count=info["total_frames"])
        matrix = np.asarray(calibration[f"{side}_intrinsics"]).reshape(3, 3)
        intrinsics[side] = dict(fx=float(matrix[0, 0]), fy=float(matrix[1, 1]),
                                cx=float(matrix[0, 2]), cy=float(matrix[1, 2]), matrix=matrix.tolist())
    for side in ("left", "right"):
        intrinsics[side]["distortion_coeffs"] = calibration[f"{side}_distortion"]
    extrinsics = dict(
        baseline_m=calibration["stereo_baseline_m"],
        left_to_right=np.asarray(calibration["right_extrinsics_left2right"]).reshape(4, 4).tolist(),
        world_to_camera={side: np.asarray(calibration[f"{side}_extrinsics_w2c"]).reshape(4, 4).tolist()
                         for side in camera_features},
    )
    episode = Path(info["index_path"].format(**OUTPUT_EPISODE)).parent
    manifest = dict(dataset_name=source_task, sequence_name=episode.name, reference_camera="left",
                    videos=videos, intrinsics=intrinsics, extrinsics=extrinsics, depth_scale=calibration["depth_scale"],
                    camera_features=camera_features, stereo_pair=[LEFT.rsplit(".", 1)[-1], RIGHT.rsplit(".", 1)[-1]],
                    source_episode=episode.as_posix(),
                    frame_policy="source_order", synchronization_checked=False, rectified=False, path_base="session",
                    calibration_source=dict(camera_chain=CAMCHAIN_PATH, source_camera_calibration=SOURCE_CALIBRATION_PATH,
                                            translation_unit="m"))
    if (stage / IMUCAM_PATH).is_file():
        manifest["calibration_source"]["camera_imu_chain"] = IMUCAM_PATH
    (stage / DATASET_MANIFEST).write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def feature_specs(info):
    source = info["features"]
    features = dict(layout.DEFAULT_FEATURES)
    features[IMU] = dict(dtype="float64", shape=[6], names=list(IMU_COLUMNS),
                         units=["m/s^2"] * 3 + ["rad/s"] * 3,
                         timestamp_reference="source_imu_clock", alignment_to_master="unverified")
    pose = info["head_pose"]
    features[POSE] = dict(dtype="float32", shape=[7], names=["x", "y", "z", "qx", "qy", "qz", "qw"],
                          reference_frame=pose["reference_frame"].replace(SOURCE_LEFT, LEFT),
                          **{key: pose[key] for key in ("pose_convention", "translation_unit", "quaternion_order")})
    expected_joints = [re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name).lower() for name in HAND_LANDMARK_NAMES]
    if info["hand_keypoints"]["joint_names"] != expected_joints:
        raise ValueError("Unexpected Wujiedongli hand joint order")
    for key in sorted(MOTIONS.keys() - {POSE}):
        features[key] = dict(dtype="float32", shape=[63],
                             names=[f"{joint}_{axis}" for joint in HAND_LANDMARK_NAMES for axis in "xyz"],
                             coordinate_frame="left_rgb_optical", unit="m")
    for key, source_key in SOURCE_RGB.items():
        spec = source[source_key]
        rgb_info = {**spec["info"], **RGB_INFO_METADATA}
        features[key] = dict(spec, info=rgb_info, fps=spec["info"]["video.fps"], chunks_size=info["chunks_size"])
    depth = info["depth"]
    rgb_outputs = {source_key: key for key, source_key in SOURCE_RGB.items()}
    aligned_to = rgb_outputs.get(depth["aligned_to"], depth["aligned_to"])
    height, width, _ = features[LEFT]["shape"]
    depth_info = {**source.get(SOURCE_DEPTH, {}).get("info", {}),
                  "video.fps": info["fps"], "video.codec": depth["codec"], "video.pix_fmt": depth["pix_fmt"],
                  "video.height": height, "video.width": width, "video.channels": 3, "has_audio": False,
                  "video.is_depth_map": True, "depth.aligned_to": aligned_to,
                  "depth.encoding": depth["encoding"], "depth.scale": depth["depth_scale"],
                  "depth.invalid_value": depth["invalid_value"], "depth.unit": depth["unit"]}
    features[DEPTH] = dict(dtype="video", shape=[height, width, 3], names=["height", "width", "channels"],
                           fps=info["fps"], chunks_size=info["chunks_size"], info=depth_info)
    return features


@lru_cache(maxsize=8)
def _passthrough_args(ffmpeg):
    result = subprocess.run([ffmpeg, "-hide_banner", "-h", "long"], capture_output=True, text=True, check=False)
    help_text = (result.stdout or "") + "\n" + (result.stderr or "")
    if "-fps_mode" in help_text:
        return ("-fps_mode", "passthrough")
    return ("-vsync", "0")


def rgb_info_matches_spec(info):
    features = info.get("features") if isinstance(info, dict) else None
    if not isinstance(features, dict):
        return False
    for key in SOURCE_RGB:
        feature = features.get(key)
        feature_info = feature.get("info") if isinstance(feature, dict) else None
        if not isinstance(feature_info, dict):
            return False
        for field, expected in RGB_INFO_METADATA.items():
            if feature_info.get(field) != expected:
                return False
    return True


def video_matches_rgb_spec(path, *, width=None, height=None, count=None, fps=None, check_decode=False):
    path = Path(path)
    if not path.is_file():
        return False
    try:
        with av.open(str(path)) as container:
            if len(container.streams.video) != 1:
                return False
            stream = container.streams.video[0]
            codec_ctx = stream.codec_context
            if (codec_ctx.name != RGB_ENCODING_SPEC["codec"]
                    or codec_ctx.pix_fmt != RGB_ENCODING_SPEC["pix_fmt"]
                    or codec_ctx.has_b_frames != RGB_ENCODING_SPEC["b_frames"]
                    or stream.start_time not in (0, None)):
                return False
            if width is not None and stream.width != width:
                return False
            if height is not None and stream.height != height:
                return False
            if count is not None and stream.frames and stream.frames != count:
                return False
            if fps is not None and not np.isclose(float(stream.average_rate or 0), fps):
                return False

            packet_count = 0
            prev_dts = None
            keyframes = []
            for packet in container.demux(stream):
                if packet.dts is None:
                    continue
                if packet.pts is None or packet.pts != packet.dts:
                    return False
                if prev_dts is not None and packet.dts <= prev_dts:
                    return False
                if packet.is_keyframe:
                    keyframes.append(packet_count)
                prev_dts = packet.dts
                packet_count += 1

            if packet_count == 0 or (count is not None and packet_count != count):
                return False
            if not keyframes or keyframes[0] != 0:
                return False
            max_gop = RGB_ENCODING_SPEC["gop"]
            for prev_kf, next_kf in zip(keyframes, keyframes[1:]):
                if next_kf - prev_kf > max_gop:
                    return False
            if packet_count - keyframes[-1] > max_gop:
                return False

            if check_decode:
                expected_w, expected_h = stream.width, stream.height
                targets = sorted({0, packet_count // 2, packet_count - 1})
                time_base = stream.time_base
                avg_rate = float(stream.average_rate or fps or 30.0)
                for idx in targets:
                    if idx == 0:
                        container.seek(0)
                    else:
                        ts = int(round((idx / avg_rate) / float(time_base)))
                        container.seek(max(0, ts), stream=stream, backward=True, any_frame=False)
                    decoded = None
                    for frame in container.decode(stream):
                        decoded = frame
                        break
                    if decoded is None:
                        return False
                    arr = decoded.to_ndarray(format="rgb24")
                    if arr.shape != (expected_h, expected_w, 3):
                        return False
    except Exception:
        return False
    return True


def encode_rgb_video(source, target, info, count, *, ffmpeg=None, encode_threads=DEFAULT_ENCODE_THREADS):
    height, width, _ = info["shape"]
    fps = info["fps"]
    source, target = Path(source), Path(target)
    with av.open(str(source)) as video:
        stream, = video.streams.video
        if ((stream.width, stream.height, stream.frames) != (width, height, count)
                or not np.isclose(float(stream.average_rate or 0), fps)
                or stream.start_time not in (0, None)):
            raise ValueError(f"Unexpected video dimensions, frame count or timing: {source}")
    executable = shutil.which(ffmpeg) if ffmpeg is not None else shutil.which("ffmpeg")
    if not executable:
        raise RuntimeError(f"FFmpeg executable not found for RGB video encoding: {ffmpeg or 'ffmpeg'}")
    if encode_threads < 1:
        raise ValueError(f"Invalid encode_threads: {encode_threads}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.{uuid4().hex}.tmp.mp4")
    try:
        subprocess.run([
            executable, "-nostdin", "-v", "error", "-xerror", "-y",
            "-threads", "2", "-i", str(source), "-map", "0:v:0",
            *_passthrough_args(executable),
            "-an", "-threads", str(encode_threads), *RGB_ARGS,
            str(temp),
        ], check=True)
        if not video_matches_rgb_spec(temp, width=width, height=height, count=count, fps=fps, check_decode=True):
            raise ValueError(f"Encoded RGB video failed spec verification: {source}")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def copy_video(source, target, info, count, *, ffmpeg=None):
    height, width, _ = info["shape"]
    fps = info["fps"]
    with av.open(str(source)) as video:
        stream, = video.streams.video
        if ((stream.width, stream.height, stream.frames) != (width, height, count)
                or not np.isclose(float(stream.average_rate or 0), fps)
                or stream.start_time not in (0, None)):
            raise ValueError(f"Unexpected video dimensions, frame count or timing: {source}")
    if ffmpeg is not None:
        subprocess.run([
            ffmpeg, "-nostdin", "-v", "error", "-xerror", "-threads", "1", "-i", str(source),
            "-map", "0:v:0", "-frames:v", "1", "-f", "null", "-",
        ], check=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def convert_episode(source, stage, info, episode, stats, features, task_names, start_index, *,
                    table, codebase_version, ffmpeg, encode_threads=DEFAULT_ENCODE_THREADS):
    ep, count = episode["episode_index"], episode["length"]
    if (count < 1 or len(table) != count or np.any(table["episode_index"].to_numpy() != ep)
            or not np.array_equal(table["frame_index"].to_numpy(), np.arange(count))
            or not np.array_equal(table["index"].to_numpy(), np.arange(start_index, start_index + count))):
        raise ValueError(f"NVIDIA frame index disagrees with source episode {ep}")
    times = clock(table, CAMERA_CLOCKS[LEFT])
    index = stage / layout.DEFAULT_INDEX_PATH.format(**OUTPUT_EPISODE)
    index.parent.mkdir(parents=True)
    source_tasks = table["task_index"].to_numpy()
    indices = np.unique(source_tasks)
    tasks = [task_names[task] for task in indices]
    master = pa.table(dict(timestamp=times, frame_index=table["frame_index"],
                          episode_index=np.zeros(count, dtype=np.int64), index=np.arange(count, dtype=np.int64),
                          task_index=np.searchsorted(indices, source_tasks).astype(np.int64)))
    pq.write_table(master, index)
    common = {key: master[key] for key in ("timestamp", "episode_index")}
    for key, column in MOTIONS.items():
        write_motion(index.parent, key, common, table[column], features[key]["names"])
    for key, clock_key in CAMERA_CLOCKS.items():
        if key == DEPTH:
            relative = episode[f"depths/{SOURCE_DEPTH}/path"]
        else:
            source_key = SOURCE_RGB[key]
            prefix = f"videos/{source_key}"
            if not np.isclose(episode[f"{prefix}/from_timestamp"], 0, atol=1e-6):
                raise ValueError(f"Expected an independent video per episode, got {prefix} for episode {ep}")
            relative = info["video_path"].format(video_key=source_key, chunk_index=episode[f"{prefix}/chunk_index"],
                                                  file_index=episode[f"{prefix}/file_index"])
        video = layout.DEFAULT_VIDEO_PATH.format(**OUTPUT_EPISODE, video_key=key)
        if key == DEPTH:
            copy_video(source_file(source, relative), stage / video, features[key], count, ffmpeg=ffmpeg)
        else:
            encode_rgb_video(source_file(source, relative), stage / video, features[key], count,
                             ffmpeg=ffmpeg, encode_threads=encode_threads)
        pq.write_table(pa.table({**common, "timestamp": clock(table, clock_key)}),
                       index.parent / f"{key}.parquet")
    calibration = write_calibration(stage, info, table, ep)
    retained_stats = {key: stats[col] for key, col in MOTIONS.items() if col in stats}
    retained_stats[IMU] = write_imu(source, index.parent, episode)
    retained_stats["timestamp"] = summary(times)
    meta = stage / "meta"
    meta.mkdir()
    write_jsonl(meta / "episodes.jsonl", [dict(episode_index=0, length=count, tasks=tasks)])
    write_jsonl(meta / "tasks.jsonl", [dict(task_index=i, task=name) for i, name in enumerate(tasks)])
    write_jsonl(meta / "episodes_stats.jsonl", [dict(episode_index=0, stats=retained_stats)])
    result = layout.create_empty_dataset_info(info["fps"], features, master_feature=LEFT, robot_type="ego")
    result.update(codebase_version=codebase_version, total_episodes=1, total_frames=count, total_tasks=len(tasks),
                  chunks_size=info["chunks_size"], total_videos=len(CAMERA_CLOCKS), splits={"train": "0:1"})
    layout.write_info(result, stage)
    write_dataset_manifest(stage, result, source.name, calibration)


def read_task_metadata(source):
    info = json.loads((source / "meta/info.json").read_text(encoding="utf-8"))
    if info["codebase_version"] != "v3.0" or not np.isfinite(info["fps"]) or info["fps"] <= 0:
        raise ValueError("Expected a Wujiedongli v3.0 task with finite positive FPS")
    episodes = sorted((row for path in (source / "meta/episodes").glob("chunk-*/file-*.parquet")
                       for row in pq.read_table(path).to_pylist()), key=lambda row: row["episode_index"])
    if (not episodes or [row["episode_index"] for row in episodes] != list(range(info["total_episodes"]))
            or sum(row["length"] for row in episodes) != info["total_frames"]):
        raise ValueError("Episode index disagrees with meta/info.json")
    stats = {row["episode_index"]: row["stats"] for row in read_jsonl(source / "meta/episodes_stats.jsonl")}
    tasks = {row["task_index"]: row["task"] for row in read_jsonl(source / "meta/tasks.jsonl")}
    return info, episodes, stats, tasks


def episode_files(info, episode):
    paths = [info["data_path"].format(chunk_index=episode["data/chunk_index"],
                                      file_index=episode["data/file_index"])]
    for key in SOURCE_RGB.values():
        feature = f"videos/{key}"
        paths.append(info["video_path"].format(video_key=key, chunk_index=episode[f"{feature}/chunk_index"],
                                               file_index=episode[f"{feature}/file_index"]))
    paths.extend((episode[f"depths/{SOURCE_DEPTH}/path"], episode[f"sensors/{IMU}/path"]))
    return paths


def reuse_episode(target, length):
    if target.is_symlink():
        raise ValueError(f"Unsafe episode directory: {target}")
    if not target.exists():
        return False
    existing = read_jsonl(target / "meta/episodes.jsonl")
    metadata = json.loads((target / "meta/info.json").read_text(encoding="utf-8"))
    if (len(existing) != 1 or existing[0].get("length") != length or metadata.get("total_frames") != length):
        raise ValueError(f"Existing episode does not match its source: {target}")
    return True


def write_episode(source, target, info, row, stats, features, tasks, start_index, intermediate, v21, ffmpeg,
                  encode_threads=DEFAULT_ENCODE_THREADS):
    ep = row["episode_index"]
    relative = v21["data_path"].format(episode_chunk=ep // v21["chunks_size"], episode_index=ep)
    table = pq.read_table(source_file(intermediate, relative))
    with TemporaryDirectory(prefix=f".{target.name}.partial-", dir=target.parent) as directory:
        stage = Path(directory)
        convert_episode(source, stage, info, row, stats[ep], features, tasks, start_index,
                        table=table, codebase_version=v21["codebase_version"], ffmpeg=ffmpeg,
                        encode_threads=encode_threads)
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Refusing to overwrite: {target}")
        stage.rename(target)


def convert_downloaded_episode(source, target, info, row, stats, tasks, *, ffmpeg,
                               encode_threads=DEFAULT_ENCODE_THREADS):
    with TemporaryDirectory(prefix=f".{target.name}.nvidia-", dir=target.parent) as temp:
        intermediate, v21 = run_nvidia_conversion(source, Path(temp), info, [row], tasks, subset=True)
        write_episode(source, target, info, row, stats, feature_specs(info), tasks, row["dataset_from_index"],
                      intermediate, v21, ffmpeg, encode_threads=encode_threads)


def convert(source, output, *, ffmpeg=None, resume=False, on_episode=None,
            encode_threads=DEFAULT_ENCODE_THREADS):
    source, output = Path(source).expanduser().resolve(), Path(output).expanduser().resolve()
    if output.is_relative_to(source):
        raise ValueError(f"Task output must be a directory outside the source: {output}")
    info, episodes, stats, tasks = read_task_metadata(source)
    features = feature_specs(info)
    output.mkdir(parents=True, exist_ok=True)
    start = converted = failed = 0
    ready = []
    for row in episodes:
        start_index, start = start, start + row["length"]
        ep = row["episode_index"]
        episode_name = f"episode_{ep:06d}"
        target = output / f"{source.name}-{episode_name}"
        try:
            if target.is_symlink():
                raise ValueError(f"Unsafe episode directory: {target}")
            if resume and reuse_episode(target, row["length"]):
                ready.append((row, start_index, target, True))
                continue
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"Refusing to overwrite: {target}")
            ready.append((row, start_index, target, False))
        except Exception as error:
            failed += 1
            print(f"Failed {target}: {error}", file=sys.stderr, flush=True)

    with ExitStack() as stack:
        intermediate = v21 = None
        if any(not reused for _, _, _, reused in ready):
            temp = stack.enter_context(TemporaryDirectory(prefix=f".{source.name}.nvidia-", dir=output))
            intermediate, v21 = run_nvidia_conversion(source, Path(temp), info, episodes, tasks)
        for row, start_index, target, reused in ready:
            if not reused:
                try:
                    write_episode(source, target, info, row, stats, features, tasks, start_index,
                                  intermediate, v21, ffmpeg, encode_threads=encode_threads)
                except Exception as error:
                    failed += 1
                    print(f"Failed {target}: {error}", file=sys.stderr, flush=True)
                    continue
                converted += 1
            if on_episode is not None:
                on_episode(target)
    return converted, failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="A task directory or a downloaded batch")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output root for task-*-episode_XXXXXX datasets")
    parser.add_argument("--ffmpeg", help="FFmpeg executable for RGB re-encoding and depth decode checks")
    parser.add_argument("--encode-threads", type=int, default=DEFAULT_ENCODE_THREADS,
                        help="libx264 threads per ffmpeg process (default: 4)")
    parser.add_argument("--resume", action="store_true", help="Reuse existing episodes that match the source metadata")
    args = parser.parse_args(argv)
    if args.encode_threads < 1:
        parser.error("--encode-threads must be >= 1")
    ffmpeg = shutil.which(args.ffmpeg) if args.ffmpeg is not None else None
    if args.ffmpeg and ffmpeg is None:
        parser.error(f"FFmpeg executable not found: {args.ffmpeg}")
    source, output = args.source.expanduser().resolve(), args.output_dir.expanduser().resolve()
    if output.is_relative_to(source):
        parser.error("--output-dir must be outside --source")
    single = (source / "meta/info.json").is_file()
    tasks = [source] if single else sorted(path for path in source.glob("task-*") if path.is_dir())
    if not tasks:
        parser.error(f"No Wujiedongli task directories under {source}")
    failed = 0
    for task in tasks:
        try:
            converted, failed_episodes = convert(task, output, ffmpeg=ffmpeg, resume=args.resume,
                                                 encode_threads=args.encode_threads)
        except Exception as error:
            failed += 1
            print(f"Failed {task}: {error}", file=sys.stderr, flush=True)
        else:
            failed += failed_episodes
            print(f"{task.name}: {converted} episodes converted, {failed_episodes} failed", flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
