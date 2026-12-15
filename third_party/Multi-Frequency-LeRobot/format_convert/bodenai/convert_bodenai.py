"""Convert one BodenAI session into Mayi-style HumanCOIN segments.

BodenAI source is already a single-episode LeRobot v3.0 package
(``meta/``, ``data/``, ``videos/``, ``raw/``):

- ``raw/rgb.mp4`` is the side-by-side fisheye/distorted capture
- ``videos/observation.images.stereo_{left,right}`` are **already**
  undistorted **and** stereo-rectified (identical K, pure-X baseline)

This converter does **not** re-rectify. It renames/packs into the same
HumanCOIN layout as Mayi:

- ``observation.images.stereo_left`` → ``observation.images.head_left_rectified``
- ``observation.images.stereo_right`` → ``observation.images.head_right_rectified``
- ``observation.state.head.position`` → ``observation.head_left_camera_pose`` (7D xyz+xyzw)
- ``observation.state.left_hand.joints_cam`` → ``observation.raw_hand_left_points``
- ``observation.state.right_hand.joints_cam`` → ``observation.raw_hand_right_points``

Long recordings are split like Mayi/aiou: 120 s segments, trailing piece
shorter than 30 s appended to the previous segment. Outer segment directories
are named ``{session}_N`` (original BodenAI session id), not
``episode_0000000_N``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from format_convert.field_naming import HAND_LANDMARK_NAMES
from format_convert.mayi.convert_mayi import (
    POSE_FEATURE,
    POSE_NAMES,
    SEGMENT_S,
    TAIL_S,
    clip_video,
    segment_ranges,
    segment_time_span,
    write_feature_table,
    write_json,
)


CAMERA_MAP = {
    "observation.images.stereo_left": "observation.images.head_left_rectified",
    "observation.images.stereo_right": "observation.images.head_right_rectified",
}
HAND_FEATURES = {
    "observation.state.left_hand.joints_cam": "observation.raw_hand_left_points",
    "observation.state.right_hand.joints_cam": "observation.raw_hand_right_points",
}
HAND_POINT_NAMES = [f"{joint}_{axis}" for joint in HAND_LANDMARK_NAMES for axis in ("x", "y", "z")]
# BodenAI joint order matches the 21-landmark layout (wrist + 4/finger proximal→tip).
BODEN_HAND_NAMES = [
    "Wrist",
    "Thumb_1", "Thumb_2", "Thumb_3", "Thumb_4",
    "Index_1", "Index_2", "Index_3", "Index_4",
    "Middle_1", "Middle_2", "Middle_3", "Middle_4",
    "Ring_1", "Ring_2", "Ring_3", "Ring_4",
    "Pinky_1", "Pinky_2", "Pinky_3", "Pinky_4",
]


def jsonable(value):
    """Convert numpy / NaN values into strict-JSON-friendly objects."""
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def write_json_strict(path: Path, value):
    write_json(path, jsonable(value))


def load_episode_row(source: Path) -> dict:
    root = source / "meta" / "episodes"
    files = sorted(root.glob("chunk-*/file-*.parquet"))
    if not files:
        files = sorted(root.rglob("*.parquet"))
    if not files:
        raise ValueError(f"No episode tables under {root}")
    table = pq.read_table(files[0])
    if table.num_rows < 1:
        raise ValueError(f"Empty episode table: {files[0]}")
    if table.num_rows != 1:
        raise ValueError(f"BodenAI session expected 1 episode row, got {table.num_rows}")
    return {name: table.column(name)[0].as_py() for name in table.column_names}


def state_matrix(column, start: int, end: int) -> np.ndarray:
    values = np.asarray(column.slice(start, end - start).to_pylist(), dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    return values


def feature_stats(values: np.ndarray) -> dict:
    return dict(
        min=np.nanmin(values, axis=0).tolist(),
        max=np.nanmax(values, axis=0).tolist(),
        mean=np.nanmean(values, axis=0).tolist(),
        std=np.nanstd(values, axis=0).tolist(),
        count=[int(values.shape[0])],
    )


def rectified_intrinsics(episode, start: int, side: str, width: int, height: int) -> dict:
    key = f"observation.state.stereo_{side}.intrinsics"
    if key not in episode.column_names:
        raise ValueError(f"Missing {key}")
    values = state_matrix(episode.column(key), start, start + 1)[0]
    if values.size < 4:
        raise ValueError(f"Unexpected intrinsics for {side}: {values.shape}")
    return dict(
        fx=float(values[0]), fy=float(values[1]),
        cx=float(values[2]), cy=float(values[3]),
        width=int(width), height=int(height),
        model="pinhole_rectified",
        distortion_coeffs=[float(values[i]) for i in range(4, min(8, values.size))],
    )


def stereo_extrinsics(episode, start: int) -> dict:
    left = state_matrix(episode.column("observation.state.stereo_left.extrinsics"), start, start + 1)[0]
    right = state_matrix(episode.column("observation.state.stereo_right.extrinsics"), start, start + 1)[0]
    if left.size != 16 or right.size != 16:
        raise ValueError("Expected 4x4 stereo extrinsics")
    t_head_left = left.reshape(4, 4)
    t_head_right = right.reshape(4, 4)
    # T_left_right maps right-camera coordinates into left-camera coordinates.
    t_left_right = np.linalg.inv(t_head_left) @ t_head_right
    baseline = float(np.linalg.norm(t_left_right[:3, 3]))
    if "observation.state.stereo.base_line" in episode.column_names:
        baseline = float(state_matrix(episode.column("observation.state.stereo.base_line"),
                                      start, start + 1)[0, 0])
    return dict(
        T_head_cam_left=t_head_left.tolist(),
        T_head_cam_right=t_head_right.tolist(),
        T_left_right=t_left_right.tolist(),
        R_left_right=t_left_right[:3, :3].tolist(),
        t_left_right_m=t_left_right[:3, 3].tolist(),
        baseline_m=baseline,
        transform_note="T_head_cam is row-major 4x4 from BodenAI parquet; "
                       "T_left_right = inv(T_head_left) @ T_head_right",
    )


def load_raw_camera_params(source: Path) -> dict | None:
    path = source / "raw" / "camera_params_rgb.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_imu_calibration(source: Path) -> dict | None:
    path = source / "raw" / "imu_calibration.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def matrix_rows(transform) -> list[list[float]]:
    return [[float(value) for value in row] for row in np.asarray(transform, dtype=float)]


def estimate_imu_rate(source: Path, fallback: float = 400.0) -> float:
    accel = source / "raw" / "accel.csv"
    if not accel.is_file():
        return float(fallback)
    lines = accel.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3:
        return float(fallback)
    first = lines[1].split(",", 1)[0]
    last = lines[-1].split(",", 1)[0]
    t0 = float(first) * 1e-9
    t1 = float(last) * 1e-9
    if not np.isfinite(t0) or not np.isfinite(t1) or t1 <= t0:
        return float(fallback)
    return float((len(lines) - 2) / (t1 - t0))


def build_kalibr_cameras(episode, start: int, shapes: dict, imu_calibration: dict | None):
    """Build ordered Kalibr cam0..camN entries for rectified stereo (+ future extras).

    BodenAI parquet stores ``T_head_cam`` (points: cam -> head). Treating head as the
    IMU/body frame gives Kalibr ``T_cam_imu = inv(T_head_cam)``.
    """
    timeshifts = ((imu_calibration or {}).get("imu") or {}).get("time_alignment_s", {}).get(
        "cameras", {})
    cameras = []
    specs = (
        ("left", "observation.images.head_left_rectified",
         "/bodenai/ego/stereo/left/image_rect", "rgb-left"),
        ("right", "observation.images.head_right_rectified",
         "/bodenai/ego/stereo/right/image_rect", "rgb-right"),
    )
    for side, feature, topic, shift_key in specs:
        height, width = int(shapes[side][0]), int(shapes[side][1])
        intr = rectified_intrinsics(episode, start, side, width, height)
        t_head_cam = state_matrix(
            episode.column(f"observation.state.stereo_{side}.extrinsics"), start, start + 1
        )[0].reshape(4, 4)
        if not np.isfinite(t_head_cam).all():
            raise ValueError(f"Non-finite T_head_cam for {side}")
        t_cam_imu = np.linalg.inv(t_head_cam)
        coeffs = [float(v) for v in (intr.get("distortion_coeffs") or [])][:4]
        while len(coeffs) < 4:
            coeffs.append(0.0)
        cameras.append(dict(
            side=side,
            video_feature=feature,
            rostopic=topic,
            T_cam_imu=t_cam_imu,
            timeshift_cam_imu=float(timeshifts.get(shift_key, 0.0)),
            camera_model="pinhole",
            distortion_model="radtan",
            distortion_coeffs=coeffs,
            intrinsics=[intr["fx"], intr["fy"], intr["cx"], intr["cy"]],
            resolution=[width, height],
        ))
    return cameras


def write_kalibr_camchains(directory: Path, cameras: list[dict], *, source: Path,
                           imu_calibration: dict | None):
    """Write camera_imu-camchain-imucam.yaml / camera-camchain.yaml / camera_imu-imu.yaml.

    For 2+ cameras, ``camera-camchain.yaml`` stores chained ``T_cn_cnm1`` relative poses
    like the reference multi-camera Kalibr files.
    """
    if len(cameras) < 1:
        raise ValueError("Need at least one camera for Kalibr camchains")
    directory.mkdir(parents=True, exist_ok=True)
    imucam = {}
    for index, camera in enumerate(cameras):
        if len(cameras) == 2:
            overlaps = [1 - index]
        elif len(cameras) > 2 and index < 2:
            overlaps = [1 - index]
        else:
            overlaps = []
        entry = dict(
            T_cam_imu=matrix_rows(camera["T_cam_imu"]),
            timeshift_cam_imu=float(camera["timeshift_cam_imu"]),
            camera_model=camera["camera_model"],
            distortion_model=camera["distortion_model"],
            distortion_coeffs=[float(v) for v in camera["distortion_coeffs"]],
            cam_overlaps=overlaps,
            intrinsics=[float(v) for v in camera["intrinsics"]],
            resolution=[int(v) for v in camera["resolution"]],
            rostopic=camera["rostopic"],
            video_feature=camera["video_feature"],
        )
        if index >= 1:
            previous = np.asarray(cameras[index - 1]["T_cam_imu"], dtype=float)
            current = np.asarray(camera["T_cam_imu"], dtype=float)
            entry["T_cn_cnm1"] = matrix_rows(current @ np.linalg.inv(previous))
        imucam[f"cam{index}"] = entry

    chain = {}
    for key, camera in imucam.items():
        chain[key] = {name: value for name, value in camera.items()
                      if name not in ("T_cam_imu", "timeshift_cam_imu")}

    noise = (imu_calibration or {}).get("noise") or {}
    accel_noise = noise.get("accel_noise_std_mps2") or [2.0e-3, 2.0e-3, 2.0e-3]
    gyro_noise = noise.get("gyro_noise_std_rads") or [1.6968e-4, 1.6968e-4, 1.6968e-4]
    accel_walk = noise.get("accel_bias_std_mps2") or [3.0e-3, 3.0e-3, 3.0e-3]
    gyro_walk = noise.get("gyro_bias_std_rads") or [1.9393e-5, 1.9393e-5, 1.9393e-5]
    eye3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    imu = dict(imu0=dict(
        T_i_b=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
               [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        accelerometer_noise_density=float(np.mean(accel_noise)),
        accelerometer_random_walk=float(np.mean(accel_walk)),
        gyroscope_noise_density=float(np.mean(gyro_noise)),
        gyroscope_random_walk=float(np.mean(gyro_walk)),
        model="kalibr",
        time_offset=0.0,
        update_rate=estimate_imu_rate(source),
        rostopic="/imu_data_raw",
        Tw=eye3, R_IMUtoGYRO=eye3, Ta=eye3, R_IMUtoACC=eye3,
        Tg=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        noise_source="raw/imu_calibration.json noise std used as Kalibr densities",
    ))

    for name, document in (
        ("camera_imu-camchain-imucam.yaml", imucam),
        ("camera-camchain.yaml", chain),
        ("camera_imu-imu.yaml", imu),
    ):
        (directory / name).write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return imucam, chain


def write_segment(work: Path, *, source: Path, episode_index: int, segment_index: int,
                  segment_count: int, fps: float, info: dict, row: dict, episode,
                  timestamps: np.ndarray, start: int, end: int, video_sources: dict,
                  ffmpeg: str, final_name: str, source_session: str):
    count = end - start
    start_s, end_s = segment_time_span(timestamps, start, end, fps)
    stamps = np.asarray(timestamps[start:end], dtype=np.float64)
    frame_index = np.arange(count, dtype=np.int64)
    common = {
        "timestamp": pa.array(stamps, type=pa.float64()),
        "episode_index": pa.array(np.zeros(count, dtype=np.int64), type=pa.int64()),
    }
    index = dict(
        common,
        frame_index=pa.array(frame_index, type=pa.int64()),
        index=pa.array(frame_index, type=pa.int64()),
        task_index=pa.array(np.zeros(count, dtype=np.int64), type=pa.int64()),
    )

    parquet_dir = work / "data" / "chunk-000" / "episode_000000"
    parquet_dir.mkdir(parents=True)
    pq.write_table(pa.table(index), parquet_dir / "master_index.parquet")

    video_features = {}
    video_paths = {}
    for source_key, target_key in CAMERA_MAP.items():
        src = video_sources[source_key]
        video_start = float(row.get(f"videos/{source_key}/from_timestamp") or 0.0) + start_s
        video_end = float(row.get(f"videos/{source_key}/from_timestamp") or 0.0) + end_s
        dst = work / "videos" / "chunk-000" / target_key / "episode_000000.mp4"
        clip_video(ffmpeg, src, video_start, video_end, dst)
        shape = list((info.get("features") or {}).get(source_key, {}).get("shape") or [1200, 1920, 3])
        height, width = int(shape[0]), int(shape[1])
        video_features[target_key] = dict(
            dtype="video", shape=[height, width, 3], names=["height", "width", "channels"], fps=fps,
            info={"video.codec": "h264", "video.pix_fmt": "yuv420p", "video.fps": fps,
                  "source_key": source_key, "source_time_start_s": video_start,
                  "source_time_end_s": video_end,
                  "image_geometry": "rectified", "camera_model": "pinhole"})
        write_feature_table(parquet_dir / f"{target_key}.parquet", common)
        video_paths[target_key] = dst

    stats = {}
    features = dict(video_features)

    if "observation.state.head.position" not in episode.column_names:
        raise ValueError("Missing observation.state.head.position for head_left_camera_pose")
    pose = state_matrix(episode.column("observation.state.head.position"), start, end)
    if pose.shape != (count, 7):
        raise ValueError(f"Unexpected head pose shape: {pose.shape}")
    write_feature_table(parquet_dir / f"{POSE_FEATURE}.parquet", common, POSE_NAMES, pose)
    features[POSE_FEATURE] = dict(
        dtype="float64", shape=[7], names=POSE_NAMES, fps=fps,
        quaternion_order="xyzw",
        quaternion_order_status="from BodenAI names head_quat_x/y/z/w",
        coordinate_frame="provider head pose; world/camera transform direction unconfirmed",
        source_features=["observation.state.head.position"],
        reference_camera="observation.images.stereo_left")
    stats[POSE_FEATURE] = feature_stats(pose)

    for source_name, target_name in HAND_FEATURES.items():
        if source_name not in episode.column_names:
            continue
        values = state_matrix(episode.column(source_name), start, end)
        if values.shape != (count, 63):
            raise ValueError(f"Expected 21 xyz hand points for {source_name}, got {values.shape}")
        write_feature_table(parquet_dir / f"{target_name}.parquet", common, HAND_POINT_NAMES, values)
        features[target_name] = dict(
            dtype="float64", shape=[63], names=HAND_POINT_NAMES, fps=fps,
            coordinate_frame="rectified_stereo_left_camera_optical",
            producer="bodenai",
            source_feature=source_name,
            source_point_order=BODEN_HAND_NAMES,
            point_order=HAND_LANDMARK_NAMES,
            point_order_basis="BodenAI Wrist/Finger_1..4 mapped onto canonical 21-landmark order")
        stats[target_name] = feature_stats(values)

    left_shape = video_features["observation.images.head_left_rectified"]["shape"]
    right_shape = video_features["observation.images.head_right_rectified"]["shape"]
    intrinsics = {
        "left": rectified_intrinsics(episode, start, "left", left_shape[1], left_shape[0]),
        "right": rectified_intrinsics(episode, start, "right", right_shape[1], right_shape[0]),
    }
    extrinsics = stereo_extrinsics(episode, start)
    raw_cameras = load_raw_camera_params(source)

    tasks = row.get("tasks") or []
    task_text = tasks[0] if tasks else f"bodenai_{source_session}"
    write_json_strict(work / "meta" / "info.json", dict(
        codebase_version="v2.1", robot_type="ego",
        total_episodes=1, total_frames=int(count), total_tasks=1, total_videos=len(video_features),
        total_chunks=1, chunks_size=1000, fps=fps, splits={"train": "0:1"},
        master_feature="observation.images.head_left_rectified",
        data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}/{feature_key}.parquet",
        video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        index_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}/master_index.parquet",
        features={
            **{key: dict(dtype="float64" if key == "timestamp" else "int64", shape=[1])
               for key in ("timestamp", "frame_index", "episode_index", "index", "task_index")},
            **features,
        }))
    (work / "meta" / "episodes.jsonl").write_text(
        json.dumps(dict(episode_index=0, tasks=[task_text], length=int(count)),
                   ensure_ascii=False) + "\n", encoding="utf-8")
    (work / "meta" / "tasks.jsonl").write_text(
        json.dumps(dict(task_index=0, task=task_text), ensure_ascii=False) + "\n",
        encoding="utf-8")
    (work / "meta" / "episodes_stats.jsonl").write_text(
        json.dumps(dict(episode_index=0, stats=jsonable(stats)), ensure_ascii=False) + "\n",
        encoding="utf-8")

    annotation = work / "annotation"
    annotation.mkdir(parents=True)
    write_json_strict(annotation / "raw_episode_000000_structured.json", dict(
        schema_version="1.0",
        source=dict(provider="bodenai", session=source_session, episode_index=int(episode_index),
                    tasks=tasks, segment_index=int(segment_index), segment_count=int(segment_count)),
        scene_classification=dict(category="unknown", area="unknown",
                                  original_description=task_text),
        task_description=task_text, task_name=None, subtask=[], objects=[]))

    left_key = "observation.images.head_left_rectified"
    right_key = "observation.images.head_right_rectified"
    manifest = dict(
        dataset_name=final_name, sequence_name="episode_000000", reference_camera="left",
        videos={
            "left": dict(path=str(video_paths[left_key].relative_to(work)), fps=fps,
                         width=int(left_shape[1]), height=int(left_shape[0]), frame_count=int(count)),
            "right": dict(path=str(video_paths[right_key].relative_to(work)), fps=fps,
                          width=int(right_shape[1]), height=int(right_shape[0]), frame_count=int(count)),
        },
        intrinsics=intrinsics,
        extrinsics=dict(
            baseline_m=extrinsics["baseline_m"],
            R_left_right=extrinsics["R_left_right"],
            t_left_right_m=extrinsics["t_left_right_m"],
        ),
        camera_features={"left": left_key, "right": right_key},
        stereo_pair=["head_left_rectified", "head_right_rectified"],
        frame_policy="source_order",
        synchronization_checked=False,
        source_episode=str(Path("data/chunk-000/episode_000000")),
        provider="bodenai",
        source_session=source_session,
        episode_index=int(episode_index),
        segment_index=int(segment_index),
        segment_count=int(segment_count),
        segment_s=SEGMENT_S,
        tail_s=TAIL_S,
        source_frame_start=int(start),
        source_frame_end=int(end),
        source_time_start_s=float(stamps[0]),
        source_time_end_s=float(stamps[-1]),
        note=("Provider videos already undistorted and stereo-rectified; converter copies/"
              "segments them and renames to Mayi/HumanCOIN head_*_rectified. "
              "raw/rgb.mp4 remains the fisheye/distorted side-by-side source."),
    )
    calib_dir = work / "calibrations"
    write_json_strict(calib_dir / "dataset_manifest.json", manifest)

    imu_calibration = load_imu_calibration(source)
    kalibr_cameras = build_kalibr_cameras(
        episode, start,
        shapes={"left": left_shape, "right": right_shape},
        imu_calibration=imu_calibration)
    imucam, chain = write_kalibr_camchains(
        calib_dir, kalibr_cameras, source=source, imu_calibration=imu_calibration)

    write_json_strict(calib_dir / "source_geometry.json", dict(
        provider="bodenai",
        source_session=source_session,
        raw_video="raw/rgb.mp4 (side-by-side fisheye/distorted)",
        raw_camera_params=raw_cameras,
        left_source_key="observation.images.stereo_left",
        right_source_key="observation.images.stereo_right",
        pose_feature=POSE_FEATURE,
        pose_source=["observation.state.head.position"],
        hand_features=HAND_FEATURES,
        intrinsics_source="observation.state.stereo_{left,right}.intrinsics (rectified)",
        extrinsics=extrinsics,
        baseline_m=extrinsics["baseline_m"],
        baseline_status="present_in_source",
        T_cam_imu_convention=(
            "Kalibr T_cam_imu = inv(T_head_cam); BodenAI parquet extrinsics are T_head_cam "
            "(row-major), head treated as IMU/body"),
        timeshift_cam_imu_source="raw/imu_calibration.json imu.time_alignment_s.cameras.rgb-*",
        kalibr_files=[
            "camera_imu-camchain-imucam.yaml",
            "camera-camchain.yaml",
            "camera_imu-imu.yaml",
        ],
        camera_count=len(kalibr_cameras),
        imu_to_camera_status="written_to_camera_imu-camchain-imucam.yaml",
        undistortion_status="provider_applied",
        stereo_rectification_status="provider_applied",
        rectification_status=(
            "provider_already_rectified: left/right share identical K and relative pose is "
            "pure translation along X equal to baseline"),
        local_pipeline="copy_segment_rename_only",
        camchain_preview=dict(
            cam0_video_feature=imucam["cam0"]["video_feature"],
            cam1_video_feature=imucam.get("cam1", {}).get("video_feature"),
            cam1_T_cn_cnm1=chain.get("cam1", {}).get("T_cn_cnm1"),
        ),
    ))
    return dict(frames=int(count), start_s=float(stamps[0]), end_s=float(stamps[-1]),
                source_frame_start=int(start), source_frame_end=int(end))


def convert(source: Path, output: Path, ffmpeg: str = "ffmpeg",
            max_segments: int | None = None, episode_index: int = 0):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and output directories must be disjoint")
    if output.exists():
        raise ValueError(f"Output already exists: {output}")

    info = json.loads((source / "meta/info.json").read_text(encoding="utf-8"))
    fps = float(info.get("fps") or 30.0)
    row = load_episode_row(source)
    length = int(row.get("length") or info.get("total_frames") or 0)
    if length < 1:
        raise ValueError(f"Empty BodenAI session: {source}")

    data_file = (source / "data" /
                 f"chunk-{int(row['data/chunk_index']):03d}" /
                 f"file-{int(row['data/file_index']):03d}.parquet")
    if not data_file.is_file():
        raise FileNotFoundError(data_file)
    episode = pq.read_table(data_file)
    if episode.num_rows != length:
        length = episode.num_rows
    if length < 1:
        raise ValueError(f"No rows in {data_file}")

    if "timestamp" in episode.column_names:
        timestamps = np.asarray(episode.column("timestamp").to_pylist(), dtype=np.float64)
    else:
        timestamps = np.arange(length, dtype=np.float64) / fps
    ranges = segment_ranges(timestamps)
    if max_segments is not None:
        if max_segments < 1:
            raise ValueError("--max-segments must be >= 1")
        ranges = ranges[: int(max_segments)]

    video_sources = {}
    for source_key in CAMERA_MAP:
        chunk = int(row[f"videos/{source_key}/chunk_index"])
        file_index = int(row[f"videos/{source_key}/file_index"])
        src = (source / "videos" / source_key /
               f"chunk-{chunk:03d}" / f"file-{file_index:03d}.mp4")
        if not src.is_file():
            raise FileNotFoundError(src)
        video_sources[source_key] = src

    source_session = source.name
    # Outer segment dirs use the original BodenAI session name + 1-based index
    # (not Mayi episode_0000000_N). Package-internal paths stay episode_000000.
    finals = [output / f"{source_session}_{index}" for index in range(1, len(ranges) + 1)]
    stages = []
    results = []
    output.mkdir(parents=True, exist_ok=False)
    try:
        with tempfile.TemporaryDirectory(prefix="bodenai_convert_", dir=str(output.parent)) as temporary:
            temporary = Path(temporary)
            for index, (start, end) in enumerate(ranges, start=1):
                stage = Path(tempfile.mkdtemp(prefix=f".{source_session}_{index}-", dir=temporary))
                stages.append(stage)
                meta = write_segment(
                    stage, source=source, episode_index=episode_index, segment_index=index,
                    segment_count=len(ranges), fps=fps, info=info, row=row, episode=episode,
                    timestamps=timestamps, start=start, end=end, video_sources=video_sources,
                    ffmpeg=ffmpeg, final_name=finals[index - 1].name,
                    source_session=source_session)
                results.append(dict(output=str(finals[index - 1]), **meta))
            for stage, final in zip(stages, finals):
                shutil.move(str(stage), str(final))
            stages = []
            # Written only after every segment is in place. A hard kill mid-move
            # leaves this file absent, so a later run cannot treat a partial
            # directory as a finished convert.
            partial = output / ".convert_complete.json.partial"
            write_json_strict(partial, dict(
                session=source_session,
                count=len(finals),
                segments=[path.name for path in finals],
            ))
            partial.replace(output / ".convert_complete.json")
    except BaseException:
        shutil.rmtree(output, ignore_errors=True)
        raise
    return dict(source=str(source), session=source_session, episode_index=int(episode_index),
                episode=source_session, segments=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Local BodenAI session root (meta/data/videos/raw)")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Destination session container directory (must not exist); "
                             "writes {session}_N segments inside it")
    parser.add_argument("--episode-index", type=int, default=0,
                        help="Logical episode index used in output names (default: 0)")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--max-segments", type=int, default=None,
                        help="Optional cap for smoke tests (e.g. 1)")
    args = parser.parse_args(argv)
    result = convert(args.source, args.output_dir, args.ffmpeg,
                     max_segments=args.max_segments, episode_index=args.episode_index)
    print(json.dumps(dict(status="done", **result), ensure_ascii=False))


if __name__ == "__main__":
    raise SystemExit(main())
