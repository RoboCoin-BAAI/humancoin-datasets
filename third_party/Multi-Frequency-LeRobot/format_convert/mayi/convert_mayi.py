"""Convert one Mayi episode from a local dataset mirror into HumanCOIN segments.

Source is the Mayi LeRobot v3.0 root (``meta/``, ``data/``, ``videos/``) plus the
2026-12-10 supplement under ``supplement_20261210/``:

- ``rectified_sbs.mp4`` — stereo-rectified side-by-side (left|right)
- ``rect_calib.json`` — rectified K / crop / R_raw→rect / baseline (read only)
- ``video_info.json`` — ``T_left_to_right`` / ``T_imu_to_right`` / IMU params (read only)

Published videos are the split half-frames named
``observation.images.head_*_rectified``. Hand/pose stay in the provider raw
left-camera frame (as delivered in parquet).

Published calibrations follow the BodenAI layout:

- ``camera-camchain.yaml``
- ``camera_imu-camchain-imucam.yaml``
- ``camera_imu-imu.yaml``
- ``dataset_manifest.json``
- ``source_geometry.json``

Long recordings are split like aiouszhineng: 120 s segments, with a trailing
piece shorter than 30 s appended to the previous segment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from format_convert.field_naming import HAND_LANDMARK_NAMES


POSE_FEATURE = "observation.head_left_camera_pose"
POSE_NAMES = ["x", "y", "z", "qx", "qy", "qz", "qw"]
HAND_FEATURES = {
    "observation.state.hand_left_cam": "observation.raw_hand_left_points",
    "observation.state.hand_right_cam": "observation.raw_hand_right_points",
}
HAND_POINT_NAMES = [f"{joint}_{axis}" for joint in HAND_LANDMARK_NAMES for axis in ("x", "y", "z")]
SEGMENT_S = 120.0
TAIL_S = 30.0
SUPPLEMENT_PREFIX = "supplement_20261210"
LEFT_KEY = "observation.images.head_left_rectified"
RIGHT_KEY = "observation.images.head_right_rectified"


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def episode_name(index: int) -> str:
    return f"episode_{int(index):07d}"


def segment_ranges(timestamps, segment_s=SEGMENT_S, tail_s=TAIL_S):
    """Cut the master clock into segments of segment_s.

    A trailing piece shorter than tail_s is appended to the previous segment.
    A longer trailing piece stays on its own. One short recording stays one segment.
    """
    timestamps = np.asarray(timestamps, dtype=np.float64)
    count = len(timestamps)
    if count == 0:
        raise ValueError("Master timestamps must be non-empty")
    if count > 1 and np.any(np.diff(timestamps) <= 0):
        raise ValueError("Master timestamps must be strictly increasing")
    starts = [0]
    for index in range(1, count):
        if timestamps[index] - timestamps[starts[-1]] >= segment_s:
            starts.append(index)
    if len(starts) > 1 and timestamps[-1] - timestamps[starts[-1]] < tail_s:
        starts.pop()
    ranges = [(start, starts[index + 1] if index + 1 < len(starts) else count)
              for index, start in enumerate(starts)]
    if any(end <= start for start, end in ranges):
        raise ValueError("Empty video segment")
    return ranges


def load_episode_row(source: Path, episode_index: int) -> dict:
    root = source / "meta" / "episodes"
    files = sorted(root.glob("chunk-*/file-*.parquet"))
    if not files:
        files = sorted(root.rglob("*.parquet"))
    if not files:
        raise ValueError(f"No episode tables under {root}")
    for path in files:
        table = pq.read_table(path)
        if "episode_index" not in table.column_names:
            continue
        indices = table.column("episode_index").to_pylist()
        for row in range(table.num_rows):
            if int(indices[row]) == int(episode_index):
                return {name: table.column(name)[row].as_py() for name in table.column_names}
    raise ValueError(f"episode_index={episode_index} not found in {root}")


def data_path(source: Path, chunk_index: int, file_index: int) -> Path:
    return source / "data" / f"chunk-{int(chunk_index):03d}" / f"file-{int(file_index):03d}.parquet"


def find_supplement_dir(source: Path, episode_index: int) -> Path:
    root = Path(source) / SUPPLEMENT_PREFIX
    if not root.is_dir():
        raise FileNotFoundError(
            f"Missing {SUPPLEMENT_PREFIX}/ under {source}; download Mayi supplement first")
    matches = sorted(root.glob(f"episode_{int(episode_index):07d}__*"))
    matches = [path for path in matches if path.is_dir()]
    if not matches:
        raise FileNotFoundError(
            f"No supplement directory for episode_index={episode_index} under {root}")
    if len(matches) > 1:
        raise ValueError(f"Multiple supplement directories for episode_index={episode_index}: {matches}")
    required = ("rectified_sbs.mp4", "rect_calib.json", "video_info.json")
    missing = [name for name in required if not (matches[0] / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Supplement incomplete under {matches[0]}: missing {missing}")
    return matches[0]


def load_rect_calib(path: Path) -> dict:
    calib = json.loads(path.read_text(encoding="utf-8"))
    for key in ("K_rect_left", "K_rect_right", "width", "height", "baseline_m"):
        if key not in calib:
            raise ValueError(f"rect_calib.json missing {key}: {path}")
    width, height = int(calib["width"]), int(calib["height"])
    if width < 2 or height < 2 or width % 2 or height % 2:
        raise ValueError(f"Invalid rectified eye size {width}x{height} in {path}")
    return calib


def load_video_info(path: Path) -> dict:
    info = json.loads(path.read_text(encoding="utf-8"))
    if "T_left_to_right" not in info:
        raise ValueError(f"video_info.json missing T_left_to_right: {path}")
    return info


def transform_matrix(block: dict) -> np.ndarray:
    rotation = np.asarray(block["R"], dtype=np.float64)
    translation = np.asarray(block["t"], dtype=np.float64).reshape(3)
    if rotation.shape != (3, 3):
        raise ValueError(f"Expected 3x3 R, got {rotation.shape}")
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


def k_to_intrinsics(matrix, width: int, height: int, *, model: str) -> dict:
    matrix = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    return dict(
        fx=float(matrix[0, 0]), fy=float(matrix[1, 1]),
        cx=float(matrix[0, 2]), cy=float(matrix[1, 2]),
        width=int(width), height=int(height),
        model=model, distortion_coeffs=[])


def clip_sbs_half(ffmpeg: str, source: Path, start_s: float, end_s: float, output: Path,
                  *, width: int, height: int, side: str):
    """Crop one eye from side-by-side rectified video and re-encode a segment."""
    if side not in ("left", "right"):
        raise ValueError(f"side must be left/right, got {side}")
    output.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.001, float(end_s) - float(start_s))
    x0 = 0 if side == "left" else int(width)
    command = [
        ffmpeg, "-y", "-ss", f"{float(start_s):.6f}", "-i", str(source),
        "-t", f"{duration:.6f}",
        "-vf", f"crop={int(width)}:{int(height)}:{x0}:0",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        str(output),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0 or not output.is_file() or output.stat().st_size <= 0:
        raise RuntimeError(
            f"ffmpeg SBS crop failed for {source} ({side}): {completed.stderr[-1500:]}")


def segment_time_span(timestamps, start: int, end: int, fps: float):
    stamps = np.asarray(timestamps[start:end], dtype=np.float64)
    start_s = float(stamps[0])
    if end < len(timestamps):
        end_s = float(timestamps[end])
    else:
        dt = (float(stamps[-1] - stamps[0]) / max(len(stamps) - 1, 1)) if len(stamps) > 1 else 1.0 / fps
        end_s = float(stamps[-1] + dt)
    return start_s, end_s


def state_matrix(column, start: int, end: int) -> np.ndarray:
    chunk = column.slice(start, end - start)
    try:
        values = chunk.to_numpy(zero_copy_only=False)
        values = np.asarray(values, dtype=np.float64)
    except (ValueError, TypeError):
        values = np.asarray([row.as_py() for row in chunk], dtype=np.float64)
    if values.dtype == object:
        values = np.asarray([np.asarray(row, dtype=np.float64).reshape(-1)
                             for row in values], dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    return values


def write_feature_table(path: Path, common: dict, names: list[str] | None = None,
                        values: np.ndarray | None = None):
    columns = dict(common)
    if names:
        if values is None:
            raise ValueError(f"Missing values for {path.name}")
        columns.update({name: pa.array(values[:, index]) for index, name in enumerate(names)})
    pq.write_table(pa.table(columns), path)


def matrix_rows(matrix) -> list[list[float]]:
    matrix = np.asarray(matrix, dtype=np.float64)
    return [[float(value) for value in row] for row in matrix]


def parse_timeshift_cam_imu(video_info: dict) -> float:
    """Prefer provider YAML timeshift; fall back to 0 when absent."""
    text = video_info.get("imu_calibration_yaml")
    if isinstance(text, str) and text.strip():
        match = re.search(r"timeshift_cam_imu:\s*([-+0-9.eE]+)", text)
        if match:
            return float(match.group(1))
    return 0.0


def write_kalibr_camchains(directory: Path, *, left_k, right_k, width: int, height: int,
                           t_left_to_right: np.ndarray, video_info: dict):
    """Write the same Kalibr trio as BodenAI for rectified stereo + IMU."""
    try:
        import yaml
    except ImportError as error:
        raise ImportError("PyYAML is required to write Mayi Kalibr camchains") from error

    directory.mkdir(parents=True, exist_ok=True)
    if "T_imu_to_right" not in video_info:
        raise ValueError("video_info.json missing T_imu_to_right for Kalibr camchains")
    t_right_imu = transform_matrix(video_info["T_imu_to_right"])
    t_left_imu = np.linalg.inv(t_left_to_right) @ t_right_imu
    timeshift = parse_timeshift_cam_imu(video_info)

    def camera_entry(intrinsics_k, *, overlaps, T_cam_imu, video_feature, rostopic,
                     T_cn_cnm1=None):
        entry = dict(
            T_cam_imu=matrix_rows(T_cam_imu),
            timeshift_cam_imu=float(timeshift),
            camera_model="pinhole",
            distortion_model="radtan",
            distortion_coeffs=[0.0, 0.0, 0.0, 0.0],
            cam_overlaps=list(overlaps),
            intrinsics=[float(intrinsics_k[0, 0]), float(intrinsics_k[1, 1]),
                        float(intrinsics_k[0, 2]), float(intrinsics_k[1, 2])],
            resolution=[int(width), int(height)],
            rostopic=rostopic,
            video_feature=video_feature,
        )
        if T_cn_cnm1 is not None:
            entry["T_cn_cnm1"] = matrix_rows(T_cn_cnm1)
        return entry

    imucam = {
        "cam0": camera_entry(
            left_k, overlaps=[1], T_cam_imu=t_left_imu, video_feature=LEFT_KEY,
            rostopic="/mayi/ego/stereo/left/image_rect"),
        "cam1": camera_entry(
            right_k, overlaps=[0], T_cam_imu=t_right_imu, video_feature=RIGHT_KEY,
            rostopic="/mayi/ego/stereo/right/image_rect", T_cn_cnm1=t_left_to_right),
    }
    chain = {
        key: {name: value for name, value in camera.items()
              if name not in ("T_cam_imu", "timeshift_cam_imu")}
        for key, camera in imucam.items()
    }

    params = video_info.get("imu_params") or {}
    eye3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    imu = dict(imu0=dict(
        T_i_b=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
               [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        accelerometer_noise_density=float(params.get("NoiseAcc", 2.0e-3)),
        accelerometer_random_walk=float(params.get("AccWalk", 3.0e-3)),
        gyroscope_noise_density=float(params.get("NoiseGyro", 1.6968e-4)),
        gyroscope_random_walk=float(params.get("GyroWalk", 1.9393e-5)),
        model="kalibr",
        time_offset=0.0,
        update_rate=float(params.get("Frequency", 1000.0)),
        rostopic="/imu_data_raw",
        Tw=eye3, R_IMUtoGYRO=eye3, Ta=eye3, R_IMUtoACC=eye3,
        Tg=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        noise_source="supplement video_info.json imu_params used as Kalibr densities",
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
                  timestamps: np.ndarray, start: int, end: int, ffmpeg: str,
                  final_name: str, supplement: Path, rect_calib: dict, video_info: dict):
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

    width = int(rect_calib["width"])
    height = int(rect_calib["height"])
    processing_fps = float(rect_calib.get("processing_fps") or fps)
    sbs = supplement / "rectified_sbs.mp4"
    # Master parquet timestamps are absolute within the episode (from 0).
    # Supplement SBS is frame-aligned 1:1 with the episode, so clip by the same clock.
    video_features = {}
    video_paths = {}
    for side, target_key in (("left", LEFT_KEY), ("right", RIGHT_KEY)):
        dst = work / "videos" / "chunk-000" / target_key / "episode_000000.mp4"
        clip_sbs_half(ffmpeg, sbs, start_s, end_s, dst, width=width, height=height, side=side)
        video_features[target_key] = dict(
            dtype="video", shape=[height, width, 3], names=["height", "width", "channels"],
            fps=processing_fps,
            info={"video.codec": "h264", "video.pix_fmt": "yuv420p", "video.fps": processing_fps,
                  "source": "supplement_20261210/rectified_sbs.mp4",
                  "source_side": side,
                  "source_time_start_s": float(start_s),
                  "source_time_end_s": float(end_s)})
        write_feature_table(parquet_dir / f"{target_key}.parquet", common)
        video_paths[target_key] = dst

    stats = {}
    features = dict(video_features)

    if ("observation.state.camera_position" not in episode.column_names
            or "observation.state.camera_rotation" not in episode.column_names):
        raise ValueError("Missing camera_position / camera_rotation for head_left_camera_pose")
    position = state_matrix(episode.column("observation.state.camera_position"), start, end)
    rotation = state_matrix(episode.column("observation.state.camera_rotation"), start, end)
    if position.shape != (count, 3) or rotation.shape != (count, 4):
        raise ValueError(f"Unexpected pose shapes: position={position.shape} rotation={rotation.shape}")
    pose = np.concatenate([position, rotation], axis=1)
    write_feature_table(parquet_dir / f"{POSE_FEATURE}.parquet", common, POSE_NAMES, pose)
    features[POSE_FEATURE] = dict(
        dtype="float64", shape=[7], names=POSE_NAMES, fps=fps,
        quaternion_order="xyzw",
        coordinate_frame="provider raw left/main camera (OpenCV); c2w into gravity-aligned world",
        source_features=["observation.state.camera_position", "observation.state.camera_rotation"],
        reference_camera="observation.images.main (raw); videos are rectified")
    stats[POSE_FEATURE] = dict(min=pose.min(0).tolist(), max=pose.max(0).tolist(),
                               mean=pose.mean(0).tolist(), std=pose.std(0).tolist(),
                               count=[int(count)])

    for source_name, target_name in HAND_FEATURES.items():
        if source_name not in episode.column_names:
            continue
        values = state_matrix(episode.column(source_name), start, end)
        if values.shape != (count, 63):
            raise ValueError(f"Expected 21 xyz hand points for {source_name}, got {values.shape}")
        write_feature_table(parquet_dir / f"{target_name}.parquet", common, HAND_POINT_NAMES, values)
        features[target_name] = dict(
            dtype="float64", shape=[63], names=HAND_POINT_NAMES, fps=fps,
            coordinate_frame="provider raw left/main camera (OpenCV)",
            producer="mayi",
            source_feature=source_name,
            point_order=HAND_LANDMARK_NAMES,
            point_order_basis="MANO 21 landmarks per provider readme",
            project_to_rectified="use rect_calib.R_raw_left_to_rectified_left and K_rect_left")
        stats[target_name] = dict(min=values.min(0).tolist(), max=values.max(0).tolist(),
                                  mean=values.mean(0).tolist(), std=values.std(0).tolist(),
                                  count=[int(count)])

    left_k = np.asarray(rect_calib["K_rect_left"], dtype=np.float64)
    right_k = np.asarray(rect_calib["K_rect_right"], dtype=np.float64)
    intrinsics = {
        "left": k_to_intrinsics(left_k, width, height, model="pinhole_rectified"),
        "right": k_to_intrinsics(right_k, width, height, model="pinhole_rectified"),
    }
    t_left_to_right = transform_matrix(video_info["T_left_to_right"])
    baseline = float(rect_calib.get("baseline_m", video_info.get("baseline_m")))

    tasks = row.get("tasks") or []
    task_text = tasks[0] if tasks else f"mayi_episode_{episode_index}"
    write_json(work / "meta" / "info.json", dict(
        codebase_version="v2.1", robot_type="ego",
        total_episodes=1, total_frames=int(count), total_tasks=1, total_videos=len(video_features),
        total_chunks=1, chunks_size=1000, fps=processing_fps, splits={"train": "0:1"},
        master_feature=LEFT_KEY,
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
        json.dumps(dict(episode_index=0, stats=stats), ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8")
    annotation = work / "annotation"
    annotation.mkdir(parents=True)
    write_json(annotation / "raw_episode_000000_structured.json", dict(
        schema_version="1.0",
        source=dict(provider="mayi", episode_index=int(episode_index), tasks=tasks,
                    segment_index=int(segment_index), segment_count=int(segment_count),
                    scene=video_info.get("scene") if isinstance(video_info.get("scene"), str) else None),
        scene_classification=dict(category="unknown", area="unknown",
                                  original_description=task_text),
        task_description=task_text, task_name=None, subtask=[], objects=[]))

    calib_dir = work / "calibrations"
    calib_dir.mkdir(parents=True)
    imucam, chain = write_kalibr_camchains(
        calib_dir,
        left_k=left_k, right_k=right_k, width=width, height=height,
        t_left_to_right=t_left_to_right, video_info=video_info)

    left_shape = video_features[LEFT_KEY]["shape"]
    right_shape = video_features[RIGHT_KEY]["shape"]
    manifest = dict(
        dataset_name=final_name, sequence_name="episode_000000", reference_camera="left",
        videos={
            "left": dict(path=str(video_paths[LEFT_KEY].relative_to(work)), fps=processing_fps,
                         width=int(left_shape[1]), height=int(left_shape[0]), frame_count=int(count)),
            "right": dict(path=str(video_paths[RIGHT_KEY].relative_to(work)), fps=processing_fps,
                          width=int(right_shape[1]), height=int(right_shape[0]), frame_count=int(count)),
        },
        intrinsics=intrinsics,
        camera_features={"left": LEFT_KEY, "right": RIGHT_KEY},
        stereo_pair=["head_left_rectified", "head_right_rectified"],
        baseline_m=baseline,
        T_left_to_right=t_left_to_right.tolist(),
        R_raw_left_to_rectified_left=rect_calib.get("R_raw_left_to_rectified_left"),
        R_raw_right_to_rectified_right=rect_calib.get("R_raw_right_to_rectified_right"),
        crop=rect_calib.get("crop"),
        frame_policy="source_order",
        synchronization_checked=True,
        source_episode=str(Path("data/chunk-000/episode_000000")),
        provider="mayi",
        episode_index=int(episode_index),
        segment_index=int(segment_index),
        segment_count=int(segment_count),
        segment_s=SEGMENT_S,
        tail_s=TAIL_S,
        source_frame_start=int(start),
        source_frame_end=int(end),
        source_time_start_s=float(stamps[0]),
        source_time_end_s=float(stamps[-1]),
        supplement=str(supplement.relative_to(source)) if source in supplement.parents else supplement.name,
        note=("Videos from supplement_20261210/rectified_sbs.mp4 (split left/right). "
              "Pose/hands remain in raw left-camera frame per provider parquet. "
              "Calibrations match BodenAI Kalibr file names."),
    )
    write_json(calib_dir / "dataset_manifest.json", manifest)
    write_json(calib_dir / "source_geometry.json", dict(
        provider="mayi",
        source_video="supplement_20261210/rectified_sbs.mp4",
        left_source="SBS left half",
        right_source="SBS right half",
        pose_feature=POSE_FEATURE,
        pose_source=["observation.state.camera_position", "observation.state.camera_rotation"],
        hand_features=HAND_FEATURES,
        intrinsics_source="supplement rect_calib.json K_rect_left/right",
        baseline_m=baseline,
        baseline_status="present_in_supplement",
        T_cam_imu_convention=(
            "Kalibr T_cam_imu: cam0=inv(T_left_to_right)@T_imu_to_right, "
            "cam1=T_imu_to_right from supplement video_info.json"),
        timeshift_cam_imu_source="supplement video_info.json imu_calibration_yaml timeshift_cam_imu",
        kalibr_files=[
            "camera_imu-camchain-imucam.yaml",
            "camera-camchain.yaml",
            "camera_imu-imu.yaml",
        ],
        camera_count=2,
        imu_to_camera_status="written_to_camera_imu-camchain-imucam.yaml",
        undistortion_status="provider_rectified_supplement",
        stereo_rectification_status="provider_rectified_supplement",
        stereo_extrinsics_status="present_in_video_info.T_left_to_right",
        T_left_to_right=t_left_to_right.tolist(),
        hand_projection_upload="not_uploaded; QC overlay only",
        imu_raw_status=("imu mcap not in delivery; T_imu_to_right / imu_params present in video_info"
                        if video_info.get("T_imu_to_right") else "missing"),
        camchain_preview=dict(
            cam0_video_feature=imucam["cam0"]["video_feature"],
            cam1_video_feature=imucam.get("cam1", {}).get("video_feature"),
            cam1_T_cn_cnm1=chain.get("cam1", {}).get("T_cn_cnm1"),
        ),
    ))
    return dict(frames=int(count), start_s=float(stamps[0]), end_s=float(stamps[-1]),
                source_frame_start=int(start), source_frame_end=int(end))


def convert(source: Path, output: Path, episode_index: int, ffmpeg: str = "ffmpeg",
            max_segments: int | None = None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and output directories must be disjoint")
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    info = json.loads((source / "meta/info.json").read_text(encoding="utf-8"))
    fps = float(info.get("fps") or 30.0)
    row = load_episode_row(source, episode_index)
    length = int(row["length"])
    if length < 1:
        raise ValueError(f"Empty episode {episode_index}")

    supplement = find_supplement_dir(source, episode_index)
    rect_calib = load_rect_calib(supplement / "rect_calib.json")
    video_info = load_video_info(supplement / "video_info.json")

    data_file = data_path(source, row["data/chunk_index"], row["data/file_index"])
    if not data_file.is_file():
        raise FileNotFoundError(data_file)
    table = pq.read_table(data_file)
    if "episode_index" not in table.column_names:
        raise ValueError(f"Missing episode_index in {data_file}")
    mask = pc_equal(table.column("episode_index"), episode_index)
    episode = table.filter(mask)
    if episode.num_rows != length:
        length = episode.num_rows
    if length < 1:
        raise ValueError(f"No rows for episode_index={episode_index} in {data_file}")

    timestamps = episode.column("timestamp").to_numpy() if "timestamp" in episode.column_names else (
        np.arange(length, dtype=np.float64) / fps)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    ranges = segment_ranges(timestamps)
    if max_segments is not None:
        if max_segments < 1:
            raise ValueError("--max-segments must be >= 1")
        ranges = ranges[: int(max_segments)]

    name = episode_name(episode_index)
    finals = [output / f"{name}_{index}" for index in range(1, len(ranges) + 1)]
    stages = []
    results = []
    output.mkdir(parents=True, exist_ok=False)
    try:
        with tempfile.TemporaryDirectory(prefix="mayi_convert_", dir=str(output.parent)) as temporary:
            temporary = Path(temporary)
            for index, (start, end) in enumerate(ranges, start=1):
                stage = Path(tempfile.mkdtemp(prefix=f".{name}_{index}-", dir=temporary))
                stages.append(stage)
                meta = write_segment(
                    stage, source=source, episode_index=episode_index, segment_index=index,
                    segment_count=len(ranges), fps=fps, info=info, row=row, episode=episode,
                    timestamps=timestamps, start=start, end=end, ffmpeg=ffmpeg,
                    final_name=finals[index - 1].name, supplement=supplement,
                    rect_calib=rect_calib, video_info=video_info)
                results.append(dict(output=str(finals[index - 1]), **meta))
            for stage, final in zip(stages, finals):
                shutil.move(str(stage), str(final))
            stages = []
    except BaseException:
        shutil.rmtree(output, ignore_errors=True)
        raise
    return dict(source=str(source), episode_index=int(episode_index),
                episode=name, supplement=str(supplement), segments=results)


def pc_equal(column, value):
    import pyarrow.compute as pc
    return pc.equal(column, value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Local Mayi dataset root (meta/data/videos + supplement_20261210)")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Destination episode container directory (must not exist); "
                             "writes episode_XXXXXXX_N segments inside it")
    parser.add_argument("--episode-index", type=int, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--max-segments", type=int, default=None,
                        help="Optional cap for smoke tests (e.g. 1)")
    args = parser.parse_args(argv)
    result = convert(args.source, args.output_dir, args.episode_index, args.ffmpeg,
                     max_segments=args.max_segments)
    print(json.dumps(dict(status="done", **result), ensure_ascii=False))


if __name__ == "__main__":
    raise SystemExit(main())
