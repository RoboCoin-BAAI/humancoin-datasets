"""Convert one Mayi episode from a local dataset mirror into HumanCOIN segments.

Source is the Mayi LeRobot v3.0 root (``meta/``, ``data/``, ``videos/``).
``observation.images.main`` is published as ``observation.images.head_left_rectified``
(annotation input). ``observation.images.head_right`` maps to
``observation.images.head_right_rectified``.

Videos are **copied/segmented as-is** (no local undistortion). Stereo
rectification is **not** applied: Mayi source has no left↔right extrinsics
(R/T / baseline). Hand projection overlays are QC-only and are never uploaded.

Field mapping (Jingdong / naming-rules aligned):
- ``camera_position`` + ``camera_rotation`` → ``observation.head_left_camera_pose`` (7D)
- ``hand_left_cam`` / ``hand_right_cam`` → ``observation.raw_hand_*_points``
- ``camera_intrinsics`` → ``calibrations/dataset_manifest.json`` (not a parquet feature)

Long recordings are split like aiouszhineng: 120 s segments, with a trailing
piece shorter than 30 s appended to the previous segment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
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


CAMERA_MAP = {
    "observation.images.main": "observation.images.head_left_rectified",
    "observation.images.head_right": "observation.images.head_right_rectified",
}
POSE_FEATURE = "observation.head_left_camera_pose"
POSE_NAMES = ["x", "y", "z", "qx", "qy", "qz", "qw"]
HAND_FEATURES = {
    "observation.state.hand_left_cam": "observation.raw_hand_left_points",
    "observation.state.hand_right_cam": "observation.raw_hand_right_points",
}
HAND_POINT_NAMES = [f"{joint}_{axis}" for joint in HAND_LANDMARK_NAMES for axis in ("x", "y", "z")]
SEGMENT_S = 120.0
TAIL_S = 30.0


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


def video_path(source: Path, key: str, chunk_index: int, file_index: int) -> Path:
    return (source / "videos" / key /
            f"chunk-{int(chunk_index):03d}" / f"file-{int(file_index):03d}.mp4")


def data_path(source: Path, chunk_index: int, file_index: int) -> Path:
    return source / "data" / f"chunk-{int(chunk_index):03d}" / f"file-{int(file_index):03d}.parquet"


def clip_video(ffmpeg: str, source: Path, start_s: float, end_s: float, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.001, float(end_s) - float(start_s))
    command = [
        ffmpeg, "-y", "-ss", f"{float(start_s):.6f}", "-i", str(source),
        "-t", f"{duration:.6f}", "-c", "copy", "-avoid_negative_ts", "make_zero",
        str(output),
    ]
    completed = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace")
    if completed.returncode or not output.is_file() or output.stat().st_size <= 0:
        command = [
            ffmpeg, "-y", "-ss", f"{float(start_s):.6f}", "-i", str(source),
            "-t", f"{duration:.6f}", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "18", "-an", str(output),
        ]
        completed = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace")
        if completed.returncode or not output.is_file() or output.stat().st_size <= 0:
            raise RuntimeError(f"ffmpeg failed for {source}: {completed.stderr[-1000:]}")


def segment_time_span(timestamps: np.ndarray, start: int, end: int, fps: float):
    start_s = float(timestamps[start])
    if end < len(timestamps):
        end_s = float(timestamps[end])
    else:
        end_s = float(timestamps[-1]) + (1.0 / float(fps))
    if end_s <= start_s:
        raise ValueError(f"Non-positive segment duration: start={start_s} end={end_s}")
    return start_s, end_s


def state_matrix(column, start: int, end: int):
    values = np.asarray(column.slice(start, end - start).to_pylist(), dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    return values


def load_camera_models(source: Path) -> dict:
    path = source / "meta" / "camera_models.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def intrinsics_from_model(model: dict) -> dict:
    return dict(
        fx=float(model["fx"]), fy=float(model["fy"]),
        cx=float(model["cx"]), cy=float(model["cy"]),
        width=int(model["width"]), height=int(model["height"]),
        model=str(model.get("model") or "KB"),
        distortion_coeffs=[float(model[name]) for name in ("k1", "k2", "k3", "k4")
                           if name in model],
    )


def resolve_intrinsics(source: Path, episode_index: int, episode, start: int, info: dict) -> dict:
    """Prefer per-episode camera_models.json; fall back to left K from parquet."""
    models = load_camera_models(source)
    entry = models.get(str(int(episode_index))) or models.get(int(episode_index)) if models else None
    intrinsics = {}
    if isinstance(entry, dict):
        left = entry.get("observation.images.main")
        right = entry.get("observation.images.head_right")
        if left:
            intrinsics["left"] = intrinsics_from_model(left)
        if right:
            intrinsics["right"] = intrinsics_from_model(right)
    if "left" not in intrinsics and "observation.state.camera_intrinsics" in episode.column_names:
        matrix = state_matrix(episode.column("observation.state.camera_intrinsics"), start, start + 1)[0]
        if matrix.size != 9:
            raise ValueError(f"Expected 3x3 intrinsics, got shape {matrix.shape}")
        matrix = matrix.reshape(3, 3)
        shape = list((info.get("features") or {}).get("observation.images.main", {}).get("shape")
                     or [1200, 1920, 3])
        intrinsics["left"] = dict(
            fx=float(matrix[0, 0]), fy=float(matrix[1, 1]),
            cx=float(matrix[0, 2]), cy=float(matrix[1, 2]),
            width=int(shape[1]), height=int(shape[0]),
            model="pinhole_from_parquet_K", distortion_coeffs=[])
    if "left" not in intrinsics:
        raise ValueError(f"Missing left intrinsics for episode {episode_index}")
    return intrinsics


def write_feature_table(path: Path, common: dict, names: list[str] | None = None,
                        values: np.ndarray | None = None):
    columns = dict(common)
    if names:
        if values is None:
            raise ValueError(f"Missing values for {path.name}")
        columns.update({name: pa.array(values[:, index]) for index, name in enumerate(names)})
    pq.write_table(pa.table(columns), path)


def write_segment(work: Path, *, source: Path, episode_index: int, segment_index: int,
                  segment_count: int, fps: float, info: dict, row: dict, episode,
                  timestamps: np.ndarray, start: int, end: int, video_sources: dict,
                  ffmpeg: str, final_name: str):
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
        video_start = float(row[f"videos/{source_key}/from_timestamp"]) + start_s
        video_end = float(row[f"videos/{source_key}/from_timestamp"]) + end_s
        dst = work / "videos" / "chunk-000" / target_key / "episode_000000.mp4"
        clip_video(ffmpeg, src, video_start, video_end, dst)
        shape = list((info.get("features") or {}).get(source_key, {}).get("shape") or [1200, 1920, 3])
        height, width = int(shape[0]), int(shape[1])
        video_features[target_key] = dict(
            dtype="video", shape=[height, width, 3], names=["height", "width", "channels"], fps=fps,
            info={"video.codec": "h264", "video.pix_fmt": "yuv420p", "video.fps": fps,
                  "source_key": source_key, "source_time_start_s": video_start,
                  "source_time_end_s": video_end})
        write_feature_table(parquet_dir / f"{target_key}.parquet", common)
        video_paths[target_key] = dst

    stats = {}
    features = dict(video_features)

    # Left-camera pose: position(3) + rotation(4) → 7D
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
        quaternion_order_status="assumed; provider convention unconfirmed",
        coordinate_frame="provider left/main camera pose; world/camera transform direction unconfirmed",
        source_features=["observation.state.camera_position", "observation.state.camera_rotation"],
        reference_camera="observation.images.main")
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
            coordinate_frame="provider left/main camera",
            producer="mayi",
            source_feature=source_name,
            point_order=HAND_LANDMARK_NAMES,
            point_order_basis="assumed canonical 21-landmark order; provider confirmation pending")
        stats[target_name] = dict(min=values.min(0).tolist(), max=values.max(0).tolist(),
                                  mean=values.mean(0).tolist(), std=values.std(0).tolist(),
                                  count=[int(count)])

    intrinsics = resolve_intrinsics(source, episode_index, episode, start, info)
    left_shape = video_features["observation.images.head_left_rectified"]["shape"]
    right_shape = video_features["observation.images.head_right_rectified"]["shape"]

    tasks = row.get("tasks") or []
    task_text = tasks[0] if tasks else f"mayi_episode_{episode_index}"
    write_json(work / "meta" / "info.json", dict(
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
        json.dumps(dict(episode_index=0, stats=stats), ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8")
    annotation = work / "annotation"
    annotation.mkdir(parents=True)
    write_json(annotation / "raw_episode_000000_structured.json", dict(
        schema_version="1.0",
        source=dict(provider="mayi", episode_index=int(episode_index), tasks=tasks,
                    segment_index=int(segment_index), segment_count=int(segment_count)),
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
        camera_features={"left": left_key, "right": right_key},
        stereo_pair=["head_left_rectified", "head_right_rectified"],
        frame_policy="source_order",
        synchronization_checked=False,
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
        note=("Videos copied/segmented without local undistortion or stereo rectification. "
              "Source lacks left↔right extrinsics (R/T). head_*_rectified is HumanCOIN naming; "
              "hand overlays are QC-only."),
    )
    write_json(work / "calibrations" / "dataset_manifest.json", manifest)
    write_json(work / "calibrations" / "source_geometry.json", dict(
        source_video="mayi provider stereo; segmented with ffmpeg copy, no local remap",
        left_source_key="observation.images.main",
        right_source_key="observation.images.head_right",
        pose_feature=POSE_FEATURE,
        pose_source=["observation.state.camera_position", "observation.state.camera_rotation"],
        hand_features=HAND_FEATURES,
        intrinsics_source="meta/camera_models.json when present else parquet camera_intrinsics",
        baseline_m=None,
        baseline_status="missing; not present in Mayi source metadata",
        undistortion_status="not_applied_by_local_pipeline",
        stereo_rectification_status="not_applied_missing_left_right_extrinsics",
        rectification_status=(
            "not_applied; stereo rectify needs right-from-left R/T which source does not provide"),
        stereo_extrinsics_status=(
            "missing_in_source: need one relative extrinsic, conventionally "
            "right_from_left rotation R (3x3) and translation T in meters"),
        hand_projection_upload="not_uploaded; QC overlay only",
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

    video_sources = {}
    for source_key in CAMERA_MAP:
        chunk = row[f"videos/{source_key}/chunk_index"]
        file_index = row[f"videos/{source_key}/file_index"]
        src = video_path(source, source_key, chunk, file_index)
        if not src.is_file():
            raise FileNotFoundError(src)
        video_sources[source_key] = src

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
                    timestamps=timestamps, start=start, end=end, video_sources=video_sources,
                    ffmpeg=ffmpeg, final_name=finals[index - 1].name)
                results.append(dict(output=str(finals[index - 1]), **meta))
            for stage, final in zip(stages, finals):
                shutil.move(str(stage), str(final))
            stages = []
    except BaseException:
        shutil.rmtree(output, ignore_errors=True)
        raise
    return dict(source=str(source), episode_index=int(episode_index),
                episode=name, segments=results)


def pc_equal(column, value):
    import pyarrow.compute as pc
    return pc.equal(column, value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Local Mayi dataset root (meta/data/videos)")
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
