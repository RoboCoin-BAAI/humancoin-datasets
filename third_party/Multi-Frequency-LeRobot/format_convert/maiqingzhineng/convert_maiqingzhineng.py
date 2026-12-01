"""Convert a Maiqingzhineng clip, session, or batch into HumanCoin datasets.

One ``stereo_1920x1200-*`` clip becomes one dataset. Source episodes are task
segments of that clip: they share one stereo video and one clip origin, so they
are published as a single episode with per-frame task indices.

Canonical names follow dataset_field_naming_rules.md. The provider videos are
already undistorted and stereo-rectified, so the copied views are published as
``observation.images.head_left_rectified`` and
``observation.images.head_right_rectified``. Fields that do not meet the
naming contracts stay under ``observation.source.*`` and are described in
``calibrations/source_geometry.json``. The 55-d provider MANO vector is not
written as ``observation.hand_*_mano`` (that name is the 157-d layout).

Example:
  python format_convert/maiqingzhineng/convert_maiqingzhineng.py \\
    --source "$HOME/data/maiqingzhineng/batch_0000001" \\
    --output-dir "$HOME/data/maiqingzhineng_humancoin/batch_0000001"
"""

import argparse
import copy
import hashlib
import importlib.util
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
from format_convert.field_naming import (
    CAMERA_OPTICAL_FRAME_CONVENTION,
    HAND_FEATURES,
    HAND_LANDMARK_NAMES,
    MOTION_FEATURES,
    image_feature,
)
spec = importlib.util.spec_from_file_location("mf_layout", REPO / "src/mf_lerobot/utils.py")
layout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout)

EYES = ("left", "right")
CAMERAS = {
    "left": image_feature("head_left_rectified"),
    "right": image_feature("head_right_rectified"),
}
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


def indexed_names(width):
    return [f"value_{index:03d}" for index in range(width)]


def as_matrix(values, rows, name):
    try:
        array = np.asarray(values)
    except ValueError as exc:
        raise ValueError(f"Ragged values in {name}") from exc
    if array.shape[0] != rows:
        raise ValueError(f"{name} has {array.shape[0]} rows, expected {rows}")
    if array.ndim == 1:
        array = array.reshape(rows, 1)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a vector or a matrix")
    return array


def require_finite(array, name):
    if not np.isfinite(array).all():
        raise ValueError(f"Non-finite values in {name}")
    return array


def column(table, name, rows, dtype):
    if name not in table.column_names:
        raise ValueError(f"Missing column {name}")
    return require_finite(as_matrix(table[name].to_pylist(), rows, name).astype(dtype, copy=False), name)


def strictly_increasing(values, name):
    if len(values) == 0 or np.any(np.diff(values) <= 0):
        raise ValueError(f"{name} must be strictly increasing")


def stats_of(array, count):
    values = np.asarray(array, dtype=np.float64)
    return dict(min=values.min(0).tolist(), max=values.max(0).tolist(),
                mean=values.mean(0).tolist(), std=values.std(0).tolist(), count=[count])


def read_tasks(path):
    table = pq.read_table(path)
    if "task" in table.column_names:
        labels = table["task"].to_pylist()
    elif "__index_level_0__" in table.column_names:
        labels = table["__index_level_0__"].to_pylist()
    else:
        raise ValueError("Task table has no task text column")
    indices = [int(value) for value in table["task_index"].to_pylist()]
    if sorted(indices) != list(range(len(indices))) or len(set(indices)) != len(indices):
        raise ValueError("Task indices must be unique and start at zero")
    ordered = [None] * len(indices)
    for index, label in zip(indices, labels):
        text = str(label).strip()
        if not text:
            raise ValueError("Empty task label")
        ordered[index] = text
    return ordered


def read_episodes(dataset, info):
    files = sorted((dataset / "meta/episodes").rglob("*.parquet"))
    if not files:
        raise ValueError("No episode metadata")
    video_keys = [info["camera_video_keys"][eye] for eye in EYES]
    columns = ["episode_index", "tasks", "length", "data/chunk_index", "data/file_index"]
    for key in video_keys:
        columns.extend(f"videos/{key}/{suffix}" for suffix in
                       ("chunk_index", "file_index", "from_timestamp", "to_timestamp"))
    rows = []
    for path in files:
        table = pq.read_table(path, columns=columns)
        rows.extend(table.to_pylist())
    rows.sort(key=lambda row: int(row["episode_index"]))
    if [int(row["episode_index"]) for row in rows] != list(range(len(rows))):
        raise ValueError("Episode indices must be consecutive from zero")
    if len(rows) != info["total_episodes"]:
        raise ValueError("Episode count does not match info.json")
    return rows


def dataset_directory(clip):
    root = clip / "build/lerobot/datasets"
    if not root.is_dir():
        raise ValueError(f"No built dataset under {clip}")
    found = sorted(path for path in root.iterdir() if (path / "meta/info.json").is_file())
    if len(found) != 1:
        raise ValueError(f"Expected one built dataset under {clip}, found {len(found)}")
    return found[0]


def load_clip(clip):
    dataset = dataset_directory(clip)
    info = json.loads((dataset / "meta/info.json").read_text(encoding="utf-8"))
    if info.get("video_storage") != "shared_original_copy":
        raise ValueError("Expected one shared stereo video per clip")
    if info.get("primary_camera") != "left":
        raise ValueError("Expected the left camera to be the primary camera")
    tasks = read_tasks(dataset / "meta/tasks.parquet")
    episodes = read_episodes(dataset, info)
    tolerance = float(info.get("video_timeline_tolerance_s", 1e-4))
    pieces = []
    videos = {}
    previous_end = None
    for episode in episodes:
        length = int(episode["length"])
        data_path = dataset / info["data_path"].format(
            chunk_index=int(episode["data/chunk_index"]),
            file_index=int(episode["data/file_index"]))
        table = pq.read_table(data_path)
        if table.num_rows != length or set(table["episode_index"].to_pylist()) != {int(episode["episode_index"])}:
            raise ValueError(f"Episode {episode['episode_index']} does not match its data file")
        local_time = column(table, "timestamp", length, np.float64).reshape(length)
        strictly_increasing(local_time, f"episode {episode['episode_index']} timestamp")
        if abs(float(local_time[0])) > tolerance:
            raise ValueError("Episode timestamps must restart at zero")
        task_ids = column(table, "task_index", length, np.int64).reshape(length)
        if np.any((task_ids < 0) | (task_ids >= len(tasks))):
            raise ValueError("Task index is outside the task table")
        episode_tasks = [str(task) for task in episode["tasks"]]
        if any(tasks[int(index)] not in episode_tasks for index in set(task_ids.tolist())):
            raise ValueError("Row task does not match the episode task list")
        state = column(table, "observation.state", length, np.float64)
        action = column(table, "action", length, np.float64)
        if state.shape[1] != action.shape[1]:
            raise ValueError("State and action widths differ")
        if length > 1 and not np.allclose(action[:-1], state[1:], atol=1e-5):
            raise ValueError("Action is not the next state inside the episode")
        if not np.allclose(action[-1], state[-1], atol=1e-5):
            raise ValueError("The last action frame does not repeat the current state")
        piece = dict(
            timestamp_offset=None,
            local_time=local_time,
            task_ids=task_ids,
            state=state,
            action=action,
            source_frame=column(table, "source_frame_index", length, np.int64).reshape(length),
            head=column(table, "obs_head_pose", length, np.float64),
            rgb_time=column(table, "obs_rgb_timestamps_ns", length, np.int64),
            presence=column(table, "presence", length, np.int64),
            quality=column(table, "observation.quality", length, np.float64),
            quality_source=column(table, "observation.quality_source", length, np.int64),
        )
        for eye in EYES:
            piece[f"{eye}_points"] = column(table, f"{eye}.obs_keypoints", length, np.float64)
            piece[f"{eye}_wrist"] = column(table, f"{eye}.obs_wrist_pose", length, np.float64)
            piece[f"{eye}_ee"] = column(table, f"{eye}.obs_ee_pose", length, np.float64)
            piece[f"{eye}_gripper"] = column(table, f"{eye}.obs_gripper_pose", length, np.float64)
            piece[f"{eye}_mano"] = column(table, f"{eye}.mano", length, np.float64)
            key = info["camera_video_keys"][eye]
            video = dataset / info["video_path"].format(
                video_key=key,
                chunk_index=int(episode[f"videos/{key}/chunk_index"]),
                file_index=int(episode[f"videos/{key}/file_index"]))
            start = float(episode[f"videos/{key}/from_timestamp"])
            end = float(episode[f"videos/{key}/to_timestamp"])
            if end <= start:
                raise ValueError("Video interval is empty")
            videos.setdefault(eye, video)
            if videos[eye] != video:
                raise ValueError(f"Episodes do not share one {eye} video")
            if eye == "right" and (
                    abs(start - piece["video_start"]) > tolerance or abs(end - piece["video_end"]) > tolerance):
                raise ValueError("Left and right video intervals differ")
            piece["video_start"] = start
            piece["video_end"] = end
        if previous_end is not None and abs(piece["video_start"] - previous_end) > tolerance:
            raise ValueError("Shared video intervals are not contiguous")
        previous_end = piece["video_end"]
        pieces.append(piece)

    count = sum(int(episode["length"]) for episode in episodes)
    if count != info["total_frames"] or count == 0:
        raise ValueError("Frame count does not match info.json")
    source_frames = np.concatenate([piece["source_frame"] for piece in pieces])
    if source_frames.tolist() != list(range(count)):
        raise ValueError("source_frame_index is not a contiguous clip timeline")
    timestamps = np.concatenate([
        piece["video_start"] + piece["local_time"] for piece in pieces])
    strictly_increasing(timestamps, "clip timestamp")
    merged = dict(info=info, dataset=dataset, tasks=tasks, count=count, timestamps=timestamps,
                  videos=videos, task_ids=np.concatenate([piece["task_ids"] for piece in pieces]))
    for name in ("state", "action", "head", "rgb_time", "presence", "quality", "quality_source"):
        merged[name] = np.concatenate([piece[name] for piece in pieces])
    for eye in EYES:
        for suffix in ("points", "wrist", "ee", "gripper", "mano"):
            key = f"{eye}_{suffix}"
            merged[key] = np.concatenate([piece[key] for piece in pieces])
    return merged


def validate_geometry(clip):
    """Check the contracts required before publishing canonical feature names."""
    head = clip["head"]
    if head.shape[1] != 7:
        raise ValueError("Expected a 7-d head pose")
    quat_norm = np.linalg.norm(head[:, 3:], axis=1)
    if np.max(np.abs(quat_norm - 1)) > 1e-3:
        raise ValueError("Head pose quaternion is not a unit xyzw quaternion")
    origin = np.array([0.0, 0.0, 0.0, 1.0])
    if np.linalg.norm(head[0, :3]) > 1e-3 or abs(float(np.dot(head[0, 3:], origin))) < 0.999:
        raise ValueError("Frame 0 is not the clip head-pose origin")
    for eye in EYES:
        points = clip[f"{eye}_points"]
        wrist = clip[f"{eye}_wrist"]
        if points.shape[1] != 63 or wrist.shape[1] != 7:
            raise ValueError(f"Unexpected {eye} hand feature width")
        if np.max(np.abs(np.linalg.norm(wrist[:, 3:], axis=1) - 1)) > 1e-3:
            raise ValueError(f"{eye} wrist quaternion is not a unit xyzw quaternion")
        landmarks = points.reshape(clip["count"], 21, 3)
        if not np.allclose(landmarks[:, 0], wrist[:, :3], atol=1e-5):
            raise ValueError(f"{eye} wrist translation does not match landmark 0")
        if clip[f"{eye}_mano"].shape[1] != 55:
            raise ValueError(f"{eye} MANO vector is not the provider 55-d layout")
        if clip[f"{eye}_gripper"].shape[1] != 7:
            raise ValueError(f"{eye} gripper pose is not 7-d")
    return {eye: bool(np.allclose(clip[f"{eye}_ee"], clip[f"{eye}_wrist"], atol=1e-5)) for eye in EYES}


def video_description(path, ffprobe):
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames,width,height,codec_name,pix_fmt",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"ffprobe failed for {path}")
    stream = json.loads(result.stdout)["streams"][0]
    return dict(frames=int(stream["nb_read_frames"]), width=int(stream["width"]),
                height=int(stream["height"]), codec=stream["codec_name"], pix_fmt=stream["pix_fmt"])


def write_numeric(path, timestamps, values, names):
    columns = {"timestamp": pa.array(timestamps), "episode_index": pa.array(np.zeros(len(timestamps), dtype=np.int64))}
    for index, name in enumerate(names):
        columns[name] = pa.array(values[:, index])
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path)


def task_segments(task_ids, timestamps, tasks, fps):
    segments = []
    start = 0
    count = len(task_ids)
    for index in range(1, count + 1):
        if index != count and task_ids[index] == task_ids[start]:
            continue
        end_s = float(timestamps[index]) if index < count else float(timestamps[-1]) + 1.0 / fps
        label = tasks[int(task_ids[start])]
        segments.append(dict(
            start_s=float(timestamps[start]), end_s=end_s, arm=None,
            action=[], object=None, destination=None, spatial_relation=None,
            contribution=None, progress=None, hands_visible=None, hands_wearing=None,
            text=label))
        start = index
    return segments


def structured_annotation(clip_dir, dataset, output, segments, timestamps):
    raw = (dataset / "meta/tasks.parquet").read_bytes()
    marks = clip_dir / "annotations/legacy_slice_marks.json"
    return dict(
        schema_version="1.0", episode_dir=str(output / "data/chunk-000/episode_000000"),
        source=dict(file=str(dataset / "meta/tasks.parquet"), sha256=hashlib.sha256(raw).hexdigest()),
        timesteps_s=sorted({time for row in segments for time in (row["start_s"], row["end_s"])}),
        finish_reason=None, objects=[], scene=None, subtask=segments,
        task_description="\n".join(dict.fromkeys(row["text"] for row in segments)) or None,
        task_name=None, key_events=[], state_changes=[], tasks=[], scene_graph=[], recovery=[],
        instruction_variants=[], data_issues=[], viewpoint=None, performance_review=None,
        actions=dict(vocabulary=[]),
        scene_classification=dict(category="unknown", area="unknown", original_description=None),
        annotation_provenance=dict(
            provider="maiqingzhineng",
            action_extraction="source task text preserved; no English verb or taxonomy inference",
            legacy_slice_marks=json.loads(marks.read_text(encoding="utf-8")) if marks.is_file() else None,
            timeline="video from_timestamp plus the episode-local timestamp; source episodes are task segments"))


def source_geometry(info, cameras, ee_duplicates):
    provenance = info.get("conversion_provenance", {})
    runtime = provenance.get("mano_runtime", {})
    return dict(
        provider="maiqingzhineng",
        cameras=cameras,
        optical_frame=CAMERA_OPTICAL_FRAME_CONVENTION,
        coordinate_reference=info.get("coordinate_reference"),
        slam_convention=provenance.get("slam_convention"),
        camera_extrinsic_convention=info.get("camera_extrinsic_convention"),
        extrinsic_formula=cameras.get("extrinsic_convention"),
        unit_assumption=provenance.get("unit_assumption"),
        head_pose=dict(
            feature=MOTION_FEATURES["relative_head_pose"],
            source_feature="obs_head_pose",
            layout="x,y,z,qx,qy,qz,qw",
            quaternion_order="xyzw",
            frame="original left camera at frame 0 of this clip",
            alignment="not aligned to a dataset-wide world frame"),
        hand_points=dict(
            features=[HAND_FEATURES["left_points"], HAND_FEATURES["right_points"]],
            source_features=["left.obs_keypoints", "right.obs_keypoints"],
            point_order=HAND_LANDMARK_NAMES,
            point_order_basis="provider MANO joint_map order, equal to the canonical 21-landmark order",
            joint_map=runtime.get("joint_map"),
            frame="original left camera at frame 0 of this clip",
            unit="meters",
            wrist_translation_semantics=info.get("wrist_translation_semantics")),
        wrist_pose=dict(
            features=["observation.source.left_wrist_pose", "observation.source.right_wrist_pose"],
            layout="x,y,z,qx,qy,qz,qw",
            quaternion_order="xyzw",
            note="translation duplicates landmark 0; rotation was not rewritten as 157-d MANO"),
        end_effector_pose=dict(
            omitted_because_identical_to_wrist=ee_duplicates,
            source_features=["left.obs_ee_pose", "right.obs_ee_pose"]),
        mano=dict(
            published=False,
            width=55,
            reason="provider 55-d vector is not the 157-d MANO layout and is not copied"),
        action=dict(
            published=False,
            reason="provider next-state vector is not copied"),
        quality=dict(
            published=False,
            reason="provider quality, quality_source and presence are not copied"),
        videos="provider undistorted stereo-rectified views copied without re-encoding")


def require_provider_rectified(cameras):
    """Use rectified feature names only when the provider already delivered them."""
    provenance = str(cameras.get("intrinsics_provenance", "")).lower()
    if "rectified" not in provenance:
        raise ValueError("Provider intrinsics do not describe a rectified canvas")
    for eye in EYES:
        camera = cameras["cameras"][eye]
        if camera.get("model") != "pinhole":
            raise ValueError(f"{eye} camera is not a pinhole model")
        if any(key in camera for key in ("distortion", "distortion_coeffs", "k1", "k2", "k3", "p1", "p2")):
            raise ValueError(f"{eye} camera still carries distortion parameters")


def convert(clip, output, ffprobe="ffprobe"):
    clip, output = Path(clip).resolve(), Path(output).resolve()
    if clip == output or clip in output.parents or output in clip.parents:
        raise ValueError("Source and output directories must be disjoint")
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    recording = load_clip(clip)
    ee_duplicates = validate_geometry(recording)
    info = recording["info"]
    cameras = json.loads((recording["dataset"] / "cameras.json").read_text(encoding="utf-8"))
    require_provider_rectified(cameras)
    count = recording["count"]
    timestamps = recording["timestamps"]
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
    try:
        data = stage / "data/chunk-000/episode_000000"
        data.mkdir(parents=True)
        features, stats = {}, {}
        probed = {}
        for eye, key in CAMERAS.items():
            target = stage / layout.DEFAULT_VIDEO_PATH.format(
                episode_chunk=0, episode_index=0, video_key=key)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(recording["videos"][eye], target)
            probed[eye] = video_description(target, ffprobe)
            if probed[eye]["frames"] != count:
                raise ValueError(f"{eye} video has {probed[eye]['frames']} frames, data has {count}")
            source_key = info["camera_video_keys"][eye]
            feature = copy.deepcopy(info["features"][source_key])
            if feature.get("shape") != [probed[eye]["height"], probed[eye]["width"], 3]:
                raise ValueError(f"{eye} video resolution does not match the dataset feature")
            feature["fps"] = info["fps"]
            feature["info"] = feature.pop("video_info", {})
            feature["info"].update({"video.codec": probed[eye]["codec"], "video.pix_fmt": probed[eye]["pix_fmt"]})
            pq.write_table(pa.table({"timestamp": pa.array(timestamps),
                                     "episode_index": pa.array(np.zeros(count, dtype=np.int64))}),
                           data / (key + ".parquet"))
            features[key] = feature

        numeric = [
            (HAND_FEATURES["left_points"], recording["left_points"], POINT_NAMES, dict(
                coordinate_frame="original_left_camera_at_frame_0", unit="meters",
                point_order=HAND_LANDMARK_NAMES, producer="maiqingzhineng",
                source_feature="left.obs_keypoints")),
            (HAND_FEATURES["right_points"], recording["right_points"], POINT_NAMES, dict(
                coordinate_frame="original_left_camera_at_frame_0", unit="meters",
                point_order=HAND_LANDMARK_NAMES, producer="maiqingzhineng",
                source_feature="right.obs_keypoints")),
            (MOTION_FEATURES["relative_head_pose"], recording["head"], POSE_NAMES, dict(
                quaternion_order="xyzw", coordinate_frame="original_left_camera_at_frame_0",
                source_feature="obs_head_pose",
                alignment="clip origin only; not a dataset-wide world frame")),
            ("observation.source.left_wrist_pose", recording["left_wrist"], POSE_NAMES, dict(
                quaternion_order="xyzw", source_feature="left.obs_wrist_pose",
                translation="duplicates hand_left wrist landmark")),
            ("observation.source.right_wrist_pose", recording["right_wrist"], POSE_NAMES, dict(
                quaternion_order="xyzw", source_feature="right.obs_wrist_pose",
                translation="duplicates hand_right wrist landmark")),
            ("observation.source.left_gripper_pose", recording["left_gripper"], indexed_names(7), dict(
                source_feature="left.obs_gripper_pose", layout_status="unconfirmed; not a unit quaternion")),
            ("observation.source.state", recording["state"], indexed_names(recording["state"].shape[1]), dict(
                source_feature="observation.state", state_schema=info.get("state_schema"))),
            ("observation.source.rgb_timestamp_ns", recording["rgb_time"], ["timestamp_ns"], dict(
                source_feature="obs_rgb_timestamps_ns", unit="nanoseconds")),
        ]
        for eye, duplicated in ee_duplicates.items():
            if not duplicated:
                numeric.append((f"observation.source.{eye}_ee_pose", recording[f"{eye}_ee"], POSE_NAMES, dict(
                    source_feature=f"{eye}.obs_ee_pose", layout_status="differs from wrist pose")))
        for key, values, names, extra in numeric:
            if values.shape[1] != len(names):
                raise ValueError(f"Name count does not match {key}")
            write_numeric(data / (key + ".parquet"), timestamps, values, names)
            features[key] = dict(dtype=str(values.dtype), shape=[len(names)], names=names, fps=info["fps"], **extra)
            stats[key] = stats_of(values, count)

        index = dict(timestamp=pa.array(timestamps), episode_index=pa.array(np.zeros(count, dtype=np.int64)),
                     frame_index=pa.array(np.arange(count)), index=pa.array(np.arange(count)),
                     task_index=pa.array(recording["task_ids"]))
        pq.write_table(pa.table(index), data / "master_index.parquet")
        converted = layout.create_empty_dataset_info(
            info["fps"], {**features, **layout.DEFAULT_FEATURES},
            master_feature=CAMERAS["left"], robot_type=info.get("robot_type"))
        converted.update(total_episodes=1, total_frames=count, total_tasks=len(recording["tasks"]),
                         total_videos=2, splits={"train": "0:1"})
        write_json(stage / "meta/info.json", converted)
        episode = dict(episode_index=0, tasks=recording["tasks"], length=count)
        (stage / "meta/episodes.jsonl").write_text(json.dumps(episode, ensure_ascii=False) + "\n", encoding="utf-8")
        (stage / "meta/tasks.jsonl").write_text("".join(
            json.dumps(dict(task_index=index, task=text), ensure_ascii=False) + "\n"
            for index, text in enumerate(recording["tasks"])), encoding="utf-8")
        (stage / "meta/episodes_stats.jsonl").write_text(
            json.dumps(dict(episode_index=0, stats=jsonable(stats)), allow_nan=False) + "\n", encoding="utf-8")
        segments = task_segments(recording["task_ids"], timestamps, recording["tasks"], info["fps"])
        write_json(stage / "annotation/raw_episode_000000_structured.json",
                   structured_annotation(clip, recording["dataset"], output, segments, timestamps))
        translation = np.asarray(cameras["T_left_right"], dtype=float)[:3, 3]
        manifest = dict(
            dataset_name=clip.name, sequence_name="episode_000000", reference_camera="left",
            videos={}, intrinsics={},
            extrinsics={"T_left_right": cameras["T_left_right"],
                        "convention": cameras.get("extrinsic_convention"),
                        "baseline_m": float(np.linalg.norm(translation))},
            camera_features={}, stereo_pair=["head_left_rectified", "head_right_rectified"],
            frame_policy="source_order", synchronization_checked=False,
            source_episode=str(output / "data/chunk-000/episode_000000"))
        for eye, key in CAMERAS.items():
            camera = cameras["cameras"][eye]
            manifest["intrinsics"][eye] = dict(
                fx=camera["fx"], fy=camera["fy"], cx=camera["cx"], cy=camera["cy"],
                width=camera["width"], height=camera["height"], model=camera.get("model"))
            manifest["camera_features"][eye] = key
            manifest["videos"][eye] = dict(
                path=str(output / layout.DEFAULT_VIDEO_PATH.format(
                    episode_chunk=0, episode_index=0, video_key=key)),
                fps=info["fps"], width=probed[eye]["width"], height=probed[eye]["height"],
                frame_count=count, codec=probed[eye]["codec"])
        write_json(stage / "calibrations/dataset_manifest.json", manifest)
        write_json(stage / "calibrations/cameras.json", cameras)
        write_json(stage / "calibrations/source_geometry.json",
                   source_geometry(info, cameras, ee_duplicates))
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage)
        raise
    return dict(output=str(output), frames=count, tasks=len(recording["tasks"]), features=len(features))


def clip_directories(path):
    if not path.is_dir():
        return []
    return sorted(child for child in path.iterdir()
                  if child.is_dir() and not child.name.startswith(".")
                  and (child / "build/lerobot/datasets").is_dir())


def conversion_jobs(source):
    """Return (clip, output relative path or None when output-dir is the dataset)."""
    if (source / "build/lerobot/datasets").is_dir():
        return [(source, None)]
    clips = clip_directories(source)
    if clips:
        return [(clip, clip.name) for clip in clips]
    jobs = []
    if source.is_dir():
        for session in sorted(source.iterdir()):
            if not session.is_dir() or session.name.startswith("."):
                continue
            jobs.extend((clip, Path(session.name) / clip.name) for clip in clip_directories(session))
    if not jobs:
        raise ValueError(f"No Maiqingzhineng clips found in {source}")
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args()
    jobs = conversion_jobs(args.source.resolve())
    single = len(jobs) == 1 and jobs[0][1] is None
    failed = 0
    for clip, relative in jobs:
        output = args.output_dir if relative is None else args.output_dir / relative
        try:
            print(json.dumps(convert(clip, output, args.ffprobe), ensure_ascii=False), flush=True)
        except Exception as error:
            failed += 1
            print(f"Failed {clip}: {error}", file=sys.stderr, flush=True)
            if single:
                raise
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
