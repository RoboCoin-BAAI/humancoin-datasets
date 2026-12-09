"""Convert an aiouszhineng episode or batch into per-feature HumanCoin datasets."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from format_convert.aiou.stereo import LEFT_ID, RIGHT_ID, _sensor_map, calibration
from format_convert.field_naming import MOTION_FEATURES, image_feature

spec = importlib.util.spec_from_file_location("mf_layout", REPO / "src/mf_lerobot/utils.py")
layout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout)

CAMERAS = {
    LEFT_ID: image_feature("head_left_rectified"),
    RIGHT_ID: image_feature("head_right_rectified"),
}
GRIPPERS = {
    "Left_Gripper_IntegratedPose": "observation.source.Left_Gripper_IntegratedPose",
    "Right_Gripper_IntegratedPose": "observation.source.Right_Gripper_IntegratedPose",
}
MAX_SAMPLE_GAP_S = 0.05
SEGMENT_S = 120.0
TAIL_S = 30.0
IMU_ID = "Head_IMU"
IMU_COLUMNS = ["ax", "ay", "az", "gx", "gy", "gz"]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def topic(sensor_id, suffix):
    return f"/sensor/{sensor_id}/{suffix}"


def stamp_of(message):
    header = message.header.stamp
    return float(header.sec) + float(header.nanosec) * 1e-9


def iter_messages(bag, topic_name):
    with Path(bag).open("rb") as handle:
        reader = make_reader(handle, decoder_factories=[DecoderFactory()])
        yield from reader.iter_decoded_messages(topics=[topic_name])


RAW_NAMES = {LEFT_ID: "head_left", RIGHT_ID: "head_right"}


def check_feature_names(features):
    """Rectified head stereo uses the names depth estimation reads."""
    images = {key for key in features if key.startswith("observation.images.")}
    expected = set(CAMERAS.values())
    if images != expected:
        raise ValueError(f"Video features {sorted(images)} must be {sorted(expected)}")
    for key, spec in features.items():
        if key in expected and spec.get("dtype") != "video":
            raise ValueError(f"{key} must be a video feature")
        if key.startswith("observation.raw_") and not key.startswith("observation.raw_hand_"):
            raise ValueError(f"Original points must be named observation.raw_hand_*: {key}")


def _run_ffmpeg(command, log):
    with log.open("wb") as errors:
        completed = subprocess.run(command, stderr=errors)
    if completed.returncode != 0:
        detail = log.read_text(encoding="utf-8", errors="replace").strip()
        log.unlink(missing_ok=True)
        raise RuntimeError(detail or f"ffmpeg failed: {command[0]}")
    log.unlink(missing_ok=True)


def extract_videos(bag, raw_dir, stereo, ffmpeg):
    """Remux each head stream to an mp4 before undistortion."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    videos, stamps = {}, {}
    width, height = stereo["input_size"]
    for sensor_id, name in RAW_NAMES.items():
        target = raw_dir / f"{name}.mp4"
        stamps[sensor_id] = _write_source_video(
            bag, sensor_id, target, ffmpeg, stereo["fps"], width, height)
        videos[sensor_id] = target
    return videos, stamps


def _write_source_video(bag, sensor_id, target, ffmpeg, fps, width, height):
    times = []
    annex = target.with_suffix(".h264")
    log = target.with_suffix(".encode.log")
    handle = None
    process = None
    try:
        for _, _, _, message in iter_messages(bag, topic(sensor_id, "image/compressed")):
            kind = str(getattr(message, "format", "")).lower()
            payload = bytes(message.data)
            if not times:
                if kind == "h264":
                    handle = annex.open("wb")
                elif kind in {"jpeg", "mjpeg"}:
                    process = _encoder(target, width, height, fps, ffmpeg, log)
                else:
                    raise ValueError(f"Unsupported video format for {sensor_id}: {kind or 'missing'}")
            if handle is not None:
                if kind != "h264":
                    raise ValueError(f"{sensor_id} mixed a non-H.264 frame into the stream")
                handle.write(payload)
            else:
                frame = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
                if frame is None or frame.shape[:2] != (height, width):
                    raise ValueError(f"{sensor_id} JPEG does not match the calibrated resolution")
                process.stdin.write(frame.tobytes())
            times.append(stamp_of(message))
        if handle is not None:
            handle.close()
            handle = None
            _run_ffmpeg([ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                         "-r", str(fps), "-f", "h264", "-i", str(annex),
                         "-an", "-c", "copy", "-movflags", "+faststart", str(target)], log)
            annex.unlink()
        elif process is not None:
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError(f"Video encoder failed for {sensor_id}")
            log.unlink(missing_ok=True)
        else:
            raise ValueError(f"No frames in {sensor_id}")
    except BaseException:
        if process is not None:
            process.kill()
            process.wait()
        raise
    finally:
        if handle is not None:
            handle.close()
    clocks = np.asarray(times, dtype=np.float64)
    if clocks.size == 0 or np.any(np.diff(clocks) <= 0):
        raise ValueError(f"{sensor_id} timestamps must be strictly increasing")
    return clocks


def _cpu_threads():
    """Keep convert/ffmpeg from saturating the whole machine."""
    raw = os.environ.get("AIOU_CPU_THREADS", "2").strip()
    try:
        value = int(raw)
    except ValueError:
        value = 2
    return max(1, value)


def _limit_native_threads(threads):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = str(threads)
    try:
        import cv2
        cv2.setNumThreads(threads)
    except Exception:
        pass


def _encoder(target, width, height, fps, ffmpeg, log):
    target.parent.mkdir(parents=True, exist_ok=True)
    threads = _cpu_threads()
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
               "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-preset", "fast", "-threads", str(threads), "-x264-params", f"threads={threads}",
               "-crf", "18", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(target)]
    return subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log.open("wb"))


def segment_ranges(timestamps, segment_s=SEGMENT_S, tail_s=TAIL_S):
    """Cut the master clock into segments of segment_s.

    A trailing piece shorter than tail_s is appended to the previous segment.
    A longer trailing piece stays on its own. One short recording stays one segment.
    """
    timestamps = np.asarray(timestamps, dtype=np.float64)
    count = len(timestamps)
    if count == 0 or np.any(np.diff(timestamps) <= 0):
        raise ValueError("Master timestamps must be non-empty and strictly increasing")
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


def paired_ranges(stamps, master, master_ranges):
    """Assign every frame of the other eye to the master segment covering its timestamp."""
    starts = np.asarray([master[start] for start, _ in master_ranges], dtype=np.float64)
    chosen = np.clip(np.searchsorted(starts, stamps, side="right") - 1, 0, len(master_ranges) - 1)
    if len(chosen) and np.any(np.diff(chosen) < 0):
        raise ValueError("Stereo timestamps are not ordered across segments")
    ranges, cursor = [], 0
    for index in range(len(master_ranges)):
        end = cursor
        while end < len(chosen) and int(chosen[end]) == index:
            end += 1
        if end == cursor:
            raise ValueError(f"Right eye has no frames in segment {index + 1}")
        ranges.append((cursor, end))
        cursor = end
    if cursor != len(stamps):
        raise ValueError("Right-eye frames were not all assigned to a segment")
    return ranges


def rectify_videos(videos, outputs, ranges, stereo, ffmpeg):
    """Undistort and stereo-rectify each eye, writing one file per segment."""
    width, height = stereo["size"]
    input_height, input_width = stereo["input_size"][1], stereo["input_size"][0]
    for sensor_id, maps in zip(CAMERAS, stereo["maps"]):
        bounds = ranges[sensor_id]
        capture = cv2.VideoCapture(str(videos[sensor_id]))
        if not capture.isOpened():
            raise ValueError(f"Cannot open extracted video: {videos[sensor_id]}")
        process, count, segment = None, 0, 0
        try:
            process = _encoder(outputs[sensor_id][0], width, height, stereo["fps"], ffmpeg,
                               outputs[sensor_id][0].with_suffix(".encode.log"))
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if count == bounds[segment][1]:
                    process.stdin.close()
                    if process.wait() != 0:
                        raise RuntimeError(f"Video encoder failed for {sensor_id} segment {segment + 1}")
                    outputs[sensor_id][segment].with_suffix(".encode.log").unlink(missing_ok=True)
                    segment += 1
                    process = _encoder(outputs[sensor_id][segment], width, height, stereo["fps"], ffmpeg,
                                       outputs[sensor_id][segment].with_suffix(".encode.log"))
                if frame.shape[:2] != (input_height, input_width):
                    raise ValueError(f"{sensor_id} resolution differs from calibration")
                process.stdin.write(cv2.remap(
                    frame, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).tobytes())
                count += 1
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError(f"Video encoder failed for {sensor_id} segment {segment + 1}")
            outputs[sensor_id][segment].with_suffix(".encode.log").unlink(missing_ok=True)
            process = None
        except BaseException:
            if process is not None:
                process.kill()
                process.wait()
            raise
        finally:
            capture.release()
        if count != bounds[-1][1] or segment != len(bounds) - 1:
            raise ValueError(f"{sensor_id} rectified {count} frames across {segment + 1} segments")


def load_series(bag, sensor_id):
    times, rows, names = [], [], None
    for _, _, _, message in iter_messages(bag, topic(sensor_id, "joint_states")):
        if names is None:
            names = list(message.name)
        if list(message.name) != names or len(message.position) != len(names):
            raise ValueError(f"Inconsistent joint fields: {sensor_id}")
        times.append(stamp_of(message))
        rows.append(message.position)
    if not times:
        return None
    values = np.asarray(rows, dtype=np.float64)
    clocks = np.asarray(times, dtype=np.float64)
    if not np.isfinite(values).all() or not np.isfinite(clocks).all() or np.any(np.diff(clocks) <= 0):
        raise ValueError(f"Joint samples must be finite and strictly increasing: {sensor_id}")
    return clocks, values, names


def load_imu(bag):
    """Read head IMU acceleration and angular velocity at the source sample times."""
    times, rows = [], []
    for _, _, _, message in iter_messages(bag, topic(IMU_ID, "imu")):
        acceleration = message.linear_acceleration
        angular = message.angular_velocity
        times.append(stamp_of(message))
        rows.append([acceleration.x, acceleration.y, acceleration.z, angular.x, angular.y, angular.z])
    if not times:
        raise ValueError("Head IMU has no samples")
    clocks = np.asarray(times, dtype=np.float64)
    values = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(clocks).all() or not np.isfinite(values).all() or np.any(np.diff(clocks) <= 0):
        raise ValueError("Head IMU samples must be finite and strictly increasing")
    return clocks, values


def align(clocks, values, timestamps, sensor_id):
    if len(clocks) == 1:
        if np.abs(timestamps - clocks[0]).max() > MAX_SAMPLE_GAP_S:
            raise ValueError(f"{sensor_id} has no sample within {MAX_SAMPLE_GAP_S}s of a video frame")
        return np.repeat(values, len(timestamps), axis=0)
    index = np.searchsorted(clocks, timestamps, side="left")
    index = np.clip(index, 1, len(clocks) - 1)
    previous = index - 1
    choose_previous = np.abs(timestamps - clocks[previous]) <= np.abs(timestamps - clocks[index])
    chosen = np.where(choose_previous, previous, index)
    gap = np.abs(timestamps - clocks[chosen])
    if gap.max() > MAX_SAMPLE_GAP_S:
        raise ValueError(f"{sensor_id} has no sample within {MAX_SAMPLE_GAP_S}s of a video frame")
    return values[chosen]


def task_ids(annotation, timestamps):
    """Assign per-frame task ids from source subtasks.

    Match Jingdong convert policy: do not reject the episode for empty,
    overlapping, or incomplete subtask intervals. Skip unusable rows; later
    overlapping labels overwrite earlier ones; uncovered frames fall back to
    the nearest labeled task (or a single empty task like Jingdong).
    """
    ordered = []
    spans, texts = [], []
    for item in sorted(annotation.get("subtasks") or [], key=lambda row: row["sequence_id"]):
        text = item.get("description") or ""
        if not re.findall(r"[A-Za-z]+", text):
            # Jingdong skips converting a segment with no English action text by
            # failing that path; here one bad row must not discard the episode.
            continue
        start = int(item["start_timestamp"]) * 1e-9
        end = int(item["end_timestamp"]) * 1e-9
        if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
            continue
        ordered.append(item)
        spans.append((start, end))
        texts.append(text)
    if not spans:
        # Jingdong writes a single empty task id for every frame.
        return [""], np.zeros(len(timestamps), dtype=np.int64), ordered
    tasks = list(dict.fromkeys(texts))
    ids = np.full(len(timestamps), -1, dtype=np.int64)
    for (start, end), text in zip(spans, texts):
        selected = (timestamps >= start) & (timestamps < end)
        ids[selected] = tasks.index(text)
    # Edges and gaps between labels stay labeled, including when intervals overlap.
    ids[timestamps < spans[0][0]] = tasks.index(texts[0])
    ids[timestamps >= spans[-1][1]] = tasks.index(texts[-1])
    for index in range(len(spans) - 1):
        gap = (timestamps >= spans[index][1]) & (timestamps < spans[index + 1][0])
        ids[gap] = tasks.index(texts[index + 1])
    if np.any(ids < 0):
        ids[ids < 0] = tasks.index(texts[0])
    return tasks, ids, ordered


def structured_annotation(source, output, annotation, ordered, timestamps, fps):
    descriptions = list(dict.fromkeys(item["description"] for item in ordered))
    subtasks = []
    for item in ordered:
        words = re.findall(r"[A-Za-z]+", item["description"])
        start = int(item["start_timestamp"]) * 1e-9
        end = int(item["end_timestamp"]) * 1e-9
        subtasks.append(dict(
            start_s=start, end_s=end, arm=None, action=[words[0].lower()],
            object=item.get("objecta") or None, destination=item.get("objectb") or None,
            spatial_relation=None, contribution=None, progress=None,
            hands_visible=None, hands_wearing=None, text=item["description"]))
    raw = (source / f"{source.name}.json").read_bytes()
    return dict(
        schema_version="1.0", episode_dir=str(output / "data/chunk-000/episode_000000"),
        source=dict(file=str(source / f"{source.name}.json"),
                    sha256=hashlib.sha256(raw).hexdigest()),
        timesteps_s=sorted({time for row in subtasks for time in (row["start_s"], row["end_s"])}),
        finish_reason=None, objects=list(annotation.get("object_set") or []), scene=None,
        subtask=subtasks, task_description="\n".join(descriptions) or None, task_name=None,
        key_events=[], state_changes=[], tasks=[], scene_graph=[], recovery=[],
        instruction_variants=[], data_issues=[], viewpoint=None, performance_review=None,
        actions=dict(vocabulary=sorted({action for row in subtasks for action in row["action"]})),
        scene_classification=dict(category="unknown", area="unknown",
                                  original_description=annotation.get("scene") or None),
        annotation_provenance=dict(
            provider="aiouzhineng", task_metadata=ordered,
            action_extraction="first English word of each source instruction; no taxonomy inference",
            missing_evidence="arm, destination taxonomy, scene taxonomy and progress remain unspecified"))


def write_table(path, timestamps, columns):
    count = len(timestamps)
    data = dict(timestamp=pa.array(timestamps), episode_index=pa.array([0] * count))
    data.update(columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(data), path)


def overlapping_subtasks(ordered, timestamps):
    start, end = float(timestamps[0]), float(timestamps[-1])
    chosen = []
    for item in ordered:
        item_start = int(item["start_timestamp"]) * 1e-9
        item_end = int(item["end_timestamp"]) * 1e-9
        if item_end > start and item_start <= end:
            chosen.append(item)
    return chosen or ordered[:1]


def convert(source, output_dir, ffmpeg):
    source, output_dir = Path(source).resolve(), Path(output_dir).resolve()
    if source == output_dir or source in output_dir.parents or output_dir in source.parents:
        raise ValueError("Source and output directories must be disjoint")
    bag = source / "dataset.mcap"
    annotation_path = source / f"{source.name}.json"
    if not bag.is_file() or not (source / "device_meta.json").is_file() or not annotation_path.is_file():
        raise ValueError("Expected dataset.mcap, device_meta.json and the episode annotation")
    for key in CAMERAS.values():
        if not key.startswith("observation.images."):
            raise ValueError(f"Output camera name is not canonical: {key}")
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    stereo = calibration(source)
    print(f"Rectified size {stereo['size'][0]}x{stereo['size'][1]} "
          f"(input {stereo['input_size'][0]}x{stereo['input_size'][1]})", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{source.name}-raw-", dir=output_dir))
    stages = []
    try:
        videos, stamps = extract_videos(bag, work, stereo, ffmpeg)
        master = stamps[LEFT_ID]
        master_ranges = segment_ranges(master)
        ranges = {LEFT_ID: master_ranges, RIGHT_ID: paired_ranges(stamps[RIGHT_ID], master, master_ranges)}
        imu = load_imu(bag)
        imu_ranges = paired_ranges(imu[0], master, master_ranges)
        episode_root = output_dir / source.name
        episode_root.mkdir(parents=True, exist_ok=True)
        finals = [episode_root / f"{source.name}_{index}" for index in range(1, len(master_ranges) + 1)]
        existing = [path for path in [*finals, *(output_dir / final.name for final in finals)] if path.exists()]
        if existing:
            raise ValueError(f"Output already exists: {existing[0]}")
        for final in finals:
            stages.append(Path(tempfile.mkdtemp(prefix=f".{final.name}-", dir=episode_root)))
        outputs = {sensor_id: [stage / layout.DEFAULT_VIDEO_PATH.format(
            episode_chunk=0, episode_index=0, video_key=CAMERAS[sensor_id]) for stage in stages]
            for sensor_id in CAMERAS}
        rectify_videos(videos, outputs, ranges, stereo, ffmpeg)
        grippers = {sensor_id: load_series(bag, sensor_id) for sensor_id in GRIPPERS}
        intrinsics = _intrinsics(stereo)
        results = []
        for index, (stage, final, (start, end)) in enumerate(zip(stages, finals, master_ranges), start=1):
            results.append(_write_segment(
                source, annotation, stage, final, index, len(finals),
                stamps, ranges, start, end, stereo, intrinsics, grippers, imu, imu_ranges))
        for stage, final in zip(stages, finals):
            stage.rename(final)
        stages = []
    except BaseException:
        for stage in stages:
            shutil.rmtree(stage, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return dict(source=str(source), segments=results)


def _intrinsics(stereo):
    intrinsics = {}
    for side, projection in (("left", "P1"), ("right", "P2")):
        matrix = stereo["params"][projection]
        width, height = stereo["size"]
        values = dict(fx=float(matrix[0, 0]), fy=float(matrix[1, 1]),
                      cx=float(matrix[0, 2]), cy=float(matrix[1, 2]),
                      width=int(width), height=int(height))
        if (not all(math.isfinite(values[name]) for name in values)
                or values["fx"] <= 0 or values["fy"] <= 0):
            raise ValueError(f"Invalid rectified intrinsics for {side}")
        intrinsics[side] = values
    if not math.isfinite(stereo["baseline_m"]) or stereo["baseline_m"] <= 0:
        raise ValueError("Stereo baseline must be positive and in meters")
    return intrinsics


def _write_segment(source, annotation, stage, final, index, total,
                   stamps, ranges, start, end, stereo, intrinsics, grippers, imu, imu_ranges):
    timestamps = stamps[LEFT_ID][start:end]
    count = len(timestamps)
    tasks, ids, ordered = task_ids(annotation, timestamps)
    used = sorted(set(ids.tolist()))
    remap = {old: new for new, old in enumerate(used)}
    ids = np.asarray([remap[value] for value in ids], dtype=np.int64)
    tasks = [tasks[value] for value in used]
    ordered = overlapping_subtasks(ordered, timestamps)
    data = stage / "data/chunk-000/episode_000000"
    features, stats = {}, {}
    width, height = stereo["size"]
    segment_stamps = {}
    for sensor_id, key in CAMERAS.items():
        segment_start, segment_end = ranges[sensor_id][index - 1]
        segment_stamps[sensor_id] = stamps[sensor_id][segment_start:segment_end]
        write_table(data / f"{key}.parquet", segment_stamps[sensor_id], {})
        features[key] = dict(
            dtype="video", shape=[height, width, 3],
            names=["height", "width", "channel"], fps=stereo["fps"],
            info={"video.codec": "h264", "video.pix_fmt": "yuv420p", "video.fps": stereo["fps"]})
    for sensor_id, key in GRIPPERS.items():
        loaded = grippers[sensor_id]
        if loaded is None:
            continue
        clocks, values, names = loaded
        aligned = align(clocks, values, timestamps, sensor_id)
        columns = {name: pa.array(aligned[:, column]) for column, name in enumerate(names)}
        write_table(data / f"{key}.parquet", timestamps, columns)
        features[key] = dict(dtype="float64", shape=[len(names)], names=names, fps=stereo["fps"])
        stats[key] = dict(min=aligned.min(0).tolist(), max=aligned.max(0).tolist(),
                          mean=aligned.mean(0).tolist(), std=aligned.std(0).tolist(), count=[count])
    imu_clocks, imu_values = imu
    imu_start, imu_end = imu_ranges[index - 1]
    imu_clocks, imu_values = imu_clocks[imu_start:imu_end], imu_values[imu_start:imu_end]
    if len(imu_clocks) < 2 or imu_clocks[-1] <= imu_clocks[0]:
        raise ValueError(f"Head IMU segment {index} has no usable time span")
    imu_key = MOTION_FEATURES["imu"]
    imu_columns = {name: pa.array(imu_values[:, column]) for column, name in enumerate(IMU_COLUMNS)}
    write_table(data / f"{imu_key}.parquet", imu_clocks, imu_columns)
    imu_rate = float((len(imu_clocks) - 1) / (imu_clocks[-1] - imu_clocks[0]))
    features[imu_key] = dict(dtype="float64", shape=[len(IMU_COLUMNS)], names=IMU_COLUMNS, fps=imu_rate)
    stats[imu_key] = dict(min=imu_values.min(0).tolist(), max=imu_values.max(0).tolist(),
                          mean=imu_values.mean(0).tolist(), std=imu_values.std(0).tolist(),
                          count=[len(imu_clocks)])
    write_table(data / "master_index.parquet", timestamps, dict(
        frame_index=pa.array(range(count)), index=pa.array(range(count)), task_index=pa.array(ids)))
    check_feature_names(features)
    converted = layout.create_empty_dataset_info(
        stereo["fps"], {**features, **layout.DEFAULT_FEATURES},
        master_feature=CAMERAS[LEFT_ID], robot_type="ego")
    converted.update(total_episodes=1, total_frames=count, total_tasks=len(tasks),
                     total_videos=len(CAMERAS), splits={"train": "0:1"}, codebase_version="v2.1")
    write_json(stage / "meta/info.json", converted)
    (stage / "meta/episodes.jsonl").write_text(
        json.dumps(dict(episode_index=0, tasks=tasks, length=count), ensure_ascii=False) + "\n",
        encoding="utf-8")
    (stage / "meta/tasks.jsonl").write_text("".join(
        json.dumps(dict(task_index=task_index, task=text), ensure_ascii=False) + "\n"
        for task_index, text in enumerate(tasks)), encoding="utf-8")
    (stage / "meta/episodes_stats.jsonl").write_text(
        json.dumps(dict(episode_index=0, stats=stats), allow_nan=False) + "\n", encoding="utf-8")
    write_json(stage / "annotation/raw_episode_000000_structured.json",
               structured_annotation(source, final, annotation, ordered, timestamps, stereo["fps"]))
    manifest = dict(
        dataset_name=final.name, sequence_name="episode_000000", reference_camera="left",
        videos={}, intrinsics=intrinsics, extrinsics={"baseline_m": stereo["baseline_m"]},
        camera_features={side: CAMERAS[sensor_id] for side, sensor_id in (("left", LEFT_ID), ("right", RIGHT_ID))},
        stereo_pair=["head_left_rectified", "head_right_rectified"],
        frame_policy="source_order", synchronization_checked=False,
        source_episode=str(final / "data/chunk-000/episode_000000"))
    for side, sensor_id in (("left", LEFT_ID), ("right", RIGHT_ID)):
        key = CAMERAS[sensor_id]
        manifest["videos"][side] = dict(
            path=str(final / layout.DEFAULT_VIDEO_PATH.format(
                episode_chunk=0, episode_index=0, video_key=key)),
            fps=stereo["fps"], width=width, height=height,
            frame_count=len(segment_stamps[sensor_id]))
    write_json(stage / "calibrations/dataset_manifest.json", manifest)
    params_path = stage / "calibrations/rectify_params.yaml"
    params_path.parent.mkdir(parents=True, exist_ok=True)
    params_path.write_text(yaml.safe_dump(dict(
        **{key: value.tolist() for key, value in stereo["params"].items()},
        rectified={key: stereo["params"][key].tolist() for key in ("R1", "R2", "P1", "P2", "Q")},
        balance=stereo["balance"], resolution=list(stereo["size"]),
        input_crops=[[0, 0, *stereo["input_size"]], [0, 0, *stereo["input_size"]]],
        frame_policy="source_order",
        crop_roi=dict(zip(("x_min", "y_min", "x_max", "y_max"), stereo["output_roi"])),
        cameras={CAMERAS[sensor_id].removeprefix("observation.images."): dict(
            feature_key=CAMERAS[sensor_id], camera_model="pinhole", distortion_model="none",
            distortion_coeffs=[], intrinsics=[intrinsics[side][name] for name in ("fx", "fy", "cx", "cy")],
            resolution=list(stereo["size"]))
            for side, sensor_id in (("left", LEFT_ID), ("right", RIGHT_ID))},
        left_to_right=stereo["left_to_right"].tolist(),
        source_camera_features=[LEFT_ID, RIGHT_ID]), sort_keys=False), encoding="utf-8")
    write_json(stage / "calibrations/source_geometry.json", dict(
        source_video="equidistant head stereo extracted from mcap, then undistorted, rectified, and split",
        distortion_model="equidistant",
        rectification="L1 EquidistantCameraModel.stereo_rectify, balance 0, valid-region crop then 2048x1310",
        segment_s=SEGMENT_S, tail_s=TAIL_S,
        segment_index=index, segment_count=total,
        source_time_start_s=float(timestamps[0]), source_time_end_s=float(timestamps[-1]),
        transform="X_right = R @ X_left + T",
        source_translation_unit="millimeters",
        left_sensor=LEFT_ID, right_sensor=RIGHT_ID,
        head_imu=dict(feature=MOTION_FEATURES["imu"], topic=topic(IMU_ID, "imu"),
                      columns=IMU_COLUMNS, samples=len(imu_clocks),
                      storage="native timestamps, acceleration then angular velocity; orientation is not stored"),
        synchronization_checked=False,
        pinhole_replaced=stereo["pinhole_replaced"],
        source_intrinsics={side: matrix.tolist() for side, matrix in stereo["source_intrinsics"].items()},
        source_distortion={side: coeffs.tolist() for side, coeffs in stereo["source_distortion"].items()}))
    ensure_vio_calibration(stage, source)
    return dict(output=str(final), frames=count, tasks=len(tasks),
                start_s=float(timestamps[0]), end_s=float(timestamps[-1]))


def _pose_matrix(pose, name):
    """X_dst = R @ X_src + T, with T converted from millimeters to meters."""
    rotation = np.asarray(pose["R"], dtype=float).reshape(3, 3)
    translation = np.asarray(pose["T"], dtype=float).reshape(3) / 1000.0
    if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        raise ValueError(f"Non-finite extrinsic: {name}")
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5):
        raise ValueError(f"Extrinsic is not a rotation: {name}")
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def _matrix_rows(transform):
    return [[float(value) for value in row] for row in np.asarray(transform, dtype=float)]


def _kalibr_camera(sensor, transform, overlaps, topic):
    params = sensor.get("params") or {}
    intrinsic = params.get("Intrinsic") or {}
    matrix = np.asarray(intrinsic.get("K"), dtype=float).reshape(3, 3)
    distortion = np.asarray(intrinsic.get("D"), dtype=float).reshape(-1)
    width, height = params.get("width"), params.get("height")
    if matrix.shape != (3, 3) or distortion.shape != (4,) or not isinstance(width, int) or not isinstance(height, int):
        raise ValueError(f"Incomplete camera calibration for {sensor.get('eternalId')}")
    return dict(
        T_cam_imu=_matrix_rows(transform), cam_overlaps=list(overlaps), camera_model="pinhole",
        distortion_coeffs=[float(value) for value in distortion], distortion_model="equidistant",
        intrinsics=[float(matrix[0, 0]), float(matrix[1, 1]), float(matrix[0, 2]), float(matrix[1, 2])],
        resolution=[width, height], rostopic=topic, timeshift_cam_imu=0.0)


def ensure_vio_calibration(segment, raw):
    """Write the Kalibr files VIO reads, using device_meta while the raw episode still exists."""
    segment, raw = Path(segment), Path(raw)
    if not (raw / "device_meta.json").is_file():
        raise ValueError(f"Missing device_meta.json: {raw / 'device_meta.json'}")
    sensors = _sensor_map(raw)
    left_pose = ((sensors[LEFT_ID].get("params") or {}).get("Extrinsic") or {}).get("cam_imu")
    if not isinstance(left_pose, dict):
        raise ValueError(f"{LEFT_ID} has no cam_imu extrinsic")
    calibration_dir = segment / "calibrations"
    rectify_path = calibration_dir / "rectify_params.yaml"
    manifest_path = calibration_dir / "dataset_manifest.json"
    rectify = yaml.safe_load(rectify_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    left_to_right = np.asarray(rectify["left_to_right"], dtype=float)
    if left_to_right.shape != (4, 4) or not np.isfinite(left_to_right).all():
        raise ValueError("left_to_right must be a finite 4x4 transform")
    left_imu = _pose_matrix(left_pose, "cam0.T_cam_imu")
    right_imu = left_to_right @ left_imu
    imucam = dict(
        cam0=_kalibr_camera(sensors[LEFT_ID], left_imu, [1], "/fisheye/left/image_raw/compressed"),
        cam1=_kalibr_camera(sensors[RIGHT_ID], right_imu, [0], "/fisheye/right/image_raw/compressed"))
    chain = dict(
        cam0={key: value for key, value in imucam["cam0"].items() if key not in ("T_cam_imu", "timeshift_cam_imu")},
        cam1={key: value for key, value in imucam["cam1"].items() if key not in ("T_cam_imu", "timeshift_cam_imu")})
    chain["cam1"]["T_cn_cnm1"] = _matrix_rows(left_to_right)
    episode = next((segment / "data").glob("chunk-*/episode_*"), None)
    imu_path = None if episode is None else episode / "observation.imu.parquet"
    if imu_path is None or not imu_path.is_file():
        raise ValueError(f"Missing IMU parquet under {segment}")
    times = pq.read_table(imu_path, columns=["timestamp"])["timestamp"].to_numpy()
    if len(times) < 2 or float(times[-1]) <= float(times[0]):
        raise ValueError("IMU parquet has no usable time span")
    rate = float((len(times) - 1) / (float(times[-1]) - float(times[0])))
    eye3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    imu = dict(imu0=dict(
        T_i_b=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        accelerometer_noise_density=2.0e-3, accelerometer_random_walk=3.0e-3,
        gyroscope_noise_density=1.6968e-4, gyroscope_random_walk=1.9393e-5,
        model="kalibr", time_offset=0.0, update_rate=rate, rostopic="/imu_data_raw",
        Tw=eye3, R_IMUtoGYRO=eye3, Ta=eye3, R_IMUtoACC=eye3,
        Tg=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    for name, document in (("camera_imu-camchain-imucam.yaml", imucam),
                           ("camera-camchain.yaml", chain),
                           ("camera_imu-imu.yaml", imu)):
        (calibration_dir / name).write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    if not isinstance(rectify.get("rectified"), dict) or any(key not in rectify["rectified"] for key in ("R1", "R2")):
        rectify["rectified"] = {key: rectify[key] for key in ("R1", "R2", "P1", "P2", "Q")}
        rectify_path.write_text(yaml.safe_dump(rectify, sort_keys=False), encoding="utf-8")
    changed = False
    for side in ("left", "right"):
        video = manifest["videos"][side]
        intrinsics = manifest["intrinsics"][side]
        for key in ("width", "height"):
            if intrinsics.get(key) != video[key]:
                intrinsics[key] = video[key]
                changed = True
    if changed:
        write_json(manifest_path, manifest)
    geometry_path = calibration_dir / "source_geometry.json"
    if geometry_path.is_file():
        geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
        geometry["imu_noise"] = "euroc_placeholder_device_meta_has_no_imu_noise"
        geometry["timeshift_cam_imu_s"] = 0.0
        write_json(geometry_path, geometry)


def episodes(source):
    source = Path(source)
    if (source / "dataset.mcap").is_file():
        return [source]
    return sorted(path for path in source.glob("episode_*") if (path / "dataset.mcap").is_file())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    sibling = Path(sys.executable).resolve().parent / "ffmpeg"
    parser.add_argument("--ffmpeg", default=str(sibling) if sibling.is_file() and os.access(sibling, os.X_OK) else "ffmpeg")
    parser.add_argument("--cpu-threads", type=int, default=None,
                        help="Cap OpenCV/OpenMP/ffmpeg threads (default AIOU_CPU_THREADS or 2)")
    args = parser.parse_args()
    threads = args.cpu_threads if args.cpu_threads is not None else _cpu_threads()
    if threads < 1:
        parser.error("--cpu-threads must be positive")
    os.environ["AIOU_CPU_THREADS"] = str(threads)
    _limit_native_threads(threads)
    found = episodes(args.source)
    if not found:
        parser.error("No episode directories with dataset.mcap found")
    failed = 0
    for source in found:
        try:
            print(json.dumps(convert(source, args.output_dir, args.ffmpeg), ensure_ascii=False), flush=True)
        except Exception as error:
            failed += 1
            print(f"Failed {source}: {error}", file=sys.stderr, flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
