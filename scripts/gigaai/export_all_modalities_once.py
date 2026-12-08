"""Add every GigaAI modality to one HumanCoin dataset. Temporary.

Starts from the official conversion, which already has the rectified videos,
rectified-camera hand points, relative head pose, and IMU. This adds the
supplier streams that conversion does not publish: world-frame hand joints,
wrist orientation, validity, the absolute head pose, and the moving cam0 pose.
cam0→cam1 and cam0→imu0 are constant, so they are written as calibration.
"""

import json
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "third_party/Multi-Frequency-LeRobot"))
from format_convert.field_naming import HAND_LANDMARK_NAMES, MOTION_FEATURES
from format_convert.gigaai.convert_gigaai import (
    CAM_LEFT_POSE, frame_index, pose_to_matrix, rig_pose_tables, vec3)
from format_convert.jianzhi.convert_jianzhi_mcap import DynamicProtobufDecoder


CLIP = "019eb623-e8ff-7ea1-9de0-f8f818d59fd9_0143-0213"
SOURCE = Path.home() / "data/gigaai" / f"{CLIP}.mcap"
BASE = Path.home() / "data/gigaai_humancoin" / CLIP
OUTPUT = Path.home() / "data/gigaai_humancoin_all" / CLIP
EPISODE = Path("data/chunk-000/episode_000000")
COUNT = 900
SIDES = ("left", "right")
POSE_NAMES = ["x", "y", "z", "qx", "qy", "qz", "qw"]
POINT_NAMES = [f"{joint}_{axis}" for joint in HAND_LANDMARK_NAMES for axis in ("x", "y", "z")]
TOPICS = [
    "/tf", "/head/pose", "/hands/left", "/hands/right",
    "/calibration/imu", "/cam0/camera_info", "/cam1/camera_info",
]


def write_feature(dataset, key, values, names, fps, timestamps, stats, extra):
    values = np.asarray(values)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.shape != (len(timestamps), len(names)):
        raise ValueError(f"{key} has shape {values.shape}, expected {(len(timestamps), len(names))}")
    columns = {"timestamp": pa.array(timestamps),
               "episode_index": pa.array(np.zeros(len(timestamps), dtype=np.int64))}
    for index, name in enumerate(names):
        columns[name] = pa.array(values[:, index])
    path = dataset / EPISODE / f"{key}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path)
    info = json.loads((dataset / "meta/info.json").read_text(encoding="utf-8"))
    info["features"][key] = dict(dtype=str(values.dtype), shape=[len(names)], names=names, fps=fps, **extra)
    (dataset / "meta/info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    numeric = np.asarray(values, dtype=np.float64)
    stats[key] = dict(min=numeric.min(0).tolist(), max=numeric.max(0).tolist(),
                      mean=numeric.mean(0).tolist(), std=numeric.std(0).tolist(),
                      count=[len(timestamps)])


def xyzw(rotation):
    return [float(rotation.get(axis, 0.0)) for axis in "xyzw"]


def pose7(translation, rotation):
    return [float(translation.get(axis, 0.0)) for axis in "xyz"] + xyzw(rotation)


def load(path):
    from mcap.reader import make_reader
    decoder = DynamicProtobufDecoder()
    hands = {side: {} for side in SIDES}
    head, cam0 = {}, {}
    cam1, imu0 = [], []
    imu_calibration = None
    cameras = {}
    with Path(path).open("rb") as stream:
        for schema, channel, message in make_reader(stream).iter_messages(topics=TOPICS):
            decoded = decoder.decode(schema, message.data)
            topic = channel.topic
            if topic == "/calibration/imu":
                imu_calibration = decoded
                continue
            if topic.endswith("/camera_info"):
                cameras[decoded["frame_id"]] = decoded
                continue
            index = frame_index(message.log_time)
            if topic == "/head/pose":
                if index in head:
                    raise ValueError(f"Duplicate head pose at frame {index}")
                head[index] = pose7(decoded["pose"]["position"], decoded["pose"]["orientation"])
            elif topic == "/tf":
                transforms = {item["child_frame_id"]: item for item in decoded["transforms"]}
                if "cam0" in transforms:
                    item = transforms["cam0"]
                    if item["parent_frame_id"] != "world":
                        raise ValueError(f"cam0 parent is {item['parent_frame_id']}")
                    cam0[index] = pose7(item["translation"], item["rotation"])
                for child, bucket in (("cam1", cam1), ("imu0", imu0)):
                    if child not in transforms:
                        continue
                    item = transforms[child]
                    if item["parent_frame_id"] != "cam0":
                        raise ValueError(f"{child} parent is {item['parent_frame_id']}")
                    bucket.append((index, pose7(item["translation"], item["rotation"])))
            else:
                side = "left" if topic.endswith("left") else "right"
                if index in hands[side]:
                    raise ValueError(f"Duplicate {side} hand at frame {index}")
                joints = decoded.get("joint_positions_m") or []
                validity = decoded.get("validity")
                if validity == "VALIDITY_VALID":
                    if len(joints) != 21:
                        raise ValueError(f"{side} hand frame {index} does not have 21 joints")
                    points = [float(joint.get(axis, 0.0)) for joint in joints for axis in "xyz"]
                    valid = 1
                elif validity == "VALIDITY_INVALID":
                    if joints:
                        raise ValueError(f"{side} hand frame {index} is invalid but still has joints")
                    points = [0.0] * 63
                    valid = 0
                else:
                    raise ValueError(f"{side} hand frame {index} has validity {validity}")
                wrist = decoded["wrist_orientation"]
                hands[side][index] = (
                    points, [float(wrist.get(axis, 0.0)) for axis in "xyzw"], valid)
    return hands, head, cam0, cam1, imu0, imu_calibration, cameras


def dense(mapping, width):
    values = np.zeros((COUNT, width), dtype=np.float32)
    present = np.zeros(COUNT, dtype=np.int64)
    for index, row in mapping.items():
        if not 0 <= index < COUNT:
            raise ValueError(f"Frame {index} is outside 0..{COUNT - 1}")
        values[index] = row
        present[index] = 1
    missing = np.flatnonzero(present == 0).tolist()
    if not np.isfinite(values).all():
        raise ValueError("Pose values are not finite")
    return values, missing


def constant_pose(samples, name):
    if not samples:
        raise ValueError(f"{name} has no samples")
    values = np.asarray([row for _, row in samples], dtype=np.float64)
    if np.max(np.abs(values - values[0])) != 0:
        raise ValueError(f"{name} changes inside the clip")
    frames = [index for index, _ in samples]
    if len(frames) != len(set(frames)):
        raise ValueError(f"{name} has a duplicate frame")
    missing = sorted(set(range(COUNT)) - set(frames))
    row = values[0]
    return dict(translation_m=row[:3].tolist(), rotation_xyzw=row[3:].tolist(),
                frames_present=len(frames), missing_frames=missing)


def camera_record(decoded):
    return dict(
        frame_id=decoded["frame_id"], width=int(decoded["width"]), height=int(decoded["height"]),
        distortion_model=decoded["distortion_model"],
        D=[float(value) for value in decoded["D"]],
        K=[float(value) for value in decoded["K"]],
        R=[float(value) for value in decoded["R"]],
        P=[float(value) for value in decoded["P"]])


def main():
    import shutil
    if not SOURCE.is_file() or not (BASE / "meta/info.json").is_file():
        raise SystemExit(f"Need the source mcap and the converted dataset {BASE}")
    if OUTPUT.exists():
        raise SystemExit(f"Output already exists: {OUTPUT}")
    hands, head, cam0, cam1, imu0, imu_calibration, cameras = load(SOURCE)
    for side in SIDES:
        if set(hands[side]) != set(range(COUNT)):
            raise SystemExit(f"{side} hand does not cover every frame")
    head_pose, missing_head = dense(head, 7)
    cam0_pose, missing_cam0 = dense(cam0, 7)
    if missing_head != missing_cam0:
        raise SystemExit(f"Head gaps {missing_head} differ from cam0 gaps {missing_cam0}")
    shutil.copytree(BASE, OUTPUT)
    timestamps = np.arange(COUNT, dtype=np.float64) / 30.0
    stats_path = OUTPUT / "meta/episodes_stats.jsonl"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))["stats"]
    for side in SIDES:
        points = np.asarray([hands[side][index][0] for index in range(COUNT)], dtype=np.float32)
        wrist = np.asarray([hands[side][index][1] for index in range(COUNT)], dtype=np.float32)
        write_feature(
            OUTPUT, f"observation.hand_{side}_points", points, POINT_NAMES, 30.0, timestamps, stats, dict(
                coordinate_frame="world", unit="meters", point_order=HAND_LANDMARK_NAMES,
                producer="gigaai", source_feature=f"/hands/{side}",
                note="supplier trajectory-world joints; VALIDITY_INVALID is zeros"))
        write_feature(
            OUTPUT, f"observation.source.hand_{side}_wrist_orientation", wrist, ["qx", "qy", "qz", "qw"],
            30.0, timestamps, stats, dict(
                coordinate_frame="world", quaternion_order="xyzw", source_order="wxyz",
                producer="gigaai", source_feature=f"/hands/{side}"))
    validity = np.asarray(
        [[hands[side][index][2] for side in SIDES] for index in range(COUNT)], dtype=np.int64)
    write_feature(
        OUTPUT, "observation.source.hand_validity", validity, ["left_valid", "right_valid"],
        30.0, timestamps, stats, dict(
            producer="gigaai", source_feature="/hands/left,/hands/right",
            encoding="VALIDITY_VALID is 1"))
    write_feature(
        OUTPUT, MOTION_FEATURES["head_pose"], head_pose, POSE_NAMES, 30.0, timestamps, stats, dict(
            coordinate_frame="world", quaternion_order="xyzw", producer="gigaai",
            source_feature="/head/pose", missing_frames=missing_head,
            note="matches /tf world->head; a missing frame is zeros"))
    rig_frames = {}
    for index, row in head.items():
        rig_frames.setdefault(index, {})["head"] = ("world", pose_to_matrix(row))
    for index, row in cam0.items():
        rig_frames.setdefault(index, {})["cam0"] = ("world", pose_to_matrix(row))
    cam_left, _, _, missing_rig = rig_pose_tables(rig_frames, COUNT)
    write_feature(
        OUTPUT, CAM_LEFT_POSE, cam_left, POSE_NAMES, 30.0, timestamps, stats, dict(
            coordinate_frame="world", quaternion_order="xyzw", producer="gigaai",
            source_feature="/tf world->cam0", missing_frames=missing_rig,
            note="left camera pose in the supplier world; a missing frame is zeros"))
    present = np.ones((COUNT, 2), dtype=np.int64)
    present[missing_head, 0] = 0
    present[missing_cam0, 1] = 0
    write_feature(
        OUTPUT, "observation.source.rig_pose_present", present, ["head", "cam0"],
        30.0, timestamps, stats, dict(producer="gigaai", source_feature="/head/pose,/tf"))
    calibration = OUTPUT / "calibrations"
    (calibration / "extrinsics.json").write_text(json.dumps(dict(
        cam0_to_cam1=constant_pose(cam1, "cam0->cam1"),
        cam0_to_imu0=constant_pose(imu0, "cam0->imu0"),
        quaternion_order="xyzw"), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (calibration / "imu.json").write_text(json.dumps(dict(
        imu_id=imu_calibration["imu_id"], rate_hz=float(imu_calibration["rate_hz"]),
        accelerometer_noise_density_m_s2_sqrt_hz=float(imu_calibration["accelerometer_noise_density_m_s2_sqrt_hz"]),
        accelerometer_random_walk_m_s3_sqrt_hz=float(imu_calibration["accelerometer_random_walk_m_s3_sqrt_hz"]),
        gyroscope_noise_density_rad_s_sqrt_hz=float(imu_calibration["gyroscope_noise_density_rad_s_sqrt_hz"]),
        gyroscope_random_walk_rad_s2_sqrt_hz=float(imu_calibration["gyroscope_random_walk_rad_s2_sqrt_hz"]),
        t_cam0_imu=imu_calibration["t_cam0_imu"],
        time_offset_ns=int(imu_calibration["time_offset_ns"]),
        calibration_source=imu_calibration["calibration_source"]),
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (calibration / "source_cameras.json").write_text(json.dumps(
        {name: camera_record(cameras[name]) for name in ("cam0", "cam1")},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    stats_path.write_text(json.dumps(dict(episode_index=0, stats=stats), allow_nan=False) + "\n",
                          encoding="utf-8")
    print(f"HumanCoin dataset with all modalities -> {OUTPUT}")


if __name__ == "__main__":
    main()
