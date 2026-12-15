"""Add every Shutu modality to one HumanCoin dataset. Temporary.

Starts from the official conversion, which already has the undistorted video,
frame-0 hand points, confidence, and relative head pose. Supplier camera-frame
joints, world joints, and MANO blocks are not the 157-d ``observation.hand_*_mano``
layout, so they are added as HumanCoin features under ``observation.source`` and
``observation.hand_*_points``.
"""

import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from format_convert.field_naming import HAND_LANDMARK_NAMES


CLIP = "--T9lSiKQqSs18cn3vmvLg"
SOURCE = Path.home() / "data/shutu/batch_0000001" / CLIP
BASE = Path.home() / "data/shutu_humancoin/batch_0000001" / CLIP.lstrip("-")
OUTPUT = Path.home() / "data/shutu_humancoin_all" / CLIP.lstrip("-")
EPISODE = Path("data/chunk-000/episode_000000")
SIDES = ("left", "right")
POINT_NAMES = [f"{joint}_{axis}" for joint in HAND_LANDMARK_NAMES for axis in ("x", "y", "z")]


def text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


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
    info["features"][key] = dict(dtype=str(values.dtype), shape=[len(names)], names=names,
                                 fps=fps, **extra)
    (dataset / "meta/info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    numeric = np.asarray(values, dtype=np.float64)
    stats[key] = dict(min=numeric.min(0).tolist(), max=numeric.max(0).tolist(),
                      mean=numeric.mean(0).tolist(), std=numeric.std(0).tolist(),
                      count=[len(timestamps)])


def flat(array):
    return np.asarray(array).reshape(len(array), -1)


def main():
    data_path = SOURCE / f"{CLIP}_data.hdf5"
    if not data_path.is_file() or not (BASE / "meta/info.json").is_file():
        raise SystemExit(f"Need the source hdf5 and the converted dataset {BASE}")
    if OUTPUT.exists():
        raise SystemExit(f"Output already exists: {OUTPUT}")
    shutil.copytree(BASE, OUTPUT)
    base_table = pq.read_table(OUTPUT / EPISODE / "observation.raw_hand_left_points.parquet")
    timestamps = base_table.column("timestamp").to_numpy()
    info = json.loads((OUTPUT / "meta/info.json").read_text(encoding="utf-8"))
    fps = float(info["features"]["observation.raw_hand_left_points"]["fps"])
    stats_path = OUTPUT / "meta/episodes_stats.jsonl"
    stats_row = json.loads(stats_path.read_text(encoding="utf-8").splitlines()[0])
    stats = stats_row["stats"]
    with h5py.File(data_path, "r") as handle:
        if len(handle["frames/timestamps_s"]) != len(timestamps):
            raise SystemExit("Converted frame count does not match the hdf5")
        if not np.allclose(handle["frames/timestamps_s"][:], timestamps):
            raise SystemExit("Converted timestamps do not match the hdf5")
        for index, side in enumerate(SIDES):
            write_feature(
                OUTPUT, f"observation.hand_{side}_points", flat(handle["hands/joints_world_m"][:, index]),
                POINT_NAMES, fps, timestamps, stats, dict(
                    coordinate_frame="world", unit="meters", point_order=HAND_LANDMARK_NAMES,
                    producer="shutu", source_feature=f"hands/joints_world_m[{side}]"))
            write_feature(
                OUTPUT, f"observation.source.hand_{side}_joints_cam_m",
                flat(handle["hands/joints_cam_m"][:, index]), POINT_NAMES, fps, timestamps, stats, dict(
                    coordinate_frame="camera", unit="meters", point_order=HAND_LANDMARK_NAMES,
                    producer="shutu", source_feature=f"hands/joints_cam_m[{side}]",
                    note="supplier camera coordinates; not moved to frame 0"))
            write_feature(
                OUTPUT, f"observation.source.hand_{side}_mano_betas",
                flat(handle["hands/mano/betas"][:, index]),
                [f"beta_{item:02d}" for item in range(10)], fps, timestamps, stats, dict(
                    producer="shutu", source_feature=f"hands/mano/betas[{side}]",
                    model_convention=text(handle.attrs["mano_model_convention"])))
            write_feature(
                OUTPUT, f"observation.source.hand_{side}_mano_global_orient_cam",
                flat(handle["hands/mano/global_orient_cam_axis_angle"][:, index]),
                ["axis_angle_x", "axis_angle_y", "axis_angle_z"], fps, timestamps, stats, dict(
                    coordinate_frame="camera", rotation="axis_angle", producer="shutu",
                    source_feature=f"hands/mano/global_orient_cam_axis_angle[{side}]"))
            write_feature(
                OUTPUT, f"observation.source.hand_{side}_mano_hand_pose",
                flat(handle["hands/mano/hand_pose_axis_angle"][:, index]),
                [f"pose_{joint:02d}_{axis}" for joint in range(15) for axis in ("x", "y", "z")],
                fps, timestamps, stats, dict(
                    coordinate_frame="camera", rotation="axis_angle", producer="shutu",
                    source_feature=f"hands/mano/hand_pose_axis_angle[{side}]"))
            write_feature(
                OUTPUT, f"observation.source.hand_{side}_mano_transl_cam",
                flat(handle["hands/mano/transl_cam_m"][:, index]),
                ["x", "y", "z"], fps, timestamps, stats, dict(
                    coordinate_frame="camera", unit="meters", producer="shutu",
                    source_feature=f"hands/mano/transl_cam_m[{side}]"))
            write_feature(
                OUTPUT, f"observation.source.hand_{side}_mano_wrist_pose_cam",
                flat(handle["hands/mano/wrist_poses_cam"][:, index]),
                [f"r{row}c{col}" for row in range(4) for col in range(4)],
                fps, timestamps, stats, dict(
                    coordinate_frame="camera", pose="4x4", producer="shutu",
                    source_feature=f"hands/mano/wrist_poses_cam[{side}]"))
            write_feature(
                OUTPUT, f"observation.source.hand_{side}_mano_wrist_pose_world",
                flat(handle["hands/mano/wrist_poses_world"][:, index]),
                [f"r{row}c{col}" for row in range(4) for col in range(4)],
                fps, timestamps, stats, dict(
                    coordinate_frame="world", pose="4x4", producer="shutu",
                    source_feature=f"hands/mano/wrist_poses_world[{side}]"))
        write_feature(
            OUTPUT, "observation.source.hand_masks",
            np.column_stack([
                handle["hands/observation_mask"][:, 0], handle["hands/observation_mask"][:, 1],
                handle["hands/camera_valid_mask"][:, 0], handle["hands/camera_valid_mask"][:, 1],
                handle["hands/world_valid_mask"][:, 0], handle["hands/world_valid_mask"][:, 1],
            ]),
            ["left_observation_mask", "right_observation_mask",
             "left_camera_valid_mask", "right_camera_valid_mask",
             "left_world_valid_mask", "right_world_valid_mask"],
            fps, timestamps, stats, dict(producer="shutu", dtype_source="uint8"))
        write_feature(
            OUTPUT, "observation.source.camera_pose_w2c", flat(handle["camera/poses_w2c"]),
            [f"r{row}c{col}" for row in range(4) for col in range(4)],
            fps, timestamps, stats, dict(
                pose="world_to_camera", producer="shutu", source_feature="camera/poses_w2c"))
        write_feature(
            OUTPUT, "observation.source.camera_intrinsics", flat(handle["camera/intrinsics"]),
            [f"r{row}c{col}" for row in range(3) for col in range(3)],
            fps, timestamps, stats, dict(producer="shutu", source_feature="camera/intrinsics"))
        write_feature(
            OUTPUT, "observation.source.camera_distortion", flat(handle["camera/distortion_coefficients"]),
            ["k1", "k2", "p1", "p2", "k3"], fps, timestamps, stats, dict(
                model=text(handle["camera/distortion_model"][()]), producer="shutu",
                source_feature="camera/distortion_coefficients"))
        write_feature(
            OUTPUT, "observation.source.camera_valid_mask",
            np.asarray(handle["camera/valid_mask"]).reshape(-1, 1),
            ["valid_mask"], fps, timestamps, stats, dict(
                producer="shutu", source_feature="camera/valid_mask"))
    stats_path.write_text(json.dumps(dict(episode_index=0, stats=stats), allow_nan=False) + "\n",
                          encoding="utf-8")
    print(f"HumanCoin dataset with all modalities -> {OUTPUT}")


if __name__ == "__main__":
    main()
