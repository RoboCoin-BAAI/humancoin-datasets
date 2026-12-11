import json
from pathlib import Path
import shutil
import sys

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from format_convert.tashizhineng import convert_tashizhineng as converter


def test_convert_exports_only_declared_streams(tmp_path, monkeypatch):
    source, output = tmp_path / "source", tmp_path / "output"
    cameras = {**converter.CHEST, **converter.WRIST_VIDEOS}
    dimensions = [f"{camera}.{axis}" for camera in cameras for axis in converter.POSE_DIMENSIONS]
    dimensions += [f"{side}_skeleton.{point}.{axis}" for side in ("left", "right")
                   for point in ["palm", *converter.HAND_POINTS.values()] for axis in "xyz"]
    vectors = pa.array([list(range(len(dimensions)))], type=pa.list_(pa.float64(), len(dimensions)))
    features = {key: {"shape": [1]} for key in converter.MASTER_SCHEMA.names}
    features.update({camera: {"shape": [1536, 1920, 3]} for camera in cameras})
    features["observation.state"] = {"names": dimensions, "shape": [len(dimensions)]}
    (source / "meta").mkdir(parents=True)
    converter.write_json(source / "meta/info.json", {
        "total_frames": 1, "total_episodes": 1, "fps": 30, "features": features,
    })
    converter.write_json(source / "meta/camera_calibration.json", {})
    (source / "meta/episodes.jsonl").write_text('{"episode_index":0,"length":1}\n')
    source_table = source / "data/chunk-000/episode_000000.parquet"
    source_table.parent.mkdir(parents=True)
    indices = {key: [0] for key in converter.MASTER_SCHEMA.names}
    pq.write_table(pa.table({**indices, "observation.state": vectors}), source_table)
    for camera in cameras:
        path = source / converter.VIDEO_PATH.format(key=camera)
        path.parent.mkdir(parents=True)
        path.write_bytes(b"video")

    projection = [[1, 0, 0, -0.06], [0, 1, 0, 0], [0, 0, 1, 0]]
    params = dict(R1=[], R2=[], P1=projection, P2=projection, Q=[[0.0] * 4 for _ in range(4)])
    video_info = dict.fromkeys(converter.VIDEO_INFO_FIELDS, 0)
    video_info["video.fps"] = 30
    monkeypatch.setattr(converter, "stereo", lambda *_: ((None, None), params))
    monkeypatch.setattr(converter, "rectify_video", lambda src, dst, *_: shutil.copyfile(src, dst))
    monkeypatch.setattr(converter, "verify_video", lambda *_: video_info)
    converter.convert(source, output, "m")

    poses = {"observation.left_chest_camera_pose", "observation.right_chest_camera_pose",
             *(f"observation.{name}_pose" for name in converter.WRIST_CAMERAS.values())}
    hands = {"observation.left_hand_points", "observation.right_hand_points"}
    streams = poses | hands | set(cameras.values())
    data = output / converter.EPISODE_PATH
    assert {p.stem for p in data.iterdir()} == streams | {"master_index"}
    assert {p.name for p in (output / "meta").iterdir()} == {
        "info.json", "episodes.jsonl", "episodes_stats.jsonl", "tasks.jsonl",
    }
    assert {p.name for p in (output / "calibrations").iterdir()} == {
        "dataset_manifest.json", "rectify_params.yaml", "source_camera_calibration.json",
    }
    info = json.loads((output / "meta/info.json").read_text())
    assert set(info["features"]) == streams | set(indices)
    stats = json.loads((output / "meta/episodes_stats.jsonl").read_text())["stats"]
    assert set(stats) == poses | hands
    hand = pq.read_table(data / "observation.left_hand_points.parquet")
    assert len(hand.column_names) == 65 and "palm_x" not in hand.column_names
    assert hand["wrist_x"].to_pylist() == [dimensions.index("left_skeleton.base.x")]
