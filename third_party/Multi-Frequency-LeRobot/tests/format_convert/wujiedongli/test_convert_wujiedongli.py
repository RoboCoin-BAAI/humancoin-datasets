import json
from pathlib import Path
import shutil
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from format_convert.wujiedongli import convert_wujiedongli as converter


def test_convert_writes_master_on_left_capture_clock(tmp_path, monkeypatch):
    batch = tmp_path / "batch_0000001"
    converted = tmp_path / "wujiedongli_humancoin" / batch.name
    source, output = batch / "task-1", converted / "task-1-episode_000000"
    data_path = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
    video_path = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    episode = {"episode_index": 0, "length": 2, "tasks": ["test"],
               "dataset_from_index": 0, "dataset_to_index": 2,
               "data/chunk_index": 0, "data/file_index": 0}
    columns = dict(timestamp=[0., 1 / 30], frame_index=[0, 1], index=[0, 1],
                   episode_index=[0, 0], task_index=[0, 0],
                   left_rgb_timestamp=[0., .035], right_rgb_timestamp=[0., .035],
                   depth_timestamp=[0., .035], head_pose=[[1.] * 7, [3.] * 7],
                   quality_flags=[0, 1])
    columns.update({key: [1., 1.] for key in converter.CALIBRATION_COLUMNS})
    left_transform = [[1., 0., 0., .03], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]
    right_transform = [[1., 0., 0., -.03], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]
    stereo_transform = [[1., 0., 0., -.06], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]
    depth_transform = [[1., 0., 0., .025], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]
    intrinsics = [2., 0., 1., 0., 2., 1., 0., 0., 1.]
    depth_intrinsics = [3., .1, 1., 0., 2., 1., 0., 0., 1.]
    for side in ("left", "right"):
        columns[f"{side}_intrinsics"] = [intrinsics, intrinsics]
        columns[f"{side}_distortion"] = [[.1, 0., 0., 0.]] * 2
    columns["depth_intrinsics"] = [depth_intrinsics, depth_intrinsics]
    for key, matrix in (("left_extrinsics_w2c", left_transform), ("right_extrinsics_w2c", right_transform),
                        ("depth_extrinsics_w2c", depth_transform), ("right_extrinsics_left2right", stereo_transform)):
        columns[key] = [[value for row in matrix for value in row]] * 2
    columns["stereo_baseline_m"] = [.06, .06]
    columns["depth_scale"] = [.001, .001]
    for key in converter.MOTIONS.values():
        if key != "head_pose":
            columns[key] = [[0.] * 63, [1.] * 63]
    target = source / data_path.format(chunk_index=0, file_index=0)
    target.parent.mkdir(parents=True)
    pq.write_table(pa.table(columns), target)
    features = {converter.IMU: {"dtype": "float64"}}
    for key in (converter.SOURCE_LEFT, converter.SOURCE_RIGHT, converter.SOURCE_DEPTH):
        relative = video_path.format(video_key=key, chunk_index=0, file_index=0)
        target = source / relative
        target.parent.mkdir(parents=True)
        target.write_bytes(key.encode())
        if key == converter.SOURCE_DEPTH:
            episode[f"depths/{key}/path"] = relative
            features[key] = {"dtype": "image", "shape": [2, 2, 3], "info": {"depth.dtype": "uint16"}}
        else:
            features[key] = {"dtype": "video", "shape": [2, 2, 3], "info": {"video.fps": 30}}
            episode.update({f"videos/{key}/chunk_index": 0, f"videos/{key}/file_index": 0,
                            f"videos/{key}/from_timestamp": 0.})
    imu = "sensors/observation.imu/chunk-000/episode-000000.csv"
    episode["sensors/observation.imu/path"] = imu
    episode.update({"sensors/observation.imu/from_index": 0, "sensors/observation.imu/to_index": 2})
    (source / imu).parent.mkdir(parents=True)
    header = ",".join(("episode_index", "timestamp", *converter.IMU_COLUMNS.values()))
    (source / imu).write_text(header + "\n0,-1,1,2,3,4,5,6\n0,-0.99,2,3,4,5,6,7\n")

    second = dict(episode, episode_index=1, tasks=["second"], dataset_from_index=2, dataset_to_index=4)
    second["data/file_index"] = 1
    pq.write_table(pa.table({**columns, "episode_index": [1, 1], "index": [2, 3], "task_index": [2, 2]}),
                   source / data_path.format(chunk_index=0, file_index=1))
    for key in (converter.SOURCE_LEFT, converter.SOURCE_RIGHT, converter.SOURCE_DEPTH):
        relative = video_path.format(video_key=key, chunk_index=0, file_index=1)
        (source / relative).write_bytes((key + "-second").encode())
        if key == converter.SOURCE_DEPTH:
            second[f"depths/{key}/path"] = relative
        else:
            second[f"videos/{key}/file_index"] = 1
    second_imu = imu.replace("episode-000000", "episode-000001")
    second["sensors/observation.imu/path"] = second_imu
    (source / second_imu).write_text(header + "\n1,-2,1,2,3,4,5,6\n1,-1.99,2,3,4,5,6,7\n")

    meta = source / "meta"
    (meta / "episodes/chunk-000").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([episode, second]), meta / "episodes/chunk-000/file-000.parquet")
    camera_model = dict(camera_model="pinhole", distortion_model="radtan", distortion_coeffs=[0.1, 0., 0., 0.],
                        intrinsics=[2., 2., 1., 1.], resolution=[2, 2])
    left_camera = dict(camera_model, T_cam_imu=left_transform, timeshift_cam_imu=.001,
                       cam_overlaps=[1], rostopic="/cam0/image_raw")
    right_camera = dict(camera_model, T_cam_imu=right_transform, timeshift_cam_imu=.002,
                        T_cn_cnm1=stereo_transform, cam_overlaps=[0], rostopic="/cam1/image_raw")
    second_right_camera = dict(right_camera, timeshift_cam_imu=.003)
    calibration = {str(index): {"camera_calibration": {
        "schema_version": 1,
        "ego_std": {
            "common_calibration": {"cam0": left_camera, "cam1": camera},
            "calibration": {"R1": [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]},
            "source_file": "/ego-std/calibration",
            "source_sha256": f"{index:064x}",
        },
    }} for index, camera in enumerate((right_camera, second_right_camera))}
    (meta / "info.json").write_text(json.dumps({
        "codebase_version": "v3.0", "robot_type": "LivUMI-Ego-Std", "fps": 30, "chunks_size": 1000,
        "total_frames": 4, "total_episodes": 2, "total_tasks": 2, "splits": {"train": "0:2"},
        "data_path": data_path, "video_path": video_path, "features": features,
        "depth": dict(encoding="drgb", codec="h264", pix_fmt="yuv444p", aligned_to=converter.SOURCE_LEFT,
                      depth_scale=.001, invalid_value=0, unit="mm"),
        "head_pose": dict(pose_convention="T_episode_start_camera",
                          reference_frame=f"episode-initial {converter.SOURCE_LEFT} optical frame",
                          translation_unit="m", quaternion_order="xyzw"),
        "hand_keypoints": {"joint_names": [converter.re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name).lower()
                                           for name in converter.HAND_LANDMARK_NAMES]},
        "source_episode_metadata": calibration,
    }))
    (meta / "episodes_stats.jsonl").write_text('{"episode_index":0,"stats":{}}\n{"episode_index":1,"stats":{}}\n')
    (meta / "tasks.jsonl").write_text('{"task_index":0,"task":"test"}\n{"task_index":2,"task":"second"}\n')

    copied_sources = []
    encoded_sources = []

    def copy_video(src, dst, spec, count, *, ffmpeg):
        assert count == 2
        assert ffmpeg == shutil.which(sys.executable)
        copied_sources.append(src.name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)

    def encode_rgb_video(src, dst, spec, count, *, ffmpeg, encode_threads=4):
        assert count == 2
        assert ffmpeg == shutil.which(sys.executable)
        assert encode_threads == 4
        encoded_sources.append(src.name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)

    nvidia_calls = []

    def nvidia_convert(command, *, check):
        assert command[1] == str(converter.NVIDIA_SCRIPT) and check
        assert command[2:4] == ["--repo-id", "dataset"] and command[4] == "--root"
        staged = Path(command[5]) / "dataset"
        assert staged != source and staged.is_relative_to(converted)
        nvidia_calls.append(staged)
        source_info = json.loads((source / "meta/info.json").read_text())
        staged_info_file = staged / "meta/info.json"
        staged_info = json.loads(staged_info_file.read_text())
        assert "shape" not in source_info["features"][converter.IMU]
        assert staged_info["features"][converter.IMU]["shape"] == [6]
        assert (staged / "meta/tasks.parquet").is_file()
        records = converter.pq.read_table(staged / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
        assert len(records) == staged_info["total_episodes"]
        for record in records:
            index = record["episode_index"]
            path = staged / data_path.format(chunk_index=0, file_index=index)
            table = pq.read_table(path)
            if index == 0:
                # A changed timestamp identifies the intermediate as the input to HumanCOIN export.
                table = table.set_column(table.schema.get_field_index("left_rgb_timestamp"),
                                         "left_rgb_timestamp", pa.array([0., .034]))
            output = path.with_name(f"episode_{index:06d}.parquet")
            pq.write_table(table, output)
        staged_info.update(codebase_version="v2.1",
                           data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
        staged_info_file.write_text(json.dumps(staged_info))

    monkeypatch.setattr(converter.subprocess, "run", nvidia_convert)
    monkeypatch.setattr(converter, "copy_video", copy_video)
    monkeypatch.setattr(converter, "encode_rgb_video", encode_rgb_video)
    assert converter.main(["--source", str(batch), "--output-dir", str(converted),
                           "--ffmpeg", sys.executable]) == 0
    second_output = output.with_name("task-1-episode_000001")
    shutil.rmtree(second_output)
    (output / "existing_annotation.json").write_text("{}")
    processed = []

    def on_episode(sample):
        if sample == output:
            assert not second_output.exists()
        assert (sample / "meta/info.json").is_file()
        processed.append(sample)

    assert converter.convert(source, converted, ffmpeg=sys.executable, resume=True, on_episode=on_episode) == (1, 0)
    assert processed == [output, second_output]
    assert (output / "existing_annotation.json").is_file() and (second_output / "meta/info.json").is_file()
    assert len(nvidia_calls) == 2 and all(not path.exists() for path in nvidia_calls)
    assert converter.main(["--source", str(batch), "--output-dir", str(converted), "--resume"]) == 0
    assert len(nvidia_calls) == 2
    single_source = tmp_path / "selected"
    shutil.copytree(source / "meta", single_source / "meta")
    source_info, rows, stats, tasks = converter.read_task_metadata(single_source)
    for relative in converter.episode_files(source_info, rows[1]):
        destination = single_source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, destination)
    selected = converted / "selected-episode_000001"
    converter.convert_downloaded_episode(single_source, selected, source_info, rows[1], stats, tasks,
                                         ffmpeg=sys.executable)
    assert (selected / "data/chunk-000/episode_000000/master_index.parquet").is_file()
    data = output / "data/chunk-000/episode_000000"
    assert pq.read_table(data / "master_index.parquet")["timestamp"].to_pylist() == [0., .034]
    assert pq.read_table(data / f"{converter.POSE}.parquet")["x"].to_pylist() == [1., 3.]
    imu_table = pq.read_table(data / f"{converter.IMU}.parquet")
    assert imu_table["timestamp"].to_pylist() == [-1., -.99]
    assert imu_table["gz"].to_pylist() == [6., 7.]
    info = json.loads((output / "meta/info.json").read_text())
    assert info["codebase_version"] == "v2.1" and info["master_feature"] == converter.LEFT
    assert info["master_feature"] == "observation.images.head_left_rectified"
    assert info["features"][converter.POSE]["reference_frame"] == f"episode-initial {converter.LEFT} optical frame"
    assert info["robot_type"] == "ego"
    assert set(info["features"]) == (set(converter.layout.DEFAULT_FEATURES) | set(converter.MOTIONS)
                                     | set(converter.CAMERA_CLOCKS) | {converter.IMU})
    assert "source_episode_metadata" not in info
    assert {p.stem for p in data.glob("*.parquet")} == (
        set(converter.MOTIONS) | set(converter.CAMERA_CLOCKS) | {converter.IMU, "master_index"}
    )
    assert "calibration_path" not in info
    calibration_dir = output / "calibrations"
    imucam_chain = {
        "cam0": dict(left_camera, video_feature=converter.LEFT),
        "cam1": dict(right_camera, video_feature=converter.RIGHT),
    }
    camera_chain = {cam: {key: value for key, value in camera.items()
                          if key not in {"T_cam_imu", "timeshift_cam_imu"}}
                    for cam, camera in imucam_chain.items()}
    assert yaml.safe_load((calibration_dir / "camera-camchain.yaml").read_text()) == camera_chain
    assert yaml.safe_load((output / converter.IMUCAM_PATH).read_text()) == imucam_chain
    assert {path.name for path in calibration_dir.iterdir()} == {
        "camera-camchain.yaml", "dataset_manifest.json", "source_camera_calibration.json",
        "camera_imu-camchain-imucam.yaml",
    }
    assert json.loads((calibration_dir / "source_camera_calibration.json").read_text()) == calibration["0"]["camera_calibration"]
    manifest = json.loads((calibration_dir / "dataset_manifest.json").read_text())
    assert manifest["camera_features"] == {"left": converter.LEFT, "right": converter.RIGHT, "depth": converter.DEPTH}
    assert manifest["rectified"] is False and manifest["path_base"] == "session"
    assert manifest["calibration_source"] == dict(camera_chain=converter.CAMCHAIN_PATH, translation_unit="m",
                                                  source_camera_calibration="calibrations/source_camera_calibration.json",
                                                  camera_imu_chain=converter.IMUCAM_PATH)
    assert manifest["extrinsics"]["baseline_m"] == .06
    assert manifest["extrinsics"]["left_to_right"] == stereo_transform
    assert manifest["extrinsics"]["world_to_camera"] == dict(left=left_transform, right=right_transform, depth=depth_transform)
    assert manifest["depth_scale"] == .001
    assert manifest["intrinsics"]["depth"] == dict(fx=3., fy=2., cx=1., cy=1.,
                                                   matrix=[depth_intrinsics[i:i+3] for i in (0, 3, 6)])
    assert manifest["intrinsics"]["left"]["distortion_coeffs"] == [.1, 0., 0., 0.]
    assert (output / manifest["source_episode"]) == data
    for video in manifest["videos"].values():
        assert (output / video["path"]).is_file()
        assert pq.read_metadata(output / video["timestamp_path"]).num_rows == video["frame_count"] == 2
    for side in ("left", "right"):
        assert Path(manifest["videos"][side]["path"]).parent.name == f"observation.images.head_{side}_rectified"
        assert (output / manifest["videos"][side]["path"]).read_bytes() == f"observation.images.{side}_rgb".encode()
        rgb_info = info["features"][f"observation.images.head_{side}_rectified"]["info"]
        for field, expected in converter.RGB_INFO_METADATA.items():
            assert rgb_info[field] == expected
    assert converter.rgb_info_matches_spec(info)
    assert len(encoded_sources) == 8 and len(copied_sources) == 4
    depth_key = "observation.images.depth_head_left_rectified"
    depth_info = info["features"][depth_key]["info"]
    assert depth_info["video.is_depth_map"] and depth_info["depth.dtype"] == "uint16"
    assert depth_info["depth.encoding"] == "drgb" and depth_info["depth.scale"] == .001
    assert depth_info["depth.aligned_to"] == converter.LEFT and depth_info["depth.unit"] == "mm"
    assert "video.crf" not in depth_info and depth_info["video.pix_fmt"] == "yuv444p"
    assert converter.SOURCE_DEPTH not in info["features"]
    assert pq.read_table(data / f"{depth_key}.parquet")["timestamp"].to_pylist() == [0., .035]
    depth = output / info["video_path"].format(video_key=depth_key, episode_chunk=0, episode_index=0)
    assert depth.read_bytes() == converter.SOURCE_DEPTH.encode()
    other = second_output
    other_info = json.loads((other / "meta/info.json").read_text())
    assert other_info["total_episodes"] == other_info["total_tasks"] == 1
    assert other_info["total_frames"] == 2
    assert yaml.safe_load((other / converter.CAMCHAIN_PATH).read_text()) == camera_chain
    assert yaml.safe_load((other / converter.IMUCAM_PATH).read_text()) == {
        **imucam_chain, "cam1": dict(second_right_camera, video_feature=converter.RIGHT),
    }
    other_manifest = json.loads((other / "calibrations/dataset_manifest.json").read_text())
    assert json.loads((other / other_manifest["calibration_source"]["source_camera_calibration"]).read_text()) == (
        calibration["1"]["camera_calibration"]
    )
    other_episode = json.loads((other / "meta/episodes.jsonl").read_text())
    assert other_episode == dict(episode_index=0, length=2, tasks=["second"])
    assert json.loads((other / "meta/tasks.jsonl").read_text()) == dict(task_index=0, task="second")
    data = other / "data/chunk-000/episode_000000"
    master = pq.read_table(data / "master_index.parquet")
    assert master["index"].to_pylist() == [0, 1]
    assert master["episode_index"].to_pylist() == master["task_index"].to_pylist() == [0, 0]
    assert pq.read_table(data / f"{converter.IMU}.parquet")["episode_index"].to_pylist() == [0, 0]
    assert (other / depth.relative_to(output)).read_bytes() == (converter.SOURCE_DEPTH + "-second").encode()


def _make_video(ffmpeg, path, *, frames=60, width=64, height=64, fps=30, preset="veryfast", crf="23",
                gop="250", bf="3", pix_fmt="yuv420p", lossless=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate={fps}",
        "-frames:v", str(frames), "-an", "-c:v", "libx264", "-preset", preset,
        "-g", str(gop), "-bf", str(bf), "-pix_fmt", pix_fmt,
    ]
    if lossless:
        cmd.extend(["-qp", "0"])
    else:
        cmd.extend(["-crf", str(crf)])
    cmd.extend(["-movflags", "+faststart", str(path)])
    subprocess.run(cmd, check=True)


def test_encode_rgb_video_matches_spec(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not available")
    legacy_left = tmp_path / "legacy_left.mp4"
    _make_video(ffmpeg, legacy_left, frames=65, preset="veryfast", crf="23", gop="250", bf="3")
    assert not converter.video_matches_rgb_spec(legacy_left, width=64, height=64, count=65, fps=30)

    encoded_left = tmp_path / "encoded_left.mp4"
    spec = {"shape": [64, 64, 3], "fps": 30.0}
    converter.encode_rgb_video(legacy_left, encoded_left, spec, 65, ffmpeg=ffmpeg, encode_threads=2)
    assert converter.video_matches_rgb_spec(encoded_left, width=64, height=64, count=65, fps=30, check_decode=True)

    wrong_gop = tmp_path / "wrong_gop.mp4"
    _make_video(ffmpeg, wrong_gop, frames=65, preset="fast", crf="18", gop="60", bf="0")
    assert not converter.video_matches_rgb_spec(wrong_gop, width=64, height=64, count=65, fps=30)

    wrong_bf = tmp_path / "wrong_bf.mp4"
    _make_video(ffmpeg, wrong_bf, frames=65, preset="fast", crf="18", gop="30", bf="2")
    assert not converter.video_matches_rgb_spec(wrong_bf, width=64, height=64, count=65, fps=30)
