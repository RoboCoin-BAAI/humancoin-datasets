"""Convert one Zhangyudongli MCAP episode into a rectified stereo HumanCOIN sample."""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from sensors import export_sensors

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("mf_layout", REPO / "src/mf_lerobot/utils.py")
layout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def remux(samples, path, fps, ffmpeg):
    subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-f", "h264", "-r", str(fps),
         "-i", "pipe:0", "-an", "-c:v", "copy", str(path)],
        input=b"".join(packet for _, packet in samples), check=True,
    )


SIDES = ("left", "right")
TOPICS = [f"/octosense/ego/{stream}/image_compressed"
          for stream in ("stereo/left", "stereo/right")]
FEATURES = [f"observation.images.head_{name}"
            for name in ("left_rectified", "right_rectified")]


def read_stereo(path):
    streams = {topic: [] for topic in TOPICS}
    with path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for _, channel, _, image in reader.iter_decoded_messages(topics=TOPICS):
            if image.format.lower() != "h264":
                raise ValueError(f"Unexpected image encoding: {image.format}")
            stamp = image.header.stamp
            streams[channel.topic].append((stamp.sec * 10**9 + stamp.nanosec, bytes(image.data)))
    for topic, packets in streams.items():
        if not packets or any(a[0] >= b[0] for a, b in zip(packets, packets[1:])):
            raise ValueError(f"Missing or non-increasing capture timestamps: {topic}")
    return list(streams.values())


def rectify_calibration(raw):
    cameras = [next(camera for camera in raw.values() if camera["rostopic"] == topic)
               for topic in TOPICS]
    size = tuple(cameras[0]["resolution"])
    matrices, distortions = [], []
    for camera in cameras:
        if (camera["camera_model"], camera["distortion_model"], tuple(camera["resolution"])) != (
                "pinhole", "equidistant", size):
            raise ValueError("Expected matching equidistant stereo calibrations")
        fx, fy, cx, cy = camera["intrinsics"]
        matrices.append(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]))
        distortions.append(np.asarray(camera["distortion_coeffs"], dtype=float))
    transform = np.asarray(cameras[1]["T_cn_cnm1"], dtype=float)
    imu_transform = np.asarray(cameras[1]["T_cam_imu"]) @ np.linalg.inv(cameras[0]["T_cam_imu"])
    if not np.allclose(transform, imu_transform, atol=1e-6):
        raise ValueError("Stereo and IMU extrinsics disagree")
    r1, r2, p1, p2, q = cv2.fisheye.stereoRectify(
        matrices[0], distortions[0], matrices[1], distortions[1], size,
        transform[:3, :3], transform[:3, 3], flags=cv2.CALIB_ZERO_DISPARITY,
        balance=0.0,
    )
    if p2[0, 3] >= 0 or abs(p2[1, 3]) > 1e-6:
        raise ValueError("Expected horizontal left-reference stereo")
    # Keep the stereo axes and baseline while limiting peripheral perspective stretch.
    focal = float(np.mean([k[i, i] for k in matrices for i in (0, 1)]))
    output_size = (1200, 900)
    cx = (output_size[0] - 1) / 2
    # Keep the upper edge of the 1000x800 rectification and extend only below it.
    cy = (562 - 1) / 2 + 40
    tx = p2[0, 3] / p1[0, 0]
    p1 = np.array([[focal, 0, cx, 0], [0, focal, cy, 0], [0, 0, 1, 0]])
    p2 = p1.copy()
    p2[0, 3] = focal * tx
    q = np.array([[1, 0, 0, -cx], [0, 1, 0, -cy],
                  [0, 0, 0, focal], [0, 0, -1 / tx, 0]])
    maps = [cv2.fisheye.initUndistortRectifyMap(k, d, r, p, output_size, cv2.CV_16SC2)
            for k, d, r, p in zip(matrices, distortions, (r1, r2), (p1, p2))]
    return size, output_size, maps, dict(zip(("R1", "R2", "P1", "P2", "Q"), (r1, r2, p1, p2, q)))


def write_rectified_camchains(directory, raw, stereo, size):
    """Write Kalibr-style camera chains for the exported stereo streams."""
    chains = {}
    for i, (topic, feature) in enumerate(zip(TOPICS, FEATURES)):
        camera = next(item for item in raw.values() if item["rostopic"] == topic)
        rect = np.eye(4)
        rect[:3, :3] = stereo[f"R{i + 1}"]
        projection = stereo[f"P{i + 1}"]
        chains[f"cam{i}"] = dict(
            T_cam_imu=(rect @ camera["T_cam_imu"]).tolist(),
            timeshift_cam_imu=camera["timeshift_cam_imu"],
            camera_model="pinhole", distortion_model="radtan",
            distortion_coeffs=[0.0] * 4, cam_overlaps=[1 - i],
            intrinsics=[float(projection[r, c]) for r, c in ((0, 0), (1, 1), (0, 2), (1, 2))],
            resolution=list(size), rostopic=f"{topic.rsplit('/', 1)[0]}/image_rect",
            video_feature=feature,
        )
    for i in range(1, len(chains)):
        previous, current = chains[f"cam{i-1}"], chains[f"cam{i}"]
        current["T_cn_cnm1"] = (np.asarray(current["T_cam_imu"])
                               @ np.linalg.inv(previous["T_cam_imu"])).tolist()
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in (
        ("camera_imu-camchain-imucam.yaml", chains),
        ("camera-camchain.yaml", {
            key: {k: v for k, v in camera.items() if k not in {"T_cam_imu", "timeshift_cam_imu"}}
            for key, camera in chains.items()
        }),
    ):
        (directory / name).write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")


def encode_rectified(source, target, selected, maps, input_size, size, fps, ffmpeg, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open {source}")
        command = [ffmpeg, "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "pipe:0",
                   "-an", "-c:v", "libx264", "-threads", "4", "-preset", "fast",
                   "-g", "30", "-keyint_min", "30", "-sc_threshold", "0", "-bf", "0",
                   "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            count = 0
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if frame.shape[:2] != input_size[::-1]:
                        raise ValueError(f"Calibration and video resolution differ: {source}")
                    if count in selected:
                        if maps is not None:
                            frame = cv2.remap(frame, *maps, cv2.INTER_LINEAR)
                        encoder.stdin.write(frame.tobytes())
                    count += 1
                encoder.stdin.close()
                if encoder.wait() or count != expected:
                    raise ValueError(f"Encoding failed or decoded {count} of {expected} frames")
            except BaseException:
                encoder.kill()
                raise
    finally:
        capture.release()


def longest_continuous_segment(timestamps, fps):
    cuts = np.flatnonzero(np.diff(timestamps) > 1.5e9 / fps) + 1
    boundaries = [0, *cuts, len(timestamps)]
    start, end = max(zip(boundaries, boundaries[1:]),
                     key=lambda bounds: timestamps[bounds[1] - 1] - timestamps[bounds[0]])
    return timestamps[start:end], len(cuts)


def convert(source, output, ffmpeg):
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    (recording,) = source.glob("*.mcap")
    (calibration,) = (*source.glob("synapx_sn_ego_*.yaml"), *source.glob("OCTOSEGO*.yaml"))
    raw_calibration = yaml.safe_load(calibration.read_text(encoding="utf-8"))
    metadata = json.loads((source / "episode_meta.json").read_text(encoding="utf-8"))["episode_meta"]
    fps = float(metadata["fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid source FPS")
    task = metadata.get("task_name") or source.name
    input_size, size, maps, stereo = rectify_calibration(raw_calibration)
    streams = read_stereo(recording)
    timestamps = sorted(set.intersection(*({stamp for stamp, _ in stream} for stream in streams)))
    if not timestamps:
        raise ValueError("No frames share a capture timestamp across the stereo pair")
    original = timestamps
    timestamps, gap_count = longest_continuous_segment(original, fps)
    crop = (timestamps[0], timestamps[-1]) if gap_count else None
    if crop:
        print(f"Found {gap_count} camera gaps; retained {len(timestamps)}/{len(original)} frames "
              f"from {(crop[0]-original[0])/1e9:.3f}s to {(crop[1]-original[0])/1e9:.3f}s",
              flush=True)
    paired = set(timestamps)
    count = len(timestamps)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".zhangyudongli-", dir=output.parent) as tmp:
        work = Path(tmp)
        stage = work / "dataset"
        data = stage / "data/chunk-000/episode_000000"
        data.mkdir(parents=True)
        common = dict(timestamp=pa.array((np.asarray(timestamps, dtype=np.int64) - timestamps[0]) / 1e9),
                      episode_index=pa.array(np.zeros(count, dtype=np.int64)))
        features = {}
        manifest = dict(dataset_name=source.name, sequence_name="episode_000000",
                        reference_camera="left", videos={}, intrinsics={}, camera_features={},
                        stereo_pair=[key.rsplit(".", 1)[-1] for key in FEATURES],
                        frame_policy="exact ROS header timestamp match", synchronization_checked=True,
                        extrinsics={"baseline_m": float(-stereo["P2"][0, 3] / stereo["P2"][0, 0])},
                        source_episode=str(output / data.relative_to(stage)))
        for i, (side, key, samples) in enumerate(zip(SIDES, FEATURES, streams)):
            p = stereo[f"P{i + 1}"]
            intrinsics = [float(p[0, 0]), float(p[1, 1]), float(p[0, 2]), float(p[1, 2])]
            width, height = size
            raw_video = work / f"{side}.mp4"
            relative = layout.DEFAULT_VIDEO_PATH.format(episode_chunk=0, episode_index=0, video_key=key)
            remux(samples, raw_video, fps, ffmpeg)
            selected = {i for i, (stamp, _) in enumerate(samples) if stamp in paired}
            encode_rectified(raw_video, stage / relative, selected, maps[i], input_size,
                             size, fps, ffmpeg, len(samples))
            pq.write_table(pa.table(common), data / f"{key}.parquet")
            features[key] = dict(dtype="video", shape=[height, width, 3], names=["h", "w", "c"],
                                 fps=fps, tolerance_s=0.02, info={
                                     "video.fps": fps, "video.codec": "h264", "video.height": height,
                                     "video.width": width, "video.channels": 3, "video.pix_fmt": "yuv420p",
                                     "video.is_depth_map": False, "has_audio": False})
            manifest["camera_features"][side] = key
            manifest["videos"][side] = dict(path=str(output / relative), fps=fps, width=width,
                                            height=height, frame_count=count)
            manifest["intrinsics"][side] = dict(zip(("fx", "fy", "cx", "cy"), intrinsics))
        indices = pa.array(range(count), type=pa.int64())
        pq.write_table(pa.table(dict(common, frame_index=indices, index=indices,
                                    task_index=common["episode_index"])), data / "master_index.parquet")
        signal_features, signal_stats = export_sensors(
            recording, data, timestamps, crop=crop)
        features.update(signal_features)
        info = layout.create_empty_dataset_info(fps, {**features, **layout.DEFAULT_FEATURES},
                                                 master_feature=FEATURES[0], robot_type="ego")
        info.update(total_episodes=1, total_frames=count, total_tasks=1, total_videos=len(FEATURES),
                    splits={"train": "0:1"}, codebase_version="v2.1")
        if crop:
            info["capture_crop"] = dict(start_ns=crop[0], end_ns=crop[1],
                                        original_frames=len(original), gap_count=gap_count)
        write_json(stage / "meta/info.json", info)
        for name, row in (("episodes", dict(episode_index=0, tasks=[task], length=count)),
                          ("tasks", dict(task_index=0, task=task)),
                          ("episodes_stats", dict(episode_index=0, stats=signal_stats))):
            (stage / f"meta/{name}.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        write_json(stage / "calibrations/dataset_manifest.json", manifest)
        write_json(stage / "calibrations/rectify_params.yaml", {k: v.tolist() for k, v in stereo.items()})
        write_json(stage / "calibrations/source_geometry.json", raw_calibration)
        write_rectified_camchains(stage / "calibrations", raw_calibration, stereo, size)
        stage.rename(output)
    print(f"Converted {count} synchronized stereo frames -> {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    cv2.setNumThreads(4)
    convert(args.source, args.output_dir, args.ffmpeg)
