"""Convert one Jiazi independent-stereo delivery event to HumanCOIN."""

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import av
import numpy as np
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq


spec = importlib.util.spec_from_file_location(
    "mf_layout", Path(__file__).resolve().parents[2] / "src/mf_lerobot/utils.py")
layout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload, lines=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False,
                               indent=None if lines else 2) + "\n", encoding="utf-8")


def timestamps(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values) or not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
        raise ValueError("Expected finite, strictly increasing delivery timestamps")
    return values


def index_columns(times):
    return dict(timestamp=times, episode_index=np.zeros(len(times), dtype=np.int64))


def write_signal(data, key, times, values, names, units, features, stats):
    times = timestamps(times)
    if values.shape != (len(times), len(names)):
        raise ValueError(f"Signal shape does not match timestamps: {key}")
    columns = index_columns(times)
    columns.update({name: values[:, i] for i, name in enumerate(names)})
    pq.write_table(pa.table(columns), data / f"{key}.parquet")
    rate = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0
    features[key] = dict(dtype="float32", shape=[len(names)], names=names, units=units,
                         fps=rate, window=[-1 / 30, 0], timestamp_clock="event delivery clock")
    finite = np.isfinite(values)
    summary = {}
    for name, operation in (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std)):
        summary[name] = [float(operation(column[valid], axis=0)) if valid.any() else None
                         for column, valid in zip(values.T.astype(np.float64), finite.T)]
    stats[key] = dict(**summary, count=[len(times)], finite_counts=finite.sum(axis=0).tolist())


def read_emg(path):
    meta = read_json(path)
    signals, clocks = [], []
    for seg in meta["segments"]:
        signals.append(np.fromfile(path.parent / seg["signal"], dtype="<f4").reshape(
            seg["samples"], meta["channels"]))
        clocks.append(np.fromfile(path.parent / seg["timestamps"], dtype="<f8").reshape(seg["samples"]))
    times, values = np.concatenate(clocks), np.concatenate(signals)
    if len(times) != meta["samples"]:
        raise ValueError(f"EMG sample count mismatch: {path}")
    return times, values, meta


def rotated_calibration(raw):
    """Transform the unrectified per-eye calibration to the output pixel frames."""
    axes = np.diag([-1, -1, 1])
    width, height = raw["image_size"]
    result = dict(image_size=[width, height], source="stereo_calibration.json",
                  rotation_degrees=180, rectified=False,
                  stereo_transform="X_right = R @ X_left + T; T in millimeters")
    for side in ("left", "right"):
        if raw["recording_geometry"][f"{side}_crop"][2:] != [width, height]:
            raise ValueError("Source eye crop must match its calibrated pixel size")
        key = f"{side}_intrinsics"
        params = raw[key]
        k1, k2, p1, p2, k3 = params["dist"]
        result[key] = dict(params, cx=width - 1 - params["cx"], cy=height - 1 - params["cy"],
                           dist=[k1, k2, -p1, -p2, k3])
    stereo = raw["stereo_extrinsics"]
    result["stereo_extrinsics"] = dict(stereo, R=(axes @ stereo["R"] @ axes).tolist(),
                                      T=(axes @ stereo["T"]).tolist())
    if raw.get("cam_imu"):
        imu = raw["cam_imu"]
        result["cam_imu"] = {k: v for k, v in imu.items()
                             if k not in {"rpy_deg_roll_pitch_yaw", "calib_pixel_frame"}}
        translation = imu["t_cam_imu_m"]
        if translation is not None and all(value is not None for value in translation):
            translation = (axes @ translation).tolist()
        result["cam_imu"].update(R_cam_imu=(axes @ imu["R_cam_imu"]).tolist(),
                                 t_cam_imu_m=translation,
                                 calib_pixel_frame="rotated_left_eye")
    return result


def split_stereo(source, targets, geometry, ffmpeg):
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        width, height = stream.width, stream.height
    crops = []
    for side in ("left", "right"):
        x, y, w, h = geometry[f"{side}_crop"]
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
            raise ValueError(f"Invalid {side} crop for {width}x{height} SBS recording")
        crops.append(f"[{side}in]crop={w}:{h}:{x}:{y}:exact=1,hflip,vflip[{side}]")
    command = [ffmpeg, "-nostdin", "-v", "error", "-filter_complex_threads", "4",
               "-noautorotate", "-i", str(source), "-filter_complex",
               "[0:v:0]split=2[leftin][rightin];" + ";".join(crops)]
    for side, target in targets.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        command.extend(["-map", f"[{side}]", "-an", "-fps_mode", "passthrough",
                        "-enc_time_base", "1/1000", "-c:v", "libx264", "-threads", "4",
                        "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                        "-g", "30", "-keyint_min", "30", "-sc_threshold", "0", "-bf", "0",
                        "-movflags", "+faststart", str(target)])
    subprocess.run(command, check=True)


def convert(source, output, ffmpeg="ffmpeg"):
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    session = read_json(source / "session.json")
    separate = session.get("video_layout") == "separate_left_right_files"
    if not separate and session.get("video") != "stereo.mp4":
        raise ValueError("Expected independent MP4 files or native stereo.mp4")
    clock = read_json(source / session["clock_map"])
    mapping = clock.get("video_to_delivery")
    if not mapping:
        raise ValueError("Missing video_to_delivery clock map")
    if isinstance(mapping[0], dict):
        if any(row["frame_index"] != i for i, row in enumerate(mapping)):
            raise ValueError("Clock map frame indices must be contiguous")
        start = mapping[0]["source_video_time_s"]
        mapping = [(row["source_video_time_s"] - start, row["delivery_time_s"]) for row in mapping]
    video_pts, times = map(timestamps, zip(*mapping))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".jiazi-", dir=output.parent) as temp:
        stage = Path(temp) / "dataset"
        data = stage / "data/chunk-000/episode_000000"
        data.mkdir(parents=True)
        features, stats = {}, {}
        targets = {side: stage / layout.DEFAULT_VIDEO_PATH.format(
            episode_chunk=0, episode_index=0, video_key=f"observation.images.head_{side}")
            for side in ("left", "right")}
        geometry = None
        if not separate:
            source_calibration = read_json(source / session["calibration"])
            geometry = source_calibration["recording_geometry"]
            output_calibration = rotated_calibration(source_calibration)
            split_stereo(source / session["video"], targets, geometry, ffmpeg)
        for side, target in targets.items():
            key = f"observation.images.head_{side}"
            src = source / session["videos"][side] if separate else target
            with av.open(str(src)) as container:
                stream = container.streams.video[0]
                pts = sorted(float(packet.pts * stream.time_base) for packet in container.demux(stream)
                             if packet.pts is not None)
                if len(pts) != len(times) or not np.allclose(pts, video_pts, rtol=0, atol=2e-6):
                    raise ValueError(f"{side} MP4 PTS differ from the delivery clock map")
                width, height, rate = stream.width, stream.height, float(stream.average_rate)
                codec, pixel_format = stream.codec_context.name, stream.codec_context.pix_fmt
            features[key] = dict(dtype="video", shape=[height, width, 3], names=["h", "w", "c"],
                                 fps=rate, tolerance_s=0.02, info={
                                     "video.fps": rate, "video.codec": codec, "video.height": height,
                                     "video.width": width, "video.channels": 3, "video.pix_fmt": pixel_format,
                                     "video.is_depth_map": False, "has_audio": False})
            if separate:
                target.parent.mkdir(parents=True)
                shutil.copyfile(src, target)
            pq.write_table(pa.table(index_columns(times)), data / f"{key}.parquet")
            emg_time, emg, meta = read_emg(source / session["emg"][side]["metadata"])
            write_signal(data, f"observation.{side}_wrist_emg_raw", emg_time, emg,
                         [f"dim_{i}" for i in range(meta["channels"])],
                         [meta["signal_units"]] * meta["channels"], features, stats)

        imu = csv.read_csv(source / session["camera_imu"])
        imu_fields = ["ax_mg", "ay_mg", "az_mg", "gx_mdps", "gy_mdps", "gz_mdps"]
        values = np.column_stack([imu[k].to_numpy() for k in imu_fields])
        values *= [9.80665e-3] * 3 + [np.pi / 180000] * 3
        write_signal(data, "observation.headband_imu", imu["delivery_time_s"].to_numpy(),
                     values.astype(np.float32), ["ax", "ay", "az", "gx", "gy", "gz"],
                     ["m/s^2"] * 3 + ["rad/s"] * 3, features, stats)

        indices = np.arange(len(times), dtype=np.int64)
        pq.write_table(pa.table(dict(index_columns(times), frame_index=indices, index=indices,
                                    task_index=np.zeros_like(indices))), data / "master_index.parquet")
        info = layout.create_empty_dataset_info(30, {**features, **layout.DEFAULT_FEATURES},
                                                 master_feature="observation.images.head_left",
                                                 robot_type="human_ego")
        info.update(total_episodes=1, total_frames=len(times), total_tasks=1, total_videos=2,
                    splits={"train": "0:1"}, codebase_version="v2.1")
        task = session["event_id"]
        write_json(stage / "meta/info.json", info)
        write_json(stage / "meta/episodes.jsonl", dict(episode_index=0, tasks=[task], length=len(times)), True)
        write_json(stage / "meta/tasks.jsonl", dict(task_index=0, task=task), True)
        write_json(stage / "meta/episodes_stats.jsonl", dict(episode_index=0, stats=stats), True)
        write_json(stage / "meta/jiazi_source.json", session)
        shutil.copytree(source / "calibration", stage / "calibrations")
        shutil.copytree(source / "annotations", stage / "annotation")
        shutil.copyfile(source / session["clock_map"], stage / "calibrations/video_frames.json")
        if geometry is not None:
            write_json(stage / "calibrations/stereo_calibration_rotated.json", output_calibration)
            write_json(stage / "calibrations/video_transform.json", {
                "operation": "crop each eye, then rotate each eye 180 degrees",
                "source_crops_xywh": {side: geometry[f"{side}_crop"] for side in targets},
                "pixel_mapping": "u_out = width - 1 - u_eye; v_out = height - 1 - v_eye",
                "applied_stereo_rectification": False,
                "calibration_pixel_frame": "source unrotated eye crop",
                "output_calibration": "stereo_calibration_rotated.json",
            })
        stage.rename(output)
    print(f"Converted {session['event_id']}: {len(times)} stereo frames -> {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--joint-clips", type=Path,
                        help="Export joint video/EMG clips; use semantic boundaries above 180 seconds")
    args = parser.parse_args()
    if args.joint_clips is None:
        convert(args.source, args.output_dir, args.ffmpeg)
    else:
        from split_jiazi import split

        if args.output_dir.exists():
            raise FileExistsError(args.output_dir)
        args.output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".jiazi-convert-", dir=args.output_dir.parent) as tmp:
            converted = Path(tmp) / "converted"
            convert(args.source, converted, args.ffmpeg)
            split(converted, args.output_dir, args.ffmpeg, args.joint_clips)
