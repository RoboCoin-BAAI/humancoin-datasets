#!/usr/bin/env python3
"""把一个 OctoSense 回合目录转换成 L2 LeRobot 布局。

源目录（例如 ``114929145738829824``）：

- ``synapx_recording_*.mcap`` 存放录制数据
- ``episode_meta.json`` 存放任务和设备身份
- ``OCTOSEGO*.yaml`` 存放头戴相机标定
- ``metadata.yaml`` 是 rosbag2 摘要

目标布局遵循 HumanCOIN，同一回合同时写入原始肌电和去噪肌电：

- ``data/chunk-000/episode_000000/<feature>.parquet``
- ``videos/chunk-000/<video_key>/episode_000000.mp4``
- ``meta/{info.json,episodes.jsonl,tasks.jsonl,...}``

相机话题写入四个头带槽位。这份录制只输出头带相机，不写腕部相机和标记流。
腕部肌电保留原始 ``channels_uv``，单位是微伏。消息按 header 时间稳定排序，
缺号的 ``sample_index`` 会补成空槽，样点时间由每批最后一个序号对应该批
header 做 Huber 拟合。缺号、SDK 补点和未知 SDK 标志在通道列里写成 NaN。
肌电 parquet 与 L2 信号布局一致，列是 ``timestamp``、``episode_index``、``ch*``。
拟合参数和无效行计数写入 ``meta/info.json``。腕部 IMU 从 g 和 deg/s 换算成
m/s^2 和 rad/s。时间戳是相对全录最早样点的秒。若目录里有 ``emg_denoised.hdf5``，
按其原有幅值导出，不改数值。
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
import h5py

FPS = 30.0
G = 9.80665
CAMERAS = (
    ("/octosense/ego/stereo/left/image_compressed", "observation.images.headband_left_rgb"),
    ("/octosense/ego/stereo/right/image_compressed", "observation.images.headband_right_rgb"),
    ("/octosense/ego/left_camera/image_compressed", "observation.images.headband_bleft_rgb"),
    ("/octosense/ego/right_camera/image_compressed", "observation.images.headband_bright_rgb"),
)
EMG = (
    ("/octosense/band/hand_left/emg", "observation.left_wrist_emg_raw"),
    ("/octosense/band/hand_right/emg", "observation.right_wrist_emg_raw"),
)
WRIST_IMU = (
    ("/octosense/band/hand_left/imu", "observation.left_wrist_imu"),
    ("/octosense/band/hand_right/imu", "observation.right_wrist_imu"),
)
BOARD_IMU = "/octosense/ego/imu"
BOARD_KEY = "observation.board_imu"
# OctoSense 肌电 flags 的已知取值。0x21 是普通样本，0x28 是每批里的标记样本，
# 0x31 是较少见的正常变体。除此之外都当成未知 SDK 标志，整行写成 NaN。
EMG_KNOWN_FLAGS = frozenset({33, 40, 49})
MAX_EMG_ROWS = 30_000_000
# Huber 权重的转折点，单位是残差的稳健标准差。
HUBER_DELTA = 1.35


# HDF5 support is embedded so this script can be copied and run on its own.
HDF5_SIDES = (
    ("left", "observation.left_wrist_emg_denoise"),
    ("right", "observation.right_wrist_emg_denoise"),
)


def absolute_timestamps_ns(group: h5py.Group) -> np.ndarray:
    """按文件里的公式还原绝对纳秒时间。time_offset_ns 是整步长，起点单独取整。"""
    epoch_ns = int(group.attrs["epoch_reference_ns"])
    grid_ns = int(np.rint(float(group.attrs["grid_start_relative_s"]) * 1_000_000_000))
    offsets = np.asarray(group["time_offset_ns"], dtype=np.int64)
    return np.int64(epoch_ns + grid_ns) + offsets


def masked_emg(group: h5py.Group) -> tuple[np.ndarray, dict[str, int]]:
    """保留滤波幅值；质量掩码仅用于计数。"""
    values = np.asarray(group["emg"], dtype=np.float32)
    quality = group["quality"]
    row_masks = {
        "index_gap": np.asarray(quality["index_missing"], dtype=bool),
        "sdk_filled": np.asarray(quality["sdk_filled"], dtype=bool),
        "emg_missing": np.asarray(quality["emg_missing"], dtype=bool),
    }
    counts = {}
    for name, mask in row_masks.items():
        if mask.shape != (len(values),):
            raise ValueError(f"{name} mask length mismatch")
        counts[name] = int(mask.sum())
    nonfinite = ~np.isfinite(values).all(axis=1)
    counts["channel_invalid"] = int(nonfinite.sum())
    return values, counts


def feature_record(group: h5py.Group, values: np.ndarray, times_s: np.ndarray, invalid_rows: dict) -> dict:
    clock = json.loads(group["processing"].attrs["clock_fit_json"])
    names = [f"ch{index}" for index in range(values.shape[1])]
    duration = float(times_s[-1] - times_s[0])
    return {
        "dtype": "float32",
        "shape": [int(values.shape[1])],
        "names": names,
        "unit": "uV",
        "timestamp_basis": (
            "Processed HDF5 fitted grid: epoch_reference_ns plus grid_start_relative_s "
            "plus time_offset_ns. Filtered emg, not emg_unfiltered."
        ),
        "fps": float(group.attrs["sample_rate_hz"]),
        "window": [-1 / FPS, 0.0],
        "signal": "emg",
        "filter": str(group["processing"].attrs["filter"]),
        "crop_policy": str(group["processing"].attrs["crop_policy"]),
        "quality_status": str(group.attrs["quality_status"]),
        "coverage": {
            "rows": int(values.shape[0]),
            "duration_s": duration,
            "grid_step_ns": 500_000,
            "native_rows": int(group["native/sample_index"].shape[0]),
            "first_native_sample_index": int(group["native/sample_index"][0]),
            "last_native_sample_index": int(group["native/sample_index"][-1]),
        },
        "time_fit": {
            "version": clock["version"],
            "a_s": clock["a"],
            "b_s": clock["b"],
            "epoch_reference_ns": int(group.attrs["epoch_reference_ns"]),
            "grid_start_relative_s": float(group.attrs["grid_start_relative_s"]),
            "solution_valid": bool(clock["solution_valid"]),
            "residual_p50_ms": clock["residual_p50_ms"],
            "residual_p99_ms": clock["residual_p99_ms"],
            "residual_absmax_ms": clock["residual_absmax_ms"],
        },
        "invalid_rows": invalid_rows,
    }


def is_validonly_bandpass(handle: h5py.File) -> bool:
    """只有 emg、missing、timestamp_ns，没有滤波系数和未滤波波形。"""
    group = handle["left"]
    return "timestamp_ns" in group and "missing" in group and "processing" not in group


def read_validonly(handle: h5py.File, source: Path) -> tuple[list, dict]:
    """保留 HDF5 带通幅值，包括 missing 行；缺失计数写入元数据。"""
    prepared = []
    for side, key in HDF5_SIDES:
        group = handle[side]
        values = np.asarray(group["emg"], dtype=np.float32)
        missing = np.asarray(group["missing"], dtype=bool)
        timestamps_ns = np.asarray(group["timestamp_ns"], dtype=np.int64)
        if missing.shape != (values.shape[0],) or timestamps_ns.shape != (values.shape[0],):
            raise SystemExit(f"{side} emg, missing and timestamp_ns have different lengths")
        if len(timestamps_ns) > 1 and not np.all(np.diff(timestamps_ns) == np.diff(timestamps_ns)[0]):
            raise SystemExit(f"{side} timestamp_ns is not a uniform grid")
        channel_invalid = ~np.isfinite(values).all(axis=1)
        step_ns = int(timestamps_ns[1] - timestamps_ns[0]) if len(timestamps_ns) > 1 else 0
        prepared.append(
            (
                side,
                key,
                values,
                timestamps_ns,
                {
                    "dtype": "float32",
                    "shape": [int(values.shape[1])],
                    "names": [f"ch{index}" for index in range(values.shape[1])],
                    "unit": "uV",
                    "timestamp_basis": "HDF5 timestamp_ns; emg values preserved, including missing rows",
                    "fps": (1_000_000_000 / step_ns) if step_ns else 0.0,
                    "window": [-1 / FPS, 0.0],
                    "signal": "emg",
                    "filter": "bandpass waveform stored in the file; no filter coefficients are included",
                    "coverage": {
                        "rows": int(values.shape[0]),
                        "duration_s": 0.0,
                        "grid_step_ns": step_ns,
                    },
                    "invalid_rows": {
                        "missing": int(missing.sum()),
                        "channel_invalid": int(channel_invalid.sum()),
                    },
                },
            )
        )
    source_info = {
        "format": "emg_validonly_bandpass_hdf5",
        "filename": source.name,
        "schema_version": None,
        "source_mcap_filename": None,
        "source_mcap_sha256": None,
        "channel_order": "ch0..ch15 as stored in emg",
        "signal": "bandpass emg preserved as stored; missing count recorded in invalid_rows; row mask retained in source HDF5",
        "omitted_dataset": None,
    }
    return prepared, source_info


def read_processed(handle: h5py.File, source: Path) -> tuple[list, dict]:
    prepared = []
    root_attrs = {key: handle.attrs[key] for key in handle.attrs}
    for side, key in HDF5_SIDES:
        group = handle[side]
        values, invalid_rows = masked_emg(group)
        timestamps_ns = absolute_timestamps_ns(group)
        prepared.append((side, key, values, timestamps_ns, feature_record(group, values, np.zeros(1), invalid_rows)))
    source_info = {
        "format": "processed_emg_hdf5",
        "filename": source.name,
        "schema_version": str(root_attrs["schema_version"]),
        "source_mcap_filename": str(root_attrs["source_mcap_filename"]),
        "source_mcap_sha256": str(root_attrs["source_mcap_sha256"]),
        "channel_order": str(root_attrs["channel_order"]),
        "signal": "filtered emg on the fitted 2000 Hz grid",
        "omitted_dataset": "emg_unfiltered",
    }
    return prepared, source_info


def read_hdf5(source: Path) -> tuple[list, dict]:
    with h5py.File(source, "r") as handle:
        if is_validonly_bandpass(handle):
            prepared, source_info = read_validonly(handle, source)
        else:
            prepared, source_info = read_processed(handle, source)
    for side, key, values, times, record in prepared:
        if values.ndim != 2 or values.shape[1] != 16 or len(values) == 0:
            raise ValueError(f"{side}: expected nonempty Nx16 EMG")
        if times.shape != (len(values),) or np.any(np.diff(times) <= 0):
            raise ValueError(f"{side}: timestamps must match rows and increase strictly")
        record["source"] = {**source_info, "path": str(source.resolve()), "group": side}
    return prepared, source_info


def require_empty_output(output: Path) -> None:
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Refusing to overwrite nonempty output: {output}")


def write_readme(output: Path, origin_ns: int, hdf5_source: Path | None) -> None:
    mask_datasets = []
    if hdf5_source:
        with h5py.File(hdf5_source, "r") as handle:
            for side, _ in HDF5_SIDES:
                for name in ("missing", "quality/index_missing", "quality/sdk_filled", "quality/emg_missing"):
                    if f"{side}/{name}" in handle:
                        mask_datasets.append(f"{side}/{name}")
    payload = {
        "format": "HumanCOIN per-stream Parquet",
        "time_origin_unix_ns": origin_ns,
        "timestamp": "float64 seconds since common earliest output sample; per-stream grids retained",
        "raw_emg": "*_wrist_emg_raw: MCAP amplitudes, index-gap slots and SDK fills as NaN; Huber-fitted sample time",
        "denoised_emg": "*_wrist_emg_denoise: HDF5 emg values preserved, including missing rows; upstream algorithm not inferred",
        "missing": "Counts in info.json invalid_rows; no per-row mask exported",
        "missing_mask_source": str(hdf5_source.resolve()) if hdf5_source else None,
        "missing_mask_datasets": mask_datasets,
        "hardware_synchronization_verified": False,
    }
    (output / "meta" / "readme.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def stamp_nanoseconds(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def optional_bool(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return None


def find_one(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if len(matches) != 1:
        raise SystemExit(f"{directory} has {len(matches)} files matching {pattern}")
    return matches[0]


def load_recording(source: Path):
    mcap_path = find_one(source, "*.mcap")
    cameras = {key: {"time": [], "payload": []} for _, key in CAMERAS}
    emg = {key: [] for _, key in EMG}
    imu = {key: {"time": [], "values": []} for _, key in WRIST_IMU}
    imu[BOARD_KEY] = {"time": [], "values": []}
    topic_to_camera = dict(CAMERAS)
    topic_to_emg = dict(EMG)
    topic_to_imu = dict(WRIST_IMU)
    # 只解码会写入 L2 的话题。空的 headset_calibration 消息不会被读到。
    topics = [*topic_to_camera, *topic_to_emg, *topic_to_imu, BOARD_IMU]
    with mcap_path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for _schema, channel, _message, decoded in reader.iter_decoded_messages(topics=topics):
            topic = channel.topic
            if topic in topic_to_camera:
                bucket = cameras[topic_to_camera[topic]]
                bucket["time"].append(stamp_nanoseconds(decoded.header.stamp))
                bucket["payload"].append(bytes(decoded.data))
            elif topic in topic_to_emg:
                samples = []
                for sample in decoded.samples:
                    flags = getattr(sample, "flags", None)
                    samples.append(
                        {
                            "sample_index": int(sample.sample_index),
                            "channels_uv": [float(value) for value in sample.channels_uv],
                            "sample_stamp_ns": stamp_nanoseconds(sample.sample_stamp),
                            "sdk_filled": optional_bool(getattr(sample, "sdk_filled", None)),
                            "flags": None if flags is None else int(flags),
                        }
                    )
                emg[topic_to_emg[topic]].append(
                    {
                        "header_ns": stamp_nanoseconds(decoded.header.stamp),
                        "samples": samples,
                    }
                )
            elif topic in topic_to_imu:
                bucket = imu[topic_to_imu[topic]]
                for sample in decoded.samples:
                    bucket["time"].append(stamp_nanoseconds(sample.sample_stamp))
                    bucket["values"].append(
                        [float(value) * G for value in sample.accel_g]
                        + [float(value) * math.pi / 180.0 for value in sample.gyro_dps]
                    )
            elif topic == BOARD_IMU:
                bucket = imu[BOARD_KEY]
                acceleration = decoded.linear_acceleration
                gyro = decoded.angular_velocity
                bucket["time"].append(stamp_nanoseconds(decoded.header.stamp))
                bucket["values"].append(
                    [
                        float(acceleration.x),
                        float(acceleration.y),
                        float(acceleration.z),
                        float(gyro.x),
                        float(gyro.y),
                        float(gyro.z),
                    ]
                )
    return mcap_path, cameras, emg, imu


def sort_series(times_ns, rows, origin_ns: int):
    times_ns = np.asarray(times_ns, dtype=np.int64)
    order = np.argsort(times_ns, kind="stable")
    relative = (times_ns[order] - np.int64(origin_ns)) / np.float64(1_000_000_000)
    if rows is None:
        return relative
    return relative, [rows[index] for index in order]


def huber_line(sample_index: np.ndarray, time_ns: np.ndarray) -> dict:
    """拟合 t(k) = t_ref + intercept_rel + slope * (k - k_ref)，单位纳秒。

    每一批只用最后一个 sample_index 和该批 header 组成一个锚点。
    先用相邻锚点步长的中位数起步，再做 Huber 迭代，压低异常 header 的权重。
    """
    index = np.asarray(sample_index, dtype=np.float64)
    stamps = np.asarray(time_ns, dtype=np.int64)
    if len(index) < 2:
        raise SystemExit("EMG Huber fit needs at least two batch tails")
    k_ref = float(index[0])
    t_ref = int(stamps[0])
    centered = index - k_ref
    design = np.column_stack([np.ones(len(index)), centered])
    target = (stamps - np.int64(t_ref)).astype(np.float64)
    steps = np.diff(stamps).astype(np.float64) / np.diff(index)
    slope = float(np.median(steps))
    beta = np.array([float(np.median(target - slope * centered)), slope])
    for _ in range(50):
        residual = target - design @ beta
        median = np.median(residual)
        mad = np.median(np.abs(residual - median))
        scale = mad / 0.6744897501960817
        if not np.isfinite(scale) or scale < 1e-6:
            break
        normalized = residual / scale
        weight = np.ones(len(normalized), dtype=np.float64)
        heavy = np.abs(normalized) > HUBER_DELTA
        weight[heavy] = HUBER_DELTA / np.abs(normalized[heavy])
        sqrt_weight = np.sqrt(weight)
        beta_next, *_ = np.linalg.lstsq(design * sqrt_weight[:, None], target * sqrt_weight, rcond=None)
        if np.max(np.abs(beta_next - beta)) <= 1e-8 * (1.0 + np.max(np.abs(beta))):
            beta = beta_next
            break
        beta = beta_next
    slope = float(beta[1])
    if not np.isfinite(slope) or slope <= 0.0:
        raise SystemExit("EMG Huber fit produced a non-positive sample period")
    return {
        "t_ref_ns": t_ref,
        "k_ref": k_ref,
        "intercept_rel_ns": float(beta[0]),
        "slope_ns": slope,
        "anchors": int(len(index)),
    }


def fitted_timestamps(slots: np.ndarray, fit: dict) -> np.ndarray:
    relative = fit["intercept_rel_ns"] + fit["slope_ns"] * (slots.astype(np.float64) - fit["k_ref"])
    return np.int64(fit["t_ref_ns"]) + np.rint(relative).astype(np.int64)


def assemble_emg(key: str, batches: list[dict]) -> dict:
    """按 header 稳定排序，按缺号补槽，并只为这一侧拟合时间。

    返回的幅值里，缺号、SDK 补点和未知标志是整行 NaN，通道级无效只屏蔽对应通道。
    不保留逐行原因和原始时间戳，只累计各类无效行数。
    """
    ordered = sorted(batches, key=lambda batch: batch["header_ns"])
    native = []
    anchor_index = []
    anchor_header = []
    for batch in ordered:
        samples = batch["samples"]
        if not samples:
            continue
        anchor_index.append(samples[-1]["sample_index"])
        anchor_header.append(batch["header_ns"])
        native.extend((batch["header_ns"], sample) for sample in samples)
    if not native:
        raise SystemExit(f"{key} EMG contains no samples")
    indices = np.asarray([sample["sample_index"] for _, sample in native], dtype=np.int64)
    decreases = np.diff(indices) <= 0
    if np.any(decreases):
        position = int(np.flatnonzero(decreases)[0])
        raise SystemExit(
            f"{key} EMG sample_index must be strictly increasing, "
            f"got {int(indices[position])} then {int(indices[position + 1])}"
        )
    span = int(indices[-1] - indices[0] + 1)
    if span > MAX_EMG_ROWS:
        raise SystemExit(f"{key} EMG sample_index span {span} exceeds {MAX_EMG_ROWS}")
    channel_count = len(native[0][1]["channels_uv"])
    if channel_count == 0:
        raise SystemExit(f"{key} EMG samples have no channels")
    for _, sample in native[1:]:
        if len(sample["channels_uv"]) != channel_count:
            raise SystemExit(f"{key} EMG channel count is not constant")
    fit = huber_line(np.asarray(anchor_index, dtype=np.int64), np.asarray(anchor_header, dtype=np.int64))
    slots = np.arange(indices[0], indices[-1] + 1, dtype=np.int64)
    timestamp_ns = fitted_timestamps(slots, fit)
    if len(timestamp_ns) > 1 and np.any(np.diff(timestamp_ns) <= 0):
        raise SystemExit(f"{key} fitted EMG timestamps are not strictly increasing")

    # 空槽先填 NaN。实测点再按有效性覆盖；整行无效的点保持 NaN。
    values = np.full((span, channel_count), np.nan, dtype=np.float32)
    invalid_rows = {
        "index_gap": int(span - len(native)),
        "sdk_filled": 0,
        "sdk_flag_unknown": 0,
        "channel_invalid": 0,
    }
    offsets = indices - indices[0]
    for ordinal, (_header_ns, sample) in enumerate(native):
        offset = int(offsets[ordinal])
        observed = np.asarray(sample["channels_uv"], dtype=np.float32)
        invalid_channels = ~np.isfinite(observed)
        flags = sample["flags"]
        sdk_filled = sample["sdk_filled"]
        if sdk_filled is None or flags not in EMG_KNOWN_FLAGS:
            invalid_rows["sdk_flag_unknown"] += 1
            continue
        if sdk_filled:
            invalid_rows["sdk_filled"] += 1
            continue
        if invalid_channels.any():
            observed = observed.copy()
            observed[invalid_channels] = np.nan
            invalid_rows["channel_invalid"] += 1
        values[offset] = observed
    return {
        "timestamp_ns": timestamp_ns,
        "values": values,
        "names": [f"ch{index}" for index in range(channel_count)],
        "fit": fit,
        "native_count": int(len(native)),
        "first_sample_index": int(slots[0]),
        "last_sample_index": int(slots[-1]),
        "invalid_rows": invalid_rows,
    }


def relative_seconds(timestamp_ns: np.ndarray, origin_ns: int) -> np.ndarray:
    """拟合纳秒时间减去全录原点，得到 L2 使用的相对秒。"""
    return (timestamp_ns - np.int64(origin_ns)) / np.float64(1_000_000_000)


def write_numeric(path: Path, times: np.ndarray, values: np.ndarray, names: list[str]) -> None:
    columns = {
        "timestamp": pa.array(times, type=pa.float64()),
        "episode_index": pa.array(np.zeros(len(times), dtype=np.int64)),
    }
    for column, name in enumerate(names):
        columns[name] = pa.array(values[:, column].astype(np.float32), type=pa.float32())
    pq.write_table(pa.table(columns), path)


def write_video_index(path: Path, times: np.ndarray) -> None:
    pq.write_table(
        pa.table(
            {
                "timestamp": pa.array(times, type=pa.float64()),
                "episode_index": pa.array(np.zeros(len(times), dtype=np.int64)),
            }
        ),
        path,
    )


def write_master(path: Path, duration: float) -> int:
    count = int(math.floor(duration * FPS)) + 1
    frame = np.arange(count, dtype=np.int64)
    timestamp = (frame / FPS).astype(np.float64)
    pq.write_table(
        pa.table(
            {
                "timestamp": pa.array(timestamp, type=pa.float64()),
                "frame_index": pa.array(frame),
                "episode_index": pa.array(np.zeros(count, dtype=np.int64)),
                "index": pa.array(frame),
                "task_index": pa.array(np.zeros(count, dtype=np.int64)),
            }
        ),
        path,
    )
    return count


def mux_h264(payloads: list[bytes], annex_b: Path, mp4: Path) -> None:
    annex_b.write_bytes(b"".join(payloads))
    copy = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-fflags",
        "+genpts",
        "-r",
        str(int(FPS)),
        "-i",
        str(annex_b),
        "-c:v",
        "copy",
        "-an",
        str(mp4),
    ]
    copied = subprocess.run(copy, check=False)
    if copied.returncode == 0 and mp4.stat().st_size > 0:
        return
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-r",
            str(int(FPS)),
            "-i",
            str(annex_b),
            "-c:v",
            "libx264",
            "-preset", "fast", "-crf", "18",
            "-g", "30", "-keyint_min", "30", "-sc_threshold", "0", "-bf", "0",
            "-movflags", "+faststart",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(mp4),
        ],
        check=True,
    )


def video_properties(path: Path) -> dict:
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,codec_name,pix_fmt,r_frame_rate",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "codec": stream["codec_name"],
        "pix_fmt": stream["pix_fmt"],
    }


def numeric_stats(values: np.ndarray) -> dict:
    if values.size and np.isfinite(values).all():
        return {
            "min": values.min(axis=0).astype(float).tolist(),
            "max": values.max(axis=0).astype(float).tolist(),
            "mean": values.mean(axis=0).astype(float).tolist(),
            "std": values.std(axis=0).astype(float).tolist(),
            "count": [int(values.shape[0])],
        }
    mins, maxs, means, stds = [], [], [], []
    for column in np.atleast_2d(values).T:
        finite = column[np.isfinite(column)]
        if finite.size == 0:
            mins.append(None)
            maxs.append(None)
            means.append(None)
            stds.append(None)
            continue
        mins.append(float(finite.min()))
        maxs.append(float(finite.max()))
        means.append(float(finite.mean()))
        stds.append(float(finite.std()))
    # LeRobot stores one sample count per feature, even when values are missing.
    return {"min": mins, "max": maxs, "mean": means, "std": stds, "count": [len(values)]}


def rate(times: np.ndarray) -> float:
    if len(times) < 2:
        return 0.0
    return float((len(times) - 1) / (times[-1] - times[0]))


def write_metadata(output: Path, source: Path, meta: dict, summary: dict) -> None:
    meta_dir = output / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    source_dir = meta_dir / "source"
    source_dir.mkdir(exist_ok=True)
    for pattern in ("episode_meta.json", "metadata.yaml", "*.msgpack"):
        for path in source.glob(pattern):
            shutil.copy2(path, source_dir / path.name)

    episode = meta["episode_meta"]
    task = episode.get("task_name") or source.name
    (meta_dir / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": task}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (meta_dir / "episodes.jsonl").write_text(
        json.dumps(
            {"episode_index": 0, "tasks": [task], "length": summary["master_frames"]},
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (meta_dir / "episodes_stats.jsonl").write_text(
        json.dumps(
            {"episode_index": 0, "stats": summary["stats"]},
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (meta_dir / "alignment_check.jsonl").write_text(
        json.dumps(
            {
                "episode_index": 0,
                "hardware_synchronization_verified": False,
                "streams": summary["alignment"],
                "note": "EMG time is a Huber fit of batch-tail sample_index to the message header. Invalid raw EMG samples are NaN in the channel columns; row-level reasons are counted in info.json. Other timestamps are ROS header or per-sample stamps. Denoised EMG preserves HDF5 values and timestamps on the same origin. Checks cover stored timestamps only; hardware synchronization is unverified.",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    calibration_paths = sorted(source.glob("OCTOSEGO*.yaml"))
    if calibration_paths:
        calibration_dir = output / "calibrations"
        calibration_dir.mkdir()
        for path in calibration_paths:
            shutil.copy2(path, calibration_dir / path.name)
    (meta_dir / "collect_info.jsonl").write_text(
        json.dumps(
            {
                "episode_index": 0,
                "session": source.name,
                "collector_id": episode.get("user_name", ""),
                "hardware": {
                    "ego": episode.get("device_sn_list", {}).get("ego", ""),
                    "emg_left": episode.get("device_sn_list", {}).get("left_wristband", ""),
                    "emg_right": episode.get("device_sn_list", {}).get("right_wristband", ""),
                    "position": "none",
                    "cameras": summary["camera_topics"],
                },
                "status": "success" if episode.get("success") else "unknown",
                "task_name": task,
                "instruction": episode.get("instruction", ""),
                "source_metadata": episode,
                "export": {
                    "profile": "L2",
                    "converter": "convert_octosense_to_l2.py",
                    "time_origin_unix": summary["origin"] / 1_000_000_000,
                    "time_origin_unix_ns": summary["origin"],
                    "native_sample_counts": summary["counts"],
                    "no_recorded_audio": True,
                    "no_wrist_cameras": True,
                    "no_marker": True,
                    "no_derived_pose": True,
                },
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (meta_dir / "info.json").write_text(
        json.dumps(summary["info"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def build_info(master_frames: int, features: dict) -> dict:
    return {
        "codebase_version": "v3.1",
        "robot_type": None,
        "master_feature": "observation.images.headband_left_rgb" if "observation.images.headband_left_rgb" in features else next(k for k in features if k.startswith("observation.")),
        "fps": FPS,
        "total_episodes": 1,
        "total_frames": master_frames,
        "total_tasks": 1,
        "total_videos": sum(feature["dtype"] == "video" for feature in features.values()),
        "total_chunks": 1,
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "splits": {"train": "0:1"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}/{feature_key}.parquet",
        "index_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}/master_index.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }


def convert(source: Path, output: Path) -> None:
    require_empty_output(output)
    meta = json.loads(find_one(source, "episode_meta.json").read_text(encoding="utf-8"))
    _mcap, cameras, emg_batches, imu = load_recording(source)
    emg_tables = {key: assemble_emg(key, batches) for key, batches in emg_batches.items() if any(b["samples"] for b in batches)}
    hdf5_source = source / "emg_denoised.hdf5"
    denoised, _ = read_hdf5(hdf5_source) if hdf5_source.exists() else ([], None)
    starts = [int(t["timestamp_ns"][0]) for t in emg_tables.values()]
    starts += [int(t[0]) for _, _, _, t, _ in denoised]
    starts += [min(map(int, b["time"])) for groups in (cameras, imu) for b in groups.values() if b["time"]]
    if not starts:
        raise ValueError("No convertible streams")
    origin = min(starts)
    episode = output / "data" / "chunk-000" / "episode_000000"
    video_root = output / "videos" / "chunk-000"
    episode.mkdir(parents=True)
    scratch = output / ".h264"
    scratch.mkdir(exist_ok=True)

    features = {}
    stats = {}
    alignment = {}
    counts = {}
    duration = 0.0
    emg_channels = 0

    for key, table in emg_tables.items():
        # 与 L2-011 的信号表对齐：只写相对时间和通道幅值，无效样本体现在 NaN 上。
        times = relative_seconds(table["timestamp_ns"], origin)
        values = table["values"]
        names = table["names"]
        emg_channels = len(names)
        write_numeric(episode / f"{key}.parquet", times, values, names)
        basis = (
            "Huber fit t(k)=a+b*k from batch-tail sample_index to message header.stamp; "
            "channels_uv in uV; index gaps, SDK fills, and unknown SDK flags are NaN"
        )
        features[key] = {
            "dtype": "float32",
            "shape": [emg_channels],
            "names": names,
            "unit": "uV",
            "timestamp_basis": basis,
            "fps": rate(times),
            "window": [-1 / FPS, 0.0],
            "coverage": {
                "first_sample_index": table["first_sample_index"],
                "last_sample_index": table["last_sample_index"],
                "rows": int(len(times)),
                "native_rows": table["native_count"],
            },
            "time_fit": {
                "anchors": table["fit"]["anchors"],
                "slope_ns": table["fit"]["slope_ns"],
                "t_ref_ns": table["fit"]["t_ref_ns"],
                "k_ref": table["fit"]["k_ref"],
                "intercept_rel_ns": table["fit"]["intercept_rel_ns"],
            },
            "invalid_rows": table["invalid_rows"],
        }
        stats[key] = numeric_stats(values)
        alignment[key] = stream_alignment(times, basis)
        counts[key] = int(len(times))
        duration = max(duration, float(times[-1]))

    for side, key, values, timestamps_ns, record in denoised:
        times = relative_seconds(timestamps_ns, origin)
        write_numeric(episode / f"{key}.parquet", times, values, record["names"])
        record["coverage"]["duration_s"] = float(times[-1] - times[0])
        features[key] = record
        stats[key] = numeric_stats(values)
        alignment[key] = stream_alignment(times, record["timestamp_basis"])
        counts[key] = len(times)
        duration = max(duration, float(times[-1]))

    for key, bucket in imu.items():
        if not bucket["time"]:
            continue
        times, rows = sort_series(bucket["time"], bucket["values"], origin)
        values = np.asarray(rows, dtype=np.float32)
        names = ["ax", "ay", "az", "gx", "gy", "gz"]
        write_numeric(episode / f"{key}.parquet", times, values, names)
        basis = (
            "sensor_msgs/Imu header stamp; m/s^2 and rad/s"
            if key == BOARD_KEY
            else "ROS ImuSample.sample_stamp; accel g to m/s^2, gyro deg/s to rad/s"
        )
        features[key] = {
            "dtype": "float32",
            "shape": [6],
            "names": names,
            "unit": ["m/s^2", "m/s^2", "m/s^2", "rad/s", "rad/s", "rad/s"],
            "timestamp_basis": basis,
            "fps": rate(times),
            "window": [-1 / FPS, 0.0],
        }
        stats[key] = numeric_stats(values)
        alignment[key] = stream_alignment(times, basis)
        counts[key] = int(len(times))
        duration = max(duration, float(times[-1]))

    camera_topics = {}
    for topic, key in CAMERAS:
        if not cameras.get(key, {}).get("time"):
            continue
        times = sort_series(cameras[key]["time"], None, origin)
        order = np.argsort(np.asarray(cameras[key]["time"]), kind="stable")
        payloads = [cameras[key]["payload"][index] for index in order]
        video_dir = video_root / key
        video_dir.mkdir(parents=True)
        mp4 = video_dir / "episode_000000.mp4"
        mux_h264(payloads, scratch / f"{key}.h264", mp4)
        probed = video_properties(mp4)
        write_video_index(episode / f"{key}.parquet", times)
        features[key] = {
            "dtype": "video",
            "shape": [probed["height"], probed["width"], 3],
            "names": ["h", "w", "c"],
            "fps": FPS,
            "tolerance_s": 1.0 / FPS,
            "source_topic": topic,
            "video_info": {
                "video.fps": FPS,
                "video.codec": probed["codec"],
                "video.pix_fmt": probed["pix_fmt"],
                "video.is_depth_map": False,
                "has_audio": False,
            },
        }
        alignment[key] = stream_alignment(times, "CompressedImage header stamp")
        counts[key] = int(len(times))
        camera_topics[key] = topic
        duration = max(duration, float(times[-1]))

    for name, dtype in (
        ("timestamp", "float64"),
        ("frame_index", "int64"),
        ("episode_index", "int64"),
        ("index", "int64"),
        ("task_index", "int64"),
    ):
        features[name] = {"dtype": dtype, "shape": [1], "names": None}

    master_frames = write_master(episode / "master_index.parquet", duration)
    shutil.rmtree(scratch)
    summary = {
        "master_frames": master_frames,
        "stats": stats,
        "alignment": alignment,
        "counts": counts,
        "origin": origin,
        "emg_channels": emg_channels,
        "camera_topics": camera_topics,
        "info": build_info(master_frames, features),
    }
    summary["info"]["source"] = {
        "mcap": str(_mcap.resolve()), "time_origin_unix_ns": origin,
        "denoised_hdf5": str(hdf5_source.resolve()) if denoised else None,
    }
    if not camera_topics:
        summary["info"].pop("video_path", None)
    write_metadata(output, source, meta, summary)
    write_readme(output, origin, hdf5_source if denoised else None)
    print(f"wrote {output}")
    for key, count in counts.items():
        print(f"  {key}: {count}")
    print(f"  master_index: {master_frames}")


def stream_alignment(times: np.ndarray, basis: str) -> dict:
    return {
        "samples": int(len(times)),
        "first": float(times[0]),
        "last": float(times[-1]),
        "basis": basis,
        "timestamps_finite": bool(np.isfinite(times).all()),
        "strictly_increasing": bool(np.all(np.diff(times) > 0)),
        "duplicate_intervals": int(np.count_nonzero(np.diff(times) == 0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    convert(args.source.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
