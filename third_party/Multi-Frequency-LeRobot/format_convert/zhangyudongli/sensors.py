"""Export native Zhangyudongli hardware streams on the rectified video timeline."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from convert_octosense_to_l2 import assemble_emg, numeric_stats, read_hdf5, write_numeric


HEAD = "/octosense/ego/imu"
WRISTS = {f"/octosense/band/hand_{side}/{kind}": (side, kind)
          for side in ("left", "right") for kind in ("imu", "emg")}
IMU_COLUMNS = ["ax", "ay", "az", "gx", "gy", "gz"]


def nanoseconds(stamp):
    return stamp.sec * 10**9 + stamp.nanosec


def export_sensors(recording, data, video_stamps):
    """Write the HumanCOIN signal tables."""
    streams = {topic: [] for topic in (HEAD, *WRISTS)}
    emg_batches = {topic: [] for topic, (_, kind) in WRISTS.items() if kind == "emg"}
    with recording.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for _, channel, _, message in reader.iter_decoded_messages(topics=streams):
            topic = channel.topic
            if topic in emg_batches:
                emg_batches[topic].append(dict(
                    header_ns=nanoseconds(message.header.stamp),
                    samples=[dict(sample_index=s.sample_index, channels_uv=s.channels_uv,
                                  sample_stamp_ns=nanoseconds(s.sample_stamp),
                                  sdk_filled=s.sdk_filled, flags=s.flags) for s in message.samples],
                ))
            samples = message.samples if topic in WRISTS else (message,)
            for sample in samples:
                stamp = sample.sample_stamp if topic in WRISTS else message.header.stamp
                streams[topic].append((nanoseconds(stamp), sample))

    origin = video_stamps[0]
    features, stats = {}, {}
    for topic, samples in streams.items():
        if not samples:
            continue
        samples.sort(key=lambda row: row[0])
        stamps, messages = zip(*samples)
        clock = (np.asarray(stamps, dtype=np.int64) - origin) / 1e9

        if topic == HEAD:
            name = "headband_imu"
        else:
            side, kind = WRISTS[topic]
            name = f"{side}_wrist_{kind}"

        if topic == HEAD:
            columns = IMU_COLUMNS
            values = [[getattr(vector, axis)
                       for vector in (msg.linear_acceleration, msg.angular_velocity)
                       for axis in "xyz"] for msg in messages]
            units = ["m/s^2"] * 3 + ["rad/s"] * 3
        elif name.endswith("_imu"):
            columns = IMU_COLUMNS
            values = [[*(np.asarray(msg.accel_g) * 9.80665), *np.deg2rad(msg.gyro_dps)]
                      for msg in messages]
            units = ["m/s^2"] * 3 + ["rad/s"] * 3
        else:
            key = f"observation.{name}_raw"
            emg = assemble_emg(key, emg_batches[topic])
            ts = (emg["timestamp_ns"] - origin) / 1e9
            write_numeric(data / f"{key}.parquet", ts, emg["values"], emg["names"])
            features[key] = dict(dtype="float32", shape=[len(emg["names"])], names=emg["names"],
                                 unit="uV", fps=float((len(ts)-1)/(ts[-1]-ts[0])),
                                 window=[-0.033, 0.0], time_fit=emg["fit"],
                                 invalid_rows=emg["invalid_rows"], source_topic=topic,
                                 timestamp_basis="Huber fit from batch-tail index and header stamp")
            stats[key] = numeric_stats(emg["values"])
            continue
        array = np.asarray(values, dtype=np.float32)
        if array.shape != (len(samples), len(columns)) or not np.isfinite(array).all():
            raise ValueError(f"Invalid samples for {topic}")
        feature = f"observation.{name}"
        pq.write_table(pa.table(dict(
            timestamp=clock, episode_index=np.zeros(len(clock), dtype=np.int64),
            **{column: array[:, i] for i, column in enumerate(columns)},
        )), data / f"{feature}.parquet")
        rate = (len(clock) - 1) / (clock[-1] - clock[0]) if clock[-1] > clock[0] else 0.0
        features[feature] = dict(dtype="float32", shape=[len(columns)],
                                 names=None if name.endswith("_emg") else columns,
                                 units=units, fps=rate, tolerance_s=max(0.005, 3 / rate) if rate else 0.05,
                                 window=[-0.033, 0.0], source_topic=topic)
        stats[feature] = dict(min=array.min(0).tolist(), max=array.max(0).tolist(),
                              mean=array.mean(0).tolist(), std=array.std(0).tolist(), count=[len(clock)])
    denoised = recording.parent / "emg_denoised.hdf5"
    if denoised.is_file():
        signals, _ = read_hdf5(denoised)
        for _, key, values, stamps, record in signals:
            ts = (stamps - origin) / 1e9
            write_numeric(data / f"{key}.parquet", ts, values, record["names"])
            features[key] = record
            stats[key] = numeric_stats(values)
    return features, stats
