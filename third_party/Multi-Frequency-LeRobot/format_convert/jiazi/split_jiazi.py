"""Split one converted Jiazi event on its video timeline."""

import argparse
from bisect import bisect_right
import csv
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


EPISODE = Path("data/chunk-000/episode_000000")


def windows(times, duration):
    boundaries = list(np.arange(0, duration, 120.0))
    if len(boundaries) > 1 and duration - boundaries[-1] < 60.0:
        boundaries.pop()
    boundaries.append(duration)
    starts = np.searchsorted(times, boundaries[:-1])
    return list(zip(starts, [*starts[1:], len(times)], boundaries[1:]))


def write_json(path, value, lines=False):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False,
                               indent=None if lines else 2) + "\n", encoding="utf-8")


def video_timing(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate)
        pts = np.sort([float(packet.pts * stream.time_base) for packet in container.demux(stream)
                       if packet.pts is not None])
        return pts, fps


def cut_video(source, output, first, last, ffmpeg):
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-i", str(source), "-an",
                    "-vf", f"trim=start_frame={first}:end_frame={last},setpts=PTS-STARTPTS",
                    "-frames:v", str(last - first), "-fps_mode", "passthrough",
                    "-enc_time_base", "1/1000", "-c:v", "libx264", "-threads", "4",
                    "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-g", "30", "-keyint_min", "30", "-sc_threshold", "0", "-bf", "0",
                    "-movflags", "+faststart", str(output)], check=True)


def joint_windows(path, event, times, find_cuts):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = [row for row in csv.DictReader(stream) if row["event"] == event]
    previous = 0
    for row in rows:
        first = int(row["first_frame"])
        last = int(row["end_frame_exclusive"])
        end = float(row["end_s"])
        if (not previous <= first < last <= len(times)
                or not float(row["start_s"]) <= times[first] <= times[last - 1] <= end
                or (last < len(times) and times[last] < end)):
            raise ValueError(f"Clip manifest does not match the video clock: {event}, clip {row['clip']}")
        previous = last
        if end - times[first] >= 5:
            suggestions = find_cuts(float(times[first]), end) if end - times[first] > 180 else []
            while end - times[first] > 180:
                earliest = times[first] + 30
                limit = min(times[first] + 180, end - 30)
                candidates = [t for t in suggestions if earliest <= t <= limit]
                boundary = bisect_right(times, max(candidates, default=limit), first + 1, last) - 1
                if boundary <= first or times[boundary] < earliest:
                    boundary = bisect_right(times, limit, first + 1, last) - 1
                if boundary <= first or times[boundary] < earliest:
                    raise ValueError(f"No suitable frame boundary in clip {row['clip']} of {event}")
                if not candidates or times[boundary] < min(candidates) - 0.05:
                    print(f"{event}: no usable task boundary; using {times[boundary]:.3f}s", flush=True)
                yield first, boundary, float(times[boundary])
                first = boundary
            yield first, last, end


def split(source, output, ffmpeg, joint_clips=None):
    if output.exists():
        raise FileExistsError(output)
    meta = source / "meta"
    info = json.loads((meta / "info.json").read_text(encoding="utf-8"))
    source_meta = json.loads((meta / "jiazi_source.json").read_text(encoding="utf-8"))
    master = pq.read_table(source / EPISODE / "master_index.parquet")
    times = master["timestamp"].to_numpy()
    duration = max(float(source_meta["recorded_seconds"]), times[-1])
    tables = {p.stem: pq.read_table(p) for p in (source / EPISODE).glob("observation.*.parquet")}
    video_keys = {key for key in tables if info["features"][key]["dtype"] == "video"}
    videos = {key: Path(info["video_path"].format(video_key=key, episode_chunk=0, episode_index=0))
              for key in video_keys}
    for key in video_keys:
        pts, _ = video_timing(source / videos[key])
        if len(pts) != len(times) or not np.allclose(pts - pts[0], times - times[0], atol=0.001, rtol=0):
            raise ValueError(f"Video PTS do not match the master clock: {key}")
    if joint_clips is not None:
        from semantic_cuts import suggest_cuts

        def find_cuts(start, end):
            origin = float(times[0])
            video = source / videos["observation.images.head_left"]
            return [origin + t for t in suggest_cuts(video, start - origin, end - origin, ffmpeg)]

        cuts = list(joint_windows(joint_clips, source_meta["event_id"], times, find_cuts))
    else:
        cuts = windows(times, duration)
    if not cuts:
        print(f"No joint clip of at least 5 seconds: {source_meta['event_id']}", flush=True)
        return
    if any(last <= first for first, last, _ in cuts):
        raise ValueError("A planned clip contains no video frames")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".jiazi-split-") as tmp:
        stage = Path(tmp) / "clips"
        for number, (first, last, end) in enumerate(cuts, 1):
            origin = float(times[first])
            if joint_clips is None and last < len(times):
                end = float(times[last])
            name = f"{source_meta['event_id']}_clip_{number:03d}"
            root = stage / name
            data = root / EPISODE
            data.mkdir(parents=True)
            (root / "meta").mkdir()
            count = int(last - first)
            indices = np.arange(count, dtype=np.int64)
            index = master.slice(int(first), count).to_pydict()
            index.update(timestamp=times[first:last] - origin, frame_index=indices, index=indices)
            pq.write_table(pa.table(index, schema=master.schema), data / "master_index.parquet")
            features = dict(info["features"])
            dropped = {}
            for key, table in tables.items():
                if key in video_keys:
                    clip = table.slice(int(first), count)
                    relative = videos[key]
                    cut_video(source / relative, root / relative, first, last, ffmpeg)
                    actual, fps = video_timing(root / relative)
                    if len(actual) != count or not np.allclose(actual, times[first:last] - origin,
                                                              atol=0.001, rtol=0):
                        raise ValueError(f"Clipped video PTS mismatch: {name} {key}")
                    features[key] = dict(features[key], fps=fps,
                                         info={**features[key]["info"], "video.fps": fps})
                else:
                    ts = table["timestamp"].to_numpy()
                    if joint_clips is not None:
                        clip = table.filter((ts >= origin) & (ts < end))
                    else:
                        # Keep sensor preroll and tail for the original fixed-length split.
                        clip = table.filter(((ts >= origin) | (first == 0))
                                            & ((ts < end) | (last == len(times))))
                    if key.endswith("_wrist_emg_raw"):
                        names = info["features"][key]["names"]
                        present = np.logical_or.reduce([np.isfinite(clip[col].to_numpy()) for col in names])
                        dropped[key] = int((~present).sum())
                        clip = clip.filter(present)
                if not len(clip):
                    features.pop(key)
                    continue
                clip = clip.set_column(0, "timestamp", pa.array(clip["timestamp"].to_numpy() - origin))
                pq.write_table(clip, data / f"{key}.parquet")
            clip_info = dict(info, fps=30, total_frames=count, features=features)
            write_json(root / "meta/info.json", clip_info)
            task = source_meta["event_id"]
            write_json(root / "meta/tasks.jsonl", dict(task_index=0, task=task), True)
            write_json(root / "meta/episodes.jsonl", dict(episode_index=0, length=count, tasks=[task]), True)
            write_json(root / "meta/episodes_stats.jsonl", dict(episode_index=0, stats={}), True)
            write_json(root / "meta/jiazi_clip.json", dict(source_event=task, source_start_s=origin,
                       source_end_s=end, source_frame_range=[int(first), int(last)], dropped_emg_rows=dropped))
            calibration = root / "calibrations"
            calibration.mkdir()
            for path in (source / "calibrations").glob("*.json"):
                if path.name != "video_frames.json":
                    shutil.copyfile(path, calibration / path.name)
            print(f"{name}: {count} frames, [{origin:.3f}, {end:.3f}) seconds", flush=True)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--joint-clips", type=Path,
                        help="Joint video/EMG clips; use semantic boundaries above 180 seconds")
    args = parser.parse_args()
    split(args.source, args.output_dir, args.ffmpeg, args.joint_clips)
