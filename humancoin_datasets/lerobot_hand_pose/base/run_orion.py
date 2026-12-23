"""Estimate Orion-S hand joints from rectified stereo, without depth maps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time

# Set native pool sizes before importing NumPy, OpenCV or PyTorch in spawned workers.
if __name__ in ("__main__", "__mp_main__"):
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["OPENCV_FFMPEG_THREADS"] = "1"

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from humancoin_datasets.lerobot_fast_foundation_depth.base.compute import episode_inputs
from humancoin_datasets.lerobot_headband_integrity.L1.run import discover
from humancoin_datasets.lerobot_stereo_rectification.L1.compute import publish_files
from humancoin_datasets.upload_data.ks3 import atomic_json
from .fusion import COLUMNS


def matrix(k):
    return np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]], float)


def cpu_limit():
    limits = [len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1]
    root = Path("/sys/fs/cgroup")
    for folder in (root, root / "cpu", root / "cpu,cpuacct"):
        try:
            if (folder / "cpu.max").is_file():
                quota, period = (folder / "cpu.max").read_text().split()
            else:
                quota = (folder / "cpu.cfs_quota_us").read_text()
                period = (folder / "cpu.cfs_period_us").read_text()
            if quota != "max" and int(quota) > 0:
                limits.append(max(1, int(quota) // int(period)))
        except (OSError, ValueError, ZeroDivisionError):
            continue
    return min(limits)


def thread_plan(cpus, workers):
    budget = max(1, cpus * 4 // (5 * workers))
    decoder = min(2, max(1, budget // 4))
    return min(4, max(1, budget - 2 * decoder - 1)), decoder


def complete(episode, features, camera, times):
    for side in ("left", "right"):
        key = f"observation.hand_{side}_points"
        meta = features.get(key, {})
        if (meta.get("method") != "stereo_hand_tracking" or meta.get("names") != COLUMNS
                or meta.get("unit") != "meter" or meta.get("coordinate_frame") != camera):
            return False
        try:
            table = pq.read_table(episode / f"{key}.parquet", use_threads=False)
            if table.column_names != ["timestamp", "episode_index", *COLUMNS]:
                return False
            for col, dtype in (("timestamp", pa.float64()), ("episode_index", pa.int64())):
                if not table[col].equals(times[col].cast(dtype)):
                    return False
            if any(table.schema.field(k).type != pa.float32() for k in COLUMNS):
                return False
        except (OSError, pa.ArrowInvalid):
            return False
    return True


def track(tracker, manifest, count, fps, window, overlap, decoder=1, label=None):
    sides = ("left", "right")
    started = time.monotonic()
    caps = [cv2.VideoCapture(manifest["videos"][s]["path"], cv2.CAP_FFMPEG,
                             [cv2.CAP_PROP_N_THREADS, decoder]) for s in sides]
    buffers = [[], []]
    points = np.full((count, 2, 21, 3), np.nan, np.float32)
    try:
        if not all(c.isOpened() for c in caps):
            raise ValueError("Cannot open stereo pair")
        for start in range(0, count, window):
            # Keep context on both sides, publishing each center frame exactly once.
            lo, end = max(0, start - overlap), min(start + window, count)
            hi = min(count, end + overlap)
            for cap, frames, side in zip(caps, buffers, sides):
                while len(frames) < hi - lo:
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f"{side} video ended at frame {lo + len(frames)}")
                    frames.append(frame)
                k = manifest["intrinsics"][side]
                h, w = frames[0].shape[:2]
                if (int(k.get("width", w)), int(k.get("height", h))) != (w, h):
                    raise ValueError(f"{side} calibration resolution mismatch")
            if buffers[0][0].shape != buffers[1][0].shape:
                raise ValueError("Stereo image sizes differ")
            result = tracker.track_clip(
                *buffers, K_left=matrix(manifest["intrinsics"]["left"]),
                K_right=matrix(manifest["intrinsics"]["right"]),
                baseline=float(manifest["extrinsics"]["baseline_m"]), fps=fps)
            section = slice(start - lo, end - lo)
            xyz = result.joints_3d[section]
            valid = result.valid[section] & np.isfinite(xyz).all(axis=(2, 3))
            points[start:end][valid] = xyz[valid]
            if label:
                elapsed = time.monotonic() - started
                threads = len(os.listdir("/proc/self/task")) if os.path.isdir("/proc/self/task") else "?"
                print(f"{label} {end}/{count} fps={end / elapsed:.2f} threads={threads}", flush=True)
            for frames in buffers:
                del frames[:max(0, end - overlap - lo)]
        if any(c.read()[0] for c in caps):
            raise ValueError("Video longer than timestamp table")
    finally:
        for cap in caps:
            cap.release()
    return points


def publish(session, episode, camera, times, points, overwrite=True):
    info = json.loads((session / "meta/info.json").read_text())
    features = info["features"]
    with tempfile.TemporaryDirectory(dir=session, prefix=".orion-") as tmp:
        stage = Path(tmp)
        target = stage / episode.relative_to(session)
        target.mkdir(parents=True)
        for i, side in enumerate(("left", "right")):
            key = f"observation.hand_{side}_points"
            if not overwrite and (episode / f"{key}.parquet").exists():
                raise FileExistsError(f"{key} already exists in {episode}. Use --overwrite to replace it.")
            values = points[:, i].reshape(len(times), 63)
            columns = {"timestamp": times["timestamp"].cast(pa.float64()),
                       "episode_index": times["episode_index"].cast(pa.int64())}
            for name, col in zip(COLUMNS, values.T):
                columns[name] = pa.array(col, mask=~np.isfinite(col), type=pa.float32())
            pq.write_table(pa.table(columns), target / f"{key}.parquet")
            features[key] = dict(dtype="float32", shape=[63], names=COLUMNS, unit="meter",
                                 coordinate_frame=camera, method="stereo_hand_tracking")
            for field in ("fps", "tolerance_s", "window"):
                if field in features[camera]:
                    features[key][field] = features[camera][field]
        atomic_json(stage / "meta/info.json", info)
        publish_files(stage, session)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--sessions-file", type=Path)
    parser.add_argument("--weights", type=Path, default=os.getenv(
        "ORION_WEIGHTS_DIR", Path(__file__).resolve().parents[3] / "third_party/orion/weights"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gpus", help="Comma-separated physical GPU IDs")
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16, help="Detector frames per batch")
    parser.add_argument("--window", type=int, default=64)
    parser.add_argument("--overlap", type=int, default=8)
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction,
                        help="Force recomputation. With --gpus, verified stereo results are reused by default.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not 0 <= args.overlap < args.window:
        parser.error("Require 0 <= overlap < window")
    if min(args.workers_per_gpu, args.batch_size) < 1:
        parser.error("Worker count and batch size must be positive")
    sessions = discover(args.source, args.sessions_file)
    if not sessions:
        parser.error("No LeRobot sessions found")
    if not args.gpus:
        args.workers = 1
        if args.workers_per_gpu != 1:
            parser.error("--workers-per-gpu requires --gpus")
        return run_sessions(args, sessions)
    devices = [s.strip() for s in args.gpus.split(",")]
    if not all(s.isdigit() for s in devices) or len(set(devices)) != len(devices):
        parser.error("--gpus requires unique numeric GPU IDs")
    slots = (devices * args.workers_per_gpu)[:len(sessions)]
    args.workers = len(slots)
    # Each child owns whole sessions, including their meta/info.json.
    with ProcessPoolExecutor(len(slots), mp_context=multiprocessing.get_context("spawn"),
                             max_tasks_per_child=1) as pool:
        jobs = [pool.submit(run_sessions, args, sessions[i::len(slots)], gpu)
                for i, gpu in enumerate(slots)]
        return int(any([job.result() for job in jobs]))


def run_sessions(args, sessions, gpu=None):
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        args.device = "cuda:0"
    cpus = cpu_limit()
    compute, decoder = thread_plan(cpus, args.workers)
    cv2.setNumThreads(1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    device = gpu if gpu is not None else args.device
    print(f"device={device} cpus={cpus} workers={args.workers} torch={compute} decoder={decoder}/eye", flush=True)
    tracker = None
    failed = False
    seen = False
    for session in sessions:
        episodes = sorted((session / "data").glob("chunk-*/episode_*"))
        if not episodes:
            print(f"No LeRobot episodes found in {session}", flush=True)
            failed = True
        for episode in episodes:
            seen = True
            try:
                inputs = episode_inputs(session, episode)
                path = inputs["timestamps"]
                left = pq.read_table(path, columns=["timestamp", "episode_index"])
                right = pq.read_table(episode / "observation.images.head_right_rectified.parquet",
                                      columns=left.column_names)
                ts = left["timestamp"].to_numpy()
                if (not len(ts) or not np.isfinite(ts).all() or (np.diff(ts) <= 0).any()
                        or not left.equals(right)
                        or not (left["episode_index"].to_numpy() == int(episode.name[8:])).all()):
                    raise ValueError("Invalid or unsynchronized rectified timestamps/episode indices")
                info = json.loads((session / "meta/info.json").read_text())
                fps = float(info["features"][path.stem].get("fps", info.get("fps", 0)))
                if not np.isfinite(fps) or fps <= 0:
                    raise ValueError("Invalid camera FPS")
                print(f"{episode}: {len(ts)} stereo frames", flush=True)
                if args.gpus and args.overwrite is None and complete(episode, info["features"], path.stem, left):
                    print(f"REUSE {episode}", flush=True)
                    continue
                if args.dry_run:
                    continue
                if tracker is None:
                    import torch
                    torch.set_num_threads(compute)
                    torch.set_num_interop_threads(1)
                    from orion import OrionConfig, OrionTracker, VARIANT_CONFIGS
                    for field in ("det_file", "pose_file"):
                        weight = args.weights / VARIANT_CONFIGS["orion-s"][field]
                        if not weight.is_file():
                            raise FileNotFoundError(weight)
                    tracker = OrionTracker.from_pretrained(args.weights, device=args.device,
                                                          config=OrionConfig(batch_size=args.batch_size))
                points = track(tracker, inputs["manifest"], len(ts), fps, args.window, args.overlap,
                               decoder, f"device={device} {session.name}/{episode.name}")
                publish(session, episode, path.stem, left, points, overwrite=args.overwrite is not False)
                print(json.dumps(dict(episode=str(episode), valid_hand_frames=np.isfinite(
                    points[:, :, 0, 2]).sum(axis=0).tolist())), flush=True)
            except Exception as error:
                failed = True
                print(json.dumps(dict(episode=str(episode), error=str(error))), flush=True)
    return int(failed or not seen)


if __name__ == "__main__":
    raise SystemExit(main())
