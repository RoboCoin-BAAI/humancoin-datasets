"""Single-session or batch GPU inference for L1 LeRobot rectified videos."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from humancoin_datasets.lerobot_headband_integrity.L1.run import discover
from humancoin_datasets.lerobot_fast_foundation_depth.L1.compute import DEFAULT_CONFIG, plan_session, run_session


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--model-root", type=Path)
    p.add_argument("--ckpt", type=Path)
    p.add_argument("--gpus", help="Physical GPU IDs, e.g. 0,1; one inference subprocess per listed GPU")
    p.add_argument("--num-frames", default="auto")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--right-frame-offset", type=int, default=0,
                   help="Right index = left index + offset; -1 pairs left[i] with right[i-1]")
    p.add_argument("--engine", choices=("throughput", "legacy"), default="throughput")
    p.add_argument("--batch-size", type=int, default=1, help="Stereo frame pairs per GPU inference call")
    p.add_argument("--prefetch", type=int, default=4, help="Decoded stereo frames queued per GPU")
    p.add_argument("--write-queue", type=int, default=4, help="Pending output frames per GPU")
    p.add_argument("--cpu-threads", type=int, default=2, help="CPU and decode threads per GPU worker")
    p.add_argument("--depth-format", choices=("files", "hevc12"), default="hevc12")
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--hevc12-preset", default="medium")
    p.add_argument("--encode-threads", type=int, default=2)
    p.add_argument("--encode-frame-threads", type=int, default=1, help="Concurrent x265 frames")
    p.add_argument("--save-vis", action=argparse.BooleanOptionalAction, default=False,
                   help="Enable preview video explicitly (default: disabled); overrides YAML")
    p.add_argument("--preview-every-n-frames", type=int, default=None)
    p.add_argument("--vis-min-depth", type=float, default=.2, help="Preview near limit in meters")
    p.add_argument("--vis-max-depth", type=float, default=1., help="Preview far limit in meters")
    p.add_argument("--vis-mode", choices=("inverse", "linear"), default="linear")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--sessions-file", type=Path, help="JSON list of selected session paths")
    p.add_argument("--valid-iters", type=int, default=None, help="Inference iterations; overrides YAML")
    p.add_argument("--scale", type=float, default=None, help="Inference image scale in (0, 1]; overrides YAML")
    p.add_argument('--skip-existing', action='store_true', help='Reuse complete full-frame depth matching inference settings')
    p.add_argument("--output-scale", type=float, default=1.0, help="Saved depth size relative to source video")
    args = p.parse_args(argv)
    if not math.isfinite(args.output_scale) or not 0 < args.output_scale <= 1:
        p.error("output-scale must be in (0, 1]")
    if args.engine == "legacy" and args.output_scale != 1:
        p.error("Reduced output size requires throughput engine")
    if args.scale is not None and (not math.isfinite(args.scale) or not 0 < args.scale <= 1):
        p.error("scale must be finite and in (0, 1]")
    if args.valid_iters is not None and args.valid_iters < 1:
        p.error("valid-iters must be positive")
    if args.start < 0 or (args.num_frames != "auto" and (not args.num_frames.isdigit() or int(args.num_frames) < 1)):
        p.error("start must be nonnegative; num-frames must be auto or a positive integer")
    if min(args.prefetch, args.write_queue, args.cpu_threads, args.encode_threads, args.encode_frame_threads) < 1:
        p.error("prefetch, write-queue and cpu-threads must be positive")
    if args.batch_size < 1:
        p.error("batch-size must be positive")
    if args.preview_every_n_frames is not None and args.preview_every_n_frames < 1:
        p.error("preview-every-n-frames must be positive")
    if not all(math.isfinite(v) for v in (args.vis_min_depth, args.vis_max_depth)) or not 0 <= args.vis_min_depth < args.vis_max_depth:
        p.error("Preview range must satisfy 0 <= vis-min-depth < vis-max-depth")
    if args.vis_mode == "inverse" and args.vis_min_depth <= 0:
        p.error("Inverse preview requires vis-min-depth > 0")
    if args.engine == "legacy" and args.depth_format == "hevc12":
        p.error("Direct HEVC12 output requires --engine throughput")
    if args.engine == "legacy" and args.right_frame_offset:
        p.error("Frame offset trials require --engine throughput")
    if args.engine == "legacy" and args.batch_size != 1:
        p.error("Batch inference requires --engine throughput")
    devices = [d.strip() for d in args.gpus.split(",")] if args.gpus else [None]
    if args.gpus and (any(not d.strip() for d in devices) or len(set(devices)) != len(devices)):
        p.error("GPU IDs must be nonempty and unique")
    sessions = discover(args.source, args.sessions_file)
    if not sessions:
        p.error("No datasets with meta/info.json found")
    if args.worker:
        if len(sessions) != 1:
            p.error("Worker expects exactly one dataset")
        print(json.dumps(run_session(sessions[0], config=args.config, model_root=args.model_root,
              ckpt=args.ckpt, start=args.start, num_frames=args.num_frames,
              save_vis=args.save_vis, valid_iters=args.valid_iters, scale=args.scale, preview_every_n_frames=args.preview_every_n_frames)), flush=True)
        return 0
    if args.dry_run:
        failed = 0
        for session in sessions:
            try:
                print(json.dumps(dict(session=str(session), episodes=plan_session(session))), flush=True)
            except Exception as exc:
                failed += 1
                print(json.dumps(dict(session=str(session), error=str(exc))), flush=True)
        return int(bool(failed))

    if args.engine == "throughput":
        from humancoin_datasets.lerobot_fast_foundation_depth.base.throughput import run_jobs
        jobs, invalid = [], 0
        if args.skip_existing:
            import yaml
            settings = yaml.safe_load(args.config.read_text(encoding='utf-8'))['parameters']
            expected_scale = args.scale if args.scale is not None else settings['scale']
            expected_iters = args.valid_iters if args.valid_iters is not None else settings['valid_iters']
        for session in sessions:
            try:
                for episode in plan_session(session):
                    if args.skip_existing and args.start == 0 and args.num_frames == 'auto' and args.right_frame_offset == 0:
                        from humancoin_datasets.lerobot_fast_foundation_depth.base.reuse import existing_valid
                        output = Path(episode['output'])
                        try:
                            report = json.loads((output / 'lerobot_depth.json').read_text())
                            unchanged = all(Path(episode[key]).stat().st_mtime <= (output / 'lerobot_depth.json').stat().st_mtime
                                            for key in ('left_video', 'right_video', 'manifest'))
                            if (unchanged and report.get('scale') == expected_scale and report.get('output_scale', 1.0) == args.output_scale and report.get('valid_iters') == expected_iters
                                    and existing_valid(episode, verify_video=False)):
                                print(json.dumps(dict(session=str(session), episode=episode['episode'], status='reused')), flush=True)
                                continue
                        except (OSError, ValueError, KeyError):
                            pass
                    jobs.append(dict(task_id=len(jobs), session=str(session), episode=episode["episode"]))
            except Exception as exc:
                invalid += 1
                print(json.dumps(dict(session=str(session), status="failed", error=str(exc))), flush=True)
        options = dict(config=str(args.config.resolve()), model_root=str(args.model_root.resolve()) if args.model_root else None,
            ckpt=str(args.ckpt.resolve()) if args.ckpt else None, num_frames=args.num_frames, start=args.start,
            batch_size=args.batch_size, prefetch=args.prefetch, write_queue=args.write_queue, cpu_threads=args.cpu_threads,
            depth_format=args.depth_format, ffmpeg=args.ffmpeg, hevc12_preset=args.hevc12_preset,
            output_scale=args.output_scale, encode_threads=args.encode_threads, encode_frame_threads=args.encode_frame_threads, save_vis=args.save_vis,
            valid_iters=args.valid_iters, scale=args.scale, preview_every_n_frames=args.preview_every_n_frames,
            vis_min_depth=args.vis_min_depth, vis_max_depth=args.vis_max_depth, vis_mode=args.vis_mode,
            right_frame_offset=args.right_frame_offset)
        reports = run_jobs(jobs, devices, options)
        failed = invalid + sum(not r["passed"] for r in reports)
        print(json.dumps(dict(total_episodes=len(jobs), failed=failed)), flush=True)
        return int(bool(failed))

    def lane(index):
        failed = 0
        for session in sessions[index::len(devices)]:
            from humancoin_datasets.lerobot_fast_foundation_depth.base.throughput import external_log
            log = external_log(session, "lerobot_fast_foundation_depth.log")
            log.parent.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--depth-format", "files", "--source", str(session),
                       "--config", str(args.config.resolve()), "--start", str(args.start), "--num-frames", args.num_frames]
            for flag, value in (("--model-root", args.model_root), ("--ckpt", args.ckpt)):
                if value is not None:
                    command.extend([flag, str(value.resolve())])
            if args.save_vis is not None:
                command.append("--save-vis" if args.save_vis else "--no-save-vis")
            if args.scale is not None:
                command.extend(["--scale", str(args.scale)])
            if args.valid_iters is not None:
                command.extend(["--valid-iters", str(args.valid_iters)])
            if args.preview_every_n_frames is not None:
                command.extend(["--preview-every-n-frames", str(args.preview_every_n_frames)])
            env = os.environ.copy()
            if devices[index] is not None:
                env["CUDA_VISIBLE_DEVICES"] = devices[index].strip()
            print(f"[start] {session.name}, GPU={env.get('CUDA_VISIBLE_DEVICES', 'inherited')}", flush=True)
            try:
                with log.open("w", encoding="utf-8") as f:
                    code = subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT, check=False).returncode
            except OSError as exc:
                code = -1
                log.write_text(str(exc), encoding="utf-8")
            failed += bool(code)
            print(json.dumps(dict(session=str(session), status="failed" if code else "done", log=str(log))), flush=True)
        return failed

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        failed = sum(pool.map(lane, range(len(devices))))
    print(json.dumps(dict(total=len(sessions), failed=failed)))
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())


'''
/share/project/liuyou/humancoin/envs/ego/bin/python \
  /share/project/liuyou/humancoin/code/roboego-hand-vis/humancoin_datasets/lerobot_fast_foundation_depth/L1/run.py \
  --source /share/project/liuyou/humancoin/data/L1_lerobot/batch_0000001 \
  --model-root /share/project/liuyou/humancoin/code/Fast-FoundationStereo \
  --ckpt /share/project/liuyou/humancoin/code/Fast-FoundationStereo/weights/model_best_bp2_serialize.pth \
  --engine throughput \
  --gpus 0,1,2,3,4,5,6,7 \
  --num-frames auto \
  --depth-format hevc12 \
  --ffmpeg /share/project/liuyou/humancoin/envs/ego/bin/ffmpeg \
  --hevc12-preset medium \
  --encode-threads 2


/share/project/liuyou/humancoin/envs/ego/bin/python \
  /share/project/liuyou/humancoin/code/roboego-hand-vis/humancoin_datasets/lerobot_fast_foundation_depth/L1/run.py \
  --source /share/project/liuyou/humancoin/data/L1_lerobot/batch_0000001 \
  --model-root /share/project/liuyou/humancoin/code/Fast-FoundationStereo \
  --ckpt /share/project/liuyou/humancoin/code/Fast-FoundationStereo/weights/model_best_bp2_serialize.pth \
  --engine throughput \
  --gpus 0,1,2,3,4,5,6,7 \
  --num-frames auto \
  --depth-format hevc12 \
  --ffmpeg /share/project/liuyou/humancoin/envs/ego/bin/ffmpeg \
  --hevc12-preset medium \
  --encode-threads 2

/share/project/liuyou/humancoin/envs/ego/bin/python \
  /share/project/liuyou/humancoin/code/roboego-hand-vis/humancoin_datasets/lerobot_fast_foundation_depth/L1/run.py \
  --source /share/project/liuyou/humancoin/data/L1_lerobot/batch_0000001/cp_0001_session_20261009_172052 \
  --model-root /share/project/liuyou/humancoin/code/Fast-FoundationStereo \
  --ckpt /share/project/liuyou/humancoin/code/Fast-FoundationStereo/weights/model_best_bp2_serialize.pth \
  --engine throughput \
  --gpus 0 \
  --num-frames auto \
  --depth-format hevc12 \
  --ffmpeg /share/project/liuyou/humancoin/envs/ego/bin/ffmpeg \
  --hevc12-preset medium \
  --encode-threads 2 \
  --save-vis \
  --preview-every-n-frames 1

 /share/project/liuyou/humancoin/envs/ego/bin/python   /share/project/liuyou/humancoin/code/roboego-hand-vis/humancoin_datasets/lerobot_fast_foundation_depth/L1/run.py   --source /share/project/liuyou/humancoin/data/L1_lerobot/batch_0000001/cp_0001_session_20261009_172052   --model-root /share/project/liuyou/humancoin/code/Fast-FoundationStereo   --ckpt /share/project/liuyou/humancoin/code/Fast-FoundationStereo/weights/model_best_bp2_serialize.pth   --engine throughput   --gpus 0   --num-frames auto   --right-frame-offset -1   --depth-format hevc12   --ffmpeg /share/project/liuyou/humancoin/envs/ego/bin/ffmpeg   --hevc12-preset medium   --encode-threads 2   --save-vis   --preview-every-n-frames 1
'''
