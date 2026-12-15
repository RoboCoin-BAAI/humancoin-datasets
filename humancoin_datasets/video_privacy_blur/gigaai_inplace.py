"""Resumable in-place face blur for converted GigaAI clips.

Each clip is ``batch_XXXXXXX/{recording}_{window}/``. The two rectified videos
``videos/chunk-000/observation.images.head_{left,right}_rectified/episode_000000.mp4``
are replaced in place after the blurred file matches the source frame count,
resolution and timing. The original file is not backed up. Run state stays
outside the dataset tree so a repeated run skips clips already replaced.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import subprocess
import sys

from humancoin_datasets.download_data.gigaai.inventory import CLIP_NAME
from humancoin_datasets.video_privacy_blur.batch import directory_lock, sha256, write_json
from humancoin_datasets.video_privacy_blur.base import CAMERAS, process_video


def discover(root, start, end):
    videos, errors = [], []
    for number in range(start, end + 1):
        batch = root / f'batch_{number:07d}'
        if not batch.is_dir() or batch.is_symlink():
            errors.append(f'Missing or symlink batch: {batch}')
            continue
        clips = []
        for path in sorted(batch.iterdir()):
            if path.name.startswith('.'):
                continue
            if not path.is_dir() or path.is_symlink() or CLIP_NAME.fullmatch(path.name + '.mcap') is None:
                errors.append(f'Unexpected batch entry: {path}')
                continue
            clips.append(path)
        if not clips:
            errors.append(f'No clips in {batch}')
        for clip in clips:
            for camera in CAMERAS:
                video = clip / 'videos' / 'chunk-000' / camera / 'episode_000000.mp4'
                linked = any(item.is_symlink() for item in (video, *video.parents) if item != root and root in item.parents)
                if not video.is_file() or linked:
                    errors.append(f'Missing or symlink video: {video}')
                else:
                    videos.append(video)
    return videos, errors


class ResidentWorker:
    def __init__(self, label, state, config, lock_fd, visible_devices):
        self.label, self.state, self.config = label, state, config
        self.lock_fd = lock_fd
        self.visible_devices = visible_devices
        self.process = None
        self.log = None

    def run(self, request):
        if self.process is None or self.process.poll() is not None:
            self.close()
            env = os.environ.copy()
            if self.visible_devices is not None:
                env['CUDA_VISIBLE_DEVICES'] = self.visible_devices
            env.update(OMP_NUM_THREADS=str(self.config['threads']),
                       MKL_NUM_THREADS=str(self.config['threads']),
                       OPENBLAS_NUM_THREADS=str(self.config['threads']))
            self.log = (self.state / 'logs' / ('worker-' + self.label.replace('/', '_') + '.log')).open('a', encoding='utf-8')
            self.process = subprocess.Popen([sys.executable, '-m', 'humancoin_datasets.video_privacy_blur.worker', '--persistent'],
                                            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self.log, text=True, bufsize=1, pass_fds=(self.lock_fd,))
        self.process.stdin.write(json.dumps({'request': str(request)}) + '\n')
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f'Resident worker exited; see {self.log.name}')
        response = json.loads(line)
        if not response.get('ok'):
            raise RuntimeError(f"{response.get('error')}; see {self.log.name}")

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.stdin.close()
                self.process.wait()
            self.process.stdout.close()
            self.process = None
        if self.log is not None:
            self.log.close()
            self.log = None


def main(argv=None, find_videos=discover, default_root=Path.home() / 'data/gigaai_humancoin', description=__doc__):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=default_root)
    parser.add_argument('--start', type=int, default=1)
    parser.add_argument('--end', type=int, default=1)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--workers', type=int, default=1, help='Concurrent clips when --device cpu')
    parser.add_argument('--gpus', default='0,1,2,3', help='CUDA-visible device indices when --device cuda')
    parser.add_argument('--weights', type=Path, default=Path(__file__).resolve().parents[2] / 'conf/models/yolov8n-face.pt')
    parser.add_argument('--state-dir', type=Path, required=True, help='Persistent run state outside the input tree')
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    root = args.root.expanduser().resolve(strict=True)
    state = args.state_dir.expanduser().resolve()
    gpus = [item.strip() for item in args.gpus.split(',') if item.strip()]
    if args.start < 1 or args.end < args.start or args.threads < 1 or args.workers < 1:
        parser.error('Invalid range, worker count, or thread count')
    if args.device == 'cuda' and (any(not item.isdigit() for item in gpus) or len(set(gpus)) != len(gpus)):
        parser.error('GPU list must be unique numeric indices')
    if state == root or root in state.parents:
        parser.error('State directory must be outside the input tree')
    videos, errors = find_videos(root, args.start, args.end)
    print(json.dumps({'videos': len(videos), 'discovery_errors': errors}, ensure_ascii=False), flush=True)
    if errors or not videos:
        return 1
    if args.dry_run:
        return 0
    labels = [f'cpu-{index}' for index in range(args.workers)]
    visible = {label: '' for label in labels}
    if args.device == 'cuda':
        import torch
        if not torch.cuda.is_available() or max(map(int, gpus)) >= torch.cuda.device_count():
            parser.error(f'Requested GPUs {gpus}; PyTorch sees {torch.cuda.device_count()} CUDA devices')
        inherited = os.environ.get('CUDA_VISIBLE_DEVICES')
        devices = inherited.split(',') if inherited is not None else None
        labels = gpus
        visible = {gpu: (devices[int(gpu)].strip() if devices is not None else gpu) for gpu in gpus}
    weights = args.weights.expanduser().resolve(strict=True)
    config = dict(face_weights=str(weights), weights_sha256=sha256(weights), device=args.device, threads=args.threads,
                  conf=.35, imgsz=960, scale=1.35, blur_strength=1., method='gaussian', track_gap=0, track_scale=1.25)
    for name in ('jobs', 'logs', 'work'):
        (state / name).mkdir(parents=True, exist_ok=True)
    jobs = queue.Queue()
    for video in videos:
        jobs.put(video)
    counts = {'completed': 0, 'skipped': 0, 'failed': 0}

    def run_worker(label, lock_fd):
        local = {'completed': 0, 'skipped': 0, 'failed': 0}
        worker = ResidentWorker(label, state, config, lock_fd, visible[label])
        try:
            while True:
                try:
                    video = jobs.get_nowait()
                except queue.Empty:
                    return local
                try:
                    status = process_video(video, state, config, label, worker)
                    local[status] += 1
                    print(f'[{status}] {label}: {video}', flush=True)
                except Exception as exc:
                    local['failed'] += 1
                    print(f'[failed] {label}: {video}: {exc}', file=sys.stderr, flush=True)
        finally:
            worker.close()

    with directory_lock(state / 'lock') as lock_fd:
        with ThreadPoolExecutor(max_workers=len(labels)) as executor:
            for partial in executor.map(lambda label: run_worker(label, lock_fd), labels):
                for name in counts:
                    counts[name] += partial[name]
        write_json(state / 'summary.json', counts)
    print(json.dumps(counts), flush=True)
    return int(counts['failed'] > 0)


if __name__ == '__main__':
    sys.exit(main())
