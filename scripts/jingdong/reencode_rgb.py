"""Normalize only rectified stereo RGB in the local GPU staging directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile

from humancoin_datasets.common.rgb_video import RGB_ARGS


def probe(path, ffprobe):
    data = json.loads(subprocess.check_output([
        ffprobe, '-v', 'error', '-show_entries',
        'stream=codec_name,width,height,pix_fmt,time_base,has_b_frames,duration_ts:packet=pts,flags',
        '-of', 'json', str(path)]))
    stream, = data['streams']
    frames = sorted((int(p['pts']), 'K' in p['flags']) for p in data['packets'])
    pts = [t for t, _ in frames]
    if not pts or len(set(pts)) != len(pts) or stream['pix_fmt'] != 'yuv420p':
        raise ValueError(f'Unexpected RGB format or timestamps: {path}')
    clock = (stream['width'], stream['height'], stream['time_base'], stream['duration_ts'], pts)
    compliant = (stream['codec_name'] == 'h264' and not stream['has_b_frames']
                 and all(key == (i % 30 == 0) for i, (_, key) in enumerate(frames)))
    return clock, compliant


def encode(path, ffmpeg, threads):
    ffprobe = Path(ffmpeg).with_name('ffprobe')
    before, ready = probe(path, ffprobe)
    if ready:
        print('REUSE', path, flush=True)
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / path.name
        subprocess.run([ffmpeg, '-nostdin', '-v', 'error', '-xerror', '-copyts',
                        '-threads', '2', '-i', str(path), '-map', '0:v:0',
                        '-fps_mode', 'passthrough', '-enc_time_base', 'demux',
                        '-video_track_timescale', before[2].split('/')[1],
                        '-threads', str(threads), *RGB_ARGS, str(target)], check=True)
        after, ready = probe(target, ffprobe)
        if before != after or not ready:
            raise ValueError(f'RGB timing, geometry or GOP mismatch: {path} {before[:4]} -> {after[:4]}')
        target.replace(path)
    print('ENCODED', len(before[-1]), path, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--ffmpeg', required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    report = args.source.parent / 'download_reports' / (args.source.name + '.json')
    videos = []
    for row in json.loads(report.read_text())['results']:
        session = args.source / row['local_name']
        if row['status'] != 'done' or session.parent != args.source:
            raise ValueError(f'Invalid download: {session}')
        pairs = []
        for side in ('left', 'right'):
            paths = sorted(session.glob(f'videos/chunk-*/observation.images.head_{side}_rectified/episode_*.mp4'))
            pairs.append([(p.parent.parent.name, p.name) for p in paths])
            videos.extend(paths)
        if not pairs[0] or pairs[0] != pairs[1]:
            raise ValueError(f'Missing stereo RGB pair: {session}')
    if not videos or len(set(videos)) != len(videos):
        raise ValueError('Empty or duplicate video list')
    with ThreadPoolExecutor(args.workers) as pool:
        for _ in pool.map(lambda p: encode(p, args.ffmpeg, args.threads), videos):
            pass


if __name__ == '__main__':
    main()
