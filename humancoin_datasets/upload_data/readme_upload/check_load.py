#!/usr/bin/env python3
"""Independently smoke-test a local HumanCOIN dataset; never writes README or uploads."""
import argparse
import json
from pathlib import Path
import sys
if __package__:
    from ._common import repo_id_for
else:
    from _common import repo_id_for


# These files have a single keyframe at frame 0, so every seek restarts from the
# beginning. Remember the check's three timestamps and keep only those frames.
_planned_timestamps = {}
_decoded_frames = {}


def install_streaming_pyav_decoder():
    """Decode a requested frame without retaining every frame decoded along the way.

    The torchvision pyav reader seeks to the previous keyframe, then appends each
    decoded frame until the target timestamp. A 6015-frame 1920x1200 stream keeps
    about 39GB of uncompressed frames, which exceeds a 32GB container. This keeps
    only the closest frame for each requested timestamp.
    """
    try:
        from lerobot.datasets import video_utils
    except ImportError:
        return
    video_utils.decode_video_frames_torchvision = _decode_pyav_frames


def _plan_pyav_frames(video_path, timestamps):
    planned = _planned_timestamps.setdefault(str(video_path), [])
    for timestamp in timestamps:
        timestamp = float(timestamp)
        if timestamp not in planned:
            planned.append(timestamp)


def _cached_frame(video_path, timestamp):
    path = str(video_path)
    frame = _decoded_frames.get((path, timestamp))
    if frame is not None:
        return frame
    for (cached_path, cached_timestamp), cached in _decoded_frames.items():
        if cached_path == path and abs(cached_timestamp - timestamp) <= 1e-6:
            return cached
    return None


def _cached_frames(video_path, timestamps):
    import torch

    frames = [_cached_frame(video_path, timestamp) for timestamp in timestamps]
    if any(frame is None for frame in frames):
        return None
    return torch.stack(frames).to(dtype=torch.float32) / 255


def _plan_checked_frames(dataset, indices):
    """One pass per camera should capture the first, middle and last frames."""
    try:
        from humancoin.utils import DEFAULT_VIDEO_PATH
        from humancoin.video import VideoFeature
    except ImportError:
        return
    import numpy as np

    _planned_timestamps.clear()
    _decoded_frames.clear()
    for feature in getattr(dataset, '_features', {}).values():
        if not isinstance(feature, VideoFeature) or getattr(feature, 'is_depth', False):
            continue
        fps = float(feature.spec.get('fps', 30) or 30)
        chunks = int(feature.spec.get('chunks_size', 1000))
        grouped = {}
        for index in indices:
            row = dataset.hf_dataset[index]
            episode = row['episode_index']
            timestamp = row['timestamp']
            episode = int(episode.item() if hasattr(episode, 'item') else episode)
            timestamp = float(timestamp.item() if hasattr(timestamp, 'item') else timestamp)
            stamps = feature._load_timestamps(episode)
            if len(stamps) == 0:
                continue
            frame_index = int(np.argmin(np.abs(stamps - timestamp)))
            grouped.setdefault(episode, []).append(frame_index / fps)
        for episode, queries in grouped.items():
            path = feature.root / DEFAULT_VIDEO_PATH.format(
                episode_chunk=episode // chunks, video_key=feature.key, episode_index=episode,
            )
            _plan_pyav_frames(path, queries)


def _decode_pyav_frames(video_path, timestamps, tolerance_s, backend='pyav', log_loaded_timestamps=False):
    import av
    import torch

    del log_loaded_timestamps
    targets = [float(timestamp) for timestamp in timestamps]
    if not targets:
        raise ValueError(f'No timestamps requested for {video_path}')
    cached = _cached_frames(video_path, targets)
    if cached is not None:
        return cached
    wanted = _planned_timestamps.get(str(video_path), targets)
    last = max(wanted)
    best = [None] * len(wanted)
    best_gap = [float('inf')] * len(wanted)
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        time_base = float(stream.time_base)
        origin = stream.start_time or 0
        container.seek(origin + int(min(wanted) / time_base), stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            current = (frame.pts - origin) * time_base
            image = None
            for index, target in enumerate(wanted):
                gap = abs(current - target)
                if gap < best_gap[index]:
                    if image is None:
                        image = torch.from_numpy(frame.to_ndarray(format='rgb24')).permute(2, 0, 1)
                    best[index] = image
                    best_gap[index] = gap
            if current >= last:
                break
    missed = [gap for gap, frame in zip(best_gap, best) if frame is None or gap >= tolerance_s]
    if missed:
        raise AssertionError(
            f'One or several query timestamps unexpectedly violate the tolerance ({missed} > {tolerance_s=}).'
            f'\nqueried timestamps: {wanted}'
            f'\nvideo: {video_path}'
            f'\nbackend: {backend}'
        )
    for target, frame in zip(wanted, best):
        _decoded_frames[(str(video_path), target)] = frame
    return _cached_frames(video_path, targets)


def validate_dataset_load(folder, repo_id, info, loader=None):
    """Read first, middle and last samples using the HumanCOIN loader."""
    install_streaming_pyav_decoder()
    if loader is None:
        try:
            from humancoin import HumanCOINDataset
        except ImportError as error:
            raise RuntimeError('Install the loader first: pip install -U "humancoin>=0.1.1"') from error
        loader = HumanCOINDataset
    index = None
    try:
        dataset = loader(repo_id=repo_id, root=folder, video_backend='pyav')
        length = len(dataset)
        if length <= 0:
            raise ValueError('Dataset contains no readable master frames')
        if info.get('total_frames') is not None and length != info['total_frames']:
            raise ValueError('Loaded frame count differs from meta/info.json total_frames')
        indices = sorted({0, length // 2, length - 1})
        _plan_checked_frames(dataset, indices)
        expected = {key for key in info['features'] if key.startswith('observation.')}
        for index in indices:
            sample = dataset[index]
            if not isinstance(sample, dict) or 'timestamp' not in sample:
                raise ValueError(f'Invalid loaded sample at frame {index}')
            missing = expected - sample.keys()
            if missing:
                raise ValueError(f'Missing features at frame {index}: {", ".join(sorted(missing))}')
        print(f'HumanCOIN load check passed: {length} frames; read samples {indices}')
    except Exception as error:
        raise RuntimeError(f'HumanCOIN load check failed at frame {index} ({type(error).__name__}): {error}') from error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--namespace', default='HumanCOIN')
    args = parser.parse_args(argv)
    try:
        folder = args.dataset.expanduser().resolve()
        if not folder.is_dir():
            raise ValueError('Dataset directory does not exist')
        info = json.loads((folder/'meta/info.json').read_text(encoding='utf-8'))
        if not isinstance(info, dict) or not isinstance(info.get('features'), dict) or not info['features']:
            raise ValueError('meta/info.json must contain feature definitions')
        validate_dataset_load(folder, repo_id_for(folder, args.namespace), info)
        return 0
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        print(f'Load check failed: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
