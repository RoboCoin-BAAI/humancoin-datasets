"""Resumable in-place face blur for converted wuxihuazhi episodes.

Each episode is ``batch_XXXXXXX/{task}_episode_XXXXXX/``. The two rectified
videos
``videos/chunk-000/observation.images.head_{left,right}_rectified/episode_000000.mp4``
are replaced in place after the blurred file matches the source frame count,
resolution and timing. The converter writes H.264 yuv420p at a constant rate
without audio, as the blur worker does, so ``meta/info.json`` stays valid. The
original file is not backed up. Run state stays outside the dataset tree so a
repeated run skips videos already replaced.

Example:
  python -m humancoin_datasets.video_privacy_blur.wuxihuazhi_inplace \\
    --root "$HOME/data/wuxihuazhi_humancoin" --start 1 --end 1 \\
    --state-dir "$HOME/data/wuxihuazhi_privacy_blur_state" --device cpu --workers 2
"""
from pathlib import Path
import re
import sys

from humancoin_datasets.video_privacy_blur.base import CAMERAS
from humancoin_datasets.video_privacy_blur.gigaai_inplace import main as run

EPISODE_DIRECTORY = re.compile(r'\d+_episode_\d{6}\Z')


def discover(root, start, end):
    videos, errors = [], []
    for number in range(start, end + 1):
        batch = root / f'batch_{number:07d}'
        if not batch.is_dir() or batch.is_symlink():
            errors.append(f'Missing or symlink batch: {batch}')
            continue
        episodes = []
        for path in sorted(batch.iterdir()):
            if path.name.startswith('.'):
                continue
            if not path.is_dir() or path.is_symlink() or EPISODE_DIRECTORY.fullmatch(path.name) is None:
                errors.append(f'Unexpected batch entry: {path}')
            elif not (path / 'meta/info.json').is_file():
                errors.append(f'Not a converted episode: {path}')
            else:
                episodes.append(path)
        if not episodes:
            errors.append(f'No episodes in {batch}')
        for episode in episodes:
            for camera in CAMERAS:
                video = episode / 'videos' / 'chunk-000' / camera / 'episode_000000.mp4'
                linked = any(item.is_symlink() for item in (video, *video.parents) if item != root and root in item.parents)
                if not video.is_file() or linked:
                    errors.append(f'Missing or symlink video: {video}')
                else:
                    videos.append(video)
    return videos, errors


def main(argv=None):
    return run(argv, find_videos=discover, default_root=Path.home() / 'data/wuxihuazhi_humancoin', description=__doc__)


if __name__ == '__main__':
    sys.exit(main())
