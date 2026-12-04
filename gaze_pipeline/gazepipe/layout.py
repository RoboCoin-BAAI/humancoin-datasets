"""Session 目录名和第一视角视频键。

不导入 torch。预测和质检共用，避免各脚本各认一套目录。

目录名:
  L1: cp_<id>_session_YYYYMMDD_HHMMSS
  guanglun_depth 等: 32 或 64 位十六进制
  L2: L2-<设备号>-YYYY-MM-DD-HH-MM-SS

视频键，同一 chunk 按这个顺序取第一个存在的目录:
  observation.images.head_left_rectified            L1 / guanglun
  observation.images.headband_left_rgb_rectified    L2 头戴左目矫正
"""
from __future__ import annotations

import os
import re

SESSION_RE = re.compile(
    r'^(?:'
    r'cp_\d+_session_\d{8}_\d{6}'
    r'|[0-9a-f]{32}'
    r'|[0-9a-f]{64}'
    r'|L2-\d+-\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2}'
    r')$'
)

VIDEO_KEYS = (
    'observation.images.head_left_rectified',
    'observation.images.headband_left_rgb_rectified',
)

CHUNK_RE = re.compile(r'chunk-\d+')
EPISODE_MP4_RE = re.compile(r'episode_(\d+)\.mp4$')


def missing_video_reason() -> str:
    return '没有 ' + ' / '.join(VIDEO_KEYS) + ' 视频'


def iter_episode_videos(session_dir: str):
    """产出 (视频路径, chunk, episode 名, episode 序号, 视频键)。"""
    vroot = os.path.join(session_dir, 'videos')
    if not os.path.isdir(vroot):
        return
    try:
        chunks = sorted(os.listdir(vroot))
    except OSError:
        return
    for chunk in chunks:
        if CHUNK_RE.fullmatch(chunk) is None:
            continue
        src = None
        video_key = None
        for key in VIDEO_KEYS:
            candidate = os.path.join(vroot, chunk, key)
            if os.path.isdir(candidate):
                src = candidate
                video_key = key
                break
        if src is None:
            continue
        try:
            names = sorted(os.listdir(src))
        except OSError:
            continue
        for fn in names:
            match = EPISODE_MP4_RE.fullmatch(fn)
            if match is None:
                continue
            path = os.path.join(src, fn)
            try:
                if os.path.getsize(path) <= 0:
                    continue
            except OSError:
                continue
            yield path, chunk, fn[:-4], int(match.group(1)), video_key


def image_size(info: dict | None, video_key: str | None = None) -> tuple[int, int] | None:
    """从 info.json 读矫正画面高宽。优先给定视频键，其次注视特征的 coordinate_frame。"""
    if not isinstance(info, dict):
        return None
    features = info.get('features')
    if not isinstance(features, dict):
        return None
    keys: list[str] = []
    if video_key:
        keys.append(video_key)
    gaze = features.get('eye_gaze_predict')
    if isinstance(gaze, dict):
        frame = gaze.get('coordinate_frame') or ''
        if isinstance(frame, str) and frame.endswith(' pixels'):
            name = frame[:-len(' pixels')]
            if name and name not in keys:
                keys.append(name)
    for key in VIDEO_KEYS:
        if key not in keys:
            keys.append(key)
    for key in keys:
        spec = features.get(key)
        if not isinstance(spec, dict):
            continue
        shape = spec.get('shape')
        if not isinstance(shape, list) or len(shape) < 2:
            continue
        try:
            height, width = int(shape[0]), int(shape[1])
        except (TypeError, ValueError):
            continue
        if height > 0 and width > 0:
            return height, width
    return None


def is_dataset(path: str) -> bool:
    """Recognize sessions by layout rather than provider-specific names."""
    return os.path.isdir(path) and os.path.isfile(os.path.join(path, "meta", "info.json"))
