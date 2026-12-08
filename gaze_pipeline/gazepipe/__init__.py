"""EgoM2P 眼动预测流水线 —— 第一视角视频 -> 注视轨迹。

重模块(torch / 模型)按需惰性导入，便于 scripts 在父进程做行数判定
时只拉 av / pyarrow。
"""
from gazepipe.config import OUTPUT_FPS, WINDOW_SEC

__all__ = [
    'load_models', 'ensure_checkpoints', 'GazePredictor', 'probe', 'read_window',
    'iter_windows', 'write_parquet', 'write_pixel_table', 'OUTPUT_FPS', 'WINDOW_SEC',
    'MODE_COMPLETE', 'MODE_FILL_TAIL', 'MODE_FULL', 'body_frames', 'classify_output',
    'predict_full', 'write_prediction',
]


def __getattr__(name: str):
    if name in ('probe', 'read_window', 'iter_windows'):
        from gazepipe import video as _video
        return getattr(_video, name)
    if name in ('write_parquet', 'write_pixel_table'):
        from gazepipe import export as _export
        return getattr(_export, name)
    if name in ('load_models', 'ensure_checkpoints'):
        from gazepipe import loader as _loader
        return getattr(_loader, name)
    if name == 'GazePredictor':
        from gazepipe.predictor import GazePredictor
        return GazePredictor
    if name in ('MODE_COMPLETE', 'MODE_FILL_TAIL', 'MODE_FULL', 'body_frames',
                'classify_output', 'predict_full', 'write_prediction'):
        from gazepipe import predict_traj as _pt
        return getattr(_pt, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
