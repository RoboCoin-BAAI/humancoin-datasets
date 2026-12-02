"""误差指标与基线。

为什么必须带基线:EgoM2P 零样本在本域实测劣于"恒定输出一个点"的无信息基线,
只看模型自身的误差数字会得出过于乐观的结论。
"""
from __future__ import annotations

import numpy as np

REF_CROP = 1200      # 指标统一折算到 1200px 画幅,便于跨数据集比较


def l2_errors(pred: np.ndarray, gt: np.ndarray,
              valid: np.ndarray | None = None, crop: int = REF_CROP) -> np.ndarray:
    """逐帧 L2 误差(px)。pred/gt 为归一化坐标。"""
    e = np.linalg.norm(pred - gt, axis=-1) * crop
    return e[valid] if valid is not None else e.ravel()


def summarize(err: np.ndarray) -> dict:
    return dict(
        mean_px=float(err.mean()),
        median_px=float(np.median(err)),
        p90_px=float(np.percentile(err, 90)),
        hit_60px=float((err < 60).mean()),
        hit_120px=float((err < 120).mean()),
        hit_180px=float((err < 180).mean()),
        n_frames=int(err.size),
    )


def center_prior(gt: np.ndarray, valid: np.ndarray | None = None,
                 crop: int = REF_CROP) -> np.ndarray:
    """基线一:恒定输出画面中心。"""
    return l2_errors(np.full_like(gt, 0.5), gt, valid, crop)


def constant_prior(gt: np.ndarray, point: np.ndarray,
                   valid: np.ndarray | None = None,
                   crop: int = REF_CROP) -> np.ndarray:
    """基线二:恒定输出给定点(通常取训练集真值均值)。

    point 必须来自独立的拟合集,否则等于用答案预测答案。
    """
    return l2_errors(np.broadcast_to(point, gt.shape), gt, valid, crop)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10000,
                     seed: int = 0) -> tuple[float, float, float]:
    """配对 bootstrap,返回 (均值差, CI下界, CI上界);a-b<0 表示 a 更优。

    窗口数有限时两组均值差几个 px 多半是采样噪声,须用区间而非点估计判断。
    """
    d = a - b
    rng = np.random.default_rng(seed)
    bs = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(n)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)
