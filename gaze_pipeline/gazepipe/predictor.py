"""眼动预测核心 —— 视频窗口到注视轨迹。

坐标约定:输出为 [0,1] 归一化坐标,原点在**中心裁剪后的方形**左上角。
换算回原图像素: px = xy * crop + crop_offset。这与 EgoM2P 训练时的
归一化方式一致,偏离会使误差评估失去意义。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from gazepipe.config import (DEFAULT_CFG, DEFAULT_STEPS, DEFAULT_TEMP,
                             GAZE_TOKENS, INPUT_RES, N_OUTPUT_POINTS,
                             RGB_TOKENS, TOP_K, TOP_P)
from gazepipe.export import clip_to_frame
from gazepipe.egom2p.data.modality_info import MODALITY_INFO
from gazepipe.egom2p.models.generate import (build_chained_generation_schedules,
                                             init_empty_target_modality,
                                             init_full_input_modality)
from gazepipe.loader import GazeModels
from gazepipe.video import VideoInfo


def build_schedule(steps: int = DEFAULT_STEPS, cfg: float = DEFAULT_CFG,
                   temp: float = DEFAULT_TEMP):
    """构建 ROAR 迭代解码计划。steps 直接等于 transformer 前向次数。"""
    return build_chained_generation_schedules(
        cond_domains=['tok_rgb'], target_domains=['tok_gaze'],
        tokens_per_target=[GAZE_TOKENS], autoregression_schemes=['roar'],
        decoding_steps=[steps], token_decoding_schedules=['linear'],
        temps=[temp], temp_schedules=['constant'],
        cfg_scales=[cfg], cfg_schedules=['constant'],
        cfg_grow_conditioning=True)


class GazePredictor:
    """封装三段式推理。模型加载一次后应复用本对象。"""

    def __init__(self, models: GazeModels, steps: int = DEFAULT_STEPS,
                 cfg: float = DEFAULT_CFG, temp: float = DEFAULT_TEMP):
        self.m = models
        self.schedule = build_schedule(steps, cfg, temp)
        self.steps = steps

    def _encode(self, frames: np.ndarray, info: VideoInfo) -> torch.Tensor:
        """(16,H,W,3) uint8 -> tok_rgb (5,32,32)。中心裁剪 -> 256² -> [-1,1]。"""
        off, crop = info.crop_offset, info.crop
        x = torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 255.
        x = x[:, :, off[1]:off[1] + crop, off[0]:off[0] + crop]
        x = F.interpolate(x.unsqueeze(0), size=(frames.shape[0], INPUT_RES, INPUT_RES),
                          mode='trilinear', align_corners=False).squeeze(0)
        x = (x * 2 - 1).unsqueeze(0).to(self.m.device, torch.bfloat16)
        return self.m.video_encoder.encode(x)[0][0].int()

    def _generate(self, tok_rgb: torch.Tensor, seed: int) -> torch.Tensor:
        dev = self.m.device
        sample = {'tok_rgb': {
            'tensor': tok_rgb.unsqueeze(0).to(dev),
            'input_mask': torch.zeros(1, RGB_TOKENS, dtype=torch.bool, device=dev),
            'target_mask': torch.ones(1, RGB_TOKENS, dtype=torch.bool, device=dev),
        }}
        sample = init_empty_target_modality(sample, MODALITY_INFO, 'tok_gaze',
                                            1, GAZE_TOKENS, dev)
        sample = init_full_input_modality(sample, MODALITY_INFO, 'tok_rgb', dev)
        out = self.m.sampler.generate(sample, self.schedule, verbose=False,
                                      seed=seed, top_p=TOP_P, top_k=TOP_K)
        return out['tok_gaze']['tensor']

    @torch.no_grad()
    def _decode(self, tokens: torch.Tensor) -> np.ndarray:
        rec = self.m.gaze_tokenizer.decode_tokens(tokens)[..., :2] * 0.5 + 0.5
        return rec[0].detach().float().cpu().numpy()

    @torch.no_grad()
    def predict_window(self, frames: np.ndarray, info: VideoInfo,
                       seed: int = 0) -> np.ndarray:
        """返回 (window_frames, 2) 的归一化注视坐标。

        模型固定输出 60 点;源帧率非 30fps 时线性重采样到窗口实际帧数,
        使结果可与视频逐帧对齐。
        """
        p = self._decode(self._generate(self._encode(frames, info), seed))
        n = info.window_frames
        if n != N_OUTPUT_POINTS:
            src = np.linspace(0, 1, N_OUTPUT_POINTS)
            dst = np.linspace(0, 1, n)
            p = np.stack([np.interp(dst, src, p[:, k]) for k in range(2)], 1)
        return p.astype(np.float32)

    def to_pixels(self, xy: np.ndarray, info: VideoInfo) -> np.ndarray:
        """归一化坐标 -> 原图像素坐标。超出画面的点收到最近边缘。"""
        px = np.asarray(xy, dtype=np.float64) * float(info.crop) + np.asarray(
            info.crop_offset, dtype=np.float64)
        x, y = clip_to_frame(px[..., 0], px[..., 1], int(info.width), int(info.height))
        out = np.empty(px.shape, dtype=np.float64)
        out[..., 0] = x
        out[..., 1] = y
        return out
