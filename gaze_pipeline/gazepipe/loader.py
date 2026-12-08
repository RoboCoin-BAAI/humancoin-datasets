"""模型加载 —— 构建眼动预测所需的三个模型。

替代原仓库的 run_training_egom2p.py / run_training_vqvae.py(共 2836 行,
其中绝大部分是训练逻辑)。此处只保留推理路径真正用到的模型构建代码,
参数取自 checkpoint 内保存的 args,因此与原实现构建出的模型完全一致。

流水线用到的三个模型:
  1. Cosmos 视频 tokenizer (encoder.jit)   视频帧      -> 视觉 token
  2. EgoM2P 主模型 (checkpoint-main.pth)   视觉 token  -> gaze token
  3. Gaze tokenizer (checkpoint-gaze.pth)  gaze token  -> 注视坐标
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from gazepipe.egom2p.data.modality_info import MODALITY_INFO
from gazepipe.egom2p.models.generate import GenerationSampler
from gazepipe.egom2p.utils.timm.model_builder import create_model
from gazepipe.egom2p.vq.vqvae import VQVAE
from gazepipe.cosmos_tokenizer.video_lib import CausalVideoTokenizer

# 必须导入:模型类通过 @register_model 装饰器注册到 timm registry,
# 不导入则 create_model('egom2p_base_...') 报 KeyError。
from gazepipe.egom2p.models import egom2p_model  # noqa: F401

# 代码仓库不保存权重。本地缺文件时从该模型页下载。
MS_REPO_ID = 'qinminghui/gaze_pipeline'
MS_ENDPOINT = 'https://www.modelscope.ai'
CKPT_FILES = ('encoder.jit', 'checkpoint-main.pth', 'checkpoint-gaze.pth')


def _ckpt_ready(path: str) -> bool:
    return os.path.isfile(path) and os.path.getsize(path) > 0


def ensure_checkpoints(ckpt_dir: str) -> str:
    """保证三个权重都在 ckpt_dir。缺哪个就从 ModelScope 下载哪个。"""
    ckpt_dir = os.path.abspath(ckpt_dir)
    missing = [name for name in CKPT_FILES
               if not _ckpt_ready(os.path.join(ckpt_dir, name))]
    if not missing:
        return ckpt_dir

    os.makedirs(ckpt_dir, exist_ok=True)
    print(f'缺少权重 {", ".join(missing)}，'
          f'从 {MS_ENDPOINT}/models/{MS_REPO_ID} 下载到 {ckpt_dir}')
    try:
        from modelscope.hub.snapshot_download import snapshot_download
    except ImportError as e:
        raise ImportError(
            '下载权重需要 modelscope。请先执行: pip install modelscope'
        ) from e

    snapshot_download(
        MS_REPO_ID,
        local_dir=ckpt_dir,
        allow_patterns=list(missing),
        endpoint=MS_ENDPOINT,
    )
    still = [name for name in CKPT_FILES
             if not _ckpt_ready(os.path.join(ckpt_dir, name))]
    if still:
        raise FileNotFoundError(
            f'下载后仍缺少 {still}。请检查 {MS_ENDPOINT}/models/{MS_REPO_ID}')
    return ckpt_dir


def build_main_model(args, modality_info):
    """构建 EgoM2P 主模型(多模态 transformer)。"""
    encoder_embeddings = {
        mod: modality_info[mod]['encoder_embedding']()
        for mod in args.in_domains
        if modality_info[mod].get('encoder_embedding') is not None
    }
    decoder_embeddings = {
        mod: modality_info[mod]['decoder_embedding']()
        for mod in args.out_domains
        if modality_info[mod].get('decoder_embedding') is not None
    }
    return create_model(
        args.model,
        encoder_embeddings=encoder_embeddings,
        decoder_embeddings=decoder_embeddings,
        modality_info=modality_info,
        num_register_tokens=args.num_register_tokens,
    )


def build_gaze_tokenizer(args):
    """构建 gaze tokenizer(VQ-VAE)。

    注意 sync_codebook=False:原实现写死 True 以支持分布式训练,
    单进程推理下必须为 False,否则会尝试初始化进程组。
    """
    n_channels = MODALITY_INFO[args.domain]['num_channels']
    if getattr(args, 'mask_value', None) is not None:
        n_channels += 1
    return VQVAE(
        image_size=args.input_size_max,
        n_channels=n_channels,
        enc_type=args.encoder_type,
        dec_type=args.decoder_type,
        post_mlp=args.post_mlp,
        patch_proj=MODALITY_INFO[args.domain]['type'] == 'img',
        n_frames=args.num_frames,
        tubelet_size=args.tubelet_size,
        quant_type=args.quantizer_type,
        codebook_size=args.codebook_size,
        num_codebooks=args.num_codebooks,
        latent_dim=args.latent_dim,
        norm_codes=args.norm_codes,
        norm_latents=args.norm_latents,
        sync_codebook=False,
        ema_decay=args.quantizer_ema_decay,
        threshold_ema_dead_code=2.0,
        code_replacement_policy=args.code_replacement_policy,
        commitment_weight=args.commitment_weight,
        kmeans_init=args.kmeans_init,
        undo_std=False,
        ckpt_path=None,          # 权重稍后用 load_state_dict 整体载入
        ignore_keys=[],
        freeze_enc=args.freeze_enc,
        out_conv=args.out_conv,
        init_encoder=args.init_weights,
        temporal_compress=args.temporal_downsampling,
    )


@dataclass
class GazeModels:
    """眼动预测所需的全部模型与采样器。"""
    sampler: GenerationSampler
    gaze_tokenizer: VQVAE
    video_encoder: CausalVideoTokenizer
    device: str


def load_models(ckpt_dir: str, device: str = 'cuda') -> GazeModels:
    """一次性加载三个模型。批量处理时应复用返回对象,避免重复加载(约 15s)。

    ckpt_dir 里缺文件时自动从 ModelScope 下载,已存在的文件不会重下。
    """
    ckpt_dir = ensure_checkpoints(ckpt_dir)
    gz = torch.load(os.path.join(ckpt_dir, 'checkpoint-gaze.pth'),
                    map_location='cpu', weights_only=False)
    gaze_tok = build_gaze_tokenizer(gz['args'])
    gaze_tok.load_state_dict(gz['model'])
    gaze_tok.eval().to(device)
    del gz

    video_enc = CausalVideoTokenizer(
        checkpoint_enc=os.path.join(ckpt_dir, 'encoder.jit'),
        device=device, dtype='bfloat16')

    mn = torch.load(os.path.join(ckpt_dir, 'checkpoint-main.pth'),
                    map_location='cpu', weights_only=False)
    args = mn['args']
    mods = sorted(set(args.in_domains) | set(args.out_domains))
    model = build_main_model(args, {k: MODALITY_INFO[k] for k in mods})
    model.load_state_dict(mn['model'])
    model = model.eval().to(device)
    del mn

    return GazeModels(sampler=GenerationSampler(model), gaze_tokenizer=gaze_tok,
                      video_encoder=video_enc, device=device)
