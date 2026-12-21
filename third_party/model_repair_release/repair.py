import argparse
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
import torch

from models.detector import detector_config, detector_parts, node_scores, node_to_finger
from models.detector import plan_detection_repair, qualify_plan
from models.geometry import FINGER_NODES, expand_finger_mask, tokens_to_output
from models.model import MaskedRepair
from recording import MARKER_FILE, SKELETON_FILE, anchored_windows, check_out_root
from recording import read_marker, read_skeleton, select_episodes, static_phase, validate_marker
from recording import with_skeleton, write_back, zero_order_grid


ROOT = Path(__file__).resolve().parent
DETECTION_FILE = 'observation.hand_skeleton.v12_detection.npz'


def load_model(checkpoint, config, device):
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    network = dict(state.get('network', {}))
    network.setdefault('max_frames', 1100)
    if (state.get('format') != 'v12-window-1' or state.get('prefix') is not False
            or network.pop('prediction', None) != 'residual' or network != config['network']):
        raise ValueError('此权重与 v12 整指残差模型配置不匹配')
    model = MaskedRepair(**network).to(device)
    model.load_state_dict(state['weights'])
    return model.eval()


@torch.inference_mode()
def repair_grid(model, samples, allowed, config):
    context = config['context_frames']
    if samples.ndim != 4 or samples.shape[1:] != (2, 25, 6) or len(samples) < 2 * context + 1:
        raise ValueError(f'骨架形状须为 [T,2,25,6]，且至少有 {2 * context + 1} 帧')
    if allowed is not None and (allowed.dtype != torch.bool or allowed.shape != (len(samples),)):
        raise ValueError('冻结检测开关须为与网格等长的一维布尔数组')

    skeleton = samples[None]
    detector, point = detector_config(config)
    freeze_allowed = None if allowed is None else allowed[None]
    score = node_scores(detector_parts(skeleton, detector, freeze_allowed))
    size = min(len(samples), config['network']['max_frames'])
    write, _, blocked = plan_detection_repair(score, point, config['max_repair_frames'],
                                              context, size, protect_gaps=detector.directional_range)
    blocked = expand_finger_mask(blocked)
    windows = anchored_windows(node_to_finger(write)[0].cpu().numpy(), size, context)
    output = skeleton.clone()
    written = torch.zeros_like(write)
    chains = list(FINGER_NODES.values())
    for start, spans in windows.items():
        window = slice(start, start + size)
        observed = skeleton[:, window]
        valid_write, unavailable = qualify_plan(observed, write[:, window], blocked[:, window])
        reconstructed = tokens_to_output(model(observed, valid_write, unavailable), observed, valid_write)
        if not torch.isfinite(reconstructed[valid_write]).all():
            raise FloatingPointError('修复窗口产生了非有限值')
        for lo, hi, hand, finger in spans:
            local = slice(lo - start, hi - start)
            chain = chains[finger]
            output[:, lo:hi, hand, chain] = reconstructed[:, local, hand, chain]
            written[:, lo:hi, hand, chain] = valid_write[:, local, hand, chain]
    invalid = ~torch.isfinite(skeleton).all(-1) & ~written
    return {
        'skeleton': output[0], 'write': written[0], 'hidden': written[0],
        'blocked': (blocked | invalid | (write & ~written))[0],
    }


def repair_episode(source, output, model, config, device):
    table = pq.read_table(source / SKELETON_FILE)
    timestamps, raw = read_skeleton(table)
    if len(timestamps) < 2 or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) < 0):
        raise ValueError('骨架须包含至少两行，时间戳须有限且单调不减')
    grid, grid_rows, raw_frames = zero_order_grid(timestamps)
    if len(grid) < 2 * config['context_frames'] + 1:
        raise ValueError('录制不足 101 个 100 Hz 网格帧')
    marker_path = source / MARKER_FILE
    marker = read_marker(marker_path)
    validate_marker(grid, marker)
    static = static_phase(grid, marker)
    samples = torch.as_tensor(raw[grid_rows], device=device)
    allowed = torch.as_tensor(~static, device=device)
    result = repair_grid(model, samples, allowed, config)

    write = result['write'].cpu().numpy()
    abstained = node_to_finger(result['blocked'] & ~result['write']).cpu().numpy()
    detected = node_to_finger(result['write']).cpu().numpy() | abstained
    repaired = write_back(raw, raw_frames, result['skeleton'].cpu().numpy(), write)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.repair-', dir=output.parent) as temp:
        staged = Path(temp) / output.name
        staged.mkdir()
        pq.write_table(with_skeleton(table, repaired), staged / SKELETON_FILE)
        np.savez_compressed(staged / DETECTION_FILE, timestamps=grid, mask=detected,
                            node_mask=write, abstained=abstained, static_phase=static)
        if marker is not None:
            shutil.copyfile(marker_path, staged / MARKER_FILE)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f'输出已存在：{output}')
        staged.rename(output)
    print(f'{output}，原始行 {len(raw)}，网格帧 {len(grid)}，写回节点帧 {int(write.sum())}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='使用 NVIDIA GPU 修复 HumanCOIN 手部骨架')
    parser.add_argument('source', type=Path, help='录制目录，或 --grid 模式下的 .npy 文件')
    parser.add_argument('output', type=Path, help='输出目录，或 --grid 模式下的 .npz 文件')
    parser.add_argument('--episodes', type=int, nargs='+', help='录制段编号，默认全部')
    parser.add_argument('--grid', action='store_true', help='修复现成的 100 Hz NumPy 网格')
    parser.add_argument('--freeze-allowed', type=Path, help='网格模式下的冻结检测布尔数组')
    parser.add_argument('--device', default=0, type=int, help='可见 CUDA GPU 的编号，默认 0')
    args = parser.parse_args()
    if not 0 <= args.device < torch.cuda.device_count():
        parser.error('未找到指定的 CUDA GPU，请检查驱动、PyTorch CUDA 版本和可见设备')
    device = torch.device('cuda', args.device)
    if (args.grid and args.episodes is not None) or (not args.grid and args.freeze_allowed is not None):
        parser.error('--episodes 用于录制模式，--freeze-allowed 用于网格模式')
    config = json.loads((ROOT / 'config/model.json').read_text(encoding='utf-8'))
    try:
        if args.grid:
            if args.output.exists() or args.output.is_symlink():
                raise FileExistsError(f'输出已存在：{args.output}')
        else:
            check_out_root(args.source, args.output)
            jobs = [(episode, args.output / episode.relative_to(args.source))
                    for episode in select_episodes(args.source, args.episodes)]
            for source, output in jobs:
                check_out_root(args.source, output)
                if not (source / SKELETON_FILE).is_file():
                    raise FileNotFoundError(source / SKELETON_FILE)
                if output.exists() or output.is_symlink():
                    raise FileExistsError(f'输出已存在：{output}')
        model = load_model(ROOT / 'checkpoints/v12_epoch105.pt', config, device)
        if args.grid:
            samples = torch.as_tensor(np.load(args.source, allow_pickle=False), device=device, dtype=torch.float32)
            allowed = None
            if args.freeze_allowed:
                allowed = torch.as_tensor(np.load(args.freeze_allowed, allow_pickle=False), device=device)
            result = repair_grid(model, samples, allowed, config)
            with args.output.open('xb') as stream:
                np.savez_compressed(stream, **{key: value.cpu().numpy() for key, value in result.items()})
            return 0
    except (ValueError, OSError, RuntimeError, FloatingPointError) as exc:
        parser.exit(1, f'{exc}\n')

    failed = False
    for source, output in jobs:
        try:
            repair_episode(source, output, model, config, device)
        except (ValueError, OSError, RuntimeError, FloatingPointError) as exc:
            print(f'{source}：{exc}', file=sys.stderr, flush=True)
            failed = True
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
