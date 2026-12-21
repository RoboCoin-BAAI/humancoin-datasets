import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from models.geometry import FINGER_NODES, GRID_DT, N_NODES, euler_to_quat_np, quat_to_rotmat_np


SKELETON_FILE = "observation.hand_skeleton.parquet"
EPISODE_GLOB = "data/chunk-*/episode_*"
EPISODE_NAME = re.compile(r"episode_([0-9]{6})")
TIMESTAMP_COLUMN = "timestamp"
HAND_BLOCKS = (0, 25)
MARKER_FILE = "observation.marker.parquet"
STATIC_CODES = ((49, 50), (97, 98))
EXEC_START = 81
NODE_ATTRS = ("x", "y", "z", "roll", "pitch", "yaw")
SKELETON_COLUMNS = [f"node{block + node:02d}_{attr}"
                    for block in HAND_BLOCKS for node in range(N_NODES) for attr in NODE_ATTRS]


def zero_order_grid(timestamps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.asarray(timestamps, dtype=np.float64)
    grid = t[0] + GRID_DT * np.arange(int(np.ceil((t[-1] - t[0]) / GRID_DT)))
    grid_row = np.searchsorted(t, grid, side="right") - 1
    row_frame = np.minimum(np.searchsorted(grid, t, side="left"), len(grid) - 1)
    return grid, grid_row, row_frame


def static_phase(grid: np.ndarray, marker: np.ndarray | None) -> np.ndarray:
    grid = np.asarray(grid, dtype=np.float64)
    out = np.zeros(len(grid), dtype=bool)
    if marker is None:
        return out
    time, code = marker[:, 0], marker[:, 1]
    exec_hits = time[code == EXEC_START]
    t_exec = exec_hits.min() if len(exec_hits) else np.inf
    for on, off in STATIC_CODES:
        on_hits = time[code == on]
        if not len(on_hits):
            continue
        t_on = on_hits.min()
        off_hits = time[(code == off) & (time >= t_on)]
        t_off = min(off_hits.min() if len(off_hits) else np.inf, t_exec)
        if np.isfinite(t_off):
            out |= (grid >= t_on) & (grid < t_off)
    return out


def write_back(raw: np.ndarray, row_frame: np.ndarray, repaired: np.ndarray,
               node_mask: np.ndarray) -> np.ndarray:
    if node_mask[..., 0].any() or any(
            not np.all(node_mask[..., chain] == node_mask[..., chain[:1]])
            for chain in FINGER_NODES.values()):
        raise ValueError("写回掩码必须以整指为单位，且不能改写腕节点")
    out = raw.copy()
    rows, hands, nodes = np.nonzero(node_mask[row_frame])


    frame = row_frame[rows]
    shift = raw[rows, hands, 0, :3] - repaired[frame, hands, 0, :3]


    valid = (np.isfinite(raw[rows, hands, 0]).all(-1)
             & np.isfinite(repaired[frame, hands, 0]).all(-1)
             & np.isfinite(shift).all(-1))
    rows, hands, nodes, frame = (x[valid] for x in (rows, hands, nodes, frame))
    out[rows, hands, nodes] = repaired[frame, hands, nodes]
    out[rows, hands, nodes, :3] += shift[valid]
    return out


def check_out_root(data_root: Path, out_root: Path) -> None:
    """out-root 等于或位于 data-root 内时报错，保证不会写进原数据。"""
    data, out = Path(data_root).resolve(), Path(out_root).resolve()
    if out == data or out.is_relative_to(data):
        raise ValueError(f"--out-root 不得等于或位于 --data-root 内: {out} (data-root={data})")


def select_episodes(data_root: Path, requested: list[int] | None) -> list[Path]:
    found = {}
    for path in sorted(data_root.glob(EPISODE_GLOB)):
        match = EPISODE_NAME.fullmatch(path.name)
        if match is None or not path.is_dir():
            continue
        index = int(match.group(1))
        if index in found:
            raise ValueError(f"episode {index} 在多个 chunk 里重复出现: {found[index]} 与 {path}")
        found[index] = path
    if not found:
        raise ValueError(f"{data_root} 下没有 {EPISODE_GLOB}")
    if requested is None:
        return [found[i] for i in sorted(found)]
    missing = sorted(set(requested) - set(found))
    if missing:
        raise ValueError(f"data-root 里没有 episode {missing}，现有 {sorted(found)}")
    return [found[i] for i in sorted(set(requested))]


def require_columns(column_names: list[str]) -> None:
    """骨架文件缺少预期列时报清晰的错误。"""
    missing = [name for name in [TIMESTAMP_COLUMN, *SKELETON_COLUMNS] if name not in set(column_names)]
    if missing:
        raise ValueError(f"骨架文件缺 {len(missing)} 列，例如 {missing[:3]}")


def check_hand_order(raw):
    """本数据的腕系中，食指 MCP 减小指 MCP 的 y 分量左负右正。只识别明显反序。"""
    sample = raw[::max(1, len(raw)//64)]
    valid = np.isfinite(sample[:, :, [0, 6, 21]]).all((1, 2, 3))
    if not valid.any():
        return
    sample = sample[valid]
    rotation = quat_to_rotmat_np(euler_to_quat_np(sample[:, :, 0, 3:]))
    across = sample[:, :, 6, :3] - sample[:, :, 21, :3]
    y = np.median((across * rotation[..., 1]).sum(-1), axis=0)
    if y[0] > .02 and y[1] < -.02:
        raise ValueError("左右手块疑似互换，腕系掌宽方向与本数据约定相反，请核对源文件")


def read_skeleton(table) -> tuple[np.ndarray, np.ndarray]:
    """parquet 表 → (时间戳 (N,) float64, 骨架 (N,2,25,6) float32)。"""
    require_columns(table.column_names)
    for name in SKELETON_COLUMNS:
        if not pa.types.is_float32(table.schema.field(name).type):
            raise ValueError(f"列 {name} 的类型是 {table.schema.field(name).type}，预期 float32")
    timestamps = table.column(TIMESTAMP_COLUMN).to_numpy().astype(np.float64)
    flat = np.stack([table.column(name).to_numpy() for name in SKELETON_COLUMNS], axis=1)
    raw = flat.reshape(len(table), len(HAND_BLOCKS), N_NODES, len(NODE_ATTRS))
    check_hand_order(raw)
    return timestamps, raw


def validate_marker(grid, marker):
    """允许边界处少量采样误差，拒绝明显错钟或缺失的阶段。"""
    if marker is None:
        return
    if not len(marker) or not np.isfinite(marker).all():
        raise ValueError("marker 为空或含非有限值")
    time, code = marker.T
    previous = -np.inf
    for start, stop in (*STATIC_CODES, (EXEC_START, 82)):
        on, off = time[code == start], time[code == stop]
        if not len(on) or not len(off) or not previous <= on[0] < off[0]:
            raise ValueError(f"marker 缺失或乱序 {start}/{stop}")
        if on[0] < grid[0] - .5 or off[0] > grid[-1] + .5:
            raise ValueError(f"marker 超出骨架时钟 {start}/{stop}")
        previous = off[0]


def read_marker(path: Path) -> np.ndarray | None:
    """marker parquet → (M,2) float64 [timestamp, code]，按时间排序（稳定）；文件不存在返回 None，缺列报 ValueError。"""
    path = Path(path)
    if not path.is_file():
        return None
    table = pq.read_table(path)
    missing = [name for name in ("timestamp", "code") if name not in table.column_names]
    if missing:
        raise ValueError(f"{path} 缺列 {missing}，现有列 {table.column_names}")
    marker = np.stack([table.column("timestamp").to_numpy().astype(np.float64),
                       table.column("code").to_numpy().astype(np.float64)], axis=1)
    return marker[np.argsort(marker[:, 0], kind="stable")]


def with_skeleton(table, skeleton: np.ndarray):
    """替换骨架列，其余列、schema 与 schema 元数据原样保留（写法同 manus_repair 的 replace_columns）。"""
    flat = skeleton.reshape(len(table), -1)
    new_columns = {name: flat[:, c] for c, name in enumerate(SKELETON_COLUMNS)}
    columns = [pa.array(np.ascontiguousarray(new_columns[name]), type=field.type)
               if name in new_columns else table.column(name)
               for name, field in zip(table.column_names, table.schema)]
    return pa.Table.from_arrays(columns, schema=table.schema)


def anchored_windows(envelope, window, context):
    """Group events whose allowed window starts overlap; each event is written once."""
    total = len(envelope)
    events = []
    for hand in range(2):
        for finger in range(5):
            edges = np.flatnonzero(np.diff(envelope[:, hand, finger], prepend=False, append=False))
            for lo, hi in edges.reshape(-1, 2):
                earliest = max(0, hi + context - window)
                latest = min(total - window, lo - context)
                if earliest > latest:
                    raise ValueError("repair group cannot fit with its context")
                events.append((latest, earliest, lo, hi, hand, finger))
    start = -1
    windows = {}
    for latest, earliest, lo, hi, hand, finger in sorted(events):
        if start < earliest:
            start = latest
            windows[start] = []
        windows[start].append((lo, hi, hand, finger))
    return windows
