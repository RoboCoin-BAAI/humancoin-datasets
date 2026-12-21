import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

N_NODES = 25
GRID_DT = 0.01


FINGER_NODES: dict[str, list[int]] = {
    "Thumb":  [1, 2, 3, 4],
    "Index":  [5, 6, 7, 8, 9],
    "Middle": [10, 11, 12, 13, 14],
    "Ring":   [15, 16, 17, 18, 19],
    "Pinky":  [20, 21, 22, 23, 24],
}

FINGER_NODE_MATRIX = np.zeros((len(FINGER_NODES), N_NODES), dtype=bool)
for finger, nodes in enumerate(FINGER_NODES.values()):
    FINGER_NODE_MATRIX[finger, nodes] = True


def euler_xyz_to_rotmat(euler_deg: Tensor) -> Tensor:
    """外旋 XYZ 欧拉角（度）→ R = Rz @ Ry @ Rx。输入 (..., 3)，输出 (..., 3, 3)。"""
    rad = torch.deg2rad(euler_deg)
    x, y, z = rad[..., 0], rad[..., 1], rad[..., 2]
    cx, sx = x.cos(), x.sin()
    cy, sy = y.cos(), y.sin()
    cz, sz = z.cos(), z.sin()
    zero, one = torch.zeros_like(x), torch.ones_like(x)
    shape = (*euler_deg.shape[:-1], 3, 3)
    Rx = torch.stack([one, zero, zero, zero, cx, -sx, zero, sx, cx], -1).reshape(shape)
    Ry = torch.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], -1).reshape(shape)
    Rz = torch.stack([cz, -sz, zero, sz, cz, zero, zero, zero, one], -1).reshape(shape)
    return Rz @ Ry @ Rx


def rotmat_to_6d(R: Tensor) -> Tensor:
    return R[..., :2, :].reshape(*R.shape[:-2], 6)


def rot6d_to_rotmat(x6: Tensor) -> Tensor:
    """6D → 旋转矩阵，Gram-Schmidt。退化输入（近零/共线）时回退到正交补。"""
    a1, a2 = x6[..., :3], x6[..., 3:6]
    n1 = a1.norm(dim=-1, keepdim=True)
    b1 = a1 / n1.clamp(min=1e-8)
    e0 = torch.zeros_like(b1)
    e0[..., 0] = 1.0
    e2 = torch.zeros_like(b1)
    e2[..., 2] = 1.0
    b1 = torch.where(n1 > 1e-6, b1, e0)
    a2p = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    n2 = a2p.norm(dim=-1, keepdim=True)
    b2 = a2p / n2.clamp(min=1e-8)
    helper = torch.where(b1[..., :1].abs() < 0.9, e0, e2)
    alt = torch.cross(b1, helper, dim=-1)
    alt = alt / alt.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    b2 = torch.where(n2 > 1e-6, b2, alt)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def rotmat_to_euler_xyz(R: Tensor) -> Tensor:
    """旋转矩阵 → 外旋 XYZ 欧拉角（度）。仅在推理阶段使用（见 token_to_skel）。"""
    sy = -R[..., 2, 0].clamp(-1.0, 1.0)
    cy = (1.0 - sy ** 2).clamp(min=1e-12).sqrt()
    lock = cy < 1e-4
    safe = torch.where(lock, torch.ones_like(cy), cy)
    x = torch.atan2(R[..., 2, 1] / safe, R[..., 2, 2] / safe)
    z = torch.atan2(R[..., 1, 0] / safe, R[..., 0, 0] / safe)
    x = torch.where(lock, torch.zeros_like(x), x)
    z = torch.where(lock, torch.atan2(-R[..., 0, 1], R[..., 1, 1]), z)
    return torch.stack((x, torch.atan2(sy, cy), z), dim=-1).rad2deg()


def skel_to_token(skel: Tensor) -> Tensor:
    """(B,T,2,25,6)[xyz+rpy] → (B,T,2,25,9)[xyz+6d]。"""
    return torch.cat((skel[..., :3], rotmat_to_6d(euler_xyz_to_rotmat(skel[..., 3:]))), dim=-1)


def renorm_token(token: Tensor) -> Tensor:
    """6D 部分重新正交化，xyz 原样。"""
    return torch.cat((token[..., :3], rotmat_to_6d(rot6d_to_rotmat(token[..., 3:9]))), dim=-1)


@torch.no_grad()
def token_to_skel(token: Tensor) -> Tensor:
    """(...,25,9) → (...,25,6)[xyz+rpy]。只在推理/评估使用。"""
    rpy = rotmat_to_euler_xyz(rot6d_to_rotmat(token[..., 3:9]))
    return torch.cat((token[..., :3], rpy), dim=-1)


@torch.no_grad()
def tokens_to_output(token: Tensor, skel_input: Tensor, node_corrupt: Tensor) -> Tensor:
    with torch.autocast(device_type=token.device.type, enabled=False):
        repaired = token_to_skel(token.float())
        return torch.where(node_corrupt.to(torch.bool).unsqueeze(-1), repaired, skel_input.float())


def anchor_indices(valid: Tensor) -> tuple[Tensor, Tensor]:
    """(B,T,N) bool → 每帧向前、向后最近的有效帧编号（含自身）；没有时分别为 -1 和 T。"""
    B, T, N = valid.shape
    idx = torch.arange(T, device=valid.device).view(1, T, 1).expand(B, T, N)
    prev = torch.where(valid, idx, torch.full_like(idx, -1)).cummax(1).values
    nxt = torch.where(valid, idx, torch.full_like(idx, T)).flip(1).cummin(1).values.flip(1)
    return prev, nxt


def interp_tokens(token: Tensor, corrupt: Tensor, abstain: Tensor | None = None) -> Tensor:
    shape = token.shape
    B, T, D = shape[0], shape[1], shape[-1]
    token = token.reshape(B, T, -1, D)
    corrupt = corrupt.reshape(B, T, -1)
    idx = torch.arange(T, device=token.device).view(1, T, 1)
    valid = ~corrupt
    if abstain is not None:
        valid = valid & ~abstain.reshape(B, T, -1)
    prev, nxt = anchor_indices(valid)
    has_prev, has_next = prev >= 0, nxt < T
    pi, ni = prev.clamp(min=0), nxt.clamp(max=T - 1)
    gather = lambda ix: torch.gather(token, 1, ix.unsqueeze(-1).expand(-1, -1, -1, token.shape[-1]))
    vp, vn = gather(pi), gather(ni)
    w = ((idx - pi).to(token.dtype) / (ni - pi).clamp(min=1).to(token.dtype)).unsqueeze(-1)
    out = vp * (1.0 - w) + vn * w
    out = torch.where(has_prev.unsqueeze(-1), out, vn)
    out = torch.where(has_next.unsqueeze(-1), out, vp)
    write = corrupt & (has_prev | has_next)
    return torch.where(write.unsqueeze(-1), renorm_token(out), token).reshape(shape)


def motion_prior_tokens(token: Tensor, corrupt: Tensor, abstain: Tensor | None = None,
                        max_frames: int = 0, linear: Tensor | None = None) -> Tensor:
    if not 0 <= max_frames <= 30:
        raise ValueError("max_frames must be between 0 and 30")
    if linear is None:
        linear = interp_tokens(token, corrupt, abstain)
    if max_frames == 0:
        return linear
    shape = token.shape
    batch, time = shape[:2]
    values = token.reshape(batch, time, -1, shape[-1])
    bad = corrupt.reshape(batch, time, -1).bool()
    valid = ~bad
    if abstain is not None:
        valid = valid & ~abstain.reshape_as(bad).bool()
    valid = valid & torch.isfinite(values[..., :3]).all(-1)
    left, right = anchor_indices(valid)
    eligible = bad & (left > 0) & (right < time - 1) & (right - left - 1 <= max_frames)
    if abstain is not None:
        eligible = eligible & ~abstain.reshape_as(bad).bool()
    # 只取满足 Hermite 条件的节点，避免创建整窗大小的临时张量。
    b, t, n = eligible.nonzero(as_tuple=True)
    l, r = left[b, t, n], right[b, t, n]
    keep = valid[b, l - 1, n] & valid[b, r + 1, n]
    b, t, n, l, r = (v[keep] for v in (b, t, n, l, r))
    xyz = values[..., :3]
    p, q = xyz[b, l, n], xyz[b, r, n]
    diff = q - p
    span = (r - l).to(token.dtype).unsqueeze(-1)
    u = (t - l).to(token.dtype).unsqueeze(-1) / span

    def limit(slope: Tensor) -> Tensor:
        return diff.sign() * torch.minimum((slope * diff.sign()).clamp_min(0), 1.5 * diff.abs())

    m0 = limit(span * (p - xyz[b, l - 1, n]))
    m1 = limit(span * (xyz[b, r + 1, n] - q))
    z = p + diff * u.square() * (3 - 2 * u) + u * (1 - u) * ((1 - u) * m0 - u * m1)
    result = linear.reshape(batch, time, -1, shape[-1]).clone()
    result[b, t, n, :3] = z
    return result.reshape(shape)


def expand_finger_mask(fault_mask: Tensor) -> Tensor:
    """(...,2,5) → (...,2,25) 逐节点展开；腕节点恒为 False。"""
    matrix = torch.as_tensor(FINGER_NODE_MATRIX, dtype=torch.bool, device=fault_mask.device)
    return (fault_mask.unsqueeze(-1) & matrix).any(dim=-2)


def whole_finger_mask(nodes: Tensor) -> Tensor:
    flags = torch.stack([nodes[..., chain].bool().any(-1) for chain in FINGER_NODES.values()], -1)
    return expand_finger_mask(flags)


def project_bones(candidate: Tensor, observed: Tensor, mask: Tensor, blocked: Tensor | None) -> Tensor:
    parents = [0, *(parent for chain in FINGER_NODES.values() for parent in [0, *chain[:-1]])]
    xyz = candidate[..., :3]
    raw = observed[..., :3]
    raw_edges = raw - raw[..., parents, :]
    available = ~mask if blocked is None else ~(mask | blocked.bool())
    with torch.no_grad():
        lengths = raw_edges.norm(dim=-1)
        ok = available & available[..., parents] & (lengths > 1e-7) & torch.isfinite(lengths)
        reference = lengths.masked_fill(~ok, torch.nan).nanmedian(1, keepdim=True).values


        reference = torch.where(torch.isfinite(reference), reference, lengths)
    edges = xyz - xyz[..., parents, :]
    edges = torch.where(edges.norm(dim=-1, keepdim=True) > 1e-7, edges, raw_edges)
    fallback = edges.new_tensor([1., 0., 0.])
    edges = torch.where(edges.norm(dim=-1, keepdim=True) > 1e-7, edges, fallback)
    vectors = F.normalize(edges, dim=-1, eps=1e-7) * reference[..., None]
    positions = raw[..., :1, :] + vectors.unflatten(-2, (5, 5)).cumsum(-2).flatten(-3, -2)
    result = torch.cat((positions, candidate[..., 3:]), dim=-1)
    return torch.where(mask[..., None], result, observed)


def euler_to_quat_np(euler_deg: np.ndarray) -> np.ndarray:
    half = np.deg2rad(euler_deg) * 0.5
    cx, cy, cz = np.cos(half[..., 0]), np.cos(half[..., 1]), np.cos(half[..., 2])
    sx, sy, sz = np.sin(half[..., 0]), np.sin(half[..., 1]), np.sin(half[..., 2])
    return np.stack((
        cx * cy * cz + sx * sy * sz,
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
    ), axis=-1)


def quat_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack((
        np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)), -1),
        np.stack((2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)), -1),
        np.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1),
    ), -2)
