from typing import Mapping, NamedTuple, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from .geometry import FINGER_NODES, FINGER_NODE_MATRIX, expand_finger_mask, whole_finger_mask


def run_bounds(mask: Tensor) -> tuple[Tensor, Tensor]:
    """为每个 True 帧返回所属连续段的起止帧（含端点）。"""
    T = mask.shape[1]
    idx = torch.arange(T, device=mask.device).view(1, T, *([1] * (mask.dim() - 2)))
    idx = idx.expand_as(mask)
    prev = torch.zeros_like(mask)
    prev[:, 1:] = mask[:, :-1]
    nxt = torch.zeros_like(mask)
    nxt[:, :-1] = mask[:, 1:]
    start = torch.where(mask & ~prev, idx, torch.full_like(idx, -1)).cummax(dim=1).values
    end = torch.where(mask & ~nxt, idx, torch.full_like(idx, T)).flip(1).cummin(dim=1).values.flip(1)
    return start, end


JOINTS = (
    (1, 0, 0, "2dof"), (2, 1, 0, "hinge"), (3, 2, 0, "hinge"),
    (5, 0, 1, "rigid"), (6, 5, 1, "2dof"), (7, 6, 1, "hinge"), (8, 7, 1, "hinge"),
    (10, 0, 2, "rigid"), (11, 10, 2, "2dof"), (12, 11, 2, "hinge"), (13, 12, 2, "hinge"),
    (15, 0, 3, "rigid"), (16, 15, 3, "2dof"), (17, 16, 3, "hinge"), (18, 17, 3, "hinge"),
    (20, 0, 4, "rigid"), (21, 20, 4, "2dof"), (22, 21, 4, "hinge"), (23, 22, 4, "hinge"),
)


HAS_DOF = tuple(k != "rigid" for _, _, _, k in JOINTS)


JOINT_NAMES = ("Thumb.CMC", "Thumb.MCP", "Thumb.IP") + tuple(
    f"{finger}.{joint}" for finger in ("Index", "Middle", "Ring", "Pinky")
    for joint in ("CMC", "MCP", "PIP", "DIP"))


_FINGER_OF_NODE = {n: f for f, nodes in enumerate(FINGER_NODES.values()) for n in nodes}


class _Consts(NamedTuple):
    child: Tensor
    parent: Tensor
    joint_finger: Tensor
    has_dof: Tensor
    frozen_joint_finger: Tensor
    distal: Tensor
    is_2dof: Tensor
    finger_with_wrist: Tensor


_CACHE: dict = {}


def _one_hot(finger_of: list, n_finger: int = 5) -> Tensor:
    m = torch.zeros(n_finger, len(finger_of))
    for k, f in enumerate(finger_of):
        m[f, k] = 1.0
    return m


def _constants(device: torch.device) -> _Consts:
    if device in _CACHE:
        return _CACHE[device]
    joint_finger = _one_hot([f for _, _, f, _ in JOINTS])
    finger_with_wrist = torch.zeros(5, 25, dtype=torch.bool)
    for n, f in _FINGER_OF_NODE.items():
        finger_with_wrist[f, n] = True
    finger_with_wrist[:, 0] = True
    consts = _Consts(
        child=torch.tensor([c for c, _, _, _ in JOINTS]),
        parent=torch.tensor([p for _, p, _, _ in JOINTS]),
        joint_finger=joint_finger,
        has_dof=torch.tensor(HAS_DOF, dtype=torch.float64),
        frozen_joint_finger=joint_finger * torch.tensor(HAS_DOF, dtype=joint_finger.dtype),
        distal=torch.tensor([name.endswith(('.PIP', '.DIP', '.IP')) for name in JOINT_NAMES]),
        is_2dof=torch.tensor([k == "2dof" for _, _, _, k in JOINTS]),
        finger_with_wrist=finger_with_wrist,
    )
    consts = _Consts(*(t.to(device) for t in consts))
    _CACHE[device] = consts
    return consts


class DetectorConfig(NamedTuple):
    """configs/default.json 的 detector 区块（除 point 外），列表型字段存 tuple。"""
    z_ramp: tuple
    speed_median_frames: int
    speed_cap_deg: float
    spike_abs_deg: float
    spike_speed_gain: float
    rough_frames: int
    rough_abs_deg: float
    rough_speed_gain: float
    jump_lo_deg: float
    jump_hi_deg: float
    return_ratio: float
    bracket_max_frames: int
    exact_eps_deg: float
    exact_frames: tuple
    hold_run_frac: float
    range_bounds: list
    range_excess_deg: tuple
    hinge_swing_deg: tuple
    near_freeze_window_frames: int = 0
    suppress_invalid_transients: bool = False
    directional_range: bool = False
    hand_prior: dict | None = None
    sustained_swing_excess_deg: tuple | None = None


_TUPLE_FIELDS = ("z_ramp", "exact_frames", "range_excess_deg", "hinge_swing_deg")


def detector_config(config: Mapping) -> tuple[DetectorConfig, dict]:
    """config["detector"] → (DetectorConfig, point 字典)。缺键直接 KeyError，range_bounds 形状不对 ValueError。"""
    d = config["detector"]
    lo, hi = d["hinge_swing_deg"]
    if not 0 <= lo < hi:
        raise ValueError("hinge_swing_deg 需满足 0 <= lo < hi")
    optional = DetectorConfig._field_defaults
    values = {f: tuple(d[f]) if f in _TUPLE_FIELDS else d[f]
              for f in DetectorConfig._fields if f not in optional}
    width = d.get("near_freeze_window_frames", 0)
    if not isinstance(width, int) or (width != 0 and (width < 3 or width % 2 == 0)):
        raise ValueError("near_freeze_window_frames must be zero or an odd integer >= 3")
    values["near_freeze_window_frames"] = width
    values["suppress_invalid_transients"] = d.get("suppress_invalid_transients", False)
    values["directional_range"] = d.get("directional_range", False)
    sustained = d.get("sustained_swing_excess_deg")
    if sustained is not None:
        if not (values["directional_range"] and len(sustained) == 2 and
                0 <= sustained[0] < sustained[1] < float("inf")):
            raise ValueError("sustained_swing_excess_deg requires directional range and increasing finite limits")
        values["sustained_swing_excess_deg"] = tuple(sustained)
    prior = values["hand_prior"] = d.get("hand_prior")
    if prior is not None:
        for key, shape in (("weights", (2,3,10)), ("cutoff", (2,3)), ("swing", (2,3,5,2,2))):
            x = torch.tensor(prior[key])
            if x.shape != shape or not torch.isfinite(x).all():
                raise ValueError(f"Invalid hand_prior.{key}")
        if (torch.tensor(prior["cutoff"]) <= 0).any():
            raise ValueError("hand_prior.cutoff must be positive")
    bounds = values["range_bounds"]
    if not (len(bounds) == 2 and all(len(hand) == len(JOINTS) and all(
            len(joint) == 3 and all(len(pair) == 2 for pair in joint) for joint in hand) for hand in bounds)):
        raise ValueError("detector.range_bounds 的形状必须是 [2][19][3][2]")
    return DetectorConfig(**values), dict(d["point"])


_RANGE_CACHE: dict = {}


def _range_tensor(cfg: DetectorConfig, device: torch.device) -> Tensor:
    key = (device, id(cfg.range_bounds))
    if key not in _RANGE_CACHE:
        _RANGE_CACHE[key] = (cfg.range_bounds, torch.tensor(cfg.range_bounds, dtype=torch.float64, device=device))
    return _RANGE_CACHE[key][1]


def euler_to_quat(e_deg: Tensor) -> Tensor:
    """外旋 XYZ 欧拉角(度) (...,3) → 四元数 (w,x,y,z) (...,4)，与 model.py 的公式一致。"""
    h = torch.deg2rad(e_deg) * 0.5
    cx, cy, cz = h[..., 0].cos(), h[..., 1].cos(), h[..., 2].cos()
    sx, sy, sz = h[..., 0].sin(), h[..., 1].sin(), h[..., 2].sin()
    return torch.stack((cx * cy * cz + sx * sy * sz, sx * cy * cz - cx * sy * sz,
                        cx * sy * cz + sx * cy * sz, cx * cy * sz - sx * sy * cz), -1)


def quat_mul(a: Tensor, b: Tensor) -> Tensor:
    """Hamilton 积，(...,4) × (...,4) → (...,4)。"""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw), -1)


def quat_conj(q: Tensor) -> Tensor:
    """共轭，(...,4) → (...,4)。"""
    return q * q.new_tensor([1.0, -1.0, -1.0, -1.0])


def canonical(q: Tensor) -> Tensor:
    """规范化到 w ≥ 0，(...,4) → (...,4)。"""
    return torch.where(q[..., :1] < 0, -q, q)


def joint_coordinates(skel: Tensor) -> Tensor:
    const = _constants(skel.device)
    q = euler_to_quat(skel[..., 3:].double())
    qr = canonical(quat_mul(quat_conj(q[..., const.parent, :]), q[..., const.child, :]))
    w, y = qr[..., 0], qr[..., 2]
    n_t = torch.sqrt(w * w + y * y)
    theta = 2.0 * torch.atan2(y, w)
    ok_t = n_t > 1e-12
    safe_t = n_t.clamp_min(1e-12)
    zero = torch.zeros_like(w)
    q_t = torch.stack((torch.where(ok_t, w / safe_t, torch.ones_like(w)), zero,
                       torch.where(ok_t, y / safe_t, zero), zero), -1)
    q_s = canonical(quat_mul(qr, quat_conj(q_t)))
    n_s = torch.sqrt(q_s[..., 1] ** 2 + q_s[..., 3] ** 2)
    ok_s = n_s > 1e-12
    k = torch.where(ok_s, 2.0 * torch.atan2(n_s, q_s[..., 0]) / n_s.clamp_min(1e-12),
                    torch.full_like(n_s, 2.0))
    coords = torch.rad2deg(torch.stack((theta, k * q_s[..., 1], k * q_s[..., 3]), -1))

    twist = coords[..., 0]
    steps = twist[:, 1:] - twist[:, :-1]
    turns = (steps / 360.0).round().cumsum(dim=1)
    coords[:, 1:, ..., 0] = twist[:, 1:] - 360.0 * turns
    return coords


def ramp(x: Tensor, lo: float, hi: float) -> Tensor:
    """clamp((x−lo)/(hi−lo), 0, 1)，形状不变。"""
    return ((x - lo) / (hi - lo)).clamp(0.0, 1.0)


def _time_index(x: Tensor) -> Tensor:
    T = x.shape[1]
    return torch.arange(T, device=x.device).view(1, T, *([1] * (x.dim() - 2))).expand(x.shape)


def run_length_back(same: Tensor) -> Tensor:
    """(B,T,...) bool → 同形 long：到当前帧为止连续 True 的个数，False 处为 0。"""
    idx = _time_index(same)
    last_false = torch.where(~same, idx, torch.full_like(idx, -1)).cummax(dim=1).values
    return idx - last_false


def run_stats(still: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    idx = _time_index(still)
    back = run_length_back(still)
    ahead = run_length_back(still.flip(1)).flip(1)
    first = idx - back + 1
    last = idx + ahead - 1
    frames = (back + ahead) * still
    return frames, first, last


def frame_from_transition(x: Tensor) -> Tensor:
    """(B,T,...) → 同形。转移 t 描述帧 t−1→t，帧 t 取转移 t 与 t+1 的较大者。"""
    nxt = torch.cat((x[:, 1:], torch.zeros_like(x[:, :1])), 1)
    return torch.maximum(x, nxt)


def _apply_time(x: Tensor, fn) -> Tensor:
    y = x.movedim(1, -1)
    shape = y.shape
    out = fn(y.reshape(-1, 1, shape[-1]))
    return out.reshape(shape).movedim(-1, 1)


def moving_mean(x: Tensor, k: int) -> Tensor:
    """(B,T,...) → 同形。居中滑动均值，k 奇数，边缘截短（只平均窗口内的帧）。"""
    return _apply_time(x, lambda z: F.avg_pool1d(z, k, 1, k // 2, count_include_pad=False))


def moving_median(x: Tensor, k: int) -> Tensor:
    """(B,T,...) → 同形。居中滑动中值，k 奇数，边缘复制填充。"""
    p = k // 2
    return _apply_time(x, lambda z: F.pad(z, (p, p), mode="replicate").unfold(-1, k, 1).median(-1).values)


def finger_max(x: Tensor, matrix: Tensor) -> Tensor:
    """x (...,K) ≥ 0，matrix (5,K) 0/1 → (...,5)：每指取所属元素的最大值。"""
    return (x.unsqueeze(-2) * matrix).amax(-1)


def gather_time(x: Tensor, index: Tensor) -> Tensor:
    """沿 dim=1 取值。index 与 x 同形，或比 x 少最后一维（会扩展到 x 的最后一维）。"""
    if index.dim() == x.dim() - 1:
        index = index.unsqueeze(-1).expand(*index.shape, x.shape[-1])
    return torch.gather(x, 1, index)


def destale(c: Tensor, hold_t: Tensor) -> tuple[Tensor, Tensor]:
    T = c.shape[1]
    fresh = ~hold_t
    idx = _time_index(hold_t)
    prev = torch.where(fresh, idx, torch.full_like(idx, -1)).cummax(dim=1).values
    nxt = torch.where(fresh, idx, torch.full_like(idx, T)).flip(1).cummin(dim=1).values.flip(1)
    tail = nxt >= T
    nxt_c = nxt.clamp(max=T - 1)
    w = ((idx - prev).to(c.dtype) / (nxt_c - prev).clamp(min=1)).masked_fill(tail, 0.0)
    expand = lambda i: i[..., None, None].expand(*i.shape, *c.shape[-2:])
    c_prev, c_next = torch.gather(c, 1, expand(prev)), torch.gather(c, 1, expand(nxt_c))
    return c_prev + w[..., None, None] * (c_next - c_prev), tail


def glitch_scores(c: Tensor, s: Tensor, m: Tensor, cfg: DetectorConfig,
                  raw: Optional[Tensor] = None) -> tuple[Tensor, Tensor, Tensor]:
    """c (B,T,2,19,3) float32，s/m (B,T,2,19) → spike, rough, bracket，各 (B,T,2,19)。"""
    T = c.shape[1]

    e1 = torch.zeros_like(s)
    e1[:, 1:-1] = (c[:, 2:] - 2.0 * c[:, 1:-1] + c[:, :-2]).norm(dim=-1)
    limit = cfg.spike_abs_deg + cfg.spike_speed_gain * m


    x = c if raw is None else raw.float()
    step = (x[:, 1:] - x[:, :-1]).norm(dim=-1)
    chord = (x[:, 2:] - x[:, :-2]).norm(dim=-1)
    back = torch.zeros_like(s)
    back[:, 1:-1] = (step[:, :-1] + step[:, 1:] - chord).clamp_min(0)

    rebound = ramp(back / (0.75 * limit), *cfg.z_ramp)
    isolated = torch.zeros_like(s, dtype=torch.bool)

    padded = F.pad(step, (0, 0, 0, 0, 2, 2))
    local = torch.maximum(torch.maximum(padded[:, :-2], padded[:, 1:-1]), padded[:, 2:])
    outside = torch.maximum(local[:, :-5], local[:, 5:])

    quiet = cfg.spike_abs_deg / 8
    isolated[:, 2:-2] = ((rebound[:, 2:-2] > 0.5) & (outside < quiet)
                         & (chord[:, 1:-1] < 2 * quiet))

    wings = torch.zeros_like(isolated)
    wings[:, :-1] = isolated[:, 1:]
    wings[:, 1:] |= isolated[:, :-1]
    spike = torch.maximum(ramp(e1 / limit, *cfg.z_ramp).masked_fill(wings, 0), rebound)

    sustained = e1.masked_fill(wings | isolated, 0)
    e_rough = moving_mean(sustained * sustained, cfg.rough_frames).sqrt()
    rough = ramp(e_rough / (cfg.rough_abs_deg + cfg.rough_speed_gain * m), *cfg.z_ramp)

    raw_speed = torch.zeros_like(s)
    raw_speed[:, 1:] = step
    edge = torch.zeros_like(s)
    edge[:, 1:-1] = (x[:, 2:] - 2*x[:, 1:-1] + x[:, :-2]).norm(dim=-1)

    excess = (edge - 2*m).clamp_min(0)
    spike = torch.maximum(spike, ramp(excess / limit, *cfg.z_ramp).masked_fill(wings, 0))

    c, s = x, raw_speed
    idx = _time_index(s)
    neg = torch.full_like(idx, -1)
    jump = s > cfg.jump_lo_deg
    e = torch.where(jump, idx, neg).cummax(1).values
    has = e >= 1
    ec = e.clamp(min=1)
    base = gather_time(c, ec - 1)
    J = gather_time(s, ec)
    away = has & ((c - base).norm(dim=-1) >= cfg.return_ratio * J)
    c_next = torch.cat((c[:, 1:], c[:, -1:]), 1)
    away_nxt = (c_next - base).norm(dim=-1) >= cfg.return_ratio * J
    away_nxt[:, -1] = True
    last_na = torch.where(~away, idx, neg).cummax(1).values
    in_run = away & (last_na < e)
    end_flag = in_run & ~away_nxt
    nxt_end = torch.where(end_flag, idx, torch.full_like(idx, T)).flip(1).cummin(1).values.flip(1)
    ne = nxt_end.clamp(max=T - 1)
    same_jmp = (gather_time(e, ne) == e) & (nxt_end < T)
    filled = in_run & same_jmp & (nxt_end - e + 1 <= cfg.bracket_max_frames)

    returned = torch.zeros_like(jump)
    returned[:, 1:] = end_flag[:, :-1]
    count = (jump & returned).long().cumsum(1)
    reset = torch.where(jump & ~returned, count, 0).cummax(1).values
    paired = filled & ((count - reset) % 2 == 0)
    bracket = ramp(J, cfg.jump_lo_deg, cfg.jump_hi_deg) * paired
    return spike, rough, bracket


def range_excess(c: Tensor, bounds: Tensor) -> Tensor:
    lo, hi = bounds[..., 0], bounds[..., 1]
    dev = c - (lo + hi) * 0.5
    dev[..., 0] -= 360.0 * (dev[..., 0] / 360.0).round()
    excess = (dev.abs() - (hi - lo) * 0.5).amax(-1)

    return excess * _constants(c.device).has_dof


def range_scores(c: Tensor, bounds: Tensor, cfg: DetectorConfig) -> Tensor:
    """原帧逐分量越界分与远端关节摆角分取大。合成摆角不随屈伸引起的轴向旋转而变。"""
    distal = _constants(c.device).distal
    swing = c[..., 1:].norm(dim=-1)
    if cfg.sustained_swing_excess_deg is not None:


        c = c.clone()
        c[..., 1:] = torch.where(distal[..., None], bounds[..., 1:, :].mean(-1), c[..., 1:])
    if cfg.directional_range:
        lo, hi = bounds[..., 0], bounds[..., 1]
        theta = c[..., 0] - (lo[..., 0] + hi[..., 0]) * .5
        theta = theta - 360 * (theta / 360).round()
        half = (hi[..., 0] - lo[..., 0]) * .5

        positive = ramp(theta - half, *cfg.range_excess_deg)
        relax = (4, 8, 9, 10, 12, 13, 14, 16, 17, 18)
        positive[..., relax] = ramp((theta - half)[..., relax], 3., 11.)
        reverse = ramp(-theta - half, 0., 6.)
        side = torch.maximum(lo[..., 1:] - c[..., 1:], c[..., 1:] - hi[..., 1:]).amax(-1)
        score = torch.maximum(torch.maximum(reverse, positive), ramp(side, 0., 6.))
        score = score * _constants(c.device).has_dof
    else:
        score = ramp(range_excess(c, bounds), *cfg.range_excess_deg)

    radius = bounds[..., 1:, :].abs().amax((-1, -2))
    lateral = ramp(swing - radius, *(cfg.sustained_swing_excess_deg or cfg.hinge_swing_deg))
    score = torch.maximum(score, lateral * distal)
    return score.float()


def hand_evidence(raw, prior, suspect):
    """Return MCP swing and leave-one-finger-out residuals for M/R/P only."""
    joints = (8, 12, 16)
    device = raw.device
    c = raw[..., (8,9,10,12,13,14,16,17,18), 0].float()
    c = c - 360 * (c / 360).round()
    theta = c[..., ::3]
    w = torch.as_tensor(prior["weights"], device=device, dtype=c.dtype)
    cutoff = torch.as_tensor(prior["cutoff"], device=device, dtype=c.dtype)
    prediction = (c.unsqueeze(-2) * w[..., :9]).sum(-1) + w[..., 9]
    ratio = (theta - prediction).abs() / cutoff

    limits = torch.as_tensor(prior["swing"], device=device, dtype=c.dtype)
    index = (theta / 30).clamp(0, 4)
    i = index.long().clamp_max(3)
    h = torch.arange(2, device=device)[:, None]
    f = torch.arange(3, device=device)
    local = torch.lerp(limits[h, f, i], limits[h, f, i + 1], (index - i)[..., None, None])
    swing = raw[..., joints, 1:].float()
    excess = torch.maximum(local[..., 0, :] - swing, swing - local[..., 1, :]).amax(-1)


    top = ratio.topk(2, dim=-1).values
    dominant = ratio > 1.15 * top[..., 1:2]
    unreliable = suspect | (excess > 6)
    trusted = unreliable.sum(-1, keepdim=True) == unreliable.long()
    return excess, ratio, dominant & trusted


def local_rebounds(x, speed):
    """Short excursions with two opposite edges, also when a plateau hides the peak."""
    result = torch.zeros_like(speed)
    for width in (2, 3, 4):
        if x.shape[1] < width + 2:
            break
        before, after = x[:, :-width-1], x[:, width+1:]
        entry = (x[:, 1:-width] - before).norm(dim=-1)
        exit_speed = (x[:, width:-1] - after).norm(dim=-1)
        amplitude = torch.minimum(entry, exit_speed)
        distance = (after - before).norm(dim=-1)
        paired = distance < .3 * amplitude
        evidence = ramp(amplitude - speed[:, 1:-width], 5., 11.) * paired
        for offset in range(1, width + 1):
            part = result[:, offset:offset + evidence.shape[1]]
            torch.maximum(part, evidence, out=part)
    return result


def mcp_excursion(raw, ratio):
    """A bounded excursion can develop too gradually for a spike trigger."""
    theta = raw[..., (8, 12, 16), 0].float()
    start, end = run_bounds(ratio > .85)
    ok = (start >= 30) & (end + 30 < theta.shape[1]) & (end - start >= 4)
    for anchor in (start - 30, end + 30):
        anchor = anchor.clamp(0, theta.shape[1]-1)
        delta = theta - theta.gather(1, anchor)
        delta = delta - 360 * (delta / 360).round()
        ok &= (ratio.gather(1, anchor) < .55) & (delta.abs() > 20)
    return ok


def supported_range(raw, cfg, posture, speed):
    """Keep extra sensitivity local to excursions with independent evidence."""
    bounds = _range_tensor(cfg, raw.device)
    classic = range_scores(raw, bounds, cfg._replace(directional_range=False))

    theta = raw[..., 0].float()
    theta = theta - 360 * (theta / 360).round()
    low = bounds[..., 0, 0].float()
    lateral = raw[..., 1:].float().norm(dim=-1)


    distal = (9, 10, 13, 14, 17, 18)
    bend = torch.zeros_like(posture)
    if cfg.sustained_swing_excess_deg is not None:

        radius = bounds[..., 1:, :].abs().amax((-1, -2))
        bend = ramp(lateral - radius.float(), *cfg.hinge_swing_deg) * _constants(raw.device).distal
    bend[..., distal] = ramp(lateral[..., distal], 1.8, 3.8)
    is_side = bend > 0
    candidate = (theta < low) | is_side
    start, end = run_bounds(candidate)
    before, after = start - 30, end + 30
    def flanks(signal):
        l = signal.gather(1, before.clamp(0, signal.shape[1]-1))
        r = signal.gather(1, after.clamp(0, signal.shape[1]-1))
        return torch.minimum(l, r)
    inside = candidate & (before >= 0) & (after < raw.shape[1])


    delta = torch.zeros_like(theta)
    delta[:, 1:] = (theta[:, 1:] - theta[:, :-1]).abs()
    stable = moving_mean(delta, 9) < .15
    reverse = inside & (theta < low) & (flanks(theta) > low + 5) & stable & (end-start >= 20)
    planar = inside & is_side & (flanks(-lateral) > -1.)
    if cfg.sustained_swing_excess_deg is not None:



        span = 16
        rise, fall = torch.zeros_like(lateral), torch.zeros_like(lateral)
        if raw.shape[1] > span:
            change = lateral[:, span:] - lateral[:, :-span]
            flex = theta[:, span:] - theta[:, :-span]
            allowance = .24 * (flex - 360 * (flex / 360).round()).abs() + .65
            rise[:, span:] = (change > allowance).float()
            fall[:, :-span] = (-change > allowance).float()
        side_start, side_end = run_bounds(is_side)
        def edge_cue(signal, index):
            nearby = _apply_time(signal, lambda s: F.max_pool1d(s, 2 * span + 1, 1, span))
            return nearby.gather(1, index.clamp(0, signal.shape[1] - 1)).bool()
        planar &= edge_cue(rise, side_start) & edge_cue(fall, side_end)
    impulse = moving_mean((speed > 14).float(), 5) > 0
    guarded = torch.where(reverse | impulse, posture, torch.minimum(posture, classic))
    return torch.maximum(guarded, bend * planar)


def _run_hold_frac(hold_t: Tensor, a: Tensor, b: Tensor) -> Tensor:
    T = hold_t.shape[1]
    H = hold_t.long().cumsum(1).unsqueeze(-1).expand(*hold_t.shape, a.shape[-1])
    n_hold = gather_time(H, b.clamp(0, T - 1)) - gather_time(H, (a - 1).clamp(0, T - 1))
    return n_hold.double() / (b - a + 1).clamp(min=1)


def finger_change_deg(c: Tensor) -> Tensor:
    const = _constants(c.device)
    d_twist = (c[:, 1:, :, :, 0] - c[:, :-1, :, :, 0]).abs()
    d_swing = (c[:, 1:, :, :, 1:] - c[:, :-1, :, :, 1:]).norm(dim=-1)
    d_joint = torch.where(const.is_2dof, torch.maximum(d_twist, d_swing), d_twist)
    d_finger = finger_max(d_joint, const.frozen_joint_finger)
    return torch.cat((torch.full_like(d_finger[:, :1], float("inf")), d_finger), 1)


def freeze_exact_score(c: Tensor, hold_t: Tensor, allowed_t: Tensor, allowed_f: Tensor,
                       cfg: DetectorConfig) -> Tensor:
    still = (finger_change_deg(c) < cfg.exact_eps_deg) & allowed_t.unsqueeze(-1)
    L, a, b = run_stats(still)
    keep = _run_hold_frac(hold_t, a, b) < cfg.hold_run_frac
    f = ramp(L.float(), *cfg.exact_frames) * still * keep
    return (frame_from_transition(f) * allowed_f.unsqueeze(-1)).float()


def _freeze_masks(freeze_allowed: Optional[Tensor], tail: Tensor) -> tuple[Tensor, Tensor]:
    allowed = torch.ones_like(tail) if freeze_allowed is None else (
        freeze_allowed.unsqueeze(-1).expand_as(tail) if freeze_allowed.dim() == 2 else freeze_allowed)
    allowed_f = allowed & ~tail
    allowed_t = torch.zeros_like(allowed_f)
    allowed_t[:, 1:] = allowed_f[:, 1:] & allowed_f[:, :-1]
    return allowed_t, allowed_f


def near_freeze(coords: Tensor, allowed: Tensor | None, width: int = 0) -> Tensor:
    """Find nearly static fingers when at least two other fingers move in the same window."""
    frames = coords.shape[1]
    if frames < (width or 501):
        return coords.new_zeros((*coords.shape[:3], 5), dtype=torch.float32)
    active = _freeze_masks(allowed, torch.zeros(coords.shape[:3], dtype=torch.bool, device=coords.device))[1]

    joints = [j for j, valid in enumerate(HAS_DOF) if valid]
    theta = coords[..., joints, 0]
    if width:
        batch, _, hands, channels = theta.shape
        values = theta.permute(0, 2, 3, 1).reshape(batch * hands, channels, frames).float()
        span = F.max_pool1d(values, width, stride=1) + F.max_pool1d(-values, width, stride=1)
        span = span.reshape(batch, hands, 5, 3, -1).amax(3)
        moving = (span[:, :, 1:] >= 15).sum(2, keepdim=True) >= 2
        invalid = F.max_pool1d((~active).transpose(1, 2).float(), width, stride=1) > 0
        starts = (span < 1) & moving & ~invalid.unsqueeze(2)

        supported = F.max_pool1d(F.pad(starts.flatten(1, 2).float(), (width - 1, width - 1)),
                                 width, stride=1)
        return supported.reshape(batch, hands, 5, frames).permute(0, 3, 1, 2)
    span = (theta.amax(1) - theta.amin(1)).reshape(len(coords), 2, 5, 3).amax(-1)
    moving = (span[..., 1:] >= 15).sum(-1, keepdim=True) >= 2
    stuck = (span < 1) & moving & (active.sum(1)[..., None] >= 100)
    return (active[..., None] & stuck[:, None]).float()


@torch.no_grad()
def detector_parts(skel: Tensor, cfg: DetectorConfig, freeze_allowed: Optional[Tensor] = None) -> dict[str, Tensor]:
    with torch.autocast(device_type=skel.device.type, enabled=False):
        B, T = skel.shape[:2]
        const = _constants(skel.device)
        finite = torch.isfinite(skel).all(-1)
        invalid = ~(finite.unsqueeze(-2) | ~const.finger_with_wrist).all(-1)
        zero = (skel == 0).all(-1)
        missing = torch.stack([zero[..., nodes].all(-1) for nodes in FINGER_NODES.values()], -1)
        invalid |= missing & (finite & ~zero).any(-1, keepdim=True)


        present = (~missing).all(-1, keepdim=True).any(1, keepdim=True)
        invalid |= missing.all(-1, keepdim=True) & present
        skel = torch.nan_to_num(skel.float(), nan=0.0, posinf=0.0, neginf=0.0)
        raw = joint_coordinates(skel)
        posture = range_scores(raw, _range_tensor(cfg, raw.device), cfg)
        if T < 3:
            zeros = lambda n: torch.zeros(B, T, 2, n, device=skel.device)
            return {"spike": zeros(19), "rough": zeros(19), "bracket": zeros(19),
                    "range": posture, "freeze_exact": zeros(5), "freeze_near": zeros(5), "hand_hold": zeros(5), "invalid": invalid.float(),
                    "hold": torch.zeros(B, T, 2, dtype=torch.bool, device=skel.device)}
        hold_t = torch.zeros(B, T, 2, dtype=torch.bool, device=skel.device)
        hold_t[:, 1:] = (skel[:, 1:] == skel[:, :-1]).all(-1).all(-1)
        c, tail = destale(raw, hold_t)
        allowed_t, allowed_f = _freeze_masks(freeze_allowed, tail)

        s = torch.zeros(c.shape[:-1], dtype=torch.float32, device=c.device)
        s[:, 1:] = (c[:, 1:] - c[:, :-1]).norm(dim=-1).float()
        m = moving_median(s, cfg.speed_median_frames).clamp(max=cfg.speed_cap_deg)

        transitions, active = _freeze_masks(freeze_allowed, torch.zeros_like(hold_t))
        held = run_length_back(hold_t & transitions)
        lengths = held + run_length_back((hold_t & transitions).flip(1)).flip(1) - 1
        hand_hold = frame_from_transition(lengths >= 50) & active
        cf = c.float()

        hold_frames, _, _ = run_stats(hold_t)
        dynamic = torch.where((hold_frames > 3)[..., None, None], c, raw)
        spike, rough, bracket = glitch_scores(cf, s, m, cfg, dynamic)
        if cfg.directional_range:
            spike = torch.maximum(spike, local_rebounds(dynamic.float(), m))
            posture = supported_range(raw, cfg, posture, s)
        if cfg.suppress_invalid_transients:



            nonfinite_finger = ~(finite.unsqueeze(-2) | ~const.finger_with_wrist).all(-1)
            radius = cfg.rough_frames // 2 + 2
            halo = F.max_pool1d(nonfinite_finger.flatten(2).transpose(1, 2).float(), 2 * radius + 1,
                                stride=1, padding=radius).transpose(1, 2).reshape_as(invalid).bool()
            halo = halo[..., [owner for _, _, owner, _ in JOINTS]]
            spike = spike.masked_fill(halo, 0)
            rough = rough.masked_fill(halo, 0)
            bracket = bracket.masked_fill(halo, 0)

        exact = freeze_exact_score(c, hold_t, allowed_t, allowed_f, cfg)
        near = near_freeze(c, freeze_allowed, cfg.near_freeze_window_frames)
        diagnostics = {}
        if cfg.hand_prior is not None:

            peak = torch.maximum(torch.maximum(spike, rough), torch.maximum(bracket, posture))
            suspect = invalid | (exact > .5) | (near > .5) | hand_hold[..., None]
            suspect |= finger_max(peak, const.joint_finger) > .5
            excess, ratio, isolated = hand_evidence(raw, cfg.hand_prior, suspect[..., 2:])
            joints = (8, 12, 16)
            side_candidate = ramp(excess, 4., 12.)
            side_step = torch.zeros_like(excess)
            side_step[:, 1:] = (raw[:, 1:, :, joints, 1:] - raw[:, :-1, :, joints, 1:]).norm(dim=-1)
            transient = torch.maximum(spike[..., joints], rough[..., joints])
            side_cue = ((moving_mean((side_step > 8).float(), 7) > 0) & (transient > .25))
            side_cue |= isolated & (ratio > 1.1)
            side = torch.where(side_cue, side_candidate, side_candidate.clamp_max(.18))


            cue = (peak[..., joints] > .2) | (excess > 3.)
            velocity = torch.zeros_like(ratio)
            velocity[:, 1:] = (raw[:, 1:, :, joints, 0] - raw[:, :-1, :, joints, 0]).abs()
            cue |= moving_mean((velocity > 8).float(), 7) > 0
            cue |= mcp_excursion(raw, ratio)
            eligible = isolated & ~invalid[..., 2:]
            relation = ramp(ratio, .85, 1.15) * eligible
            relation = torch.where(cue, relation, torch.zeros_like(relation))
            posture[..., joints] = torch.maximum(posture[..., joints], torch.maximum(side, relation))
            diagnostics = dict(mcp_swing=side, mcp_swing_candidate=side_candidate,
                               mcp_residual_ratio=ratio, mcp_relation=relation)

        return {
            **diagnostics,
            "spike": spike,
            "rough": rough,
            "bracket": bracket,
            "range": posture,
            "hand_hold": hand_hold[..., None].expand(-1, -1, -1, 5).float(),
            "freeze_near": near,
            "freeze_exact": exact,
            "invalid": invalid.float(),
            "hold": hold_t,
        }


def node_scores(parts: Mapping[str, Tensor]) -> Tensor:
    """Score each absolute pose from evidence on its joint or a same-finger ancestor."""
    local = torch.stack([parts[k] for k in ("spike", "rough", "bracket", "range")]).amax(0)
    whole = torch.stack([parts[k] for k in ("freeze_exact", "freeze_near", "hand_hold", "invalid")]).amax(0)
    chains = [torch.zeros_like(whole[..., :1])]
    for finger in range(len(FINGER_NODES)):
        joints = [i for i, (_, _, owner, _) in enumerate(JOINTS) if owner == finger]
        scores = torch.maximum(local[..., joints].cummax(-1).values, whole[..., finger: finger + 1])
        chains.extend((scores, scores[..., -1:]))
    return torch.cat(chains, -1)


def _run_ids(mask: Tensor) -> Tensor:
    prev = torch.zeros_like(mask)
    prev[:, 1:] = mask[:, :-1]
    return (mask & ~prev).long().cumsum(dim=1) * mask.long()


def hysteresis_mask(prob: Tensor, high: Tensor | float, low: Tensor | float) -> Tensor:
    """分数 > low 的连续段，只保留其中至少有一帧 > high 的段（high 起始、low 延伸）。"""
    candidate = prob > low
    run = _run_ids(candidate)
    seeds = torch.zeros((prob.shape[0], prob.shape[1] + 1, *prob.shape[2:]),
                        dtype=torch.long, device=prob.device)
    seeds.scatter_add_(1, run, (prob > high).long())
    return candidate & (seeds.gather(1, run) > 0)


def close_gaps(mask: Tensor, max_gap: int) -> Tensor:
    """填上两段 True 之间长度 ≤ max_gap 的缺口。窗口首尾的 False 不算缺口。"""
    start, end = run_bounds(~mask)
    gap = ~mask & (end - start < max_gap) & (start > 0) & (end < mask.shape[1] - 1)
    return mask | gap


def drop_short_runs(mask: Tensor, min_len: int) -> Tensor:
    """去掉短于 min_len 帧的段。贴着窗口首尾的段可能被截断，保留。"""
    start, end = run_bounds(mask)
    short = mask & (end - start + 1 < min_len) & (start > 0) & (end < mask.shape[1] - 1)
    return mask & ~short


def detection_runs(prob: Tensor, point: dict, threshold: Tensor | float | None = None) -> Tensor:
    """逐指滞回、合并短缺口、去短段。检测本身不限持续时间。"""
    high = point["threshold"] if threshold is None else threshold
    runs = hysteresis_mask(prob, high, high * point["low_ratio"])
    return drop_short_runs(close_gaps(runs, point["close_gap"]), point["min_len"])


def plan_node_repair(core_nodes: Tensor, maximum: int, context: int, window: int, dilate: int,
                     *, finger_core: Tensor | None = None, boundary_tolerance: int = 0):
    """Qualify each finger run on its core length, then use spare window room for padding."""
    core = node_to_finger(core_nodes) if finger_core is None else finger_core
    start, end = run_bounds(core)
    length = end - start + 1
    excess = (length - maximum).clamp(min=0)


    need_left = (context - start).clamp(min=0)
    need_right = (end + context + 1 - core.shape[1]).clamp(min=0)
    left_trim = torch.minimum(torch.maximum(excess // 2, need_left),
                              (excess - need_right).clamp(min=0))
    trimmed_start = start + left_trim
    trimmed_end = end - excess + left_trim
    eligible = ((length <= maximum + boundary_tolerance) & (trimmed_start >= context)
                & (trimmed_end + context < core.shape[1]))
    idx = torch.arange(core.shape[1], device=core.device).view(1, -1, 1, 1)
    keep = core & eligible & (idx >= trimmed_start) & (idx <= trimmed_end)
    accepted = keep
    blocked = core & ~accepted
    valid = expand_finger_mask(accepted)
    active = valid
    if dilate:
        room = (window - 2 * context - (end - start + 1)) // 2
        room = torch.minimum(room, start - context)
        room = torch.minimum(room, core.shape[1] - 1 - end - context)
        for delta in range(1, dilate + 1):
            pad = valid & expand_finger_mask(room >= delta)
            active = active | pad.roll(delta, dims=1) | pad.roll(-delta, dims=1)
    return active & ~expand_finger_mask(blocked), core, blocked


def plan_detection_repair(score: Tensor, point: dict, maximum: int, context: int, window: int,
                          threshold: Tensor | float | None = None, boundary_tolerance: int = 0,
                          protect_gaps: bool = False):
    score = score.float()
    finger_score = (score if score.shape[-1] == 5 else
                    torch.stack([score[..., chain].amax(-1) for chain in FINGER_NODES.values()], dim=-1))
    finger_core = detection_runs(finger_score, point, threshold)
    nodes = expand_finger_mask(finger_core)
    # 相邻故障段扩张后仍至少间隔一帧。
    padding = min(point["dilate"], point["close_gap"] // 2)
    active, core, blocked = plan_node_repair(nodes, maximum, context, window, padding,
                                           finger_core=finger_core, boundary_tolerance=boundary_tolerance)
    if protect_gaps:


        high = point["threshold"] if threshold is None else threshold
        support = hysteresis_mask(finger_score, high, high * point["low_ratio"])
        gap = core & ~support & (finger_score < .1)
        active = active & ~expand_finger_mask(gap)
        core, blocked = core & ~gap, blocked & ~gap
    return active, core, blocked


def node_to_finger(node_mask: Tensor) -> Tensor:
    """(...,2,25) bool → (...,2,5)：该指任一节点为 True 即为 True。"""
    matrix = torch.as_tensor(FINGER_NODE_MATRIX, dtype=torch.bool, device=node_mask.device)
    return (node_mask.bool().unsqueeze(-2) & matrix).any(dim=-1)


PARENTS = [0, *(i for chain in FINGER_NODES.values() for i in [0, *chain[:-1]])]


def qualify_plan(x, write, blocked):
    """Promote unsupported writes to U before comparing systems. Wrist is read-only."""
    blocked = blocked | (~torch.isfinite(x).all(-1) & ~write)
    hidden = write | blocked
    xyz = x[..., :3].masked_fill(hidden[..., None], 0)
    lengths = (xyz - xyz[..., PARENTS, :]).norm(dim=-1)
    ok = ~hidden & ~hidden[..., PARENTS] & (lengths > 1e-7) & torch.isfinite(lengths)
    unsupported = whole_finger_mask(~ok.any(1, keepdim=True))
    reject = write & (unsupported | blocked[..., :1] | whole_finger_mask(blocked))
    return write & ~reject, blocked | reject
