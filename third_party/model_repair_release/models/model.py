from math import gcd

import torch
from torch import Tensor, nn

from .geometry import FINGER_NODES, motion_prior_tokens, project_bones, renorm_token, skel_to_token


_NODE_DIM = 9
_N_HANDS = 2


class CrossFingerContext(nn.Module):
    """Same-frame attention among wrist and finger tokens, separately for each hand."""

    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        width = min(64, d_model)
        groups = [[0], *FINGER_NODES.values()]
        size = max(map(len, groups))
        indices = torch.tensor([nodes + [0] * (size - len(nodes)) for nodes in groups])
        valid = torch.arange(size)[None, :] < torch.tensor([len(n) for n in groups])[:, None]
        self.register_buffer("indices", indices, persistent=False)
        self.register_buffer("valid", valid, persistent=False)
        self.project = nn.Linear(size * _NODE_DIM, width)
        self.identity = nn.Parameter(torch.zeros(len(groups), width))
        nn.init.trunc_normal_(self.identity, std=0.02)
        self.attention = nn.MultiheadAttention(width, gcd(width, 4), dropout=dropout,
                                              batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(_N_HANDS * len(groups) * width, d_model)


        self.ulnar = nn.Sequential(nn.Linear(2 * size * _NODE_DIM + 3, width),
                                   nn.GELU(), nn.Linear(width, d_model // 2))
        self.ulnar_out = nn.Linear(2 * (d_model // 2), d_model, bias=False)

    def forward(self, baseline: Tensor, unreliable: Tensor) -> Tensor:
        batch, time, hands = baseline.shape[:3]
        groups = self.indices.shape[0]
        reliable = self.valid & ~unreliable[..., self.indices]
        group_values = baseline[..., self.indices, :].masked_fill(~reliable[..., None], 0)
        tokens = self.project(group_values.flatten(-2))
        tokens = (tokens + self.identity.to(tokens.dtype)).reshape(batch * time * hands, groups, -1)
        blocked = ~reliable.any(dim=-1).reshape(-1, groups)
        # 腕观测不可用时，以组嵌入作为注意力的保底键。
        wrist_blocked = blocked[:, :1]
        wrists = torch.where(wrist_blocked[..., None], self.identity[0].to(tokens.dtype),
                             tokens[:, :1])
        tokens = torch.cat((wrists, tokens[:, 1:]), dim=1)
        blocked = torch.cat((torch.zeros_like(wrist_blocked), blocked[:, 1:]), dim=1)
        # 每个手帧独立计算，分批避开 CUDA 注意力的批维上限。
        contexts = [
            self.attention(part, part, part, key_padding_mask=mask, need_weights=False)[0]
            for part, mask in zip(tokens.split(65535), blocked.split(65535))
        ]
        context = contexts[0] if len(contexts) == 1 else torch.cat(contexts, dim=0)
        hand = self.output(self.norm(tokens + context).reshape(batch, time, -1))
        triplet = baseline[..., 10:25, :].unflatten(-2, (3, 5))
        pairs = (triplet[..., 1:, :, :] - triplet[..., :-1, :, :]).flatten(-3)
        missing = unreliable[..., 10:25].unflatten(-1, (3, 5)).any(-1)
        features = torch.cat((pairs, missing.to(pairs.dtype)), -1)
        return hand + self.ulnar_out(self.ulnar(features).flatten(-2))


def masked_base(x, write, blocked):
    """Never pass a hidden observation to interpolation, the encoder or bone fallback."""
    missing = write | blocked
    clean_input = x.float().masked_fill(missing[..., None], 0)
    token = skel_to_token(clean_input)

    return motion_prior_tokens(token, missing, max_frames=30)


class MaskedRepair(nn.Module):
    def __init__(self, width, heads, layers, max_frames):
        super().__init__()
        self.register_buffer('scale', torch.tensor([0.1] * 3 + [1.] * 6))
        self.input_proj = nn.Linear(600, width)
        self.position = nn.Parameter(torch.empty(1, max_frames, width))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.spatial = CrossFingerContext(width, dropout=0.1)
        layer = nn.TransformerEncoderLayer(width, heads, width * 4,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width),
                                             enable_nested_tensor=False)
        self.head = nn.Linear(width, 450)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, skeleton, write, blocked):
        hidden = write | blocked
        with torch.autocast(skeleton.device.type, enabled=False):
            observed = skel_to_token(skeleton.float().masked_fill(hidden[..., None], 0))
            base = masked_base(skeleton, write, blocked)
            pose = torch.where(hidden[..., None], base, observed) / self.scale
            features = torch.cat((pose.flatten(2), write.flatten(2).float(),
                                  blocked.flatten(2).float(), hidden.flatten(2).float()), -1)
        embedding = self.input_proj(features) + self.position[:, :skeleton.shape[1]]
        encoded = self.encoder(embedding + self.spatial(pose, hidden))
        with torch.autocast(skeleton.device.type, enabled=False):
            residual = self.head(encoded.float()).reshape_as(base) * self.scale
            return project_bones(renorm_token(base + residual), base, write, blocked)
