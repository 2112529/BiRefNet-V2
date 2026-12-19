"""Causal single-target memories. No state is shared between clips or stored on modules."""
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


def resize(x, size):
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


def zero_last(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


@dataclass
class ObjectState:
    anchor: torch.Tensor
    recent: torch.Tensor
    negative: torch.Tensor
    misses: torch.Tensor


def pool_tokens(keys, mask, slots):
    """Pool within the mask bounding box. Empty cells give zero (invalid) tokens."""
    b, c, h, w = keys.shape
    if not slots:
        return keys.new_empty(b, 0, c)
    if slots == 1:
        weights = mask.flatten(2)
    else:
        valid = mask > 0
        y = torch.arange(h, device=keys.device).view(1, 1, h, 1)
        x = torch.arange(w, device=keys.device).view(1, 1, 1, w)

        def bins(coords, length, count):
            lo = torch.where(valid, coords, length).amin((2, 3), keepdim=True)
            hi = torch.where(valid, coords, -1).amax((2, 3), keepdim=True)
            return ((coords - lo) * count) // (hi - lo + 1).clamp_min(1)

        rows = 2 if slots == 4 else 1
        cols = slots // rows
        index = bins(y, h, rows) * cols + bins(x, w, cols)
        group = torch.arange(slots, device=keys.device).view(1, slots, 1, 1)
        weights = (mask * (index == group)).flatten(2)
    # Keep normalization safe even for an absent object in a mixed precision batch.
    values = weights.to(keys.dtype) @ keys.flatten(2).transpose(1, 2)
    return F.normalize(values.float(), dim=-1, eps=1e-6).to(keys.dtype)


class ObjectMemory(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.project = nn.Conv2d(384, cfg.dim, 1)
        self.condition = nn.Sequential(nn.Conv2d(5, 32, 3, padding=1), nn.SiLU(),
                                       zero_last(nn.Conv2d(32, 768, 1)))
        self.visibility = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.constant_(self.visibility[-1].bias, 2.)

    def initialize(self, keys, mask, negative):
        size = keys.shape[-2:]
        pos = F.adaptive_avg_pool2d(mask.float(), size)
        neg = torch.zeros_like(pos) if negative is None else F.adaptive_avg_pool2d(negative.float(), size)
        return ObjectState(pool_tokens(keys, pos, 4),
                           keys.new_zeros(keys.size(0), self.cfg.recent_slots, self.cfg.dim),
                           pool_tokens(keys, neg * (pos == 0), self.cfg.negative_slots),
                           keys.new_zeros(keys.size(0), 1))

    @staticmethod
    def match(keys, bank):
        if not bank.size(1):
            return keys[:, :1] * 0
        valid = bank.abs().sum(-1, keepdim=True) > 0
        score = (bank @ keys.flatten(2)).masked_fill(~valid, -2).amax(1, keepdim=True)
        score = torch.where(valid.any(1, keepdim=True), score, 0.)
        return score.view_as(keys[:, :1])

    def forward(self, feature, state, prior, reference, negative):
        keys = F.normalize(self.project(feature).float(), dim=1, eps=1e-6).to(feature.dtype)
        if reference is not None:
            state = self.initialize(keys, reference, negative)
            prior = reference
        if state is None:  # automatic selection, seed from this frame after decoding
            return keys, None, None, None, None
        anchor, recent, neg = [self.match(keys, bank) for bank in (state.anchor, state.recent, state.negative)]
        margin = torch.maximum(anchor, recent) - neg
        spatial = F.adaptive_avg_pool2d(prior.float(), keys.shape[-2:]).to(keys.dtype)
        evidence = torch.cat((anchor, recent, neg), dim=1)
        stats = torch.cat((evidence.amax((2, 3)), evidence.mean((2, 3))), dim=1)
        visible = self.visibility(stats)
        condition = self.condition(torch.cat((evidence, margin, spatial), dim=1))
        has_anchor = state.anchor.abs().sum((1, 2)) > 0
        return keys, state, condition * has_anchor[:, None, None, None], visible, (anchor, margin)

    def update(self, keys, state, mask, visible, scores, index):
        if state is None:
            return self.initialize(keys, (mask > .5).float(), None), None
        cfg = self.cfg
        seen = visible.sigmoid() >= cfg.min_visibility
        misses = torch.where(seen, 0., state.misses + 1)
        anchor, recent = state.anchor, state.recent
        write = torch.zeros_like(seen)
        if cfg.write_interval and index > 0 and index % cfg.write_interval == 0:
            pos = F.adaptive_avg_pool2d(mask.float(), keys.shape[-2:])
            core = pos * (pos > .7)
            weight = core / core.sum((2, 3), keepdim=True).clamp_min(1e-6)
            write = core.sum((2, 3)) > 0
            if cfg.adaptive_write:
                sim, margin = [(s.float() * weight).sum((2, 3)) for s in scores]
                write = write & seen & (sim >= cfg.min_similarity) & (margin >= cfg.min_margin)
            # A clip may start empty. Only fill missing anchors on candidate frames.
            missing = anchor.abs().sum((1, 2)) == 0
            anchor = torch.where(missing[:, None, None], pool_tokens(keys, core, 4), anchor)
            write = write & ~missing[:, None] & (cfg.recent_slots > 0)
            if cfg.recent_slots:
                new = torch.cat((pool_tokens(keys, core, 1), recent[:, :-1]), dim=1)
                recent = torch.where(write[..., None], new, recent)
        return ObjectState(anchor, recent, state.negative, misses), write


class TemporalMemory(nn.Module):
    """A compressed previous frame, a learned change map, and bounded local retrieval."""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        c = cfg.dim
        self.compress = nn.Conv2d(96, c, 1)
        self.motion = nn.Sequential(nn.Conv2d(c * 2 + 1, c, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(c, 2, 1))
        self.change = nn.Sequential(nn.Conv2d(c * 3 + 1, c, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(c, 2, 1))
        self.inject = zero_last(nn.Conv2d(c, 96, 1))
        self.register_buffer('offsets', torch.cartesian_prod(torch.arange(-1, 2), torch.arange(-1, 2)),
                             persistent=False)

    def retrieve(self, now, old, aligned, change, coords):
        # Gather only K queries and their 3x3 neighborhoods around coarse matches.
        # K is fixed by configuration, without a data-dependent CPU/GPU barrier.
        b, c, h, w = now.shape
        k = int(h * w * self.cfg.sparse_fraction)
        if k == 0:
            return aligned
        selected = change.flatten(1).topk(k, sorted=False).indices
        ids = selected[:, None].expand(-1, c, -1)
        centers = coords.flatten(2).gather(2, selected[:, None].expand(-1, 2, -1)).transpose(1, 2).round().long()
        xy = centers[:, :, None] + self.offsets
        x, y = xy.unbind(-1)
        local = y.clamp(0, h - 1) * w + x.clamp(0, w - 1)
        values = old.flatten(2).gather(2, local.flatten(1)[:, None].expand(-1, c, -1))
        values = values.view(b, c, k, 9)
        query = now.flatten(2).gather(2, ids)
        score = -(values.float() - query[..., None].float()).square().mean(1)
        match = (values * score.softmax(-1)[:, None].to(values.dtype)).sum(-1)
        # Keep a differentiable path to the offset predictor at selected sites.
        refined = .5 * (match + aligned.flatten(2).gather(2, ids))
        return aligned.flatten(2).scatter(2, ids, refined.to(aligned.dtype)).view_as(now)

    def forward(self, shallow, previous, prior):
        now = self.compress(shallow)
        if previous is None:
            return shallow, now, None
        b, _, h, w = now.shape

        def pool(x):
            return F.avg_pool2d(x, 2)

        low = torch.cat((pool(now), pool(previous), pool(prior.to(now.dtype))), 1)
        y, x = torch.meshgrid(torch.arange(h, device=now.device), torch.arange(w, device=now.device),
                              indexing='ij')
        coords = torch.stack((x, y))[None].float().expand(b, -1, -1, -1)
        if self.cfg.motion_alignment:
            coords = coords + resize(self.motion(low).float().tanh(), (h, w)) * self.cfg.max_displacement
        grid = torch.stack(((coords[:, 0] + .5) * (2 / w) - 1, (coords[:, 1] + .5) * (2 / h) - 1), 1)
        aligned = F.grid_sample(previous.float(), grid.permute(0, 2, 3, 1),
                                align_corners=False).to(now.dtype)
        valid = (coords[:, :1] >= 0) & (coords[:, :1] <= w - 1) & (coords[:, 1:] >= 0) & (coords[:, 1:] <= h - 1)
        logits = self.change(torch.cat((low, pool(aligned - now)), 1))
        change, trust = resize(logits, (h, w)).sigmoid().chunk(2, dim=1)
        aligned = self.retrieve(now, previous, aligned, change, coords)
        if self.cfg.adaptive_fusion:
            memory = previous + change * (aligned - previous)
        else:
            memory, trust = aligned, .5
        delta = valid * trust * (memory - now)
        return shallow + valid * self.inject(delta), (now + delta).to(now.dtype), logits[:, :1]
