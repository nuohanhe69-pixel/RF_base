"""Scene-local, time-aligned FF supervision. Positive logits mean free space."""
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor
import torch.nn.functional as F


@dataclass(frozen=True)
class FFConfig:
    ff_mask_kernel_size: int = 9
    ff_current_weight: float = 8.0
    ff_future_weight: float = 8.0
    ff_occupied_weight: float = 1.0
    ff_weight_future_only: bool = True


class FFLoss(NamedTuple):
    current: Tensor
    future: Tensor
    region: Tensor
    mask: Tensor


def future_region(candidates: Tensor, kernel_size: int = 9) -> Tensor:
    """Rasterize the union of rear-axle neighborhoods independently for every (B, k)."""
    if candidates.ndim != 4 or candidates.shape[1:] != (1024, 8, 3):
        raise ValueError(f"Expected [B,1024,8,3] candidates, got {candidates.shape}")
    if isinstance(kernel_size, bool) or not isinstance(kernel_size, int) or kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("FF kernel must be a positive odd integer")
    xy = candidates.detach()[..., :2].float().transpose(1, 2)
    # Reject NaN/Inf and out-of-range coordinates before float-to-int64 conversion.
    in_bounds = (
        torch.isfinite(xy).all(-1)
        & (xy[..., 0] >= 0) & (xy[..., 0] < 32)
        & (xy[..., 1] >= -32) & (xy[..., 1] < 32)
    )
    # Apply the y offset *after* flooring, including for tiny negative coordinates.
    row, col = torch.floor(xy.masked_fill(~in_bounds.unsqueeze(-1), 0.0) * 4).long().unbind(-1)
    col = col + 128
    inside = in_bounds & (row >= 0) & (row < 128) & (col >= 0) & (col < 256)
    # Discard the sentinel column. Repeated indices cast a single vote.
    flat = (row * 256 + col).masked_fill(~inside, 128 * 256)
    points = torch.zeros((*flat.shape[:2], 128 * 256 + 1), device=xy.device, dtype=torch.bool)
    points.scatter_(2, flat, True)
    points = points[..., :-1].reshape(-1, 8, 128, 256)
    if kernel_size == 1:
        return points
    return F.max_pool2d(points.float(), kernel_size, stride=1, padding=kernel_size // 2).bool()


def masked_ff_bce(logits: Tensor, state: Tensor, candidates: Tensor, cfg: FFConfig = FFConfig()) -> FFLoss:
    """Batch-wide valid-cell mean per slot, then a mean over nonempty future slots."""
    if logits.ndim != 4 or logits.shape[1:] != (9, 128, 256) or logits.shape != state.shape:
        raise ValueError("Expected aligned FF logits and states [B,9,128,256]")
    if state.dtype != torch.int8 or candidates.shape[0] != logits.shape[0]:
        raise ValueError("FF requires int8 states and one candidate bank per scene")
    region = future_region(candidates, cfg.ff_mask_kernel_size)
    mask = (state == -1) | (state == 1)
    mask[:, 1:] &= region
    bce = F.binary_cross_entropy_with_logits(logits.float(), (state == -1).float(), reduction="none")
    dims = (0, 2, 3)
    if cfg.ff_occupied_weight == 1.0:
        denom = mask.sum(dims)
    else:
        if not 0 < cfg.ff_occupied_weight < float("inf"):
            raise ValueError("Occupied weight must be positive and finite")
        # pos_weight would upweight FREE. V1-C only changes future occupied cells.
        weight = torch.where(state == 1, cfg.ff_occupied_weight, 1.0)
        if cfg.ff_weight_future_only:
            weight[:, 0] = 1.0
        bce = bce * weight
        denom = weight.masked_fill(~mask, 0).sum(dims)
    slot_loss = bce.masked_fill(~mask, 0).sum(dims) / denom.masked_fill(denom == 0, 1)
    future = slot_loss[1:].sum() / (denom[1:] > 0).sum().clamp_min(1)
    return FFLoss(slot_loss[0], future, region, mask)
