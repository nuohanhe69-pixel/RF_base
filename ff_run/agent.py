"""Thin RFWorldAgent adapter. Import after the train/eval entrypoint sets up navsim."""
from copy import copy

import torch
from torch import nn

from navsim.agents.RFWorld.RFWorld_agent import RFWorldAgent
from navsim.agents.RFWorld.RFWorld_loss import compute_RFWorld_loss

from .loss import FFConfig, masked_ff_bce


def replace_projection(model):
    """Preserve the upstream initialization order and the RNG used by DataLoader."""
    head = model.bev_semantic_head
    old = head[2]
    if old.weight.device.type != "cpu" or tuple(old.weight.shape) != (8, 64, 1, 1):
        raise ValueError("Expected original CPU 64->8 projection before loading weights/optimizer")
    with torch.random.fork_rng(devices=[]):
        head[2] = nn.Conv2d(64, 1, kernel_size=1)


def stack_ff_logits(predictions):
    indices = predictions["future_supervision_indices"]
    if not torch.equal(indices, torch.arange(8, device=indices.device)):
        raise ValueError("FF needs ordered future slots 0..7")
    current = predictions["bev_semantic_map"]
    future = predictions["pred_future_maps_seq"]
    if current.shape[1:] != (1, 128, 256) or future.shape[1:] != (8, 1, 128, 256):
        raise ValueError("Expected one current and eight future single-channel FF maps")
    return torch.cat((current, future.squeeze(2)), dim=1)


class FFAgent(RFWorldAgent):
    def __init__(self, *, config, ff_config=FFConfig(), resume_from_checkpoint=False, **kwargs):
        if resume_from_checkpoint or not config.use_map_loss:
            raise ValueError("Build the full decoder first, then use initialize_checked to load weights")
        super().__init__(config=config, resume_from_checkpoint=False, **kwargs)
        replace_projection(self.RFWorld_model)
        self.ff_config = ff_config
        self.task_config = copy(config)
        self.task_config.use_map_loss = False
        self.ff_metrics = None  # validation callback owns non-persistent counts

    def compute_loss(self, features, targets, predictions):
        forbidden = {"bev_semantic_map", "future_semantic_maps_seq", "fut_valid_mask",
                     "future_valid_ratios_seq", "future_valid_masks_seq"}
        if forbidden.intersection(targets):
            raise ValueError("Semantic labels are forbidden in FF training")
        # The original five planning losses still receive the differentiable candidates.
        losses = compute_RFWorld_loss(targets, predictions, self.task_config)
        logits = stack_ff_logits(predictions)
        result = masked_ff_bce(logits, targets["ff_state"],
                               predictions["candidate_trajectories"], self.ff_config)
        losses["ff_loss"] = self.ff_config.ff_current_weight * result.current
        losses["fut_ff_loss"] = self.ff_config.ff_future_weight * result.future
        if not self.training and self.ff_metrics is not None:
            self.ff_metrics.update(logits, targets, result)
        return losses


def build_ff_agent(**kwargs):
    """One construction path for training, checkpoint verification and navtest."""
    return FFAgent(**kwargs)
