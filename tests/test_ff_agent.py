import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn


class ToyAgent(nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config
        self.RFWorld_model = nn.Module()
        self.RFWorld_model.bev_semantic_head = nn.Sequential(
            nn.Conv2d(64, 64, 3), nn.ReLU(), nn.Conv2d(64, 8, 1))
        self.RFWorld_model.offset_head = nn.Linear(8, 3)


def toy_loss(targets, predictions, config):
    assert not config.use_map_loss
    return {"score": predictions["candidate_trajectories"][..., 0].mean()}


with patch.dict(sys.modules, {
    "navsim.agents.RFWorld.RFWorld_agent": SimpleNamespace(RFWorldAgent=ToyAgent),
    "navsim.agents.RFWorld.RFWorld_loss": SimpleNamespace(compute_RFWorld_loss=toy_loss),
}):
    from ff_run.agent import build_ff_agent, stack_ff_logits


class TestFFAgent(unittest.TestCase):
    def setUp(self):
        self.cfg = SimpleNamespace(use_map_loss=True)
        self.c = torch.zeros(1, 1024, 8, 3, requires_grad=True)
        self.y = torch.ones(1, 9, 128, 256, dtype=torch.int8)
        self.z = torch.zeros(1, 9, 128, 256, requires_grad=True)
        self.pred = dict(candidate_trajectories=self.c, bev_semantic_map=self.z[:, :1],
                         pred_future_maps_seq=self.z[:, 1:, None], future_supervision_indices=torch.arange(8))

    def test_preserve_rng_and_only_replace_last(self):
        torch.manual_seed(1)
        base = ToyAgent(self.cfg)
        state = torch.get_rng_state()
        torch.manual_seed(1)
        ff = build_ff_agent(config=self.cfg)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        self.assertTrue(self.cfg.use_map_loss)
        self.assertFalse(ff.task_config.use_map_loss)
        changed = {k for k, v in ff.state_dict().items() if not torch.equal(v, base.state_dict()[k])}
        self.assertEqual(changed, {"RFWorld_model.bev_semantic_head.2." + key for key in ("weight", "bias")})
        with self.assertRaises(RuntimeError):
            base.load_state_dict(ff.state_dict())

    def test_combine_and_isolate(self):
        ff = build_ff_agent(config=self.cfg)
        losses = ff.compute_loss({}, {"ff_state": self.y}, self.pred)
        self.assertEqual(set(losses), {"ff_loss", "fut_ff_loss", "score"})
        self.assertTrue(torch.allclose(losses["ff_loss"], 8 * torch.log(torch.tensor(2.))))
        (losses["ff_loss"] + losses["fut_ff_loss"]).backward()
        self.assertIsNone(self.c.grad)
        self.assertGreater(self.z.grad.abs().sum(), 0)
        losses["score"].backward()
        self.assertGreater(self.c.grad.abs().sum(), 0)
        with self.assertRaisesRegex(ValueError, "Semantic"):
            ff.compute_loss({}, {"bev_semantic_map": self.y}, self.pred)

    def test_slot_order(self):
        self.z.detach().copy_(torch.arange(9).reshape(1, 9, 1, 1))
        self.assertTrue(torch.equal(stack_ff_logits(self.pred), self.z))
        self.pred["future_supervision_indices"] = torch.arange(8).flip(0)
        with self.assertRaisesRegex(ValueError, "ordered"):
            stack_ff_logits(self.pred)
