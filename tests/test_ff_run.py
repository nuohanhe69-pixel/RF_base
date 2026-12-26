"""Exercise dispatch and validation guards without needing an installed simulator."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pytorch_lightning as pl  # Keep shared Lightning class identities outside the mock context.
import torch

_unused = ("navsim.agents.abstract_agent", "navsim.agents.RFWorld.RFWorld_agent",
           "navsim.agents.RFWorld.configs.default", "navsim.agents.RFWorld.RFWorld_loss",
           "navsim.common.dataclasses")
with patch.dict(sys.modules, {name: MagicMock() for name in _unused}), patch.dict(os.environ), \
        patch.object(sys, "path", sys.path.copy()):
    from ff_run import train


class TestFFRun(unittest.TestCase):
    def test_guard_keys(self):
        losses = dict.fromkeys(train.ACTIVE_LOSS_KEYS, torch.tensor(.1))
        train.base.check_validation_losses(losses, 0, 0, train.ACTIVE_LOSS_KEYS)
        with self.assertRaisesRegex(RuntimeError, "map_loss"):
            train.base.check_validation_losses(losses, 0, 0)
        for bad in (None, float("inf"), float("nan")):
            losses["fut_ff_loss"] = bad
            with self.assertRaisesRegex(RuntimeError, "fut_ff_loss"):
                train.base.check_validation_losses(losses, 0, 0, train.ACTIVE_LOSS_KEYS)

    def test_smoke_same_features_no_semantic_targets(self):
        args = (2, np.zeros((1024, 8, 3), np.float32))
        rng = torch.get_rng_state()
        features, target = train.SyntheticFFDataset(*args)[0]
        base, old = train.base.SyntheticOriginalRFWorldDataset(*args)[0]
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(set(target), {"ff_state", "ff_readable_mask", "agent_states",
                                       "agent_labels", "trajectory", "sim_reward"})
        for key in base:
            self.assertTrue(torch.equal(features[key], base[key]))
        for key in old.keys() & target.keys():
            self.assertTrue(torch.equal(target[key], old[key]))
        self.assertFalse(target["ff_readable_mask"][1])
        self.assertFalse(target["ff_state"][1].any())
        self.assertTrue(target["ff_state"][2].any())

    def test_run_isolation_and_dispatch(self):
        with self.assertRaises(ValueError):
            train.parse_args(["--output-dir", str(train.base.DEFAULT_OUTPUT_DIR), "--smoke-test"])
        with tempfile.TemporaryDirectory() as work, patch.dict(os.environ, {"RFW_ROOT": work}):
            with self.assertRaisesRegex(ValueError, "navtest_cache"):
                train.parse_args(["--output-dir", str(Path(work) / "navtest_cache" / "ff"), "--smoke-test"])
        with tempfile.TemporaryDirectory() as tmp, patch.object(train.base, "run_training") as run:
            train.main(["--output-dir", tmp, "--smoke-test"])
            cfg = run.call_args.kwargs
            self.assertEqual(cfg["experiment"]["supervision"]["ff_mask_kernel_size"], 9)
            self.assertIs(cfg["agent_factory"], train.build_ff_agent)
            callback, = cfg["extra_callbacks"]
            self.assertIsInstance(callback, pl.Callback)
            module = SimpleNamespace(agent=SimpleNamespace(
                RFWorld_model=SimpleNamespace(trajectory_anchors=torch.zeros(1024, 8, 3)),
                ff_config=train.FFConfig()))
            trainer = SimpleNamespace(global_step=3, current_epoch=1)
            callback.on_validation_epoch_start(trainer, module)
            callback.on_validation_epoch_end(trainer, module)
            self.assertIsNone(module.agent.ff_metrics)
            data = json.loads((Path(tmp) / "occupancy_by_horizon.jsonl").read_text())
            self.assertEqual(len(data["horizons"]), 8)
            self.assertEqual(data["global_step"], 3)
