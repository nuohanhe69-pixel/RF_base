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

from ff_run.loss import masked_ff_bce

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
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"SAFETY_SCRIPT": ""}), \
                patch.object(train.base, "run_training") as run, \
                patch.object(train, "run_host_safety_guard", return_value={"c_free_gib": None}) as guard:
            train.main(["--output-dir", tmp, "--smoke-test"])
            guard.assert_called_once_with(train.DEFAULT_SAFETY_SCRIPT.resolve())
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

    def test_host_safety_guard_blocks_training_and_env_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_script = Path(tmp) / "fail_guard.sh"
            bad_script.write_text("#!/usr/bin/env bash\necho low disk >&2\nexit 2\n", encoding="utf-8")
            bad_script.chmod(0o755)
            out_dir = Path(tmp) / "run_out"
            with patch.dict(os.environ, {"SAFETY_SCRIPT": str(bad_script)}):
                parsed = train.parse_args(["--output-dir", str(out_dir), "--smoke-test"])
                self.assertEqual(parsed.safety_script, bad_script.resolve())
            with patch.object(train.base, "run_training") as run, \
                    patch.object(train, "open_ff_package") as open_pkg:
                with self.assertRaisesRegex(RuntimeError, "Safety guard triggered"):
                    train.main(["--output-dir", str(out_dir), "--smoke-test",
                                "--safety-script", str(bad_script)])
                with self.assertRaisesRegex(FileNotFoundError, "Host safety guard script not found"):
                    train.main(["--output-dir", str(out_dir), "--smoke-test",
                                "--safety-script", str(Path(tmp) / "missing_guard.sh")])
                open_pkg.assert_not_called()
                run.assert_not_called()

    def test_ff_validation_sanity_checking_and_mkdir_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            nested = Path(tmp) / "deep" / "run_dir"
            cb = train.FFValidation(nested)
            anchors = torch.zeros(1024, 8, 3)
            anchors[..., 0] = 4.0

            # Unit-level sanity_checking guard: skips init, clears stale metrics, creates no files.
            module = SimpleNamespace(agent=SimpleNamespace(
                RFWorld_model=SimpleNamespace(trajectory_anchors=anchors),
                ff_config=train.FFConfig(),
                ff_metrics="stale",
            ))
            sanity_trainer = SimpleNamespace(global_step=0, current_epoch=0, sanity_checking=True)
            cb.on_validation_epoch_start(sanity_trainer, module)
            self.assertIsNone(module.agent.ff_metrics)
            module.agent.ff_metrics = "stale"
            cb.on_validation_epoch_end(sanity_trainer, module)
            self.assertIsNone(module.agent.ff_metrics)
            self.assertFalse(nested.exists())

            # Uninitialized non-sanity end raises loudly instead of silently dropping metrics,
            # even if the agent does not yet define an ff_metrics attribute.
            bare_module = SimpleNamespace(agent=SimpleNamespace())
            cb.on_validation_epoch_end(sanity_trainer, bare_module)
            self.assertIsNone(bare_module.agent.ff_metrics)
            with self.assertRaisesRegex(RuntimeError, "not initialized"):
                cb.on_validation_epoch_end(
                    SimpleNamespace(global_step=1, current_epoch=0, sanity_checking=False),
                    SimpleNamespace(agent=SimpleNamespace()),
                )

            # Real Lightning Trainer with num_sanity_val_steps=2 and non-existent output dir.
            class TinyFFModule(pl.LightningModule):
                def __init__(self, fail_val=False):
                    super().__init__()
                    self.layer = torch.nn.Linear(1, 1)
                    self.agent = SimpleNamespace(
                        RFWorld_model=SimpleNamespace(trajectory_anchors=anchors),
                        ff_config=train.FFConfig(),
                        ff_metrics=None,
                    )
                    self.val_calls = 0
                    self.fail_val = fail_val

                def training_step(self, batch, batch_idx):
                    return self.layer(batch).square().mean()

                def validation_step(self, batch, batch_idx):
                    self.val_calls += 1
                    if self.fail_val:
                        raise ValueError("boom in val")
                    if self.agent.ff_metrics is not None:
                        state = torch.zeros(1, 9, 128, 256, dtype=torch.int8)
                        state[0, 1:, 16, 128] = 1
                        logits = torch.full((1, 9, 128, 256), -5.0)
                        cand = anchors[None]
                        with torch.no_grad():
                            out = masked_ff_bce(logits, state, cand)
                            self.agent.ff_metrics.update(
                                logits,
                                {"ff_state": state, "ff_readable_mask": torch.ones(1, 9, dtype=torch.bool)},
                                out,
                            )
                    return self.layer(batch).mean()

                def configure_optimizers(self):
                    return torch.optim.SGD(self.parameters(), lr=0.01)

            loader = torch.utils.data.DataLoader(torch.ones(2, 1), batch_size=1)
            lit = TinyFFModule()
            trainer = pl.Trainer(
                accelerator="cpu", devices=1, max_epochs=1, num_sanity_val_steps=2,
                logger=False, enable_progress_bar=False, enable_model_summary=False,
                enable_checkpointing=False, callbacks=[cb], default_root_dir=tmp,
            )
            trainer.fit(lit, loader, loader)
            self.assertEqual(lit.val_calls, 4)  # 2 sanity + 2 real validation steps
            lines = (nested / "occupancy_by_horizon.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            record = json.loads(lines[0])
            self.assertEqual(record["epoch"], 0)
            self.assertEqual(record["global_step"], 2)
            self.assertEqual(record["horizons"][0]["samples"], 2)
            self.assertEqual(record["horizons"][0]["fixed"]["occupied"], 2)

            # Exception mid-validation clears ff_metrics so accumulators do not leak.
            failing = TinyFFModule(fail_val=True)
            fail_dir = Path(tmp) / "fail_dir"
            fail_trainer = pl.Trainer(
                accelerator="cpu", devices=1, max_epochs=1, num_sanity_val_steps=0,
                logger=False, enable_progress_bar=False, enable_model_summary=False,
                enable_checkpointing=False, callbacks=[train.FFValidation(fail_dir)], default_root_dir=tmp,
            )
            with self.assertRaisesRegex(ValueError, "boom in val"):
                fail_trainer.fit(failing, loader, loader)
            self.assertIsNone(failing.agent.ff_metrics)
            self.assertFalse(fail_dir.exists())

            # --skip-val (limit_val_batches=0) creates no output file and leaves ff_metrics None.
            skip_dir = Path(tmp) / "skip_dir"
            skip_mod = TinyFFModule()
            skip_trainer = pl.Trainer(
                accelerator="cpu", devices=1, max_epochs=1, limit_val_batches=0, num_sanity_val_steps=2,
                logger=False, enable_progress_bar=False, enable_model_summary=False,
                enable_checkpointing=False, callbacks=[train.FFValidation(skip_dir)], default_root_dir=tmp,
            )
            skip_trainer.fit(skip_mod, loader, loader)
            self.assertIsNone(skip_mod.agent.ff_metrics)
            self.assertFalse(skip_dir.exists())
