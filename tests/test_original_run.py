"""Offline regression tests for the external RFWorld training and evaluation entrypoints."""

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from orig_run import checkpoint_checks as checks

# These tests use real Lightning and file I/O. No maps, sensors, simulator or pretrained weights.
_unused = (
    "navsim.agents.abstract_agent", "navsim.agents.RFWorld.RFWorld_agent",
    "navsim.agents.RFWorld.configs.default", "navsim.common.dataclasses",
    "navsim.common.dataloader", "navsim.evaluate.pdm_score",
    "navsim.planning.metric_caching.metric_cache",
    "nuplan.planning.simulation.trajectory.trajectory_sampling",
)
with patch.dict(sys.modules, {name: MagicMock() for name in _unused}), patch.dict(os.environ), \
        patch.object(sys, "path", sys.path.copy()):
    from orig_run import train_rfworld_original_sharded as train
    from orig_run import eval_navtest_orig as evaluate


class SmallModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(1, 1)

    def training_step(self, batch, batch_idx):
        return self.layer(batch).square().mean()

    def validation_step(self, batch, batch_idx):
        return self.layer(batch)

    def configure_optimizers(self):
        opt = torch.optim.SGD(self.parameters(), lr=0.01)
        return {"optimizer": opt, "lr_scheduler": torch.optim.lr_scheduler.StepLR(opt, 1)}


class TestOriginalRun(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ckpt = self.root / "checkpoints"

    def test_last_is_saved_each_epoch_with_five_epoch_validation(self):
        seen = []
        path = self.ckpt / "last.ckpt"

        class Observe(pl.Callback):
            def on_train_epoch_start(self, trainer, pl_module):
                if trainer.current_epoch:
                    seen.append(torch.load(path, map_location="cpu")["global_step"])

        loader = DataLoader(torch.ones(2, 1), batch_size=1)
        trainer = pl.Trainer(
            accelerator="cpu", devices=1, max_epochs=6, check_val_every_n_epoch=5,
            logger=False, enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0,
            callbacks=[train.rolling_checkpoint(self.ckpt), train.weights_epoch_checkpoint(self.ckpt, 2), Observe()],
            default_root_dir=str(self.root),
        )
        trainer.fit(SmallModel(), loader, loader)
        seen.append(torch.load(path, map_location="cpu")["global_step"])
        self.assertEqual(seen, [2, 4, 6, 8, 10, 12])
        self.assertEqual(
            sorted(p.name for p in self.ckpt.glob("weights-epoch=*.ckpt")),
            ["weights-epoch=01-step=4.ckpt", "weights-epoch=03-step=8.ckpt", "weights-epoch=05-step=12.ckpt"],
        )

    def test_missing_resume_and_occupied_output_do_not_start_fresh(self):
        self.ckpt.mkdir()
        self.assertIsNone(train.resolve_resume_path(self.root, False, None))
        config = self.root / "resolved_config.json"
        config.write_text("previous")
        with self.assertRaises(FileNotFoundError):
            train.main(["--resume", "--output-dir", str(self.root)])
        with self.assertRaises(FileExistsError):
            train.main(["--output-dir", str(self.root)])
        self.assertEqual(config.read_text(), "previous")

    def test_snapshot_pair_and_replay(self):
        model = SmallModel()
        cb = train.OneShotStepWeightsSnapshotCallback(self.ckpt, 3)
        earlier = cb.state_dict()

        def save(path, weights_only):
            torch.save({"global_step": 3, "epoch": 1, "state_dict": model.state_dict()}, path)

        trainer = SimpleNamespace(global_step=3, current_epoch=1, save_checkpoint=save)
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            cb.verify(3, model)
        cb.on_train_batch_end(trainer, model, None, None, 0)
        cb.verify(4, model)
        first = cb.snapshot_path.read_bytes()
        cb.load_state_dict(earlier)
        cb.verify(2, model)
        cb.on_train_batch_end(trainer, model, None, None, 0)
        cb.verify(4, model)
        archived = list((self.ckpt / "superseded").glob("*/*.ckpt"))
        self.assertEqual([p.read_bytes() for p in archived], [first])
        with self.assertRaisesRegex(RuntimeError, "full training"):
            cb.prepare_resume(cb.snapshot_path, model)
        meta = json.loads(cb.meta_path.read_text())
        for field, invalid in (("sha256", "stale"), ("run_id", "other"), ("actual_global_step", 4)):
            cb.meta_path.write_text(json.dumps({**meta, field: invalid}))
            with self.assertRaisesRegex(RuntimeError, field):
                cb.verify(4, model)
        cb.meta_path.write_text(json.dumps(meta))
        cb.snapshot_path.unlink()
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            cb.verify(4, model)

    def test_missing_extra_misshaped_and_nonfinite_weights(self):
        expected = {"head.weight": torch.ones(2), checks.ANCHOR_KEY: torch.zeros(1)}
        valid = {"head.weight": torch.ones(2)}
        checks.check_model_state(valid, expected, external_anchors=True)
        for bad in ({}, {**valid, "extra": torch.ones(1)}, {"head.weight": torch.ones(3)},
                    {"head.weight": torch.full((2,), float("nan"))}):
            with self.assertRaises(RuntimeError):
                checks.check_model_state(bad, expected, external_anchors=True)
        with self.assertRaisesRegex(RuntimeError, "anchors differ"):
            checks.check_model_state({**valid, checks.ANCHOR_KEY: torch.ones(1)}, expected)

    def test_loader_cannot_skip_an_absent_layer(self):
        agent = torch.nn.Linear(2, 1)
        agent.initialize = MagicMock()
        anchor = self.root / "anchors.npy"
        anchor.write_bytes(b"test")
        path = self.root / "partial.ckpt"
        torch.save({"state_dict": {"agent.bias": agent.bias.detach()}}, path)
        with patch.object(checks, "EXPECTED_ANCHOR_SHA256", checks.file_sha256(anchor)):
            with self.assertRaisesRegex(RuntimeError, "agent.weight"):
                checks.initialize_checked(agent, path, anchor)
        agent.initialize.assert_not_called()

    def test_validation_rejects_missing_or_nonfinite_values(self):
        losses = dict.fromkeys(train.ACTIVE_LOSS_KEYS, torch.tensor(0.5))
        train.check_validation_losses(losses, 4, 1)
        for invalid in (None, float("nan"), torch.tensor(float("inf"))):
            losses["map_loss"] = invalid
            with self.assertRaisesRegex(RuntimeError, "epoch=4 batch=1.*map_loss"):
                train.check_validation_losses(losses, 4, 1)
        metrics = {f"val/{k}_epoch": v for k, v in losses.items()}
        callback = train.MetricsAndGuardCallback(self.root / "metrics.jsonl", 1)
        fake = SimpleNamespace(current_epoch=4, sanity_checking=False, callback_metrics=metrics)
        with self.assertRaisesRegex(RuntimeError, "epoch_end.*map_loss"):
            callback.on_validation_epoch_end(fake, None)
        self.assertFalse(callback.metrics_jsonl.exists())

    def test_eval_identity_and_dry_run(self):
        cp = self.root / "model.ckpt"
        cp.write_bytes(b"first")
        anchor = self.root / "anchors.npy"
        anchor.write_bytes(b"vocabulary")
        out = self.root / "eval"
        with patch.object(evaluate, "ANCHOR_PATH", anchor), \
                patch.object(evaluate, "EXPECTED_ANCHOR_SHA256", checks.file_sha256(anchor)):
            identity = evaluate.evaluation_identity(cp, {"log": ["a"]}, (1024,), "tree", None)
            evaluate.bind_eval_root(out, identity)
            evaluate.bind_eval_root(out, identity)
            cp.write_bytes(b"second")
            changed = evaluate.evaluation_identity(cp, {"log": ["a"]}, (1024,), "tree", None)
            with self.assertRaisesRegex(RuntimeError, "checkpoint_sha256"):
                evaluate.bind_eval_root(out, changed)
            for field in ("candidate_counts", "anchor_sha256", "navtest_manifest_sha256", "scoring_config_sha256"):
                with self.assertRaisesRegex(RuntimeError, field):
                    evaluate.bind_eval_root(out, {**identity, field: "different"})
        dry = self.root / "pilot"
        pilot = {**identity, "max_logs": 1}
        evaluate.bind_eval_root(dry, pilot)
        (dry / "scores_1024").mkdir()
        (dry / "scores_1024/log.csv").touch()
        with self.assertRaisesRegex(RuntimeError, "fresh inference"):
            evaluate.bind_eval_root(dry, pilot)
        (dry / "evaluation_manifest.json").unlink()
        with self.assertRaisesRegex(RuntimeError, "Unbound"):
            evaluate.bind_eval_root(dry, identity)

    def test_invalid_scores_cannot_enter_final_summary(self):
        scores = self.root / "scores_1024"
        scores.mkdir()
        gates = self.root / "gate_stats"
        gates.mkdir()
        toks = [f"s{i}" for i in range(12146)]
        gate = dict.fromkeys(("sum_mean", "sum_ratio_gt1", "sum_var_pop", "sum_var_sample"), [0] * 9)
        (gates / "log.json").write_text(json.dumps(dict(gate, log_name="log", num_tokens=len(toks))))
        frame = pd.DataFrame({"token": toks, "valid": True, **dict.fromkeys(evaluate.METRIC_COLS, 0.4)})
        path = scores / "log.csv"
        identity = {"checkpoint_sha256": "test", "max_logs": None}
        (self.root / "evaluation_manifest.json").write_text(json.dumps(identity))
        args = (self.root, self.root / "a.ckpt", {"log": toks}, (1024,), 31, time.time(), identity)
        frame.loc[0, "score"] = np.nan
        frame.to_csv(path, index=False)
        self.assertFalse(evaluate.is_log_completed(self.root, "log", toks, (1024,)))
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            evaluate.aggregate_progress(*args, write_final=True)
        self.assertFalse((self.root / "final_summary.json").exists())
        frame.loc[0, "score"] = 0.4
        frame.to_csv(path, index=False)
        with patch.object(evaluate, "run_safety_guard", return_value={}):
            result = evaluate.aggregate_progress(*args, write_final=True)
        self.assertEqual(result["metrics_pct"]["1024"]["score"], 40.0)
        self.assertEqual(result["checkpoint_sha256"], "test")

    def test_eval_cli_blocks_different_weights_before_gpu_or_download(self):
        cp = self.root / "model.ckpt"
        cp.write_bytes(b"first")
        anchor = self.root / "anchors.npy"
        anchor.write_bytes(b"test")
        out = self.root / "eval"
        argv = ["eval", "--checkpoint", str(cp), "--eval-root", str(out), "--candidate-counts", "1024"]
        tokens = {"log": ["tok"]}
        with patch.object(sys, "argv", argv), patch.object(evaluate, "log"), \
                patch.object(evaluate, "verify_unpatched_repo_and_imports", return_value="tree"), \
                patch.object(evaluate, "ANCHOR_PATH", anchor), \
                patch.object(evaluate, "EXPECTED_ANCHOR_SHA256", checks.file_sha256(anchor)), \
                patch.object(evaluate, "run_safety_guard", return_value={}), \
                patch.object(evaluate, "build_navtest_manifest", return_value=(None, tokens, {})), \
                patch.object(evaluate, "load_rfworld_agent_gpu") as load:
            identity = evaluate.evaluation_identity(cp, tokens, (1024,), "tree", None)
            evaluate.bind_eval_root(out, identity)
            cp.write_bytes(b"second")
            with self.assertRaisesRegex(RuntimeError, "checkpoint_sha256"):
                evaluate.main()
            load.assert_not_called()
        self.assertEqual(json.loads((out / "evaluation_manifest.json").read_text()), identity)
