#!/usr/bin/env python3
"""Standalone sharded training entrypoint for original RFWorld (e7435529).

Runs completely unpatched RFWorld (commit e7435529742d6090676bc901363bdbc3207da9f2)
directly on already-sealed zero-pickle core/ .pack shards + 5.0 m EP SQLite rewards:
- Exact active losses: traj_offset (1.0), offset_im_reward (0.1), im_reward (1.0),
  sim_reward (1.0, per-metric [1,1,3,1,1]), sim_ep_ranking (1.0, margin=0.05),
  map_loss (8.0, Focal alpha=0.5 gamma=2.0), fut_map_loss (8.0, all 8 steps).
- Exact zero-weight agent branch preserved unpatched via dummy zero agent_states/agent_labels
  (0.0 gradient diff proven across all 640 parameter tensors; preserves 856/856 state_dict keys
  and exact init/forward RNG).
- Exact optimization: pl.seed_everything(1, workers=True), batch_size=16, drop_last=False,
  16-mixed, gradient_clip_val=1.0 (norm), AdamW(lr=1e-4, weight_decay=1e-4),
  WarmupCosLR(epochs=100, warmup_epochs=3, min_lr=1e-6) stopped at max_epochs=50.
- Fixes upstream e7435529 validation KeyError AND Lightning 2.2.1 post-validation train-mode
  restoration externally in OriginalRFWorldLightningModule (validation_step +
  on_validation_model_train + on_train_epoch_start double assertions on agent/model is_eval).
- Bounded checkpointing (~3.4 GiB total for 50 epochs): rolling full last.ckpt every epoch +
  weights-only every 5 epochs + idempotent one-shot weights-only snapshot at global_step=146300
  (27.5 epochs, matching the released pdms-905 checkpoint step).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from uuid import uuid4

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

# Default paths: code defaults to this repo (RF_base/{RFWorld,kit}); data/outputs stay outside Git.
DEFAULT_ORIG_RUN_DIR = Path(os.environ.get("RFWORLD_ORIG_RUN_DIR", "/home/hnh/rfworld_work/orig_run"))
DEFAULT_RFWORLD_REPO = Path(os.environ.get("RFWORLD_REPO", str(PROJECT_ROOT / "RFWorld")))
DEFAULT_KIT_DIR = Path(os.environ.get("RFWORLD_KIT_DIR", str(PROJECT_ROOT / "kit")))
DEFAULT_CORE_ROOT = Path(os.environ.get("RFWORLD_CORE_ROOT", "/mnt/d/hnh_rfworld/rfworld_core"))
DEFAULT_REWARD_DB = DEFAULT_ORIG_RUN_DIR / "rewards" / "pdm_scores_1024.sqlite"
DEFAULT_DATA_ROOT = Path(os.environ.get("RFWORLD_DATA_ROOT", "/home/hnh/rfworld_work/dataset"))
DEFAULT_RESNET34_PATH = DEFAULT_DATA_ROOT / "checkpoints" / "resnet34.pth"
DEFAULT_ANCHOR_PATH = DEFAULT_DATA_ROOT / "planning" / "trajectory_anchors_1024.npy"
DEFAULT_OUTPUT_DIR = DEFAULT_ORIG_RUN_DIR / "exp" / "rfworld_orig_seed1"

# Pinned cryptographic hashes & invariants
EXPECTED_RFWORLD_COMMIT = "e7435529742d6090676bc901363bdbc3207da9f2"
EXPECTED_RFWORLD_BASELINE_TAG = "upstream-e7435529"
EXPECTED_RFWORLD_TREE_SHA256 = "60f0652049bfd91fd3f89618c8ed12abc40a396515f6e9f0b50f8bb3a1373576"
EXPECTED_RFWORLD_FILE_COUNT = 147
EXPECTED_RESNET34_SHA256 = "f6c1d7785b5d0e796a83f9643fe2cb952ac95740daa9fb2d5c8c6514fdadaeb3"
EXPECTED_SPLIT_SHA256 = "6ac2a239e83f03c7e377f78ff4f97105c045354885045cd8651de5fe89c0160c"
EXPECTED_REWARD_PROTOCOL = "rfworld_e7435529_batch1024_yaml_ep5"
EXPECTED_REWARD_DB_SHA256 = "4802420d83a8b55a8ef48ffe244ee5e98da5646915242135271dc9e44dbf9726"
EXPECTED_TRAIN_COUNT = 85109
EXPECTED_VAL_COUNT = 18179
EXPECTED_TOTAL_COUNT = 103288

ACTIVE_LOSS_KEYS: Tuple[str, ...] = (
    "traj_offset_loss",
    "offset_im_reward_loss",
    "im_reward_loss",
    "sim_reward_loss",
    "sim_ep_ranking_loss",
    "map_loss",
    "fut_map_loss",
)


def _preparse_paths(argv: Optional[Sequence[str]]) -> Tuple[Path, Path]:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--rfworld-repo", type=Path, default=DEFAULT_RFWORLD_REPO)
    pre.add_argument("--kit-dir", type=Path, default=DEFAULT_KIT_DIR)
    ns, _ = pre.parse_known_args(argv)
    return ns.rfworld_repo.expanduser().resolve(), ns.kit_dir.expanduser().resolve()


# Prepend isolated repo + kit BEFORE importing navsim / pack_io / sharded_dataset.
_RFWORLD_REPO_BOOT, _KIT_DIR_BOOT = _preparse_paths(sys.argv[1:])
for _p in (str(_KIT_DIR_BOOT), str(_RFWORLD_REPO_BOOT)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pytorch_lightning as pl  # noqa: E402
import torch  # noqa: E402
from pytorch_lightning.callbacks import ModelCheckpoint  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

import navsim  # noqa: E402
import pack_io  # noqa: E402
from sharded_dataset import ShardedRFWorldDataset  # noqa: E402
from navsim.agents.RFWorld.RFWorld_agent import RFWorldAgent  # noqa: E402
from navsim.agents.RFWorld.configs.default import RFWorldConfig  # noqa: E402
from navsim.planning.training.agent_lightning_module import AgentLightningModule  # noqa: E402

if __package__:
    from .checkpoint_checks import EXPECTED_ANCHOR_SHA256, check_model_state, initialize_checked
else:
    from checkpoint_checks import EXPECTED_ANCHOR_SHA256, check_model_state, initialize_checked

LOGGER = logging.getLogger("train_rfworld_original_sharded")


def compute_rfworld_tree_sha256(root: Path) -> Tuple[str, int]:
    """Compute canonical SHA-256 digest over all source files in an RFWorld directory."""
    root = root.resolve()
    h = hashlib.sha256()
    entries: List[Tuple[str, Path]] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        parts = rel.parts
        if any(part in (".git", "__pycache__") or part.endswith(".egg-info") for part in parts):
            continue
        if p.suffix in (".pyc", ".pyo") or p.name == ".DS_Store":
            continue
        entries.append((rel.as_posix(), p))
    entries.sort(key=lambda x: x[0])
    for rel_posix, p in entries:
        fh = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                fh.update(chunk)
        h.update(f"{rel_posix}\t{fh.hexdigest()}\n".encode("utf-8"))
    return h.hexdigest(), len(entries)


def _git_metadata(path: Path) -> Dict[str, Any]:
    """Return best-effort git metadata for audit logging without failing outside git."""
    try:
        top = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(path),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=top,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        porcelain = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=top,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return {"toplevel": top, "head": head, "dirty": bool(porcelain)}
    except Exception:
        return {"toplevel": None, "head": None, "dirty": None}


def read_host_memory_mib() -> Dict[str, Optional[float]]:
    """Read Linux/WSL2 host MemAvailable and current process VmRSS in MiB (None on non-Linux)."""
    mem_avail: Optional[float] = None
    proc_rss: Optional[float] = None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemAvailable:"):
                    mem_avail = round(int(line.split()[1]) / 1024.0, 1)
                    break
        except Exception:
            mem_avail = None
    proc_status = Path("/proc/self/status")
    if proc_status.is_file():
        try:
            for line in proc_status.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    proc_rss = round(int(line.split()[1]) / 1024.0, 1)
                    break
        except Exception:
            proc_rss = None
    return {"host_ram_avail_mib": mem_avail, "process_rss_mib": proc_rss}


def parse_limit_batches(raw: str) -> Union[int, float]:
    """Parse Lightning limit_*_batches CLI argument: integers stay int, decimals stay float."""
    s = raw.strip()
    if not s:
        raise argparse.ArgumentTypeError("limit_batches cannot be empty")
    try:
        if "." not in s and "e" not in s.lower():
            val_i = int(s)
            if val_i < 0:
                raise argparse.ArgumentTypeError(f"limit_batches must be >= 0, got {val_i}")
            return val_i
        val_f = float(s)
        if not (0.0 <= val_f <= 1.0):
            raise argparse.ArgumentTypeError(f"float limit_batches must be in [0.0, 1.0], got {val_f}")
        return val_f
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid limit_batches value: {raw!r}") from exc


class OriginalShardedRFWorldDataset(Dataset):
    """Wraps ShardedRFWorldDataset(arm='E3') and injects zero-weight dummy agent targets.

    Keeping unpatched RFWorldModel(use_agent_loss=True) with dummy zero agent targets
    has 0.0 gradient difference across all 640 parameter tensors (because agent_class_weight
    and agent_box_weight both default to 0.0 in e7435529) while preserving exact 856/856
    state_dict keys and exact initialization/forward RNG.
    """

    def __init__(
        self,
        core_root: Path,
        reward_db: Path,
        mode: str,
        num_bounding_boxes: int = 30,
        expected_anchor_sha256: str = EXPECTED_ANCHOR_SHA256,
        verify_tokens: bool = True,
    ) -> None:
        super().__init__()
        self.num_bounding_boxes = int(num_bounding_boxes)
        self._inner = ShardedRFWorldDataset(
            package_root=core_root,
            mode=mode,
            arm="E3",
            reward_db=reward_db,
            expected_anchor_sha256=expected_anchor_sha256,
            verify_tokens=verify_tokens,
        )

    @property
    def tokens(self) -> List[str]:
        return self._inner.tokens

    @property
    def opened_domains(self) -> Tuple[str, ...]:
        return self._inner.opened_domains

    def __len__(self) -> int:
        return len(self._inner)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        features, targets = self._inner[idx]
        targets["agent_states"] = torch.zeros((self.num_bounding_boxes, 5), dtype=torch.float32)
        targets["agent_labels"] = torch.zeros((self.num_bounding_boxes,), dtype=torch.bool)
        return features, targets

    def close(self) -> None:
        self._inner.close()


class SyntheticOriginalRFWorldDataset(Dataset):
    """Deterministic synthetic dataset matching OriginalShardedRFWorldDataset schema 1:1."""

    def __init__(
        self,
        num_samples: int,
        anchors: np.ndarray,
        seed_offset: int = 0,
        num_bounding_boxes: int = 30,
    ) -> None:
        super().__init__()
        self.num_samples = int(num_samples)
        self.anchors = np.asarray(anchors, dtype=np.float32)
        self.seed_offset = int(seed_offset)
        self.num_bounding_boxes = int(num_bounding_boxes)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        rng = np.random.default_rng(self.seed_offset + idx)
        cam_u8 = rng.integers(0, 256, size=(256, 1024, 3), dtype=np.uint8)
        camera_feature = (
            torch.from_numpy(cam_u8).permute(2, 0, 1).contiguous().to(torch.float32).div(255.0)
        )
        lidar_u8 = rng.integers(0, 6, size=(4, 1, 256, 256), dtype=np.uint8)
        lidar_feature_seq = torch.from_numpy(lidar_u8).to(torch.float32).div(5.0)
        lidar_feature = lidar_feature_seq[-1].contiguous()
        ego_poses_seq = torch.from_numpy(
            np.cumsum(rng.normal(0.0, 0.2, size=(4, 3)).astype(np.float32), axis=0)
        )
        ego_status_seq = torch.from_numpy(rng.normal(0.0, 1.0, size=(4, 8)).astype(np.float32))
        ego_status_seq[:, :4] = 0.0
        ego_status_seq[:, int(idx % 4)] = 1.0
        status_feature = ego_status_seq[-1].contiguous()

        anchor_idx = int(idx % self.anchors.shape[0])
        gt_traj = self.anchors[anchor_idx] + rng.normal(0.0, 0.15, size=(8, 3)).astype(np.float32)
        trajectory = torch.from_numpy(gt_traj[np.newaxis, :, :].astype(np.float32))
        sim_reward = torch.from_numpy(rng.uniform(0.05, 0.95, size=(1, 5, 1024)).astype(np.float32))
        bev_semantic_map = torch.from_numpy(rng.integers(0, 8, size=(128, 256), dtype=np.int64))
        future_semantic_maps_seq = torch.from_numpy(
            rng.integers(0, 8, size=(8, 128, 256), dtype=np.int64)
        )
        fut_valid_mask = torch.ones((8,), dtype=torch.uint8)
        future_valid_ratios_seq = torch.ones((8,), dtype=torch.float32)

        features = {
            "camera_feature": camera_feature,
            "lidar_feature": lidar_feature,
            "lidar_feature_seq": lidar_feature_seq,
            "ego_poses_seq": ego_poses_seq,
            "status_feature": status_feature,
            "ego_status_seq": ego_status_seq,
        }
        targets = {
            "trajectory": trajectory,
            "sim_reward": sim_reward,
            "bev_semantic_map": bev_semantic_map,
            "future_semantic_maps_seq": future_semantic_maps_seq,
            "fut_valid_mask": fut_valid_mask,
            "future_valid_ratios_seq": future_valid_ratios_seq,
            "agent_states": torch.zeros((self.num_bounding_boxes, 5), dtype=torch.float32),
            "agent_labels": torch.zeros((self.num_bounding_boxes,), dtype=torch.bool),
        }
        return features, targets

    def close(self) -> None:
        return None


def check_validation_losses(
    losses: Dict[str, Any], epoch: int, batch: Union[int, str],
    active_loss_keys: Tuple[str, ...] = ACTIVE_LOSS_KEYS,
) -> None:
    """Check the seven active losses before logging can filter out a failed value."""
    bad = []
    for key in active_loss_keys:
        value = losses.get(key)
        if value is None:
            bad.append(f"{key}=MISSING")
        elif torch.is_tensor(value) and value.numel() != 1:
            bad.append(f"{key}=non-scalar")
        elif not math.isfinite(float(value)):
            bad.append(f"{key}={value}")
    if bad:
        raise RuntimeError(f"Invalid validation losses at epoch={epoch} batch={batch}: {', '.join(bad)}")


class OriginalRFWorldLightningModule(AgentLightningModule):
    """Inherits AgentLightningModule training_step & configure_optimizers VERBATIM.

    External fixes without patching RFWorld (e7435529):
    1. validation_step: keeps modules in eval() mode (BN/Dropout frozen) and forks RNG,
       calling RFWorld_model.forward_train(features, targets) so loss keys exist.
    2. on_validation_model_train: Lightning 2.2.1's default _ModuleMode.restore() mutates
       mod.training=True directly without invoking RFWorldAgent.train(True), leaving
       agent.is_eval=True on the next training batch. Overriding on_validation_model_train
       to call self.train(True) guarantees agent.train(True) runs and resets both is_eval flags.
       (Verified against RFWorld e7435529: zero permanently-eval frozen submodules exist.)
    3. on_train_epoch_start: double-asserts training=True and is_eval=False on both
       RFWorldAgent and RFWorldModel before every training epoch (including post-val & resume).
    """

    def __init__(self, agent, active_loss_keys=ACTIVE_LOSS_KEYS):
        super().__init__(agent)
        self.active_loss_keys = active_loss_keys

    def on_validation_model_train(self) -> None:
        self.train(True)
        self.agent.RFWorld_model.is_eval = False

    def on_train_epoch_start(self) -> None:
        if not self.training or not self.agent.training or not self.agent.RFWorld_model.training:
            raise RuntimeError(
                "Training epoch started with module not in train() mode: "
                f"pl={self.training}, agent={self.agent.training}, model={self.agent.RFWorld_model.training}"
            )
        if self.agent.is_eval is not False:
            raise RuntimeError(
                f"Training epoch started with agent.is_eval={self.agent.is_eval!r} (expected False)"
            )
        if getattr(self.agent.RFWorld_model, "is_eval", False) is not False:
            raise RuntimeError(
                "Training epoch started with RFWorld_model.is_eval="
                f"{getattr(self.agent.RFWorld_model, 'is_eval', None)!r} (expected False)"
            )

    def validation_step(
        self,
        batch: Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]],
        batch_idx: int,
    ):
        features, targets = batch
        if self.agent.training or self.agent.RFWorld_model.training:
            raise RuntimeError("validation_step expected self.agent and RFWorld_model to be in eval() mode")

        devices = [torch.cuda.current_device()] if (self.device.type == "cuda" and torch.cuda.is_available()) else []
        with torch.random.fork_rng(devices=devices):
            try:
                prediction = self.agent.RFWorld_model.forward_train(features, targets)
            finally:
                self.agent.RFWorld_model.is_eval = True
                self.agent.is_eval = True

        loss_dict = self.agent.compute_loss(features, targets, prediction)
        if isinstance(loss_dict, torch.Tensor):
            loss_dict = {"traj_loss": loss_dict}
        check_validation_losses(loss_dict, self.current_epoch, batch_idx, self.active_loss_keys)

        total_loss = 0.0
        for loss_key, loss_value in loss_dict.items():
            self.log(
                f"val/{loss_key}",
                loss_value,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                sync_dist=True,
            )
            if "acc" in loss_key:
                continue
            total_loss = total_loss + loss_value
        return total_loss


class WeightsOnlyEpochCheckpoint(ModelCheckpoint):
    """Distinct ModelCheckpoint subclass so Lightning 2.2.1 state_key never collides with last_ckpt_cb."""

    pass


def rolling_checkpoint(ckpt_dir: Path) -> ModelCheckpoint:
    # In Lightning 2.2.1 the default follows validation when its cadence exceeds one epoch.
    return ModelCheckpoint(
        dirpath=str(ckpt_dir), save_last=True, save_top_k=0,
        every_n_epochs=1, save_on_train_epoch_end=True,
    )


def weights_epoch_checkpoint(ckpt_dir: Path, weights_every: int) -> WeightsOnlyEpochCheckpoint:
    # Keep weights-only snapshots anchored to train epoch end so cadence never depends on val cadence.
    return WeightsOnlyEpochCheckpoint(
        dirpath=str(ckpt_dir),
        filename="weights-epoch={epoch:02d}-step={step}",
        auto_insert_metric_name=False,
        every_n_epochs=weights_every,
        save_top_k=-1,
        save_last=False,
        save_weights_only=True,
        save_on_train_epoch_end=True,
    )


class OneShotStepWeightsSnapshotCallback(pl.Callback):
    """Idempotent one-shot weights-only snapshot at an exact global_step (e.g. 146,300 = 27.5 ep).

    Bind the snapshot to the run and the full checkpoint. If the last full checkpoint
    predates a sealed snapshot, preserve that prior attempt separately on replay.
    """

    def __init__(self, ckpt_dir: Path, target_step: int) -> None:
        super().__init__()
        self.ckpt_dir = Path(ckpt_dir)
        self.target_step = int(target_step)
        self.run_id = uuid4().hex
        self._replay_sha: Optional[str] = None
        self._saved: bool = False
        self._saved_epoch: Optional[int] = None
        self._saved_global_step: Optional[int] = None
        self._saved_sha256: Optional[str] = None

    @property
    def snapshot_path(self) -> Path:
        return self.ckpt_dir / f"weights-snapshot-step={self.target_step}.ckpt"

    @property
    def meta_path(self) -> Path:
        return self.ckpt_dir / f"weights-snapshot-step={self.target_step}.meta.json"

    def state_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "target_step": self.target_step,
            "saved": self._saved,
            "saved_epoch": self._saved_epoch,
            "saved_global_step": self._saved_global_step,
            "saved_sha256": self._saved_sha256,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        if int(state_dict["target_step"]) != self.target_step:
            raise RuntimeError("Resume snapshot step differs from the original run")
        self.run_id = state_dict.get("run_id", self.run_id)
        self._saved = bool(state_dict.get("saved", False))
        self._saved_epoch = state_dict.get("saved_epoch")
        self._saved_global_step = state_dict.get("saved_global_step")
        self._saved_sha256 = state_dict.get("saved_sha256")

    def verify(self, step: int, module: pl.LightningModule) -> None:
        """Check both sides of the snapshot even when reload testing is disabled."""
        if self.target_step <= 0:
            return
        reached = step >= self.target_step
        if not reached and not self.snapshot_path.exists() and not self.meta_path.exists() and not self._saved:
            return
        if not self.snapshot_path.is_file() or not self.meta_path.is_file():
            raise RuntimeError(f"Missing or incomplete snapshot pair: {self.snapshot_path}")
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        sha = pack_io.sha256_file(self.snapshot_path)
        expected = {
            "run_id": self.run_id,
            "target_step": self.target_step,
            "actual_global_step": self.target_step,
            "bytes": self.snapshot_path.stat().st_size,
            "sha256": sha,
        }
        bad = [key for key, value in expected.items() if meta.get(key) != value]
        if bad:
            raise RuntimeError(f"Snapshot metadata mismatch for {self.snapshot_path}: {bad}")
        snapshot = torch.load(str(self.snapshot_path), map_location="cpu")
        if snapshot.get("global_step") != self.target_step or "epoch" not in meta or snapshot.get("epoch") != meta["epoch"]:
            raise RuntimeError(f"Snapshot step or epoch mismatch: {self.snapshot_path}")
        check_model_state(snapshot["state_dict"], module.state_dict())
        if reached:
            if (
                not self._saved
                or self._saved_global_step != self.target_step
                or self._saved_epoch != meta["epoch"]
                or self._saved_sha256 != sha
            ):
                raise RuntimeError(f"Snapshot differs from full checkpoint state: {self.snapshot_path}")
        elif self._saved:
            raise RuntimeError("Full checkpoint claims a snapshot beyond its own global step")
        else:
            # A crash after the one-shot write, before the next epoch checkpoint.
            self._replay_sha = sha

    def prepare_resume(self, path: Path, module: pl.LightningModule) -> None:
        checkpoint = torch.load(str(path), map_location="cpu")
        if not checkpoint.get("optimizer_states") or not checkpoint.get("lr_schedulers") or not checkpoint.get("loops"):
            raise RuntimeError(f"Resume requires a full training checkpoint with optimizer, scheduler and loops: {path}")
        check_model_state(checkpoint["state_dict"], module.state_dict())
        step = int(checkpoint["global_step"])
        state = checkpoint.get("callbacks", {}).get(self.state_key)
        if state:
            self.load_state_dict(state)
        config_path = self.ckpt_dir.parent / "resolved_config.json"
        if config_path.exists():
            prior = json.loads(config_path.read_text(encoding="utf-8"))
            if prior.get("run_id") != self.run_id:
                raise RuntimeError("Resume checkpoint does not belong to this output directory")
        del checkpoint
        self.verify(step, module)

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if self.target_step <= 0:
            return
        if int(trainer.global_step) != self.target_step:
            return

        if self._saved:
            self.verify(self.target_step, pl_module)
            return
        if self._replay_sha is not None:
            if pack_io.sha256_file(self.snapshot_path) != self._replay_sha or not self.meta_path.is_file():
                raise RuntimeError("Snapshot changed during replay")
            archive = self.ckpt_dir / "superseded" / uuid4().hex
            archive.mkdir(parents=True)
            for path in (self.snapshot_path, self.meta_path):
                path.rename(archive / path.name)
            LOGGER.warning("Preserved snapshot from the interrupted attempt in %s", archive)
            self._replay_sha = None
        if self.snapshot_path.exists() or self.meta_path.exists():
            raise RuntimeError(f"Refusing to overwrite unexpected snapshot files: {self.snapshot_path}")

        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        tmp_ckpt = self.ckpt_dir / f".weights-snapshot-step={self.target_step}.ckpt.tmp"
        trainer.save_checkpoint(str(tmp_ckpt), weights_only=True)
        os.replace(tmp_ckpt, self.snapshot_path)

        sha = pack_io.sha256_file(self.snapshot_path)
        meta = {
            "run_id": self.run_id,
            "target_step": self.target_step,
            "actual_global_step": int(trainer.global_step),
            "epoch": int(trainer.current_epoch),
            "batch_idx": int(batch_idx),
            "path": str(self.snapshot_path),
            "bytes": int(self.snapshot_path.stat().st_size),
            "sha256": sha,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        pack_io.atomic_write_json(self.meta_path, meta)

        self._saved = True
        self._saved_epoch = int(trainer.current_epoch)
        self._saved_global_step = int(trainer.global_step)
        self._saved_sha256 = sha
        LOGGER.info(
            "Saved one-shot weights snapshot | step=%d | epoch=%d | bytes=%d | sha256=%s | path=%s",
            meta["actual_global_step"],
            meta["epoch"],
            meta["bytes"],
            sha[:16],
            self.snapshot_path,
        )


class MetricsAndGuardCallback(pl.Callback):
    """Logs per-epoch JSONL metrics, checks active finite losses, VRAM, throughput, and host RAM."""

    def __init__(self, metrics_jsonl: Path, batch_size: int, active_loss_keys=ACTIVE_LOSS_KEYS) -> None:
        super().__init__()
        self.active_loss_keys = active_loss_keys
        self.metrics_jsonl = metrics_jsonl
        self.batch_size = int(batch_size)
        self._epoch_t0: float = 0.0
        self._epoch_start_step: int = 0

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._epoch_t0 = time.perf_counter()
        self._epoch_start_step = int(trainer.global_step)
        if torch.cuda.is_available() and pl_module.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        opt = trainer.optimizers[0] if trainer.optimizers else None
        lrs = [float(pg["lr"]) for pg in opt.param_groups] if opt is not None else []
        mem = read_host_memory_mib()
        LOGGER.info(
            "Epoch %02d start | global_step=%d | agent.is_eval=%s | model.is_eval=%s | lrs=%s | ram_avail=%s MiB",
            trainer.current_epoch,
            trainer.global_step,
            getattr(pl_module.agent, "is_eval", None),
            getattr(pl_module.agent.RFWorld_model, "is_eval", None),
            [f"{x:.6e}" for x in lrs],
            mem["host_ram_avail_mib"],
        )

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        loss_val = outputs["loss"] if isinstance(outputs, dict) and "loss" in outputs else outputs
        if torch.is_tensor(loss_val) and not torch.isfinite(loss_val).all():
            raise RuntimeError(
                f"Non-finite training loss at epoch={trainer.current_epoch} step={trainer.global_step}: {loss_val}"
            )
        # Verify all 7 active loss terms exist and are finite on every training step.
        cb_metrics = trainer.callback_metrics
        missing_or_bad: List[str] = []
        for k in self.active_loss_keys:
            v = cb_metrics.get(f"train/{k}_step", cb_metrics.get(f"train/{k}"))
            if v is None:
                missing_or_bad.append(f"{k}=MISSING")
            elif torch.is_tensor(v) and not torch.isfinite(v).all():
                missing_or_bad.append(f"{k}={v}")
            elif isinstance(v, (int, float)) and not math.isfinite(float(v)):
                missing_or_bad.append(f"{k}={v}")
        if missing_or_bad:
            raise RuntimeError(
                f"Active training losses missing/non-finite at epoch={trainer.current_epoch} "
                f"step={trainer.global_step}: {missing_or_bad}"
            )

    def _extract_metrics(self, trainer: pl.Trainer) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for k, v in trainer.callback_metrics.items():
            if torch.is_tensor(v) and v.numel() == 1:
                val = float(v.detach().cpu().item())
                if math.isfinite(val):
                    out[k] = val
            elif isinstance(v, (int, float)) and math.isfinite(float(v)):
                out[k] = float(v)
        return out

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        elapsed = max(1e-6, time.perf_counter() - self._epoch_t0)
        epoch_steps = max(0, int(trainer.global_step) - self._epoch_start_step)
        steps_per_sec = epoch_steps / elapsed
        samples_per_sec = steps_per_sec * self.batch_size
        opt = trainer.optimizers[0] if trainer.optimizers else None
        lrs = [float(pg["lr"]) for pg in opt.param_groups] if opt is not None else []
        peak_vram_mib = (
            float(torch.cuda.max_memory_allocated() / (1024 * 1024))
            if (torch.cuda.is_available() and pl_module.device.type == "cuda")
            else 0.0
        )
        mem = read_host_memory_mib()
        rec = {
            "event": "train_epoch_end",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "epoch": int(trainer.current_epoch),
            "global_step": int(trainer.global_step),
            "epoch_steps": epoch_steps,
            "epoch_seconds": round(elapsed, 3),
            "steps_per_sec": round(steps_per_sec, 4),
            "samples_per_sec": round(samples_per_sec, 2),
            "lr": lrs[0] if lrs else None,
            "all_group_lrs": lrs,
            "peak_vram_mib": round(peak_vram_mib, 2),
            "host_ram_avail_mib": mem["host_ram_avail_mib"],
            "process_rss_mib": mem["process_rss_mib"],
            "metrics": self._extract_metrics(trainer),
        }
        self.metrics_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with self.metrics_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        LOGGER.info(
            "Epoch %02d end | step=%d (+%d) | time=%.1fs (%.2f step/s) | peak_vram=%.1f MiB | "
            "ram_avail=%s MiB | rss=%s MiB | train_epoch=%s",
            rec["epoch"],
            rec["global_step"],
            epoch_steps,
            elapsed,
            steps_per_sec,
            peak_vram_mib,
            mem["host_ram_avail_mib"],
            mem["process_rss_mib"],
            {k: round(v, 5) for k, v in rec["metrics"].items() if k.startswith("train/") and k.endswith("_epoch")},
        )

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if trainer.sanity_checking:
            return
        raw = trainer.callback_metrics
        check_validation_losses(
            {k: raw.get(f"val/{k}_epoch") for k in self.active_loss_keys},
            trainer.current_epoch,
            "epoch_end",
            self.active_loss_keys,
        )
        metrics = self._extract_metrics(trainer)
        val_epoch = {k: round(v, 5) for k, v in metrics.items() if k.startswith("val/") and k.endswith("_epoch")}
        rec = {
            "event": "val_epoch_end",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "epoch": int(trainer.current_epoch),
            "global_step": int(trainer.global_step),
            "val_metrics": val_epoch,
        }
        self.metrics_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with self.metrics_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        LOGGER.info(
            "Val epoch %02d end | step=%d | val_epoch=%s",
            rec["epoch"],
            rec["global_step"],
            val_epoch,
        )


def verify_unpatched_rfworld_repo(repo_resolved: Path) -> Dict[str, Any]:
    """Verify RFWorld source tree is 100% byte-identical to unpatched upstream e7435529.

    Supports both:
    - Vendored directory inside RF_base/RFWorld (verified via canonical tree SHA-256 + git tag diff)
    - Standalone git clone RFWorld_e7435529 (verified via canonical tree SHA-256 + git HEAD/status)
    """
    tree_sha, file_count = compute_rfworld_tree_sha256(repo_resolved)
    if file_count != EXPECTED_RFWORLD_FILE_COUNT or tree_sha != EXPECTED_RFWORLD_TREE_SHA256:
        raise RuntimeError(
            "RFWorld source tree mismatch vs unpatched e7435529! "
            f"got files={file_count} sha256={tree_sha}, "
            f"expected files={EXPECTED_RFWORLD_FILE_COUNT} sha256={EXPECTED_RFWORLD_TREE_SHA256}"
        )

    out: Dict[str, Any] = {
        "rfworld_repo": str(repo_resolved),
        "rfworld_tree_sha256": tree_sha,
        "rfworld_file_count": file_count,
        "rfworld_git_mode": "tree_sha256_only",
        "rfworld_git_head": None,
        "rfworld_git_clean": True,
    }

    if (repo_resolved / ".git").exists():
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_resolved), text=True
        ).strip()
        if git_head != EXPECTED_RFWORLD_COMMIT:
            raise RuntimeError(
                f"RFWorld git HEAD mismatch: got {git_head}, expected {EXPECTED_RFWORLD_COMMIT}"
            )
        git_status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(repo_resolved), text=True
        ).strip()
        if git_status != "":
            raise RuntimeError(
                f"RFWorld repo is NOT clean (git status --porcelain non-empty):\n{git_status}"
            )
        out["rfworld_git_mode"] = "standalone_git"
        out["rfworld_git_head"] = git_head
    else:
        meta = _git_metadata(repo_resolved)
        if meta["toplevel"] is not None:
            top = Path(meta["toplevel"]).resolve()
            rel_repo = repo_resolved.relative_to(top).as_posix()
            tag_check = subprocess.run(
                ["git", "rev-parse", "--verify", f"refs/tags/{EXPECTED_RFWORLD_BASELINE_TAG}"],
                cwd=str(top),
                capture_output=True,
                text=True,
            )
            if tag_check.returncode == 0:
                diff_out = subprocess.check_output(
                    ["git", "diff", EXPECTED_RFWORLD_BASELINE_TAG, "--", rel_repo],
                    cwd=str(top),
                    text=True,
                ).strip()
                if diff_out:
                    raise RuntimeError(
                        f"Vendored {rel_repo} differs from tag {EXPECTED_RFWORLD_BASELINE_TAG}!"
                    )
                out["rfworld_git_mode"] = f"vendored_tag_{EXPECTED_RFWORLD_BASELINE_TAG}"
            out["rfworld_git_head"] = meta["head"]

    return out


def verify_startup_invariants(
    rfworld_repo: Path,
    resnet34_path: Path,
    anchor_path: Path,
    core_root: Path,
    reward_db: Path,
    smoke_test: bool,
    verify_reward_db_sha256: bool = False,
) -> Dict[str, Any]:
    """Enforce all hard source, asset, split, and 5.0 m reward invariants before training."""
    navsim_file = Path(navsim.__file__).resolve()
    repo_resolved = rfworld_repo.resolve()
    if not navsim_file.is_relative_to(repo_resolved):
        raise RuntimeError(
            f"navsim.__file__ ({navsim_file}) is NOT inside isolated repo ({repo_resolved})!"
        )

    repo_info = verify_unpatched_rfworld_repo(repo_resolved)
    harness_git = _git_metadata(SCRIPT_DIR)

    if not resnet34_path.is_file():
        raise FileNotFoundError(f"resnet34.pth not found: {resnet34_path}")
    resnet_sha = pack_io.sha256_file(resnet34_path)
    if resnet_sha != EXPECTED_RESNET34_SHA256:
        raise RuntimeError(
            f"resnet34.pth SHA-256 mismatch: got {resnet_sha}, expected {EXPECTED_RESNET34_SHA256}"
        )

    if not anchor_path.is_file():
        raise FileNotFoundError(f"trajectory_anchors_1024.npy not found: {anchor_path}")
    anchor_sha = pack_io.sha256_file(anchor_path)
    if anchor_sha != EXPECTED_ANCHOR_SHA256:
        raise RuntimeError(
            f"trajectory_anchors_1024.npy SHA-256 mismatch: got {anchor_sha}, expected {EXPECTED_ANCHOR_SHA256}"
        )

    info: Dict[str, Any] = {
        "navsim_file": str(navsim_file),
        **repo_info,
        "rf_base_git_head": harness_git["head"],
        "rf_base_git_dirty": harness_git["dirty"],
        "resnet34_path": str(resnet34_path.resolve()),
        "resnet34_sha256": resnet_sha,
        "anchor_path": str(anchor_path.resolve()),
        "anchor_sha256": anchor_sha,
        "smoke_test": bool(smoke_test),
    }

    if not smoke_test:
        train_toks = pack_io.load_token_list(core_root / "splits" / "train_tokens.json")
        val_toks = pack_io.load_token_list(core_root / "splits" / "val_tokens.json")
        if len(train_toks) != EXPECTED_TRAIN_COUNT or len(val_toks) != EXPECTED_VAL_COUNT:
            raise RuntimeError(
                f"Split counts mismatch: got train={len(train_toks)}, val={len(val_toks)}; "
                f"expected {EXPECTED_TRAIN_COUNT}/{EXPECTED_VAL_COUNT}"
            )
        split_sha = pack_io.compute_split_sha256(train_toks, val_toks)
        if split_sha != EXPECTED_SPLIT_SHA256:
            raise RuntimeError(
                f"split_sha256 mismatch: got {split_sha}, expected {EXPECTED_SPLIT_SHA256}"
            )

        with pack_io.SQLiteRewardReader(reward_db) as r:
            meta = r.meta()
            row_count = r.count()
        proto = meta.get("protocol_version")
        if proto != EXPECTED_REWARD_PROTOCOL:
            raise RuntimeError(
                f"SQLite protocol_version mismatch: got {proto!r}, expected {EXPECTED_REWARD_PROTOCOL!r}"
            )
        if meta.get("anchor_sha256") != EXPECTED_ANCHOR_SHA256:
            raise RuntimeError(
                f"SQLite anchor_sha256 mismatch: got {meta.get('anchor_sha256')!r}, expected {EXPECTED_ANCHOR_SHA256!r}"
            )
        if int(meta.get("token_count", "-1")) != EXPECTED_TOTAL_COUNT or row_count != EXPECTED_TOTAL_COUNT:
            raise RuntimeError(
                f"SQLite token_count mismatch: meta={meta.get('token_count')}, rows={row_count}, expected {EXPECTED_TOTAL_COUNT}"
            )

        db_sha: Optional[str] = None
        if verify_reward_db_sha256:
            db_sha = pack_io.sha256_file(reward_db)
            if db_sha != EXPECTED_REWARD_DB_SHA256:
                raise RuntimeError(
                    f"SQLite file SHA-256 mismatch: got {db_sha}, expected {EXPECTED_REWARD_DB_SHA256}"
                )

        info.update(
            {
                "core_root": str(core_root.resolve()),
                "reward_db": str(reward_db.resolve()),
                "train_count": len(train_toks),
                "val_count": len(val_toks),
                "split_sha256": split_sha,
                "reward_protocol_version": proto,
                "reward_token_count": row_count,
                "reward_db_sha256": db_sha,
            }
        )

    return info


def assert_original_config_fidelity(cfg: RFWorldConfig) -> None:
    """Assert unpatched RFWorldConfig defaults match e7435529 configs/default.py 100%."""
    checks = [
        ("max_epochs", cfg.max_epochs == 100),
        ("weight_decay", cfg.weight_decay == 1e-4),
        ("optimizer_type", cfg.optimizer_type == "AdamW"),
        ("use_coslr_opt", cfg.use_coslr_opt is True),
        ("use_traj_offset", cfg.use_traj_offset is True),
        ("use_map_loss", cfg.use_map_loss is True),
        ("use_sim_reward", cfg.use_sim_reward is True),
        ("input_target", cfg.input_target is True),
        ("bev_semantic_weight", cfg.bev_semantic_weight == 8.0),
        ("fut_bev_semantic_weight", cfg.fut_bev_semantic_weight == 8.0),
        ("focal_loss_alpha", cfg.focal_loss_alpha == 0.5),
        ("focal_loss_gamma", cfg.focal_loss_gamma == 2.0),
        ("traj_offset_loss_weight", cfg.traj_offset_loss_weight == 1.0),
        ("offset_im_reward_weight", cfg.offset_im_reward_weight == 0.1),
        ("sim_ep_ranking_loss_weight", cfg.sim_ep_ranking_loss_weight == 1.0),
        ("sim_ep_ranking_margin", cfg.sim_ep_ranking_margin == 0.05),
        ("sim_loss_metric_weights", list(cfg.sim_loss_metric_weights) == [1, 1, 3, 1, 1]),
        ("random_future_supervision", cfg.random_future_supervision is True),
        ("future_supervision_sample_groups", cfg.future_supervision_sample_groups == [[0, 1, 2, 3], [4, 5, 6, 7]]),
        ("future_supervision_num_per_group", cfg.future_supervision_num_per_group == [4, 4]),
        ("future_supervision_weights", list(cfg.future_supervision_weights) == [1, 1, 1, 1, 1, 1, 1, 1]),
        ("num_bounding_boxes", cfg.num_bounding_boxes == 30),
        ("no_use_agent_loss_attr", not hasattr(cfg, "use_agent_loss")),
        ("no_agent_class_weight_attr", not hasattr(cfg, "agent_class_weight")),
        ("no_agent_box_weight_attr", not hasattr(cfg, "agent_box_weight")),
        ("no_use_future_valid_mask_attr", not hasattr(cfg, "use_future_valid_mask")),
    ]
    failed = [name for name, ok in checks if not ok]
    if failed:
        raise RuntimeError(f"RFWorldConfig fidelity check failed on: {failed}")


def verify_snapshot_reload_with_unpatched_agent(
    snapshot_path: Path,
    resnet34_path: Path,
    anchor_path: Path,
    agent_factory=RFWorldAgent,
) -> Dict[str, Any]:
    """Reload using the training factory and the unpatched RFWorldAgent.initialize()."""
    if not snapshot_path.is_file():
        raise FileNotFoundError(f"Snapshot checkpoint not found for reload check: {snapshot_path}")

    cfg = RFWorldConfig(sim_reward_dict_path=None)
    cfg.resnet34_path = str(resnet34_path.resolve())
    cfg.cluster_file_path = str(anchor_path.resolve())
    reloaded = agent_factory(
        config=cfg,
        trajectory_sampling=cfg.trajectory_sampling,
        lr=1e-4,
        checkpoint_path=str(snapshot_path),
        slice_indices=[0, 1, 2, 3],
        resume_from_checkpoint=False,
    )
    return initialize_checked(reloaded, snapshot_path, anchor_path.resolve())


def build_dataloader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    prefetch_factor: int = 2,
) -> DataLoader:
    kwargs: Dict[str, Any] = {
        "batch_size": int(batch_size),
        "shuffle": bool(shuffle),
        "num_workers": int(num_workers),
        "pin_memory": bool(pin_memory),
        "drop_last": False,
    }
    if int(num_workers) > 0:
        kwargs["prefetch_factor"] = int(prefetch_factor)
        kwargs["persistent_workers"] = True
    else:
        kwargs["persistent_workers"] = False
    return DataLoader(dataset, **kwargs)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Sharded training entrypoint for unpatched original RFWorld (e7435529)."
    )
    p.add_argument("--rfworld-repo", type=Path, default=DEFAULT_RFWORLD_REPO)
    p.add_argument("--kit-dir", type=Path, default=DEFAULT_KIT_DIR)
    p.add_argument("--core-root", type=Path, default=DEFAULT_CORE_ROOT)
    p.add_argument("--reward-db", type=Path, default=DEFAULT_REWARD_DB)
    p.add_argument("--resnet34-path", type=Path, default=DEFAULT_RESNET34_PATH)
    p.add_argument("--anchor-path", type=Path, default=DEFAULT_ANCHOR_PATH)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)

    p.add_argument("--seed", type=int, default=1, help="Original RFWorld seed=1")
    p.add_argument("--batch-size", type=int, default=16, help="Original RFWorld batch_size=16")
    p.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="Trainer max_epochs (default: 50 for real training, 2 for --smoke-test)",
    )
    p.add_argument(
        "--check-val-every-n-epoch",
        type=int,
        default=None,
        help="Validation cadence (default: 5 for real training, 1 for --smoke-test)",
    )
    p.add_argument(
        "--save-weights-every-n-epochs",
        type=int,
        default=None,
        help="Weights-only epoch snapshot interval (default: 5 for real training, 1 for --smoke-test)",
    )
    p.add_argument(
        "--snapshot-step",
        type=int,
        default=None,
        help="One-shot idempotent weights-only snapshot global_step (default: 146300 real, 3 smoke; 0 disables)",
    )
    p.add_argument(
        "--verify-snapshot-reload",
        action="store_true",
        help="After fit, verify the one-shot snapshot reloads cleanly via unpatched RFWorldAgent.initialize() (auto-enabled in --smoke-test)",
    )
    p.add_argument("--num-workers", type=int, default=4, help="DataLoader workers for real sharded training (default 4)")
    p.add_argument(
        "--limit-train-batches",
        type=parse_limit_batches,
        default=1.0,
        help="Limit train batches per epoch (int batch count or float fraction in [0,1]; default 1.0)",
    )
    p.add_argument(
        "--limit-val-batches",
        type=parse_limit_batches,
        default=None,
        help="Limit val batches per validation epoch (int batch count or float fraction in [0,1]; default 1.0)",
    )
    p.add_argument("--no-pin-memory", action="store_true", help="Disable DataLoader pin_memory")
    p.add_argument("--skip-val", action="store_true", help="Set limit_val_batches=0")
    p.add_argument(
        "--verify-reward-db-sha256",
        action="store_true",
        help="Also verify full 2.81 GiB reward SQLite file SHA-256 at startup",
    )
    resume = p.add_mutually_exclusive_group()
    resume.add_argument("--resume", action="store_true", help="Require <output-dir>/checkpoints/last.ckpt")
    resume.add_argument("--resume-ckpt", type=Path, default=None, help="Explicit full checkpoint to resume from")
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run 32-train / 16-val synthetic smoke test (default 2 epochs -> 4 steps; supports --max-epochs 3 --resume)",
    )
    p.add_argument(
        "--accelerator",
        choices=("gpu", "cpu"),
        default="gpu",
        help="Training accelerator ('cpu' allowed ONLY together with --smoke-test)",
    )
    return p


def resolve_resume_path(output_dir: Path, resume: bool, explicit: Optional[Path]) -> Optional[Path]:
    if resume or explicit is not None:
        path = explicit.expanduser().resolve() if explicit is not None else output_dir / "checkpoints" / "last.ckpt"
        if not path.is_file():
            raise FileNotFoundError(f"Requested resume checkpoint does not exist: {path}")
        return path
    # Launchers may create an empty checkpoints/ or redirect stdout before Python starts.
    if any((output_dir / p).exists() for p in ("resolved_config.json", "metrics.jsonl", "lightning_logs")) or any(
        (output_dir / "checkpoints").glob("*")
    ):
        raise FileExistsError(f"Training artifacts already exist in {output_dir}. Use --resume to continue.")
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    return run_training(build_parser().parse_args(argv))


def run_training(
    args: argparse.Namespace,
    *,
    agent_factory=RFWorldAgent,
    dataset_factory=OriginalShardedRFWorldDataset,
    synthetic_factory=SyntheticOriginalRFWorldDataset,
    active_loss_keys=ACTIVE_LOSS_KEYS,
    experiment=None,
    extra_callbacks=(),
) -> int:
    """Share startup, optimizer, validation and checkpoint policy with external adapters."""

    if args.accelerator == "cpu" and not args.smoke_test:
        raise ValueError("--accelerator cpu is ONLY permitted together with --smoke-test")

    output_dir = args.output_dir.expanduser().resolve()
    resume_path = resolve_resume_path(output_dir, args.resume, args.resume_ckpt)
    ckpt_dir = output_dir / "checkpoints"

    # 1. Hard startup invariants
    inv = verify_startup_invariants(
        rfworld_repo=args.rfworld_repo,
        resnet34_path=args.resnet34_path,
        anchor_path=args.anchor_path,
        core_root=args.core_root,
        reward_db=args.reward_db,
        smoke_test=args.smoke_test,
        verify_reward_db_sha256=args.verify_reward_db_sha256,
    )
    LOGGER.info("Startup invariants PASS: %s", json.dumps(inv, ensure_ascii=False))

    # 2. Exact original global seed BEFORE building agent (matches run_rfworld_training.py:75,80)
    LOGGER.info("Global Seed set to %d", args.seed)
    pl.seed_everything(int(args.seed), workers=True)

    # 3. Instantiate unpatched RFWorldConfig + RFWorldAgent + OriginalRFWorldLightningModule
    cfg = RFWorldConfig(sim_reward_dict_path=None)
    cfg.resnet34_path = str(args.resnet34_path.expanduser().resolve())
    cfg.cluster_file_path = str(args.anchor_path.expanduser().resolve())
    assert_original_config_fidelity(cfg)

    agent = agent_factory(
        config=cfg,
        trajectory_sampling=cfg.trajectory_sampling,
        lr=1e-4,
        checkpoint_path=None,
        slice_indices=[0, 1, 2, 3],
        resume_from_checkpoint=False,
    )
    lightning_module = OriginalRFWorldLightningModule(agent=agent, active_loss_keys=active_loss_keys)

    # 4. Resolve epoch / cadence / snapshot settings & build datasets
    if args.smoke_test:
        anchors = np.load(args.anchor_path)
        train_data: Dataset = synthetic_factory(32, anchors, seed_offset=1000)
        val_data: Dataset = synthetic_factory(16, anchors, seed_offset=2000)
        num_workers = 0
        max_epochs = int(args.max_epochs) if args.max_epochs is not None else 2
        check_val_every = int(args.check_val_every_n_epoch) if args.check_val_every_n_epoch is not None else 1
        weights_every = (
            int(args.save_weights_every_n_epochs) if args.save_weights_every_n_epochs is not None else 1
        )
        snapshot_step = int(args.snapshot_step) if args.snapshot_step is not None else 3
    else:
        train_data = dataset_factory(
            core_root=args.core_root,
            reward_db=args.reward_db,
            mode="train",
            num_bounding_boxes=cfg.num_bounding_boxes,
            expected_anchor_sha256=EXPECTED_ANCHOR_SHA256,
            verify_tokens=True,
        )
        val_data = dataset_factory(
            core_root=args.core_root,
            reward_db=args.reward_db,
            mode="val",
            num_bounding_boxes=cfg.num_bounding_boxes,
            expected_anchor_sha256=EXPECTED_ANCHOR_SHA256,
            verify_tokens=True,
        )
        num_workers = int(args.num_workers)
        max_epochs = int(args.max_epochs) if args.max_epochs is not None else 50
        check_val_every = int(args.check_val_every_n_epoch) if args.check_val_every_n_epoch is not None else 5
        weights_every = (
            int(args.save_weights_every_n_epochs) if args.save_weights_every_n_epochs is not None else 5
        )
        snapshot_step = int(args.snapshot_step) if args.snapshot_step is not None else 146300

    limit_train_batches: Union[int, float] = args.limit_train_batches
    if args.skip_val:
        limit_val_batches: Union[int, float] = 0
    elif args.limit_val_batches is not None:
        limit_val_batches = args.limit_val_batches
    else:
        limit_val_batches = 1.0

    pin_memory = (not args.no_pin_memory) and (args.accelerator == "gpu")
    precision = "16-mixed" if args.accelerator == "gpu" else "32-true"

    train_loader = build_dataloader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=2,
    )
    val_loader = build_dataloader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=2,
    )
    LOGGER.info(
        "Datasets ready | train=%d (%d batches) | val=%d (%d batches) | num_workers=%d | "
        "max_epochs=%d | check_val_every=%d | weights_every=%d | snapshot_step=%d | "
        "limit_train=%s | limit_val=%s",
        len(train_data),
        len(train_loader),
        len(val_data),
        len(val_loader),
        num_workers,
        max_epochs,
        check_val_every,
        weights_every,
        snapshot_step,
        limit_train_batches,
        limit_val_batches,
    )

    # 5. Reject an invalid resume before overwriting the previous configuration.
    snapshot_cb = OneShotStepWeightsSnapshotCallback(ckpt_dir=ckpt_dir, target_step=snapshot_step)
    if resume_path is not None:
        if experiment is not None:
            previous = json.loads((output_dir / "resolved_config.json").read_text(encoding="utf-8"))
            if previous.get("experiment") != experiment:
                raise RuntimeError("Resume experiment, supervision settings or input data differ")
        snapshot_cb.prepare_resume(resume_path, lightning_module)
        LOGGER.info("Resuming run %s from %s", snapshot_cb.run_id, resume_path)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 6. Write resolved_config.json BEFORE training starts
    resolved = {
        "run_id": snapshot_cb.run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "invariants": inv,
        "seed": int(args.seed),
        "batch_size": int(args.batch_size),
        "drop_last": False,
        "max_epochs": max_epochs,
        "scheduler_epochs": int(agent.max_epochs),
        "warmup_epochs": 3,
        "lr": float(agent._lr),
        "min_lr": float(agent.min_lr),
        "weight_decay": float(cfg.weight_decay),
        "optimizer_type": cfg.optimizer_type,
        "precision": precision,
        "accelerator": args.accelerator,
        "devices": 1,
        "strategy": "auto",
        "gradient_clip_val": 1.0,
        "gradient_clip_algorithm": "norm",
        "check_val_every_n_epoch": check_val_every,
        "limit_train_batches": limit_train_batches,
        "limit_val_batches": limit_val_batches,
        "num_sanity_val_steps": 0,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
        "save_weights_every_n_epochs": weights_every,
        "snapshot_step": snapshot_step,
        "output_dir": str(output_dir),
        "resume_ckpt": str(resume_path) if resume_path else None,
        "state_dict_tensor_count": len(lightning_module.state_dict()),
        "torch_version": str(torch.__version__),
        "pl_version": str(pl.__version__),
        "gpu_name": torch.cuda.get_device_name(0) if (args.accelerator == "gpu" and torch.cuda.is_available()) else None,
    }
    if experiment is not None:
        resolved["experiment"] = experiment
    pack_io.atomic_write_json(output_dir / "resolved_config.json", resolved)

    # 7. Bounded checkpoints (~3.4 GiB total for 50 epochs) + one-shot step snapshot + JSONL audit callback
    last_ckpt_cb = rolling_checkpoint(ckpt_dir)
    weights_ckpt_cb = weights_epoch_checkpoint(ckpt_dir, weights_every)
    metrics_cb = MetricsAndGuardCallback(output_dir / "metrics.jsonl", args.batch_size, active_loss_keys)

    trainer = pl.Trainer(
        default_root_dir=str(output_dir),
        accelerator=args.accelerator,
        devices=1,
        strategy="auto",
        precision=precision,
        max_epochs=max_epochs,
        gradient_clip_val=1.0,
        gradient_clip_algorithm="norm",
        check_val_every_n_epoch=check_val_every,
        limit_train_batches=limit_train_batches,
        limit_val_batches=limit_val_batches,
        num_sanity_val_steps=0,
        callbacks=[last_ckpt_cb, weights_ckpt_cb, snapshot_cb, metrics_cb, *extra_callbacks],
    )

    t0 = time.perf_counter()
    try:
        trainer.fit(
            model=lightning_module,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
            ckpt_path=str(resume_path) if resume_path else None,
        )
    finally:
        if hasattr(train_data, "close"):
            train_data.close()
        if hasattr(val_data, "close"):
            val_data.close()

    snapshot_cb.verify(trainer.global_step, lightning_module)
    if (args.smoke_test or args.verify_snapshot_reload) and 0 < snapshot_step <= trainer.global_step:
        reload_info = verify_snapshot_reload_with_unpatched_agent(
            snapshot_path=snapshot_cb.snapshot_path,
            resnet34_path=args.resnet34_path,
            anchor_path=args.anchor_path,
            agent_factory=agent_factory,
        )
        LOGGER.info("Snapshot reload verification PASS: %s", json.dumps(reload_info, ensure_ascii=False))

    total_sec = time.perf_counter() - t0
    LOGGER.info(
        "Training complete | epochs=%d | global_step=%d | wall=%.1fs | ckpt_dir=%s",
        trainer.current_epoch,
        trainer.global_step,
        total_sec,
        ckpt_dir,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
