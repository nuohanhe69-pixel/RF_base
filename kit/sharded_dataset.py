#!/usr/bin/env python3
"""Zero-pickle sharded PyTorch Dataset for RFWorld P0/P1/P2 training, validation, and inference.

Directly reads:
- ``features/*.pack`` (+ ``.idx.json``) via ``pack_io.PackShardSet``
- ``targets/trajectories_*.pack`` via ``pack_io.PackShardSet`` (train/val only)
- ``targets/pdm_scores_1024.sqlite`` via per-worker read-only ``pack_io.SQLiteRewardReader`` (train/val only)
- ``semantic/*.pack`` via ``pack_io.PackShardSet`` (E3/E1 train/val only; NEVER for E0 or infer)
- ``echo/*.pack`` via ``pack_io.PackShardSet`` (G1 train/val only; NEVER in model features or infer)
- Ordered ``splits/{train,val}_tokens.json``

Completely bypasses RFWorld's legacy ``formatted_pdm_score_1024.npy`` (~4-7 GB/copy RAM)
and per-scene gzip-pickle ``CacheOnlyDataset`` / ``Dataset`` / ``SceneLoader``.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import pack_io  # noqa: E402


VALID_MODES: Tuple[str, ...] = ("train", "val", "infer")
VALID_ARMS: Tuple[str, ...] = ("E0", "E3", "E1", "G1")


def camera_uint8_to_tensor(camera_hwc_u8: np.ndarray) -> torch.Tensor:
    """Convert uint8[256, 1024, 3] stitched camera image to float32[3, 256, 1024] in [0, 1].

    Bit-for-bit identical to RFWorld's ``torchvision.transforms.ToTensor()`` on a
    uint8 HWC numpy array (no ImageNet mean/std normalization).
    """
    arr = np.asarray(camera_hwc_u8)
    if arr.dtype != np.uint8 or arr.shape != (256, 1024, 3):
        raise ValueError(
            f"Expected camera_feature uint8(256, 1024, 3), got {arr.dtype}{arr.shape}"
        )
    return (
        torch.from_numpy(np.ascontiguousarray(arr))
        .permute(2, 0, 1)
        .contiguous()
        .to(dtype=torch.float32)
        .div(255.0)
    )


def lidar_uint8_to_tensor(
    lidar_u8: np.ndarray, hist_max_per_pixel: float = 5.0
) -> torch.Tensor:
    """Convert raw truncated LiDAR counts uint8[4, 1, 256, 256] to float32 / 5.0."""
    arr = np.asarray(lidar_u8)
    if arr.dtype != np.uint8 or arr.shape != (4, 1, 256, 256):
        raise ValueError(
            f"Expected lidar_feature uint8(4, 1, 256, 256), got {arr.dtype}{arr.shape}"
        )
    return (
        torch.from_numpy(np.ascontiguousarray(arr))
        .to(dtype=torch.float32)
        .div(float(hist_max_per_pixel))
    )


class _DeterministicWorkerInit:
    """Top-level picklable worker_init_fn compatible with fork, spawn, and forkserver."""

    def __init__(self, base_seed: int) -> None:
        self.base_seed = int(base_seed)

    def __call__(self, worker_id: int) -> None:
        worker_seed = (self.base_seed + int(worker_id)) % (2**32)
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)


def make_worker_init_fn(base_seed: int) -> Callable[[int], None]:
    """Deterministic picklable worker seeding compatible with fork and spawn."""
    return _DeterministicWorkerInit(base_seed)


class ShardedRFWorldDataset(Dataset):
    """Sharded zero-pickle dataset matching RFWorld e7435529 + rfworld_fixed_anchors.patch.

    Contract
    --------
    - ``mode="train"`` or ``mode="val"``:
      ``__getitem__(idx)`` returns ``(features, targets)`` (or ``(token, features, targets)``
      when ``return_token=True``), matching ``AgentLightningModule._step``.
    - ``mode="infer"``:
      Strictly refuses to open ``targets/``, ``semantic/``, or ``echo/``.
      ``__getitem__(idx)`` returns ``features`` (or ``(token, features)`` when
      ``return_token=True``).

    Feature dict keys (all modes, exact match with ``RFWorldFeatureBuilder``)
    ------------------------------------------------------------------------
    - ``camera_feature``: float32[3, 256, 1024] in [0, 1]
    - ``lidar_feature``: float32[1, 256, 256] (current frame restored from ``[-1]``)
    - ``lidar_feature_seq``: float32[4, 1, 256, 256] (``uint8 / 5.0``)
    - ``ego_poses_seq``: float32[4, 3]
    - ``status_feature``: float32[8] (current frame restored from ``[-1]``)
    - ``ego_status_seq``: float32[4, 8]

    Target dict keys (train/val only, arm-scoped)
    ---------------------------------------------
    - Common (E0, E3, E1, G1):
      - ``trajectory``: float32[1, 8, 3]
      - ``sim_reward``: float32[1, 5, 1024] in exact ``[NC, DAC, EP, TTC, Comfort]`` order
    - Arm ``E0``: common targets ONLY (semantic/ and echo/ are NEVER opened).
    - Arm ``E3``: adds ``bev_semantic_map`` int64[128, 256],
      ``future_semantic_maps_seq`` int64[8, 128, 256],
      ``fut_valid_mask`` uint8[8], ``future_valid_ratios_seq`` float32[8].
    - Arm ``E1``: adds ONLY current ``bev_semantic_map`` int64[128, 256]
      (future semantic maps are NOT exposed).
    - Arm ``G1``: adds ``echo_4bit`` uint8[9, 16384], ``echo_rel_poses`` float32[9, 4, 4],
      ``echo_timestamps_us`` int64[9], ``echo_readable_mask`` bool[9]
      (optionally unpacked counts/ego masks if ``unpack_echo=True``).
      Echo tensors are STRICTLY in ``targets`` and NEVER in ``features``.
    """

    def __init__(
        self,
        package_root: Optional[Union[str, Path]] = None,
        *,
        mode: str = "train",
        arm: str = "E0",
        tokens_file: Optional[Union[str, Path]] = None,
        tokens: Optional[Sequence[str]] = None,
        features_dir: Optional[Union[str, Path]] = None,
        targets_dir: Optional[Union[str, Path]] = None,
        reward_db: Optional[Union[str, Path]] = None,
        semantic_dir: Optional[Union[str, Path]] = None,
        echo_dir: Optional[Union[str, Path]] = None,
        expected_anchor_sha256: Optional[str] = None,
        hist_max_per_pixel: float = 5.0,
        return_token: bool = False,
        verify_tokens: bool = True,
        verify_magic: bool = True,
        unpack_echo: bool = False,
        echo_resolution: float = 0.25,
    ) -> None:
        super().__init__()
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
        if arm not in VALID_ARMS:
            raise ValueError(f"arm must be one of {VALID_ARMS}, got {arm!r}")

        self.mode = mode
        self.arm = arm
        self.hist_max_per_pixel = float(hist_max_per_pixel)
        self.return_token = bool(return_token)
        self.unpack_echo = bool(unpack_echo)
        self.echo_resolution = float(echo_resolution)
        if self.echo_resolution not in (0.25, 0.5):
            raise ValueError(f"echo_resolution must be 0.25 or 0.5, got {echo_resolution}")

        # Strict inference isolation: refuse any target/semantic/echo inputs in infer mode.
        if self.mode == "infer":
            forbidden = {
                "targets_dir": targets_dir,
                "reward_db": reward_db,
                "semantic_dir": semantic_dir,
                "echo_dir": echo_dir,
            }
            supplied = [k for k, v in forbidden.items() if v is not None]
            if supplied:
                raise ValueError(
                    f"mode='infer' strictly refuses target/semantic/echo paths; got {supplied}"
                )

        # Strict arm isolation: E0 must never receive semantic_dir or echo_dir.
        if self.mode != "infer" and self.arm == "E0":
            if semantic_dir is not None or echo_dir is not None:
                raise ValueError(
                    "arm='E0' strictly refuses semantic_dir and echo_dir (no auxiliary targets)"
                )
        if self.mode != "infer" and self.arm in ("E3", "E1") and echo_dir is not None:
            raise ValueError(f"arm={self.arm!r} must not open echo_dir")
        if self.mode != "infer" and self.arm == "G1" and semantic_dir is not None:
            raise ValueError("arm='G1' must not open semantic_dir")

        root = Path(package_root).resolve() if package_root is not None else None
        self.package_root = root

        # 1. Load frozen ordered tokens (never blind row-number matching).
        if tokens is not None and tokens_file is not None:
            raise ValueError("Specify either tokens or tokens_file, not both")
        if tokens is not None:
            tok_list = [str(t) for t in tokens]
            if not tok_list or len(set(tok_list)) != len(tok_list):
                raise ValueError("Explicit tokens must be a non-empty unique sequence")
            self.tokens: List[str] = tok_list
            self.tokens_file: Optional[Path] = None
        else:
            if tokens_file is None:
                if root is None:
                    raise ValueError("Provide tokens_file/tokens or package_root")
                split_name = "train_tokens.json" if self.mode == "train" else "val_tokens.json"
                tokens_file = root / "splits" / split_name
            self.tokens_file = Path(tokens_file).resolve()
            self.tokens = pack_io.load_token_list(self.tokens_file)

        # 2. Open features shards (always required).
        feat_path = Path(features_dir).resolve() if features_dir is not None else (
            (root / "features") if root is not None else None
        )
        if feat_path is None:
            raise ValueError("Provide features_dir or package_root")
        self._features_shards: pack_io.PackShardSet = pack_io.PackShardSet(
            feat_path, pattern="*.pack", verify_magic=verify_magic
        )
        opened: List[str] = ["features"]

        # 3. Initialize optional readers strictly to None first.
        self._traj_shards: Optional[pack_io.PackShardSet] = None
        self._reward_reader: Optional[pack_io.SQLiteRewardReader] = None
        self._semantic_shards: Optional[pack_io.PackShardSet] = None
        self._echo_shards: Optional[pack_io.PackShardSet] = None

        if self.mode in ("train", "val"):
            tgt_path = Path(targets_dir).resolve() if targets_dir is not None else (
                (root / "targets") if root is not None else None
            )
            if tgt_path is None:
                raise ValueError("Provide targets_dir or package_root for train/val mode")
            self._traj_shards = pack_io.PackShardSet(
                tgt_path, pattern="trajectories_*.pack", verify_magic=verify_magic
            )
            opened.append("trajectories")

            db_path = Path(reward_db).resolve() if reward_db is not None else (
                tgt_path / "pdm_scores_1024.sqlite"
            )
            self._reward_reader = pack_io.SQLiteRewardReader(db_path)
            opened.append("rewards")

            if self.arm in ("E3", "E1"):
                sem_path = Path(semantic_dir).resolve() if semantic_dir is not None else (
                    (root / "semantic") if root is not None else None
                )
                if sem_path is None:
                    raise ValueError(f"Provide semantic_dir or package_root for arm={self.arm!r}")
                self._semantic_shards = pack_io.PackShardSet(
                    sem_path, pattern="*.pack", verify_magic=verify_magic
                )
                opened.append("semantic")
            elif self.arm == "G1":
                ech_path = Path(echo_dir).resolve() if echo_dir is not None else (
                    (root / "echo") if root is not None else None
                )
                if ech_path is None:
                    raise ValueError("Provide echo_dir or package_root for arm='G1'")
                self._echo_shards = pack_io.PackShardSet(
                    ech_path, pattern="*.pack", verify_magic=verify_magic
                )
                opened.append("echo")

        self._opened_domains: Tuple[str, ...] = tuple(opened)

        if verify_tokens:
            self._verify_token_coverage(expected_anchor_sha256=expected_anchor_sha256)

        # Close any main-process SQLite connection opened during init verification so
        # DataLoader fork/spawn workers always open fresh per-PID read-only connections.
        if self._reward_reader is not None:
            self._reward_reader.close()

    @property
    def opened_domains(self) -> Tuple[str, ...]:
        """Tuple of data domains actually opened by this dataset instance."""
        return self._opened_domains

    def _verify_token_coverage(self, expected_anchor_sha256: Optional[str] = None) -> None:
        needed = set(self.tokens)

        missing_feat = needed - set(self._features_shards.tokens)
        if missing_feat:
            raise KeyError(
                f"features shards missing {len(missing_feat)} tokens, "
                f"e.g. {sorted(missing_feat)[:3]}"
            )

        if self._traj_shards is not None:
            missing_traj = needed - set(self._traj_shards.tokens)
            if missing_traj:
                raise KeyError(
                    f"trajectories shards missing {len(missing_traj)} tokens, "
                    f"e.g. {sorted(missing_traj)[:3]}"
                )

        if self._reward_reader is not None:
            meta = self._reward_reader.meta()
            if meta.get("protocol_version") != pack_io.REWARD_PROTOCOL:
                raise ValueError("Reward protocol mismatch. Rebuild with RFWorld scoring YAML (5 m).")
            if expected_anchor_sha256 is not None:
                got_sha = meta.get("anchor_sha256", "")
                if got_sha != expected_anchor_sha256:
                    raise ValueError(
                        f"SQLite reward DB anchor_sha256 mismatch: expected "
                        f"{expected_anchor_sha256}, got {got_sha}"
                    )
            db_tokens = set(self._reward_reader.tokens())
            missing_db = needed - db_tokens
            if missing_db:
                raise KeyError(
                    f"pdm_scores_1024.sqlite missing {len(missing_db)} tokens, "
                    f"e.g. {sorted(missing_db)[:3]}"
                )

        if self._semantic_shards is not None:
            missing_sem = needed - set(self._semantic_shards.tokens)
            if missing_sem:
                raise KeyError(
                    f"semantic shards missing {len(missing_sem)} tokens, "
                    f"e.g. {sorted(missing_sem)[:3]}"
                )

        if self._echo_shards is not None:
            missing_echo = needed - set(self._echo_shards.tokens)
            if missing_echo:
                raise KeyError(
                    f"echo shards missing {len(missing_echo)} tokens, "
                    f"e.g. {sorted(missing_echo)[:3]}"
                )

    def __len__(self) -> int:
        return len(self.tokens)

    def _load_features(self, token: str) -> Dict[str, torch.Tensor]:
        raw = self._features_shards.read(token)
        camera_t = camera_uint8_to_tensor(raw["camera_feature"])
        lidar_seq_t = lidar_uint8_to_tensor(raw["lidar_feature"], self.hist_max_per_pixel)
        lidar_cur_t = lidar_seq_t[-1].contiguous()  # [1, 256, 256]

        ego_poses_arr = np.ascontiguousarray(raw["ego_poses"], dtype=np.float32)
        if ego_poses_arr.shape != (4, 3):
            raise ValueError(f"Expected ego_poses (4, 3), got {ego_poses_arr.shape}")
        ego_poses_seq_t = torch.from_numpy(ego_poses_arr)

        status_arr = np.ascontiguousarray(raw["status_feature"], dtype=np.float32)
        if status_arr.shape != (4, 8):
            raise ValueError(f"Expected status_feature (4, 8), got {status_arr.shape}")
        ego_status_seq_t = torch.from_numpy(status_arr)
        status_cur_t = ego_status_seq_t[-1].contiguous()  # [8]

        return {
            "camera_feature": camera_t,
            "lidar_feature": lidar_cur_t,
            "lidar_feature_seq": lidar_seq_t,
            "ego_poses_seq": ego_poses_seq_t,
            "status_feature": status_cur_t,
            "ego_status_seq": ego_status_seq_t,
        }

    def _load_targets(self, token: str) -> Dict[str, torch.Tensor]:
        if self.mode == "infer":
            raise RuntimeError("Target access is strictly forbidden when mode='infer'")
        assert self._traj_shards is not None and self._reward_reader is not None

        traj_raw = self._traj_shards.read_field(token, "trajectory")
        traj_arr = np.ascontiguousarray(traj_raw, dtype=np.float32)
        if traj_arr.shape != (1, 8, 3):
            raise ValueError(f"Expected trajectory (1, 8, 3), got {traj_arr.shape}")

        sim_reward_arr = self._reward_reader.get_sim_reward(token)  # float32[1, 5, 1024]
        if sim_reward_arr.shape != (1, 5, pack_io.NUM_ANCHORS):
            raise ValueError(
                f"Expected sim_reward (1, 5, {pack_io.NUM_ANCHORS}), got {sim_reward_arr.shape}"
            )

        targets: Dict[str, torch.Tensor] = {
            "trajectory": torch.from_numpy(traj_arr),
            "sim_reward": torch.from_numpy(np.ascontiguousarray(sim_reward_arr, dtype=np.float32)),
        }

        if self.arm == "E0":
            return targets

        if self.arm == "E3":
            assert self._semantic_shards is not None
            sem_raw = self._semantic_shards.read(token)
            sem_9 = np.asarray(sem_raw["bev_semantic_map"], dtype=np.uint8)
            if sem_9.shape != (9, 128, 256):
                raise ValueError(f"Expected bev_semantic_map (9, 128, 256), got {sem_9.shape}")
            fut_mask = np.ascontiguousarray(sem_raw["fut_valid_mask"], dtype=np.uint8)
            fut_ratio = np.ascontiguousarray(sem_raw["fut_valid_ratio"], dtype=np.float32)
            targets["bev_semantic_map"] = torch.from_numpy(sem_9[0].astype(np.int64))
            targets["future_semantic_maps_seq"] = torch.from_numpy(sem_9[1:].astype(np.int64))
            targets["fut_valid_mask"] = torch.from_numpy(fut_mask)
            targets["future_valid_ratios_seq"] = torch.from_numpy(fut_ratio)
            return targets

        if self.arm == "E1":
            assert self._semantic_shards is not None
            sem_9 = np.asarray(
                self._semantic_shards.read_field(token, "bev_semantic_map"), dtype=np.uint8
            )
            if sem_9.shape != (9, 128, 256):
                raise ValueError(f"Expected bev_semantic_map (9, 128, 256), got {sem_9.shape}")
            # Current-only semantic supervision; future slices are deliberately omitted.
            targets["bev_semantic_map"] = torch.from_numpy(sem_9[0].astype(np.int64))
            return targets

        if self.arm == "G1":
            assert self._echo_shards is not None
            echo_raw = self._echo_shards.read(token)
            echo_4bit = np.ascontiguousarray(echo_raw["echo_4bit"], dtype=np.uint8)
            rel_poses = np.ascontiguousarray(echo_raw["rel_poses"], dtype=np.float32)
            timestamps_us = np.ascontiguousarray(echo_raw["timestamps_us"], dtype=np.int64)
            readable_mask = np.ascontiguousarray(echo_raw["readable_mask"], dtype=np.uint8)
            if echo_4bit.shape != (9, 16384):
                raise ValueError(f"Expected echo_4bit (9, 16384), got {echo_4bit.shape}")

            targets["echo_4bit"] = torch.from_numpy(echo_4bit)
            targets["echo_rel_poses"] = torch.from_numpy(rel_poses)
            targets["echo_timestamps_us"] = torch.from_numpy(timestamps_us)
            targets["echo_readable_mask"] = torch.from_numpy(readable_mask != 0)

            if self.unpack_echo:
                highs, lows, ego_masks = [], [], []
                for t in range(9):
                    h_t, l_t = pack_io.unpack_echo_4bit(echo_4bit[t])
                    if self.echo_resolution == 0.5:
                        h_t = pack_io.coarsen_echo_counts(h_t)
                        l_t = pack_io.coarsen_echo_counts(l_t)
                    m_t = pack_io.compute_echo_ego_mask(rel_poses[t], resolution=self.echo_resolution)
                    highs.append(h_t)
                    lows.append(l_t)
                    ego_masks.append(m_t)
                targets["echo_high_counts"] = torch.from_numpy(np.stack(highs, axis=0))
                targets["echo_low_counts"] = torch.from_numpy(np.stack(lows, axis=0))
                targets["echo_ego_mask"] = torch.from_numpy(np.stack(ego_masks, axis=0))
            return targets

        raise AssertionError(f"Unhandled arm: {self.arm}")

    def __getitem__(
        self, idx: int
    ) -> Union[
        Dict[str, torch.Tensor],
        Tuple[str, Dict[str, torch.Tensor]],
        Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]],
        Tuple[str, Dict[str, torch.Tensor], Dict[str, torch.Tensor]],
    ]:
        token = self.tokens[idx]
        features = self._load_features(token)
        if self.mode == "infer":
            return (token, features) if self.return_token else features
        targets = self._load_targets(token)
        if self.return_token:
            return token, features, targets
        return features, targets

    def close(self) -> None:
        self._features_shards.close()
        if self._traj_shards is not None:
            self._traj_shards.close()
        if self._reward_reader is not None:
            self._reward_reader.close()
        if self._semantic_shards is not None:
            self._semantic_shards.close()
        if self._echo_shards is not None:
            self._echo_shards.close()

    def __enter__(self) -> "ShardedRFWorldDataset":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def build_sharded_dataloader(
    dataset: ShardedRFWorldDataset,
    *,
    batch_size: int = 16,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    prefetch_factor: Optional[int] = 2,
    persistent_workers: bool = False,
    drop_last: bool = False,
    seed: Optional[int] = None,
) -> DataLoader:
    """Construct a PyTorch DataLoader safely for both ``num_workers=0`` and ``num_workers>0``.

    Explicitly omits ``prefetch_factor`` and forces ``persistent_workers=False`` when
    ``num_workers == 0`` so PyTorch never raises a ``prefetch_factor`` ValueError.
    """
    num_workers = int(num_workers)
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")

    kwargs: Dict[str, Any] = {
        "batch_size": int(batch_size),
        "shuffle": bool(shuffle),
        "num_workers": num_workers,
        "pin_memory": bool(pin_memory),
        "drop_last": bool(drop_last),
    }

    if seed is not None:
        gen = torch.Generator()
        gen.manual_seed(int(seed))
        kwargs["generator"] = gen
        if num_workers > 0:
            kwargs["worker_init_fn"] = make_worker_init_fn(int(seed))

    if num_workers > 0:
        if prefetch_factor is not None:
            kwargs["prefetch_factor"] = int(prefetch_factor)
        kwargs["persistent_workers"] = bool(persistent_workers)
    else:
        # PyTorch raises ValueError if prefetch_factor or persistent_workers=True
        # is passed when num_workers == 0.
        kwargs["persistent_workers"] = False

    return DataLoader(dataset, **kwargs)
