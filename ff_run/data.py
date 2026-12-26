"""Read separate ff_sparse_v1 shards by token. Never load semantic or echo labels."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from kit import pack_io


def read_ff(record):
    """Decode the G2 little-endian Free and Occupied planes without collapsing missing slots."""
    bits, readable = record["ff_2bit"], record["readable_mask"]
    if bits.dtype != np.uint8 or bits.shape != (9, 8192):
        raise ValueError("Expected uint8 FF bit planes [9,8192]")
    if readable.shape != (9,) or not np.isin(readable, [0, 1]).all() or not readable[0]:
        raise ValueError("Invalid readable_mask or missing current scan")
    if bits[readable == 0].any():
        raise ValueError("Missing scans must have zero FF bit planes")
    planes = np.unpackbits(bits, axis=-1, bitorder="little").reshape(9, 2, 128, 256)
    free, occupied = planes[:, 0], planes[:, 1]
    if np.any(free & occupied):
        raise ValueError("Conflicting Free and Occupied bits")
    return occupied.astype(np.int8) - free.astype(np.int8), readable.astype(bool)


def open_ff_package(root: Path, core: Path, anchor_sha: str):
    """Verify once before constructing loaders. Both splits can share the immutable index."""
    pack_io.verify_manifest(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))
    if (manifest["package_type"], manifest["version"]) != ("ff", "ff_sparse_v1"):
        raise ValueError("Expected an ff_sparse_v1 package")
    splits = []
    for name in ("train_tokens.json", "val_tokens.json"):
        tokens = pack_io.load_token_list(core / "splits" / name)
        if tokens != pack_io.load_token_list(root / "splits" / name):
            raise ValueError(f"FF/core ordered split mismatch: {name}")
        splits.append(tokens)
    if set(splits[0]).intersection(splits[1]):
        raise ValueError("Train and validation tokens overlap")
    split_sha = pack_io.compute_split_sha256(*splits)
    core_manifest = json.loads((core / "manifest.json").read_text(encoding="utf-8-sig"))
    for meta in (manifest, core_manifest):
        if meta["anchor_sha256"] != anchor_sha or meta["split_sha256"] != split_sha:
            raise ValueError("FF/core anchor or split mismatch")
    shards = pack_io.PackShardSet(root / "ff", "shard_*.pack")
    if set(shards.tokens) != set(splits[0] + splits[1]):
        shards.close()
        raise ValueError("FF shard token set differs from core splits")
    return shards


class FFShardedDataset(Dataset):
    """Wrap E0 public targets only. The model still learns candidate offsets."""
    def __init__(self, inner, shards, num_bounding_boxes=30):
        if inner.opened_domains != ("features", "trajectories", "rewards") or not inner.return_token:
            raise ValueError("Expected a token-returning E0 train/val reader")
        self.inner = inner
        self.shards = shards
        self.num_bounding_boxes = num_bounding_boxes
        self.opened_domains = (*inner.opened_domains, "ff")

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, index):
        token, features, targets = self.inner[index]
        state, readable = read_ff(self.shards.read(token))
        targets["ff_state"] = torch.from_numpy(state)
        targets["ff_readable_mask"] = torch.from_numpy(readable)
        targets["agent_states"] = torch.zeros(self.num_bounding_boxes, 5)
        targets["agent_labels"] = torch.zeros(self.num_bounding_boxes, dtype=torch.bool)
        return features, targets

    def close(self):
        self.inner.close()
        self.shards.close()
