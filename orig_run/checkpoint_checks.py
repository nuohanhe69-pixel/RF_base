"""Shared checks around the unmodified RFWorldAgent.initialize() loader."""

import hashlib
from pathlib import Path
from typing import Any, Dict, Mapping

import torch


EXPECTED_ANCHOR_SHA256 = "f656b335dd6fc914d8e0c2220b59a076a416ab6670df3f07127bc2fe1988ffcc"
ANCHOR_KEY = "agent.RFWorld_model.trajectory_anchors"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_model_state(
    actual: Mapping[str, torch.Tensor],
    expected: Mapping[str, torch.Tensor],
    *,
    external_anchors: bool = False,
) -> None:
    """Use the target model, not the incoming file, to determine the required keys."""
    missing = set(expected) - set(actual)
    if external_anchors:
        missing.discard(ANCHOR_KEY)
    extra = set(actual) - set(expected)
    if missing or extra:
        raise RuntimeError(f"Checkpoint keys differ: missing={sorted(missing)[:8]}, extra={sorted(extra)[:8]}")
    for key, tensor in actual.items():
        if not torch.is_tensor(tensor) or tensor.shape != expected[key].shape:
            raise RuntimeError(f"Invalid checkpoint tensor {key}, expected shape {tuple(expected[key].shape)}")
        if key == ANCHOR_KEY and not external_anchors and not torch.equal(tensor, expected[key].detach().cpu()):
            raise RuntimeError("Checkpoint anchors differ from the configured vocabulary")
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise RuntimeError(f"Non-finite checkpoint tensor {key}")


def initialize_checked(agent: torch.nn.Module, checkpoint_path: Path, anchor_path: Path) -> Dict[str, Any]:
    """Validate Lightning weights, then verify every tensor loaded by the upstream agent."""
    if file_sha256(anchor_path) != EXPECTED_ANCHOR_SHA256:
        raise RuntimeError(f"Unexpected 1024-anchor vocabulary: {anchor_path}")
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    raw = checkpoint.pop("state_dict")
    step, epoch = int(checkpoint.get("global_step", -1)), int(checkpoint.get("epoch", -1))
    del checkpoint  # Release optimizer buffers before the upstream loader reads the file again.
    expected = {"agent." + k: v for k, v in agent.state_dict().items()}
    check_model_state(raw, expected, external_anchors=True)
    agent.initialize()
    agent.eval()
    checked = 0
    for name, tensor in agent.state_dict().items():
        key = "agent." + name
        if key == ANCHOR_KEY:
            # RFWorld deliberately keeps the external vocabulary during initialization.
            continue
        if not torch.equal(tensor.detach().cpu(), raw[key]):
            raise RuntimeError(f"Checkpoint reload mismatch for {key}")
        checked += 1
    return {
        "snapshot_path": str(checkpoint_path),
        "raw_state_dict_keys": len(raw),
        "checked_tensors": checked,
        "max_abs_diff": 0.0,
        "global_step": step,
        "epoch": epoch,
    }
