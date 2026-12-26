"""Stream FF label coverage by split and horizon, without loading a model or semantic labels."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from orig_run.checkpoint_checks import EXPECTED_ANCHOR_SHA256
from .data import open_ff_package, pack_io, read_ff
from .loss import FFConfig, future_region


def _ratio(a, b):
    return a / b if b else None


def default_anchor_path() -> Path:
    rfw_root = Path(os.environ.get("RFW_ROOT") or "/home/hnh/rfworld_work")
    data_root = Path(os.environ.get("RFWORLD_DATA_ROOT") or (rfw_root / "dataset"))
    return data_root / "planning" / "trajectory_anchors_1024.npy"


def load_anchor_region(
    anchor_path: Path,
    kernel_size: int = FFConfig().ff_mask_kernel_size,
    expected_sha256: str = EXPECTED_ANCHOR_SHA256,
) -> np.ndarray:
    """Load the pinned 1024-anchor vocabulary and rasterize its fixed future region [8,128,256]."""
    path = Path(anchor_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Anchor vocabulary not found: {path} (pass --anchor-path)")
    if expected_sha256 is not None:
        actual_sha = pack_io.sha256_file(path)
        if actual_sha != expected_sha256:
            raise ValueError(
                f"Anchor vocabulary SHA-256 mismatch for {path}: "
                f"got {actual_sha}, expected {expected_sha256}"
            )
    anchors = np.load(path, allow_pickle=False)
    if not isinstance(anchors, np.ndarray):
        if hasattr(anchors, "close"):
            anchors.close()
        raise ValueError(f"Expected a single .npy array of [1024,8,3] anchors, got {type(anchors).__name__}")
    if not np.issubdtype(anchors.dtype, np.floating):
        raise ValueError(f"Expected floating-point trajectory anchors, got dtype={anchors.dtype}")
    if anchors.ndim != 3 or anchors.shape != (1024, 8, 3):
        raise ValueError(f"Expected [1024,8,3] trajectory anchors, got {anchors.shape}")
    if not np.isfinite(anchors).all():
        raise ValueError(f"Anchor vocabulary contains non-finite values: {path}")
    return future_region(torch.from_numpy(np.asarray(anchors, dtype=np.float32))[None], kernel_size)[0].numpy()


def coverage(tokens, shards, anchor_region=None):
    flat_idx = None
    if anchor_region is not None:
        region = np.asarray(anchor_region)
        if region.dtype != np.bool_ or region.shape != (8, 128, 256):
            raise ValueError(f"Expected bool anchor_region [8,128,256], got {region.dtype} {region.shape}")
        flat_idx = [np.flatnonzero(region[i]) for i in range(8)]

    counts = np.zeros((9, 4), dtype=np.int64)
    ar_counts = np.zeros((8, 4), dtype=np.int64) if flat_idx is not None else None
    samples = 0
    for token in tokens:
        samples += 1
        state, readable = read_ff(shards.read(token))
        known = np.count_nonzero(state, axis=(1, 2))
        occupied = np.count_nonzero(state == 1, axis=(1, 2))
        counts += np.stack((readable, known > 0, known, occupied), axis=1)
        if flat_idx is not None:
            fut = state[1:].reshape(8, -1)
            for i, idx in enumerate(flat_idx):
                if not readable[i + 1]:
                    continue
                cells = fut[i, idx]
                ar_known = int(np.count_nonzero(cells))
                ar_occ = int(np.count_nonzero(cells == 1))
                ar_counts[i, 0] += int(ar_known > 0)
                ar_counts[i, 1] += ar_known
                ar_counts[i, 2] += ar_occ
                ar_counts[i, 3] += int(ar_occ > 0)

    rows = []
    for k, (readable, nonempty, known, occupied) in enumerate(counts.tolist()):
        row = dict(
            seconds=k * .5,
            samples=samples,
            readable=readable,
            readable_rate=_ratio(readable, samples),
            readable_empty=readable - nonempty,
            known=known,
            known_per_sample=_ratio(known, samples),
            occupied=occupied,
            prevalence=_ratio(occupied, known),
        )
        if ar_counts is not None:
            if k == 0:
                row["anchor_region"] = None
            else:
                ar_nonempty, ar_known, ar_occupied, ar_occ_samples = ar_counts[k - 1].tolist()
                row["anchor_region"] = dict(
                    region_cells=len(flat_idx[k - 1]),
                    nonempty=ar_nonempty,
                    readable_empty=readable - ar_nonempty,
                    known=ar_known,
                    known_per_sample=_ratio(ar_known, samples),
                    known_per_readable=_ratio(ar_known, readable),
                    occupied=ar_occupied,
                    occupied_samples=ar_occ_samples,
                    prevalence=_ratio(ar_occupied, ar_known),
                )
        rows.append(row)
    return rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-root", required=True, type=Path)
    parser.add_argument("--ff-root", required=True, type=Path)
    parser.add_argument(
        "--anchor-path",
        type=Path,
        default=default_anchor_path(),
        help="Pinned 1024-anchor vocabulary for V1-B fixed anchor-region coverage",
    )
    parser.add_argument(
        "--kernel-size",
        type=int,
        default=FFConfig().ff_mask_kernel_size,
        help="Odd square dilation kernel size for future anchor region (default: 9)",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    ff_root = args.ff_root.expanduser().resolve()
    core_root = args.core_root.expanduser().resolve()
    anchor_path = args.anchor_path.expanduser().resolve()
    region = load_anchor_region(anchor_path, args.kernel_size, EXPECTED_ANCHOR_SHA256)
    report = {
        "ff_manifest_sha256": pack_io.sha256_file(ff_root / "manifest.json"),
        "anchor_path": str(anchor_path),
        "anchor_sha256": EXPECTED_ANCHOR_SHA256,
        "ff_mask_kernel_size": args.kernel_size,
    }
    with open_ff_package(ff_root, core_root, EXPECTED_ANCHOR_SHA256) as shards:
        for split in ("train", "val"):
            tokens = pack_io.load_token_list(core_root / "splits" / f"{split}_tokens.json")
            report[split] = coverage(tokens, shards, anchor_region=region)
    print(json.dumps(report, indent=2, allow_nan=False))
    if any(not row["known"] for split in ("train", "val") for row in report[split]):
        raise SystemExit("At least one entire horizon is unknown")
    if any(
        row["anchor_region"] is not None and not row["anchor_region"]["known"]
        for split in ("train", "val")
        for row in report[split]
    ):
        raise SystemExit("At least one entire horizon is unknown inside the anchor region")


if __name__ == "__main__":
    main()
