"""Stream FF label coverage by split and horizon, without loading a model or semantic labels."""
import argparse
import json
from pathlib import Path

import numpy as np

from orig_run.checkpoint_checks import EXPECTED_ANCHOR_SHA256
from .data import open_ff_package, pack_io, read_ff


def coverage(tokens, shards):
    counts = np.zeros((9, 4), dtype=np.int64)
    for token in tokens:
        state, readable = read_ff(shards.read(token))
        known = np.count_nonzero(state, axis=(1, 2))
        occupied = np.count_nonzero(state == 1, axis=(1, 2))
        counts += np.stack((readable, known > 0, known, occupied), axis=1)
    rows = []
    for k, (readable, nonempty, known, occupied) in enumerate(counts.tolist()):
        rows.append(dict(seconds=k * .5, samples=len(tokens), readable=readable,
                         readable_rate=readable / len(tokens), readable_empty=readable - nonempty,
                         known=known, occupied=occupied, prevalence=occupied / known if known else None))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-root", required=True, type=Path)
    parser.add_argument("--ff-root", required=True, type=Path)
    args = parser.parse_args()
    report = {"ff_manifest_sha256": pack_io.sha256_file(args.ff_root / "manifest.json")}
    with open_ff_package(args.ff_root, args.core_root, EXPECTED_ANCHOR_SHA256) as shards:
        for split in ("train", "val"):
            tokens = pack_io.load_token_list(args.core_root / "splits" / f"{split}_tokens.json")
            report[split] = coverage(tokens, shards)
    print(json.dumps(report, indent=2))
    if any(not row["known"] for split in ("train", "val") for row in report[split]):
        raise SystemExit("At least one entire horizon is unknown")


if __name__ == "__main__":
    main()
