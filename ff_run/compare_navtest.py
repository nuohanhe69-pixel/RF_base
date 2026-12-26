"""Compare paired 1,024-candidate navtest runs, with log-cluster bootstrap intervals."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from orig_run.navtest_stream_utils import (
    METRIC_COLS, atomic_write_json, compute_navtest_manifest_sha256, validate_output_dir,
)


def load_scores(path):
    df = pd.read_csv(path, dtype={"token": str}, keep_default_na=False)
    df = df[df.token != "average"].set_index("token", verify_integrity=True)
    if df.empty or (df.index.str.strip() == "").any() or not df.valid.eq(True).all():
        raise ValueError(f"Empty or invalid scores in {path}")
    values = df[METRIC_COLS].astype(float)
    if not values.ge(0).all().all() or not values.le(1).all().all():
        raise ValueError(f"Expected finite metrics in [0,1] in {path}")
    return values


def read_run(root):
    frames = [load_scores(p).assign(log=p.stem) for p in sorted((root / "scores_1024").glob("*.csv"))]
    if not frames:
        raise ValueError(f"No log scores in {root}")
    scores = pd.concat(frames, verify_integrity=True).sort_index()
    final = root / "final_navtest_1024.csv"
    if final.is_file():
        pd.testing.assert_frame_equal(load_scores(final).sort_index(), scores[METRIC_COLS],
                                      check_exact=False, rtol=1e-10, atol=1e-12)
    return scores


def manifest_hash(scores):
    groups = {name: sorted(frame.index) for name, frame in scores.groupby("log")}
    return compute_navtest_manifest_sha256(groups)


def bootstrap(delta, logs, draws=5000, seed=1):
    # A sampled log contributes all its scenes, including its own denominator.
    group = delta.groupby(logs)
    totals = group.sum().to_numpy()
    counts = group.size().to_numpy()
    n = len(counts)
    rng = np.random.default_rng(seed)
    frequency = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    means = (frequency @ totals) / (frequency @ counts)[:, None]
    return np.percentile(means, (2.5, 97.5), axis=0).T


def compare(original, ff, output):
    output = validate_output_dir(output, (original, ff), label="comparison", reject_ancestors=True)
    a, b = [json.loads((root / "evaluation_manifest.json").read_text()) for root in (original, ff)]
    if "model" in a or b.get("model", {}).get("id") != "ff_v1b":
        raise ValueError("Expected original and FF V1-B manifests in that order")
    for key in ("schema", "anchor_sha256", "rfworld_tree_sha256", "scoring_config_sha256",
                "navtest_manifest_sha256", "candidate_counts"):
        if a[key] != b[key]:
            raise ValueError(f"Evaluation protocol mismatch: {key}")
    if 1024 not in a["candidate_counts"] or a["checkpoint_sha256"] == b["checkpoint_sha256"]:
        raise ValueError("Expected distinct checkpoints, both evaluated with 1024 candidates")
    left, right = read_run(original), read_run(ff)
    common = left.index.intersection(right.index)
    if not left.loc[common, "log"].equals(right.loc[common, "log"]):
        raise ValueError("Mismatched token to log assignment")
    complete = (len(left) == len(right) == len(common) == 12146
                and a["max_logs"] is None and b["max_logs"] is None)
    if complete and manifest_hash(left) != a["navtest_manifest_sha256"]:
        raise ValueError("Score files differ from the bound navtest token manifest")
    report = dict(complete=complete, paired=len(common),
                  only_original=left.index.difference(right.index).tolist(),
                  only_ff=right.index.difference(left.index).tolist(),
                  original_manifest=a, ff_manifest=b, metrics={})
    left, right = left.loc[common], right.loc[common]
    logs = left["log"]
    delta = (right[METRIC_COLS] - left[METRIC_COLS]) * 100
    if len(common):
        intervals = bootstrap(delta, logs) if logs.nunique() > 1 else [None] * len(METRIC_COLS)
        for key, ci in zip(METRIC_COLS, intervals):
            report["metrics"][key] = dict(original_pct=left[key].mean() * 100, ff_pct=right[key].mean() * 100,
                                          delta_pp=delta[key].mean(), ci95_pp=ci.tolist() if ci is not None else None)
    paired = pd.concat([logs, left[METRIC_COLS].add_prefix("original_"), right[METRIC_COLS].add_prefix("ff_"),
                        delta.add_prefix("delta_pp_")], axis=1)
    output.mkdir(parents=True, exist_ok=True)
    paired.to_csv(output / "paired_1024.csv")
    atomic_write_json(output / "comparison.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "ff", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    result = compare(**vars(parser.parse_args()))
    print(json.dumps({key: result[key] for key in ("complete", "paired", "metrics")}, indent=2))
    if not result["complete"]:
        raise SystemExit("Partial comparison only. See token differences in comparison.json")


if __name__ == "__main__":
    main()
