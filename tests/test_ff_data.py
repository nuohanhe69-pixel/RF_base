import contextlib
import io as stdlib_io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from ff_run import audit
from ff_run.audit import coverage, load_anchor_region
from ff_run.data import FFShardedDataset, open_ff_package, pack_io as io, read_ff
from ff_run.loss import future_region, masked_ff_bce
from ff_run.metrics import OccupancyMetrics

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kit"))
from sharded_dataset import ShardedRFWorldDataset


def record(value):
    y = np.zeros((9, 128, 256), np.int8)
    y[:, 0, 0] = value
    y[4] = 0
    bits = np.stack([y == -1, y == 1], 1).reshape(9, -1)
    return dict(ff_2bit=np.packbits(bits, axis=1, bitorder="little"),
                readable_mask=np.array([1, 1, 1, 1, 0, 1, 1, 1, 1], dtype=np.uint8))


class TestFFData(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.core, self.ff = Path(tmp.name) / "core", Path(tmp.name) / "ff"
        for root in [self.core, self.ff]:
            io.save_token_list(root / "splits/train_tokens.json", ["b", "a"])
            io.save_token_list(root / "splits/val_tokens.json", ["c"])
        for i, tok in enumerate("abc"):
            with io.PackWriter(self.ff / f"ff/shard_{i}.pack") as w:
                w.add(tok, record(1 if tok == "b" else -1))
        io.atomic_write_json(self.core / "manifest.json", self.seal())

    def seal(self):
        meta = io.generate_manifest(self.ff, "pilot", "ff_sparse_v1", "anchors")
        meta["package_type"] = "ff"
        io.atomic_write_json(self.ff / "manifest.json", meta)
        return meta

    def test_read_bits_and_reject_corruption(self):
        state, readable = read_ff(record(-1))
        self.assertEqual(state[:, 0, 0].tolist(), [-1] * 4 + [0] + [-1] * 4)
        self.assertFalse(readable[4])
        for error in ("current", "missing", "conflict"):
            r = record(-1)
            if error == "current":
                r["readable_mask"][0] = 0
            elif error == "missing":
                r["ff_2bit"][4, 0] = 1
            else:
                r["ff_2bit"][0, 4096] = 1
            with self.assertRaises(ValueError):
                read_ff(r)

    def test_split_and_anchor_binding(self):
        with self.assertRaisesRegex(ValueError, "anchor"):
            open_ff_package(self.ff, self.core, "wrong")
        io.save_token_list(self.core / "splits/train_tokens.json", ["a", "b"])
        with self.assertRaisesRegex(ValueError, "ordered split"):
            open_ff_package(self.ff, self.core, "anchors")

    def test_missing_or_duplicate_token_in_an_otherwise_sealed_package(self):
        for token in ("missing", "duplicate"):
            path = self.ff / "ff/shard_2.pack"
            for file in path.parent.glob("shard_2.*"):
                file.unlink()
            with io.PackWriter(path) as w:
                w.add("b" if token == "duplicate" else "new-token", record(1))
            self.seal()
            with self.assertRaises((ValueError, KeyError)):
                open_ff_package(self.ff, self.core, "anchors")

    def test_token_join_and_features_only_inference(self):
        with io.PackWriter(self.core / "features/f.pack", "features") as features, \
                io.PackWriter(self.core / "targets/trajectories_0.pack", "trajectories") as traj, \
                io.SQLiteRewardWriter(self.core / "targets/pdm_scores_1024.sqlite", "anchors") as db:
            for tok in "abc":
                features.add(tok, {k: np.zeros(shape, dt) for k, (dt, shape) in io.FIELD_SCHEMAS["features"].items()})
                traj.add(tok, dict(trajectory=np.zeros((1, 8, 3), np.float32)))
                db.add_token(tok, {k: np.zeros(1024, np.float32) for k in io.REWARD_DB_COLUMNS})
        inner = ShardedRFWorldDataset(self.core, arm="E0", return_token=True)
        data = FFShardedDataset(inner, open_ff_package(self.ff, self.core, "anchors"))
        self.addCleanup(data.close)
        report = coverage(inner.tokens, data.shards)
        self.assertEqual(report[1]["prevalence"], 0.5)
        self.assertEqual(report[4]["readable"], 0)
        self.assertIsNone(report[4]["prevalence"])
        self.assertEqual(data.opened_domains, ("features", "trajectories", "rewards", "ff"))
        inputs, targets = next(iter(torch.utils.data.DataLoader(data, batch_size=2)))
        self.assertEqual(targets["ff_state"][:, 0, 0, 0].tolist(), [1, -1])
        self.assertEqual(targets["agent_states"].shape, (2, 30, 5))
        self.assertEqual(targets["sim_reward"].shape, (2, 1, 5, 1024))
        self.assertNotIn("bev_semantic_map", targets)
        if sys.platform == "linux":
            # Exercise a real SQLite lookup and separate pack FDs in each WSL worker.
            batches = torch.utils.data.DataLoader(data, batch_size=1, sampler=[0, 1, 0, 1], num_workers=4)
            for i, (x, y) in enumerate(batches):
                for actual, expected in ((x, inputs), (y, targets)):
                    for key, value in expected.items():
                        self.assertTrue(torch.equal(actual[key][0], value[i % 2]))
        with ShardedRFWorldDataset(self.core, mode="infer") as infer:
            self.assertEqual(infer.opened_domains, ("features",))
            self.assertEqual(set(inputs), set(infer[0]))
            self.assertFalse(any("ff" in name for name in inputs))

    def test_audit_anchor_region_matches_occupancy_metrics_and_handles_edges(self):
        anchors = np.zeros((1024, 8, 3), dtype=np.float32)
        anchors[..., 0] = 4.0  # row=16, col=128 -> 9x9 covers rows [12..20], cols [124..132]
        region = future_region(torch.from_numpy(anchors)[None], 9)[0].numpy()

        def pack_state(state, readable):
            bits = np.stack([state == -1, state == 1], 1).reshape(9, -1)
            return dict(ff_2bit=np.packbits(bits, axis=1, bitorder="little"),
                        readable_mask=np.asarray(readable, dtype=np.uint8))

        # Token 0: known inside anchor region at readable future slots
        # (slot 1 occ+free, slot 2 free only, slot 4 missing).
        s0 = np.zeros((9, 128, 256), dtype=np.int8)
        s0[0, 0, 0] = -1
        s0[1, 16, 128:130] = [1, -1]   # inside 9x9
        s0[2, 16, 128] = -1            # inside 9x9, no occupied
        s0[3, 12, 124] = 1             # corner of 9x9
        s0[5:, 20, 132] = -1           # opposite corner of 9x9
        r0 = [1, 1, 1, 1, 0, 1, 1, 1, 1]

        # Token 1: readable at all slots, known ONLY outside 9x9 at slot 1, inside at slot 2..8
        s1 = np.zeros((9, 128, 256), dtype=np.int8)
        s1[0, 0, 0] = 1
        s1[1, 0, 0] = 1                # outside 9x9 -> full-map nonempty, anchor-region readable_empty!
        s1[2, 16, 128] = 1             # inside 9x9
        s1[3:, 16, 128] = -1
        r1 = [1] * 9

        with tempfile.TemporaryDirectory() as tmp:
            shard_dir = Path(tmp) / "shards"
            with io.PackWriter(shard_dir / "shard_0.pack") as w:
                w.add("t0", pack_state(s0, r0))
                w.add("t1", pack_state(s1, r1))

            with io.PackShardSet(shard_dir, "shard_*.pack") as shards:
                rows = coverage(["t0", "t1"], shards, anchor_region=region)
                empty_rows = coverage([], shards, anchor_region=region)

                # Invalid anchor_region inputs must be rejected.
                with self.assertRaises(ValueError):
                    coverage(["t0"], shards, anchor_region=anchors)
                with self.assertRaises(ValueError):
                    coverage(["t0"], shards, anchor_region=region.astype(np.int8))

        self.assertIsNone(rows[0]["anchor_region"])
        self.assertEqual(rows[0]["known"], 2)
        self.assertEqual(rows[0]["known_per_sample"], 1.0)

        # Slot 1 (0.5s): both tokens readable & nonempty on full map, but t1 is empty inside 9x9.
        ar1 = rows[1]["anchor_region"]
        self.assertEqual(rows[1]["readable"], 2)
        self.assertEqual(rows[1]["readable_empty"], 0)
        self.assertEqual(ar1["region_cells"], 81)
        self.assertEqual(ar1["nonempty"], 1)
        self.assertEqual(ar1["readable_empty"], 1)
        self.assertEqual(ar1["known"], 2)
        self.assertEqual(ar1["known_per_sample"], 1.0)
        self.assertEqual(ar1["known_per_readable"], 1.0)
        self.assertEqual(ar1["occupied"], 1)
        self.assertEqual(ar1["occupied_samples"], 1)
        self.assertEqual(ar1["prevalence"], 0.5)

        # Slot 4 (2.0s): t0 is unreadable (missing scan), t1 is readable & nonempty inside 9x9 -> readable_empty == 0.
        ar4 = rows[4]["anchor_region"]
        self.assertEqual(rows[4]["readable"], 1)
        self.assertEqual(ar4["nonempty"], 1)
        self.assertEqual(ar4["readable_empty"], 0)
        self.assertEqual(ar4["known_per_sample"], 0.5)
        self.assertEqual(ar4["known_per_readable"], 1.0)

        # Empty token list must not ZeroDivisionError.
        self.assertIsNone(empty_rows[0]["readable_rate"])
        self.assertIsNone(empty_rows[0]["known_per_sample"])
        self.assertIsNone(empty_rows[1]["anchor_region"]["known_per_sample"])
        self.assertIsNone(empty_rows[1]["anchor_region"]["known_per_readable"])
        self.assertIsNone(empty_rows[1]["anchor_region"]["prevalence"])

        # Exact cell-for-cell parity with OccupancyMetrics fixed anchor region.
        states_t = torch.from_numpy(np.stack([s0, s1]))
        readable_t = torch.tensor([r0, r1], dtype=torch.bool)
        anchors_t = torch.from_numpy(anchors)
        logits = torch.zeros(2, 9, 128, 256)
        metrics = OccupancyMetrics(anchors_t, 9)
        res = masked_ff_bce(logits, states_t, anchors_t[None].repeat(2, 1, 1, 1))
        metrics.update(logits, dict(ff_state=states_t, ff_readable_mask=readable_t), res)
        metric_rows = metrics.report()
        for k in range(1, 9):
            ar = rows[k]["anchor_region"]
            fixed = metric_rows[k - 1]["fixed"]
            self.assertEqual(ar["known"], fixed["valid"])
            self.assertEqual(ar["occupied"], fixed["occupied"])
            self.assertEqual(ar["nonempty"], fixed["nonempty"])
            self.assertEqual(ar["prevalence"], fixed["prevalence"])
            self.assertEqual(rows[k]["readable"], metric_rows[k - 1]["readable"])

    def test_audit_cli_anchor_validation_and_empty_anchor_horizon(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_root = tmp_path / "dataset"
            anchor_file = data_root / "planning" / "trajectory_anchors_1024.npy"
            anchor_file.parent.mkdir(parents=True)
            anchors = np.zeros((1024, 8, 3), dtype=np.float32)
            anchors[..., 0] = 4.0  # 9x9 region around (16, 128)
            np.save(anchor_file, anchors)
            anchor_sha = io.sha256_file(anchor_file)

            # load_anchor_region error paths
            with self.assertRaises(FileNotFoundError):
                load_anchor_region(tmp_path / "missing.npy", 9, anchor_sha)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_anchor_region(anchor_file, 9, "bad-sha")
            with self.assertRaisesRegex(ValueError, "odd"):
                load_anchor_region(anchor_file, 8, anchor_sha)
            bad_shape = tmp_path / "bad_shape.npy"
            np.save(bad_shape, np.zeros((10, 8, 3), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "1024,8,3"):
                load_anchor_region(bad_shape, 9, None)
            bad_nan = tmp_path / "bad_nan.npy"
            nan_anchors = anchors.copy()
            nan_anchors[0, 0, 0] = np.nan
            np.save(bad_nan, nan_anchors)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                load_anchor_region(bad_nan, 9, None)
            bad_npz = tmp_path / "bad_archive.npz"
            np.savez(bad_npz, anchors=anchors)
            with self.assertRaisesRegex(ValueError, r"\.npy"):
                load_anchor_region(bad_npz, 9, None)
            bad_bool = tmp_path / "bad_bool.npy"
            np.save(bad_bool, np.zeros((1024, 8, 3), dtype=bool))
            with self.assertRaisesRegex(ValueError, "floating"):
                load_anchor_region(bad_bool, 9, None)
            bad_str = tmp_path / "bad_str.npy"
            np.save(bad_str, np.full((1024, 8, 3), "x"))
            with self.assertRaisesRegex(ValueError, "floating"):
                load_anchor_region(bad_str, 9, None)

            # default_anchor_path respects RFW_ROOT fallback when RFWORLD_DATA_ROOT is unset.
            with patch.dict(os.environ, {"RFW_ROOT": str(tmp_path), "RFWORLD_DATA_ROOT": ""}):
                self.assertEqual(
                    audit.default_anchor_path(),
                    tmp_path / "dataset" / "planning" / "trajectory_anchors_1024.npy",
                )
            with patch.dict(os.environ, {"RFW_ROOT": str(tmp_path), "RFWORLD_DATA_ROOT": str(data_root)}):
                self.assertEqual(audit.default_anchor_path(), anchor_file)

            # Build sealed package where all 9 horizons are known inside 9x9 anchor region.
            core, ff = tmp_path / "core", tmp_path / "ff"
            for root in (core, ff):
                io.save_token_list(root / "splits/train_tokens.json", ["t0"])
                io.save_token_list(root / "splits/val_tokens.json", ["v0"])

            def write_pkg(pos_rc):
                for p in (ff / "ff").glob("*"):
                    p.unlink()
                y = np.zeros((9, 128, 256), dtype=np.int8)
                y[0, 0, 0] = -1
                y[1:, pos_rc[0], pos_rc[1]] = 1
                bits = np.stack([y == -1, y == 1], 1).reshape(9, -1)
                rec = dict(ff_2bit=np.packbits(bits, axis=1, bitorder="little"),
                           readable_mask=np.ones(9, dtype=np.uint8))
                with io.PackWriter(ff / "ff/shard_0.pack") as w:
                    w.add("t0", rec)
                    w.add("v0", rec)
                meta = io.generate_manifest(ff, "pilot", "ff_sparse_v1", anchor_sha)
                meta["package_type"] = "ff"
                io.atomic_write_json(ff / "manifest.json", meta)
                io.atomic_write_json(core / "manifest.json", meta)

            write_pkg((16, 128))
            buf = stdlib_io.StringIO()
            with patch.object(audit, "EXPECTED_ANCHOR_SHA256", anchor_sha), \
                    patch.dict(os.environ, {"RFWORLD_DATA_ROOT": str(data_root)}), \
                    contextlib.redirect_stdout(buf):
                audit.main(["--core-root", str(core), "--ff-root", str(ff)])
            out = json.loads(buf.getvalue())
            self.assertEqual(out["anchor_sha256"], anchor_sha)
            self.assertEqual(out["ff_mask_kernel_size"], 9)
            self.assertIsNone(out["train"][0]["anchor_region"])
            self.assertEqual(out["train"][1]["anchor_region"]["known"], 1)
            self.assertEqual(out["val"][8]["anchor_region"]["occupied"], 1)

            # Now move all future labels outside the 9x9 anchor region: full map is nonempty,
            # but anchor_region is completely unknown -> must fail with SystemExit.
            write_pkg((0, 0))
            buf = stdlib_io.StringIO()
            with patch.object(audit, "EXPECTED_ANCHOR_SHA256", anchor_sha), \
                    contextlib.redirect_stdout(buf):
                with self.assertRaisesRegex(SystemExit, "anchor region"):
                    audit.main(["--core-root", str(core), "--ff-root", str(ff),
                                "--anchor-path", str(anchor_file)])
            out_fail = json.loads(buf.getvalue())
            self.assertEqual(out_fail["train"][1]["known"], 1)
            self.assertEqual(out_fail["train"][1]["anchor_region"]["known"], 0)
