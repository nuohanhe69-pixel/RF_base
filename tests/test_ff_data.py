import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from ff_run.audit import coverage
from ff_run.data import FFShardedDataset, open_ff_package, pack_io as io, read_ff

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
