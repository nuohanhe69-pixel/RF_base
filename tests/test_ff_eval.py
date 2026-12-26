import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from ff_run.compare_navtest import METRIC_COLS, compare, manifest_hash, read_run
from ff_run.eval_navtest import model_identity


class TestFFEval(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.left, self.right, self.out = (Path(tmp.name) / name for name in ("original", "ff", "paired"))
        self.meta = dict(schema=1, anchor_sha256="anchor", rfworld_tree_sha256="rf", candidate_counts=[1024, 512, 256],
                         scoring_config_sha256="cfg", navtest_manifest_sha256="test", max_logs=None)
        for root in (self.left, self.right):
            (root / "scores_1024").mkdir(parents=True)
            self.bind(root)
        self.write(self.left, ["a", "b"], [.1, .4])
        self.write(self.right, ["b", "a"], [.5, .2])

    def bind(self, root, **kwargs):
        info = dict(self.meta, checkpoint_sha256=root.name)
        if root == self.right:
            info["model"] = model_identity()
        info.update(kwargs)
        (root / "evaluation_manifest.json").write_text(json.dumps(info))

    def write(self, root, tokens, scores, name="log", valid=True):
        frame = pd.DataFrame({"token": tokens, "valid": valid, **{k: scores for k in METRIC_COLS}})
        path = root / ("scores_1024/" + name + ".csv" if name else "final_navtest_1024.csv")
        frame.to_csv(path, index=False)

    def compare(self):
        return compare(self.left, self.right, self.out)

    def test_direction_summary_and_differences(self):
        self.write(self.left, ["b", "a", "average"], [.4, .1, .25], name=None)
        self.write(self.right, ["a", "b", "average"], [.2, .5, .35], name=None)
        report = self.compare()
        self.assertFalse(report["complete"])
        self.assertEqual(report["paired"], 2)
        self.assertAlmostEqual(report["metrics"]["score"]["delta_pp"], 10.)
        self.assertIsNone(report["metrics"]["score"]["ci95_pp"])
        self.assertEqual(pd.read_csv(self.out / "paired_1024.csv").token.tolist(), ["a", "b"])
        for root in (self.left, self.right):
            (root / "final_navtest_1024.csv").unlink()
        self.write(self.right, ["b", "c"], [.1, .5])
        report = self.compare()
        self.assertEqual((report["only_original"], report["only_ff"]), (["a"], ["c"]))
        self.assertAlmostEqual(report["metrics"]["score"]["delta_pp"], -30.)

    def test_reject_bad_scores_and_protocol(self):
        for tokens, scores, valid in [(["a", "a"], [.5, .6], True), (["a"], [53.], True),
                                      (["a"], [float("inf")], True), (["a"], [.3], False)]:
            self.write(self.right, tokens, scores, valid=valid)
            with self.assertRaises(ValueError):
                self.compare()
        self.bind(self.right, anchor_sha256="different")
        with self.assertRaisesRegex(ValueError, "anchor"):
            self.compare()
        self.bind(self.right, candidate_counts=[1024])
        with self.assertRaisesRegex(ValueError, "candidate_counts"):
            self.compare()
        self.bind(self.right, model={})
        with self.assertRaisesRegex(ValueError, "V1-B"):
            self.compare()

    def test_full_manifest_and_log_resampling(self):
        tokens = [f"scene{i}" for i in range(12146)]
        for root in (self.left, self.right):
            self.write(root, tokens[:-1], .5)
            self.write(root, tokens[-1:], .3 if root == self.left else .8, name="second")
        with self.assertRaisesRegex(ValueError, "token manifest"):
            self.compare()
        for root in (self.left, self.right):
            self.bind(root, navtest_manifest_sha256=manifest_hash(read_run(root)))
        result = self.compare()
        self.assertTrue(result["complete"])
        self.assertAlmostEqual(result["metrics"]["score"]["delta_pp"], 50. / 12146)
        self.assertEqual(result["metrics"]["score"]["ci95_pp"], [0., 50.])
