"""Train RFWorld with V1-B freespace supervision in an independent run directory."""
import json
import logging
import os
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

# Bootstrap the pinned navsim and kit paths before importing the adapter.
from orig_run import train_rfworld_original_sharded as base
from orig_run.navtest_stream_utils import (
    compute_forbidden_write_roots,
    run_host_safety_guard,
    validate_output_dir,
)
from .agent import build_ff_agent
from .data import FFShardedDataset, open_ff_package
from .loss import FFConfig
from .metrics import OccupancyMetrics

ACTIVE_LOSS_KEYS = base.ACTIVE_LOSS_KEYS[:5] + ("ff_loss", "fut_ff_loss")
LOGGER = logging.getLogger("ff_run.train")
DEFAULT_SAFETY_SCRIPT = base.SCRIPT_DIR / "check_host_safety.sh"


class SyntheticFFDataset(base.SyntheticOriginalRFWorldDataset):
    """Same inputs and planning targets as original smoke, with one missing future scan."""
    def __getitem__(self, index):
        features, original = super().__getitem__(index)
        targets = {key: original[key] for key in ("trajectory", "sim_reward", "agent_states", "agent_labels")}
        rng = np.random.default_rng(self.seed_offset + index)
        state = rng.choice(np.array([-1, 0, 1], dtype=np.int8), (9, 128, 256), p=(.65, .32, .03))
        readable = np.ones(9, dtype=bool)
        readable[index % 8 + 1] = False
        state[~readable] = 0
        targets["ff_state"] = torch.from_numpy(state)
        targets["ff_readable_mask"] = torch.from_numpy(readable)
        return features, targets


class FFValidation(base.pl.Callback):
    def __init__(self, output_dir):
        self.path = Path(output_dir).expanduser() / "occupancy_by_horizon.jsonl"

    def on_validation_epoch_start(self, trainer, pl_module):
        if getattr(trainer, "sanity_checking", False):
            pl_module.agent.ff_metrics = None
            return
        agent = pl_module.agent
        agent.ff_metrics = OccupancyMetrics(agent.RFWorld_model.trajectory_anchors,
                                            agent.ff_config.ff_mask_kernel_size)

    def on_validation_epoch_end(self, trainer, pl_module):
        metrics = getattr(pl_module.agent, "ff_metrics", None)
        pl_module.agent.ff_metrics = None
        if getattr(trainer, "sanity_checking", False):
            return
        if metrics is None:
            raise RuntimeError("FFValidation metrics were not initialized")
        row = dict(epoch=int(trainer.current_epoch), global_step=int(trainer.global_step),
                   horizons=metrics.report())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, allow_nan=False) + "\n")

    def on_exception(self, trainer, pl_module, exception):
        pl_module.agent.ff_metrics = None


def parse_args(argv=None):
    parser = base.build_parser()
    parser.description = __doc__
    parser.set_defaults(output_dir=None)
    parser.add_argument("--ff-root", type=Path, help="ff_sparse_v1 package containing manifest.json and ff/")
    safety_default = Path(os.environ.get("SAFETY_SCRIPT") or DEFAULT_SAFETY_SCRIPT)
    parser.add_argument("--safety-script", type=Path, default=safety_default, help="Host safety guard script")
    args = parser.parse_args(argv)
    if not args.output_dir:
        parser.error("--output-dir is required for FF")
    if args.smoke_test == (args.ff_root is not None):
        parser.error("Specify either --smoke-test or --ff-root")
    root = Path(os.environ.get("RFW_ROOT", "/home/hnh/rfworld_work"))
    protected = compute_forbidden_write_roots(root, base.DEFAULT_DATA_ROOT, args.rfworld_repo, base.PROJECT_ROOT)
    protected += (root / "scripts", root / "navtest_cache", base.DEFAULT_ORIG_RUN_DIR,
                  args.core_root, args.reward_db)
    if args.ff_root:
        args.ff_root = args.ff_root.expanduser().resolve()
        args.core_root = args.core_root.expanduser().resolve()
        protected += (args.ff_root,)
    args.output_dir = validate_output_dir(args.output_dir, protected, label="output_dir", reject_ancestors=True)
    args.safety_script = args.safety_script.expanduser().resolve()
    return args


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args(argv)
    if not args.safety_script.is_file():
        raise FileNotFoundError(f"Host safety guard script not found: {args.safety_script}")
    safety = run_host_safety_guard(args.safety_script)
    LOGGER.info("Host safety guard PASS: %s", safety)
    experiment = dict(name="ff_v1b", seed=args.seed, batch_size=args.batch_size, smoke_test=args.smoke_test,
                      supervision=asdict(FFConfig()), projection=[1, 64, 1, 1], model_use_map_loss=True,
                      task_use_map_loss=False, state={"free": -1, "unknown": 0, "occupied": 1},
                      positive_logit="free", domains=["features", "trajectories", "rewards", "ff"])

    with ExitStack() as stack:
        if not args.smoke_test:
            shards = stack.enter_context(open_ff_package(args.ff_root, args.core_root, base.EXPECTED_ANCHOR_SHA256))
            experiment.update(ff_root=str(args.ff_root), core_root=str(args.core_root),
                              ff_manifest_sha256=base.pack_io.sha256_file(args.ff_root / "manifest.json"),
                              core_manifest_sha256=base.pack_io.sha256_file(args.core_root / "manifest.json"),
                              reward_db=str(args.reward_db.resolve()))

        def dataset(core_root, num_bounding_boxes, **kwargs):
            inner = base.ShardedRFWorldDataset(package_root=core_root, arm="E0", return_token=True, **kwargs)
            return FFShardedDataset(inner, shards, num_bounding_boxes)

        return base.run_training(args, agent_factory=build_ff_agent, dataset_factory=dataset,
                                 synthetic_factory=SyntheticFFDataset, active_loss_keys=ACTIVE_LOSS_KEYS,
                                 experiment=experiment, extra_callbacks=[FFValidation(args.output_dir)])


if __name__ == "__main__":
    raise SystemExit(main())
