"""Check a small FF shard against matching train tokens, without fitting or modifying the split."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ff_run.train import ACTIVE_LOSS_KEYS, FFShardedDataset, base, build_ff_agent
from ff_run.agent import stack_ff_logits
from ff_run.data import pack_io, read_ff
from ff_run.loss import masked_ff_bce


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-root", type=Path, default=base.DEFAULT_CORE_ROOT)
    parser.add_argument("--reward-db", type=Path, default=base.DEFAULT_REWARD_DB)
    parser.add_argument("--ff-shards", type=Path, required=True, help="Directory with G2 shard_*.pack and indices")
    parser.add_argument("--tokens", type=Path, required=True, help="Small JSON list of navtrain train tokens")
    args = parser.parse_args()
    tokens = pack_io.load_token_list(args.tokens)
    train = set(pack_io.load_token_list(args.core_root / "splits/train_tokens.json"))
    if not set(tokens).issubset(train):
        raise ValueError("Pilot must use matching frozen train tokens")
    base.verify_startup_invariants(rfworld_repo=base.DEFAULT_RFWORLD_REPO,
                                   resnet34_path=base.DEFAULT_RESNET34_PATH, anchor_path=base.DEFAULT_ANCHOR_PATH,
                                   core_root=args.core_root, reward_db=args.reward_db, smoke_test=False,
                                   verify_reward_db_sha256=False)
    with ExitStack() as stack:
        shards = stack.enter_context(pack_io.PackShardSet(args.ff_shards, "shard_*.pack"))
        for token in tokens:
            record = shards.read(token)
            state, readable = read_ff(record)
            poses, times = record["rel_poses"], record["timestamps_us"][readable]
            if (not np.allclose(poses[0], np.eye(4), atol=1e-5) or not np.isfinite(poses[readable]).all()
                    or times[0] < 0 or (np.diff(times) <= 0).any() or not state[0].any()):
                raise ValueError(f"Invalid pose, timestamp order or empty current FF for {token}")
        core = stack.enter_context(base.ShardedRFWorldDataset(
            package_root=args.core_root, mode="train", arm="E0", return_token=True,
            tokens=tokens, reward_db=args.reward_db, expected_anchor_sha256=base.EXPECTED_ANCHOR_SHA256))
        dataset = FFShardedDataset(core, shards)
        base.pl.seed_everything(1, workers=True)
        cfg = base.RFWorldConfig(sim_reward_dict_path=None)
        cfg.resnet34_path = str(base.DEFAULT_RESNET34_PATH)
        cfg.cluster_file_path = str(base.DEFAULT_ANCHOR_PATH)
        agent = build_ff_agent(config=cfg, trajectory_sampling=cfg.trajectory_sampling, lr=1e-4).cuda().train()
        layer = agent.RFWorld_model.latent_world_model.layers[0].linear1.weight
        supervised_future = False
        for i, batch in enumerate(torch.utils.data.DataLoader(dataset, batch_size=2)):
            x, y = [{k: v.cuda() for k, v in item.items()} for item in batch]
            pred = agent(x, y)
            terms = agent.compute_loss(x, y, pred)
            base.check_validation_losses(terms, 0, i, ACTIVE_LOSS_KEYS)
            with torch.no_grad():
                result = masked_ff_bce(stack_ff_logits(pred), y["ff_state"], pred["candidate_trajectories"])
                counts = result.mask.sum((0, 2, 3)).tolist()
            supervised_future |= any(counts[1:])
            norms = []
            for key, count in zip(ACTIVE_LOSS_KEYS[-2:], (counts[0], sum(counts[1:]))):
                grad, = torch.autograd.grad(terms[key], layer, retain_graph=key == "ff_loss")
                norm = grad.norm().item()
                if not np.isfinite(norm) or (norm > 0) != (count > 0):
                    raise ValueError(f"Unexpected shared gradient for {key} in batch {i}")
                norms.append(norm)
            print(json.dumps(dict(batch=i, readable=y["ff_readable_mask"].sum(0).tolist(), valid=counts,
                                  raw_bce=[result.current.item(), result.future.item()], memory_grad_norms=norms)))
        if not supervised_future:
            raise ValueError("No supervised future cells in this pilot")


if __name__ == "__main__":
    main()
