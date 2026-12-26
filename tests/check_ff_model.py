"""Opt-in CUDA check with real model assets and synthetic scenes. Run in a fresh process."""
import hashlib
import json
import os
from pathlib import Path
import sys

# Set before CUDA initialization. Only this standalone equivalence probe uses deterministic inference.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch
from torch.utils.data import default_collate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ff_run.train import ACTIVE_LOSS_KEYS, SyntheticFFDataset, base, build_ff_agent
from ff_run.loss import future_region, masked_ff_bce
from orig_run.eval_navtest_orig import infer_token_all_candidates


def build(factory):
    base.pl.seed_everything(1, workers=True)
    cfg = base.RFWorldConfig(sim_reward_dict_path=None)
    cfg.resnet34_path = str(base.DEFAULT_RESNET34_PATH)
    cfg.cluster_file_path = str(base.DEFAULT_ANCHOR_PATH)
    agent = factory(config=cfg, trajectory_sampling=cfg.trajectory_sampling, lr=1e-4)
    rng = torch.get_rng_state()
    sampler = torch.utils.data.RandomSampler(range(base.EXPECTED_TRAIN_COUNT))
    digest = hashlib.sha256(np.asarray(list(sampler), dtype="<i8").tobytes()).hexdigest()
    opts = agent.get_optimizers()
    optimizer = opts["optimizer"]
    groups = optimizer.param_groups
    assert len(groups) == 4
    projection = agent.RFWorld_model.bev_semantic_head[2]
    assert sum(p is projection.weight for g in groups for p in g["params"]) == 1
    rates = [[g["initial_lr"] for g in groups]]
    for _ in range(6):
        rates.append([g["lr"] for g in groups])
        optimizer.step()  # no gradients, no parameter updates
        opts["lr_scheduler"].step()
    return agent, rng, digest, rates


def forward(agent, dataset):
    data = dataset(2, np.load(base.DEFAULT_ANCHOR_PATH), seed_offset=1000)
    inputs = default_collate([data[0], data[1]])
    x, y = [{k: v.cuda() for k, v in batch.items()} for batch in inputs]
    agent.cuda().train()
    torch.manual_seed(11)
    predictions = agent(x, y)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    return x, y, predictions, agent.compute_loss(x, y, predictions), rng


def norm(t):
    assert torch.isfinite(t).all() and t.norm() > 0
    return t.norm().item()


def main():
    original, rng, digest, rates = build(base.RFWorldAgent)
    ff, ff_rng, ff_digest, ff_rates = build(build_ff_agent)
    assert torch.equal(rng, ff_rng) and (digest, rates) == (ff_digest, ff_rates)
    ref, actual = original.state_dict(), ff.state_dict()
    assert len(actual) == 856 and ref.keys() == actual.keys()
    changed = {k for k in ref if not torch.equal(ref[k], actual[k])}
    assert changed == {"RFWorld_model.bev_semantic_head.2." + k for k in ("weight", "bias")}
    del ref, actual
    # Match autograd mode for the two training passes, including BatchNorm updates.
    _, _, baseline, losses, after = forward(original, base.SyntheticOriginalRFWorldDataset)
    baseline = {k: baseline[k].detach() for k in ("candidate_trajectories", "im_rewards", "sim_rewards_logits")}
    losses = {k: losses[k].detach() for k in ACTIVE_LOSS_KEYS[:5]}
    x, y, pred, terms, after_ff = forward(ff, SyntheticFFDataset)
    assert all(torch.equal(a, b) for a, b in zip(after, after_ff))
    for key in ACTIVE_LOSS_KEYS[:5]:
        torch.testing.assert_close(terms[key], losses[key], rtol=0, atol=0)
    for key in ("candidate_trajectories", "im_rewards", "sim_rewards_logits"):
        torch.testing.assert_close(pred[key], baseline[key], rtol=0, atol=0)
    report = dict(shared=854, sampler_sha256=digest, grouped_lrs=rates,
                  losses={k: terms[k].item() for k in ACTIVE_LOSS_KEYS})
    model = ff.RFWorld_model
    old_buffers = dict(original.RFWorld_model.named_buffers())
    for name, value in model.named_buffers():
        torch.testing.assert_close(value, old_buffers[name], atol=0, rtol=0, msg=name)
    c = pred["candidate_trajectories"]
    offset = model.offset_head._mlp[-1].weight
    assert (future_region(c) != future_region(model.trajectory_anchors[None])).any()
    probes = {"projection": model.bev_semantic_head[2].weight,
              "gate": model.future_bev_readout.excitation[0].weight,
              "memory": model.latent_world_model.layers[0].linear1.weight,
              "backbone": next(p for p in model._backbone.parameters() if p.requires_grad and p.ndim == 4)}
    for key in ACTIVE_LOSS_KEYS[-2:]:
        gc, go, *grads = torch.autograd.grad(terms[key], (c, offset, *probes.values()),
                                             retain_graph=True, allow_unused=True)
        assert gc is None and go is None
        report[key] = {name: norm(g) for name, g in zip(probes, grads)}
    score = sum(terms[key] for key in ACTIVE_LOSS_KEYS[2:5])
    gc, go = torch.autograd.grad(score, (c, offset))
    report["score"] = dict(xy=norm(gc[..., :2]), offset=norm(go))
    z = torch.zeros_like(y["ff_state"], dtype=torch.float16, requires_grad=True)
    with torch.autocast("cuda", dtype=torch.float16):
        empty = masked_ff_bce(z, torch.zeros_like(y["ff_state"]), c)
        assert empty.future.item() == empty.current.item() == 0
    assert not torch.autograd.grad(empty.current + empty.future, z)[0].any()
    torch.use_deterministic_algorithms(True)
    ff.eval()
    original.eval()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    calls = []
    model.bev_semantic_head.register_forward_hook(lambda *args: calls.append(1))
    with torch.no_grad():
        model.forward_train(x, y)
        assert len(calls) == 1
        single = {k: v[:1] for k, v in x.items()}
        for net in (original.RFWorld_model, model):
            net.inference_num_trajectory_candidates = 1024
        output = model.forward_test(single)
        reference = original.RFWorld_model.forward_test(single)
        for key in ("trajectory", "all_trajectory", "final_rewards"):
            torch.testing.assert_close(output[key], reference[key], rtol=0, atol=0)
        selected, _ = infer_token_all_candidates(ff, single, (1024,))
        np.testing.assert_array_equal(selected[1024], output["trajectory"][0].cpu().numpy())
        assert len(calls) == 1
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
