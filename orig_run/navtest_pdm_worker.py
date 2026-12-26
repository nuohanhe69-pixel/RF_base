#!/usr/bin/env python3
"""
Lightweight, spawn-safe CPU worker module for NAVSIM PDM simulation & scoring.

Design invariants:
  - Top-level imports are strictly Python stdlib (zero torch/CUDA/pandas/navsim/numpy
    at import time) so `multiprocessing.get_context("spawn")` workers start cleanly
    without inheriting parent CUDA contexts or post-CUDA futexes, and without triggering
    BLAS/OpenMP thread pools before single-thread env vars are applied.
  - Inside `init_pdm_worker(rfworld_repo, scoring_yaml_path, candidate_counts)`, configures
    strictly CPU-only single-threaded env vars (`CUDA_VISIBLE_DEVICES=""`,
    `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`,
    `NUMEXPR_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `MPLBACKEND=Agg`), configures
    PROJ/GDAL geo env vars, inserts `rfworld_repo` at `sys.path[0]`, verifies `navsim`
    resolves strictly inside `rfworld_repo`, and instantiates `PDMSimulator` + `PDMScorer`
    from `default_scoring_parameters.yaml` via OmegaConf/Hydra.
  - Never imports `torch` directly and never invokes any CUDA API. (If `navsim`'s
    `batch_lqr_utils` transitively imports CPU `torch`, `CUDA_VISIBLE_DEVICES=""` is
    already set and intra-op threads are clamped to 1.)
"""
from __future__ import annotations

import lzma
import os
import pickle
import sys
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

_WORKER_SIM: Any = None
_WORKER_SCORER: Any = None
_WORKER_CANDIDATES: Tuple[int, ...] = (1024, 512, 256)
_WORKER_PDM_SCORE: Any = None
_WORKER_TRAJECTORY_CLS: Any = None
_WORKER_NP: Any = None


def _set_cpu_worker_env() -> None:
    """Force strictly CPU-only, single-threaded numerical libraries in spawned workers."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")


def _configure_worker_geo_env() -> Dict[str, str]:
    """Configure PROJ/GDAL env vars before importing nuplan/navsim/geopandas."""
    if __package__:
        from .navtest_stream_utils import configure_geo_env
    else:
        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        from navtest_stream_utils import configure_geo_env
    return configure_geo_env()


def _poses_equal(a: Any, b: Any) -> bool:
    if _WORKER_NP is not None:
        return bool(_WORKER_NP.array_equal(a, b))
    return bool(a == b)


def init_pdm_worker(
    rfworld_repo: str,
    scoring_yaml_path: str,
    candidate_counts: Sequence[int] = (1024, 512, 256),
) -> None:
    """Initialize CPU-only `PDMSimulator` and `PDMScorer` inside a spawned worker process."""
    global _WORKER_SIM, _WORKER_SCORER, _WORKER_CANDIDATES
    global _WORKER_PDM_SCORE, _WORKER_TRAJECTORY_CLS, _WORKER_NP

    _set_cpu_worker_env()
    _configure_worker_geo_env()

    repo_path = Path(rfworld_repo).expanduser().resolve()
    repo_str = str(repo_path)
    if repo_str in sys.path:
        sys.path.remove(repo_str)
    sys.path.insert(0, repo_str)
    os.environ["NAVSIM_DEVKIT_ROOT"] = repo_str

    import numpy as np
    import navsim
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score

    navsim_file = getattr(navsim, "__file__", None)
    if isinstance(navsim_file, (str, os.PathLike)):
        navsim_path = Path(navsim_file).resolve()
        try:
            navsim_path.relative_to(repo_path)
        except ValueError as exc:
            raise RuntimeError(
                f"PDM worker imported navsim from wrong path: {navsim_path} "
                f"(must be inside {repo_path})"
            ) from exc

    cfg = OmegaConf.load(scoring_yaml_path)
    OmegaConf.resolve(cfg)
    sim = instantiate(cfg.simulator)
    scorer = instantiate(cfg.scorer)
    assert sim.proposal_sampling == scorer.proposal_sampling

    # Clamp CPU threads if navsim/batch_lqr_utils transitively imported torch on CPU.
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and hasattr(torch_mod, "set_num_threads"):
        try:
            torch_mod.set_num_threads(1)
        except Exception:
            pass

    _WORKER_NP = np
    _WORKER_PDM_SCORE = pdm_score
    _WORKER_TRAJECTORY_CLS = Trajectory
    _WORKER_SIM = sim
    _WORKER_SCORER = scorer
    _WORKER_CANDIDATES = tuple(int(n) for n in candidate_counts)


def score_token_task(
    task: Tuple[str, str, Dict[int, Any]]
) -> Tuple[str, Dict[int, Dict[str, Any]]]:
    """Score one navtest token across all configured candidate counts using initialized PDM worker."""
    token, cache_path, traj_by_n = task
    out: Dict[int, Dict[str, Any]] = {}
    try:
        if (
            _WORKER_SIM is None
            or _WORKER_SCORER is None
            or _WORKER_PDM_SCORE is None
            or _WORKER_TRAJECTORY_CLS is None
        ):
            raise RuntimeError("PDM worker not initialized; call init_pdm_worker() first")

        with lzma.open(cache_path, "rb") as f:
            metric_cache = pickle.load(f)

        computed: List[Tuple[Any, Dict[str, Any]]] = []
        for n in _WORKER_CANDIDATES:
            poses = traj_by_n[n]
            reused = None
            for prev_poses, prev_dict in computed:
                if _poses_equal(poses, prev_poses):
                    reused = dict(prev_dict)
                    break
            if reused is not None:
                out[n] = reused
            else:
                pdm_res = _WORKER_PDM_SCORE(
                    metric_cache=metric_cache,
                    model_trajectory=_WORKER_TRAJECTORY_CLS(poses),
                    future_sampling=_WORKER_SIM.proposal_sampling,
                    simulator=_WORKER_SIM,
                    scorer=_WORKER_SCORER,
                )
                row = {"token": token, "valid": True}
                row.update(asdict(pdm_res))
                computed.append((poses, row))
                out[n] = dict(row)
    except Exception:
        tb = traceback.format_exc()
        for n in _WORKER_CANDIDATES:
            out[n] = {"token": token, "valid": False, "error": tb}
    return token, out
