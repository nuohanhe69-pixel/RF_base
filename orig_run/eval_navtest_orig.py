#!/usr/bin/env python3
"""
Hermetic, boundary-safe 32-shard streaming evaluator for original RFWorld (e7435529)
on NAVSIM-v1 navtest (12,146 scenes).

Key guarantees:
  - Imports navsim EXCLUSIVELY from unpatched RFWorld (default <repo_root>/RFWorld,
    overridable via --rfworld-repo) and verifies exact 147-file tree SHA-256 against
    commit e7435529742d6090676bc901363bdbc3207da9f2.
  - Auto-injects PROJ_DATA / PROJ_LIB / GDAL_DATA / GDAL_DRIVER_PATH from the active
    conda prefix BEFORE importing nuplan/navsim/geopandas (eliminating share/proj warnings).
  - Enforces disk & RAM safety guards on BOTH /mnt/c (>= 12 GiB) AND /mnt/e (>= 15 GiB,
    hosting ext4.vhdx) plus WSL2 MemAvailable (>= 2560 MiB).
  - Supports --max-logs N (e.g. --max-logs 1) for fast pre-flight dry-run validation
    without ever writing final_navtest_*.csv or final_summary.json.
  - Hard-refuses to write inside legacy /home/hnh/rfworld_work/{exp,dataset,RFWorld}
    or inside the RFWorld source directory.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import lzma
import multiprocessing
import os
import pickle
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

if __package__:
    from .navtest_pdm_worker import init_pdm_worker, score_token_task
    from .navtest_stream_utils import (
        DEFAULT_DOWNLOAD_SOURCES,
        DEFAULT_PROXY,
        EXPECTED_RFWORLD_BASELINE_TAG,
        EXPECTED_RFWORLD_FILE_COUNT,
        EXPECTED_RFWORLD_HEAD,
        EXPECTED_RFWORLD_TREE_SHA256,
        METRIC_COLS,
        MIN_C_FREE_GIB,
        MIN_E_FREE_GIB,
        MIN_RAM_AVAIL_MB,
        SourceSpec,
        atomic_write_json,
        atomic_write_text,
        compute_forbidden_write_roots,
        compute_navtest_manifest_sha256,
        compute_rfworld_tree_sha256,
        configure_geo_env,
        is_log_ready_on_disk,
        is_shard_done_marker_valid,
        parse_download_sources,
        remove_shard_done_markers,
        resolve_url_and_size,
        run_host_safety_guard,
        shard_marker_path,
        stream_shard_with_fallback as _stream_shard_with_fallback,
        stream_tar_url as _stream_tar_url,
        validate_output_dir,
        write_shard_done_marker,
    )
else:
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    from navtest_pdm_worker import init_pdm_worker, score_token_task
    from navtest_stream_utils import (
        DEFAULT_DOWNLOAD_SOURCES,
        DEFAULT_PROXY,
        EXPECTED_RFWORLD_BASELINE_TAG,
        EXPECTED_RFWORLD_FILE_COUNT,
        EXPECTED_RFWORLD_HEAD,
        EXPECTED_RFWORLD_TREE_SHA256,
        METRIC_COLS,
        MIN_C_FREE_GIB,
        MIN_E_FREE_GIB,
        MIN_RAM_AVAIL_MB,
        SourceSpec,
        atomic_write_json,
        atomic_write_text,
        compute_forbidden_write_roots,
        compute_navtest_manifest_sha256,
        compute_rfworld_tree_sha256,
        configure_geo_env,
        is_log_ready_on_disk,
        is_shard_done_marker_valid,
        parse_download_sources,
        remove_shard_done_markers,
        resolve_url_and_size,
        run_host_safety_guard,
        shard_marker_path,
        stream_shard_with_fallback as _stream_shard_with_fallback,
        stream_tar_url as _stream_tar_url,
        validate_output_dir,
        write_shard_done_marker,
    )

RFW_ROOT = Path(os.environ.get("RFW_ROOT", "/home/hnh/rfworld_work")).resolve()
DEFAULT_REPO_ROOT = Path(os.environ.get("RFWORLD_REPO", str(PROJECT_ROOT / "RFWorld"))).resolve()
DEFAULT_DATA_ROOT = Path(os.environ.get("RFWORLD_DATA_ROOT", str(RFW_ROOT / "dataset"))).resolve()
DEFAULT_SAFETY_SCRIPT = Path(os.environ.get("SAFETY_SCRIPT", str(SCRIPT_DIR / "check_host_safety.sh"))).resolve()
HF_BASE = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")

EXPECTED_HEAD = EXPECTED_RFWORLD_HEAD


def _preparse_boot_paths(argv: Optional[Sequence[str]]) -> Tuple[Path, Path, Path]:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--rfworld-repo", type=Path, default=DEFAULT_REPO_ROOT)
    pre.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    pre.add_argument("--safety-script", type=Path, default=DEFAULT_SAFETY_SCRIPT)
    ns, _ = pre.parse_known_args(argv)
    return (
        ns.rfworld_repo.expanduser().resolve(),
        ns.data_root.expanduser().resolve(),
        ns.safety_script.expanduser().resolve(),
    )


def _configure_geo_env() -> Dict[str, str]:
    """Auto-inject PROJ_DATA, PROJ_LIB, GDAL_DATA from conda prefix before importing geo libs."""
    return configure_geo_env()


if __name__ != "__mp_main__":
    REPO_ROOT, DATA_ROOT, SAFETY_SCRIPT = _preparse_boot_paths(sys.argv[1:])
    TEST_LOGS_DIR = DATA_ROOT / "navsim_logs" / "test"
    INJECTED_GEO_ENV = _configure_geo_env()

    FORBIDDEN_WRITE_ROOTS = compute_forbidden_write_roots(RFW_ROOT, DATA_ROOT, REPO_ROOT, PROJECT_ROOT)

    # Guarantee unpatched RFWorld is imported BEFORE anything else
    if str(REPO_ROOT) in sys.path:
        sys.path.remove(str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT))

    os.environ["RFWORLD_DATA_ROOT"] = str(DATA_ROOT)
    os.environ["OPENSCENE_DATA_ROOT"] = str(DATA_ROOT)
    os.environ["NUPLAN_MAPS_ROOT"] = str(DATA_ROOT / "maps")
    os.environ["NUPLAN_MAP_VERSION"] = "nuplan-maps-v1.0"
    os.environ["NAVSIM_DEVKIT_ROOT"] = str(REPO_ROOT)

    import navsim  # noqa: E402
    import numpy as np  # noqa: E402
    import pandas as pd  # noqa: E402
    import torch  # noqa: E402
    import torch.nn.functional as F  # noqa: E402
    from hydra.utils import instantiate  # noqa: E402
    from omegaconf import OmegaConf  # noqa: E402

    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling  # noqa: E402

    from navsim.agents.RFWorld.configs.default import RFWorldConfig  # noqa: E402
    from navsim.agents.RFWorld.RFWorld_agent import RFWorldAgent  # noqa: E402
    from navsim.common.dataclasses import SensorConfig, Trajectory  # noqa: E402
    from navsim.common.dataloader import MetricCacheLoader, SceneFilter, SceneLoader  # noqa: E402
    from navsim.evaluate.pdm_score import pdm_score  # noqa: E402
    from navsim.planning.metric_caching.metric_cache import MetricCache  # noqa: E402

    if __package__:
        from .checkpoint_checks import EXPECTED_ANCHOR_SHA256, file_sha256, initialize_checked
    else:
        from checkpoint_checks import EXPECTED_ANCHOR_SHA256, file_sha256, initialize_checked

    SCORING_CONFIG = REPO_ROOT / "navsim/planning/script/config/pdm_scoring/default_scoring_parameters.yaml"
    ANCHOR_PATH = DATA_ROOT / "planning" / "trajectory_anchors_1024.npy"


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def verify_unpatched_repo_and_imports() -> str:
    navsim_path = Path(navsim.__file__).resolve()
    try:
        navsim_path.relative_to(REPO_ROOT)
    except ValueError as exc:
        raise RuntimeError(
            f"navsim imported from wrong path: {navsim_path} (must be inside {REPO_ROOT})"
        ) from exc

    tree_sha, file_count = compute_rfworld_tree_sha256(REPO_ROOT)
    if file_count != EXPECTED_RFWORLD_FILE_COUNT or tree_sha != EXPECTED_RFWORLD_TREE_SHA256:
        raise RuntimeError(
            "RFWorld source tree mismatch vs unpatched e7435529! "
            f"got files={file_count} sha256={tree_sha}, "
            f"expected files={EXPECTED_RFWORLD_FILE_COUNT} sha256={EXPECTED_RFWORLD_TREE_SHA256}"
        )

    if (REPO_ROOT / ".git").exists():
        head = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
        if head != EXPECTED_HEAD:
            raise RuntimeError(f"RFWorld HEAD mismatch: {head} != {EXPECTED_HEAD}")

        porcelain = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True
        ).strip()
        if porcelain:
            raise RuntimeError(f"RFWorld repo is dirty! Refusing to run:\n{porcelain}")
    else:
        top_proc = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        if top_proc.returncode == 0:
            top = Path(top_proc.stdout.strip()).resolve()
            rel_repo = REPO_ROOT.relative_to(top).as_posix()
            tag_check = subprocess.run(
                ["git", "rev-parse", "--verify", f"refs/tags/{EXPECTED_RFWORLD_BASELINE_TAG}"],
                cwd=str(top),
                capture_output=True,
                text=True,
            )
            if tag_check.returncode == 0:
                diff_out = subprocess.check_output(
                    ["git", "diff", EXPECTED_RFWORLD_BASELINE_TAG, "--", rel_repo],
                    cwd=str(top),
                    text=True,
                ).strip()
                if diff_out:
                    raise RuntimeError(
                        f"Vendored {rel_repo} differs from tag {EXPECTED_RFWORLD_BASELINE_TAG}!"
                    )

    return tree_sha


def validate_eval_root(eval_root: Path) -> Path:
    return validate_output_dir(eval_root, FORBIDDEN_WRITE_ROOTS, label="eval_root", reject_ancestors=True)


def build_streaming_sensor_config(slice_indices: List[int]) -> SensorConfig:
    """
    Match RFWorldFeatureBuilder._get_camera_feature (which only reads cameras[-1] cam_f0/cam_l0/cam_r0)
    and 4-frame LiDAR without modifying unpatched RFWorld_agent.py.
    """
    cur_idx = [slice_indices[-1]]
    return SensorConfig(
        cam_f0=cur_idx,
        cam_l0=cur_idx,
        cam_l1=False,
        cam_l2=False,
        cam_r0=cur_idx,
        cam_r1=False,
        cam_r2=False,
        cam_b0=False,
        lidar_pc=slice_indices,
    )


def run_safety_guard() -> Dict[str, Optional[float]]:
    return run_host_safety_guard(
        SAFETY_SCRIPT,
        min_c_gib=MIN_C_FREE_GIB,
        min_e_gib=MIN_E_FREE_GIB,
        min_ram_mib=MIN_RAM_AVAIL_MB,
    )


def stream_tar_url(
    url: str,
    dest_dir: Path,
    strip_components: int = 3,
    n_workers: int = 8,
    chunk_mb: int = 4,
    max_retries: int = 5,
    required_rel_paths: Optional[Set[str]] = None,
    *,
    proxy_url: Optional[str] = None,
    bypass_env_proxy: bool = False,
    source_label: Optional[str] = None,
    use_requests: Optional[bool] = None,
    connect_timeout: float = 15.0,
    read_timeout: float = 60.0,
    inner_retries: int = 9,
    chunk_bytes: Optional[int] = None,
    refresh_cooldown_s: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    return _stream_tar_url(
        url,
        dest_dir,
        strip_components=strip_components,
        n_workers=n_workers,
        chunk_mb=chunk_mb,
        max_retries=max_retries,
        required_rel_paths=required_rel_paths,
        proxy_url=proxy_url,
        bypass_env_proxy=bypass_env_proxy,
        source_label=source_label,
        use_requests=use_requests,
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
        inner_retries=inner_retries,
        chunk_bytes=chunk_bytes,
        refresh_cooldown_s=refresh_cooldown_s,
        sleep_fn=sleep_fn,
        log_fn=log,
    )


def stream_shard_with_fallback(
    kind: str,
    shard_idx: int,
    dest_dir: Path,
    sources: Sequence[SourceSpec],
    *,
    dl_workers: int = 4,
    strip_components: int = 3,
    chunk_mb: int = 4,
    max_retries: int = 3,
    required_rel_paths: Optional[Set[str]] = None,
    use_requests: Optional[bool] = None,
    connect_timeout: float = 15.0,
    read_timeout: float = 60.0,
    inner_retries: int = 9,
    chunk_bytes: Optional[int] = None,
    refresh_cooldown_s: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    return _stream_shard_with_fallback(
        kind,
        shard_idx,
        dest_dir,
        sources,
        dl_workers=dl_workers,
        strip_components=strip_components,
        chunk_mb=chunk_mb,
        max_retries=max_retries,
        required_rel_paths=required_rel_paths,
        use_requests=use_requests,
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
        inner_retries=inner_retries,
        chunk_bytes=chunk_bytes,
        refresh_cooldown_s=refresh_cooldown_s,
        sleep_fn=sleep_fn,
        log_fn=log,
    )


def build_navtest_manifest() -> Tuple[SceneLoader, Dict[str, List[str]], Dict[str, Set[str]]]:
    navtest_cfg = OmegaConf.load(
        REPO_ROOT / "navsim/planning/script/config/common/scene_filter/navtest.yaml"
    )
    scene_filter: SceneFilter = instantiate(navtest_cfg)
    scene_loader = SceneLoader(
        sensor_blobs_path=None,
        data_path=TEST_LOGS_DIR,
        scene_filter=scene_filter,
        sensor_config=SensorConfig.build_no_sensors(),
    )
    if len(scene_loader.tokens) != 12146:
        raise RuntimeError(f"Expected 12146 navtest tokens, got {len(scene_loader.tokens)}")

    log_to_tokens = scene_loader.get_tokens_list_per_log()
    log_to_req_files: Dict[str, Set[str]] = {}
    for log_name, tokens in log_to_tokens.items():
        req: Set[str] = set()
        for tok in tokens:
            frames = scene_loader.scene_frames_dicts[tok]
            cur_cams = frames[3]["cams"]
            for cname, cinfo in cur_cams.items():
                if cname.lower() in ("cam_f0", "cam_l0", "cam_r0"):
                    req.add(cinfo["data_path"])
            for fi in range(4):
                req.add(frames[fi]["lidar_path"])
        log_to_req_files[log_name] = req
    return scene_loader, log_to_tokens, log_to_req_files


def evaluation_identity(
    checkpoint_path: Path,
    log_to_tokens: Dict[str, List[str]],
    candidate_counts: Tuple[int, ...],
    tree_sha: str,
    max_logs: Optional[int],
) -> Dict[str, Any]:
    anchor_sha = file_sha256(ANCHOR_PATH)
    if anchor_sha != EXPECTED_ANCHOR_SHA256:
        raise RuntimeError(f"Unexpected anchor vocabulary: {ANCHOR_PATH}")
    return {
        "schema": 1,
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "anchor_sha256": anchor_sha,
        "candidate_counts": list(candidate_counts),
        "rfworld_tree_sha256": tree_sha,
        "scoring_config_sha256": file_sha256(SCORING_CONFIG),
        "navtest_manifest_sha256": compute_navtest_manifest_sha256(log_to_tokens),
        "max_logs": max_logs,
    }


def bind_eval_root(
    root: Path,
    identity: Dict[str, Any],
    *,
    check_only: bool = False,
    allow_existing_max_logs: bool = False,
) -> None:
    """Only reuse full evaluation logs whose inputs match this run exactly."""
    path = root / "evaluation_manifest.json"
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != identity:
            diff = sorted(k for k in set(previous) | set(identity) if previous.get(k) != identity.get(k))
            raise RuntimeError(f"Evaluation inputs differ ({diff}). Choose a new --eval-root: {root}")
        if (
            not allow_existing_max_logs
            and identity["max_logs"] is not None
            and any(root.glob("scores_*/*.csv"))
        ):
            raise RuntimeError("A --max-logs preflight must run fresh inference. Choose a new --eval-root.")
        return
    # Never assign an identity retroactively to results generated by older scripts.
    for pattern in ("scores_*", "gate_stats", "progress.json", "dryrun_summary.json", "final_*"):
        if any(root.glob(pattern)):
            raise RuntimeError(f"Unbound evaluation results in {root}. Choose a new --eval-root.")
    if not check_only:
        root.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            json.dump(identity, f, indent=2)
            f.write("\n")


def validate_score_rows(df: pd.DataFrame, expected_tokens: List[str], label: str) -> None:
    required = {"token", "valid", *METRIC_COLS}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{label}: missing columns {sorted(missing)}")
    if (
        len(df) != len(expected_tokens)
        or not df["token"].is_unique
        or set(df["token"]) != set(expected_tokens)
        or not df["valid"].eq(True).all()
    ):
        raise ValueError(f"{label}: invalid, duplicate or missing tokens")
    for key in METRIC_COLS:
        if not pd.api.types.is_numeric_dtype(df[key]) or not np.isfinite(df[key].to_numpy()).all():
            raise ValueError(f"{label}: invalid metric {key}")


def read_log_scores(root: Path, log_name: str, n: int, expected_tokens: List[str]) -> pd.DataFrame:
    path = root / f"scores_{n}" / f"{log_name}.csv"
    df = pd.read_csv(path, dtype={"token": str})
    validate_score_rows(df, expected_tokens, str(path))
    return df


def is_log_completed(
    eval_root: Path, log_name: str, expected_tokens: List[str], candidate_counts: Tuple[int, ...]
) -> bool:
    for n in candidate_counts:
        p = eval_root / f"scores_{n}" / f"{log_name}.csv"
        if not p.is_file():
            return False
        try:
            read_log_scores(eval_root, log_name, n, expected_tokens)
        except (OSError, ValueError, TypeError) as exc:
            log(f"[WARN] Invalid cached scores for {log_name}, N={n}: {exc}")
            return False
    gp = eval_root / "gate_stats" / f"{log_name}.json"
    if not gp.is_file():
        return False
    try:
        gd = json.loads(gp.read_text())
        if gd.get("num_tokens") != len(expected_tokens) or gd.get("log_name") != log_name:
            return False
        for key in ("sum_var_pop", "sum_var_sample", "sum_mean", "sum_ratio_gt1"):
            data = np.asarray(gd[key], dtype=float)
            if data.shape != (9,) or not np.isfinite(data).all():
                return False
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False
    return True


def build_batch_metric_cache(
    eval_root: Path, metric_cache_batch: Path, ready_logs: List[str], max_workers: int = 4
) -> None:
    if metric_cache_batch.exists():
        shutil.rmtree(metric_cache_batch)
    metric_cache_batch.mkdir(parents=True, exist_ok=True)

    logs_hydra = "[" + ",".join(ready_logs) + "]"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "navsim/planning/script/run_metric_caching.py"),
        "split=test",
        f"cache.cache_path={metric_cache_batch}",
        "scene_filter=navtest",
        "scene_filter.frame_interval=1",
        f"scene_filter.log_names={logs_hydra}",
        "worker=single_machine_thread_pool",
        "worker.use_process_pool=true",
        f"worker.max_workers={max_workers}",
    ]
    sub_env = os.environ.copy()
    sub_env["PYTHONPATH"] = str(REPO_ROOT)
    sub_env["NAVSIM_DEVKIT_ROOT"] = str(REPO_ROOT)
    sub_env["NAVSIM_EXP_ROOT"] = str(eval_root)
    sub_env["OPENSCENE_DATA_ROOT"] = str(DATA_ROOT)
    sub_env["RFWORLD_DATA_ROOT"] = str(DATA_ROOT)
    sub_env["NUPLAN_MAPS_ROOT"] = str(DATA_ROOT / "maps")
    sub_env["NUPLAN_MAP_VERSION"] = "nuplan-maps-v1.0"

    log(f"Building fresh metric_cache_batch for {len(ready_logs)} ready logs ({max_workers} workers)...")
    t0 = time.time()
    res = subprocess.run(cmd, env=sub_env, capture_output=True, text=True)
    if res.returncode != 0:
        log(f"[ERROR] run_metric_caching.py failed:\nSTDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}")
        raise RuntimeError(f"Metric caching failed for logs {ready_logs}")
    log(f"[OK] Built metric_cache_batch in {time.time() - t0:.1f}s")


def _init_pdm_worker(
    scoring_cfg_path: str, candidate_counts: Tuple[int, ...], repo_root_str: str
) -> None:
    """Backwards-compatible wrapper delegating to spawn-safe `navtest_pdm_worker.init_pdm_worker`."""
    init_pdm_worker(repo_root_str, scoring_cfg_path, candidate_counts)


def _score_token_task(
    task: Tuple[str, str, Dict[int, np.ndarray]]
) -> Tuple[str, Dict[int, Dict[str, Any]]]:
    """Backwards-compatible wrapper delegating to spawn-safe `navtest_pdm_worker.score_token_task`."""
    return score_token_task(task)


def load_rfworld_agent_gpu(checkpoint_path: Path, agent_factory=None) -> RFWorldAgent:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    cfg = RFWorldConfig()
    cfg.resnet34_path = str(DATA_ROOT / "checkpoints" / "resnet34.pth")
    cfg.cluster_file_path = str(ANCHOR_PATH)

    factory = RFWorldAgent if agent_factory is None else agent_factory
    agent = factory(
        config=cfg,
        trajectory_sampling=TrajectorySampling(time_horizon=4, interval_length=0.5),
        lr=1e-4,
        checkpoint_path=str(checkpoint_path),
    )
    checked = initialize_checked(agent, checkpoint_path, ANCHOR_PATH)
    log(f"Verified {checked['checked_tensors']} tensors, global_step={checked['global_step']}")
    agent.to("cuda:0")
    return agent


def infer_token_all_candidates(
    agent: RFWorldAgent, features_gpu: Dict[str, torch.Tensor], candidate_counts: Tuple[int, ...]
) -> Tuple[Dict[int, np.ndarray], Dict[str, List[float]]]:
    model = agent.RFWorld_model
    trajs: Dict[int, np.ndarray] = {}

    with torch.no_grad():
        # 1. N = 1024 + FutureBEVSEReadout 9-step gate statistics
        model.inference_num_trajectory_candidates = 1024
        model.is_eval = True
        enc = model.process_trajectory_and_reward(
            features_gpu,
            targets=None,
            use_inference_candidates=True,
            enable_aux_map_outputs=False,
        )
        im_rewards = enc["results"]["reward_scores"]
        reward_embedding = enc["results"]["reward_embedding"]
        im_rewards_softmax = torch.softmax(im_rewards, dim=-1)
        sim_rewards_list = [head(reward_embedding).sigmoid() for head in model.sim_reward_heads]
        final_rewards = model.weighted_reward_calculation(im_rewards_softmax, sim_rewards_list)
        poses_1024 = model.select_best_trajectory_from_candidates(
            final_rewards, enc["candidate_trajectories"]
        )
        if 1024 in candidate_counts:
            trajs[1024] = poses_1024.squeeze(0).detach().cpu().numpy().astype(np.float32)

        ro = model.future_bev_readout
        bev_st_flat = enc["bev_st_flat"]
        B, HW, C = bev_st_flat.shape
        bev_st = bev_st_flat.permute(0, 2, 1).reshape(B, C, 8, 8)
        context = F.adaptive_avg_pool2d(bev_st, output_size=1).flatten(1)
        gates = []
        for t_idx in range(ro.total_future_steps):
            t_embed = ro.time_embedding.weight[t_idx].unsqueeze(0).expand(B, -1)
            cond = ro.pre_norm(context + t_embed)
            gate = 2.0 * ro.excitation(cond)
            gates.append(gate[0])
        gates_t = torch.stack(gates, dim=0)
        gate_stat = {
            "var_pop": gates_t.var(dim=-1, unbiased=False).detach().cpu().tolist(),
            "var_sample": gates_t.var(dim=-1, unbiased=True).detach().cpu().tolist(),
            "mean": gates_t.mean(dim=-1).detach().cpu().tolist(),
            "ratio_gt1": (gates_t > 1.0).float().mean(dim=-1).detach().cpu().tolist(),
        }

        for n in candidate_counts:
            if n == 1024:
                continue
            model.inference_num_trajectory_candidates = n
            pred = model.forward_test(features_gpu)
            trajs[n] = pred["trajectory"].squeeze(0).detach().cpu().numpy().astype(np.float32)

        model.inference_num_trajectory_candidates = 1024

    return trajs, gate_stat


def evaluate_ready_logs(
    eval_root: Path,
    blobs_dir: Path,
    metric_cache_batch: Path,
    ready_logs: List[str],
    log_to_tokens: Dict[str, List[str]],
    agent: RFWorldAgent,
    candidate_counts: Tuple[int, ...],
    pdm_workers: int = 4,
    cache_workers: int = 4,
    *,
    build_cache: bool = True,
    cleanup_staged: bool = True,
) -> None:
    if build_cache:
        build_batch_metric_cache(eval_root, metric_cache_batch, ready_logs, max_workers=cache_workers)
    elif not metric_cache_batch.is_dir():
        raise FileNotFoundError(f"External metric cache directory not found: {metric_cache_batch}")
    metric_cache_loader = MetricCacheLoader(metric_cache_batch)

    navtest_cfg = OmegaConf.load(
        REPO_ROOT / "navsim/planning/script/config/common/scene_filter/navtest.yaml"
    )
    sf: SceneFilter = instantiate(navtest_cfg)
    sf.log_names = ready_logs
    scene_loader = SceneLoader(
        sensor_blobs_path=blobs_dir,
        data_path=TEST_LOGS_DIR,
        scene_filter=sf,
        sensor_config=build_streaming_sensor_config(agent.slice_indices),
    )
    builders = agent.get_feature_builders()

    total_batch_tokens = sum(len(log_to_tokens[l]) for l in ready_logs)
    log(f"Running RTX 4090 IEEE-FP32 inference for {len(ready_logs)} logs ({total_batch_tokens} tokens)...")
    t_inf0 = time.time()

    scoring_tasks: List[Tuple[str, str, Dict[int, np.ndarray]]] = []
    token_to_log: Dict[str, str] = {}
    log_gate_accum: Dict[str, Dict[str, Any]] = {}

    for log_name in ready_logs:
        tokens = log_to_tokens[log_name]
        sum_vp = np.zeros(9, dtype=np.float64)
        sum_vs = np.zeros(9, dtype=np.float64)
        sum_mn = np.zeros(9, dtype=np.float64)
        sum_rg = np.zeros(9, dtype=np.float64)

        for tok in tokens:
            agent_input = scene_loader.get_agent_input_from_token(tok)
            feats: Dict[str, torch.Tensor] = {}
            for b in builders:
                feats.update(b.compute_features(agent_input))
            feats_gpu = {k: v.unsqueeze(0).to("cuda:0", non_blocking=True) for k, v in feats.items()}
            trajs, gstat = infer_token_all_candidates(agent, feats_gpu, candidate_counts)

            sum_vp += np.asarray(gstat["var_pop"], dtype=np.float64)
            sum_vs += np.asarray(gstat["var_sample"], dtype=np.float64)
            sum_mn += np.asarray(gstat["mean"], dtype=np.float64)
            sum_rg += np.asarray(gstat["ratio_gt1"], dtype=np.float64)

            cache_file = metric_cache_loader.metric_cache_paths.get(tok)
            if cache_file is None:
                raise RuntimeError(f"Missing metric cache for token {tok} in log {log_name}")
            scoring_tasks.append((tok, str(cache_file), trajs))
            token_to_log[tok] = log_name

        log_gate_accum[log_name] = {
            "log_name": log_name,
            "num_tokens": len(tokens),
            "sum_var_pop": sum_vp.tolist(),
            "sum_var_sample": sum_vs.tolist(),
            "sum_mean": sum_mn.tolist(),
            "sum_ratio_gt1": sum_rg.tolist(),
        }

    torch.cuda.synchronize()
    t_inf = time.time() - t_inf0
    log(
        f"[OK] GPU inference done: {total_batch_tokens} tokens in {t_inf:.1f}s "
        f"({t_inf/max(total_batch_tokens,1)*1000:.1f} ms/token)"
    )

    scoring_cfg_path = str(SCORING_CONFIG)
    t_sc0 = time.time()
    per_log_rows: Dict[str, Dict[int, List[Dict[str, Any]]]] = {
        l: {n: [] for n in candidate_counts} for l in ready_logs
    }
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=pdm_workers,
        mp_context=mp_ctx,
        initializer=init_pdm_worker,
        initargs=(str(REPO_ROOT), scoring_cfg_path, candidate_counts),
    ) as pool:
        for tok, res_by_n in pool.map(score_token_task, scoring_tasks, chunksize=8):
            lname = token_to_log[tok]
            for n in candidate_counts:
                if not res_by_n[n].get("valid", False):
                    raise RuntimeError(f"PDM scoring failed for token={tok} N={n}: {res_by_n[n]}")
                per_log_rows[lname][n].append(res_by_n[n])

    log(f"[OK] PDM simulation scoring done in {time.time() - t_sc0:.1f}s")

    for log_name in ready_logs:
        for n in candidate_counts:
            out_dir = eval_root / f"scores_{n}"
            out_dir.mkdir(parents=True, exist_ok=True)
            df = pd.DataFrame(per_log_rows[log_name][n])
            validate_score_rows(df, log_to_tokens[log_name], f"{log_name}, N={n}")
            tmp_p = out_dir / f".{log_name}.csv.tmp"
            final_p = out_dir / f"{log_name}.csv"
            df.to_csv(tmp_p, index=False)
            os.replace(tmp_p, final_p)

        g_dir = eval_root / "gate_stats"
        g_dir.mkdir(parents=True, exist_ok=True)
        tmp_g = g_dir / f".{log_name}.json.tmp"
        final_g = g_dir / f"{log_name}.json"
        tmp_g.write_text(json.dumps(log_gate_accum[log_name], indent=2))
        os.replace(tmp_g, final_g)

    if cleanup_staged:
        for log_name in ready_logs:
            ldir = blobs_dir / log_name
            if ldir.exists():
                shutil.rmtree(ldir)
        if metric_cache_batch.exists():
            shutil.rmtree(metric_cache_batch)
        log(f"[OK] Cleaned temp sensor blobs & metric_cache_batch for {len(ready_logs)} completed logs")
    else:
        log(f"[OK] Preserved external staged blobs & metric_cache_batch for {len(ready_logs)} completed logs")
    gc.collect()


def aggregate_progress(
    eval_root: Path,
    checkpoint_path: Path,
    log_to_tokens: Dict[str, List[str]],
    candidate_counts: Tuple[int, ...],
    last_shard: int,
    t_start: float,
    identity: Dict[str, Any],
    write_final: bool = False,
    max_logs: Optional[int] = None,
    tree_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    if json.loads((eval_root / "evaluation_manifest.json").read_text(encoding="utf-8")) != identity:
        raise RuntimeError("Evaluation manifest changed during scoring")
    if write_final and (max_logs is not None or identity["max_logs"] is not None):
        raise RuntimeError("Refusing to publish partial results as a full navtest evaluation")
    completed_logs = sorted(
        l for l, toks in log_to_tokens.items() if is_log_completed(eval_root, l, toks, candidate_counts)
    )
    completed_tokens = sum(len(log_to_tokens[l]) for l in completed_logs)
    if write_final and (completed_tokens != 12146 or len(completed_logs) != len(log_to_tokens)):
        raise RuntimeError(f"Incomplete navtest results: {completed_tokens}/12146 valid tokens")
    summary: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": identity["checkpoint_sha256"],
        "evaluation_manifest": identity,
        "repo_root": str(REPO_ROOT),
        "rfworld_tree_sha256": tree_sha256,
        "navsim_file": str(Path(navsim.__file__).resolve()),
        "geo_env": INJECTED_GEO_ENV,
        "partial_run": max_logs is not None,
        "max_logs": max_logs,
        "last_shard_processed": last_shard,
        "completed_logs": len(completed_logs),
        "completed_log_names": completed_logs if max_logs is not None else None,
        "total_logs": len(log_to_tokens),
        "completed_tokens": completed_tokens,
        "total_tokens": 12146,
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
        "metrics_pct": {},
    }

    if completed_logs:
        for n in candidate_counts:
            dfs = [read_log_scores(eval_root, l, n, log_to_tokens[l]) for l in completed_logs]
            merged = pd.concat(dfs, ignore_index=True)
            means = {c: round(float(merged[c].mean(skipna=False)) * 100.0, 4) for c in METRIC_COLS}
            summary["metrics_pct"][str(n)] = means
            if write_final:
                if len(merged) != 12146 or not merged["token"].is_unique:
                    raise RuntimeError(f"N={n}: expected 12146 unique tokens")
                avg_row = merged[METRIC_COLS].mean(skipna=False)
                avg_row["token"] = "average"
                avg_row["valid"] = True
                merged_with_avg = pd.concat([merged, pd.DataFrame([avg_row])], ignore_index=True)
                tmp_final_csv = eval_root / f".final_navtest_{n}.csv.tmp"
                merged_with_avg.to_csv(tmp_final_csv, index=False)
                os.replace(tmp_final_csv, eval_root / f"final_navtest_{n}.csv")

        tot_tok = 0
        s_vp = np.zeros(9, dtype=np.float64)
        s_vs = np.zeros(9, dtype=np.float64)
        s_mn = np.zeros(9, dtype=np.float64)
        s_rg = np.zeros(9, dtype=np.float64)
        for l in completed_logs:
            gd = json.loads((eval_root / "gate_stats" / f"{l}.json").read_text())
            tot_tok += gd["num_tokens"]
            s_vp += np.asarray(gd["sum_var_pop"], dtype=np.float64)
            s_vs += np.asarray(gd["sum_var_sample"], dtype=np.float64)
            s_mn += np.asarray(gd["sum_mean"], dtype=np.float64)
            s_rg += np.asarray(gd["sum_ratio_gt1"], dtype=np.float64)
        summary["gate_stats"] = {
            "num_tokens": tot_tok,
            "var_pop": [round(float(x), 6) for x in (s_vp / max(tot_tok, 1))],
            "var_sample": [round(float(x), 6) for x in (s_vs / max(tot_tok, 1))],
            "mean": [round(float(x), 6) for x in (s_mn / max(tot_tok, 1))],
            "ratio_gt1": [round(float(x), 6) for x in (s_rg / max(tot_tok, 1))],
        }
        if write_final:
            if tot_tok != 12146:
                raise RuntimeError(f"Expected 12146 gate records, got {tot_tok}")
            atomic_write_json(eval_root / "final_gate_stats.json", summary["gate_stats"])

    summary["resources"] = run_safety_guard()
    atomic_write_json(eval_root / "progress.json", summary)
    if write_final:
        atomic_write_json(eval_root / "final_summary.json", summary)
    return summary


def _parse_only_logs(raw: Optional[str], valid_logs: Set[str]) -> Optional[List[str]]:
    if raw is None:
        return None
    parsed: List[str] = []
    seen: Set[str] = set()
    for part in raw.split(","):
        name = part.strip()
        if not name:
            continue
        if name not in valid_logs:
            raise ValueError(f"Unknown log name in --only-logs: {name!r}")
        if name not in seen:
            seen.add(name)
            parsed.append(name)
    if not parsed:
        raise ValueError("--only-logs was provided but contained no log names")
    return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Isolated 32-shard streaming navtest evaluator for unpatched RFWorld (e7435529)."
    )
    parser.add_argument("--rfworld-repo", type=Path, default=DEFAULT_REPO_ROOT, help="Path to unpatched RFWorld e7435529")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="Dataset root containing navsim_logs/test, maps, checkpoints, planning")
    parser.add_argument("--safety-script", type=Path, default=DEFAULT_SAFETY_SCRIPT, help="Host safety guard script")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to trained Lightning .ckpt")
    parser.add_argument(
        "--eval-root",
        type=Path,
        default=None,
        help="Output directory (must NOT be inside protected legacy exp/dataset/RFWorld directories)",
    )
    parser.add_argument(
        "--candidate-counts",
        type=str,
        default="1024,512,256",
        help="Comma-separated candidate counts (default: 1024,512,256; use 1024 for fastest Table 1 eval)",
    )
    parser.add_argument(
        "--download-sources",
        type=str,
        default=",".join(DEFAULT_DOWNLOAD_SOURCES),
        help="Ordered comma-separated download sources (default: modelscope,hf-mirror; optional: hf-proxy)",
    )
    parser.add_argument(
        "--proxy",
        type=str,
        default=DEFAULT_PROXY,
        help=f"HTTP proxy URL used by hf-proxy source (default: {DEFAULT_PROXY})",
    )
    parser.add_argument(
        "--hf-endpoint",
        type=str,
        default=None,
        help="Legacy explicit HF endpoint override (e.g. https://hf-mirror.com); overrides --download-sources when set",
    )
    parser.add_argument("--start-shard", type=int, default=0)
    parser.add_argument("--end-shard", type=int, default=31)
    parser.add_argument("--dl-workers", type=int, default=8)
    parser.add_argument("--dl-retries", type=int, default=3, help="Outer retry attempts per download source before fallback")
    parser.add_argument("--pdm-workers", type=int, default=4)
    parser.add_argument("--cache-workers", type=int, default=4)
    parser.add_argument(
        "--max-logs",
        type=int,
        default=None,
        help="Stop cleanly after evaluating N navtest logs (e.g. --max-logs 1 for pre-flight dry-run)",
    )
    parser.add_argument("--skip-download-if-present", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Verify imports, guards, manifest, and GPU model load, then exit")
    parser.add_argument(
        "--external-blobs-dir",
        type=Path,
        default=None,
        help="Read-only pre-staged sensor blobs directory (disables download and blob cleanup)",
    )
    parser.add_argument(
        "--external-metric-cache-dir",
        type=Path,
        default=None,
        help="Read-only pre-staged metric_cache_batch directory (disables cache build and cache cleanup)",
    )
    parser.add_argument(
        "--only-logs",
        type=str,
        default=None,
        help="Comma-separated navtest log names to evaluate (manifest stays bound to full 12,146-scene run)",
    )
    parser.add_argument(
        "--skip-finalize",
        action="store_true",
        help="Skip final 12,146-scene / dryrun aggregation (use --finalize-only once all shards finish)",
    )
    parser.add_argument(
        "--finalize-only",
        action="store_true",
        help="Validate all committed per-log CSVs/gate_stats and write final_navtest_*.csv + final_summary.json without GPU load",
    )
    parser.add_argument(
        "--dump-manifest",
        type=Path,
        default=None,
        help="Write verified manifest + identity JSON after pre-flight checks (used by eval_navtest_multi.py)",
    )
    parser.add_argument(
        "--dump-navtest-manifest",
        type=Path,
        default=None,
        help="CPU-only: verify unpatched RFWorld tree and dump full navtest manifest JSON without checkpoint/GPU",
    )
    parser.add_argument(
        "--shard-idx",
        type=int,
        default=None,
        help="Optional shard index tag recorded in progress.json during staged child runs",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None, *, agent_factory=None, model_identity=None) -> None:
    parser = build_arg_parser()
    if (agent_factory is None) != (model_identity is None):
        raise ValueError("Custom evaluators must bind a model identity and factory together")
    args = parser.parse_args(argv)

    if args.max_logs is not None and args.max_logs < 1:
        raise ValueError(f"--max-logs must be >= 1, got {args.max_logs}")
    if args.dl_workers < 1 or args.pdm_workers < 1 or args.cache_workers < 1 or args.dl_retries < 1:
        raise ValueError("Worker counts and --dl-retries must be >= 1")
    if args.start_shard < 0 or args.end_shard > 31 or args.start_shard > args.end_shard:
        raise ValueError(f"Invalid shard range: {args.start_shard}..{args.end_shard} (must be within 0..31)")

    staged_mode = (args.external_blobs_dir is not None) or (args.external_metric_cache_dir is not None)
    if args.dump_navtest_manifest is not None:
        if args.check_only or args.finalize_only or staged_mode or args.only_logs is not None:
            raise ValueError(
                "--dump-navtest-manifest cannot be combined with --check-only, --finalize-only, "
                "--external-*, or --only-logs"
            )
        dump_path = validate_output_dir(
            args.dump_navtest_manifest, FORBIDDEN_WRITE_ROOTS, label="dump_navtest_manifest", reject_ancestors=True
        )
        tree_sha = verify_unpatched_repo_and_imports()
        _, log_to_tokens, log_to_req_files = build_navtest_manifest()
        navtest_manifest_sha = compute_navtest_manifest_sha256(log_to_tokens)
        scoring_config_sha = file_sha256(SCORING_CONFIG)
        payload = {
            "schema": 1,
            "rfworld_tree_sha256": tree_sha,
            "navtest_manifest_sha256": navtest_manifest_sha,
            "scoring_config_sha256": scoring_config_sha,
            "total_logs": len(log_to_tokens),
            "total_tokens": sum(len(v) for v in log_to_tokens.values()),
            "log_to_tokens": {k: list(v) for k, v in sorted(log_to_tokens.items())},
            "log_to_req_files": {k: sorted(v) for k, v in sorted(log_to_req_files.items())},
        }
        atomic_write_json(dump_path, payload)
        log(f"[OK] Wrote CPU-only navtest manifest dump to {dump_path} ({len(log_to_tokens)} logs)")
        return

    if args.checkpoint is None or args.eval_root is None:
        parser.error("--checkpoint and --eval-root are required unless --dump-navtest-manifest is specified")

    if (args.external_blobs_dir is None) != (args.external_metric_cache_dir is None):
        raise ValueError("Both --external-blobs-dir and --external-metric-cache-dir must be provided together")
    if args.finalize_only and (args.check_only or staged_mode or args.only_logs is not None or args.skip_finalize):
        raise ValueError(
            "--finalize-only cannot be combined with --check-only, --external-*, --only-logs, or --skip-finalize"
        )

    sources = parse_download_sources(
        args.download_sources,
        proxy=args.proxy,
        hf_endpoint=args.hf_endpoint,
    )

    tree_sha = verify_unpatched_repo_and_imports()
    eval_root = validate_eval_root(args.eval_root)
    checkpoint_path = args.checkpoint.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    dump_manifest_path: Optional[Path] = None
    if args.dump_manifest is not None:
        dump_manifest_path = validate_output_dir(
            args.dump_manifest, FORBIDDEN_WRITE_ROOTS, label="dump_manifest", reject_ancestors=True
        )

    candidate_counts = tuple(int(x.strip()) for x in args.candidate_counts.split(",") if x.strip())
    if not candidate_counts or min(candidate_counts) <= 0 or len(set(candidate_counts)) != len(candidate_counts):
        raise ValueError("--candidate-counts requires unique positive counts")

    if staged_mode:
        blobs_dir = args.external_blobs_dir.expanduser().resolve()
        metric_cache_batch = args.external_metric_cache_dir.expanduser().resolve()
        if not blobs_dir.is_dir():
            raise FileNotFoundError(f"External blobs directory not found: {blobs_dir}")
        if not metric_cache_batch.is_dir():
            raise FileNotFoundError(f"External metric cache directory not found: {metric_cache_batch}")
    else:
        blobs_dir = eval_root / "_tmp_sensor_blobs_test"
        metric_cache_batch = eval_root / "_tmp_metric_cache_batch"

    t_start = time.time()
    log("=== Initializing Isolated RFWorld (e7435529) Streaming navtest Evaluator ===")
    log(f"navsim.__file__     = {Path(navsim.__file__).resolve()}")
    log(f"rfworld_tree_sha256 = {tree_sha}")
    log(f"geo_env             = {INJECTED_GEO_ENV}")
    log(f"checkpoint          = {checkpoint_path}")
    log(f"eval_root           = {eval_root}")
    log(
        f"candidates          = {candidate_counts} | max_logs={args.max_logs} | "
        f"staged={staged_mode} | finalize_only={args.finalize_only}"
    )
    if not staged_mode and not args.finalize_only:
        src_desc = ", ".join(f"{s.name}(w={s.effective_workers(args.dl_workers)})" for s in sources)
        log(f"download_sources    = [{src_desc}] (retries/source={args.dl_retries})")

    res0 = run_safety_guard()
    log(f"Initial resources: {res0}")

    _, log_to_tokens, log_to_req_files = build_navtest_manifest()
    target_logs = set(log_to_tokens.keys())
    log(f"Loaded navtest manifest: {len(target_logs)} logs, 12146 tokens")

    only_logs = _parse_only_logs(args.only_logs, target_logs)
    identity = evaluation_identity(checkpoint_path, log_to_tokens, candidate_counts, tree_sha, args.max_logs)
    if model_identity is not None:
        identity["model"] = model_identity
    log(f"checkpoint_sha256   = {identity['checkpoint_sha256']}")

    if args.finalize_only:
        if not (eval_root / "evaluation_manifest.json").is_file():
            raise RuntimeError(f"Cannot --finalize-only: missing evaluation_manifest.json in {eval_root}")
        bind_eval_root(eval_root, identity, check_only=True, allow_existing_max_logs=True)
        completed_set = {
            l for l, toks in log_to_tokens.items() if is_log_completed(eval_root, l, toks, candidate_counts)
        }
        last_shard_val = args.shard_idx if args.shard_idx is not None else args.end_shard
        if args.max_logs is not None:
            if len(completed_set) < args.max_logs:
                raise RuntimeError(
                    f"Dry-run incomplete: completed {len(completed_set)} logs < requested --max-logs={args.max_logs}"
                )
            dryrun_summary = aggregate_progress(
                eval_root,
                checkpoint_path,
                log_to_tokens,
                candidate_counts=candidate_counts,
                last_shard=last_shard_val,
                t_start=t_start,
                identity=identity,
                write_final=False,
                max_logs=args.max_logs,
                tree_sha256=tree_sha,
            )
            atomic_write_json(eval_root / "dryrun_summary.json", dryrun_summary)
            log(
                f"=== [MAX-LOGS FINALIZE-ONLY PASS] Completed {len(completed_set)} log(s) "
                f"({dryrun_summary['completed_tokens']} tokens) ==="
            )
            log(json.dumps(dryrun_summary, indent=2))
            return

        missing_logs = sorted(target_logs - completed_set)
        if missing_logs:
            raise RuntimeError(f"Incomplete evaluation! Missing {len(missing_logs)} logs: {missing_logs[:10]}")
        final_summary = aggregate_progress(
            eval_root,
            checkpoint_path,
            log_to_tokens,
            candidate_counts=candidate_counts,
            last_shard=last_shard_val,
            t_start=t_start,
            identity=identity,
            write_final=True,
            max_logs=None,
            tree_sha256=tree_sha,
        )
        log("=== FULL 12,146-SCENARIO NAVTEST EVALUATION COMPLETE ===")
        log(json.dumps(final_summary, indent=2))
        return

    allow_existing_max_logs = False
    if staged_mode and args.only_logs is not None and args.skip_finalize and args.max_logs is not None:
        allow_existing_max_logs = True

    bind_eval_root(
        eval_root,
        identity,
        check_only=True,
        allow_existing_max_logs=allow_existing_max_logs,
    )

    if staged_mode:
        completed_before = {
            l for l, toks in log_to_tokens.items() if is_log_completed(eval_root, l, toks, candidate_counts)
        }
        if only_logs is not None:
            if args.max_logs is not None:
                overlap = [l for l in only_logs if l in completed_before]
                if overlap:
                    raise RuntimeError(
                        f"A --max-logs preflight must run fresh inference (already completed: {overlap}). "
                        "Choose a new --eval-root."
                    )
                if len(completed_before) + len(only_logs) > args.max_logs:
                    raise RuntimeError(
                        f"Requested --only-logs ({len(only_logs)}) plus completed ({len(completed_before)}) "
                        f"exceeds --max-logs={args.max_logs}"
                    )
            staged_ready_logs = [l for l in only_logs if l not in completed_before]
            missing_on_disk = [
                l for l in staged_ready_logs if not is_log_ready_on_disk(blobs_dir, l, log_to_req_files[l])
            ]
            if missing_on_disk:
                raise RuntimeError(
                    f"External blobs dir {blobs_dir} is missing required files for logs: {missing_on_disk}"
                )
        else:
            staged_ready_logs = sorted(
                l for l in (target_logs - completed_before) if is_log_ready_on_disk(blobs_dir, l, log_to_req_files[l])
            )
            if args.max_logs is not None:
                remaining_quota = max(0, args.max_logs - len(completed_before))
                staged_ready_logs = staged_ready_logs[:remaining_quota]

        if not args.check_only and not staged_ready_logs:
            bind_eval_root(eval_root, identity, allow_existing_max_logs=allow_existing_max_logs)
            prog = aggregate_progress(
                eval_root,
                checkpoint_path,
                log_to_tokens,
                candidate_counts=candidate_counts,
                last_shard=args.shard_idx if args.shard_idx is not None else -1,
                t_start=t_start,
                identity=identity,
                write_final=False,
                max_logs=args.max_logs,
                tree_sha256=tree_sha,
            )
            log(f"[STAGED] 0 uncompleted logs to evaluate ({prog['completed_logs']}/{len(target_logs)} done).")
            if args.skip_finalize:
                return
            completed_set = {
                l for l, toks in log_to_tokens.items() if is_log_completed(eval_root, l, toks, candidate_counts)
            }
            if args.max_logs is not None:
                if len(completed_set) < args.max_logs:
                    raise RuntimeError(
                        f"Dry-run incomplete: completed {len(completed_set)} logs < requested --max-logs={args.max_logs}"
                    )
                atomic_write_json(eval_root / "dryrun_summary.json", prog)
                return
            missing_logs = sorted(target_logs - completed_set)
            if missing_logs:
                raise RuntimeError(f"Incomplete evaluation! Missing {len(missing_logs)} logs: {missing_logs[:10]}")
            aggregate_progress(
                eval_root,
                checkpoint_path,
                log_to_tokens,
                candidate_counts=candidate_counts,
                last_shard=args.shard_idx if args.shard_idx is not None else args.end_shard,
                t_start=t_start,
                identity=identity,
                write_final=True,
                max_logs=None,
                tree_sha256=tree_sha,
            )
            return

    agent = load_rfworld_agent_gpu(checkpoint_path, agent_factory)
    if file_sha256(checkpoint_path) != identity["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint changed during loading. Evaluate an immutable snapshot.")
    log(f"Loaded {type(agent).__name__} on cuda:0 (IEEE-FP32, allow_tf32=False, sensor_cfg=cur_cam+4lidar)")

    if dump_manifest_path is not None:
        manifest_payload = {
            "schema": 1,
            "checkpoint": str(checkpoint_path),
            "eval_root": str(eval_root),
            "rfworld_tree_sha256": tree_sha,
            "candidate_counts": list(candidate_counts),
            "max_logs": args.max_logs,
            "identity": identity,
            "log_to_tokens": {k: list(v) for k, v in sorted(log_to_tokens.items())},
            "log_to_req_files": {k: sorted(v) for k, v in sorted(log_to_req_files.items())},
        }
        atomic_write_json(dump_manifest_path, manifest_payload)
        log(f"[OK] Wrote verified manifest dump to {dump_manifest_path}")

    if args.check_only:
        log("[CHECK-ONLY PASS] All repo/tree-hash/guard/geo-env/manifest/checkpoint checks passed cleanly.")
        return

    bind_eval_root(eval_root, identity, allow_existing_max_logs=allow_existing_max_logs)

    if staged_mode:
        log(
            f"[STAGED] Evaluating {len(staged_ready_logs)} log(s) using external blobs={blobs_dir} "
            f"and external metric_cache={metric_cache_batch}"
        )
        evaluate_ready_logs(
            eval_root,
            blobs_dir,
            metric_cache_batch,
            staged_ready_logs,
            log_to_tokens,
            agent,
            candidate_counts=candidate_counts,
            pdm_workers=args.pdm_workers,
            cache_workers=args.cache_workers,
            build_cache=False,
            cleanup_staged=False,
        )
        last_shard_val = args.shard_idx if args.shard_idx is not None else -1
        prog = aggregate_progress(
            eval_root,
            checkpoint_path,
            log_to_tokens,
            candidate_counts=candidate_counts,
            last_shard=last_shard_val,
            t_start=t_start,
            identity=identity,
            write_final=False,
            max_logs=args.max_logs,
            tree_sha256=tree_sha,
        )
        m_main = prog["metrics_pct"].get(str(candidate_counts[0]), {})
        log(
            f"[STAGED PROGRESS] logs={prog['completed_logs']}/{len(target_logs)} | "
            f"tokens={prog['completed_tokens']}/12146 | "
            f"running N={candidate_counts[0]} PDMS={m_main.get('score')} "
            f"(NC={m_main.get('no_at_fault_collisions')}, DAC={m_main.get('drivable_area_compliance')}, "
            f"EP={m_main.get('ego_progress')})"
        )
        if args.skip_finalize:
            log("[OK] Staged batch complete (--skip-finalize set; external staged inputs preserved).")
            return
        completed_set = {
            l for l, toks in log_to_tokens.items() if is_log_completed(eval_root, l, toks, candidate_counts)
        }
        if args.max_logs is not None:
            if len(completed_set) < args.max_logs:
                raise RuntimeError(
                    f"Dry-run incomplete: completed {len(completed_set)} logs < requested --max-logs={args.max_logs}"
                )
            atomic_write_json(eval_root / "dryrun_summary.json", prog)
            log(f"=== [MAX-LOGS DRY-RUN PASS] Completed {len(completed_set)} log(s) ({prog['completed_tokens']} tokens) ===")
            return
        missing_logs = sorted(target_logs - completed_set)
        if missing_logs:
            raise RuntimeError(f"Incomplete evaluation! Missing {len(missing_logs)} logs: {missing_logs[:10]}")
        final_summary = aggregate_progress(
            eval_root,
            checkpoint_path,
            log_to_tokens,
            candidate_counts=candidate_counts,
            last_shard=last_shard_val,
            t_start=t_start,
            identity=identity,
            write_final=True,
            max_logs=None,
            tree_sha256=tree_sha,
        )
        log("=== FULL 12,146-SCENARIO NAVTEST EVALUATION COMPLETE ===")
        log(json.dumps(final_summary, indent=2))
        return

    blobs_dir.mkdir(parents=True, exist_ok=True)
    active_target_logs = set(only_logs) if only_logs is not None else target_logs

    completed_set = {
        l for l, toks in log_to_tokens.items() if is_log_completed(eval_root, l, toks, candidate_counts)
    }
    log(f"Already completed logs at startup: {len(completed_set)}/{len(target_logs)}")

    last_shard_run = args.start_shard - 1
    for shard_idx in range(args.start_shard, args.end_shard + 1):
        completed_set = {
            l for l, toks in log_to_tokens.items() if is_log_completed(eval_root, l, toks, candidate_counts)
        }
        remaining_logs = active_target_logs - completed_set
        if not remaining_logs:
            log("All requested navtest logs already completed! Stopping shard loop early.")
            break
        if args.max_logs is not None and len(completed_set) >= args.max_logs:
            log(f"Reached --max-logs={args.max_logs} ({len(completed_set)} completed). Stopping shard loop.")
            break

        last_shard_run = shard_idx
        log(f"================ SHARD {shard_idx:02d} / 31 ================")
        run_safety_guard()

        ready_now = sorted(
            l for l in remaining_logs if is_log_ready_on_disk(blobs_dir, l, log_to_req_files[l])
        )
        if not (args.skip_download_if_present and shard_idx == args.start_shard and ready_now):
            remaining_req_paths: Set[str] = set()
            for rem_log in remaining_logs:
                remaining_req_paths.update(log_to_req_files[rem_log])

            cam_ok, _ = is_shard_done_marker_valid(blobs_dir, "camera", shard_idx, remaining_logs)
            if cam_ok:
                log(
                    f"[SKIP] Shard {shard_idx:02d} camera already staged "
                    f"({shard_marker_path(blobs_dir, 'camera', shard_idx).name} valid)"
                )
            else:
                cam_res = stream_shard_with_fallback(
                    "camera",
                    shard_idx,
                    blobs_dir,
                    sources,
                    dl_workers=args.dl_workers,
                    strip_components=3,
                    max_retries=args.dl_retries,
                    required_rel_paths=remaining_req_paths,
                )
                write_shard_done_marker(
                    blobs_dir,
                    "camera",
                    shard_idx,
                    source=cam_res.get("source"),
                    requested_logs=remaining_logs,
                    seen_logs=cam_res.get("seen_logs", []),
                    extracted_rel_paths=cam_res.get("extracted_rel_paths", []),
                    kept_bytes=cam_res.get("kept_bytes", 0),
                )

            run_safety_guard()
            lid_ok, _ = is_shard_done_marker_valid(blobs_dir, "lidar", shard_idx, remaining_logs)
            if lid_ok:
                log(
                    f"[SKIP] Shard {shard_idx:02d} lidar already staged "
                    f"({shard_marker_path(blobs_dir, 'lidar', shard_idx).name} valid)"
                )
            else:
                lid_res = stream_shard_with_fallback(
                    "lidar",
                    shard_idx,
                    blobs_dir,
                    sources,
                    dl_workers=args.dl_workers,
                    strip_components=3,
                    max_retries=args.dl_retries,
                    required_rel_paths=remaining_req_paths,
                )
                write_shard_done_marker(
                    blobs_dir,
                    "lidar",
                    shard_idx,
                    source=lid_res.get("source"),
                    requested_logs=remaining_logs,
                    seen_logs=lid_res.get("seen_logs", []),
                    extracted_rel_paths=lid_res.get("extracted_rel_paths", []),
                    kept_bytes=lid_res.get("kept_bytes", 0),
                )

        for entry in list(blobs_dir.iterdir()):
            if entry.is_dir() and (entry.name not in active_target_logs or entry.name in completed_set):
                shutil.rmtree(entry)

        ready_logs = sorted(
            l for l in remaining_logs if is_log_ready_on_disk(blobs_dir, l, log_to_req_files[l])
        )
        if args.max_logs is not None:
            remaining_quota = max(0, args.max_logs - len(completed_set))
            ready_logs = ready_logs[:remaining_quota]

        pending_on_disk = sorted(
            e.name for e in blobs_dir.iterdir() if e.is_dir() and e.name not in ready_logs
        )
        log(f"Shard {shard_idx:02d}: READY logs={len(ready_logs)}, buffered straddling logs={len(pending_on_disk)}")

        if ready_logs:
            evaluate_ready_logs(
                eval_root,
                blobs_dir,
                metric_cache_batch,
                ready_logs,
                log_to_tokens,
                agent,
                candidate_counts=candidate_counts,
                pdm_workers=args.pdm_workers,
                cache_workers=args.cache_workers,
            )
        remove_shard_done_markers(blobs_dir, shard_idx)

        prog = aggregate_progress(
            eval_root,
            checkpoint_path,
            log_to_tokens,
            candidate_counts=candidate_counts,
            last_shard=shard_idx,
            t_start=t_start,
            identity=identity,
            write_final=False,
            max_logs=args.max_logs,
            tree_sha256=tree_sha,
        )
        m_main = prog["metrics_pct"].get(str(candidate_counts[0]), {})
        log(
            f"[PROGRESS] shards={shard_idx+1}/32 | logs={prog['completed_logs']}/{len(target_logs)} | "
            f"tokens={prog['completed_tokens']}/12146 | "
            f"running N={candidate_counts[0]} PDMS={m_main.get('score')} "
            f"(NC={m_main.get('no_at_fault_collisions')}, DAC={m_main.get('drivable_area_compliance')}, "
            f"EP={m_main.get('ego_progress')}) | "
            f"C_free={prog['resources']['c_free_gib']} GiB, "
            f"E_free={prog['resources']['e_free_gib']} GiB, "
            f"RAM_avail={prog['resources']['ram_avail_mib']} MiB"
        )

        if args.max_logs is not None and prog["completed_logs"] >= args.max_logs:
            break

    if args.skip_finalize:
        log("[OK] Shard loop finished (--skip-finalize set; run --finalize-only to emit final summaries).")
        return

    completed_set = {
        l for l, toks in log_to_tokens.items() if is_log_completed(eval_root, l, toks, candidate_counts)
    }

    if args.max_logs is not None:
        if len(completed_set) < args.max_logs:
            raise RuntimeError(
                f"Dry-run incomplete: completed {len(completed_set)} logs < requested --max-logs={args.max_logs}"
            )
        if blobs_dir.exists():
            shutil.rmtree(blobs_dir)
        if metric_cache_batch.exists():
            shutil.rmtree(metric_cache_batch)
        dryrun_summary = aggregate_progress(
            eval_root,
            checkpoint_path,
            log_to_tokens,
            candidate_counts=candidate_counts,
            last_shard=last_shard_run,
            t_start=t_start,
            identity=identity,
            write_final=False,
            max_logs=args.max_logs,
            tree_sha256=tree_sha,
        )
        atomic_write_json(eval_root / "dryrun_summary.json", dryrun_summary)
        log(f"=== [MAX-LOGS DRY-RUN PASS] Completed {len(completed_set)} log(s) ({dryrun_summary['completed_tokens']} tokens) ===")
        log(json.dumps(dryrun_summary, indent=2))
        return

    missing_logs = sorted(target_logs - completed_set)
    if missing_logs:
        raise RuntimeError(f"Incomplete evaluation! Missing {len(missing_logs)} logs: {missing_logs[:10]}")

    if blobs_dir.exists():
        shutil.rmtree(blobs_dir)
    if metric_cache_batch.exists():
        shutil.rmtree(metric_cache_batch)

    final_summary = aggregate_progress(
        eval_root,
        checkpoint_path,
        log_to_tokens,
        candidate_counts=candidate_counts,
        last_shard=args.end_shard,
        t_start=t_start,
        identity=identity,
        write_final=True,
        max_logs=None,
        tree_sha256=tree_sha,
    )
    log("=== FULL 12,146-SCENARIO NAVTEST EVALUATION COMPLETE ===")
    log(json.dumps(final_summary, indent=2))


if __name__ == "__main__":
    main()
