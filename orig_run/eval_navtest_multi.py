#!/usr/bin/env python3
"""
Strictly subprocess-isolated single-pass multi-checkpoint navtest orchestrator for
unpatched RFWorld (e7435529), with crash-safe permanent local `navtest` caching.

Design invariants:
  - Streams each of the 32 camera+lidar shards (~205.43 GiB total) ONCE into a
    dedicated ephemeral `--stage-dir` outside every target `--eval-root` and outside
    any `--persist-cache-dir` / `--use-cache-dir`.
  - Builds `metric_cache_batch` ONCE per shard in isolated `<stage_dir>/metric_cache_batch`
    (never running `run_metric_caching.py` directly on a permanent cache directory).
  - When `--persist-cache-dir <cache_dir>` is enabled:
      * Verifies each ready log's filtered sensor blobs (`st_size > 0`) and XZ+pickle
        `metric_cache.pkl` files, atomically promotes them into `<cache_dir>/blobs/<log>`
        and `<cache_dir>/metric_cache/<log>`, atomically updates
        `<cache_dir>/metric_cache/metadata/metric_cache_metadata_node_0.csv`, and verifies
        `<cache_dir>` BEFORE invoking target `eval_navtest_orig.py` subprocesses directly
        against `--external-blobs-dir <cache_dir>/blobs` and
        `--external-metric-cache-dir <cache_dir>/metric_cache`.
      * Defaults the Windows `E:` host disk safety floor to 25 GiB (`--min-e-free-gib`).
      * Fast-paths already-cached logs (skipping download and/or metric caching) and
        atomically seals `<cache_dir>/cache_manifest.json` once all 136 logs / 12,146
        tokens verify cleanly.
  - When `--use-cache-dir <cache_dir>` is enabled: strictly READ-ONLY offline mode
    (zero downloads, zero `run_metric_caching.py`, zero writes to `<cache_dir>`).
  - Supports standalone zero-GPU `--verify-cache-only` cache auditing.
  - Evaluates each target checkpoint in a fresh isolated `eval_navtest_orig.py` subprocess
    guaranteeing 0 shared GPU/CUDA/PyTorch/PDMScorer state and flat ~1.9 GiB VRAM
    (parent orchestrator imports zero torch/CUDA/navsim/pandas).
  - Union-resume & barrier verification before cleaning ephemeral staging files.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

if __package__:
    from .navtest_stream_utils import (
        DEFAULT_DOWNLOAD_SOURCES,
        DEFAULT_PROXY,
        METRIC_COLS,
        MIN_E_FREE_GIB,
        PERSIST_CACHE_MIN_E_FREE_GIB,
        SourceSpec,
        atomic_write_json,
        audit_navtest_cache,
        bind_eval_root_manifest_stdlib,
        compute_forbidden_write_roots,
        configure_geo_env,
        default_log,
        is_log_completed_stdlib,
        is_log_ready_on_disk,
        is_shard_done_marker_valid,
        metric_cache_pkl_path,
        parse_download_sources,
        paths_overlap,
        promote_log_dir_atomically,
        remove_shard_done_markers,
        run_host_safety_guard,
        seal_cache_manifest,
        shard_marker_path,
        stream_shard_with_fallback,
        sync_metric_cache_metadata_csv,
        validate_cache_manifest_file,
        validate_eval_root_manifest_stdlib,
        validate_gate_stats_file,
        validate_output_dir,
        validate_score_csv_file,
        verify_cached_log_blobs,
        verify_cached_log_metric_cache,
        verify_metric_cache_metadata_csv,
        write_shard_done_marker,
    )
else:
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    from navtest_stream_utils import (
        DEFAULT_DOWNLOAD_SOURCES,
        DEFAULT_PROXY,
        METRIC_COLS,
        MIN_E_FREE_GIB,
        PERSIST_CACHE_MIN_E_FREE_GIB,
        SourceSpec,
        atomic_write_json,
        audit_navtest_cache,
        bind_eval_root_manifest_stdlib,
        compute_forbidden_write_roots,
        configure_geo_env,
        default_log,
        is_log_completed_stdlib,
        is_log_ready_on_disk,
        is_shard_done_marker_valid,
        metric_cache_pkl_path,
        parse_download_sources,
        paths_overlap,
        promote_log_dir_atomically,
        remove_shard_done_markers,
        run_host_safety_guard,
        seal_cache_manifest,
        shard_marker_path,
        stream_shard_with_fallback,
        sync_metric_cache_metadata_csv,
        validate_cache_manifest_file,
        validate_eval_root_manifest_stdlib,
        validate_gate_stats_file,
        validate_output_dir,
        validate_score_csv_file,
        verify_cached_log_blobs,
        verify_cached_log_metric_cache,
        verify_metric_cache_metadata_csv,
        write_shard_done_marker,
    )


RFW_ROOT = Path(os.environ.get("RFW_ROOT", "/home/hnh/rfworld_work")).resolve()
DEFAULT_REPO_ROOT = Path(os.environ.get("RFWORLD_REPO", str(PROJECT_ROOT / "RFWorld"))).resolve()
DEFAULT_DATA_ROOT = Path(os.environ.get("RFWORLD_DATA_ROOT", str(RFW_ROOT / "dataset"))).resolve()
DEFAULT_SAFETY_SCRIPT = Path(os.environ.get("SAFETY_SCRIPT", str(SCRIPT_DIR / "check_host_safety.sh"))).resolve()
DEFAULT_EVAL_SCRIPT = (SCRIPT_DIR / "eval_navtest_orig.py").resolve()

_LABEL_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SHARD_STATE_SCHEMA = 1


@dataclass(frozen=True)
class TargetSpec:
    label: str
    checkpoint: Path
    eval_root: Path


def parse_target_spec(raw: str) -> TargetSpec:
    parts = raw.split("::")
    if len(parts) != 3:
        raise ValueError(
            f"Invalid --target {raw!r}; expected '<label>::<checkpoint_path>::<eval_root>'"
        )
    label, ckpt_raw, eval_root_raw = (p.strip() for p in parts)
    if not label or not _LABEL_RE.match(label):
        raise ValueError(
            f"Invalid target label {label!r}; must match ^[A-Za-z0-9._-]+$"
        )
    if not ckpt_raw or not eval_root_raw:
        raise ValueError(f"Empty checkpoint or eval_root in --target {raw!r}")
    return TargetSpec(
        label=label,
        checkpoint=Path(ckpt_raw).expanduser().resolve(),
        eval_root=Path(eval_root_raw).expanduser().resolve(),
    )


def validate_targets_and_stage(
    targets: Sequence[TargetSpec],
    stage_dir: Path,
    forbidden_roots: Sequence[Path],
    *,
    require_checkpoints_exist: bool = True,
) -> Tuple[List[TargetSpec], Path]:
    if not targets:
        raise ValueError("At least one --target <label>::<checkpoint>::<eval_root> is required")

    resolved_stage = validate_output_dir(
        stage_dir, forbidden_roots, label="stage_dir", reject_ancestors=True
    )

    seen_labels: Set[str] = set()
    validated: List[TargetSpec] = []
    for t in targets:
        if t.label in seen_labels:
            raise ValueError(f"Duplicate target label: {t.label!r}")
        seen_labels.add(t.label)

        if require_checkpoints_exist and not t.checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found for target {t.label!r}: {t.checkpoint}")

        resolved_eval = validate_output_dir(
            t.eval_root, forbidden_roots, label=f"eval_root({t.label})", reject_ancestors=True
        )
        if paths_overlap(resolved_stage, resolved_eval):
            raise ValueError(
                f"stage_dir ({resolved_stage}) must be strictly outside target {t.label!r} "
                f"eval_root ({resolved_eval}) with no parent/child overlap"
            )
        for prev in validated:
            if paths_overlap(prev.eval_root, resolved_eval):
                raise ValueError(
                    f"Targets {prev.label!r} ({prev.eval_root}) and {t.label!r} ({resolved_eval}) "
                    "must have distinct, non-overlapping --eval-root directories"
                )
        validated.append(
            TargetSpec(label=t.label, checkpoint=t.checkpoint, eval_root=resolved_eval)
        )

    return validated, resolved_stage


def validate_cache_dirs(
    persist_cache_dir: Optional[Path],
    use_cache_dir: Optional[Path],
    *,
    stage_dir: Optional[Path],
    targets: Sequence[TargetSpec],
    forbidden_roots: Sequence[Path],
) -> Tuple[Optional[Path], Optional[Path]]:
    """
    Validate `--persist-cache-dir` and `--use-cache-dir` path boundaries:
      - Mutually exclusive.
      - `--persist-cache-dir` MUST NOT fall inside/overlap `forbidden_roots`, `stage_dir`,
        or any target `eval_root`.
      - `--use-cache-dir` MUST exist as a directory and MUST NOT overlap `stage_dir`
        or any target `eval_root`.
    """
    if persist_cache_dir is not None and use_cache_dir is not None:
        raise ValueError("--persist-cache-dir and --use-cache-dir are mutually exclusive")

    if persist_cache_dir is not None:
        resolved_persist = validate_output_dir(
            persist_cache_dir, forbidden_roots, label="persist_cache_dir", reject_ancestors=True
        )
        if stage_dir is not None and paths_overlap(resolved_persist, stage_dir):
            raise ValueError(
                f"persist_cache_dir ({resolved_persist}) must be strictly outside stage_dir "
                f"({stage_dir}) with no parent/child overlap"
            )
        for t in targets:
            if paths_overlap(resolved_persist, t.eval_root):
                raise ValueError(
                    f"persist_cache_dir ({resolved_persist}) must not overlap target {t.label!r} "
                    f"eval_root ({t.eval_root})"
                )
        return resolved_persist, None

    if use_cache_dir is not None:
        resolved_use = use_cache_dir.expanduser().resolve()
        if not resolved_use.is_dir():
            raise FileNotFoundError(f"--use-cache-dir directory not found: {resolved_use}")
        if stage_dir is not None and paths_overlap(resolved_use, stage_dir):
            raise ValueError(
                f"use_cache_dir ({resolved_use}) must be strictly outside stage_dir "
                f"({stage_dir}) with no parent/child overlap"
            )
        for t in targets:
            if paths_overlap(resolved_use, t.eval_root):
                raise ValueError(
                    f"use_cache_dir ({resolved_use}) must not overlap target {t.label!r} "
                    f"eval_root ({t.eval_root})"
                )
        return None, resolved_use

    return None, None


def resolve_min_e_free_gib(
    explicit_min_e_free_gib: Optional[float],
    *,
    persist_cache_enabled: bool,
) -> float:
    if explicit_min_e_free_gib is not None:
        if not math.isfinite(explicit_min_e_free_gib) or explicit_min_e_free_gib <= 0:
            raise ValueError(
                f"--min-e-free-gib must be a positive finite number, got {explicit_min_e_free_gib}"
            )
        return float(explicit_min_e_free_gib)
    if persist_cache_enabled:
        return PERSIST_CACHE_MIN_E_FREE_GIB
    return MIN_E_FREE_GIB


def _infer_env_prefix(python_bin: Path) -> Path:
    candidates: List[Path] = []
    expanded = python_bin.expanduser()
    bin_prefix = expanded.parent.parent
    candidates.append(bin_prefix)
    try:
        resolved_prefix = expanded.resolve().parent.parent
        if resolved_prefix != bin_prefix:
            candidates.append(resolved_prefix)
    except OSError:
        pass
    try:
        if expanded == Path(sys.executable) or expanded.resolve() == Path(sys.executable).resolve():
            sys_pref = Path(sys.prefix).resolve()
            if sys_pref not in candidates:
                candidates.append(sys_pref)
    except OSError:
        pass
    if os.environ.get("CONDA_PREFIX"):
        conda_pref = Path(os.environ["CONDA_PREFIX"]).expanduser().resolve()
        if conda_pref not in candidates:
            candidates.append(conda_pref)

    for cand in candidates:
        if (cand / "share" / "proj").is_dir() or (cand / "share" / "gdal").is_dir():
            return cand
    return candidates[0]


def build_shared_metric_cache(
    *,
    python_bin: Path,
    rfworld_repo: Path,
    data_root: Path,
    stage_dir: Path,
    metric_cache_batch: Path,
    ready_logs: Sequence[str],
    max_workers: int = 4,
    log_fn: Callable[[str], None] = default_log,
) -> None:
    if metric_cache_batch.exists():
        shutil.rmtree(metric_cache_batch)
    metric_cache_batch.mkdir(parents=True, exist_ok=True)

    logs_hydra = "[" + ",".join(ready_logs) + "]"
    cmd = [
        str(python_bin),
        str(rfworld_repo / "navsim/planning/script/run_metric_caching.py"),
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
    configure_geo_env(prefix=_infer_env_prefix(python_bin), env=sub_env)
    sub_env["PYTHONPATH"] = str(rfworld_repo)
    sub_env["NAVSIM_DEVKIT_ROOT"] = str(rfworld_repo)
    sub_env["NAVSIM_EXP_ROOT"] = str(stage_dir)
    sub_env["OPENSCENE_DATA_ROOT"] = str(data_root)
    sub_env["RFWORLD_DATA_ROOT"] = str(data_root)
    sub_env["NUPLAN_MAPS_ROOT"] = str(data_root / "maps")
    sub_env["NUPLAN_MAP_VERSION"] = "nuplan-maps-v1.0"

    log_fn(
        f"Building shared metric_cache_batch for {len(ready_logs)} log(s) ({max_workers} workers)..."
    )
    t0 = time.time()
    res = subprocess.run(cmd, env=sub_env, capture_output=True, text=True)
    if res.returncode != 0:
        log_fn(
            "[ERROR] run_metric_caching.py failed:\n"
            f"STDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}"
        )
        raise RuntimeError(f"Metric caching failed for logs {list(ready_logs)}")
    log_fn(f"[OK] Built shared metric_cache_batch in {time.time() - t0:.1f}s")


def _run_child_eval(
    cmd: Sequence[str],
    *,
    label: str,
    phase: str,
    env: Optional[Dict[str, str]] = None,
    log_fn: Callable[[str], None] = default_log,
) -> None:
    log_fn(f"[{phase}] Launching isolated subprocess for target={label}: {' '.join(cmd)}")
    t0 = time.time()
    proc = subprocess.run(list(cmd), env=env, check=False)
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Child eval subprocess failed for target={label} during {phase} "
            f"(exit={proc.returncode}, elapsed={dt:.1f}s)"
        )
    log_fn(f"[{phase}] Target={label} subprocess exited cleanly in {dt:.1f}s")


def _child_env_with_min_e(min_e_gib: float) -> Dict[str, str]:
    sub_env = os.environ.copy()
    sub_env["MIN_E_FREE_GIB"] = f"{float(min_e_gib):g}"
    return sub_env


def _dump_navtest_manifest_cpu(
    *,
    python_bin: Path,
    eval_script: Path,
    rfworld_repo: Path,
    data_root: Path,
    safety_script: Path,
) -> Dict[str, Any]:
    """
    Invoke `eval_navtest_orig.py --dump-navtest-manifest` strictly on CPU (`CUDA_VISIBLE_DEVICES=""`)
    with ZERO targets and ZERO GPU usage to obtain the authoritative navtest manifest & digests.
    """
    with tempfile.TemporaryDirectory(prefix="navtest_manifest_") as tmp_dir:
        dump_path = Path(tmp_dir) / "navtest_manifest.json"
        cmd = [
            str(python_bin),
            str(eval_script),
            "--dump-navtest-manifest", str(dump_path),
            "--rfworld-repo", str(rfworld_repo),
            "--data-root", str(data_root),
            "--safety-script", str(safety_script),
        ]
        cpu_env = os.environ.copy()
        cpu_env["CUDA_VISIBLE_DEVICES"] = ""
        res = subprocess.run(cmd, env=cpu_env, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                "CPU-only --dump-navtest-manifest subprocess failed "
                f"(exit={res.returncode}):\nSTDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}"
            )
        if not dump_path.is_file():
            raise RuntimeError(f"--dump-navtest-manifest did not write {dump_path}")
        return json.loads(dump_path.read_text(encoding="utf-8"))


def _select_target_logs_for_batch(
    targets: Sequence[TargetSpec],
    completed_by_target: Dict[str, Set[str]],
    candidate_logs: Sequence[str],
    max_logs: Optional[int],
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]], List[str]]:
    need_by_target: Dict[str, List[str]] = {}
    barrier_logs_by_target: Dict[str, List[str]] = {}
    for t in targets:
        done_t = completed_by_target[t.label]
        if max_logs is not None:
            quota_t = max(0, max_logs - len(done_t))
            selected_t = [l for l in candidate_logs if l not in done_t][:quota_t]
            need_by_target[t.label] = selected_t
            barrier_logs_by_target[t.label] = selected_t
        else:
            need_by_target[t.label] = [l for l in candidate_logs if l not in done_t]
            barrier_logs_by_target[t.label] = list(candidate_logs)
    batch_logs = sorted({l for logs_t in need_by_target.values() for l in logs_t})
    return need_by_target, barrier_logs_by_target, batch_logs


def _promote_logs_to_persist_cache(
    *,
    stage_blobs_dir: Optional[Path],
    stage_mc_dir: Optional[Path],
    persist_cache_dir: Path,
    promote_blob_logs: Sequence[str],
    promote_mc_logs: Sequence[str],
    all_verify_logs: Sequence[str],
    log_to_tokens: Dict[str, List[str]],
    log_to_req_files: Dict[str, Set[str]],
    keep_stage: bool,
    log_fn: Callable[[str], None] = default_log,
) -> None:
    """
    Verify & atomically promote staged blobs and metric_cache into `persist_cache_dir`,
    rebuild `<persist_cache_dir>/metric_cache/metadata/metric_cache_metadata_node_0.csv`,
    and verify `persist_cache_dir` BEFORE target evaluation begins.
    """
    persist_blobs_dir = persist_cache_dir / "blobs"
    persist_mc_dir = persist_cache_dir / "metric_cache"
    promoted_blobs = 0
    promoted_mc = 0

    for log_name in promote_blob_logs:
        assert stage_blobs_dir is not None
        did_promote, _, _ = promote_log_dir_atomically(
            stage_blobs_dir / log_name,
            persist_blobs_dir,
            log_name,
            lambda root, ln: verify_cached_log_blobs(root, ln, log_to_req_files[ln]),
            keep_source=keep_stage,
        )
        if did_promote:
            promoted_blobs += 1

    for log_name in promote_mc_logs:
        assert stage_mc_dir is not None
        did_promote, _, _ = promote_log_dir_atomically(
            stage_mc_dir / log_name,
            persist_mc_dir,
            log_name,
            lambda root, ln: verify_cached_log_metric_cache(root, ln, log_to_tokens[ln]),
            keep_source=keep_stage,
        )
        if did_promote:
            promoted_mc += 1

    for log_name in all_verify_logs:
        b_ok, _, _, b_reason = verify_cached_log_blobs(
            persist_blobs_dir, log_name, log_to_req_files[log_name]
        )
        if not b_ok:
            raise RuntimeError(
                f"Permanent cache blob verification failed after promotion for {log_name}: {b_reason}"
            )
        m_ok, _, _, m_reason = verify_cached_log_metric_cache(
            persist_mc_dir, log_name, log_to_tokens[log_name]
        )
        if not m_ok:
            raise RuntimeError(
                f"Permanent cache metric_cache verification failed after promotion for {log_name}: {m_reason}"
            )

    csv_path, entry_count = sync_metric_cache_metadata_csv(persist_mc_dir, log_to_tokens)
    csv_ok, csv_reason = verify_metric_cache_metadata_csv(
        persist_mc_dir, {l: log_to_tokens[l] for l in all_verify_logs}
    )
    if not csv_ok:
        raise RuntimeError(
            f"Permanent cache metric_cache metadata verification failed ({csv_path}): {csv_reason}"
        )

    if not keep_stage:
        if stage_mc_dir is not None and stage_mc_dir.exists():
            shutil.rmtree(stage_mc_dir)
        if stage_blobs_dir is not None:
            for log_name in promote_blob_logs:
                ldir = stage_blobs_dir / log_name
                if ldir.exists():
                    shutil.rmtree(ldir)

    log_fn(
        f"[PERSIST-CACHE PROMOTED] verified {len(all_verify_logs)} log(s) in {persist_cache_dir} "
        f"(new blobs={promoted_blobs}, new metric_cache={promoted_mc}, metadata_entries={entry_count})"
    )


def _prepare_readonly_metric_cache_dir(
    *,
    use_cache_dir: Path,
    stage_dir: Path,
    required_log_to_tokens: Dict[str, List[str]],
    log_fn: Callable[[str], None] = default_log,
) -> Path:
    """
    Return the metric_cache directory to pass to `eval_navtest_orig.py --external-metric-cache-dir`
    in strictly READ-ONLY `--use-cache-dir` mode without ever writing inside `use_cache_dir`.
    """
    mc_dir = (use_cache_dir / "metric_cache").resolve()
    csv_ok, csv_reason = verify_metric_cache_metadata_csv(mc_dir, required_log_to_tokens)
    if csv_ok:
        return mc_dir

    # Cache was relocated (or metadata CSV missing) while all .pkl files passed verification:
    # synthesize an ephemeral read-only metadata index inside stage_dir pointing directly into mc_dir.
    index_dir = stage_dir / "_readonly_metric_cache_index"
    if index_dir.exists():
        shutil.rmtree(index_dir)
    metadata_dir = index_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    entries: List[str] = []
    for log_name in sorted(required_log_to_tokens.keys()):
        for tok in required_log_to_tokens[log_name]:
            p = metric_cache_pkl_path(mc_dir, log_name, tok)
            if not p.is_file():
                raise RuntimeError(f"Missing verified metric_cache.pkl in --use-cache-dir: {p}")
            entries.append(str(p))
    csv_path = metadata_dir / "metric_cache_metadata_node_0.csv"
    csv_path.write_text("file_name\n" + "\n".join(entries) + "\n", encoding="utf-8")
    log_fn(
        f"[USE-CACHE] {mc_dir} metadata CSV unusable ({csv_reason}); "
        f"synthesized read-only index in {index_dir} ({len(entries)} entries, 0 writes to cache_dir)"
    )
    return index_dir


def _evaluate_batch_and_verify_barrier(
    *,
    targets: Sequence[TargetSpec],
    identities: Dict[str, Dict[str, Any]],
    need_by_target: Dict[str, List[str]],
    barrier_logs_by_target: Dict[str, List[str]],
    blobs_dir: Path,
    metric_cache_dir: Path,
    log_to_tokens: Dict[str, List[str]],
    candidate_counts: Tuple[int, ...],
    candidate_counts_str: str,
    python_bin: Path,
    eval_script: Path,
    rfworld_repo: Path,
    data_root: Path,
    safety_script: Path,
    score_workers: int,
    metric_workers: int,
    max_logs: Optional[int],
    phase_tag: str,
    shard_idx_tag: Optional[int],
    eff_min_e_gib: float,
    log_fn: Callable[[str], None] = default_log,
) -> None:
    child_env = _child_env_with_min_e(eff_min_e_gib)
    for t in targets:
        logs_for_t = need_by_target[t.label]
        if not logs_for_t:
            log_fn(f"[{phase_tag}] target={t.label}: 0 uncompleted ready logs; skipping subprocess")
            continue
        run_host_safety_guard(safety_script, min_e_gib=eff_min_e_gib)
        cmd = [
            str(python_bin),
            str(eval_script),
            "--checkpoint", str(t.checkpoint),
            "--eval-root", str(t.eval_root),
            "--external-blobs-dir", str(blobs_dir),
            "--external-metric-cache-dir", str(metric_cache_dir),
            "--only-logs", ",".join(logs_for_t),
            "--skip-finalize",
            "--candidate-counts", candidate_counts_str,
            "--pdm-workers", str(score_workers),
            "--cache-workers", str(metric_workers),
            "--rfworld-repo", str(rfworld_repo),
            "--data-root", str(data_root),
            "--safety-script", str(safety_script),
        ]
        if shard_idx_tag is not None:
            cmd.extend(["--shard-idx", str(shard_idx_tag)])
        if max_logs is not None:
            cmd.extend(["--max-logs", str(max_logs)])
        _run_child_eval(
            cmd,
            label=t.label,
            phase=phase_tag,
            env=child_env,
            log_fn=log_fn,
        )

    verify_barrier_committed(
        targets,
        identities,
        barrier_logs_by_target,
        log_to_tokens,
        candidate_counts,
    )
    log_fn(
        f"[BARRIER OK] {phase_tag}: all {len(targets)} target(s) verified committed CSVs & gate_stats"
    )


def _load_shard_state(state_path: Path) -> Dict[str, Dict[str, Any]]:
    if not state_path.is_file():
        return {}
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and raw.get("schema") == _SHARD_STATE_SCHEMA and isinstance(raw.get("shards"), dict):
            return raw["shards"]
    except (OSError, ValueError):
        pass
    return {}


def _save_shard_state(state_path: Path, shards: Dict[str, Dict[str, Any]]) -> None:
    atomic_write_json(
        state_path,
        {
            "schema": _SHARD_STATE_SCHEMA,
            "updated_at": datetime.now().isoformat(),
            "shards": shards,
        },
    )


def bind_eval_root_manifests(
    targets: Sequence[TargetSpec],
    identities: Dict[str, Dict[str, Any]],
    *,
    log_fn: Callable[[str], None] = default_log,
) -> Dict[str, bool]:
    """
    Validate every target eval_root first, then atomically write
    `<eval_root>/evaluation_manifest.json` for targets where it does not yet exist.
    Refuses mismatches or unbound existing results before writing anything.
    """
    existing: Dict[str, bool] = {}
    for t in targets:
        existing[t.label] = validate_eval_root_manifest_stdlib(
            t.eval_root, identities[t.label], require_exists=False
        )

    newly_bound: Dict[str, bool] = {}
    for t in targets:
        mpath = t.eval_root / "evaluation_manifest.json"
        if existing[t.label]:
            newly_bound[t.label] = False
            log_fn(f"[STEP 0 MANIFEST] target={t.label}: verified existing {mpath}")
        else:
            wrote = bind_eval_root_manifest_stdlib(t.eval_root, identities[t.label])
            newly_bound[t.label] = wrote
            log_fn(f"[STEP 0 MANIFEST] target={t.label}: bound {mpath}")
    return newly_bound


def compute_union_resume_state(
    targets: Sequence[TargetSpec],
    identities: Dict[str, Dict[str, Any]],
    log_to_tokens: Dict[str, List[str]],
    candidate_counts: Sequence[int],
    *,
    max_logs: Optional[int] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]], Set[str]]:
    """
    Validate every target's manifest and completed logs, then compute per-target remaining logs
    and the UNION of remaining logs across all targets.
    """
    all_logs = set(log_to_tokens.keys())
    completed_by_target: Dict[str, Set[str]] = {}
    remaining_by_target: Dict[str, Set[str]] = {}

    for t in targets:
        has_manifest = validate_eval_root_manifest_stdlib(
            t.eval_root, identities[t.label], require_exists=False
        )
        if not has_manifest:
            done: Set[str] = set()
        else:
            done = {
                l
                for l, toks in log_to_tokens.items()
                if is_log_completed_stdlib(t.eval_root, l, toks, candidate_counts, log_fn=log_fn)
            }
        completed_by_target[t.label] = done
        if max_logs is not None and len(done) >= max_logs:
            remaining_by_target[t.label] = set()
        else:
            remaining_by_target[t.label] = all_logs - done

    union_remaining: Set[str] = set()
    for rem in remaining_by_target.values():
        union_remaining.update(rem)
    return completed_by_target, remaining_by_target, union_remaining


def verify_barrier_committed(
    targets: Sequence[TargetSpec],
    identities: Dict[str, Dict[str, Any]],
    required_logs_by_target: Dict[str, Sequence[str]],
    log_to_tokens: Dict[str, List[str]],
    candidate_counts: Sequence[int],
) -> None:
    """
    Barrier verification before deleting staged blobs / metric_cache_batch:
    Independently verifies that EVERY target has a valid matching evaluation_manifest.json
    and valid committed `scores_{N}/<log>.csv` + `gate_stats/<log>.json` for every
    required log in this shard batch.
    """
    failures: List[str] = []
    for t in targets:
        req_logs = list(required_logs_by_target.get(t.label, ()))
        if not req_logs:
            continue
        try:
            validate_eval_root_manifest_stdlib(
                t.eval_root, identities[t.label], require_exists=True
            )
        except Exception as exc:
            failures.append(f"{t.label}: manifest check failed ({exc})")
            continue

        for log_name in req_logs:
            expected_tokens = log_to_tokens[log_name]
            for n in candidate_counts:
                csv_path = t.eval_root / f"scores_{n}" / f"{log_name}.csv"
                try:
                    validate_score_csv_file(csv_path, expected_tokens, f"{t.label}:{log_name}:N={n}")
                except Exception as exc:
                    failures.append(str(exc))
            gate_path = t.eval_root / "gate_stats" / f"{log_name}.json"
            try:
                validate_gate_stats_file(gate_path, log_name, len(expected_tokens))
            except Exception as exc:
                failures.append(f"{t.label}:{exc}")

    if failures:
        preview = "; ".join(failures[:8])
        raise RuntimeError(
            f"Barrier verification failed ({len(failures)} error(s)); preserving staged blobs & metric cache: {preview}"
        )


def format_comparison_table(
    targets: Sequence[TargetSpec],
    summaries_by_label: Dict[str, Dict[str, Any]],
    candidate_counts: Sequence[int],
) -> str:
    headers = [
        "Target",
        "N",
        "Logs",
        "Tokens",
        "PDMS",
        "NC",
        "DAC",
        "DDC",
        "EP",
        "TTC",
        "Comfort",
        "EvalRoot",
    ]
    rows: List[List[str]] = []
    for t in targets:
        summary = summaries_by_label.get(t.label, {})
        metrics_pct = summary.get("metrics_pct", {})
        c_logs = str(summary.get("completed_logs", "?"))
        c_toks = str(summary.get("completed_tokens", "?"))
        for n in candidate_counts:
            m = metrics_pct.get(str(n), {})

            def _fmt(col: str) -> str:
                v = m.get(col)
                return f"{float(v):.4f}" if isinstance(v, (int, float)) else "N/A"

            rows.append(
                [
                    t.label,
                    str(n),
                    c_logs,
                    c_toks,
                    _fmt("score"),
                    _fmt("no_at_fault_collisions"),
                    _fmt("drivable_area_compliance"),
                    _fmt("driving_direction_compliance"),
                    _fmt("ego_progress"),
                    _fmt("time_to_collision_within_bound"),
                    _fmt("comfort"),
                    str(t.eval_root),
                ]
            )

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _fmt_row(vals: Sequence[str]) -> str:
        return " | ".join(vals[i].ljust(widths[i]) for i in range(len(headers)))

    sep = "-+-".join("-" * w for w in widths)
    lines = [_fmt_row(headers), sep]
    lines.extend(_fmt_row(r) for r in rows)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Strictly subprocess-isolated single-pass multi-checkpoint navtest evaluator."
    )
    parser.add_argument(
        "--target",
        action="append",
        default=None,
        help="Repeatable target spec: '<label>::<checkpoint_path>::<eval_root>' (required unless --verify-cache-only)",
    )
    parser.add_argument(
        "--stage-dir",
        type=Path,
        default=None,
        help="Ephemeral shared staging directory (outside every --eval-root and cache dir; required unless --verify-cache-only)",
    )
    parser.add_argument(
        "--persist-cache-dir",
        type=Path,
        default=None,
        help="Writable permanent navtest cache root (stores verified blobs/, metric_cache/, and sealed cache_manifest.json)",
    )
    parser.add_argument(
        "--use-cache-dir",
        type=Path,
        default=None,
        help="Strictly READ-ONLY permanent navtest cache root (offline mode: zero downloads, zero caching, zero writes to cache)",
    )
    parser.add_argument(
        "--verify-cache-only",
        action="store_true",
        help="Zero-GPU, zero-target standalone audit of --persist-cache-dir or --use-cache-dir across all navtest logs/tokens",
    )
    parser.add_argument(
        "--min-e-free-gib",
        type=float,
        default=None,
        help=(
            f"Minimum free space on /mnt/e in GiB checked before every shard "
            f"(default: {PERSIST_CACHE_MIN_E_FREE_GIB:g} when --persist-cache-dir is set, else {MIN_E_FREE_GIB:g})"
        ),
    )
    parser.add_argument(
        "--cache-batch-logs",
        type=int,
        default=16,
        help="Max logs per isolated child eval batch during cache-hit / --use-cache-dir fast path (default: 16)",
    )
    parser.add_argument(
        "--candidate-counts",
        type=str,
        default="1024,512,256",
        help="Comma-separated candidate counts (default: 1024,512,256)",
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
        help="Legacy explicit HF endpoint override (overrides --download-sources when set)",
    )
    parser.add_argument("--dl-workers", type=int, default=4, help="Base download workers (default: 4; ModelScope caps at 4, hf-mirror scales 8..16)")
    parser.add_argument("--dl-retries", type=int, default=3, help="Outer retry attempts per download source before fallback")
    parser.add_argument("--metric-workers", type=int, default=4, help="Worker processes for shared run_metric_caching.py")
    parser.add_argument("--score-workers", type=int, default=4, help="PDM scoring worker processes per child eval")
    parser.add_argument("--max-logs", type=int, default=None, help="Stop cleanly after evaluating N navtest logs per target (dry-run)")
    parser.add_argument("--start-shard", type=int, default=0)
    parser.add_argument("--end-shard", type=int, default=31)
    parser.add_argument("--check-only", action="store_true", help="Run isolated --check-only for every target without downloading")
    parser.add_argument(
        "--keep-stage",
        action="store_true",
        help="Preserve staged blobs and metric_cache_batch after barrier verification (for Gate B4 cross-checks)",
    )
    parser.add_argument("--rfworld-repo", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--safety-script", type=Path, default=DEFAULT_SAFETY_SCRIPT)
    parser.add_argument("--python-bin", type=Path, default=Path(sys.executable))
    parser.add_argument("--eval-script", type=Path, default=DEFAULT_EVAL_SCRIPT)
    return parser


def _run_verify_cache_only(
    *,
    persist_cache_dir: Optional[Path],
    use_cache_dir: Optional[Path],
    python_bin: Path,
    eval_script: Path,
    rfworld_repo: Path,
    data_root: Path,
    safety_script: Path,
    report_printer: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    cache_dir = persist_cache_dir if persist_cache_dir is not None else use_cache_dir
    assert cache_dir is not None
    read_only = use_cache_dir is not None

    manifest_dump = _dump_navtest_manifest_cpu(
        python_bin=python_bin,
        eval_script=eval_script,
        rfworld_repo=rfworld_repo,
        data_root=data_root,
        safety_script=safety_script,
    )
    log_to_tokens = {k: list(v) for k, v in manifest_dump["log_to_tokens"].items()}
    log_to_req_files = {k: set(v) for k, v in manifest_dump["log_to_req_files"].items()}
    navtest_manifest_sha = str(manifest_dump["navtest_manifest_sha256"])
    scoring_config_sha = str(manifest_dump["scoring_config_sha256"])

    audit = audit_navtest_cache(
        cache_dir,
        log_to_tokens,
        log_to_req_files,
        navtest_manifest_sha256=navtest_manifest_sha,
        scoring_config_sha256=scoring_config_sha,
        check_metadata_csv=True,
    )

    manifest_path = cache_dir / "cache_manifest.json"
    manifest_sealed = False
    manifest_valid = False
    manifest_reason = "not checked"

    if not read_only:
        if audit["all_logs_complete"]:
            sync_metric_cache_metadata_csv(cache_dir / "metric_cache", log_to_tokens)
            csv_ok, csv_reason = verify_metric_cache_metadata_csv(
                cache_dir / "metric_cache", log_to_tokens
            )
            audit["metadata_csv_valid"] = csv_ok
            audit["metadata_csv_reason"] = csv_reason
            if csv_ok:
                seal_cache_manifest(cache_dir, audit)
                manifest_sealed = True
                manifest_valid = True
                manifest_reason = "ok"
            else:
                manifest_reason = f"metadata CSV invalid: {csv_reason}"
        else:
            manifest_reason = "cache incomplete; manifest not sealed"
        passed = bool(audit["all_logs_complete"] and audit["metadata_csv_valid"] and manifest_sealed)
    else:
        if manifest_path.is_file():
            manifest_valid, _, manifest_reason = validate_cache_manifest_file(
                cache_dir,
                expected_navtest_manifest_sha256=navtest_manifest_sha,
                expected_scoring_config_sha256=scoring_config_sha,
                expected_total_logs=audit["total_logs"],
                expected_total_tokens=audit["total_tokens"],
            )
            passed = bool(audit["all_logs_complete"] and audit["metadata_csv_valid"] and manifest_valid)
        else:
            manifest_reason = "cache_manifest.json not present"
            passed = bool(audit["all_logs_complete"] and audit["metadata_csv_valid"])

    report: Dict[str, Any] = {
        "mode": "verify_cache_only",
        "status": "PASS" if passed else "FAIL",
        "cache_dir": str(cache_dir),
        "read_only": read_only,
        "total_logs": audit["total_logs"],
        "total_tokens": audit["total_tokens"],
        "verified_complete_logs": len(audit["verified_complete_logs"]),
        "verified_blob_logs": len(audit["verified_blob_logs"]),
        "verified_metric_cache_logs": len(audit["verified_metric_cache_logs"]),
        "missing_blob_logs_count": len(audit["missing_blob_logs"]),
        "missing_metric_cache_logs_count": len(audit["missing_metric_cache_logs"]),
        "missing_blob_logs": audit["missing_blob_logs"],
        "missing_metric_cache_logs": audit["missing_metric_cache_logs"],
        "total_blob_files": audit["total_blob_files"],
        "total_blob_bytes": audit["total_blob_bytes"],
        "total_metric_cache_files": audit["total_metric_cache_files"],
        "total_metric_cache_bytes": audit["total_metric_cache_bytes"],
        "metadata_csv_valid": audit["metadata_csv_valid"],
        "metadata_csv_reason": audit["metadata_csv_reason"],
        "manifest_present": manifest_path.is_file(),
        "manifest_sealed": manifest_sealed,
        "manifest_valid": manifest_valid,
        "manifest_reason": manifest_reason,
        "manifest_path": str(manifest_path),
        "navtest_manifest_sha256": navtest_manifest_sha,
        "scoring_config_sha256": scoring_config_sha,
    }
    text = json.dumps(report, indent=2)
    if report_printer is not None:
        report_printer(text)
    else:
        print(text, flush=True)
    return report


def run_multi_eval(
    argv: Optional[Sequence[str]] = None,
    *,
    sources_override: Optional[Sequence[SourceSpec]] = None,
    stream_kwargs: Optional[Dict[str, Any]] = None,
    log_fn: Callable[[str], None] = default_log,
    report_printer: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    rfworld_repo = args.rfworld_repo.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    safety_script = args.safety_script.expanduser().resolve()
    python_bin = args.python_bin.expanduser()
    eval_script = args.eval_script.expanduser().resolve()
    if not eval_script.is_file():
        raise FileNotFoundError(f"eval_navtest_orig.py not found: {eval_script}")

    forbidden_roots = compute_forbidden_write_roots(RFW_ROOT, data_root, rfworld_repo, PROJECT_ROOT)

    if args.verify_cache_only:
        if args.check_only or args.max_logs is not None:
            raise ValueError("--verify-cache-only cannot be combined with --check-only or --max-logs")
        if args.persist_cache_dir is None and args.use_cache_dir is None:
            raise ValueError("--verify-cache-only requires --persist-cache-dir or --use-cache-dir")
        persist_cache_dir, use_cache_dir = validate_cache_dirs(
            args.persist_cache_dir,
            args.use_cache_dir,
            stage_dir=None,
            targets=(),
            forbidden_roots=forbidden_roots,
        )
        return _run_verify_cache_only(
            persist_cache_dir=persist_cache_dir,
            use_cache_dir=use_cache_dir,
            python_bin=python_bin,
            eval_script=eval_script,
            rfworld_repo=rfworld_repo,
            data_root=data_root,
            safety_script=safety_script,
            report_printer=report_printer,
        )

    if not args.target:
        raise ValueError("At least one --target <label>::<checkpoint>::<eval_root> is required")
    if args.stage_dir is None:
        raise ValueError("--stage-dir is required unless --verify-cache-only is set")

    if args.max_logs is not None and args.max_logs < 1:
        raise ValueError(f"--max-logs must be >= 1, got {args.max_logs}")
    if (
        args.dl_workers < 1
        or args.dl_retries < 1
        or args.metric_workers < 1
        or args.score_workers < 1
        or args.cache_batch_logs < 1
    ):
        raise ValueError("Worker counts, --dl-retries, and --cache-batch-logs must be >= 1")
    if args.start_shard < 0 or args.end_shard > 31 or args.start_shard > args.end_shard:
        raise ValueError(f"Invalid shard range: {args.start_shard}..{args.end_shard} (must be within 0..31)")

    candidate_counts = tuple(int(x.strip()) for x in args.candidate_counts.split(",") if x.strip())
    if not candidate_counts or min(candidate_counts) <= 0 or len(set(candidate_counts)) != len(candidate_counts):
        raise ValueError("--candidate-counts requires unique positive counts")
    candidate_counts_str = ",".join(str(n) for n in candidate_counts)

    parsed_targets = [parse_target_spec(raw) for raw in args.target]
    targets, stage_dir = validate_targets_and_stage(
        parsed_targets, args.stage_dir, forbidden_roots, require_checkpoints_exist=True
    )
    persist_cache_dir, use_cache_dir = validate_cache_dirs(
        args.persist_cache_dir,
        args.use_cache_dir,
        stage_dir=stage_dir,
        targets=targets,
        forbidden_roots=forbidden_roots,
    )
    eff_min_e_gib = resolve_min_e_free_gib(
        args.min_e_free_gib,
        persist_cache_enabled=(persist_cache_dir is not None),
    )

    sources = (
        list(sources_override)
        if sources_override is not None
        else parse_download_sources(
            args.download_sources,
            proxy=args.proxy,
            hf_endpoint=args.hf_endpoint,
        )
    )

    t_start = time.time()
    log_fn("=== Initializing Subprocess-Isolated Single-Pass Multi-Checkpoint Evaluator ===")
    log_fn(f"targets          = {[f'{t.label} -> {t.eval_root}' for t in targets]}")
    log_fn(f"stage_dir        = {stage_dir}")
    if persist_cache_dir is not None:
        log_fn(f"persist_cache    = {persist_cache_dir} (writable permanent cache)")
    elif use_cache_dir is not None:
        log_fn(f"use_cache        = {use_cache_dir} (strictly READ-ONLY offline cache)")
    log_fn(
        f"candidates       = {candidate_counts} | max_logs={args.max_logs} | "
        f"keep_stage={args.keep_stage} | min_e_free_gib={eff_min_e_gib:g}"
    )
    if use_cache_dir is None:
        src_desc = ", ".join(f"{s.name}(w={s.effective_workers(args.dl_workers)})" for s in sources)
        log_fn(f"download_sources = [{src_desc}] (retries/source={args.dl_retries})")

    # Step 0: Host safety + isolated --check-only for EVERY target before downloading a single byte.
    res0 = run_host_safety_guard(safety_script, min_e_gib=eff_min_e_gib)
    log_fn(f"Initial resources: {res0}")

    manifests_dir = stage_dir / "_manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    child_env = _child_env_with_min_e(eff_min_e_gib)

    identities: Dict[str, Dict[str, Any]] = {}
    log_to_tokens: Optional[Dict[str, List[str]]] = None
    log_to_req_files: Optional[Dict[str, Set[str]]] = None
    shared_manifest_sha: Optional[str] = None
    shared_scoring_sha: Optional[str] = None
    shared_tree_sha: Optional[str] = None

    for t in targets:
        manifest_dump = manifests_dir / f"{t.label}.json"
        if manifest_dump.exists():
            manifest_dump.unlink()
        cmd = [
            str(python_bin),
            str(eval_script),
            "--check-only",
            "--checkpoint", str(t.checkpoint),
            "--eval-root", str(t.eval_root),
            "--candidate-counts", candidate_counts_str,
            "--rfworld-repo", str(rfworld_repo),
            "--data-root", str(data_root),
            "--safety-script", str(safety_script),
            "--dump-manifest", str(manifest_dump),
        ]
        if args.max_logs is not None:
            cmd.extend(["--max-logs", str(args.max_logs)])
        _run_child_eval(cmd, label=t.label, phase="STEP0-CHECK-ONLY", env=child_env, log_fn=log_fn)

        if not manifest_dump.is_file():
            raise RuntimeError(f"Child --check-only did not write manifest dump for {t.label}: {manifest_dump}")
        payload = json.loads(manifest_dump.read_text(encoding="utf-8"))
        ident = payload["identity"]
        identities[t.label] = ident

        t_tokens = {k: list(v) for k, v in payload["log_to_tokens"].items()}
        t_req = {k: set(v) for k, v in payload["log_to_req_files"].items()}
        m_sha = ident.get("navtest_manifest_sha256")
        s_sha = ident.get("scoring_config_sha256")
        tr_sha = ident.get("rfworld_tree_sha256")
        if log_to_tokens is None:
            log_to_tokens = t_tokens
            log_to_req_files = t_req
            shared_manifest_sha = m_sha
            shared_scoring_sha = s_sha
            shared_tree_sha = tr_sha
        else:
            if (
                m_sha != shared_manifest_sha
                or s_sha != shared_scoring_sha
                or tr_sha != shared_tree_sha
                or t_tokens != log_to_tokens
            ):
                raise RuntimeError(
                    f"Manifest/tree/scoring mismatch across targets! Target {t.label!r} differs from {targets[0].label!r}"
                )

    assert log_to_tokens is not None and log_to_req_files is not None
    assert shared_manifest_sha is not None and shared_scoring_sha is not None
    target_logs = set(log_to_tokens.keys())
    total_tokens = sum(len(v) for v in log_to_tokens.values())
    log_fn(
        f"[STEP 0 PASS] All {len(targets)} target(s) passed isolated --check-only "
        f"(logs={len(target_logs)}, tokens={total_tokens}, tree_sha={shared_tree_sha})"
    )

    if args.check_only:
        if not args.keep_stage and manifests_dir.exists():
            shutil.rmtree(manifests_dir)
        log_fn("[MULTI CHECK-ONLY PASS] Zero bytes downloaded; all targets verified cleanly.")
        return {
            "mode": "check_only",
            "targets": [t.label for t in targets],
            "rfworld_tree_sha256": shared_tree_sha,
            "identities": identities,
            "min_e_free_gib": eff_min_e_gib,
        }

    # Immediately validate/bind `<eval_root>/evaluation_manifest.json` for every target right
    # after Step 0 succeeds (before any shard download starts), matching
    # `eval_navtest_orig.bind_eval_root()` byte-for-byte.
    bind_eval_root_manifests(targets, identities, log_fn=log_fn)

    # Step 1: Union-Resume across all targets
    blobs_dir = stage_dir / "blobs"
    metric_cache_batch = stage_dir / "metric_cache_batch"
    shard_state_path = stage_dir / "shard_state.json"

    completed_by_target, remaining_by_target, union_remaining = compute_union_resume_state(
        targets,
        identities,
        log_to_tokens,
        candidate_counts,
        max_logs=args.max_logs,
        log_fn=log_fn,
    )
    for t in targets:
        log_fn(
            f"[UNION-RESUME] target={t.label}: completed={len(completed_by_target[t.label])}/{len(target_logs)}, "
            f"remaining={len(remaining_by_target[t.label])}"
        )
    log_fn(f"[UNION-RESUME] union_remaining={len(union_remaining)}/{len(target_logs)} logs")

    extra_stream_kwargs = dict(stream_kwargs or {})
    last_shard_run = args.start_shard - 1
    cache_sealed_manifest: Optional[Dict[str, Any]] = None
    readonly_index_dir = stage_dir / "_readonly_metric_cache_index"

    if use_cache_dir is not None:
        # Strictly READ-ONLY offline mode: ZERO downloads, ZERO metric_cache builds, ZERO writes to use_cache_dir.
        manifest_path = use_cache_dir / "cache_manifest.json"
        if manifest_path.is_file():
            m_ok, _, m_reason = validate_cache_manifest_file(
                use_cache_dir,
                expected_navtest_manifest_sha256=shared_manifest_sha,
                expected_scoring_config_sha256=shared_scoring_sha,
                expected_total_logs=len(target_logs),
                expected_total_tokens=total_tokens,
            )
            if not m_ok:
                raise RuntimeError(
                    f"Refusing to use incompatible cache_manifest.json in --use-cache-dir {use_cache_dir}: {m_reason}"
                )

        use_blobs_dir = use_cache_dir / "blobs"
        use_mc_dir = use_cache_dir / "metric_cache"
        if union_remaining:
            verified_needed: List[str] = []
            missing_details: List[str] = []
            for log_name in sorted(union_remaining):
                b_ok, _, _, b_reason = verify_cached_log_blobs(
                    use_blobs_dir, log_name, log_to_req_files[log_name]
                )
                m_ok, _, _, m_reason = verify_cached_log_metric_cache(
                    use_mc_dir, log_name, log_to_tokens[log_name]
                )
                if b_ok and m_ok:
                    verified_needed.append(log_name)
                else:
                    reasons = []
                    if not b_ok:
                        reasons.append(f"blobs: {b_reason}")
                    if not m_ok:
                        reasons.append(f"metric_cache: {m_reason}")
                    missing_details.append(f"{log_name} ({'; '.join(reasons)})")

            if args.max_logs is None:
                if missing_details:
                    preview = "; ".join(missing_details[:6])
                    raise RuntimeError(
                        f"--use-cache-dir {use_cache_dir} is missing/corrupt for "
                        f"{len(missing_details)}/{len(union_remaining)} required log(s) "
                        f"(offline mode refuses downloads): {preview}"
                    )
                selected_eval_logs = verified_needed
            else:
                # Dry-run with --max-logs: confirm every target's remaining quota is satisfied by verified cached logs.
                needed_quota_logs: Set[str] = set()
                for t in targets:
                    quota_t = max(0, args.max_logs - len(completed_by_target[t.label]))
                    avail_t = [l for l in verified_needed if l not in completed_by_target[t.label]]
                    if len(avail_t) < quota_t:
                        preview = "; ".join(missing_details[:6])
                        raise RuntimeError(
                            f"--use-cache-dir {use_cache_dir} has only {len(avail_t)} verified log(s) "
                            f"for target {t.label!r} (need {quota_t}; offline mode refuses downloads): {preview}"
                        )
                    needed_quota_logs.update(avail_t[:quota_t])
                selected_eval_logs = sorted(needed_quota_logs)

            if selected_eval_logs:
                eval_mc_dir = _prepare_readonly_metric_cache_dir(
                    use_cache_dir=use_cache_dir,
                    stage_dir=stage_dir,
                    required_log_to_tokens={l: log_to_tokens[l] for l in selected_eval_logs},
                    log_fn=log_fn,
                )
                log_fn(
                    f"[USE-CACHE] Offline fast path: {len(selected_eval_logs)} verified log(s) "
                    f"in batches of {args.cache_batch_logs} (0 downloads, 0 metric caching)"
                )
                for idx in range(0, len(selected_eval_logs), args.cache_batch_logs):
                    chunk = selected_eval_logs[idx : idx + args.cache_batch_logs]
                    completed_by_target, remaining_by_target, union_remaining = compute_union_resume_state(
                        targets,
                        identities,
                        log_to_tokens,
                        candidate_counts,
                        max_logs=args.max_logs,
                        log_fn=log_fn,
                    )
                    need_by_target, barrier_logs_by_target, batch_logs = _select_target_logs_for_batch(
                        targets, completed_by_target, chunk, args.max_logs
                    )
                    if not batch_logs:
                        continue
                    _evaluate_batch_and_verify_barrier(
                        targets=targets,
                        identities=identities,
                        need_by_target=need_by_target,
                        barrier_logs_by_target=barrier_logs_by_target,
                        blobs_dir=use_blobs_dir,
                        metric_cache_dir=eval_mc_dir,
                        log_to_tokens=log_to_tokens,
                        candidate_counts=candidate_counts,
                        candidate_counts_str=candidate_counts_str,
                        python_bin=python_bin,
                        eval_script=eval_script,
                        rfworld_repo=rfworld_repo,
                        data_root=data_root,
                        safety_script=safety_script,
                        score_workers=args.score_workers,
                        metric_workers=args.metric_workers,
                        max_logs=args.max_logs,
                        phase_tag=f"USE-CACHE-B{idx // args.cache_batch_logs:02d}",
                        shard_idx_tag=None,
                        eff_min_e_gib=eff_min_e_gib,
                        log_fn=log_fn,
                    )
    else:
        blobs_dir.mkdir(parents=True, exist_ok=True)
        shard_state = _load_shard_state(shard_state_path)

        persist_blobs_dir: Optional[Path] = (persist_cache_dir / "blobs") if persist_cache_dir is not None else None
        persist_mc_dir: Optional[Path] = (persist_cache_dir / "metric_cache") if persist_cache_dir is not None else None
        cached_blobs_logs: Set[str] = set()
        cached_mc_logs: Set[str] = set()
        cached_complete_logs: Set[str] = set()

        if persist_cache_dir is not None:
            assert persist_blobs_dir is not None and persist_mc_dir is not None
            for log_name in sorted(target_logs):
                b_ok, _, _, _ = verify_cached_log_blobs(
                    persist_blobs_dir, log_name, log_to_req_files[log_name]
                )
                if b_ok:
                    cached_blobs_logs.add(log_name)
                m_ok, _, _, _ = verify_cached_log_metric_cache(
                    persist_mc_dir, log_name, log_to_tokens[log_name]
                )
                if m_ok:
                    cached_mc_logs.add(log_name)
            cached_complete_logs = cached_blobs_logs & cached_mc_logs
            log_fn(
                f"[PERSIST-CACHE] Startup audit of {persist_cache_dir}: "
                f"blobs={len(cached_blobs_logs)}/{len(target_logs)}, "
                f"metric_cache={len(cached_mc_logs)}/{len(target_logs)}, "
                f"complete={len(cached_complete_logs)}/{len(target_logs)}"
            )

            # Partial-cache recovery: logs that already have verified blobs in persist_cache_dir
            # but are missing metric_cache -> build ONLY their metric_cache (ZERO downloads!).
            if args.max_logs is None:
                blobs_only_logs = sorted(cached_blobs_logs - cached_mc_logs)
            else:
                # Compute per-target shortfalls so disjoint completed sets cannot starve a target
                # whose remaining logs already have blobs cached without metric_cache.
                blobs_only_set: Set[str] = set()
                for t in targets:
                    quota_t = max(0, args.max_logs - len(completed_by_target[t.label]))
                    if quota_t <= 0:
                        continue
                    rem_t = remaining_by_target[t.label]
                    avail_complete_t = len(rem_t & cached_complete_logs)
                    shortfall_t = max(0, quota_t - avail_complete_t)
                    if shortfall_t > 0:
                        candidates_t = sorted((rem_t & cached_blobs_logs) - cached_mc_logs)
                        blobs_only_set.update(candidates_t[:shortfall_t])
                blobs_only_logs = sorted(blobs_only_set)

            if blobs_only_logs:
                log_fn(
                    f"[PERSIST-CACHE] Partial-cache resume: {len(blobs_only_logs)} log(s) already have "
                    "verified blobs; building ONLY missing metric_cache (0 downloads)..."
                )
                for idx in range(0, len(blobs_only_logs), args.cache_batch_logs):
                    chunk = blobs_only_logs[idx : idx + args.cache_batch_logs]
                    run_host_safety_guard(safety_script, min_e_gib=eff_min_e_gib)
                    build_shared_metric_cache(
                        python_bin=python_bin,
                        rfworld_repo=rfworld_repo,
                        data_root=data_root,
                        stage_dir=stage_dir,
                        metric_cache_batch=metric_cache_batch,
                        ready_logs=chunk,
                        max_workers=args.metric_workers,
                        log_fn=log_fn,
                    )
                    _promote_logs_to_persist_cache(
                        stage_blobs_dir=None,
                        stage_mc_dir=metric_cache_batch,
                        persist_cache_dir=persist_cache_dir,
                        promote_blob_logs=[],
                        promote_mc_logs=chunk,
                        all_verify_logs=chunk,
                        log_to_tokens=log_to_tokens,
                        log_to_req_files=log_to_req_files,
                        keep_stage=bool(args.keep_stage),
                        log_fn=log_fn,
                    )
                    cached_mc_logs.update(chunk)
                    cached_complete_logs.update(chunk)

            # Full cache-hit fast path: score any logs already complete in persist_cache_dir
            # BEFORE entering the download shard loop (0 downloads, 0 metric caching!).
            cache_hit_logs = sorted(union_remaining & cached_complete_logs)
            if cache_hit_logs:
                sync_metric_cache_metadata_csv(persist_mc_dir, log_to_tokens)
                csv_ok, csv_reason = verify_metric_cache_metadata_csv(
                    persist_mc_dir, {l: log_to_tokens[l] for l in cache_hit_logs}
                )
                if not csv_ok:
                    raise RuntimeError(
                        f"Permanent cache metadata CSV invalid before cache-hit fast path: {csv_reason}"
                    )
                log_fn(
                    f"[PERSIST-CACHE FAST-PATH] Evaluating {len(cache_hit_logs)} already-cached log(s) "
                    f"directly from {persist_cache_dir} (0 downloads, 0 metric caching)"
                )
                for idx in range(0, len(cache_hit_logs), args.cache_batch_logs):
                    chunk = cache_hit_logs[idx : idx + args.cache_batch_logs]
                    completed_by_target, remaining_by_target, union_remaining = compute_union_resume_state(
                        targets,
                        identities,
                        log_to_tokens,
                        candidate_counts,
                        max_logs=args.max_logs,
                        log_fn=log_fn,
                    )
                    need_by_target, barrier_logs_by_target, batch_logs = _select_target_logs_for_batch(
                        targets, completed_by_target, chunk, args.max_logs
                    )
                    if not batch_logs:
                        continue
                    _evaluate_batch_and_verify_barrier(
                        targets=targets,
                        identities=identities,
                        need_by_target=need_by_target,
                        barrier_logs_by_target=barrier_logs_by_target,
                        blobs_dir=persist_blobs_dir,
                        metric_cache_dir=persist_mc_dir,
                        log_to_tokens=log_to_tokens,
                        candidate_counts=candidate_counts,
                        candidate_counts_str=candidate_counts_str,
                        python_bin=python_bin,
                        eval_script=eval_script,
                        rfworld_repo=rfworld_repo,
                        data_root=data_root,
                        safety_script=safety_script,
                        score_workers=args.score_workers,
                        metric_workers=args.metric_workers,
                        max_logs=args.max_logs,
                        phase_tag=f"CACHE-HIT-B{idx // args.cache_batch_logs:02d}",
                        shard_idx_tag=None,
                        eff_min_e_gib=eff_min_e_gib,
                        log_fn=log_fn,
                    )

        # Step 2: Single-pass per-shard download -> shared metric_cache -> (optional promote) -> isolated subprocess per target -> barrier cleanup
        for shard_idx in range(args.start_shard, args.end_shard + 1):
            completed_by_target, remaining_by_target, union_remaining = compute_union_resume_state(
                targets,
                identities,
                log_to_tokens,
                candidate_counts,
                max_logs=args.max_logs,
                log_fn=log_fn,
            )
            if persist_cache_dir is not None:
                if args.max_logs is None:
                    logs_needing_download = target_logs - cached_blobs_logs
                    cache_incomplete = target_logs - cached_complete_logs
                    if not union_remaining and not cache_incomplete:
                        log_fn(
                            "All targets completed and permanent cache is 100% populated! "
                            "Stopping shard loop early."
                        )
                        break
                else:
                    logs_needing_download = union_remaining - cached_blobs_logs
                    if not union_remaining:
                        log_fn("Union of remaining logs across all targets is empty! Stopping shard loop early.")
                        break
                active_shard_work = union_remaining | logs_needing_download
            else:
                if not union_remaining:
                    log_fn("Union of remaining logs across all targets is empty! Stopping shard loop early.")
                    break
                logs_needing_download = union_remaining
                active_shard_work = union_remaining

            known_shard = shard_state.get(str(shard_idx))
            if known_shard is not None and isinstance(known_shard.get("logs"), list):
                known_logs = set(known_shard["logs"])
                if known_logs.isdisjoint(active_shard_work):
                    log_fn(
                        f"[SKIP] Shard {shard_idx:02d}: 0 remaining logs across all targets/cache "
                        f"(known shard logs={len(known_logs)})"
                    )
                    continue

            last_shard_run = shard_idx
            log_fn(f"================ MULTI SHARD {shard_idx:02d} / 31 ================")
            run_host_safety_guard(safety_script, min_e_gib=eff_min_e_gib)

            shard_seen_logs: List[str] = []
            if logs_needing_download:
                download_req_paths: Set[str] = set()
                for rem_log in logs_needing_download:
                    download_req_paths.update(log_to_req_files[rem_log])

                cam_seen_logs: Set[str] = set()
                cam_ok, cam_marker = is_shard_done_marker_valid(
                    blobs_dir, "camera", shard_idx, logs_needing_download
                )
                if cam_ok and cam_marker is not None:
                    cam_seen_logs.update(cam_marker.get("seen_logs", []))
                    log_fn(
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
                        required_rel_paths=download_req_paths,
                        log_fn=log_fn,
                        **extra_stream_kwargs,
                    )
                    cam_seen_logs.update(cam_res.get("seen_logs", []))
                    write_shard_done_marker(
                        blobs_dir,
                        "camera",
                        shard_idx,
                        source=cam_res.get("source"),
                        requested_logs=logs_needing_download,
                        seen_logs=cam_res.get("seen_logs", []),
                        extracted_rel_paths=cam_res.get("extracted_rel_paths", []),
                        kept_bytes=cam_res.get("kept_bytes", 0),
                    )

                run_host_safety_guard(safety_script, min_e_gib=eff_min_e_gib)

                lid_seen_logs: Set[str] = set()
                lid_ok, lid_marker = is_shard_done_marker_valid(
                    blobs_dir, "lidar", shard_idx, logs_needing_download
                )
                if lid_ok and lid_marker is not None:
                    lid_seen_logs.update(lid_marker.get("seen_logs", []))
                    log_fn(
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
                        required_rel_paths=download_req_paths,
                        log_fn=log_fn,
                        **extra_stream_kwargs,
                    )
                    lid_seen_logs.update(lid_res.get("seen_logs", []))
                    write_shard_done_marker(
                        blobs_dir,
                        "lidar",
                        shard_idx,
                        source=lid_res.get("source"),
                        requested_logs=logs_needing_download,
                        seen_logs=lid_res.get("seen_logs", []),
                        extracted_rel_paths=lid_res.get("extracted_rel_paths", []),
                        kept_bytes=lid_res.get("kept_bytes", 0),
                    )

                shard_seen_logs = sorted((cam_seen_logs | lid_seen_logs) & target_logs)

            for entry in list(blobs_dir.iterdir()):
                if entry.is_dir() and (entry.name not in target_logs or entry.name not in logs_needing_download):
                    shutil.rmtree(entry)

            if persist_cache_dir is not None:
                assert persist_blobs_dir is not None and persist_mc_dir is not None
                ready_logs = sorted(
                    l
                    for l in logs_needing_download
                    if verify_cached_log_blobs(blobs_dir, l, log_to_req_files[l])[0]
                )
                need_by_target, barrier_logs_by_target, batch_logs = _select_target_logs_for_batch(
                    targets, completed_by_target, ready_logs, args.max_logs
                )
                promote_logs = list(ready_logs) if args.max_logs is None else list(batch_logs)
                pending_on_disk = sorted(
                    e.name for e in blobs_dir.iterdir() if e.is_dir() and e.name not in ready_logs
                )
                log_fn(
                    f"Shard {shard_idx:02d}: READY logs={len(ready_logs)}, promote_logs={len(promote_logs)}, "
                    f"batch_logs={len(batch_logs)}, buffered straddling logs={len(pending_on_disk)}"
                )

                if promote_logs:
                    mc_to_build = [l for l in promote_logs if l not in cached_mc_logs]
                    if mc_to_build:
                        build_shared_metric_cache(
                            python_bin=python_bin,
                            rfworld_repo=rfworld_repo,
                            data_root=data_root,
                            stage_dir=stage_dir,
                            metric_cache_batch=metric_cache_batch,
                            ready_logs=mc_to_build,
                            max_workers=args.metric_workers,
                            log_fn=log_fn,
                        )

                    # CRITICAL ORDERING: Promote and verify BOTH blobs & metric_cache in persist_cache_dir
                    # BEFORE launching target checkpoint subprocesses against persist_cache_dir!
                    _promote_logs_to_persist_cache(
                        stage_blobs_dir=blobs_dir,
                        stage_mc_dir=metric_cache_batch if mc_to_build else None,
                        persist_cache_dir=persist_cache_dir,
                        promote_blob_logs=promote_logs,
                        promote_mc_logs=mc_to_build,
                        all_verify_logs=promote_logs,
                        log_to_tokens=log_to_tokens,
                        log_to_req_files=log_to_req_files,
                        keep_stage=bool(args.keep_stage),
                        log_fn=log_fn,
                    )
                    cached_blobs_logs.update(promote_logs)
                    cached_mc_logs.update(promote_logs)
                    cached_complete_logs.update(promote_logs)

                    if batch_logs:
                        _evaluate_batch_and_verify_barrier(
                            targets=targets,
                            identities=identities,
                            need_by_target=need_by_target,
                            barrier_logs_by_target=barrier_logs_by_target,
                            blobs_dir=persist_blobs_dir,
                            metric_cache_dir=persist_mc_dir,
                            log_to_tokens=log_to_tokens,
                            candidate_counts=candidate_counts,
                            candidate_counts_str=candidate_counts_str,
                            python_bin=python_bin,
                            eval_script=eval_script,
                            rfworld_repo=rfworld_repo,
                            data_root=data_root,
                            safety_script=safety_script,
                            score_workers=args.score_workers,
                            metric_workers=args.metric_workers,
                            max_logs=args.max_logs,
                            phase_tag=f"SHARD-{shard_idx:02d}",
                            shard_idx_tag=shard_idx,
                            eff_min_e_gib=eff_min_e_gib,
                            log_fn=log_fn,
                        )

                if args.keep_stage:
                    log_fn(
                        f"[KEEP-STAGE] Preserving staged blobs ({blobs_dir}) & metric_cache ({metric_cache_batch}) "
                        f"for Shard {shard_idx:02d}"
                    )
                else:
                    if metric_cache_batch.exists():
                        shutil.rmtree(metric_cache_batch)
                    remove_shard_done_markers(blobs_dir, shard_idx)
                    log_fn(
                        f"[CLEANUP OK] Shard {shard_idx:02d}: ephemeral stage cleaned "
                        f"({len(promote_logs)} log(s) permanently persisted in {persist_cache_dir})"
                    )
            else:
                ready_logs = sorted(
                    l for l in union_remaining if is_log_ready_on_disk(blobs_dir, l, log_to_req_files[l])
                )
                need_by_target, barrier_logs_by_target, batch_logs = _select_target_logs_for_batch(
                    targets, completed_by_target, ready_logs, args.max_logs
                )
                pending_on_disk = sorted(
                    e.name for e in blobs_dir.iterdir() if e.is_dir() and e.name not in ready_logs
                )
                log_fn(
                    f"Shard {shard_idx:02d}: READY logs={len(ready_logs)}, batch_logs={len(batch_logs)}, "
                    f"buffered straddling logs={len(pending_on_disk)}"
                )

                if batch_logs:
                    build_shared_metric_cache(
                        python_bin=python_bin,
                        rfworld_repo=rfworld_repo,
                        data_root=data_root,
                        stage_dir=stage_dir,
                        metric_cache_batch=metric_cache_batch,
                        ready_logs=batch_logs,
                        max_workers=args.metric_workers,
                        log_fn=log_fn,
                    )

                    _evaluate_batch_and_verify_barrier(
                        targets=targets,
                        identities=identities,
                        need_by_target=need_by_target,
                        barrier_logs_by_target=barrier_logs_by_target,
                        blobs_dir=blobs_dir,
                        metric_cache_dir=metric_cache_batch,
                        log_to_tokens=log_to_tokens,
                        candidate_counts=candidate_counts,
                        candidate_counts_str=candidate_counts_str,
                        python_bin=python_bin,
                        eval_script=eval_script,
                        rfworld_repo=rfworld_repo,
                        data_root=data_root,
                        safety_script=safety_script,
                        score_workers=args.score_workers,
                        metric_workers=args.metric_workers,
                        max_logs=args.max_logs,
                        phase_tag=f"SHARD-{shard_idx:02d}",
                        shard_idx_tag=shard_idx,
                        eff_min_e_gib=eff_min_e_gib,
                        log_fn=log_fn,
                    )

                if args.keep_stage:
                    log_fn(
                        f"[KEEP-STAGE] Preserving staged blobs ({blobs_dir}) & metric_cache ({metric_cache_batch}) "
                        f"for Shard {shard_idx:02d}"
                    )
                else:
                    cleanup_logs = ready_logs if args.max_logs is None else batch_logs
                    for log_name in cleanup_logs:
                        ldir = blobs_dir / log_name
                        if ldir.exists():
                            shutil.rmtree(ldir)
                    if metric_cache_batch.exists():
                        shutil.rmtree(metric_cache_batch)
                    remove_shard_done_markers(blobs_dir, shard_idx)
                    log_fn(
                        f"[CLEANUP OK] Shard {shard_idx:02d}: removed staged blobs ({len(cleanup_logs)} logs), "
                        "metric_cache_batch, and shard markers"
                    )

            if shard_seen_logs:
                shard_state[str(shard_idx)] = {
                    "logs": shard_seen_logs,
                    "updated_at": datetime.now().isoformat(),
                }
                _save_shard_state(shard_state_path, shard_state)

        # Seal <persist_cache_dir>/cache_manifest.json once ALL logs/tokens in a full run are verified.
        if persist_cache_dir is not None and args.max_logs is None:
            assert persist_mc_dir is not None
            audit = audit_navtest_cache(
                persist_cache_dir,
                log_to_tokens,
                log_to_req_files,
                navtest_manifest_sha256=shared_manifest_sha,
                scoring_config_sha256=shared_scoring_sha,
                check_metadata_csv=False,
            )
            if audit["all_logs_complete"]:
                sync_metric_cache_metadata_csv(persist_mc_dir, log_to_tokens)
                csv_ok, csv_reason = verify_metric_cache_metadata_csv(persist_mc_dir, log_to_tokens)
                audit["metadata_csv_valid"] = csv_ok
                audit["metadata_csv_reason"] = csv_reason
                cache_sealed_manifest = seal_cache_manifest(persist_cache_dir, audit)
                log_fn(
                    f"[PERSIST-CACHE SEALED] {persist_cache_dir / 'cache_manifest.json'} "
                    f"(logs={audit['total_logs']}, tokens={audit['total_tokens']}, "
                    f"blobs={audit['total_blob_files']} files / {audit['total_blob_bytes'] / (1024**3):.2f} GiB, "
                    f"metric_cache={audit['total_metric_cache_files']} files / "
                    f"{audit['total_metric_cache_bytes'] / (1024**3):.2f} GiB)"
                )
            else:
                log_fn(
                    f"[PERSIST-CACHE PARTIAL] {len(audit['verified_complete_logs'])}/{audit['total_logs']} "
                    f"complete logs in {persist_cache_dir}; cache_manifest.json not yet sealed"
                )

    # Step 3: Isolated --finalize-only per target + side-by-side comparison table
    summaries_by_label: Dict[str, Dict[str, Any]] = {}
    final_shard_val = last_shard_run if last_shard_run >= args.start_shard else args.end_shard
    for t in targets:
        cmd = [
            str(python_bin),
            str(eval_script),
            "--finalize-only",
            "--checkpoint", str(t.checkpoint),
            "--eval-root", str(t.eval_root),
            "--candidate-counts", candidate_counts_str,
            "--rfworld-repo", str(rfworld_repo),
            "--data-root", str(data_root),
            "--safety-script", str(safety_script),
            "--shard-idx", str(final_shard_val),
        ]
        if args.max_logs is not None:
            cmd.extend(["--max-logs", str(args.max_logs)])
        _run_child_eval(cmd, label=t.label, phase="STEP3-FINALIZE", env=child_env, log_fn=log_fn)

        summary_file = t.eval_root / ("dryrun_summary.json" if args.max_logs is not None else "final_summary.json")
        if not summary_file.is_file():
            raise RuntimeError(f"Expected summary file missing after --finalize-only: {summary_file}")
        summaries_by_label[t.label] = json.loads(summary_file.read_text(encoding="utf-8"))

    if not args.keep_stage:
        if blobs_dir.exists():
            shutil.rmtree(blobs_dir)
        if metric_cache_batch.exists():
            shutil.rmtree(metric_cache_batch)
        if manifests_dir.exists():
            shutil.rmtree(manifests_dir)
        if readonly_index_dir.exists():
            shutil.rmtree(readonly_index_dir)

    table = format_comparison_table(targets, summaries_by_label, candidate_counts)
    elapsed_min = round((time.time() - t_start) / 60.0, 2)
    multi_summary: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "mode": "dryrun" if args.max_logs is not None else "full",
        "max_logs": args.max_logs,
        "candidate_counts": list(candidate_counts),
        "elapsed_min": elapsed_min,
        "stage_dir": str(stage_dir),
        "keep_stage": bool(args.keep_stage),
        "min_e_free_gib": eff_min_e_gib,
        "persist_cache_dir": str(persist_cache_dir) if persist_cache_dir is not None else None,
        "use_cache_dir": str(use_cache_dir) if use_cache_dir is not None else None,
        "cache_manifest_sealed": cache_sealed_manifest is not None,
        "rfworld_tree_sha256": shared_tree_sha,
        "targets": {
            t.label: {
                "checkpoint": str(t.checkpoint),
                "eval_root": str(t.eval_root),
                "completed_logs": summaries_by_label[t.label].get("completed_logs"),
                "completed_tokens": summaries_by_label[t.label].get("completed_tokens"),
                "metrics_pct": summaries_by_label[t.label].get("metrics_pct"),
            }
            for t in targets
        },
    }
    atomic_write_json(stage_dir / "multi_summary.json", multi_summary)

    log_fn("=== MULTI-CHECKPOINT EVALUATION COMPARISON ===")
    for line in table.splitlines():
        log_fn(line)
    log_fn(f"[DONE] Multi-checkpoint evaluation finished in {elapsed_min:.2f} min.")
    return multi_summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    res = run_multi_eval(argv)
    if isinstance(res, dict) and res.get("mode") == "verify_cache_only" and res.get("status") != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
