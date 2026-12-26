#!/usr/bin/env python3
"""
Strictly subprocess-isolated single-pass multi-checkpoint navtest orchestrator for
unpatched RFWorld (e7435529).

Design invariants:
  - Streams each of the 32 camera+lidar shards (~205.43 GiB total) ONCE into a
    dedicated ephemeral `--stage-dir` outside every target `--eval-root`.
  - Builds `metric_cache_batch` ONCE per shard for the union of logs needed across targets.
  - Evaluates each target checkpoint in a fresh isolated `eval_navtest_orig.py` subprocess
    with `--external-blobs-dir`, `--external-metric-cache-dir`, `--only-logs`, and
    `--skip-finalize`, guaranteeing 0 shared GPU/CUDA/PyTorch/PDMScorer state and flat
    ~1.9 GiB VRAM (parent orchestrator imports zero torch/CUDA/navsim/pandas).
  - Union-resume: computes the union of uncompleted logs across all targets (each verified
    against its own `evaluation_manifest.json`) and skips shards with 0 remaining logs.
  - Barrier cleanup: independently validates committed CSVs and gate_stats for EVERY target
    before deleting staged blobs, metric cache, or shard markers (unless `--keep-stage`).
  - Finalizes each target via an isolated `eval_navtest_orig.py --finalize-only` subprocess
    and prints a side-by-side comparison table.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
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
        SourceSpec,
        atomic_write_json,
        bind_eval_root_manifest_stdlib,
        compute_forbidden_write_roots,
        configure_geo_env,
        default_log,
        is_log_completed_stdlib,
        is_log_ready_on_disk,
        is_shard_done_marker_valid,
        parse_download_sources,
        paths_overlap,
        remove_shard_done_markers,
        run_host_safety_guard,
        shard_marker_path,
        stream_shard_with_fallback,
        validate_eval_root_manifest_stdlib,
        validate_gate_stats_file,
        validate_output_dir,
        validate_score_csv_file,
        write_shard_done_marker,
    )
else:
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    from navtest_stream_utils import (
        DEFAULT_DOWNLOAD_SOURCES,
        DEFAULT_PROXY,
        METRIC_COLS,
        SourceSpec,
        atomic_write_json,
        bind_eval_root_manifest_stdlib,
        compute_forbidden_write_roots,
        configure_geo_env,
        default_log,
        is_log_completed_stdlib,
        is_log_ready_on_disk,
        is_shard_done_marker_valid,
        parse_download_sources,
        paths_overlap,
        remove_shard_done_markers,
        run_host_safety_guard,
        shard_marker_path,
        stream_shard_with_fallback,
        validate_eval_root_manifest_stdlib,
        validate_gate_stats_file,
        validate_output_dir,
        validate_score_csv_file,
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
    log_fn: Callable[[str], None] = default_log,
) -> None:
    log_fn(f"[{phase}] Launching isolated subprocess for target={label}: {' '.join(cmd)}")
    t0 = time.time()
    proc = subprocess.run(list(cmd), check=False)
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Child eval subprocess failed for target={label} during {phase} "
            f"(exit={proc.returncode}, elapsed={dt:.1f}s)"
        )
    log_fn(f"[{phase}] Target={label} subprocess exited cleanly in {dt:.1f}s")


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
        required=True,
        help="Repeatable target spec: '<label>::<checkpoint_path>::<eval_root>'",
    )
    parser.add_argument(
        "--stage-dir",
        type=Path,
        required=True,
        help="Ephemeral shared staging directory (must be outside every --eval-root and protected dirs)",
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


def run_multi_eval(
    argv: Optional[Sequence[str]] = None,
    *,
    sources_override: Optional[Sequence[SourceSpec]] = None,
    stream_kwargs: Optional[Dict[str, Any]] = None,
    log_fn: Callable[[str], None] = default_log,
) -> Dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.max_logs is not None and args.max_logs < 1:
        raise ValueError(f"--max-logs must be >= 1, got {args.max_logs}")
    if args.dl_workers < 1 or args.dl_retries < 1 or args.metric_workers < 1 or args.score_workers < 1:
        raise ValueError("Worker counts and --dl-retries must be >= 1")
    if args.start_shard < 0 or args.end_shard > 31 or args.start_shard > args.end_shard:
        raise ValueError(f"Invalid shard range: {args.start_shard}..{args.end_shard} (must be within 0..31)")

    candidate_counts = tuple(int(x.strip()) for x in args.candidate_counts.split(",") if x.strip())
    if not candidate_counts or min(candidate_counts) <= 0 or len(set(candidate_counts)) != len(candidate_counts):
        raise ValueError("--candidate-counts requires unique positive counts")
    candidate_counts_str = ",".join(str(n) for n in candidate_counts)

    sources = (
        list(sources_override)
        if sources_override is not None
        else parse_download_sources(
            args.download_sources,
            proxy=args.proxy,
            hf_endpoint=args.hf_endpoint,
        )
    )

    rfworld_repo = args.rfworld_repo.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    safety_script = args.safety_script.expanduser().resolve()
    python_bin = args.python_bin.expanduser()
    eval_script = args.eval_script.expanduser().resolve()
    if not eval_script.is_file():
        raise FileNotFoundError(f"eval_navtest_orig.py not found: {eval_script}")

    forbidden_roots = compute_forbidden_write_roots(RFW_ROOT, data_root, rfworld_repo, PROJECT_ROOT)
    parsed_targets = [parse_target_spec(raw) for raw in args.target]
    targets, stage_dir = validate_targets_and_stage(
        parsed_targets, args.stage_dir, forbidden_roots, require_checkpoints_exist=True
    )

    t_start = time.time()
    log_fn("=== Initializing Subprocess-Isolated Single-Pass Multi-Checkpoint Evaluator ===")
    log_fn(f"targets          = {[f'{t.label} -> {t.eval_root}' for t in targets]}")
    log_fn(f"stage_dir        = {stage_dir}")
    log_fn(f"candidates       = {candidate_counts} | max_logs={args.max_logs} | keep_stage={args.keep_stage}")
    src_desc = ", ".join(f"{s.name}(w={s.effective_workers(args.dl_workers)})" for s in sources)
    log_fn(f"download_sources = [{src_desc}] (retries/source={args.dl_retries})")

    # Step 0: Host safety + isolated --check-only for EVERY target before downloading a single byte.
    res0 = run_host_safety_guard(safety_script)
    log_fn(f"Initial resources: {res0}")

    manifests_dir = stage_dir / "_manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    identities: Dict[str, Dict[str, Any]] = {}
    log_to_tokens: Optional[Dict[str, List[str]]] = None
    log_to_req_files: Optional[Dict[str, Set[str]]] = None
    shared_manifest_sha: Optional[str] = None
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
        _run_child_eval(cmd, label=t.label, phase="STEP0-CHECK-ONLY", log_fn=log_fn)

        if not manifest_dump.is_file():
            raise RuntimeError(f"Child --check-only did not write manifest dump for {t.label}: {manifest_dump}")
        payload = json.loads(manifest_dump.read_text(encoding="utf-8"))
        ident = payload["identity"]
        identities[t.label] = ident

        t_tokens = {k: list(v) for k, v in payload["log_to_tokens"].items()}
        t_req = {k: set(v) for k, v in payload["log_to_req_files"].items()}
        m_sha = ident.get("navtest_manifest_sha256")
        tr_sha = ident.get("rfworld_tree_sha256")
        if log_to_tokens is None:
            log_to_tokens = t_tokens
            log_to_req_files = t_req
            shared_manifest_sha = m_sha
            shared_tree_sha = tr_sha
        else:
            if m_sha != shared_manifest_sha or tr_sha != shared_tree_sha or t_tokens != log_to_tokens:
                raise RuntimeError(
                    f"Manifest/tree mismatch across targets! Target {t.label!r} differs from {targets[0].label!r}"
                )

    assert log_to_tokens is not None and log_to_req_files is not None
    target_logs = set(log_to_tokens.keys())
    log_fn(
        f"[STEP 0 PASS] All {len(targets)} target(s) passed isolated --check-only "
        f"(logs={len(target_logs)}, tree_sha={shared_tree_sha})"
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
        }

    # Immediately validate/bind `<eval_root>/evaluation_manifest.json` for every target right
    # after Step 0 succeeds (before any shard download starts), matching
    # `eval_navtest_orig.bind_eval_root()` byte-for-byte.
    bind_eval_root_manifests(targets, identities, log_fn=log_fn)

    # Step 1: Union-Resume across all targets
    blobs_dir = stage_dir / "blobs"
    metric_cache_batch = stage_dir / "metric_cache_batch"
    shard_state_path = stage_dir / "shard_state.json"
    blobs_dir.mkdir(parents=True, exist_ok=True)

    shard_state = _load_shard_state(shard_state_path)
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

    # Step 2: Single-pass per-shard download -> shared metric_cache -> isolated subprocess per target -> barrier cleanup
    for shard_idx in range(args.start_shard, args.end_shard + 1):
        completed_by_target, remaining_by_target, union_remaining = compute_union_resume_state(
            targets,
            identities,
            log_to_tokens,
            candidate_counts,
            max_logs=args.max_logs,
            log_fn=log_fn,
        )
        if not union_remaining:
            log_fn("Union of remaining logs across all targets is empty! Stopping shard loop early.")
            break

        known_shard = shard_state.get(str(shard_idx))
        if known_shard is not None and isinstance(known_shard.get("logs"), list):
            known_logs = set(known_shard["logs"])
            if known_logs.isdisjoint(union_remaining):
                log_fn(
                    f"[SKIP] Shard {shard_idx:02d}: 0 remaining logs across all targets "
                    f"(known shard logs={len(known_logs)})"
                )
                continue

        last_shard_run = shard_idx
        log_fn(f"================ MULTI SHARD {shard_idx:02d} / 31 ================")
        run_host_safety_guard(safety_script)

        union_remaining_req_paths: Set[str] = set()
        for rem_log in union_remaining:
            union_remaining_req_paths.update(log_to_req_files[rem_log])

        cam_seen_logs: Set[str] = set()
        cam_ok, cam_marker = is_shard_done_marker_valid(blobs_dir, "camera", shard_idx, union_remaining)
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
                required_rel_paths=union_remaining_req_paths,
                log_fn=log_fn,
                **extra_stream_kwargs,
            )
            cam_seen_logs.update(cam_res.get("seen_logs", []))
            write_shard_done_marker(
                blobs_dir,
                "camera",
                shard_idx,
                source=cam_res.get("source"),
                requested_logs=union_remaining,
                seen_logs=cam_res.get("seen_logs", []),
                extracted_rel_paths=cam_res.get("extracted_rel_paths", []),
                kept_bytes=cam_res.get("kept_bytes", 0),
            )

        run_host_safety_guard(safety_script)

        lid_seen_logs: Set[str] = set()
        lid_ok, lid_marker = is_shard_done_marker_valid(blobs_dir, "lidar", shard_idx, union_remaining)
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
                required_rel_paths=union_remaining_req_paths,
                log_fn=log_fn,
                **extra_stream_kwargs,
            )
            lid_seen_logs.update(lid_res.get("seen_logs", []))
            write_shard_done_marker(
                blobs_dir,
                "lidar",
                shard_idx,
                source=lid_res.get("source"),
                requested_logs=union_remaining,
                seen_logs=lid_res.get("seen_logs", []),
                extracted_rel_paths=lid_res.get("extracted_rel_paths", []),
                kept_bytes=lid_res.get("kept_bytes", 0),
            )

        shard_seen_logs = sorted((cam_seen_logs | lid_seen_logs) & target_logs)

        for entry in list(blobs_dir.iterdir()):
            if entry.is_dir() and (entry.name not in target_logs or entry.name not in union_remaining):
                shutil.rmtree(entry)

        ready_logs = sorted(
            l for l in union_remaining if is_log_ready_on_disk(blobs_dir, l, log_to_req_files[l])
        )
        need_by_target: Dict[str, List[str]] = {}
        barrier_logs_by_target: Dict[str, List[str]] = {}
        for t in targets:
            done_t = completed_by_target[t.label]
            if args.max_logs is not None:
                quota_t = max(0, args.max_logs - len(done_t))
                selected_t = [l for l in ready_logs if l not in done_t][:quota_t]
                need_by_target[t.label] = selected_t
                barrier_logs_by_target[t.label] = selected_t
            else:
                need_by_target[t.label] = [l for l in ready_logs if l not in done_t]
                barrier_logs_by_target[t.label] = list(ready_logs)

        batch_logs = sorted({l for logs_t in need_by_target.values() for l in logs_t})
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

            for t in targets:
                logs_for_t = need_by_target[t.label]
                if not logs_for_t:
                    log_fn(f"[SHARD {shard_idx:02d}] target={t.label}: 0 uncompleted ready logs; skipping subprocess")
                    continue
                run_host_safety_guard(safety_script)
                cmd = [
                    str(python_bin),
                    str(eval_script),
                    "--checkpoint", str(t.checkpoint),
                    "--eval-root", str(t.eval_root),
                    "--external-blobs-dir", str(blobs_dir),
                    "--external-metric-cache-dir", str(metric_cache_batch),
                    "--only-logs", ",".join(logs_for_t),
                    "--skip-finalize",
                    "--candidate-counts", candidate_counts_str,
                    "--pdm-workers", str(args.score_workers),
                    "--cache-workers", str(args.metric_workers),
                    "--rfworld-repo", str(rfworld_repo),
                    "--data-root", str(data_root),
                    "--safety-script", str(safety_script),
                    "--shard-idx", str(shard_idx),
                ]
                if args.max_logs is not None:
                    cmd.extend(["--max-logs", str(args.max_logs)])
                _run_child_eval(
                    cmd,
                    label=t.label,
                    phase=f"SHARD-{shard_idx:02d}",
                    log_fn=log_fn,
                )

            # Barrier verification: EVERY target must pass strict manifest + CSV + gate_stats checks
            # BEFORE any staged blobs or metric_cache_batch are deleted!
            verify_barrier_committed(
                targets,
                identities,
                barrier_logs_by_target,
                log_to_tokens,
                candidate_counts,
            )
            log_fn(
                f"[BARRIER OK] Shard {shard_idx:02d}: all {len(targets)} target(s) verified committed CSVs & gate_stats"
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
        _run_child_eval(cmd, label=t.label, phase="STEP3-FINALIZE", log_fn=log_fn)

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

    table = format_comparison_table(targets, summaries_by_label, candidate_counts)
    elapsed_min = round((time.time() - t_start) / 60.0, 2)
    multi_summary = {
        "timestamp": datetime.now().isoformat(),
        "mode": "dryrun" if args.max_logs is not None else "full",
        "max_logs": args.max_logs,
        "candidate_counts": list(candidate_counts),
        "elapsed_min": elapsed_min,
        "stage_dir": str(stage_dir),
        "keep_stage": bool(args.keep_stage),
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
    run_multi_eval(argv)


if __name__ == "__main__":
    main()
