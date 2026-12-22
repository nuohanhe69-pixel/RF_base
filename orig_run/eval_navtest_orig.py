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
import os
import pickle
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

RFW_ROOT = Path(os.environ.get("RFW_ROOT", "/home/hnh/rfworld_work")).resolve()
DEFAULT_REPO_ROOT = Path(os.environ.get("RFWORLD_REPO", str(PROJECT_ROOT / "RFWorld"))).resolve()
DEFAULT_DATA_ROOT = Path(os.environ.get("RFWORLD_DATA_ROOT", str(RFW_ROOT / "dataset"))).resolve()
DEFAULT_SAFETY_SCRIPT = Path(os.environ.get("SAFETY_SCRIPT", str(SCRIPT_DIR / "check_host_safety.sh"))).resolve()
HF_BASE = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")

EXPECTED_HEAD = "e7435529742d6090676bc901363bdbc3207da9f2"
EXPECTED_RFWORLD_BASELINE_TAG = "upstream-e7435529"
EXPECTED_RFWORLD_TREE_SHA256 = "60f0652049bfd91fd3f89618c8ed12abc40a396515f6e9f0b50f8bb3a1373576"
EXPECTED_RFWORLD_FILE_COUNT = 147

MIN_C_FREE_GIB = float(os.environ.get("MIN_C_FREE_GIB", "12.0"))
MIN_E_FREE_GIB = float(os.environ.get("MIN_E_FREE_GIB", "15.0"))
MIN_RAM_AVAIL_MB = float(os.environ.get("MIN_RAM_AVAIL_MB", "2560.0"))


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
    prefix = Path(os.environ.get("CONDA_PREFIX") or sys.prefix).resolve()
    injected: Dict[str, str] = {}
    proj_dir = prefix / "share" / "proj"
    if proj_dir.is_dir():
        os.environ.setdefault("PROJ_DATA", str(proj_dir))
        os.environ.setdefault("PROJ_LIB", str(proj_dir))
        if (proj_dir / "copyright_and_licenses.csv").is_file():
            os.environ.setdefault("PROJ_NETWORK", "OFF")
        injected["PROJ_DATA"] = os.environ["PROJ_DATA"]
        injected["PROJ_LIB"] = os.environ["PROJ_LIB"]
    gdal_dir = prefix / "share" / "gdal"
    if gdal_dir.is_dir():
        os.environ.setdefault("GDAL_DATA", str(gdal_dir))
        injected["GDAL_DATA"] = os.environ["GDAL_DATA"]
    gdal_plugins = prefix / "lib" / "gdalplugins"
    if gdal_plugins.is_dir():
        os.environ.setdefault("GDAL_DRIVER_PATH", str(gdal_plugins))
        injected["GDAL_DRIVER_PATH"] = os.environ["GDAL_DRIVER_PATH"]
    os.environ.setdefault("CPL_ZIP_ENCODING", "UTF-8")
    return injected


REPO_ROOT, DATA_ROOT, SAFETY_SCRIPT = _preparse_boot_paths(sys.argv[1:])
TEST_LOGS_DIR = DATA_ROOT / "navsim_logs" / "test"
INJECTED_GEO_ENV = _configure_geo_env()

FORBIDDEN_WRITE_ROOTS = (
    (RFW_ROOT / "exp" / "stream_eval").resolve(),
    (RFW_ROOT / "exp").resolve(),
    DATA_ROOT,
    (RFW_ROOT / "RFWorld").resolve(),
    REPO_ROOT,
    PROJECT_ROOT,
)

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
METRIC_COLS = [
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "driving_direction_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "comfort",
    "score",
]


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def compute_rfworld_tree_sha256(root: Path) -> Tuple[str, int]:
    root = root.resolve()
    h = hashlib.sha256()
    entries: List[Tuple[str, Path]] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        parts = rel.parts
        if any(part in (".git", "__pycache__") or part.endswith(".egg-info") for part in parts):
            continue
        if p.suffix in (".pyc", ".pyo") or p.name == ".DS_Store":
            continue
        entries.append((rel.as_posix(), p))
    entries.sort(key=lambda x: x[0])
    for rel_posix, p in entries:
        fh = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                fh.update(chunk)
        h.update(f"{rel_posix}\t{fh.hexdigest()}\n".encode("utf-8"))
    return h.hexdigest(), len(entries)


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
    resolved = eval_root.expanduser().resolve()
    for forbidden in FORBIDDEN_WRITE_ROOTS:
        if resolved == forbidden:
            raise ValueError(f"Refusing to write into forbidden directory: {resolved}")
        try:
            resolved.relative_to(forbidden)
            raise ValueError(
                f"Refusing to write inside protected directory {forbidden}: got {resolved}"
            )
        except ValueError as exc:
            if "Refusing to write" in str(exc):
                raise
    return resolved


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
    if SAFETY_SCRIPT.is_file():
        res = subprocess.run([str(SAFETY_SCRIPT)], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Safety guard triggered! stdout={res.stdout} stderr={res.stderr}")

    c_free_gib: Optional[float] = None
    if Path("/mnt/c").is_dir():
        st_c = os.statvfs("/mnt/c")
        c_free_gib = round((st_c.f_bavail * st_c.f_frsize) / (1024 ** 3), 2)
        if c_free_gib < MIN_C_FREE_GIB:
            raise RuntimeError(
                f"Windows C: free space too low: {c_free_gib:.2f} GiB (< {MIN_C_FREE_GIB:.2f} GiB guard)"
            )

    e_free_gib: Optional[float] = None
    if Path("/mnt/e").is_dir():
        st_e = os.statvfs("/mnt/e")
        e_free_gib = round((st_e.f_bavail * st_e.f_frsize) / (1024 ** 3), 2)
        if e_free_gib < MIN_E_FREE_GIB:
            raise RuntimeError(
                f"Windows E: (ext4.vhdx host) free space too low: {e_free_gib:.2f} GiB (< {MIN_E_FREE_GIB:.2f} GiB guard)"
            )

    mem_avail_mib: Optional[float] = None
    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.is_file():
        with meminfo_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    mem_avail_mib = round(int(line.split()[1]) / 1024.0, 1)
                    break
        if mem_avail_mib is not None and mem_avail_mib < MIN_RAM_AVAIL_MB:
            raise RuntimeError(
                f"WSL2 available RAM too low: {mem_avail_mib:.1f} MiB (< {MIN_RAM_AVAIL_MB:.1f} MiB guard)"
            )

    return {"c_free_gib": c_free_gib, "e_free_gib": e_free_gib, "ram_avail_mib": mem_avail_mib}


def resolve_url_and_size(url: str) -> Tuple[str, int]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "curl/8.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        final_url = resp.geturl()
        size = int(resp.headers["Content-Length"])
    return final_url, size


def stream_tar_url(
    url: str,
    dest_dir: Path,
    strip_components: int = 3,
    n_workers: int = 8,
    chunk_mb: int = 4,
    max_retries: int = 5,
    required_rel_paths: Optional[Set[str]] = None,
) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    chunk_size = chunk_mb * 1024 * 1024

    for outer_attempt in range(1, max_retries + 1):
        t0 = time.time()
        try:
            final_url, total = resolve_url_and_size(url)
            ranges = [(s, min(s + chunk_size - 1, total - 1)) for s in range(0, total, chunk_size)]
            log(
                f"Streaming {url.split('/')[-1]} ({total / 1048576:.1f} MiB, {len(ranges)} chunks, "
                f"{n_workers} threads, filtered={required_rel_paths is not None})..."
            )

            stop_evt = threading.Event()

            def fetch_chunk(idx: int) -> bytes:
                start, end = ranges[idx]
                expected = end - start + 1
                cur_url = final_url
                for attempt in range(1, 10):
                    if stop_evt.is_set():
                        raise RuntimeError("Feeder stopped")
                    try:
                        req = urllib.request.Request(
                            cur_url,
                            headers={
                                "Range": f"bytes={start}-{end}",
                                "User-Agent": "curl/8.0",
                            },
                        )
                        with urllib.request.urlopen(req, timeout=60) as resp:
                            data = resp.read()
                        if len(data) != expected:
                            raise IOError(f"Chunk {idx} short read {len(data)} != {expected}")
                        return data
                    except Exception as e:
                        if attempt == 9:
                            raise RuntimeError(f"Chunk {idx} failed after 9 tries: {e}") from e
                        time.sleep(min(2 * attempt, 15))
                        if attempt in (3, 6):
                            try:
                                cur_url, _ = resolve_url_and_size(url)
                            except Exception:
                                pass
                raise RuntimeError("Unreachable")

            r_fd, w_fd = os.pipe()
            writer_err: List[BaseException] = []

            def feeder() -> None:
                bytes_fed = 0
                window = max(n_workers * 2, 16)
                try:
                    with os.fdopen(w_fd, "wb", buffering=1024 * 1024) as wf:
                        with ThreadPoolExecutor(max_workers=n_workers) as pool:
                            futures: Dict[int, Any] = {}
                            next_submit = 0
                            for idx in range(len(ranges)):
                                if stop_evt.is_set():
                                    break
                                while next_submit < len(ranges) and len(futures) < window:
                                    futures[next_submit] = pool.submit(fetch_chunk, next_submit)
                                    next_submit += 1
                                data = futures.pop(idx).result()
                                wf.write(data)
                                bytes_fed += len(data)
                                del data
                                if (idx + 1) % 128 == 0 or (idx + 1) == len(ranges):
                                    dt = max(time.time() - t0, 1e-3)
                                    log(
                                        f"  -> {url.split('/')[-1]}: {bytes_fed/1048576:.1f}/{total/1048576:.1f} MiB "
                                        f"({bytes_fed/dt/1048576:.2f} MiB/s)"
                                    )
                except BaseException as exc:
                    writer_err.append(exc)

            t_feed = threading.Thread(target=feeder, daemon=True)
            t_feed.start()

            kept_files = 0
            skipped_files = 0
            kept_bytes = 0
            try:
                with os.fdopen(r_fd, "rb", buffering=1024 * 1024) as rf:
                    with tarfile.open(fileobj=rf, mode="r|gz") as tf:
                        for member in tf:
                            if not member.isfile():
                                continue
                            parts = member.name.lstrip("./").split("/")
                            if len(parts) <= strip_components:
                                continue
                            rel = "/".join(parts[strip_components:])
                            if required_rel_paths is not None and rel not in required_rel_paths:
                                skipped_files += 1
                                continue
                            out_path = dest_dir / rel
                            out_path.parent.mkdir(parents=True, exist_ok=True)
                            src = tf.extractfile(member)
                            if src is not None:
                                if out_path.exists() or out_path.is_symlink():
                                    out_path.unlink()
                                with open(out_path, "wb") as out_f:
                                    shutil.copyfileobj(src, out_f, length=262144)
                                kept_files += 1
                                kept_bytes += member.size
            except BaseException:
                stop_evt.set()
                raise
            finally:
                t_feed.join(timeout=30)

            if writer_err:
                raise writer_err[0]

            dt = max(time.time() - t0, 1e-3)
            log(
                f"[OK] Streamed {url.split('/')[-1]} in {dt:.1f}s ({total/dt/1048576:.2f} MiB/s) | "
                f"kept={kept_files} files ({kept_bytes/1048576:.1f} MiB), skipped={skipped_files}"
            )
            return
        except Exception as exc:
            log(f"[WARN] Stream attempt {outer_attempt}/{max_retries} failed for {url.split('/')[-1]}: {exc}")
            if outer_attempt == max_retries:
                raise
            time.sleep(5 * outer_attempt)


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
    manifest = json.dumps(
        {name: sorted(tokens) for name, tokens in log_to_tokens.items()}, sort_keys=True, separators=(",", ":")
    ).encode()
    return {
        "schema": 1,
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "anchor_sha256": anchor_sha,
        "candidate_counts": list(candidate_counts),
        "rfworld_tree_sha256": tree_sha,
        "scoring_config_sha256": file_sha256(SCORING_CONFIG),
        "navtest_manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "max_logs": max_logs,
    }


def bind_eval_root(root: Path, identity: Dict[str, Any], *, check_only: bool = False) -> None:
    """Only reuse full evaluation logs whose inputs match this run exactly."""
    path = root / "evaluation_manifest.json"
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != identity:
            diff = sorted(k for k in set(previous) | set(identity) if previous.get(k) != identity.get(k))
            raise RuntimeError(f"Evaluation inputs differ ({diff}). Choose a new --eval-root: {root}")
        if identity["max_logs"] is not None and any(root.glob("scores_*/*.csv")):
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


def is_log_ready_on_disk(blobs_dir: Path, log_name: str, req_files: Set[str]) -> bool:
    log_dir = blobs_dir / log_name
    if not log_dir.is_dir():
        return False
    for rel in req_files:
        if not (blobs_dir / rel).is_file():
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


_WORKER_SIM = None
_WORKER_SCORER = None
_WORKER_CANDIDATES: Tuple[int, ...] = (1024, 512, 256)


def _init_pdm_worker(
    scoring_cfg_path: str, candidate_counts: Tuple[int, ...], repo_root_str: str
) -> None:
    global _WORKER_SIM, _WORKER_SCORER, _WORKER_CANDIDATES
    _configure_geo_env()
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    _WORKER_CANDIDATES = candidate_counts
    cfg = OmegaConf.load(scoring_cfg_path)
    OmegaConf.resolve(cfg)
    _WORKER_SIM = instantiate(cfg.simulator)
    _WORKER_SCORER = instantiate(cfg.scorer)
    assert _WORKER_SIM.proposal_sampling == _WORKER_SCORER.proposal_sampling


def _score_token_task(
    task: Tuple[str, str, Dict[int, np.ndarray]]
) -> Tuple[str, Dict[int, Dict[str, Any]]]:
    token, cache_path, traj_by_n = task
    out: Dict[int, Dict[str, Any]] = {}
    try:
        with lzma.open(cache_path, "rb") as f:
            metric_cache: MetricCache = pickle.load(f)

        computed: List[Tuple[np.ndarray, Dict[str, Any]]] = []
        for n in _WORKER_CANDIDATES:
            poses = traj_by_n[n]
            reused = None
            for prev_poses, prev_dict in computed:
                if np.array_equal(poses, prev_poses):
                    reused = dict(prev_dict)
                    break
            if reused is not None:
                out[n] = reused
            else:
                pdm_res = pdm_score(
                    metric_cache=metric_cache,
                    model_trajectory=Trajectory(poses),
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


def load_rfworld_agent_gpu(checkpoint_path: Path) -> RFWorldAgent:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    cfg = RFWorldConfig()
    cfg.resnet34_path = str(DATA_ROOT / "checkpoints" / "resnet34.pth")
    cfg.cluster_file_path = str(ANCHOR_PATH)

    agent = RFWorldAgent(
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
) -> None:
    build_batch_metric_cache(eval_root, metric_cache_batch, ready_logs, max_workers=cache_workers)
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
    with ProcessPoolExecutor(
        max_workers=pdm_workers,
        initializer=_init_pdm_worker,
        initargs=(scoring_cfg_path, candidate_counts, str(REPO_ROOT)),
    ) as pool:
        for tok, res_by_n in pool.map(_score_token_task, scoring_tasks, chunksize=8):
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

    for log_name in ready_logs:
        ldir = blobs_dir / log_name
        if ldir.exists():
            shutil.rmtree(ldir)
    if metric_cache_batch.exists():
        shutil.rmtree(metric_cache_batch)
    gc.collect()
    log(f"[OK] Cleaned temp sensor blobs & metric_cache_batch for {len(ready_logs)} completed logs")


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
                merged_with_avg.to_csv(eval_root / f"final_navtest_{n}.csv", index=False)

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
            (eval_root / "final_gate_stats.json").write_text(json.dumps(summary["gate_stats"], indent=2))

    summary["resources"] = run_safety_guard()
    (eval_root / "progress.json").write_text(json.dumps(summary, indent=2))
    if write_final:
        (eval_root / "final_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Isolated 32-shard streaming navtest evaluator for unpatched RFWorld (e7435529)."
    )
    parser.add_argument("--rfworld-repo", type=Path, default=DEFAULT_REPO_ROOT, help="Path to unpatched RFWorld e7435529")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="Dataset root containing navsim_logs/test, maps, checkpoints, planning")
    parser.add_argument("--safety-script", type=Path, default=DEFAULT_SAFETY_SCRIPT, help="Host safety guard script")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to trained Lightning .ckpt")
    parser.add_argument(
        "--eval-root",
        type=Path,
        required=True,
        help="Output directory (must NOT be inside protected legacy exp/dataset/RFWorld directories)",
    )
    parser.add_argument(
        "--candidate-counts",
        type=str,
        default="1024,512,256",
        help="Comma-separated candidate counts (default: 1024,512,256; use 1024 for fastest Table 1 eval)",
    )
    parser.add_argument("--start-shard", type=int, default=0)
    parser.add_argument("--end-shard", type=int, default=31)
    parser.add_argument("--dl-workers", type=int, default=8)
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
    args = parser.parse_args()

    if args.max_logs is not None and args.max_logs < 1:
        raise ValueError(f"--max-logs must be >= 1, got {args.max_logs}")

    tree_sha = verify_unpatched_repo_and_imports()
    eval_root = validate_eval_root(args.eval_root)
    checkpoint_path = args.checkpoint.expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    candidate_counts = tuple(int(x.strip()) for x in args.candidate_counts.split(",") if x.strip())
    if not candidate_counts or min(candidate_counts) <= 0 or len(set(candidate_counts)) != len(candidate_counts):
        raise ValueError("--candidate-counts requires unique positive counts")

    blobs_dir = eval_root / "_tmp_sensor_blobs_test"
    metric_cache_batch = eval_root / "_tmp_metric_cache_batch"

    t_start = time.time()
    log("=== Initializing Isolated RFWorld (e7435529) Streaming navtest Evaluator ===")
    log(f"navsim.__file__     = {Path(navsim.__file__).resolve()}")
    log(f"rfworld_tree_sha256 = {tree_sha}")
    log(f"geo_env             = {INJECTED_GEO_ENV}")
    log(f"checkpoint          = {checkpoint_path}")
    log(f"eval_root           = {eval_root}")
    log(f"candidates          = {candidate_counts} | max_logs={args.max_logs}")

    res0 = run_safety_guard()
    log(f"Initial resources: {res0}")

    _, log_to_tokens, log_to_req_files = build_navtest_manifest()
    target_logs = set(log_to_tokens.keys())
    log(f"Loaded navtest manifest: {len(target_logs)} logs, 12146 tokens")

    identity = evaluation_identity(checkpoint_path, log_to_tokens, candidate_counts, tree_sha, args.max_logs)
    log(f"checkpoint_sha256   = {identity['checkpoint_sha256']}")
    bind_eval_root(eval_root, identity, check_only=True)
    agent = load_rfworld_agent_gpu(checkpoint_path)
    if file_sha256(checkpoint_path) != identity["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint changed during loading. Evaluate an immutable snapshot.")
    log("Loaded unpatched RFWorldAgent on cuda:0 (IEEE-FP32, allow_tf32=False, sensor_cfg=cur_cam+4lidar)")

    if args.check_only:
        log("[CHECK-ONLY PASS] All repo/tree-hash/guard/geo-env/manifest/checkpoint checks passed cleanly.")
        return

    bind_eval_root(eval_root, identity)
    blobs_dir.mkdir(parents=True, exist_ok=True)

    completed_set = {
        l for l, toks in log_to_tokens.items() if is_log_completed(eval_root, l, toks, candidate_counts)
    }
    log(f"Already completed logs at startup: {len(completed_set)}/{len(target_logs)}")

    last_shard_run = args.start_shard - 1
    for shard_idx in range(args.start_shard, args.end_shard + 1):
        completed_set = {
            l for l, toks in log_to_tokens.items() if is_log_completed(eval_root, l, toks, candidate_counts)
        }
        if len(completed_set) == len(target_logs):
            log("All navtest logs already completed! Stopping shard loop early.")
            break
        if args.max_logs is not None and len(completed_set) >= args.max_logs:
            log(f"Reached --max-logs={args.max_logs} ({len(completed_set)} completed). Stopping shard loop.")
            break

        last_shard_run = shard_idx
        log(f"================ SHARD {shard_idx:02d} / 31 ================")
        run_safety_guard()

        ready_now = sorted(
            l for l in (target_logs - completed_set) if is_log_ready_on_disk(blobs_dir, l, log_to_req_files[l])
        )
        if not (args.skip_download_if_present and shard_idx == args.start_shard and ready_now):
            remaining_req_paths: Set[str] = set()
            for rem_log in (target_logs - completed_set):
                remaining_req_paths.update(log_to_req_files[rem_log])

            cam_url = (
                f"{HF_BASE}/datasets/OpenDriveLab/OpenScene/resolve/main/"
                f"openscene-v1.1/openscene_sensor_test_camera/openscene_sensor_test_camera_{shard_idx}.tgz"
            )
            lid_url = (
                f"{HF_BASE}/datasets/OpenDriveLab/OpenScene/resolve/main/"
                f"openscene-v1.1/openscene_sensor_test_lidar/openscene_sensor_test_lidar_{shard_idx}.tgz"
            )
            stream_tar_url(
                cam_url,
                blobs_dir,
                strip_components=3,
                n_workers=args.dl_workers,
                required_rel_paths=remaining_req_paths,
            )
            run_safety_guard()
            stream_tar_url(
                lid_url,
                blobs_dir,
                strip_components=3,
                n_workers=args.dl_workers,
                required_rel_paths=remaining_req_paths,
            )

        for entry in list(blobs_dir.iterdir()):
            if entry.is_dir() and (entry.name not in target_logs or entry.name in completed_set):
                shutil.rmtree(entry)

        ready_logs = sorted(
            l for l in (target_logs - completed_set) if is_log_ready_on_disk(blobs_dir, l, log_to_req_files[l])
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
        (eval_root / "dryrun_summary.json").write_text(json.dumps(dryrun_summary, indent=2))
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
