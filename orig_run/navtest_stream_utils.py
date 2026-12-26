#!/usr/bin/env python3
"""
Pure-stdlib (+ optional requests keep-alive) streaming, multi-source fallback,
shard-marker, host-safety, and strict CSV/gate validation utilities shared by
`eval_navtest_orig.py` and `eval_navtest_multi.py`.

Zero ML/CUDA/PyTorch/pandas/navsim imports so the multi-checkpoint orchestrator
holds 0 MiB GPU VRAM and minimal CPU RAM, and offline unit tests run identically
on macOS Python 3.9+ and Server A conda Python 3.9.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import requests as _requests
    from requests.adapters import HTTPAdapter as _HTTPAdapter
except ImportError:  # pragma: no cover - stdlib fallback tested explicitly
    _requests = None
    _HTTPAdapter = None


DEFAULT_DOWNLOAD_SOURCES: Tuple[str, ...] = ("modelscope", "hf-mirror")
DEFAULT_PROXY = "http://127.0.0.1:7897"
VALID_SOURCE_NAMES: Tuple[str, ...] = ("modelscope", "hf-mirror", "hf-proxy")

EXPECTED_RFWORLD_HEAD = "e7435529742d6090676bc901363bdbc3207da9f2"
EXPECTED_RFWORLD_BASELINE_TAG = "upstream-e7435529"
EXPECTED_RFWORLD_TREE_SHA256 = "60f0652049bfd91fd3f89618c8ed12abc40a396515f6e9f0b50f8bb3a1373576"
EXPECTED_RFWORLD_FILE_COUNT = 147

MIN_C_FREE_GIB = float(os.environ.get("MIN_C_FREE_GIB", "12.0"))
MIN_E_FREE_GIB = float(os.environ.get("MIN_E_FREE_GIB", "15.0"))
MIN_RAM_AVAIL_MB = float(os.environ.get("MIN_RAM_AVAIL_MB", "2560.0"))

METRIC_COLS: List[str] = [
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "driving_direction_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "comfort",
    "score",
]

GATE_STAT_KEYS: Tuple[str, ...] = (
    "sum_var_pop",
    "sum_var_sample",
    "sum_mean",
    "sum_ratio_gt1",
)

UNBOUND_RESULT_PATTERNS: Tuple[str, ...] = (
    "scores_*",
    "gate_stats",
    "progress.json",
    "dryrun_summary.json",
    "final_*",
)

_CONTENT_RANGE_RE = re.compile(r"bytes\s+\d+-\d+/(\d+)")
_SHARD_MARKER_SCHEMA = 1


def default_log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
        h.update(f"{rel_posix}\t{file_sha256(p)}\n".encode("utf-8"))
    return h.hexdigest(), len(entries)


def configure_geo_env(
    prefix: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Auto-inject PROJ_DATA, PROJ_LIB, GDAL_DATA from conda prefix before geo imports."""
    target_env = os.environ if env is None else env
    if prefix is None:
        prefix = Path(target_env.get("CONDA_PREFIX") or sys.prefix).resolve()
    else:
        prefix = Path(prefix).expanduser().resolve()

    injected: Dict[str, str] = {}
    proj_dir = prefix / "share" / "proj"
    if proj_dir.is_dir():
        target_env.setdefault("PROJ_DATA", str(proj_dir))
        target_env.setdefault("PROJ_LIB", str(proj_dir))
        if (proj_dir / "copyright_and_licenses.csv").is_file():
            target_env.setdefault("PROJ_NETWORK", "OFF")
        injected["PROJ_DATA"] = target_env["PROJ_DATA"]
        injected["PROJ_LIB"] = target_env["PROJ_LIB"]

    gdal_dir = prefix / "share" / "gdal"
    if gdal_dir.is_dir():
        target_env.setdefault("GDAL_DATA", str(gdal_dir))
        injected["GDAL_DATA"] = target_env["GDAL_DATA"]

    gdal_plugins = prefix / "lib" / "gdalplugins"
    if gdal_plugins.is_dir():
        target_env.setdefault("GDAL_DRIVER_PATH", str(gdal_plugins))
        injected["GDAL_DRIVER_PATH"] = target_env["GDAL_DRIVER_PATH"]

    target_env.setdefault("CPL_ZIP_ENCODING", "UTF-8")
    return injected


def _is_same_or_subpath(child: Path, parent: Path) -> bool:
    if child == parent:
        return True
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def paths_overlap(a: Path, b: Path) -> bool:
    ra = a.expanduser().resolve()
    rb = b.expanduser().resolve()
    return _is_same_or_subpath(ra, rb) or _is_same_or_subpath(rb, ra)


def compute_forbidden_write_roots(
    rfw_root: Path,
    data_root: Path,
    repo_root: Path,
    project_root: Path,
) -> Tuple[Path, ...]:
    return (
        (rfw_root / "exp" / "stream_eval").resolve(),
        (rfw_root / "exp").resolve(),
        data_root.expanduser().resolve(),
        (rfw_root / "RFWorld").resolve(),
        repo_root.expanduser().resolve(),
        project_root.expanduser().resolve(),
    )


def validate_output_dir(
    path: Path,
    forbidden_roots: Sequence[Path],
    *,
    label: str = "eval_root",
    reject_ancestors: bool = False,
) -> Path:
    resolved = path.expanduser().resolve()
    for raw_forbidden in forbidden_roots:
        forbidden = raw_forbidden.expanduser().resolve()
        if resolved == forbidden:
            raise ValueError(f"Refusing to write {label} into forbidden directory: {resolved}")
        if _is_same_or_subpath(resolved, forbidden):
            raise ValueError(
                f"Refusing to write {label} inside protected directory {forbidden}: got {resolved}"
            )
        if reject_ancestors and _is_same_or_subpath(forbidden, resolved):
            raise ValueError(
                f"Refusing to use {label} that is an ancestor of protected directory {forbidden}: got {resolved}"
            )
    return resolved


def run_host_safety_guard(
    safety_script: Optional[Path] = None,
    *,
    min_c_gib: float = MIN_C_FREE_GIB,
    min_e_gib: float = MIN_E_FREE_GIB,
    min_ram_mib: float = MIN_RAM_AVAIL_MB,
) -> Dict[str, Optional[float]]:
    if safety_script is not None and safety_script.is_file():
        res = subprocess.run([str(safety_script)], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Safety guard triggered! stdout={res.stdout} stderr={res.stderr}")

    c_free_gib: Optional[float] = None
    if Path("/mnt/c").is_dir():
        st_c = os.statvfs("/mnt/c")
        c_free_gib = round((st_c.f_bavail * st_c.f_frsize) / (1024 ** 3), 2)
        if c_free_gib < min_c_gib:
            raise RuntimeError(
                f"Windows C: free space too low: {c_free_gib:.2f} GiB (< {min_c_gib:.2f} GiB guard)"
            )

    e_free_gib: Optional[float] = None
    if Path("/mnt/e").is_dir():
        st_e = os.statvfs("/mnt/e")
        e_free_gib = round((st_e.f_bavail * st_e.f_frsize) / (1024 ** 3), 2)
        if e_free_gib < min_e_gib:
            raise RuntimeError(
                f"Windows E: (ext4.vhdx host) free space too low: {e_free_gib:.2f} GiB (< {min_e_gib:.2f} GiB guard)"
            )

    mem_avail_mib: Optional[float] = None
    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.is_file():
        with meminfo_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    mem_avail_mib = round(int(line.split()[1]) / 1024.0, 1)
                    break
        if mem_avail_mib is not None and mem_avail_mib < min_ram_mib:
            raise RuntimeError(
                f"WSL2 available RAM too low: {mem_avail_mib:.1f} MiB (< {min_ram_mib:.1f} MiB guard)"
            )

    return {"c_free_gib": c_free_gib, "e_free_gib": e_free_gib, "ram_avail_mib": mem_avail_mib}


@dataclass(frozen=True)
class SourceSpec:
    name: str
    url_template: str
    use_proxy: bool = False
    proxy_url: Optional[str] = None
    trust_env: bool = False
    min_workers: int = 1
    max_workers: int = 16
    cap_only: bool = False

    def shard_url(self, kind: str, shard_idx: int) -> str:
        if kind not in ("camera", "lidar"):
            raise ValueError(f"Invalid shard kind {kind!r}; expected 'camera' or 'lidar'")
        return self.url_template.format(kind=kind, shard_idx=shard_idx)

    def effective_workers(self, requested_workers: int) -> int:
        req = max(1, int(requested_workers))
        if self.cap_only:
            return max(1, min(req, self.max_workers))
        return max(1, min(max(req, self.min_workers), self.max_workers))


def build_named_source(name: str, *, proxy: str = DEFAULT_PROXY) -> SourceSpec:
    key = name.strip().lower()
    if key == "modelscope":
        return SourceSpec(
            name="modelscope",
            url_template=(
                "https://modelscope.cn/datasets/OpenDriveLab/OpenScene/resolve/master/"
                "openscene-v1.1/openscene_sensor_test_{kind}/openscene_sensor_test_{kind}_{shard_idx}.tgz"
            ),
            use_proxy=False,
            proxy_url=None,
            trust_env=False,
            min_workers=1,
            max_workers=4,
            cap_only=True,
        )
    if key == "hf-mirror":
        return SourceSpec(
            name="hf-mirror",
            url_template=(
                "https://hf-mirror.com/datasets/OpenDriveLab/OpenScene/resolve/main/"
                "openscene-v1.1/openscene_sensor_test_{kind}/openscene_sensor_test_{kind}_{shard_idx}.tgz"
            ),
            use_proxy=False,
            proxy_url=None,
            trust_env=False,
            min_workers=8,
            max_workers=16,
            cap_only=False,
        )
    if key == "hf-proxy":
        clean_proxy = (proxy or "").strip()
        if not clean_proxy:
            raise ValueError("Source 'hf-proxy' requires a non-empty --proxy URL")
        return SourceSpec(
            name="hf-proxy",
            url_template=(
                "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/"
                "openscene-v1.1/openscene_sensor_test_{kind}/openscene_sensor_test_{kind}_{shard_idx}.tgz"
            ),
            use_proxy=True,
            proxy_url=clean_proxy,
            trust_env=False,
            min_workers=8,
            max_workers=16,
            cap_only=False,
        )
    raise ValueError(
        f"Unknown download source {name!r}; supported sources: {', '.join(VALID_SOURCE_NAMES)}"
    )


def parse_download_sources(
    sources_csv: Optional[str] = None,
    *,
    proxy: str = DEFAULT_PROXY,
    hf_endpoint: Optional[str] = None,
    explicit_proxy_for_endpoint: Optional[str] = None,
) -> List[SourceSpec]:
    """Build ordered SourceSpec list; legacy --hf-endpoint cleanly overrides named sources."""
    if hf_endpoint is not None and hf_endpoint.strip():
        base = hf_endpoint.strip().rstrip("/")
        ep_proxy = (explicit_proxy_for_endpoint or "").strip() or None
        return [
            SourceSpec(
                name="hf-endpoint",
                url_template=(
                    f"{base}/datasets/OpenDriveLab/OpenScene/resolve/main/"
                    "openscene-v1.1/openscene_sensor_test_{kind}/openscene_sensor_test_{kind}_{shard_idx}.tgz"
                ),
                use_proxy=ep_proxy is not None,
                proxy_url=ep_proxy,
                trust_env=ep_proxy is None,
                min_workers=1,
                max_workers=64,
                cap_only=True,
            )
        ]

    raw = ",".join(DEFAULT_DOWNLOAD_SOURCES) if sources_csv is None else sources_csv
    names = [part.strip() for part in raw.split(",") if part.strip()]
    if not names:
        raise ValueError("--download-sources must specify at least one source")
    seen: Set[str] = set()
    specs: List[SourceSpec] = []
    for name in names:
        spec = build_named_source(name, proxy=proxy)
        if spec.name in seen:
            continue
        seen.add(spec.name)
        specs.append(spec)
    return specs


def _make_requests_session(
    *,
    proxy_url: Optional[str] = None,
    bypass_env_proxy: bool = False,
    pool_size: int = 4,
) -> Any:
    if _requests is None or _HTTPAdapter is None:
        return None
    sess = _requests.Session()
    if bypass_env_proxy or proxy_url:
        sess.trust_env = False
    if proxy_url:
        sess.proxies = {"http": proxy_url, "https": proxy_url}
    elif bypass_env_proxy:
        sess.proxies = {}
    adapter = _HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=0)
    sess.mount("http://", adapter)
    sess.mount("https://", adapter)
    sess.headers.update({"User-Agent": "curl/8.0"})
    return sess


def _make_urllib_opener(
    *,
    proxy_url: Optional[str] = None,
    bypass_env_proxy: bool = False,
) -> urllib.request.OpenerDirector:
    if proxy_url:
        return urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
        )
    if bypass_env_proxy:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def _should_use_requests(use_requests: Optional[bool]) -> bool:
    if use_requests is False:
        return False
    if use_requests is True:
        if _requests is None:
            raise RuntimeError("requests backend explicitly requested but requests is not installed")
        return True
    return _requests is not None


def _extract_http_status(exc: BaseException) -> Optional[int]:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code
    resp = getattr(exc, "response", None)
    if resp is not None:
        code = getattr(resp, "status_code", None)
        if isinstance(code, int):
            return code
    return None


def resolve_url_and_size(
    url: str,
    *,
    proxy_url: Optional[str] = None,
    bypass_env_proxy: bool = False,
    session: Any = None,
    use_requests: Optional[bool] = None,
    timeout: float = 30.0,
) -> Tuple[str, int]:
    """Resolve redirects and return (final_url, content_length_bytes)."""
    if session is not None or _should_use_requests(use_requests):
        own_session = session is None
        sess = session if session is not None else _make_requests_session(
            proxy_url=proxy_url, bypass_env_proxy=bypass_env_proxy, pool_size=2
        )
        try:
            with sess.head(
                url,
                allow_redirects=True,
                timeout=timeout,
                headers={"User-Agent": "curl/8.0"},
            ) as resp:
                need_range_probe = resp.status_code == 405 or (
                    resp.ok and "Content-Length" not in resp.headers
                )
                if not need_range_probe:
                    resp.raise_for_status()
                    final_url = resp.url
                    if "Content-Length" not in resp.headers:
                        raise IOError(f"HEAD response missing Content-Length for {url}")
                    size = int(resp.headers["Content-Length"])
                    if size <= 0:
                        raise IOError(f"Invalid Content-Length {size} for {url}")
                    return final_url, size
            with sess.get(
                url,
                allow_redirects=True,
                timeout=timeout,
                stream=True,
                headers={"User-Agent": "curl/8.0", "Range": "bytes=0-0"},
            ) as gresp:
                gresp.raise_for_status()
                final_url = gresp.url
                cr = gresp.headers.get("Content-Range", "")
                m = _CONTENT_RANGE_RE.search(cr)
                if m:
                    size = int(m.group(1))
                elif "Content-Length" in gresp.headers:
                    size = int(gresp.headers["Content-Length"])
                else:
                    raise IOError(f"Missing Content-Length / Content-Range for {url}")
                if size <= 0:
                    raise IOError(f"Invalid Content-Length {size} for {url}")
                return final_url, size
        finally:
            if own_session and sess is not None:
                sess.close()

    opener = _make_urllib_opener(proxy_url=proxy_url, bypass_env_proxy=bypass_env_proxy)
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "curl/8.0"})
    try:
        with opener.open(req, timeout=timeout) as resp:
            final_url = resp.geturl()
            raw_len = resp.headers.get("Content-Length")
            if raw_len is not None:
                size = int(raw_len)
                if size <= 0:
                    raise IOError(f"Invalid Content-Length {size} for {url}")
                return final_url, size
    except urllib.error.HTTPError as exc:
        code = exc.code
        try:
            exc.close()
        except Exception:
            pass
        if code != 405:
            raise

    # Fallback probe via Range: bytes=0-0 if HEAD lacked Content-Length or returned 405.
    req_get = urllib.request.Request(
        url,
        headers={"User-Agent": "curl/8.0", "Range": "bytes=0-0"},
    )
    with opener.open(req_get, timeout=timeout) as resp:
        final_url = resp.geturl()
        cr = resp.headers.get("Content-Range", "")
        m = _CONTENT_RANGE_RE.search(cr)
        if m:
            size = int(m.group(1))
        elif resp.headers.get("Content-Length"):
            size = int(resp.headers["Content-Length"])
        else:
            raise IOError(f"Missing Content-Length / Content-Range for {url}")
        if size <= 0:
            raise IOError(f"Invalid Content-Length {size} for {url}")
        return final_url, size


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
    log_fn: Callable[[str], None] = default_log,
) -> Dict[str, Any]:
    """
    Stream a remote `.tgz` via parallel HTTP Range chunks directly into `tarfile.open(..., "r|gz")`
    and extract only `required_rel_paths` to `dest_dir` without writing the archive to disk.

    Key resilience properties:
      - Persistent keep-alive HTTP connection pooling per worker thread (requests.Session with
        clean stdlib urllib fallback).
      - Thread-safe shared redirect URL refresh: when any worker refreshes an expired/failing
        CDN redirect URL, all sibling workers adopt the new URL immediately without HEAD storms.
      - Underlying feeder/HTTP/socket `writer_err[0]` is ALWAYS surfaced instead of being masked
        by `tarfile.ReadError("unexpected end of data")`.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, int(n_workers))
    eff_chunk_size = int(chunk_bytes) if chunk_bytes is not None else int(chunk_mb) * 1024 * 1024
    if eff_chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {eff_chunk_size}")
    if max_retries < 1:
        raise ValueError(f"max_retries must be >= 1, got {max_retries}")
    if inner_retries < 1:
        raise ValueError(f"inner_retries must be >= 1, got {inner_retries}")

    use_req_backend = _should_use_requests(use_requests)
    backend_name = "requests-keepalive" if use_req_backend else "urllib-stdlib"
    src_tag = f"[{source_label}] " if source_label else ""
    shard_name = url.split("/")[-1]

    for outer_attempt in range(1, max_retries + 1):
        t0 = time.time()
        stop_evt = threading.Event()
        sessions_lock = threading.Lock()
        workers_cond = threading.Condition(sessions_lock)
        active_workers = 0
        teardown_started = False
        session_records: List[Dict[str, Any]] = []
        thread_local = threading.local()

        def _interruptible_sleep(delay: float) -> None:
            if delay <= 0:
                return
            if sleep_fn is time.sleep:
                stop_evt.wait(delay)
            else:
                sleep_fn(delay)

        def acquire_thread_client() -> Tuple[Any, Optional[Dict[str, Any]]]:
            if use_req_backend:
                with sessions_lock:
                    if teardown_started or stop_evt.is_set():
                        raise RuntimeError("Feeder stopped")
                    rec = getattr(thread_local, "session_rec", None)
                    if rec is None or rec["close_requested"] or rec["closed"]:
                        sess = _make_requests_session(
                            proxy_url=proxy_url,
                            bypass_env_proxy=bypass_env_proxy,
                            pool_size=4,
                        )
                        rec = {
                            "session": sess,
                            "in_use": 1,
                            "close_requested": False,
                            "closed": False,
                        }
                        session_records.append(rec)
                        thread_local.session_rec = rec
                    else:
                        rec["in_use"] += 1
                    return rec["session"], rec
            with sessions_lock:
                if teardown_started or stop_evt.is_set():
                    raise RuntimeError("Feeder stopped")
            client = getattr(thread_local, "urllib_opener", None)
            if client is None:
                client = _make_urllib_opener(
                    proxy_url=proxy_url,
                    bypass_env_proxy=bypass_env_proxy,
                )
                thread_local.urllib_opener = client
            return client, None

        def release_thread_client(rec: Optional[Dict[str, Any]]) -> None:
            if rec is None:
                return
            sess_to_close = None
            with sessions_lock:
                rec["in_use"] -= 1
                if rec["in_use"] == 0 and rec["close_requested"] and not rec["closed"]:
                    rec["closed"] = True
                    sess_to_close = rec["session"]
                    if getattr(thread_local, "session_rec", None) is rec:
                        thread_local.session_rec = None
            if sess_to_close is not None:
                try:
                    sess_to_close.close()
                except Exception:
                    pass

        attempt_err: Optional[Exception] = None
        try:
            head_sess, head_rec = acquire_thread_client() if use_req_backend else (None, None)
            try:
                final_url, total = resolve_url_and_size(
                    url,
                    proxy_url=proxy_url,
                    bypass_env_proxy=bypass_env_proxy,
                    session=head_sess,
                    use_requests=use_req_backend,
                    timeout=min(read_timeout, 30.0),
                )
            finally:
                release_thread_client(head_rec)

            ranges = [
                (s, min(s + eff_chunk_size - 1, total - 1))
                for s in range(0, total, eff_chunk_size)
            ]
            log_fn(
                f"{src_tag}Streaming {shard_name} ({total / 1048576:.1f} MiB, {len(ranges)} chunks, "
                f"{n_workers} threads, {backend_name}, filtered={required_rel_paths is not None})..."
            )

            url_lock = threading.Lock()
            refresh_lock = threading.Lock()
            shared_url_box: Dict[str, Any] = {
                "url": final_url,
                "version": 0,
                "last_refresh_ts": time.monotonic(),
            }

            def maybe_refresh_shared_url(seen_version: int) -> None:
                if stop_evt.is_set():
                    return
                with refresh_lock:
                    if stop_evt.is_set():
                        return
                    with url_lock:
                        cur_ver = shared_url_box["version"]
                        since_refresh = time.monotonic() - shared_url_box["last_refresh_ts"]
                    if cur_ver != seen_version:
                        return
                    if cur_ver > 0 and since_refresh < refresh_cooldown_s:
                        return
                    ref_rec: Optional[Dict[str, Any]] = None
                    try:
                        ref_sess, ref_rec = acquire_thread_client() if use_req_backend else (None, None)
                        new_url, new_total = resolve_url_and_size(
                            url,
                            proxy_url=proxy_url,
                            bypass_env_proxy=bypass_env_proxy,
                            session=ref_sess,
                            use_requests=use_req_backend,
                            timeout=min(read_timeout, 30.0),
                        )
                        if new_total != total:
                            raise IOError(
                                f"Refreshed Content-Length mismatch for {shard_name}: {new_total} != {total}"
                            )
                        with url_lock:
                            shared_url_box["url"] = new_url
                            shared_url_box["version"] += 1
                            shared_url_box["last_refresh_ts"] = time.monotonic()
                    except Exception:
                        pass
                    finally:
                        release_thread_client(ref_rec)

            def fetch_chunk(idx: int) -> bytes:
                nonlocal active_workers
                with workers_cond:
                    if teardown_started or stop_evt.is_set():
                        raise RuntimeError("Feeder stopped")
                    active_workers += 1
                try:
                    start, end = ranges[idx]
                    expected = end - start + 1
                    for attempt in range(1, inner_retries + 1):
                        if stop_evt.is_set():
                            raise RuntimeError("Feeder stopped")
                        with url_lock:
                            cur_url = shared_url_box["url"]
                            seen_version = shared_url_box["version"]
                        rec: Optional[Dict[str, Any]] = None
                        try:
                            client, rec = acquire_thread_client()
                            req_headers = {
                                "Range": f"bytes={start}-{end}",
                                "User-Agent": "curl/8.0",
                                "Connection": "keep-alive",
                            }
                            if use_req_backend:
                                with client.get(
                                    cur_url,
                                    headers=req_headers,
                                    timeout=(connect_timeout, read_timeout),
                                    allow_redirects=True,
                                    stream=True,
                                ) as resp:
                                    resp.raise_for_status()
                                    status = resp.status_code
                                    if not (
                                        status == 206
                                        or (status == 200 and start == 0 and expected == total)
                                    ):
                                        raise IOError(
                                            f"Chunk {idx}: expected HTTP 206 for Range {start}-{end}, got HTTP {status}"
                                        )
                                    buf = bytearray()
                                    for piece in resp.iter_content(chunk_size=262144):
                                        if stop_evt.is_set():
                                            raise RuntimeError("Feeder stopped")
                                        if not piece:
                                            continue
                                        buf.extend(piece)
                                        if len(buf) > expected:
                                            raise IOError(
                                                f"Chunk {idx} oversize read > {expected} bytes"
                                            )
                                    data = bytes(buf)
                            else:
                                req = urllib.request.Request(cur_url, headers=req_headers)
                                with client.open(req, timeout=read_timeout) as resp:
                                    status = getattr(resp, "status", resp.getcode())
                                    if not (
                                        status == 206
                                        or (status == 200 and start == 0 and expected == total)
                                    ):
                                        raise IOError(
                                            f"Chunk {idx}: expected HTTP 206 for Range {start}-{end}, got HTTP {status}"
                                        )
                                    buf = bytearray()
                                    while len(buf) <= expected:
                                        if stop_evt.is_set():
                                            raise RuntimeError("Feeder stopped")
                                        piece = resp.read(min(262144, expected + 1 - len(buf)))
                                        if not piece:
                                            break
                                        buf.extend(piece)
                                    data = bytes(buf)
                            if len(data) != expected:
                                raise IOError(f"Chunk {idx} short read {len(data)} != {expected}")
                            return data
                        except Exception as exc:
                            status_code = _extract_http_status(exc)
                            err_msg = str(exc)
                            if isinstance(exc, urllib.error.HTTPError):
                                try:
                                    exc.close()
                                except Exception:
                                    pass
                            if stop_evt.is_set():
                                raise RuntimeError("Feeder stopped") from exc
                            if attempt == inner_retries:
                                raise RuntimeError(
                                    f"Chunk {idx} failed after {inner_retries} tries: {err_msg}"
                                ) from exc
                            _interruptible_sleep(min(2 * attempt, 15))
                            if stop_evt.is_set():
                                raise RuntimeError("Feeder stopped") from exc
                            if attempt in (3, 6) or status_code in (401, 403, 404, 410, 502, 503):
                                maybe_refresh_shared_url(seen_version)
                        finally:
                            release_thread_client(rec)
                    raise RuntimeError("Unreachable")
                finally:
                    with workers_cond:
                        active_workers -= 1
                        if active_workers == 0:
                            workers_cond.notify_all()

            r_fd, w_fd = os.pipe()
            writer_err: List[BaseException] = []
            writer_err_lock = threading.Lock()

            def record_writer_err(exc: BaseException) -> None:
                with writer_err_lock:
                    if not stop_evt.is_set():
                        writer_err.append(exc)
                        stop_evt.set()

            def feeder() -> None:
                bytes_fed = 0
                window = max(n_workers * 2, 16)
                wf = None
                pool: Optional[ThreadPoolExecutor] = None
                futures: Dict[int, Any] = {}
                try:
                    wf = os.fdopen(w_fd, "wb", buffering=1024 * 1024)
                except BaseException as exc:
                    record_writer_err(exc)
                    try:
                        os.close(w_fd)
                    except OSError:
                        pass
                    return

                aborted = False
                try:
                    pool = ThreadPoolExecutor(max_workers=n_workers)
                    next_submit = 0
                    for idx in range(len(ranges)):
                        if stop_evt.is_set():
                            aborted = True
                            break
                        while next_submit < len(ranges) and len(futures) < window:
                            futures[next_submit] = pool.submit(fetch_chunk, next_submit)
                            next_submit += 1
                        fut = futures.pop(idx)
                        while True:
                            if stop_evt.is_set():
                                fut.cancel()
                                aborted = True
                                break
                            try:
                                data = fut.result(timeout=0.5)
                                break
                            except FuturesTimeoutError:
                                continue
                        if aborted:
                            break
                        wf.write(data)
                        bytes_fed += len(data)
                        del data
                        if (idx + 1) % 128 == 0 or (idx + 1) == len(ranges):
                            dt = max(time.time() - t0, 1e-3)
                            log_fn(
                                f"  -> {src_tag}{shard_name}: {bytes_fed/1048576:.1f}/{total/1048576:.1f} MiB "
                                f"({bytes_fed/dt/1048576:.2f} MiB/s)"
                            )
                except BaseException as exc:
                    aborted = True
                    record_writer_err(exc)
                finally:
                    # Record writer_err & stop_evt BEFORE closing wf so the reader thread
                    # always observes writer_err after seeing EOF on r_fd.
                    for fut in list(futures.values()):
                        fut.cancel()
                    try:
                        wf.close()
                    except OSError:
                        pass
                    if pool is not None:
                        if aborted or stop_evt.is_set():
                            pool.shutdown(wait=False, cancel_futures=True)
                        else:
                            pool.shutdown(wait=True)

            t_feed = threading.Thread(target=feeder, daemon=True)
            t_feed.start()

            kept_files = 0
            skipped_files = 0
            kept_bytes = 0
            extracted_rel_paths: List[str] = []
            seen_logs: Set[str] = set()
            read_err: Optional[BaseException] = None
            rf = None
            try:
                rf = os.fdopen(r_fd, "rb", buffering=1024 * 1024)
            except BaseException as exc:
                with writer_err_lock:
                    stop_evt.set()
                read_err = exc
                try:
                    os.close(r_fd)
                except OSError:
                    pass

            if rf is not None:
                try:
                    with tarfile.open(fileobj=rf, mode="r|gz") as tf:
                        for member in tf:
                            if not member.isfile():
                                continue
                            parts = [p for p in member.name.lstrip("./").split("/") if p]
                            if len(parts) <= strip_components:
                                continue
                            rel_parts = parts[strip_components:]
                            if any(p in (".", "..") for p in rel_parts):
                                raise ValueError(f"Unsafe tar member path: {member.name}")
                            rel = "/".join(rel_parts)
                            if len(rel_parts) >= 2:
                                seen_logs.add(rel_parts[0])
                            if required_rel_paths is not None and rel not in required_rel_paths:
                                skipped_files += 1
                                continue
                            out_path = dest_dir / rel
                            out_path.parent.mkdir(parents=True, exist_ok=True)
                            src = tf.extractfile(member)
                            if src is not None:
                                if out_path.exists() or out_path.is_symlink():
                                    out_path.unlink()
                                try:
                                    with open(out_path, "wb") as out_f:
                                        shutil.copyfileobj(src, out_f, length=262144)
                                except BaseException:
                                    try:
                                        if out_path.exists() or out_path.is_symlink():
                                            out_path.unlink()
                                    except OSError:
                                        pass
                                    raise
                                kept_files += 1
                                kept_bytes += member.size
                                extracted_rel_paths.append(rel)
                    # Drain any trailing bytes past tar end-of-archive zero blocks so feeder()
                    # reaches clean EOF instead of hitting BrokenPipeError when rf closes.
                    while rf.read(262144):
                        pass
                except BaseException as exc:
                    # Set stop_evt under writer_err_lock BEFORE closing rf so any BrokenPipeError
                    # in feeder() caused by closing r_fd is never recorded into writer_err.
                    with writer_err_lock:
                        stop_evt.set()
                    read_err = exc
                finally:
                    try:
                        rf.close()
                    except OSError:
                        pass

            t_feed.join(timeout=30)

            with writer_err_lock:
                first_writer_err = writer_err[0] if writer_err else None

            if isinstance(read_err, (KeyboardInterrupt, SystemExit)):
                raise read_err
            if first_writer_err is not None:
                raise first_writer_err
            if read_err is not None:
                raise read_err

            dt = max(time.time() - t0, 1e-3)
            with url_lock:
                last_final_url = shared_url_box["url"]
            log_fn(
                f"[OK] {src_tag}Streamed {shard_name} in {dt:.1f}s ({total/dt/1048576:.2f} MiB/s) | "
                f"kept={kept_files} files ({kept_bytes/1048576:.1f} MiB), skipped={skipped_files}"
            )
            return {
                "url": url,
                "final_url": last_final_url,
                "source": source_label,
                "http_backend": backend_name,
                "total_bytes": total,
                "kept_files": kept_files,
                "skipped_files": skipped_files,
                "kept_bytes": kept_bytes,
                "elapsed_s": round(dt, 3),
                "extracted_rel_paths": sorted(extracted_rel_paths),
                "seen_logs": sorted(seen_logs),
            }
        except Exception as exc:
            attempt_err = exc
            log_fn(
                f"[WARN] {src_tag}Stream attempt {outer_attempt}/{max_retries} failed for {shard_name}: {exc}"
            )
        finally:
            stop_evt.set()
            to_close_now: List[Any] = []
            with workers_cond:
                teardown_started = True
                # Briefly wait for in-flight workers to finish/abort so their sessions close cleanly
                # and previous-attempt threads do not overlap into outer_attempt + 1.
                deadline = time.monotonic() + min(read_timeout, 5.0)
                while active_workers > 0:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    workers_cond.wait(timeout=rem)
                for rec in session_records:
                    rec["close_requested"] = True
                    if rec["in_use"] == 0 and not rec["closed"]:
                        rec["closed"] = True
                        to_close_now.append(rec["session"])
            for sess in to_close_now:
                try:
                    sess.close()
                except Exception:
                    pass

        if attempt_err is not None:
            if outer_attempt == max_retries:
                raise attempt_err
            sleep_fn(5 * outer_attempt)

    raise RuntimeError("Unreachable")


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
    log_fn: Callable[[str], None] = default_log,
) -> Dict[str, Any]:
    """Stream one camera/lidar shard, automatically falling back across ordered sources."""
    if not sources:
        raise ValueError("No download sources configured")
    errors: List[Tuple[str, Exception]] = []
    for idx, src in enumerate(sources):
        url = src.shard_url(kind, shard_idx)
        eff_workers = src.effective_workers(dl_workers)
        try:
            res = stream_tar_url(
                url,
                dest_dir,
                strip_components=strip_components,
                n_workers=eff_workers,
                chunk_mb=chunk_mb,
                max_retries=max_retries,
                required_rel_paths=required_rel_paths,
                proxy_url=src.proxy_url if src.use_proxy else None,
                bypass_env_proxy=not src.trust_env,
                source_label=src.name,
                use_requests=use_requests,
                connect_timeout=connect_timeout,
                read_timeout=read_timeout,
                inner_retries=inner_retries,
                chunk_bytes=chunk_bytes,
                refresh_cooldown_s=refresh_cooldown_s,
                sleep_fn=sleep_fn,
                log_fn=log_fn,
            )
            res["source"] = src.name
            res["effective_workers"] = eff_workers
            return res
        except Exception as exc:
            errors.append((src.name, exc))
            if idx + 1 < len(sources):
                log_fn(
                    f"[WARN] Source '{src.name}' failed for {kind}_{shard_idx} after {max_retries} attempt(s) "
                    f"({exc}); falling back to '{sources[idx + 1].name}'..."
                )
    detail = "; ".join(f"{name}: {err}" for name, err in errors)
    raise RuntimeError(
        f"All download sources failed for {kind}_{shard_idx}: {detail}"
    ) from errors[-1][1]


def shard_marker_path(blobs_dir: Path, kind: str, shard_idx: int) -> Path:
    if kind == "camera":
        return blobs_dir / f".cam_shard_{shard_idx}.done"
    if kind == "lidar":
        return blobs_dir / f".lidar_shard_{shard_idx}.done"
    raise ValueError(f"Unknown marker kind: {kind!r}")


def write_shard_done_marker(
    blobs_dir: Path,
    kind: str,
    shard_idx: int,
    *,
    source: Optional[str],
    requested_logs: Iterable[str],
    seen_logs: Iterable[str],
    extracted_rel_paths: Sequence[str],
    kept_bytes: int,
) -> Path:
    rel_list = sorted(set(extracted_rel_paths))
    extracted_logs = sorted({p.split("/", 1)[0] for p in rel_list if "/" in p})
    payload = {
        "schema": _SHARD_MARKER_SCHEMA,
        "kind": kind,
        "shard_idx": int(shard_idx),
        "source": source,
        "requested_logs": sorted(set(requested_logs)),
        "seen_logs": sorted(set(seen_logs)),
        "extracted_logs": extracted_logs,
        "kept_files": len(rel_list),
        "kept_bytes": int(kept_bytes),
        "extracted_rel_paths": rel_list,
        "timestamp": datetime.now().isoformat(),
    }
    path = shard_marker_path(blobs_dir, kind, shard_idx)
    atomic_write_json(path, payload)
    return path


def read_shard_done_marker(blobs_dir: Path, kind: str, shard_idx: int) -> Optional[Dict[str, Any]]:
    path = shard_marker_path(blobs_dir, kind, shard_idx)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def is_shard_done_marker_valid(
    blobs_dir: Path,
    kind: str,
    shard_idx: int,
    remaining_logs: Set[str],
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """
    Validate `.cam_shard_<idx>.done` (or `.lidar_shard_<idx>.done`) before skipping a download:
      1. Schema, kind, and shard_idx match.
      2. Every currently needed log in `remaining_logs` was included in `requested_logs`.
      3. `kept_files == len(extracted_rel_paths)` and every extracted file belonging to
         `remaining_logs` still exists on disk as a regular file.
    """
    data = read_shard_done_marker(blobs_dir, kind, shard_idx)
    if data is None:
        return False, None
    if (
        data.get("schema") != _SHARD_MARKER_SCHEMA
        or data.get("kind") != kind
        or data.get("shard_idx") != int(shard_idx)
    ):
        return False, None
    req_logs = data.get("requested_logs")
    rel_paths = data.get("extracted_rel_paths")
    kept_files = data.get("kept_files")
    if (
        not isinstance(req_logs, list)
        or not isinstance(rel_paths, list)
        or not isinstance(kept_files, int)
        or kept_files != len(rel_paths)
    ):
        return False, None
    if not set(remaining_logs).issubset(set(req_logs)):
        return False, None
    for rel in rel_paths:
        if not isinstance(rel, str) or "/" not in rel:
            return False, None
        log_name = rel.split("/", 1)[0]
        if log_name in remaining_logs and not (blobs_dir / rel).is_file():
            return False, None
    return True, data


def remove_shard_done_markers(blobs_dir: Path, shard_idx: int) -> None:
    for kind in ("camera", "lidar"):
        p = shard_marker_path(blobs_dir, kind, shard_idx)
        try:
            if p.exists() or p.is_symlink():
                p.unlink()
        except OSError:
            pass


def is_log_ready_on_disk(blobs_dir: Path, log_name: str, req_files: Set[str]) -> bool:
    log_dir = blobs_dir / log_name
    if not log_dir.is_dir():
        return False
    for rel in req_files:
        if not (blobs_dir / rel).is_file():
            return False
    return True


def validate_score_csv_file(csv_path: Path, expected_tokens: Sequence[str], label: str) -> None:
    """Pure-stdlib equivalent of `validate_score_rows` (strict token, valid==True, finite metrics)."""
    if not csv_path.is_file():
        raise ValueError(f"{label}: missing CSV {csv_path}")
    required = {"token", "valid", *METRIC_COLS}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{label}: empty CSV {csv_path}")
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"{label}: missing columns {sorted(missing)}")

        seen_tokens: Set[str] = set()
        row_count = 0
        for row in reader:
            row_count += 1
            tok = row.get("token")
            if tok is None or tok == "" or tok in seen_tokens:
                raise ValueError(f"{label}: invalid, duplicate or missing tokens")
            seen_tokens.add(tok)

            raw_valid = (row.get("valid") or "").strip()
            if raw_valid.lower() != "true":
                raise ValueError(f"{label}: invalid, duplicate or missing tokens")

            for key in METRIC_COLS:
                raw_val = (row.get(key) or "").strip()
                if not raw_val:
                    raise ValueError(f"{label}: invalid metric {key}")
                try:
                    fval = float(raw_val)
                except ValueError as exc:
                    raise ValueError(f"{label}: invalid metric {key}") from exc
                if not math.isfinite(fval):
                    raise ValueError(f"{label}: invalid metric {key}")

    expected_set = set(expected_tokens)
    if row_count != len(expected_tokens) or seen_tokens != expected_set:
        raise ValueError(f"{label}: invalid, duplicate or missing tokens")


def validate_gate_stats_file(gate_path: Path, log_name: str, expected_token_count: int) -> None:
    if not gate_path.is_file():
        raise ValueError(f"{gate_path}: missing gate_stats file")
    gd = json.loads(gate_path.read_text(encoding="utf-8"))
    if gd.get("num_tokens") != expected_token_count or gd.get("log_name") != log_name:
        raise ValueError(f"{gate_path}: log_name or num_tokens mismatch")
    for key in GATE_STAT_KEYS:
        vals = gd.get(key)
        if not isinstance(vals, list) or len(vals) != 9:
            raise ValueError(f"{gate_path}: invalid gate key {key}")
        for v in vals:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError(f"{gate_path}: non-finite gate value in {key}")


def is_log_completed_stdlib(
    eval_root: Path,
    log_name: str,
    expected_tokens: Sequence[str],
    candidate_counts: Sequence[int],
    *,
    log_fn: Optional[Callable[[str], None]] = None,
) -> bool:
    for n in candidate_counts:
        p = eval_root / f"scores_{n}" / f"{log_name}.csv"
        if not p.is_file():
            return False
        try:
            validate_score_csv_file(p, expected_tokens, str(p))
        except (OSError, ValueError, TypeError) as exc:
            if log_fn is not None:
                log_fn(f"[WARN] Invalid cached scores for {log_name}, N={n}: {exc}")
            return False
    gp = eval_root / "gate_stats" / f"{log_name}.json"
    try:
        validate_gate_stats_file(gp, log_name, len(expected_tokens))
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False
    return True


def validate_eval_root_manifest_stdlib(
    eval_root: Path,
    expected_identity: Dict[str, Any],
    *,
    require_exists: bool = False,
) -> bool:
    """
    Validate `evaluation_manifest.json` in `eval_root` against `expected_identity`.
    Returns True if manifest exists and matches; False if eval_root has no manifest
    and no unbound artifacts (when `require_exists=False`). Raises RuntimeError on
    mismatch or unbound results.
    """
    mpath = eval_root / "evaluation_manifest.json"
    if mpath.is_file():
        previous = json.loads(mpath.read_text(encoding="utf-8"))
        if previous != expected_identity:
            diff = sorted(
                k for k in set(previous) | set(expected_identity)
                if previous.get(k) != expected_identity.get(k)
            )
            raise RuntimeError(
                f"Evaluation inputs differ ({diff}). Choose a new --eval-root: {eval_root}"
            )
        return True
    if require_exists:
        raise RuntimeError(f"Missing evaluation_manifest.json in {eval_root}")
    if eval_root.exists():
        for pattern in UNBOUND_RESULT_PATTERNS:
            if any(eval_root.glob(pattern)):
                raise RuntimeError(f"Unbound evaluation results in {eval_root}. Choose a new --eval-root.")
    return False


def bind_eval_root_manifest_stdlib(
    eval_root: Path,
    expected_identity: Dict[str, Any],
) -> bool:
    """
    Validate or atomically write `<eval_root>/evaluation_manifest.json` with exact
    byte/schema parity to `eval_navtest_orig.bind_eval_root()`.

    Returns True if a new manifest was written, False if an identical manifest already existed.
    Raises RuntimeError if an existing manifest differs or unbound evaluation artifacts exist.
    """
    already_exists = validate_eval_root_manifest_stdlib(
        eval_root, expected_identity, require_exists=False
    )
    if already_exists:
        return False
    eval_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(eval_root / "evaluation_manifest.json", expected_identity)
    return True
