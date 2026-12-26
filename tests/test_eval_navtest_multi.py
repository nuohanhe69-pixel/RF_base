"""Offline pure-stdlib unit & integration tests for resilient navtest streaming and
subprocess-isolated multi-checkpoint orchestration (`eval_navtest_orig.py`,
`eval_navtest_multi.py`, `navtest_stream_utils.py`).

Pure Python 3.9+ stdlib `unittest` (zero torch/lightning/numpy/pandas/requests
dependencies required) so this suite runs identically on macOS host Python and
inside Server A `conda_env`.
"""
from __future__ import annotations

import ast
import errno
import gzip
import hashlib
import importlib.util
import io
import json
import lzma
import multiprocessing
import os
import pickle
import py_compile
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from concurrent.futures import ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]
ORIG_RUN = REPO_ROOT / "orig_run"
RFWORLD_DIR = REPO_ROOT / "RFWorld"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orig_run import eval_navtest_multi as multi  # noqa: E402
from orig_run import navtest_pdm_worker as pdm_worker  # noqa: E402
from orig_run import navtest_stream_utils as utils  # noqa: E402


def _make_tgz_bytes(files: Dict[str, bytes]) -> bytes:
    """Create a gzip-compressed tar archive in memory with the given member paths."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, content in sorted(files.items()):
            info = tarfile.TarInfo(name=name)
            info.size = len(content)
            tf.addfile(info, io.BytesIO(content))
    return buf.getvalue()


class _MockRangeServer:
    """Thread-safe local HTTP server supporting HEAD, Range (206), redirects, and fault injection."""

    def __init__(self, routes: Dict[str, bytes]) -> None:
        self.routes: Dict[str, bytes] = dict(routes)
        self.redirects: Dict[str, List[str]] = {}
        self.fail_paths: Dict[str, int] = {}
        self.fail_after_get: Dict[str, Tuple[int, int]] = {}  # path -> (ok_count, http_status)
        self.lock = threading.Lock()
        self.requests_log: List[Tuple[str, str, Optional[str]]] = []
        self.get_counts: Dict[str, int] = {}
        self.head_counts: Dict[str, int] = {}
        self.redirect_index: Dict[str, int] = {}
        self.connection_count = 0

        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = 1.0

            def setup(self) -> None:
                super().setup()
                with parent.lock:
                    parent.connection_count += 1

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _handle_common(self, method: str) -> None:
                path = self.path.split("?", 1)[0]
                rng = self.headers.get("Range")
                if (self.headers.get("Connection") or "").lower() == "close":
                    self.close_connection = True
                with parent.lock:
                    parent.requests_log.append((method, path, rng))
                    if method == "HEAD":
                        parent.head_counts[path] = parent.head_counts.get(path, 0) + 1
                    elif method == "GET":
                        parent.get_counts[path] = parent.get_counts.get(path, 0) + 1
                    get_no = parent.get_counts.get(path, 0)

                    if path in parent.redirects:
                        targets = parent.redirects[path]
                        idx = parent.redirect_index.get(path, 0)
                        target = targets[min(idx, len(targets) - 1)]
                        parent.redirect_index[path] = idx + 1
                    else:
                        target = None

                    forced_status = parent.fail_paths.get(path)
                    after_rule = parent.fail_after_get.get(path)
                    payload = parent.routes.get(path)

                if target is not None:
                    self.send_response(302)
                    self.send_header("Location", target)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                if forced_status is not None:
                    body = f"Injected HTTP {forced_status}".encode("utf-8")
                    self.send_response(forced_status)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    if method != "HEAD":
                        self.wfile.write(body)
                    return

                if method == "GET" and after_rule is not None:
                    ok_limit, status = after_rule
                    if get_no > ok_limit:
                        body = f"Fault after {ok_limit} GETs".encode("utf-8")
                        self.send_response(status)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return

                if payload is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                total = len(payload)
                if method == "HEAD":
                    self.send_response(200)
                    self.send_header("Content-Length", str(total))
                    self.send_header("Accept-Ranges", "bytes")
                    self.end_headers()
                    return

                try:
                    if rng and rng.startswith("bytes="):
                        m = re.match(r"bytes=(\d+)-(\d*)", rng)
                        if not m:
                            self.send_response(416)
                            self.send_header("Content-Length", "0")
                            self.end_headers()
                            return
                        start = int(m.group(1))
                        end = int(m.group(2)) if m.group(2) else total - 1
                        end = min(end, total - 1)
                        chunk = payload[start : end + 1]
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                        self.send_header("Content-Length", str(len(chunk)))
                        self.end_headers()
                        self.wfile.write(chunk)
                        return

                    self.send_response(200)
                    self.send_header("Content-Length", str(total))
                    self.end_headers()
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True

            def do_HEAD(self) -> None:
                self._handle_common("HEAD")

            def do_GET(self) -> None:
                self._handle_common("GET")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


def _write_valid_log_outputs(
    eval_root: Path,
    log_name: str,
    tokens: List[str],
    candidate_counts: List[int],
    score_val: float,
    *,
    corrupt_nan: bool = False,
) -> None:
    for n in candidate_counts:
        sdir = eval_root / f"scores_{n}"
        sdir.mkdir(parents=True, exist_ok=True)
        lines = ["token,valid," + ",".join(utils.METRIC_COLS)]
        for i, tok in enumerate(tokens):
            vals = [f"{score_val:.6f}"] * len(utils.METRIC_COLS)
            if corrupt_nan and i == 0:
                vals[-1] = "nan"
            lines.append(f"{tok},True," + ",".join(vals))
        (sdir / f"{log_name}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    gdir = eval_root / "gate_stats"
    gdir.mkdir(parents=True, exist_ok=True)
    gate = {
        "log_name": log_name,
        "num_tokens": len(tokens),
        "sum_var_pop": [0.1 * len(tokens)] * 9,
        "sum_var_sample": [0.1 * len(tokens)] * 9,
        "sum_mean": [1.0 * len(tokens)] * 9,
        "sum_ratio_gt1": [0.5 * len(tokens)] * 9,
    }
    (gdir / f"{log_name}.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")


class TestDownloadSourcesAndWorkerCaps(unittest.TestCase):
    def test_source_url_templates_proxies_and_worker_caps(self):
        sources = utils.parse_download_sources("modelscope,hf-mirror,hf-proxy", proxy="http://127.0.0.1:7897")
        self.assertEqual([s.name for s in sources], ["modelscope", "hf-mirror", "hf-proxy"])

        ms, hm, hp = sources
        # ModelScope: resolve/master, NO proxy (trust_env=False), cap min(dl_workers, 4)
        self.assertEqual(
            ms.shard_url("camera", 0),
            "https://modelscope.cn/datasets/OpenDriveLab/OpenScene/resolve/master/"
            "openscene-v1.1/openscene_sensor_test_camera/openscene_sensor_test_camera_0.tgz",
        )
        self.assertEqual(
            ms.shard_url("lidar", 31),
            "https://modelscope.cn/datasets/OpenDriveLab/OpenScene/resolve/master/"
            "openscene-v1.1/openscene_sensor_test_lidar/openscene_sensor_test_lidar_31.tgz",
        )
        self.assertFalse(ms.use_proxy)
        self.assertIsNone(ms.proxy_url)
        self.assertFalse(ms.trust_env)
        self.assertEqual([ms.effective_workers(w) for w in (1, 2, 4, 8, 16)], [1, 2, 4, 4, 4])

        # hf-mirror: resolve/main, NO proxy (trust_env=False), min(max(dl_workers, 8), 16)
        self.assertEqual(
            hm.shard_url("camera", 5),
            "https://hf-mirror.com/datasets/OpenDriveLab/OpenScene/resolve/main/"
            "openscene-v1.1/openscene_sensor_test_camera/openscene_sensor_test_camera_5.tgz",
        )
        self.assertFalse(hm.use_proxy)
        self.assertIsNone(hm.proxy_url)
        self.assertFalse(hm.trust_env)
        self.assertEqual([hm.effective_workers(w) for w in (2, 4, 8, 12, 16, 32)], [8, 8, 8, 12, 16, 16])

        # hf-proxy: resolve/main, uses explicit --proxy, trust_env=False
        self.assertEqual(
            hp.shard_url("lidar", 3),
            "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/"
            "openscene-v1.1/openscene_sensor_test_lidar/openscene_sensor_test_lidar_3.tgz",
        )
        self.assertTrue(hp.use_proxy)
        self.assertEqual(hp.proxy_url, "http://127.0.0.1:7897")
        self.assertFalse(hp.trust_env)
        self.assertEqual([hp.effective_workers(w) for w in (4, 8, 16, 24)], [8, 8, 16, 16])

    def test_defaults_legacy_hf_endpoint_and_error_cases(self):
        default_srcs = utils.parse_download_sources()
        self.assertEqual([s.name for s in default_srcs], ["modelscope", "hf-mirror"])

        ep_srcs = utils.parse_download_sources(
            "modelscope,hf-mirror", hf_endpoint="https://custom-mirror.example/"
        )
        self.assertEqual(len(ep_srcs), 1)
        self.assertEqual(ep_srcs[0].name, "hf-endpoint")
        self.assertEqual(
            ep_srcs[0].shard_url("camera", 7),
            "https://custom-mirror.example/datasets/OpenDriveLab/OpenScene/resolve/main/"
            "openscene-v1.1/openscene_sensor_test_camera/openscene_sensor_test_camera_7.tgz",
        )

        with self.assertRaises(ValueError):
            utils.parse_download_sources("unknown-source")
        with self.assertRaises(ValueError):
            utils.parse_download_sources("")
        with self.assertRaises(ValueError):
            utils.parse_download_sources("hf-proxy", proxy="")


class TestStreamingResilienceAndMarkers(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _make_sample_cam_tgz(self) -> Tuple[bytes, Set[str]]:
        # Large enough (> 24 KiB compressed) to span multiple chunks when chunk_bytes=4096
        files = {
            f"./openscene-v1.1/sensor_blobs/test/logA/CAM_F0/f{i:03d}.jpg": os.urandom(1500)
            for i in range(18)
        }
        files["./openscene-v1.1/sensor_blobs/test/logA/CAM_B0/skip.jpg"] = b"skip-me" * 200
        files["./openscene-v1.1/sensor_blobs/test/logB/CAM_F0/b0.jpg"] = os.urandom(1500)
        req = {f"logA/CAM_F0/f{i:03d}.jpg" for i in range(18)}
        return _make_tgz_bytes(files), req

    def test_writer_err_surfaces_http_error_instead_of_tarfile_read_error(self):
        payload, req = self._make_sample_cam_tgz()
        self.assertGreater(len(payload), 12000)
        srv = _MockRangeServer({"/cam_0.tgz": payload})
        self.addCleanup(srv.close)
        # Chunk 0 succeeds (GET #1), subsequent chunks fail with HTTP 502!
        srv.fail_after_get["/cam_0.tgz"] = (1, 502)

        backends = [False]
        if utils._requests is not None:
            backends.append(True)

        for use_req in backends:
            with srv.lock:
                srv.get_counts.clear()
            out_dir = self.root / f"out_502_{use_req}"
            with self.assertRaises(RuntimeError) as ctx:
                utils.stream_tar_url(
                    f"{srv.base_url}/cam_0.tgz",
                    out_dir,
                    strip_components=3,
                    n_workers=2,
                    max_retries=1,
                    required_rel_paths=req,
                    use_requests=use_req,
                    inner_retries=2,
                    chunk_bytes=4096,
                    sleep_fn=lambda _: None,
                    log_fn=lambda _: None,
                )
            # Must NOT be masked by tarfile.ReadError("unexpected end of data")!
            self.assertNotIsInstance(ctx.exception, tarfile.ReadError)
            self.assertIn("502", str(ctx.exception))

    def test_reader_error_not_masked_by_broken_pipe(self):
        # 1. Large (>5 MiB) corrupt gzip stream filling the OS pipe buffer:
        #    MUST raise tarfile.ReadError 100% of iterations (never BrokenPipeError).
        garbage = b"NOT_A_VALID_GZIP_STREAM_01234567" * (180 * 1024)  # ~5.76 MiB
        # 2. Large (>4 MiB) valid gzipped tar whose first member has an unsafe `..` path:
        #    MUST raise ValueError("Unsafe tar member path") 100% of iterations (never BrokenPipeError).
        unsafe_tgz = _make_tgz_bytes(
            {
                "./openscene-v1.1/sensor_blobs/test/../evil.txt": b"boom",
                "./openscene-v1.1/sensor_blobs/test/logA/CAM_F0/big.bin": os.urandom(4 * 1024 * 1024),
            }
        )
        self.assertGreater(len(garbage), 5 * 1024 * 1024)
        self.assertGreater(len(unsafe_tgz), 4 * 1024 * 1024)

        srv = _MockRangeServer({"/corrupt_big.tgz": garbage, "/unsafe_big.tgz": unsafe_tgz})
        self.addCleanup(srv.close)

        for i in range(5):
            with self.assertRaises(tarfile.ReadError):
                utils.stream_tar_url(
                    f"{srv.base_url}/corrupt_big.tgz",
                    self.root / f"corrupt_out_{i}",
                    n_workers=4,
                    max_retries=1,
                    use_requests=False,
                    inner_retries=1,
                    chunk_bytes=262144,
                    sleep_fn=lambda _: None,
                    log_fn=lambda _: None,
                )

        for i in range(5):
            with self.assertRaisesRegex(ValueError, "Unsafe tar member path"):
                utils.stream_tar_url(
                    f"{srv.base_url}/unsafe_big.tgz",
                    self.root / f"unsafe_out_{i}",
                    n_workers=4,
                    max_retries=1,
                    use_requests=False,
                    inner_retries=1,
                    chunk_bytes=262144,
                    sleep_fn=lambda _: None,
                    log_fn=lambda _: None,
                )

    def test_trailing_bytes_after_tar_eof_drained_without_broken_pipe(self):
        # Tar stream with >2 MiB of trailing padding past the gzip member / tar zero blocks:
        # tarfile stops at the zero blocks, so stream_tar_url MUST drain rf to EOF.
        valid_tgz, req = self._make_sample_cam_tgz()
        padded = valid_tgz + (b"\x00" * (2 * 1024 * 1024 + 131072))
        srv = _MockRangeServer({"/padded.tgz": padded})
        self.addCleanup(srv.close)

        out_dir = self.root / "padded_out"
        stats = utils.stream_tar_url(
            f"{srv.base_url}/padded.tgz",
            out_dir,
            strip_components=3,
            n_workers=4,
            max_retries=1,
            required_rel_paths=req,
            use_requests=False,
            inner_retries=1,
            chunk_bytes=262144,
            sleep_fn=lambda _: None,
            log_fn=lambda _: None,
        )
        self.assertEqual(stats["kept_files"], len(req))
        for rel in req:
            self.assertTrue((out_dir / rel).is_file())

    def test_mid_file_extraction_failure_unlinks_partial_file(self):
        # Single large member (>1 MiB compressed): HTTP 502 hits mid-member during copyfileobj.
        # The underlying 502 error MUST surface AND no truncated partial file may remain at out_path.
        big_member = os.urandom(1200 * 1024)
        tgz = _make_tgz_bytes(
            {"./openscene-v1.1/sensor_blobs/test/logA/CAM_F0/big.jpg": big_member}
        )
        self.assertGreater(len(tgz), 1024 * 1024)
        srv = _MockRangeServer({"/mid_fail.tgz": tgz})
        self.addCleanup(srv.close)
        # Allow first 2 chunks (enough to start writing big.jpg) then fail with HTTP 502
        srv.fail_after_get["/mid_fail.tgz"] = (2, 502)

        out_dir = self.root / "partial_out"
        with self.assertRaises(RuntimeError) as ctx:
            utils.stream_tar_url(
                f"{srv.base_url}/mid_fail.tgz",
                out_dir,
                strip_components=3,
                n_workers=2,
                max_retries=1,
                required_rel_paths={"logA/CAM_F0/big.jpg"},
                use_requests=False,
                inner_retries=1,
                chunk_bytes=65536,
                sleep_fn=lambda _: None,
                log_fn=lambda _: None,
            )
        self.assertIn("502", str(ctx.exception))
        # Incomplete file MUST be unlinked so is_log_ready_on_disk never sees a truncated blob
        self.assertFalse((out_dir / "logA" / "CAM_F0" / "big.jpg").exists())

    def test_session_teardown_never_closes_in_use_session_concurrently(self):
        # Verify ref-counted session lifecycle: if a reader aborts while a worker holds a
        # requests.Session, teardown marks close_requested instead of calling close() concurrently,
        # and the worker closes its own session cleanly on exit.
        # Make chunk 0 > 1 MiB so wf's 1 MiB buffer flushes chunk 0 straight to tarfile.open
        # while worker 2 is still blocked on chunk 1 inside iter_content.
        payload = b"NOT_A_GZIP_01234" * (160 * 1024)  # 2.5 MiB
        worker_in_get = threading.Event()
        release_worker = threading.Event()
        state = {"in_use": 0, "concurrent_close": False, "closed_count": 0}
        state_lock = threading.Lock()

        class FakeResp:
            def __init__(
                self,
                status_code: int,
                headers: Dict[str, str],
                body: bytes,
                delay: bool = False,
                on_exit: Any = None,
            ):
                self.status_code = status_code
                self.ok = 200 <= status_code < 300
                self.headers = headers
                self.url = "http://fake.local/bad.tgz"
                self._body = body
                self._delay = delay
                self._on_exit = on_exit

            def __enter__(self):
                return self

            def __exit__(self, *args):
                if self._on_exit is not None:
                    self._on_exit()
                return False

            def raise_for_status(self):
                if self.status_code >= 400:
                    raise RuntimeError(f"HTTP {self.status_code}")

            def iter_content(self, chunk_size=262144):
                if self._delay:
                    worker_in_get.set()
                    release_worker.wait(timeout=3.0)
                yield self._body

        class FakeSession:
            def __init__(self):
                self.closed = False
                self.in_use = 0
                self.used_for_delayed = False
                self.closed_by_thread: Optional[int] = None

            def head(self, url, **kwargs):
                return FakeResp(200, {"Content-Length": str(len(payload))}, b"")

            def get(self, url, headers=None, **kwargs):
                rng = (headers or {}).get("Range", "bytes=0-0")
                m = re.match(r"bytes=(\d+)-(\d+)", rng)
                s, e = int(m.group(1)), int(m.group(2))
                delayed = s > 0
                with state_lock:
                    self.in_use += 1
                    if delayed:
                        self.used_for_delayed = True

                def _dec():
                    with state_lock:
                        self.in_use -= 1

                # Delay chunk 1 so chunk 0 triggers tarfile.ReadError while chunk 1 is still active
                return FakeResp(206, {}, payload[s : e + 1], delay=delayed, on_exit=_dec)

            def close(self):
                with state_lock:
                    if self.in_use > 0:
                        state["concurrent_close"] = True
                    if not self.closed:
                        self.closed = True
                        self.closed_by_thread = threading.get_ident()
                        state["closed_count"] += 1

        created: List[FakeSession] = []

        def make_fake_sess(**kwargs):
            s = FakeSession()
            created.append(s)
            return s

        try:
            with patch.object(utils, "_requests", object()), patch.object(
                utils, "_make_requests_session", side_effect=make_fake_sess
            ):
                with self.assertRaises(tarfile.ReadError):
                    utils.stream_tar_url(
                        "http://fake.local/bad.tgz",
                        self.root / "fake_sess_out",
                        n_workers=2,
                        max_retries=1,
                        use_requests=True,
                        inner_retries=1,
                        chunk_bytes=1280 * 1024,
                        read_timeout=0.05,
                        sleep_fn=lambda _: None,
                        log_fn=lambda _: None,
                    )

            delayed_sessions = [s for s in created if s.used_for_delayed]
            self.assertGreaterEqual(len(delayed_sessions), 1)
            # While delayed worker is still inside iter_content, main teardown must NOT have closed it
            self.assertFalse(state["concurrent_close"], "Session.close() was called concurrently while in use!")
            for ds in delayed_sessions:
                self.assertFalse(ds.closed, "Busy worker session was closed prematurely by main thread!")
        finally:
            release_worker.set()

        # Once released, the worker must immediately close its own session on exit
        deadline = __import__("time").monotonic() + 2.0
        while __import__("time").monotonic() < deadline:
            if all(s.closed for s in created):
                break
            __import__("time").sleep(0.01)

        self.assertFalse(state["concurrent_close"], "Session.close() was called concurrently while in use!")
        self.assertTrue(all(s.closed for s in created), "Not all sessions were cleanly closed!")
        main_tid = threading.get_ident()
        for ds in delayed_sessions:
            self.assertNotEqual(ds.closed_by_thread, main_tid)

    def test_shared_redirect_url_refresh_updates_sibling_workers(self):
        payload, req = self._make_sample_cam_tgz()
        srv = _MockRangeServer({"/cdn-v1/cam_0.tgz": payload, "/cdn-v2/cam_0.tgz": payload})
        self.addCleanup(srv.close)
        # First HEAD redirects to /cdn-v1; next HEAD refresh redirects to /cdn-v2
        srv.redirects["/resolve/cam_0.tgz"] = [
            f"{srv.base_url}/cdn-v1/cam_0.tgz",
            f"{srv.base_url}/cdn-v2/cam_0.tgz",
        ]
        # /cdn-v1 expires after 1 GET (returns 403 Forbidden)
        srv.fail_after_get["/cdn-v1/cam_0.tgz"] = (1, 403)

        out_dir = self.root / "refresh_out"
        stats = utils.stream_tar_url(
            f"{srv.base_url}/resolve/cam_0.tgz",
            out_dir,
            strip_components=3,
            n_workers=4,
            max_retries=1,
            required_rel_paths=req,
            use_requests=False,
            inner_retries=4,
            chunk_bytes=2048,
            refresh_cooldown_s=5.0,
            sleep_fn=lambda _: None,
            log_fn=lambda _: None,
        )
        self.assertTrue(stats["final_url"].endswith("/cdn-v2/cam_0.tgz"))
        self.assertEqual(stats["kept_files"], len(req))
        self.assertEqual(stats["seen_logs"], ["logA", "logB"])
        # Initial HEAD (1) + at most 1 shared refresh HEAD (no 4-worker HEAD storm!)
        self.assertEqual(srv.head_counts.get("/resolve/cam_0.tgz", 0), 2)
        for rel in req:
            self.assertTrue((out_dir / rel).is_file())
        self.assertFalse((out_dir / "logA/CAM_B0/skip.jpg").exists())
        self.assertFalse((out_dir / "logB/CAM_F0/b0.jpg").exists())

    def test_automatic_source_fallback_on_source1_failure(self):
        payload, req = self._make_sample_cam_tgz()
        srv = _MockRangeServer({"/src1/camera_0.tgz": payload, "/src2/camera_0.tgz": payload})
        self.addCleanup(srv.close)
        srv.fail_paths["/src1/camera_0.tgz"] = 502

        src1 = utils.SourceSpec(
            name="source1",
            url_template=f"{srv.base_url}/src1/{{kind}}_{{shard_idx}}.tgz",
            max_workers=4,
            cap_only=True,
        )
        src2 = utils.SourceSpec(
            name="source2",
            url_template=f"{srv.base_url}/src2/{{kind}}_{{shard_idx}}.tgz",
            min_workers=8,
            max_workers=16,
            cap_only=False,
        )
        out_dir = self.root / "fallback_out"
        res = utils.stream_shard_with_fallback(
            "camera",
            0,
            out_dir,
            [src1, src2],
            dl_workers=4,
            max_retries=2,
            required_rel_paths=req,
            use_requests=False,
            inner_retries=1,
            chunk_bytes=4096,
            sleep_fn=lambda _: None,
            log_fn=lambda _: None,
        )
        self.assertEqual(res["source"], "source2")
        self.assertEqual(res["effective_workers"], 8)
        self.assertEqual(res["kept_files"], len(req))
        # Source 1 was tried twice (max_retries=2), then Source 2 succeeded
        self.assertEqual(srv.head_counts.get("/src1/camera_0.tgz", 0), 2)
        self.assertGreaterEqual(srv.head_counts.get("/src2/camera_0.tgz", 0), 1)

    def test_camera_done_marker_lifecycle_and_invalidation(self):
        blobs = self.root / "blobs"
        f1 = blobs / "logA/CAM_F0/0.jpg"
        f1.parent.mkdir(parents=True)
        f1.write_bytes(b"jpg-bytes")

        marker = utils.write_shard_done_marker(
            blobs,
            "camera",
            0,
            source="modelscope",
            requested_logs={"logA", "logB"},
            seen_logs={"logA"},
            extracted_rel_paths=["logA/CAM_F0/0.jpg"],
            kept_bytes=9,
        )
        self.assertEqual(marker.name, ".cam_shard_0.done")
        self.assertTrue(marker.is_file())

        # Valid for exact requested_logs or a subset of requested_logs
        ok_all, _ = utils.is_shard_done_marker_valid(blobs, "camera", 0, {"logA", "logB"})
        ok_sub, _ = utils.is_shard_done_marker_valid(blobs, "camera", 0, {"logA"})
        self.assertTrue(ok_all)
        self.assertTrue(ok_sub)

        # Invalid if a new unrequested log is added
        ok_new, _ = utils.is_shard_done_marker_valid(blobs, "camera", 0, {"logA", "logC"})
        self.assertFalse(ok_new)

        # Invalid if an extracted file for a remaining log is missing on disk
        f1.unlink()
        ok_missing, _ = utils.is_shard_done_marker_valid(blobs, "camera", 0, {"logA"})
        self.assertFalse(ok_missing)

        utils.remove_shard_done_markers(blobs, 0)
        self.assertFalse(marker.exists())

    def test_requests_keep_alive_connection_pooling_when_available(self):
        if utils._requests is None:
            self.skipTest("requests not installed on host; urllib fallback tested above")
        payload, req = self._make_sample_cam_tgz()
        srv = _MockRangeServer({"/ka.tgz": payload})
        self.addCleanup(srv.close)

        out_dir = self.root / "ka_out"
        stats = utils.stream_tar_url(
            f"{srv.base_url}/ka.tgz",
            out_dir,
            strip_components=3,
            n_workers=2,
            max_retries=1,
            required_rel_paths=req,
            use_requests=True,
            inner_retries=2,
            chunk_bytes=2048,
            sleep_fn=lambda _: None,
            log_fn=lambda _: None,
        )
        self.assertEqual(stats["http_backend"], "requests-keepalive")
        self.assertEqual(stats["kept_files"], len(req))
        total_gets = srv.get_counts.get("/ka.tgz", 0)
        self.assertGreaterEqual(total_gets, 8)
        # Keep-alive pooling: 2 workers + 1 HEAD reuse <= 3 TCP connections for >= 8 chunks!
        self.assertLessEqual(srv.connection_count, 3)


class TestMultiOrchestratorGuardsAndValidation(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ckpt1 = self.root / "ep49.ckpt"
        self.ckpt2 = self.root / "step146300.ckpt"
        self.ckpt1.write_bytes(b"ckpt1")
        self.ckpt2.write_bytes(b"ckpt2")
        self.rfw_root = self.root / "rfworld_work"
        self.data_root = self.rfw_root / "dataset"
        self.repo_root = self.root / "RF_base" / "RFWorld"
        self.proj_root = self.root / "RF_base"
        self.forbidden = utils.compute_forbidden_write_roots(
            self.rfw_root, self.data_root, self.repo_root, self.proj_root
        )

    def test_distinct_eval_root_stage_dir_and_forbidden_guards(self):
        e1 = self.root / "out" / "eval_ep49"
        e2 = self.root / "out" / "eval_step146300"
        stage = self.root / "out" / "stage"

        t1 = multi.TargetSpec("ep49", self.ckpt1, e1)
        t2 = multi.TargetSpec("step146300", self.ckpt2, e2)
        validated, resolved_stage = multi.validate_targets_and_stage([t1, t2], stage, self.forbidden)
        self.assertEqual(len(validated), 2)
        self.assertEqual(resolved_stage, stage.resolve())

        # Duplicate eval_root rejected
        with self.assertRaisesRegex(ValueError, "distinct"):
            multi.validate_targets_and_stage(
                [t1, multi.TargetSpec("step146300", self.ckpt2, e1)], stage, self.forbidden
            )

        # Nested parent/child eval_root rejected
        with self.assertRaisesRegex(ValueError, "distinct"):
            multi.validate_targets_and_stage(
                [t1, multi.TargetSpec("step146300", self.ckpt2, e1 / "nested")], stage, self.forbidden
            )

        # stage_dir inside eval_root or containing eval_root rejected
        with self.assertRaisesRegex(ValueError, "stage_dir"):
            multi.validate_targets_and_stage([t1, t2], e1 / "stage", self.forbidden)
        with self.assertRaisesRegex(ValueError, "stage_dir"):
            multi.validate_targets_and_stage([t1, t2], self.root / "out", self.forbidden)

        # Duplicate label rejected
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            multi.validate_targets_and_stage(
                [t1, multi.TargetSpec("ep49", self.ckpt2, e2)], stage, self.forbidden
            )

        # Forbidden write roots rejected (exp, dataset, RFWorld, RF_base, ancestor of RF_base)
        for bad in (
            self.rfw_root / "exp" / "new_eval",
            self.data_root / "eval",
            self.repo_root / "eval",
            self.proj_root / "eval",
            self.root,  # ancestor of RF_base & rfworld_work
        ):
            with self.assertRaisesRegex(ValueError, "Refusing"):
                multi.validate_targets_and_stage(
                    [multi.TargetSpec("ep49", self.ckpt1, bad)], stage, self.forbidden
                )
            with self.assertRaisesRegex(ValueError, "Refusing"):
                multi.validate_targets_and_stage([t1], bad, self.forbidden)

    def test_stdlib_csv_and_gate_validators(self):
        e1 = self.root / "val_eval"
        _write_valid_log_outputs(e1, "logA", ["t1", "t2"], [1024], 0.85)
        self.assertTrue(utils.is_log_completed_stdlib(e1, "logA", ["t1", "t2"], [1024]))

        # NaN metric rejected
        _write_valid_log_outputs(e1, "logNan", ["t1", "t2"], [1024], 0.85, corrupt_nan=True)
        self.assertFalse(utils.is_log_completed_stdlib(e1, "logNan", ["t1", "t2"], [1024]))

        # valid=False rejected
        p = e1 / "scores_1024" / "logA.csv"
        p.write_text(p.read_text(encoding="utf-8").replace(",True,", ",False,", 1), encoding="utf-8")
        self.assertFalse(utils.is_log_completed_stdlib(e1, "logA", ["t1", "t2"], [1024]))

    def test_infer_env_prefix_prefers_explicit_python_bin_geo_dirs_over_conda_prefix(self):
        explicit_env = self.root / "target_conda_env"
        other_env = self.root / "unrelated_shell_conda_env"
        (explicit_env / "bin").mkdir(parents=True)
        (explicit_env / "share" / "proj").mkdir(parents=True)
        (other_env / "share" / "proj").mkdir(parents=True)
        py_bin = explicit_env / "bin" / "python"
        py_bin.write_text("#!/bin/sh\n", encoding="utf-8")

        with patch.dict(os.environ, {"CONDA_PREFIX": str(other_env)}):
            inferred = multi._infer_env_prefix(py_bin)
        self.assertEqual(inferred.resolve(), explicit_env.resolve())


class TestMultiOrchestratorEndToEnd(unittest.TestCase):
    """End-to-end tests running the REAL `eval_navtest_multi.py` orchestrator against
    a real local HTTP Range server, a fake pure-stdlib child eval script, and a fake
    `run_metric_caching.py` script.
    """

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

        self.work = self.root / "work"
        self.work.mkdir()
        self.fake_rfworld = self.work / "fake_RFWorld"
        self.fake_data = self.work / "fake_dataset"
        self.fake_data.mkdir(parents=True)
        self.ckpt1 = self.work / "ep49.ckpt"
        self.ckpt2 = self.work / "step146300.ckpt"
        self.ckpt1.write_bytes(b"checkpoint-ep49-bytes")
        self.ckpt2.write_bytes(b"checkpoint-step146300-bytes")

        self.log_to_tokens = {
            "logA": ["tok_a0", "tok_a1"],
            "logB": ["tok_b0", "tok_b1"],
            "logC": ["tok_c0", "tok_c1"],
        }
        self.log_to_req_files = {
            "logA": ["logA/CAM_F0/a.jpg", "logA/MergedPointCloud/a.pcd"],
            "logB": ["logB/CAM_F0/b.jpg", "logB/MergedPointCloud/b.pcd"],
            "logC": ["logC/CAM_F0/c.jpg", "logC/MergedPointCloud/c.pcd"],
        }

        # Build real .tgz archives for Shard 0 (logA, logB) and Shard 1 (logC)
        routes = {
            "/s1/camera_0.tgz": _make_tgz_bytes(
                {
                    "./openscene-v1.1/sensor_blobs/test/logA/CAM_F0/a.jpg": b"camA" * 512,
                    "./openscene-v1.1/sensor_blobs/test/logB/CAM_F0/b.jpg": b"camB" * 512,
                }
            ),
            "/s1/lidar_0.tgz": _make_tgz_bytes(
                {
                    "./openscene-v1.1/sensor_blobs/test/logA/MergedPointCloud/a.pcd": b"lidA" * 512,
                    "./openscene-v1.1/sensor_blobs/test/logB/MergedPointCloud/b.pcd": b"lidB" * 512,
                }
            ),
            "/s1/camera_1.tgz": _make_tgz_bytes(
                {
                    "./openscene-v1.1/sensor_blobs/test/logC/CAM_F0/c.jpg": b"camC" * 512,
                }
            ),
            "/s1/lidar_1.tgz": _make_tgz_bytes(
                {
                    "./openscene-v1.1/sensor_blobs/test/logC/MergedPointCloud/c.pcd": b"lidC" * 512,
                }
            ),
        }
        self.srv = _MockRangeServer(routes)
        self.addCleanup(self.srv.close)

        self.metric_calls_log = self.work / "metric_calls.jsonl"
        self.child_calls_log = self.work / "child_calls.jsonl"
        self.behavior_file = self.work / "fake_behavior.json"
        self.behavior_file.write_text(json.dumps({}), encoding="utf-8")

        # Fake run_metric_caching.py inside fake_RFWorld
        mc_script = self.fake_rfworld / "navsim/planning/script/run_metric_caching.py"
        mc_script.parent.mkdir(parents=True)
        mc_script.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "cache_path = None\n"
            "logs = None\n"
            "for a in args:\n"
            "    if a.startswith('cache.cache_path='):\n"
            "        cache_path = Path(a.split('=', 1)[1])\n"
            "    elif a.startswith('scene_filter.log_names='):\n"
            "        logs = a.split('=', 1)[1]\n"
            "cache_path.mkdir(parents=True, exist_ok=True)\n"
            "(cache_path / 'metric_cache.marker').write_text(logs or '', encoding='utf-8')\n"
            "log_file = Path(os.environ['TEST_METRIC_LOG'])\n"
            "with log_file.open('a', encoding='utf-8') as f:\n"
            "    f.write(json.dumps({'cache_path': str(cache_path), 'logs': logs, 'exp_root': os.environ.get('NAVSIM_EXP_ROOT')}) + '\\n')\n",
            encoding="utf-8",
        )

        # Fake pure-stdlib eval_navtest_orig.py implementing exact CLI contract
        self.fake_eval_script = self.work / "fake_eval_navtest_orig.py"
        manifest_spec = {
            "log_to_tokens": self.log_to_tokens,
            "log_to_req_files": self.log_to_req_files,
        }
        self.manifest_spec_file = self.work / "manifest_spec.json"
        self.manifest_spec_file.write_text(json.dumps(manifest_spec), encoding="utf-8")

        self.fake_eval_script.write_text(
            f"""#!/usr/bin/env python3
import argparse, hashlib, json, os, sys
from pathlib import Path

METRIC_COLS = {utils.METRIC_COLS!r}
SPEC = json.loads(Path({str(self.manifest_spec_file)!r}).read_text(encoding='utf-8'))
BEHAVIOR = json.loads(Path({str(self.behavior_file)!r}).read_text(encoding='utf-8'))
CHILD_LOG = Path({str(self.child_calls_log)!r})

p = argparse.ArgumentParser()
p.add_argument('--checkpoint', type=Path, required=True)
p.add_argument('--eval-root', type=Path, required=True)
p.add_argument('--candidate-counts', type=str, default='1024')
p.add_argument('--rfworld-repo', type=Path)
p.add_argument('--data-root', type=Path)
p.add_argument('--safety-script', type=Path)
p.add_argument('--external-blobs-dir', type=Path, default=None)
p.add_argument('--external-metric-cache-dir', type=Path, default=None)
p.add_argument('--only-logs', type=str, default=None)
p.add_argument('--skip-finalize', action='store_true')
p.add_argument('--finalize-only', action='store_true')
p.add_argument('--check-only', action='store_true')
p.add_argument('--dump-manifest', type=Path, default=None)
p.add_argument('--max-logs', type=int, default=None)
p.add_argument('--pdm-workers', type=int, default=4)
p.add_argument('--cache-workers', type=int, default=4)
p.add_argument('--shard-idx', type=int, default=None)
args = p.parse_args()

with CHILD_LOG.open('a', encoding='utf-8') as f:
    f.write(json.dumps({{
        'checkpoint': args.checkpoint.name,
        'eval_root': str(args.eval_root),
        'check_only': args.check_only,
        'finalize_only': args.finalize_only,
        'only_logs': args.only_logs,
        'skip_finalize': args.skip_finalize,
        'external_blobs_dir': str(args.external_blobs_dir) if args.external_blobs_dir else None,
        'external_metric_cache_dir': str(args.external_metric_cache_dir) if args.external_metric_cache_dir else None,
        'shard_idx': args.shard_idx,
        'max_logs': args.max_logs,
    }}) + '\\n')

cands = [int(x) for x in args.candidate_counts.split(',') if x.strip()]
ckpt_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
identity = {{
    'schema': 1,
    'checkpoint_sha256': ckpt_sha,
    'anchor_sha256': 'fake-anchor-sha',
    'candidate_counts': cands,
    'rfworld_tree_sha256': 'fake-tree-sha',
    'scoring_config_sha256': 'fake-scoring-sha',
    'navtest_manifest_sha256': 'fake-manifest-sha',
    'max_logs': args.max_logs,
}}

if args.check_only:
    if args.dump_manifest is not None:
        args.dump_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.dump_manifest.write_text(json.dumps({{
            'schema': 1,
            'identity': identity,
            'rfworld_tree_sha256': 'fake-tree-sha',
            'candidate_counts': cands,
            'max_logs': args.max_logs,
            'log_to_tokens': SPEC['log_to_tokens'],
            'log_to_req_files': SPEC['log_to_req_files'],
        }}), encoding='utf-8')
    sys.exit(0)

if args.finalize_only:
    assert (args.eval_root / 'evaluation_manifest.json').is_file()
    score_val = 91.0 if 'ep49' in args.checkpoint.name else 88.5
    completed = sorted(p.stem for p in (args.eval_root / f'scores_{{cands[0]}}').glob('*.csv'))
    toks = sum(len(SPEC['log_to_tokens'][l]) for l in completed)
    summary = {{
        'checkpoint': str(args.checkpoint),
        'completed_logs': len(completed),
        'completed_tokens': toks,
        'metrics_pct': {{str(n): {{c: score_val for c in METRIC_COLS}} for n in cands}},
    }}
    fname = 'dryrun_summary.json' if args.max_logs is not None else 'final_summary.json'
    (args.eval_root / fname).write_text(json.dumps(summary, indent=2), encoding='utf-8')
    sys.exit(0)

# Staged scoring invocation
assert args.external_blobs_dir and args.external_blobs_dir.is_dir()
assert args.external_metric_cache_dir and args.external_metric_cache_dir.is_dir()
assert args.skip_finalize

if BEHAVIOR.get('fail_ckpt') == args.checkpoint.name:
    sys.exit(17)

args.eval_root.mkdir(parents=True, exist_ok=True)
mpath = args.eval_root / 'evaluation_manifest.json'
if not mpath.is_file():
    mpath.write_text(json.dumps(identity, indent=2), encoding='utf-8')

only_logs = [x for x in (args.only_logs or '').split(',') if x]
score_val = 0.91 if 'ep49' in args.checkpoint.name else 0.885
corrupt_nan = (BEHAVIOR.get('nan_ckpt') == args.checkpoint.name)
skip_write = (BEHAVIOR.get('skip_write_ckpt') == args.checkpoint.name)

for log_name in only_logs:
    for rel in SPEC['log_to_req_files'][log_name]:
        assert (args.external_blobs_dir / rel).is_file(), f'Missing staged blob {{rel}}'
    if skip_write:
        continue
    tokens = SPEC['log_to_tokens'][log_name]
    for n in cands:
        sdir = args.eval_root / f'scores_{{n}}'
        sdir.mkdir(parents=True, exist_ok=True)
        lines = ['token,valid,' + ','.join(METRIC_COLS)]
        for i, tok in enumerate(tokens):
            vals = [f'{{score_val:.6f}}'] * len(METRIC_COLS)
            if corrupt_nan and i == 0:
                vals[-1] = 'nan'
            lines.append(f'{{tok}},True,' + ','.join(vals))
        (sdir / f'{{log_name}}.csv').write_text('\\n'.join(lines) + '\\n', encoding='utf-8')
    gdir = args.eval_root / 'gate_stats'
    gdir.mkdir(parents=True, exist_ok=True)
    gate = {{
        'log_name': log_name,
        'num_tokens': len(tokens),
        'sum_var_pop': [0.1] * 9,
        'sum_var_sample': [0.1] * 9,
        'sum_mean': [1.0] * 9,
        'sum_ratio_gt1': [0.5] * 9,
    }}
    (gdir / f'{{log_name}}.json').write_text(json.dumps(gate, indent=2), encoding='utf-8')
""",
            encoding="utf-8",
        )

        self.source = utils.SourceSpec(
            name="local-test",
            url_template=f"{self.srv.base_url}/s1/{{kind}}_{{shard_idx}}.tgz",
            max_workers=2,
            cap_only=True,
        )

    def _identity_for(self, ckpt: Path, cands: List[int], max_logs: Optional[int] = None) -> Dict[str, Any]:
        return {
            "schema": 1,
            "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
            "anchor_sha256": "fake-anchor-sha",
            "candidate_counts": cands,
            "rfworld_tree_sha256": "fake-tree-sha",
            "scoring_config_sha256": "fake-scoring-sha",
            "navtest_manifest_sha256": "fake-manifest-sha",
            "max_logs": max_logs,
        }

    def _run_multi(self, eval1: Path, eval2: Path, stage: Path, extra_args: Optional[List[str]] = None) -> Dict[str, Any]:
        argv = [
            "--target", f"ep49::{self.ckpt1}::{eval1}",
            "--target", f"step146300::{self.ckpt2}::{eval2}",
            "--stage-dir", str(stage),
            "--candidate-counts", "1024",
            "--start-shard", "0",
            "--end-shard", "1",
            "--dl-workers", "2",
            "--dl-retries", "1",
            "--metric-workers", "2",
            "--score-workers", "2",
            "--rfworld-repo", str(self.fake_rfworld),
            "--data-root", str(self.fake_data),
            "--safety-script", str(self.work / "no_safety.sh"),
            "--eval-script", str(self.fake_eval_script),
        ]
        if extra_args:
            argv.extend(extra_args)

        with patch.dict(os.environ, {"TEST_METRIC_LOG": str(self.metric_calls_log)}):
            return multi.run_multi_eval(
                argv,
                sources_override=[self.source],
                stream_kwargs={
                    "use_requests": False,
                    "inner_retries": 1,
                    "chunk_bytes": 1024,
                    "sleep_fn": lambda _: None,
                },
                log_fn=lambda _: None,
            )

    def test_union_resume_single_download_and_shard_skip(self):
        eval1 = self.work / "eval_ep49"
        eval2 = self.work / "eval_step146300"
        stage = self.work / "stage_union"

        # Pre-populate DIFFERENT completed log sets across the 2 targets:
        #   ep49 already completed logA; step146300 already completed logB.
        eval1.mkdir()
        eval2.mkdir()
        (eval1 / "evaluation_manifest.json").write_text(
            json.dumps(self._identity_for(self.ckpt1, [1024])), encoding="utf-8"
        )
        (eval2 / "evaluation_manifest.json").write_text(
            json.dumps(self._identity_for(self.ckpt2, [1024])), encoding="utf-8"
        )
        _write_valid_log_outputs(eval1, "logA", self.log_to_tokens["logA"], [1024], 0.91)
        _write_valid_log_outputs(eval2, "logB", self.log_to_tokens["logB"], [1024], 0.885)

        summary = self._run_multi(eval1, eval2, stage)
        self.assertEqual(summary["mode"], "full")
        self.assertTrue((eval1 / "final_summary.json").is_file())
        self.assertTrue((eval2 / "final_summary.json").is_file())
        self.assertTrue((stage / "multi_summary.json").is_file())

        # Every shard camera & lidar was HEAD'd exactly ONCE (single-pass!)
        for path in ("/s1/camera_0.tgz", "/s1/lidar_0.tgz", "/s1/camera_1.tgz", "/s1/lidar_1.tgz"):
            self.assertEqual(self.srv.head_counts.get(path, 0), 1, msg=f"Expected 1 HEAD for {path}")

        # Shared metric cache built ONCE per shard (2 total), with NAVSIM_EXP_ROOT=stage_dir
        metric_calls = [
            json.loads(line) for line in self.metric_calls_log.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(metric_calls), 2)
        self.assertEqual(metric_calls[0]["logs"], "[logA,logB]")
        self.assertEqual(metric_calls[1]["logs"], "[logC]")
        self.assertEqual(Path(metric_calls[0]["exp_root"]).resolve(), stage.resolve())

        # Verify isolated subprocess calls:
        #   Shard 0: ep49 gets ONLY logB, step146300 gets ONLY logA!
        #   Shard 1: both get logC!
        child_calls = [
            json.loads(line) for line in self.child_calls_log.read_text(encoding="utf-8").splitlines()
        ]
        staged_calls = [c for c in child_calls if not c["check_only"] and not c["finalize_only"]]
        self.assertEqual(
            [(c["shard_idx"], c["checkpoint"], c["only_logs"]) for c in staged_calls],
            [
                (0, "ep49.ckpt", "logB"),
                (0, "step146300.ckpt", "logA"),
                (1, "ep49.ckpt", "logC"),
                (1, "step146300.ckpt", "logC"),
            ],
        )

        # Staged blobs & metric_cache_batch cleaned up after barrier passed
        self.assertFalse((stage / "blobs").exists())
        self.assertFalse((stage / "metric_cache_batch").exists())

        # Now delete logC from step146300 only and re-run -> Shard 0 MUST be skipped via shard_state.json (0 HTTP calls to Shard 0!)
        (eval2 / "scores_1024" / "logC.csv").unlink()
        with self.srv.lock:
            self.srv.head_counts.clear()
            self.srv.get_counts.clear()
        self.child_calls_log.write_text("", encoding="utf-8")

        self._run_multi(eval1, eval2, stage)
        self.assertEqual(self.srv.head_counts.get("/s1/camera_0.tgz", 0), 0)
        self.assertEqual(self.srv.head_counts.get("/s1/lidar_0.tgz", 0), 0)
        self.assertEqual(self.srv.head_counts.get("/s1/camera_1.tgz", 0), 1)
        self.assertEqual(self.srv.head_counts.get("/s1/lidar_1.tgz", 0), 1)

        resume_calls = [
            json.loads(line) for line in self.child_calls_log.read_text(encoding="utf-8").splitlines()
        ]
        resume_staged = [c for c in resume_calls if not c["check_only"] and not c["finalize_only"]]
        self.assertEqual(
            [(c["shard_idx"], c["checkpoint"], c["only_logs"]) for c in resume_staged],
            [(1, "step146300.ckpt", "logC")],
        )

    def test_camera_done_marker_skips_camera_on_lidar_retry(self):
        eval1 = self.work / "eval_cam_retry_1"
        eval2 = self.work / "eval_cam_retry_2"
        stage = self.work / "stage_cam_retry"

        # Inject 502 on lidar_0 so camera_0 succeeds and writes .cam_shard_0.done, then lidar_0 fails
        self.srv.fail_paths["/s1/lidar_0.tgz"] = 502
        with self.assertRaisesRegex(RuntimeError, "502"):
            self._run_multi(eval1, eval2, stage, extra_args=["--end-shard", "0"])

        cam_marker = stage / "blobs" / ".cam_shard_0.done"
        self.assertTrue(cam_marker.is_file())
        self.assertEqual(self.srv.head_counts.get("/s1/camera_0.tgz", 0), 1)

        # Fix lidar_0, reset HTTP counters, retry -> camera_0 MUST be skipped (0 HEAD/GET)!
        self.srv.fail_paths.pop("/s1/lidar_0.tgz")
        with self.srv.lock:
            self.srv.head_counts.clear()
            self.srv.get_counts.clear()

        self._run_multi(eval1, eval2, stage, extra_args=["--end-shard", "0"])
        self.assertEqual(self.srv.head_counts.get("/s1/camera_0.tgz", 0), 0)
        self.assertEqual(self.srv.get_counts.get("/s1/camera_0.tgz", 0), 0)
        self.assertEqual(self.srv.head_counts.get("/s1/lidar_0.tgz", 0), 1)
        self.assertFalse(cam_marker.exists())

    def test_barrier_cleanup_preserves_stage_on_target2_crash_and_nan_csv(self):
        eval1 = self.work / "eval_barrier_1"
        eval2 = self.work / "eval_barrier_2"
        stage = self.work / "stage_barrier"

        # Case A: Target 2 crashes mid-shard -> blobs, metric_cache_batch, and markers MUST remain!
        self.behavior_file.write_text(json.dumps({"fail_ckpt": "step146300.ckpt"}), encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "step146300"):
            self._run_multi(eval1, eval2, stage, extra_args=["--end-shard", "0"])

        self.assertTrue((stage / "blobs" / "logA" / "CAM_F0" / "a.jpg").is_file())
        self.assertTrue((stage / "blobs" / "logB" / "MergedPointCloud" / "b.pcd").is_file())
        self.assertTrue((stage / "metric_cache_batch").is_dir())
        self.assertTrue((stage / "blobs" / ".cam_shard_0.done").is_file())
        self.assertTrue((stage / "blobs" / ".lidar_shard_0.done").is_file())
        # Target 1 succeeded and committed its outputs cleanly
        self.assertTrue(utils.is_log_completed_stdlib(eval1, "logA", self.log_to_tokens["logA"], [1024]))

        # Case B: Target 2 exits 0 but writes a NaN CSV -> barrier MUST fail and preserve stage!
        self.behavior_file.write_text(json.dumps({"nan_ckpt": "step146300.ckpt"}), encoding="utf-8")
        with self.srv.lock:
            self.srv.head_counts.clear()
            self.srv.get_counts.clear()
        with self.assertRaisesRegex(RuntimeError, "Barrier verification failed"):
            self._run_multi(eval1, eval2, stage, extra_args=["--end-shard", "0"])
        # Because both markers were valid, 0 re-downloads happened on retry!
        self.assertEqual(self.srv.head_counts.get("/s1/camera_0.tgz", 0), 0)
        self.assertEqual(self.srv.head_counts.get("/s1/lidar_0.tgz", 0), 0)
        self.assertTrue((stage / "blobs" / "logA" / "CAM_F0" / "a.jpg").is_file())
        self.assertTrue((stage / "metric_cache_batch").is_dir())

        # Case C: Fix Target 2 -> skips download & Target 1, scores only Target 2, barrier cleans up!
        self.behavior_file.write_text(json.dumps({}), encoding="utf-8")
        self.child_calls_log.write_text("", encoding="utf-8")
        self._run_multi(eval1, eval2, stage, extra_args=["--end-shard", "0"])

        self.assertEqual(self.srv.head_counts.get("/s1/camera_0.tgz", 0), 0)
        self.assertEqual(self.srv.head_counts.get("/s1/lidar_0.tgz", 0), 0)
        retry_calls = [
            json.loads(line) for line in self.child_calls_log.read_text(encoding="utf-8").splitlines()
        ]
        staged_retry = [c for c in retry_calls if not c["check_only"] and not c["finalize_only"]]
        self.assertEqual(
            [(c["checkpoint"], c["only_logs"]) for c in staged_retry],
            [("step146300.ckpt", "logA,logB")],
        )
        self.assertFalse((stage / "blobs").exists())
        self.assertFalse((stage / "metric_cache_batch").exists())

    def test_keep_stage_and_max_logs_dryrun(self):
        eval1 = self.work / "eval_keep_1"
        eval2 = self.work / "eval_keep_2"
        stage = self.work / "stage_keep"

        summary = self._run_multi(
            eval1, eval2, stage, extra_args=["--end-shard", "0", "--max-logs", "1", "--keep-stage"]
        )
        self.assertEqual(summary["mode"], "dryrun")
        self.assertTrue((eval1 / "dryrun_summary.json").is_file())
        self.assertTrue((eval2 / "dryrun_summary.json").is_file())
        self.assertFalse((eval1 / "final_summary.json").exists())
        self.assertFalse((eval2 / "final_summary.json").exists())
        # --keep-stage preserves blobs and metric_cache_batch for Gate B4 cross-checking
        self.assertTrue((stage / "blobs" / "logA" / "CAM_F0" / "a.jpg").is_file())
        self.assertTrue((stage / "metric_cache_batch").is_dir())

    def test_step0_binds_eval_root_manifest_before_shard0_download_and_matches_orig(self):
        # 1. --check-only MUST NOT bind or create <eval_root>/evaluation_manifest.json
        eval_chk1 = self.work / "eval_chk_only_1"
        eval_chk2 = self.work / "eval_chk_only_2"
        stage_chk = self.work / "stage_chk_only"
        res_chk = self._run_multi(eval_chk1, eval_chk2, stage_chk, extra_args=["--check-only"])
        self.assertEqual(res_chk["mode"], "check_only")
        self.assertFalse((eval_chk1 / "evaluation_manifest.json").exists())
        self.assertFalse((eval_chk2 / "evaluation_manifest.json").exists())

        # 2. Normal run: even if Shard 0 download fails immediately, Step 0 MUST have already
        #    bound <eval_root>/evaluation_manifest.json for EVERY target before any shard download!
        eval1 = self.work / "eval_step0_bind_1"
        eval2 = self.work / "eval_step0_bind_2"
        stage = self.work / "stage_step0_bind"
        self.srv.fail_paths["/s1/camera_0.tgz"] = 502
        self.child_calls_log.write_text("", encoding="utf-8")
        try:
            with self.assertRaisesRegex(RuntimeError, "502"):
                self._run_multi(eval1, eval2, stage, extra_args=["--end-shard", "0"])
        finally:
            self.srv.fail_paths.pop("/s1/camera_0.tgz", None)

        # Confirm NO Shard 0 child eval ran yet, yet manifests are ALREADY bound on disk!
        calls = [
            json.loads(line) for line in self.child_calls_log.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual([c for c in calls if not c["check_only"] and not c["finalize_only"]], [])

        exp_id1 = self._identity_for(self.ckpt1, [1024])
        exp_id2 = self._identity_for(self.ckpt2, [1024])
        m1_path = eval1 / "evaluation_manifest.json"
        m2_path = eval2 / "evaluation_manifest.json"
        self.assertTrue(m1_path.is_file())
        self.assertTrue(m2_path.is_file())
        self.assertEqual(json.loads(m1_path.read_text(encoding="utf-8")), exp_id1)
        self.assertEqual(json.loads(m2_path.read_text(encoding="utf-8")), exp_id2)

        # 3. Verify exact byte & schema parity with eval_navtest_orig.bind_eval_root() and that
        #    eval_navtest_orig.bind_eval_root() accepts the pre-bound manifest with zero mismatch!
        mod = _import_eval_navtest_orig_with_stubs()
        orig_ref_dir = self.work / "orig_bind_ref"
        mod.bind_eval_root(orig_ref_dir, exp_id1)
        self.assertEqual(
            m1_path.read_bytes(),
            (orig_ref_dir / "evaluation_manifest.json").read_bytes(),
        )
        # Must accept pre-bound full-run manifest in both check_only and normal bind calls
        mod.bind_eval_root(eval1, exp_id1, check_only=True)
        mod.bind_eval_root(eval1, exp_id1, check_only=False)

        # Must also accept pre-bound --max-logs manifest when Shard 0 child runs
        eval_dry = self.work / "eval_step0_dry"
        dry_id = self._identity_for(self.ckpt1, [1024], max_logs=1)
        utils.bind_eval_root_manifest_stdlib(eval_dry, dry_id)
        mod.bind_eval_root(eval_dry, dry_id, check_only=True, allow_existing_max_logs=True)
        mod.bind_eval_root(eval_dry, dry_id, check_only=False, allow_existing_max_logs=True)

        # 4. Transactional mismatch & unbound-results refusal in bind_eval_root_manifests
        eval_fresh = self.work / "eval_tx_fresh"
        eval_mismatch = self.work / "eval_tx_mismatch"
        eval_mismatch.mkdir()
        (eval_mismatch / "evaluation_manifest.json").write_text(
            json.dumps({**exp_id2, "checkpoint_sha256": "wrong-sha"}, indent=2) + "\n",
            encoding="utf-8",
        )
        t_fresh = multi.TargetSpec("ep49", self.ckpt1, eval_fresh)
        t_bad = multi.TargetSpec("step146300", self.ckpt2, eval_mismatch)
        with self.assertRaisesRegex(RuntimeError, "checkpoint_sha256"):
            multi.bind_eval_root_manifests(
                [t_fresh, t_bad], {"ep49": exp_id1, "step146300": exp_id2}, log_fn=lambda _: None
            )
        # Because validation runs across all targets before writing, eval_fresh must remain untouched
        self.assertFalse((eval_fresh / "evaluation_manifest.json").exists())

        eval_unbound = self.work / "eval_tx_unbound"
        (eval_unbound / "scores_1024").mkdir(parents=True)
        (eval_unbound / "scores_1024" / "logA.csv").write_text("stale\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "Unbound"):
            multi.bind_eval_root_manifests(
                [multi.TargetSpec("ep49", self.ckpt1, eval_unbound)],
                {"ep49": exp_id1},
                log_fn=lambda _: None,
            )
        self.assertFalse((eval_unbound / "evaluation_manifest.json").exists())


def _import_eval_navtest_orig_with_stubs():
    stub_names = [
        "navsim",
        "navsim.agents",
        "navsim.agents.RFWorld",
        "navsim.agents.RFWorld.configs",
        "navsim.agents.RFWorld.configs.default",
        "navsim.agents.RFWorld.RFWorld_agent",
        "navsim.common",
        "navsim.common.dataclasses",
        "navsim.common.dataloader",
        "navsim.evaluate",
        "navsim.evaluate.pdm_score",
        "navsim.planning",
        "navsim.planning.metric_caching",
        "navsim.planning.metric_caching.metric_cache",
        "nuplan",
        "nuplan.planning",
        "nuplan.planning.simulation",
        "nuplan.planning.simulation.trajectory",
        "nuplan.planning.simulation.trajectory.trajectory_sampling",
        "hydra",
        "hydra.utils",
        "omegaconf",
        "numpy",
        "pandas",
        "torch",
        "torch.nn",
        "torch.nn.functional",
    ]
    missing_stubs = {name: MagicMock() for name in stub_names if name not in sys.modules}
    if "navsim" in missing_stubs:
        missing_stubs["navsim"].__file__ = str(RFWORLD_DIR / "navsim" / "__init__.py")
    with patch.dict(sys.modules, missing_stubs), patch.dict(os.environ), patch.object(
        sys, "path", sys.path.copy()
    ):
        import importlib
        if "orig_run.eval_navtest_orig" in sys.modules:
            mod = sys.modules["orig_run.eval_navtest_orig"]
        else:
            mod = importlib.import_module("orig_run.eval_navtest_orig")
        if not hasattr(mod.navsim, "__file__"):
            mod.navsim.__file__ = str(RFWORLD_DIR / "navsim" / "__init__.py")
        return mod


class TestSpawnSafePdmWorker(unittest.TestCase):
    def test_navtest_pdm_worker_no_top_level_torch_and_runs_in_spawn_pool(self):
        # 1. Fresh Python subprocess import check (both package & script modes):
        #    importing navtest_pdm_worker MUST NOT import torch
        for py_path, imp_stmt in (
            (str(REPO_ROOT), "import orig_run.navtest_pdm_worker as w"),
            (str(ORIG_RUN), "import navtest_pdm_worker as w"),
        ):
            env = os.environ.copy()
            env["PYTHONPATH"] = py_path
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    (
                        "import sys; "
                        f"{imp_stmt}; "
                        "assert 'torch' not in sys.modules, 'torch imported at top level!'; "
                        "assert 'torch.cuda' not in sys.modules; "
                        "assert callable(w.init_pdm_worker) and callable(w.score_token_task)"
                    ),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"{imp_stmt} failed:\nstdout={proc.stdout}\nstderr={proc.stderr}")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT)

        # 2. Static source check: navtest_pdm_worker.py never directly imports torch or calls CUDA
        worker_src = (ORIG_RUN / "navtest_pdm_worker.py").read_text(encoding="utf-8")
        worker_tree = ast.parse(worker_src)
        for node in ast.walk(worker_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name.split(".")[0], "torch")
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotEqual(node.module.split(".")[0], "torch")
        self.assertNotIn("torch.cuda", worker_src)

        # 3. Verify eval_navtest_orig.py __mp_main__ guard prevents spawned children from importing torch
        mp_main_proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    "import runpy, sys; "
                    f"runpy.run_path({str(ORIG_RUN / 'eval_navtest_orig.py')!r}, run_name='__mp_main__'); "
                    "assert 'torch' not in sys.modules, 'torch imported in __mp_main__!'; "
                    "assert 'pandas' not in sys.modules, 'pandas imported in __mp_main__!'; "
                    "assert 'navsim' not in sys.modules, 'navsim imported in __mp_main__!'"
                ),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            mp_main_proc.returncode,
            0,
            msg=f"__mp_main__ check failed:\nstdout={mp_main_proc.stdout}\nstderr={mp_main_proc.stderr}",
        )

        # 4. Real ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn")) end-to-end test!
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_repo = td_p / "fake_rfworld"
            (fake_repo / "navsim" / "common").mkdir(parents=True)
            (fake_repo / "navsim" / "evaluate").mkdir(parents=True)
            (fake_repo / "navsim" / "__init__.py").write_text("", encoding="utf-8")
            (fake_repo / "navsim" / "common" / "__init__.py").write_text("", encoding="utf-8")
            (fake_repo / "navsim" / "evaluate" / "__init__.py").write_text("", encoding="utf-8")

            # Fake simulator/scorer inside fake_repo (works with BOTH real Hydra/OmegaConf on
            # Server A and pure-stdlib shims on macOS host Python without ML packages).
            (fake_repo / "navsim" / "fake_pdm.py").write_text(
                "class FakeSim:\n"
                "    def __init__(self, proposal_sampling):\n"
                "        self.proposal_sampling = proposal_sampling\n"
                "class FakeScorer:\n"
                "    def __init__(self, proposal_sampling):\n"
                "        self.proposal_sampling = proposal_sampling\n",
                encoding="utf-8",
            )
            (fake_repo / "navsim" / "common" / "dataclasses.py").write_text(
                "from dataclasses import dataclass\n"
                "@dataclass\n"
                "class Trajectory:\n"
                "    poses: object\n"
                "@dataclass\n"
                "class PDMResults:\n"
                "    no_at_fault_collisions: float\n"
                "    drivable_area_compliance: float\n"
                "    driving_direction_compliance: float\n"
                "    ego_progress: float\n"
                "    time_to_collision_within_bound: float\n"
                "    comfort: float\n"
                "    score: float\n"
                "    worker_pid: int\n"
                "    omp: str\n"
                "    openblas: str\n"
                "    mkl: str\n"
                "    cuda_vis: str\n"
                "    torch_loaded: bool\n"
                "    sys_path0: str\n"
                "    call_count: int\n",
                encoding="utf-8",
            )
            (fake_repo / "navsim" / "evaluate" / "pdm_score.py").write_text(
                "import os, sys\n"
                "from navsim.common.dataclasses import PDMResults\n"
                "_CALLS = 0\n"
                "def pdm_score(metric_cache, model_trajectory, future_sampling, simulator, scorer):\n"
                "    global _CALLS\n"
                "    _CALLS += 1\n"
                "    base = float(metric_cache['base']) + float(model_trajectory.poses[0][0])\n"
                "    return PDMResults(\n"
                "        no_at_fault_collisions=1.0,\n"
                "        drivable_area_compliance=1.0,\n"
                "        driving_direction_compliance=1.0,\n"
                "        ego_progress=base,\n"
                "        time_to_collision_within_bound=1.0,\n"
                "        comfort=1.0,\n"
                "        score=base,\n"
                "        worker_pid=os.getpid(),\n"
                "        omp=os.environ.get('OMP_NUM_THREADS', ''),\n"
                "        openblas=os.environ.get('OPENBLAS_NUM_THREADS', ''),\n"
                "        mkl=os.environ.get('MKL_NUM_THREADS', ''),\n"
                "        cuda_vis=os.environ.get('CUDA_VISIBLE_DEVICES', 'UNSET'),\n"
                "        torch_loaded=('torch' in sys.modules),\n"
                "        sys_path0=sys.path[0],\n"
                "        call_count=_CALLS,\n"
                "    )\n",
                encoding="utf-8",
            )

            # Provide tiny pure-stdlib shims ONLY when numpy/omegaconf/hydra are absent (macOS host)
            if importlib.util.find_spec("numpy") is None:
                (fake_repo / "numpy.py").write_text(
                    "def array_equal(a, b):\n"
                    "    return a == b\n",
                    encoding="utf-8",
                )
            if importlib.util.find_spec("omegaconf") is None:
                (fake_repo / "omegaconf.py").write_text(
                    "from types import SimpleNamespace\n"
                    "class OmegaConf:\n"
                    "    @staticmethod\n"
                    "    def load(path):\n"
                    "        return SimpleNamespace(\n"
                    "            simulator={'_target_': 'navsim.fake_pdm.FakeSim', 'proposal_sampling': {'step': 0.1}},\n"
                    "            scorer={'_target_': 'navsim.fake_pdm.FakeScorer', 'proposal_sampling': {'step': 0.1}},\n"
                    "        )\n"
                    "    @staticmethod\n"
                    "    def resolve(cfg):\n"
                    "        return cfg\n",
                    encoding="utf-8",
                )
            if importlib.util.find_spec("hydra") is None:
                (fake_repo / "hydra").mkdir(parents=True)
                (fake_repo / "hydra" / "__init__.py").write_text("", encoding="utf-8")
                (fake_repo / "hydra" / "utils.py").write_text(
                    "import importlib\n"
                    "def instantiate(cfg):\n"
                    "    target = cfg['_target_']\n"
                    "    mod_name, cls_name = target.rsplit('.', 1)\n"
                    "    cls = getattr(importlib.import_module(mod_name), cls_name)\n"
                    "    kwargs = {k: v for k, v in cfg.items() if k != '_target_'}\n"
                    "    return cls(**kwargs)\n",
                    encoding="utf-8",
                )

            scoring_yaml = fake_repo / "default_scoring_parameters.yaml"
            scoring_yaml.write_text(
                "proposal_sampling:\n"
                "  step: 0.1\n"
                "simulator:\n"
                "  _target_: navsim.fake_pdm.FakeSim\n"
                "  proposal_sampling: ${proposal_sampling}\n"
                "scorer:\n"
                "  _target_: navsim.fake_pdm.FakeScorer\n"
                "  proposal_sampling: ${proposal_sampling}\n",
                encoding="utf-8",
            )

            cache_paths = []
            for idx in range(3):
                cp = td_p / f"tok_{idx}.gz"
                with lzma.open(cp, "wb") as f:
                    pickle.dump({"base": 0.5 + 0.1 * idx}, f)
                cache_paths.append(cp)

            # Use numpy arrays when numpy is installed, plain nested lists on pure-stdlib host
            if importlib.util.find_spec("numpy") is not None:
                import numpy as real_np  # type: ignore

                def _pose(val: float):
                    return real_np.array([[val, 0.0, 0.0]], dtype=real_np.float32)
            else:
                def _pose(val: float):
                    return [[val, 0.0, 0.0]]

            tasks = [
                (
                    f"tok_{i}",
                    str(cache_paths[i]),
                    {1024: _pose(0.25), 512: _pose(0.25), 256: _pose(0.10)},
                )
                for i in range(3)
            ]

            mp_ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=2,
                mp_context=mp_ctx,
                initializer=pdm_worker.init_pdm_worker,
                initargs=(str(fake_repo), str(scoring_yaml), (1024, 512, 256)),
            ) as pool:
                results = list(pool.map(pdm_worker.score_token_task, tasks, chunksize=1))

            self.assertEqual([tok for tok, _ in results], ["tok_0", "tok_1", "tok_2"])
            parent_pid = os.getpid()
            for idx, (tok, res_by_n) in enumerate(results):
                for n in (1024, 512, 256):
                    row = res_by_n[n]
                    self.assertTrue(row["valid"], msg=f"Unexpected failure for {tok} N={n}: {row}")
                    self.assertNotEqual(row["worker_pid"], parent_pid)
                    self.assertEqual(row["omp"], "1")
                    self.assertEqual(row["openblas"], "1")
                    self.assertEqual(row["mkl"], "1")
                    self.assertEqual(row["cuda_vis"], "")
                    self.assertFalse(row["torch_loaded"])
                    self.assertEqual(row["sys_path0"], str(fake_repo.resolve()))
                # Identical poses for 1024 and 512 must reuse the same pdm_score computation
                self.assertEqual(res_by_n[1024]["call_count"], res_by_n[512]["call_count"])
                self.assertNotEqual(res_by_n[1024]["call_count"], res_by_n[256]["call_count"])
                self.assertAlmostEqual(res_by_n[1024]["score"], 0.5 + 0.1 * idx + 0.25, places=5)
                self.assertAlmostEqual(res_by_n[256]["score"], 0.5 + 0.1 * idx + 0.10, places=5)

    def test_eval_navtest_orig_uses_spawn_context_source_and_runtime(self):
        # 1. Source/AST check: eval_navtest_orig.py uses spawn mp_context and zero fork pools
        orig_src = (ORIG_RUN / "eval_navtest_orig.py").read_text(encoding="utf-8")
        multi_src = (ORIG_RUN / "eval_navtest_multi.py").read_text(encoding="utf-8")
        self.assertIn('multiprocessing.get_context("spawn")', orig_src)
        self.assertNotIn('get_context("fork")', orig_src)
        self.assertNotIn("multiprocessing.Pool", orig_src)
        self.assertNotIn("ProcessPoolExecutor", multi_src)
        self.assertNotIn("multiprocessing.Pool", multi_src)

        tree = ast.parse(orig_src)
        ppe_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "ProcessPoolExecutor"
        ]
        self.assertEqual(len(ppe_calls), 1)
        kw_names = {kw.arg for kw in ppe_calls[0].keywords}
        self.assertIn("mp_context", kw_names)
        self.assertIn("initializer", kw_names)
        self.assertIn("initargs", kw_names)

        # 2. Runtime check inside evaluate_ready_logs(): captures exact mp_context/initializer/initargs
        mod = _import_eval_navtest_orig_with_stubs()
        captured: Dict[str, Any] = {}

        class FakePool:
            def __init__(self, **kwargs):
                captured["pool_kwargs"] = kwargs

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def map(self, fn, tasks, chunksize=1):
                captured["map_fn"] = fn
                captured["map_tasks"] = list(tasks)
                return [
                    (
                        tok,
                        {
                            1024: {
                                "token": tok,
                                "valid": True,
                                **{c: 0.9 for c in utils.METRIC_COLS},
                            }
                        },
                    )
                    for tok, _, _ in captured["map_tasks"]
                ]

        class FakeVec:
            def __init__(self, vals):
                self._vals = list(vals)

            def __iadd__(self, other):
                self._vals = [a + b for a, b in zip(self._vals, other._vals)]
                return self

            def tolist(self):
                return list(self._vals)

        fake_np = MagicMock()
        fake_np.zeros.side_effect = lambda n, dtype=None: FakeVec([0.0] * int(n))
        fake_np.asarray.side_effect = lambda x, dtype=None: FakeVec(x)

        class FakeDf:
            def to_csv(self, path, index=False):
                Path(path).write_text("token,valid,score\ntok0,True,0.9\n", encoding="utf-8")

        fake_pd = MagicMock()
        fake_pd.DataFrame.return_value = FakeDf()

        fake_cache_loader = MagicMock()
        fake_cache_loader.metric_cache_paths = {"tok0": Path("/tmp/tok0.gz")}
        fake_scene_loader = MagicMock()
        fake_scene_loader.get_agent_input_from_token.return_value = object()
        fake_agent = MagicMock()
        fake_agent.slice_indices = [0, 1, 2, 3]
        fake_agent.get_feature_builders.return_value = []

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            eval_root = td_p / "eval_out"
            blobs_dir = td_p / "blobs"
            cache_dir = td_p / "cache"
            blobs_dir.mkdir()
            cache_dir.mkdir()
            gstat = {
                "var_pop": [0.1] * 9,
                "var_sample": [0.1] * 9,
                "mean": [1.0] * 9,
                "ratio_gt1": [0.5] * 9,
            }
            with patch.object(mod, "log"), \
                    patch.object(mod, "MetricCacheLoader", return_value=fake_cache_loader), \
                    patch.object(mod, "OmegaConf"), \
                    patch.object(mod, "instantiate", return_value=MagicMock()), \
                    patch.object(mod, "SceneLoader", return_value=fake_scene_loader), \
                    patch.object(mod, "build_streaming_sensor_config", return_value=MagicMock()), \
                    patch.object(mod, "infer_token_all_candidates", return_value=({1024: [[0.0, 0.0, 0.0]]}, gstat)), \
                    patch.object(mod, "validate_score_rows"), \
                    patch.object(mod, "ProcessPoolExecutor", side_effect=FakePool), \
                    patch.object(mod, "pd", fake_pd), \
                    patch.object(mod, "np", fake_np), \
                    patch.object(mod, "torch", MagicMock()):
                mod.evaluate_ready_logs(
                    eval_root,
                    blobs_dir,
                    cache_dir,
                    ["logA"],
                    {"logA": ["tok0"]},
                    fake_agent,
                    candidate_counts=(1024,),
                    pdm_workers=2,
                    build_cache=False,
                    cleanup_staged=False,
                )

        pool_kw = captured["pool_kwargs"]
        self.assertIn("mp_context", pool_kw)
        self.assertEqual(pool_kw["mp_context"].get_start_method(), "spawn")
        self.assertIs(pool_kw["initializer"], mod.init_pdm_worker)
        self.assertEqual(pool_kw["initargs"], (str(mod.REPO_ROOT), str(mod.SCORING_CONFIG), (1024,)))
        self.assertIs(captured["map_fn"], mod.score_token_task)


class TestEvalOrigCliAndStaticInvariants(unittest.TestCase):
    def test_eval_navtest_orig_cli_and_staged_arg_guards(self):
        mod = _import_eval_navtest_orig_with_stubs()

        parser = mod.build_arg_parser()
        ns = parser.parse_args(["--checkpoint", "a.ckpt", "--eval-root", "/tmp/x"])
        self.assertEqual(ns.download_sources, "modelscope,hf-mirror")
        self.assertEqual(ns.proxy, utils.DEFAULT_PROXY)
        self.assertIsNone(ns.hf_endpoint)
        self.assertIsNone(ns.external_blobs_dir)
        self.assertIsNone(ns.external_metric_cache_dir)
        self.assertIsNone(ns.only_logs)
        self.assertFalse(ns.skip_finalize)
        self.assertFalse(ns.finalize_only)

        # Half-configured external staged flags must fail fast
        with self.assertRaisesRegex(ValueError, "provided together"):
            mod.main(
                [
                    "--checkpoint", "a.ckpt",
                    "--eval-root", "/tmp/x",
                    "--external-blobs-dir", "/tmp/b",
                ]
            )
        # --finalize-only combined with --skip-finalize must fail fast
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            mod.main(
                [
                    "--checkpoint", "a.ckpt",
                    "--eval-root", "/tmp/x",
                    "--finalize-only",
                    "--skip-finalize",
                ]
            )

        # Verify staged mode does NOT call download, build_batch_metric_cache, or delete external staged dirs,
        # and --check-only --dump-manifest writes expected identity + log manifest!
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ckpt = td_p / "m.ckpt"
            ckpt.write_bytes(b"weights")
            anchor = td_p / "anchors.npy"
            anchor.write_bytes(b"anchors")
            eval_root = td_p / "eval_out"
            ext_blobs = td_p / "ext_blobs"
            ext_cache = td_p / "ext_cache"
            (ext_blobs / "logA" / "CAM_F0").mkdir(parents=True)
            (ext_blobs / "logA" / "CAM_F0" / "0.jpg").write_bytes(b"img")
            ext_cache.mkdir(parents=True)
            dump_p = td_p / "dump.json"

            tokens = {"logA": ["t0"], "logB": ["t1"]}
            req_files = {"logA": {"logA/CAM_F0/0.jpg"}, "logB": {"logB/CAM_F0/0.jpg"}}
            anchor_sha = utils.file_sha256(anchor)

            with patch.object(mod, "log"), \
                    patch.object(mod, "verify_unpatched_repo_and_imports", return_value="tree-sha"), \
                    patch.object(mod, "ANCHOR_PATH", anchor), \
                    patch.object(mod, "EXPECTED_ANCHOR_SHA256", anchor_sha), \
                    patch.object(mod, "SCORING_CONFIG", anchor), \
                    patch.object(mod, "run_safety_guard", return_value={}), \
                    patch.object(mod, "build_navtest_manifest", return_value=(None, tokens, req_files)), \
                    patch.object(mod, "load_rfworld_agent_gpu", return_value=MagicMock()), \
                    patch.object(mod, "is_log_completed", return_value=False), \
                    patch.object(mod, "stream_shard_with_fallback") as mock_dl, \
                    patch.object(mod, "evaluate_ready_logs") as mock_eval, \
                    patch.object(mod, "aggregate_progress", return_value={
                        "completed_logs": 1, "completed_tokens": 1, "metrics_pct": {"1024": {}}
                    }):
                # 1. --check-only --dump-manifest
                mod.main([
                    "--checkpoint", str(ckpt),
                    "--eval-root", str(eval_root),
                    "--candidate-counts", "1024",
                    "--check-only",
                    "--dump-manifest", str(dump_p),
                ])
                self.assertTrue(dump_p.is_file())
                dumped = json.loads(dump_p.read_text(encoding="utf-8"))
                self.assertEqual(dumped["log_to_tokens"], tokens)
                self.assertEqual(dumped["identity"]["checkpoint_sha256"], utils.file_sha256(ckpt))
                mock_dl.assert_not_called()

                # 2. Staged --only-logs --skip-finalize calls evaluate_ready_logs(build_cache=False, cleanup_staged=False)
                mod.main([
                    "--checkpoint", str(ckpt),
                    "--eval-root", str(eval_root),
                    "--candidate-counts", "1024",
                    "--external-blobs-dir", str(ext_blobs),
                    "--external-metric-cache-dir", str(ext_cache),
                    "--only-logs", "logA",
                    "--skip-finalize",
                ])
                mock_dl.assert_not_called()
                mock_eval.assert_called_once()
                _, eval_kwargs = mock_eval.call_args
                self.assertFalse(eval_kwargs["build_cache"])
                self.assertFalse(eval_kwargs["cleanup_staged"])
                # External staged blobs and metric cache must remain untouched!
                self.assertTrue((ext_blobs / "logA" / "CAM_F0" / "0.jpg").is_file())
                self.assertTrue(ext_cache.is_dir())
                # Manifest must still be bound to FULL tokens (logA + logB), not just logA!
                bound = json.loads((eval_root / "evaluation_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(bound["navtest_manifest_sha256"], dumped["identity"]["navtest_manifest_sha256"])

                # 3. --finalize-only runs without loading GPU model and calls aggregate_progress(write_final=True)
                with patch.object(mod, "load_rfworld_agent_gpu") as mock_load_gpu, \
                        patch.object(mod, "is_log_completed", return_value=True), \
                        patch.object(mod, "aggregate_progress", return_value={"ok": True}) as mock_agg:
                    mod.main([
                        "--checkpoint", str(ckpt),
                        "--eval-root", str(eval_root),
                        "--candidate-counts", "1024",
                        "--finalize-only",
                    ])
                    mock_load_gpu.assert_not_called()
                    mock_agg.assert_called_once()
                    self.assertTrue(mock_agg.call_args.kwargs["write_final"])

                # 4. --dump-navtest-manifest works CPU-only with NO --checkpoint and NO --eval-root
                nav_dump = td_p / "navtest_manifest_cpu.json"
                with patch.object(mod, "load_rfworld_agent_gpu") as mock_load_gpu2:
                    mod.main(["--dump-navtest-manifest", str(nav_dump)])
                    mock_load_gpu2.assert_not_called()
                self.assertTrue(nav_dump.is_file())
                nav_payload = json.loads(nav_dump.read_text(encoding="utf-8"))
                self.assertEqual(nav_payload["log_to_tokens"], tokens)
                self.assertEqual(
                    nav_payload["navtest_manifest_sha256"],
                    utils.compute_navtest_manifest_sha256(tokens),
                )
                self.assertEqual(nav_payload["scoring_config_sha256"], anchor_sha)
                self.assertEqual(nav_payload["total_logs"], 2)
                self.assertEqual(nav_payload["total_tokens"], 2)

    def test_rfworld_untouched_and_py_compile_all(self):
        tree_sha, count = utils.compute_rfworld_tree_sha256(RFWORLD_DIR)
        self.assertEqual(count, utils.EXPECTED_RFWORLD_FILE_COUNT)
        self.assertEqual(tree_sha, utils.EXPECTED_RFWORLD_TREE_SHA256)

        if (REPO_ROOT / ".git").exists():
            tag_rc = subprocess.run(
                ["git", "rev-parse", "--verify", f"refs/tags/{utils.EXPECTED_RFWORLD_BASELINE_TAG}"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            ).returncode
            if tag_rc == 0:
                diff = subprocess.check_output(
                    ["git", "diff", utils.EXPECTED_RFWORLD_BASELINE_TAG, "--", "RFWorld/"],
                    cwd=str(REPO_ROOT),
                    text=True,
                ).strip()
                self.assertEqual(diff, "", msg=f"RFWorld/ modified:\n{diff}")

        py_files = sorted(ORIG_RUN.glob("*.py")) + sorted((REPO_ROOT / "tests").glob("*.py"))
        with tempfile.TemporaryDirectory() as pyc_tmp:
            for idx, py in enumerate(py_files):
                py_compile.compile(str(py), cfile=os.path.join(pyc_tmp, f"{idx}_{py.stem}.pyc"), doraise=True)


def _write_valid_metric_cache_pkl(metric_cache_root: Path, log_name: str, token: str, payload: Any = None) -> Path:
    """Write a genuine navsim-compatible XZ+pickle metric_cache.pkl at `<root>/<log>/unknown/<tok>/metric_cache.pkl`."""
    p = utils.metric_cache_pkl_path(metric_cache_root, log_name, token)
    p.parent.mkdir(parents=True, exist_ok=True)
    obj = payload if payload is not None else {"log": log_name, "token": token, "score_seed": 0.9}
    raw = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    p.write_bytes(lzma.compress(raw, preset=0))
    return p


class TestPermanentCacheHelpers(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_verify_cached_log_blobs_valid_missing_empty_and_traversal(self):
        blobs = self.root / "blobs"
        f1 = blobs / "logA" / "CAM_F0" / "0.jpg"
        f2 = blobs / "logA" / "MergedPointCloud" / "0.pcd"
        f1.parent.mkdir(parents=True)
        f2.parent.mkdir(parents=True)
        f1.write_bytes(b"cam-bytes-123")
        f2.write_bytes(b"lidar-bytes-4567")
        req = {"logA/CAM_F0/0.jpg", "logA/MergedPointCloud/0.pcd"}

        ok, cnt, nbytes, reason = utils.verify_cached_log_blobs(blobs, "logA", req)
        self.assertTrue(ok, msg=reason)
        self.assertEqual(cnt, 2)
        self.assertEqual(nbytes, len(b"cam-bytes-123") + len(b"lidar-bytes-4567"))

        # 0-byte file rejected
        f1.write_bytes(b"")
        ok_empty, _, _, reason_empty = utils.verify_cached_log_blobs(blobs, "logA", req)
        self.assertFalse(ok_empty)
        self.assertIn("empty", reason_empty)

        # Missing file rejected
        f1.unlink()
        ok_miss, _, _, reason_miss = utils.verify_cached_log_blobs(blobs, "logA", req)
        self.assertFalse(ok_miss)
        self.assertIn("missing", reason_miss)

        # Traversal or mismatched log prefix rejected
        f1.write_bytes(b"ok")
        ok_trav, _, _, _ = utils.verify_cached_log_blobs(blobs, "logA", {"logA/../evil.jpg"})
        self.assertFalse(ok_trav)
        ok_wrong, _, _, _ = utils.verify_cached_log_blobs(blobs, "logA", {"logB/CAM_F0/0.jpg"})
        self.assertFalse(ok_wrong)

    def test_verify_cached_log_metric_cache_xz_pickle_format_and_corruption(self):
        mc = self.root / "metric_cache"
        p0 = _write_valid_metric_cache_pkl(mc, "logA", "tok0")
        p1 = _write_valid_metric_cache_pkl(mc, "logA", "tok1")
        expected_bytes = p0.stat().st_size + p1.stat().st_size

        ok, cnt, nbytes, reason = utils.verify_cached_log_metric_cache(mc, "logA", ["tok0", "tok1"])
        self.assertTrue(ok, msg=reason)
        self.assertEqual(cnt, 2)
        self.assertEqual(nbytes, expected_bytes)

        # Wrong scenario_type directory rejected
        wrong_mc = self.root / "wrong_mc"
        wp = wrong_mc / "logA" / "not_unknown" / "tok0" / "metric_cache.pkl"
        wp.parent.mkdir(parents=True)
        wp.write_bytes(p0.read_bytes())
        ok_wrong_dir, _, _, _ = utils.verify_cached_log_metric_cache(wrong_mc, "logA", ["tok0"])
        self.assertFalse(ok_wrong_dir)

        # 0-byte file rejected
        p1.write_bytes(b"")
        ok_zero, _, _, r_zero = utils.verify_cached_log_metric_cache(mc, "logA", ["tok0", "tok1"])
        self.assertFalse(ok_zero)
        self.assertIn("empty", r_zero)

        # Gzip (not XZ!) rejected — navsim uses lzma.open(), which cannot read gzip
        p1.write_bytes(gzip.compress(pickle.dumps({"a": 1}, protocol=pickle.HIGHEST_PROTOCOL)))
        ok_gz, _, _, r_gz = utils.verify_cached_log_metric_cache(mc, "logA", ["tok0", "tok1"])
        self.assertFalse(ok_gz)
        self.assertIn("XZ magic", r_gz)

        # Truncated XZ stream (valid magic + >=32 bytes, missing 'YZ' footer) rejected
        valid_bytes = p0.read_bytes()
        p1.write_bytes(valid_bytes[:-4] + b"\x00\x00")
        ok_trunc, _, _, r_trunc = utils.verify_cached_log_metric_cache(mc, "logA", ["tok0", "tok1"])
        self.assertFalse(ok_trunc)
        self.assertIn("YZ footer", r_trunc)

        # Valid XZ wrapping non-pickle payload rejected
        p1.write_bytes(lzma.compress(b"plain text not a pickle stream", preset=0))
        ok_nonpkl, _, _, r_nonpkl = utils.verify_cached_log_metric_cache(mc, "logA", ["tok0", "tok1"])
        self.assertFalse(ok_nonpkl)
        self.assertIn("pickle", r_nonpkl)

        # Mid-file single-bit flip in a ~100 KiB XZ+pickle file MUST be caught by full XZ CRC64 decompression!
        big_payload = {"log": "logA", "token": "tok1", "blob": os.urandom(100 * 1024)}
        big_valid = lzma.compress(pickle.dumps(big_payload, protocol=pickle.HIGHEST_PROTOCOL), preset=0)
        p1.write_bytes(big_valid)
        ok_big, _, _, r_big = utils.verify_cached_log_metric_cache(mc, "logA", ["tok0", "tok1"])
        self.assertTrue(ok_big, msg=r_big)

        corrupted = bytearray(big_valid)
        corrupted[len(corrupted) // 2] ^= 0x01
        p1.write_bytes(bytes(corrupted))
        ok_bitflip, _, _, r_bitflip = utils.verify_cached_log_metric_cache(mc, "logA", ["tok0", "tok1"])
        self.assertFalse(ok_bitflip, "Mid-file single-bit flip in XZ stream must be rejected!")
        self.assertIn("corrupt", r_bitflip.lower())

        # Truncated XZ stream with spoofed 'YZ' footer MUST be rejected!
        spoofed_trunc = big_valid[:128] + b"YZ"
        p1.write_bytes(spoofed_trunc)
        ok_spoof, _, _, _ = utils.verify_cached_log_metric_cache(mc, "logA", ["tok0", "tok1"])
        self.assertFalse(ok_spoof, "Truncated XZ stream with spoofed YZ footer must be rejected!")

        # Valid XZ stream with trailing garbage bytes MUST be rejected!
        p1.write_bytes(big_valid + b"extra-garbage-YZ")
        ok_trail, _, _, r_trail = utils.verify_cached_log_metric_cache(mc, "logA", ["tok0", "tok1"])
        self.assertFalse(ok_trail, "Trailing bytes after valid XZ stream must be rejected!")
        self.assertTrue("trailing" in r_trail.lower() or "corrupt" in r_trail.lower(), msg=r_trail)

    def test_promote_log_dir_atomically_skip_corrupt_replace_and_exdev(self):
        src_root = self.root / "stage_blobs"
        dst_root = self.root / "cache_blobs"
        req = {"logA/CAM_F0/0.jpg"}

        def _make_src(data: bytes) -> Path:
            p = src_root / "logA" / "CAM_F0" / "0.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            return src_root / "logA"

        verify_fn = lambda root, ln: utils.verify_cached_log_blobs(root, ln, req)

        # 1. Fresh atomic promotion (keep_source=False moves source cleanly)
        src_dir = _make_src(b"version-1")
        promoted, cnt, nbytes = utils.promote_log_dir_atomically(src_dir, dst_root, "logA", verify_fn)
        self.assertTrue(promoted)
        self.assertEqual(cnt, 1)
        self.assertEqual(nbytes, len(b"version-1"))
        self.assertFalse(src_dir.exists())
        self.assertEqual((dst_root / "logA" / "CAM_F0" / "0.jpg").read_bytes(), b"version-1")
        self.assertEqual(list(dst_root.glob(".*.tmp")), [])

        # 2. Already-valid target is skipped idempotently
        src_dir = _make_src(b"version-2-should-be-skipped")
        promoted2, _, _ = utils.promote_log_dir_atomically(src_dir, dst_root, "logA", verify_fn)
        self.assertFalse(promoted2)
        self.assertEqual((dst_root / "logA" / "CAM_F0" / "0.jpg").read_bytes(), b"version-1")
        self.assertFalse(src_dir.exists())

        # 3. Corrupt target (0-byte file) is quarantined and atomically replaced
        (dst_root / "logA" / "CAM_F0" / "0.jpg").write_bytes(b"")
        src_dir = _make_src(b"version-3-healed")
        promoted3, _, _ = utils.promote_log_dir_atomically(src_dir, dst_root, "logA", verify_fn)
        self.assertTrue(promoted3)
        self.assertEqual((dst_root / "logA" / "CAM_F0" / "0.jpg").read_bytes(), b"version-3-healed")
        self.assertEqual(list(dst_root.glob(".*.tmp")), [])

        # 4. Invalid source refused without damaging valid target
        bad_src = _make_src(b"")
        with self.assertRaisesRegex(RuntimeError, "Refusing to promote invalid source"):
            utils.promote_log_dir_atomically(bad_src, dst_root, "logA", verify_fn)
        self.assertEqual((dst_root / "logA" / "CAM_F0" / "0.jpg").read_bytes(), b"version-3-healed")

        # 5. Cross-device EXDEV fallback via copytree:
        #    (a) keep_source=False MUST invoke os.rename, catch EXDEV, fall back to copytree, and clean src_dir
        shutil.rmtree(dst_root / "logA")
        src_dir = _make_src(b"version-4-exdev-move")
        real_rename = os.rename

        def _fake_rename_exdev(src, dst):
            raise OSError(errno.EXDEV, "Invalid cross-device link")

        with patch.object(os, "rename", side_effect=_fake_rename_exdev) as mock_rename:
            promoted4, _, _ = utils.promote_log_dir_atomically(
                src_dir, dst_root, "logA", verify_fn, keep_source=False
            )
            mock_rename.assert_called_once()
        self.assertTrue(promoted4)
        self.assertFalse(src_dir.exists(), "keep_source=False must remove source dir after EXDEV copytree")
        self.assertEqual((dst_root / "logA" / "CAM_F0" / "0.jpg").read_bytes(), b"version-4-exdev-move")
        self.assertEqual(list(dst_root.glob(".*.tmp")), [])

        #    (b) keep_source=True copies directly without calling os.rename and preserves src_dir
        shutil.rmtree(dst_root / "logA")
        src_dir = _make_src(b"version-5-keep-source")
        with patch.object(os, "rename", side_effect=_fake_rename_exdev) as mock_rename_keep:
            promoted5, _, _ = utils.promote_log_dir_atomically(
                src_dir, dst_root, "logA", verify_fn, keep_source=True
            )
            mock_rename_keep.assert_not_called()
        self.assertTrue(promoted5)
        self.assertTrue(src_dir.exists(), "keep_source=True must preserve source dir")
        self.assertEqual((dst_root / "logA" / "CAM_F0" / "0.jpg").read_bytes(), b"version-5-keep-source")
        self.assertEqual(list(dst_root.glob(".*.tmp")), [])
        self.assertIs(os.rename, real_rename)

    def test_sync_and_verify_metric_cache_metadata_csv_parity_with_dataloader(self):
        mc = self.root / "mc"
        _write_valid_metric_cache_pkl(mc, "logA", "tok_a0")
        _write_valid_metric_cache_pkl(mc, "logA", "tok_a1")
        _write_valid_metric_cache_pkl(mc, "logB", "tok_b0")
        # Drop an extra stale .csv and stale .tmp in metadata/ to verify sync cleans both up
        (mc / "metadata").mkdir(parents=True)
        (mc / "metadata" / "stale_old.csv").write_text("file_name\n/bad/path\n", encoding="utf-8")
        (mc / "metadata" / ".metric_cache_metadata_tmp.crashed.tmp").write_text("partial", encoding="utf-8")

        log_to_tokens = {"logA": ["tok_a0", "tok_a1"], "logB": ["tok_b0"]}
        csv_path, count = utils.sync_metric_cache_metadata_csv(mc, log_to_tokens)
        self.assertEqual(count, 3)
        self.assertEqual(csv_path.name, utils.METRIC_CACHE_METADATA_FILENAME)
        self.assertFalse((mc / "metadata" / "stale_old.csv").exists())
        self.assertFalse((mc / "metadata" / ".metric_cache_metadata_tmp.crashed.tmp").exists())

        ok, reason = utils.verify_metric_cache_metadata_csv(mc, log_to_tokens)
        self.assertTrue(ok, msg=reason)

        # Replicate RFWorld/navsim/common/dataloader.py:MetricCacheLoader._load_metric_cache_paths verbatim
        metadata_files = [f for f in (mc / "metadata").iterdir() if ".csv" in str(f)]
        self.assertEqual(len(metadata_files), 1)
        cache_paths = metadata_files[0].read_text(encoding="utf-8").splitlines()[1:]
        metric_cache_dict = {cp.split("/")[-2]: cp for cp in cache_paths}
        self.assertEqual(set(metric_cache_dict.keys()), {"tok_a0", "tok_a1", "tok_b0"})
        for tok, cp in metric_cache_dict.items():
            with lzma.open(cp, "rb") as f:
                obj = pickle.load(f)
            self.assertEqual(obj["token"], tok)

        # Strict MetricCacheLoader parity: blank lines, surrounding whitespace, and unexpanded '~' MUST fail!
        valid_csv_text = csv_path.read_text(encoding="utf-8")
        # Blank line crashes real MetricCacheLoader with IndexError on "".split("/")[-2]
        csv_path.write_text(valid_csv_text + "\n", encoding="utf-8")
        ok_blank, r_blank = utils.verify_metric_cache_metadata_csv(mc, log_to_tokens)
        self.assertFalse(ok_blank)
        self.assertIn("blank", r_blank)

        # Trailing whitespace crashes real lzma.open() with FileNotFoundError
        lines = valid_csv_text.splitlines()
        lines[1] = lines[1] + " "
        csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        ok_ws, r_ws = utils.verify_metric_cache_metadata_csv(mc, log_to_tokens)
        self.assertFalse(ok_ws)
        self.assertIn("whitespace", r_ws)

        # Unexpanded '~' (even when HOME expands to the exact real file!) crashes real lzma.open() with FileNotFoundError
        fake_tilde_lines = valid_csv_text.splitlines()
        fake_tilde_lines[1] = "~/mc/logA/unknown/tok_a0/metric_cache.pkl"
        csv_path.write_text("\n".join(fake_tilde_lines) + "\n", encoding="utf-8")
        with patch.dict(os.environ, {"HOME": str(self.root.resolve())}):
            self.assertEqual(
                Path(fake_tilde_lines[1]).expanduser().resolve(),
                utils.metric_cache_pkl_path(mc.resolve(), "logA", "tok_a0"),
            )
            ok_tilde, r_tilde = utils.verify_metric_cache_metadata_csv(mc, log_to_tokens)
        self.assertFalse(ok_tilde)
        self.assertIn("mismatch", r_tilde)

        # Restore valid CSV then test multiple CSVs rejected by verify_metric_cache_metadata_csv
        csv_path.write_text(valid_csv_text, encoding="utf-8")
        (mc / "metadata" / "extra.csv").write_text("file_name\n", encoding="utf-8")
        ok_dup, reason_dup = utils.verify_metric_cache_metadata_csv(mc, log_to_tokens)
        self.assertFalse(ok_dup)
        self.assertIn("multiple", reason_dup)

    def test_cache_dir_path_guards_and_min_e_disk_safety_floor(self):
        rfw_root = self.root / "rfworld_work"
        data_root = rfw_root / "dataset"
        repo_root = self.root / "RF_base" / "RFWorld"
        proj_root = self.root / "RF_base"
        forbidden = utils.compute_forbidden_write_roots(rfw_root, data_root, repo_root, proj_root)

        e1 = self.root / "out" / "eval1"
        stage = self.root / "out" / "stage"
        cache_ok = rfw_root / "navtest_cache"
        t1 = multi.TargetSpec("ep49", self.root / "a.ckpt", e1)

        # Valid sibling under rfworld_work/navtest_cache passes
        p_res, u_res = multi.validate_cache_dirs(
            cache_ok, None, stage_dir=stage, targets=[t1], forbidden_roots=forbidden
        )
        self.assertEqual(p_res, cache_ok.resolve())
        self.assertIsNone(u_res)

        # Mutually exclusive
        cache_ok.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            multi.validate_cache_dirs(
                cache_ok, cache_ok, stage_dir=stage, targets=[t1], forbidden_roots=forbidden
            )

        # Forbidden write roots rejected for --persist-cache-dir
        for bad in (
            rfw_root / "exp" / "cache",
            data_root / "cache",
            repo_root / "cache",
            proj_root / "cache",
            self.root,
        ):
            with self.assertRaisesRegex(ValueError, "Refusing"):
                multi.validate_cache_dirs(
                    bad, None, stage_dir=stage, targets=[t1], forbidden_roots=forbidden
                )

        # Overlap with stage_dir or target eval_root rejected
        for overlap in (stage, stage / "sub", e1, e1 / "sub", self.root / "out"):
            with self.assertRaisesRegex(ValueError, "must"):
                multi.validate_cache_dirs(
                    overlap, None, stage_dir=stage, targets=[t1], forbidden_roots=forbidden
                )

        # Nonexistent --use-cache-dir rejected
        with self.assertRaises(FileNotFoundError):
            multi.validate_cache_dirs(
                None, self.root / "does_not_exist", stage_dir=stage, targets=[t1], forbidden_roots=forbidden
            )

        # Disk safety floor defaults: 25 GiB for --persist-cache-dir, 15 GiB otherwise
        self.assertEqual(multi.resolve_min_e_free_gib(None, persist_cache_enabled=True), 25.0)
        self.assertEqual(multi.resolve_min_e_free_gib(None, persist_cache_enabled=False), utils.MIN_E_FREE_GIB)
        self.assertEqual(multi.resolve_min_e_free_gib(30.5, persist_cache_enabled=True), 30.5)
        with self.assertRaises(ValueError):
            multi.resolve_min_e_free_gib(0.0, persist_cache_enabled=True)

        # Verify run_host_safety_guard enforces float min_e_gib AND passes integer-floored env to bash script
        env_log = self.root / "safety_env.txt"
        bash_guard = self.root / "mock_safety.sh"
        bash_guard.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "MIN_E_FREE_KB=$((MIN_E_FREE_GIB * 1024 * 1024))\n"
            f"echo \"$MIN_E_FREE_GIB:$MIN_E_FREE_KB\" > {str(env_log)!r}\n",
            encoding="utf-8",
        )
        os.chmod(bash_guard, 0o755)

        class FakeStatVfs:
            def __init__(self, gib: float) -> None:
                self.f_frsize = 4096
                self.f_bavail = int((gib * (1024 ** 3)) // self.f_frsize)

        real_is_dir = Path.is_dir

        def _fake_is_dir(p: Path) -> bool:
            if str(p) == "/mnt/e":
                return True
            if str(p) == "/mnt/c":
                return False
            return real_is_dir(p)

        # 20 GiB free fails at 25 GiB floor, passes at 15 GiB floor; 25.2 GiB fails at 25.5 GiB without bash float error
        with patch.object(Path, "is_dir", autospec=True, side_effect=_fake_is_dir):
            with patch.object(os, "statvfs", return_value=FakeStatVfs(20.0)):
                with self.assertRaisesRegex(RuntimeError, "25.00 GiB"):
                    utils.run_host_safety_guard(bash_guard, min_e_gib=25.0)
                self.assertEqual(env_log.read_text(encoding="utf-8").strip().split(":")[0], "25")

                res_ok = utils.run_host_safety_guard(bash_guard, min_e_gib=15.0)
                self.assertAlmostEqual(res_ok["e_free_gib"], 20.0, places=1)

            with patch.object(os, "statvfs", return_value=FakeStatVfs(25.2)):
                with self.assertRaisesRegex(RuntimeError, "25.50 GiB"):
                    utils.run_host_safety_guard(bash_guard, min_e_gib=25.5)
                # Bash script got floored int "25" (zero syntax error!), Python caught 25.2 < 25.5!
                self.assertEqual(env_log.read_text(encoding="utf-8").strip().split(":")[0], "25")

            with patch.object(os, "statvfs", return_value=FakeStatVfs(26.0)):
                res_26 = utils.run_host_safety_guard(bash_guard, min_e_gib=25.0)
                self.assertAlmostEqual(res_26["e_free_gib"], 26.0, places=1)


class TestPermanentCacheEndToEnd(unittest.TestCase):
    """End-to-end tests exercising `--persist-cache-dir`, `--use-cache-dir`, and
    `--verify-cache-only` through the REAL `eval_navtest_multi.py` orchestrator with
    realistic XZ+pickle `metric_cache.pkl` files and `MetricCacheLoader` CSV lookups.
    """

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

        self.work = self.root / "work"
        self.work.mkdir()
        self.fake_rfworld = self.work / "fake_RFWorld"
        self.fake_data = self.work / "fake_dataset"
        self.fake_data.mkdir(parents=True)
        self.ckpt1 = self.work / "ep49.ckpt"
        self.ckpt2 = self.work / "step146300.ckpt"
        self.ckpt3 = self.work / "v1b.ckpt"
        self.ckpt4 = self.work / "v1c.ckpt"
        self.ckpt1.write_bytes(b"ckpt-ep49")
        self.ckpt2.write_bytes(b"ckpt-step146300")
        self.ckpt3.write_bytes(b"ckpt-v1b")
        self.ckpt4.write_bytes(b"ckpt-v1c")

        self.log_to_tokens = {
            "logA": ["tok_a0", "tok_a1"],
            "logB": ["tok_b0", "tok_b1"],
            "logC": ["tok_c0", "tok_c1"],
        }
        self.log_to_req_files = {
            "logA": ["logA/CAM_F0/a.jpg", "logA/MergedPointCloud/a.pcd"],
            "logB": ["logB/CAM_F0/b.jpg", "logB/MergedPointCloud/b.pcd"],
            "logC": ["logC/CAM_F0/c.jpg", "logC/MergedPointCloud/c.pcd"],
        }
        self.manifest_sha = utils.compute_navtest_manifest_sha256(self.log_to_tokens)
        self.scoring_sha = "fake-scoring-sha-0123456789abcdef"

        routes = {
            "/s1/camera_0.tgz": _make_tgz_bytes(
                {
                    "./openscene-v1.1/sensor_blobs/test/logA/CAM_F0/a.jpg": b"camA" * 512,
                    "./openscene-v1.1/sensor_blobs/test/logB/CAM_F0/b.jpg": b"camB" * 512,
                }
            ),
            "/s1/lidar_0.tgz": _make_tgz_bytes(
                {
                    "./openscene-v1.1/sensor_blobs/test/logA/MergedPointCloud/a.pcd": b"lidA" * 512,
                    "./openscene-v1.1/sensor_blobs/test/logB/MergedPointCloud/b.pcd": b"lidB" * 512,
                }
            ),
            "/s1/camera_1.tgz": _make_tgz_bytes(
                {
                    "./openscene-v1.1/sensor_blobs/test/logC/CAM_F0/c.jpg": b"camC" * 512,
                }
            ),
            "/s1/lidar_1.tgz": _make_tgz_bytes(
                {
                    "./openscene-v1.1/sensor_blobs/test/logC/MergedPointCloud/c.pcd": b"lidC" * 512,
                }
            ),
        }
        self.srv = _MockRangeServer(routes)
        self.addCleanup(self.srv.close)

        self.metric_calls_log = self.work / "metric_calls.jsonl"
        self.child_calls_log = self.work / "child_calls.jsonl"
        self.manifest_spec_file = self.work / "manifest_spec.json"
        self.manifest_spec_file.write_text(
            json.dumps(
                {
                    "log_to_tokens": self.log_to_tokens,
                    "log_to_req_files": self.log_to_req_files,
                    "navtest_manifest_sha256": self.manifest_sha,
                    "scoring_config_sha256": self.scoring_sha,
                }
            ),
            encoding="utf-8",
        )

        # Realistic fake run_metric_caching.py creating genuine XZ+pickle metric_cache.pkl
        # at `<cache_path>/<log>/unknown/<tok>/metric_cache.pkl` + metadata CSV!
        mc_script = self.fake_rfworld / "navsim/planning/script/run_metric_caching.py"
        mc_script.parent.mkdir(parents=True)
        mc_script.write_text(
            f"""#!/usr/bin/env python3
import json, lzma, os, pickle, sys
from pathlib import Path

SPEC = json.loads(Path({str(self.manifest_spec_file)!r}).read_text(encoding='utf-8'))
cache_path = None
logs_raw = None
for a in sys.argv[1:]:
    if a.startswith('cache.cache_path='):
        cache_path = Path(a.split('=', 1)[1]).resolve()
    elif a.startswith('scene_filter.log_names='):
        logs_raw = a.split('=', 1)[1]

logs = [x.strip() for x in (logs_raw or '').strip('[]').split(',') if x.strip()]
cache_path.mkdir(parents=True, exist_ok=True)
entries = []
for log_name in logs:
    for tok in SPEC['log_to_tokens'][log_name]:
        p = cache_path / log_name / 'unknown' / tok / 'metric_cache.pkl'
        p.parent.mkdir(parents=True, exist_ok=True)
        raw = pickle.dumps({{'log': log_name, 'token': tok}}, protocol=pickle.HIGHEST_PROTOCOL)
        p.write_bytes(lzma.compress(raw, preset=0))
        entries.append(str(p))

meta_dir = cache_path / 'metadata'
meta_dir.mkdir(parents=True, exist_ok=True)
(meta_dir / 'metric_cache_metadata_node_0.csv').write_text(
    'file_name\\n' + '\\n'.join(entries) + '\\n', encoding='utf-8'
)

log_file = Path(os.environ['TEST_METRIC_LOG'])
with log_file.open('a', encoding='utf-8') as f:
    f.write(json.dumps({{
        'cache_path': str(cache_path),
        'logs': logs,
        'exp_root': os.environ.get('NAVSIM_EXP_ROOT'),
    }}) + '\\n')
""",
            encoding="utf-8",
        )

        # Realistic fake eval_navtest_orig.py implementing:
        #   - --dump-navtest-manifest (CPU-only, records CUDA_VISIBLE_DEVICES)
        #   - --check-only --dump-manifest
        #   - staged evaluation verifying MetricCacheLoader CSV + lzma.open() on every token
        #     AND checking stage_dir double-storage status when TEST_STAGE_DIR is set
        #   - --finalize-only
        self.fake_eval_script = self.work / "fake_eval_navtest_orig.py"
        self.fake_eval_script.write_text(
            f"""#!/usr/bin/env python3
import argparse, hashlib, json, lzma, os, pickle, sys
from pathlib import Path

METRIC_COLS = {utils.METRIC_COLS!r}
SPEC = json.loads(Path({str(self.manifest_spec_file)!r}).read_text(encoding='utf-8'))
CHILD_LOG = Path({str(self.child_calls_log)!r})

p = argparse.ArgumentParser()
p.add_argument('--checkpoint', type=Path, default=None)
p.add_argument('--eval-root', type=Path, default=None)
p.add_argument('--candidate-counts', type=str, default='1024')
p.add_argument('--rfworld-repo', type=Path)
p.add_argument('--data-root', type=Path)
p.add_argument('--safety-script', type=Path)
p.add_argument('--external-blobs-dir', type=Path, default=None)
p.add_argument('--external-metric-cache-dir', type=Path, default=None)
p.add_argument('--only-logs', type=str, default=None)
p.add_argument('--skip-finalize', action='store_true')
p.add_argument('--finalize-only', action='store_true')
p.add_argument('--check-only', action='store_true')
p.add_argument('--dump-manifest', type=Path, default=None)
p.add_argument('--dump-navtest-manifest', type=Path, default=None)
p.add_argument('--max-logs', type=int, default=None)
p.add_argument('--pdm-workers', type=int, default=4)
p.add_argument('--cache-workers', type=int, default=4)
p.add_argument('--shard-idx', type=int, default=None)
args = p.parse_args()

stage_dir_env = os.environ.get('TEST_EXPECT_CLEAN_STAGE_DIR')
stage_mc_exists_during_eval = None
stage_blobs_present_during_eval = None
if stage_dir_env and args.external_blobs_dir is not None:
    sd = Path(stage_dir_env)
    stage_mc_exists_during_eval = (sd / 'metric_cache_batch').exists()
    only_list = [x for x in (args.only_logs or '').split(',') if x]
    stage_blobs_present_during_eval = [l for l in only_list if (sd / 'blobs' / l).exists()]

with CHILD_LOG.open('a', encoding='utf-8') as f:
    f.write(json.dumps({{
        'checkpoint': args.checkpoint.name if args.checkpoint else None,
        'eval_root': str(args.eval_root) if args.eval_root else None,
        'check_only': args.check_only,
        'finalize_only': args.finalize_only,
        'dump_navtest_manifest': str(args.dump_navtest_manifest) if args.dump_navtest_manifest else None,
        'only_logs': args.only_logs,
        'external_blobs_dir': str(args.external_blobs_dir) if args.external_blobs_dir else None,
        'external_metric_cache_dir': str(args.external_metric_cache_dir) if args.external_metric_cache_dir else None,
        'shard_idx': args.shard_idx,
        'min_e_env': os.environ.get('MIN_E_FREE_GIB'),
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'stage_mc_exists_during_eval': stage_mc_exists_during_eval,
        'stage_blobs_present_during_eval': stage_blobs_present_during_eval,
    }}) + '\\n')

if args.dump_navtest_manifest is not None:
    args.dump_navtest_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.dump_navtest_manifest.write_text(json.dumps({{
        'schema': 1,
        'rfworld_tree_sha256': 'fake-tree-sha',
        'navtest_manifest_sha256': SPEC['navtest_manifest_sha256'],
        'scoring_config_sha256': SPEC['scoring_config_sha256'],
        'total_logs': len(SPEC['log_to_tokens']),
        'total_tokens': sum(len(v) for v in SPEC['log_to_tokens'].values()),
        'log_to_tokens': SPEC['log_to_tokens'],
        'log_to_req_files': SPEC['log_to_req_files'],
    }}), encoding='utf-8')
    sys.exit(0)

cands = [int(x) for x in args.candidate_counts.split(',') if x.strip()]
ckpt_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
identity = {{
    'schema': 1,
    'checkpoint_sha256': ckpt_sha,
    'anchor_sha256': 'fake-anchor-sha',
    'candidate_counts': cands,
    'rfworld_tree_sha256': 'fake-tree-sha',
    'scoring_config_sha256': SPEC['scoring_config_sha256'],
    'navtest_manifest_sha256': SPEC['navtest_manifest_sha256'],
    'max_logs': args.max_logs,
}}

if args.check_only:
    if args.dump_manifest is not None:
        args.dump_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.dump_manifest.write_text(json.dumps({{
            'schema': 1,
            'identity': identity,
            'rfworld_tree_sha256': 'fake-tree-sha',
            'candidate_counts': cands,
            'max_logs': args.max_logs,
            'log_to_tokens': SPEC['log_to_tokens'],
            'log_to_req_files': SPEC['log_to_req_files'],
        }}), encoding='utf-8')
    sys.exit(0)

if args.finalize_only:
    assert (args.eval_root / 'evaluation_manifest.json').is_file()
    completed = sorted(p.stem for p in (args.eval_root / f'scores_{{cands[0]}}').glob('*.csv'))
    toks = sum(len(SPEC['log_to_tokens'][l]) for l in completed)
    summary = {{
        'checkpoint': str(args.checkpoint),
        'completed_logs': len(completed),
        'completed_tokens': toks,
        'metrics_pct': {{str(n): {{c: 90.0 for c in METRIC_COLS}} for n in cands}},
    }}
    fname = 'dryrun_summary.json' if args.max_logs is not None else 'final_summary.json'
    (args.eval_root / fname).write_text(json.dumps(summary, indent=2), encoding='utf-8')
    sys.exit(0)

# Staged scoring: verify blobs AND MetricCacheLoader metadata CSV + lzma.open() on every token!
assert args.external_blobs_dir and args.external_blobs_dir.is_dir()
assert args.external_metric_cache_dir and args.external_metric_cache_dir.is_dir()
meta_dir = args.external_metric_cache_dir / 'metadata'
csv_files = [f for f in meta_dir.iterdir() if '.csv' in str(f)]
assert len(csv_files) == 1, f'Expected 1 metadata CSV in {{meta_dir}}, got {{csv_files}}'
cache_paths = csv_files[0].read_text(encoding='utf-8').splitlines()[1:]
mc_map = {{cp.split('/')[-2]: cp for cp in cache_paths if cp.strip()}}

only_logs = [x for x in (args.only_logs or '').split(',') if x]
for log_name in only_logs:
    for rel in SPEC['log_to_req_files'][log_name]:
        bp = args.external_blobs_dir / rel
        assert bp.is_file() and bp.stat().st_size > 0, f'Missing/empty blob {{bp}}'
    tokens = SPEC['log_to_tokens'][log_name]
    for tok in tokens:
        assert tok in mc_map, f'Missing token {{tok}} in metadata CSV {{csv_files[0]}}'
        with lzma.open(mc_map[tok], 'rb') as mf:
            obj = pickle.load(mf)
        assert obj['token'] == tok and obj['log'] == log_name

    for n in cands:
        sdir = args.eval_root / f'scores_{{n}}'
        sdir.mkdir(parents=True, exist_ok=True)
        lines = ['token,valid,' + ','.join(METRIC_COLS)]
        for tok in tokens:
            lines.append(f'{{tok}},True,' + ','.join(['0.900000'] * len(METRIC_COLS)))
        (sdir / f'{{log_name}}.csv').write_text('\\n'.join(lines) + '\\n', encoding='utf-8')
    gdir = args.eval_root / 'gate_stats'
    gdir.mkdir(parents=True, exist_ok=True)
    (gdir / f'{{log_name}}.json').write_text(json.dumps({{
        'log_name': log_name,
        'num_tokens': len(tokens),
        'sum_var_pop': [0.1] * 9,
        'sum_var_sample': [0.1] * 9,
        'sum_mean': [1.0] * 9,
        'sum_ratio_gt1': [0.5] * 9,
    }}, indent=2), encoding='utf-8')
""",
            encoding="utf-8",
        )

        self.source = utils.SourceSpec(
            name="local-test",
            url_template=f"{self.srv.base_url}/s1/{{kind}}_{{shard_idx}}.tgz",
            max_workers=2,
            cap_only=True,
        )

    def _run_multi_cmd(
        self,
        targets_args: List[str],
        stage: Optional[Path],
        extra_args: Optional[List[str]] = None,
        extra_env: Optional[Dict[str, str]] = None,
        report_printer: Any = None,
    ) -> Dict[str, Any]:
        argv: List[str] = list(targets_args)
        if stage is not None:
            argv.extend(["--stage-dir", str(stage)])
        argv.extend([
            "--candidate-counts", "1024",
            "--start-shard", "0",
            "--end-shard", "1",
            "--dl-workers", "2",
            "--dl-retries", "1",
            "--metric-workers", "2",
            "--score-workers", "2",
            "--rfworld-repo", str(self.fake_rfworld),
            "--data-root", str(self.fake_data),
            "--safety-script", str(self.work / "no_safety.sh"),
            "--eval-script", str(self.fake_eval_script),
        ])
        if extra_args:
            argv.extend(extra_args)

        env = {"TEST_METRIC_LOG": str(self.metric_calls_log)}
        if extra_env:
            env.update(extra_env)

        with patch.dict(os.environ, env):
            return multi.run_multi_eval(
                argv,
                sources_override=[self.source],
                stream_kwargs={
                    "use_requests": False,
                    "inner_retries": 1,
                    "chunk_bytes": 1024,
                    "sleep_fn": lambda _: None,
                },
                log_fn=lambda _: None,
                report_printer=report_printer,
            )

    def _chmod_tree_readonly(self, root: Path) -> None:
        all_paths = sorted(root.rglob("*"), key=lambda p: len(p.parts), reverse=True)
        for p in all_paths:
            os.chmod(p, 0o444 if p.is_file() else 0o555)
        os.chmod(root, 0o555)

        def _restore() -> None:
            if not root.exists():
                return
            os.chmod(root, 0o755)
            for p in sorted(root.rglob("*"), key=lambda x: len(x.parts)):
                try:
                    os.chmod(p, 0o644 if p.is_file() else 0o755)
                except OSError:
                    pass

        self.addCleanup(_restore)

    def test_persist_cache_atomic_promotion_live_read_zero_double_storage_and_manifest_seal(self):
        eval1 = self.work / "eval_p1"
        eval2 = self.work / "eval_p2"
        stage = self.work / "stage_p1"
        cache = self.work / "navtest_cache"

        summary = self._run_multi_cmd(
            [
                "--target", f"ep49::{self.ckpt1}::{eval1}",
                "--target", f"step146300::{self.ckpt2}::{eval2}",
            ],
            stage,
            extra_args=["--persist-cache-dir", str(cache)],
            extra_env={"TEST_EXPECT_CLEAN_STAGE_DIR": str(stage)},
        )
        self.assertEqual(summary["mode"], "full")
        self.assertTrue(summary["cache_manifest_sealed"])
        self.assertEqual(summary["min_e_free_gib"], 25.0)
        self.assertEqual(Path(summary["persist_cache_dir"]).resolve(), cache.resolve())

        # 1. run_metric_caching.py ALWAYS ran in isolated stage_dir/metric_cache_batch (NEVER on cache_dir!)
        metric_calls = [
            json.loads(line) for line in self.metric_calls_log.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(metric_calls), 2)
        for mc_call in metric_calls:
            self.assertEqual(Path(mc_call["cache_path"]).resolve(), (stage / "metric_cache_batch").resolve())
            self.assertNotIn(str(cache.resolve()), mc_call["cache_path"])

        # 2. CRITICAL ORDERING & ZERO DOUBLE STORAGE: every staged child eval read straight out of
        #    <cache_dir>/blobs and <cache_dir>/metric_cache AFTER stage_dir was cleaned!
        child_calls = [
            json.loads(line) for line in self.child_calls_log.read_text(encoding="utf-8").splitlines()
        ]
        staged_calls = [c for c in child_calls if not c["check_only"] and not c["finalize_only"]]
        self.assertEqual(len(staged_calls), 4)
        for c in staged_calls:
            self.assertEqual(Path(c["external_blobs_dir"]).resolve(), (cache / "blobs").resolve())
            self.assertEqual(Path(c["external_metric_cache_dir"]).resolve(), (cache / "metric_cache").resolve())
            self.assertEqual(c["min_e_env"], "25")
            self.assertFalse(c["stage_mc_exists_during_eval"], "stage metric_cache_batch should be deleted before scoring!")
            self.assertEqual(c["stage_blobs_present_during_eval"], [], "promoted blobs should not remain double-stored in stage!")

        # 3. Sealed cache_manifest.json has exact required schema and counts
        manifest_path = cache / "cache_manifest.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], 1)
        self.assertTrue(manifest["complete"])
        self.assertEqual(manifest["navtest_manifest_sha256"], self.manifest_sha)
        self.assertEqual(manifest["scoring_config_sha256"], self.scoring_sha)
        self.assertEqual(manifest["total_logs"], 3)
        self.assertEqual(manifest["total_tokens"], 6)
        self.assertEqual(manifest["total_blob_files"], 6)
        self.assertGreater(manifest["total_blob_bytes"], 0)
        self.assertEqual(manifest["total_metric_cache_files"], 6)
        self.assertGreater(manifest["total_metric_cache_bytes"], 0)
        self.assertTrue(manifest["created_utc"].endswith("Z"))
        self.assertEqual(set(manifest["per_log"].keys()), {"logA", "logB", "logC"})
        for log_name, entry in manifest["per_log"].items():
            self.assertEqual(entry["tokens"], 2)
            self.assertEqual(entry["blob_files"], 2)
            self.assertEqual(entry["metric_cache_files"], 2)
            self.assertGreater(entry["blob_bytes"], 0)
            self.assertGreater(entry["metric_cache_bytes"], 0)

        # 4. Full cache-hit fast path with TWO NEW checkpoints & brand-new stage_dir:
        #    disable ALL HTTP routes to prove 0 downloads and 0 metric caching!
        for path in ("/s1/camera_0.tgz", "/s1/lidar_0.tgz", "/s1/camera_1.tgz", "/s1/lidar_1.tgz"):
            self.srv.fail_paths[path] = 500
        with self.srv.lock:
            self.srv.head_counts.clear()
            self.srv.get_counts.clear()
        self.metric_calls_log.write_text("", encoding="utf-8")
        self.child_calls_log.write_text("", encoding="utf-8")

        eval3 = self.work / "eval_v1b"
        eval4 = self.work / "eval_v1c"
        stage2 = self.work / "stage_fast_hit"
        summary2 = self._run_multi_cmd(
            [
                "--target", f"v1b::{self.ckpt3}::{eval3}",
                "--target", f"v1c::{self.ckpt4}::{eval4}",
            ],
            stage2,
            extra_args=["--persist-cache-dir", str(cache), "--cache-batch-logs", "2"],
        )
        self.assertEqual(summary2["mode"], "full")
        self.assertTrue((eval3 / "final_summary.json").is_file())
        self.assertTrue((eval4 / "final_summary.json").is_file())
        self.assertEqual(sum(self.srv.head_counts.values()), 0)
        self.assertEqual(sum(self.srv.get_counts.values()), 0)
        self.assertEqual(self.metric_calls_log.read_text(encoding="utf-8").strip(), "")

        fast_calls = [
            json.loads(line) for line in self.child_calls_log.read_text(encoding="utf-8").splitlines()
        ]
        fast_staged = [c for c in fast_calls if not c["check_only"] and not c["finalize_only"]]
        # 3 logs chunked by --cache-batch-logs 2 -> 2 batches x 2 targets = 4 calls
        self.assertEqual(len(fast_staged), 4)
        for c in fast_staged:
            self.assertEqual(Path(c["external_blobs_dir"]).resolve(), (cache / "blobs").resolve())
            self.assertEqual(Path(c["external_metric_cache_dir"]).resolve(), (cache / "metric_cache").resolve())

    def test_partial_cache_resume_blobs_only_and_corrupt_metric_cache_recovery(self):
        cache = self.work / "partial_cache"
        stage = self.work / "stage_partial"
        eval1 = self.work / "eval_partial_1"
        eval2 = self.work / "eval_partial_2"

        # Pre-populate partial cache simulating a crash mid-metric-caching:
        #   - logA: complete (blobs + metric_cache)
        #   - logB: blobs complete, metric_cache CORRUPT (truncated XZ!)
        #   - logC: completely absent
        for log_name, rels in (("logA", self.log_to_req_files["logA"]), ("logB", self.log_to_req_files["logB"])):
            for rel in rels:
                p = cache / "blobs" / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"cached-blob-data-" + log_name.encode("utf-8"))
        for tok in self.log_to_tokens["logA"]:
            _write_valid_metric_cache_pkl(cache / "metric_cache", "logA", tok)
        # Corrupt logB metric_cache.pkl
        corrupt_p = utils.metric_cache_pkl_path(cache / "metric_cache", "logB", "tok_b0")
        corrupt_p.parent.mkdir(parents=True, exist_ok=True)
        corrupt_p.write_bytes(b"CORRUPT_NOT_XZ_DATA_" * 4)

        # Pre-seed shard_state.json so Shard 0 (logA, logB) is known and should NOT be downloaded!
        stage.mkdir(parents=True)
        (stage / "shard_state.json").write_text(
            json.dumps({"schema": 1, "shards": {"0": {"logs": ["logA", "logB"]}}}),
            encoding="utf-8",
        )
        # Hard-fail Shard 0 HTTP routes to prove Shard 0 is never touched!
        self.srv.fail_paths["/s1/camera_0.tgz"] = 500
        self.srv.fail_paths["/s1/lidar_0.tgz"] = 500

        summary = self._run_multi_cmd(
            [
                "--target", f"ep49::{self.ckpt1}::{eval1}",
                "--target", f"step146300::{self.ckpt2}::{eval2}",
            ],
            stage,
            extra_args=["--persist-cache-dir", str(cache)],
        )
        self.assertTrue(summary["cache_manifest_sealed"])
        self.assertEqual(self.srv.head_counts.get("/s1/camera_0.tgz", 0), 0)
        self.assertEqual(self.srv.head_counts.get("/s1/lidar_0.tgz", 0), 0)
        self.assertEqual(self.srv.head_counts.get("/s1/camera_1.tgz", 0), 1)
        self.assertEqual(self.srv.head_counts.get("/s1/lidar_1.tgz", 0), 1)

        # run_metric_caching.py ran FIRST for ONLY [logB] (0 downloads), THEN for [logC]; NEVER for logA!
        metric_calls = [
            json.loads(line) for line in self.metric_calls_log.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual([m["logs"] for m in metric_calls], [["logB"], ["logC"]])
        self.assertTrue((cache / "cache_manifest.json").is_file())

    def test_use_cache_dir_strict_readonly_offline_enforcement_and_relocated_cache(self):
        # 1. Build a complete permanent cache first
        cache = self.work / "sealed_cache"
        self._run_multi_cmd(
            ["--target", f"ep49::{self.ckpt1}::{self.work / 'seed_eval'}"],
            self.work / "seed_stage",
            extra_args=["--persist-cache-dir", str(cache)],
        )
        self.assertTrue((cache / "cache_manifest.json").is_file())

        # 2. Disable ALL network routes and enforce OS-level read-only permissions (0555/0444) on cache!
        for path in ("/s1/camera_0.tgz", "/s1/lidar_0.tgz", "/s1/camera_1.tgz", "/s1/lidar_1.tgz"):
            self.srv.fail_paths[path] = 500
        with self.srv.lock:
            self.srv.head_counts.clear()
            self.srv.get_counts.clear()
        self.metric_calls_log.write_text("", encoding="utf-8")
        self.child_calls_log.write_text("", encoding="utf-8")

        relocated = self.work / "relocated_cache"
        shutil.copytree(cache, relocated)
        self._chmod_tree_readonly(cache)
        self._chmod_tree_readonly(relocated)

        # 3. Strictly offline --use-cache-dir succeeds with 0 HTTP, 0 caching, 0 writes to cache!
        eval_ro1 = self.work / "eval_ro1"
        eval_ro2 = self.work / "eval_ro2"
        stage_ro = self.work / "stage_ro"
        res_ro = self._run_multi_cmd(
            [
                "--target", f"v1b::{self.ckpt3}::{eval_ro1}",
                "--target", f"v1c::{self.ckpt4}::{eval_ro2}",
            ],
            stage_ro,
            extra_args=["--use-cache-dir", str(cache)],
        )
        self.assertEqual(res_ro["mode"], "full")
        self.assertEqual(Path(res_ro["use_cache_dir"]).resolve(), cache.resolve())
        self.assertEqual(sum(self.srv.head_counts.values()), 0)
        self.assertEqual(sum(self.srv.get_counts.values()), 0)
        self.assertEqual(self.metric_calls_log.read_text(encoding="utf-8").strip(), "")
        ro_calls = [
            json.loads(line) for line in self.child_calls_log.read_text(encoding="utf-8").splitlines()
        ]
        ro_staged = [c for c in ro_calls if not c["check_only"] and not c["finalize_only"]]
        self.assertEqual(len(ro_staged), 2)
        for c in ro_staged:
            self.assertEqual(Path(c["external_metric_cache_dir"]).resolve(), (cache / "metric_cache").resolve())

        # 4. Relocated read-only cache (stale absolute paths inside CSV) STILL succeeds with 0 writes to relocated!
        eval_reloc = self.work / "eval_reloc"
        stage_reloc = self.work / "stage_reloc"
        self._run_multi_cmd(
            ["--target", f"v1b::{self.ckpt3}::{eval_reloc}"],
            stage_reloc,
            extra_args=["--use-cache-dir", str(relocated)],
        )
        self.assertTrue((eval_reloc / "final_summary.json").is_file())
        self.assertEqual(sum(self.srv.head_counts.values()), 0)

        # 5. Missing/corrupt file in --use-cache-dir -> HARD REFUSE with 0 HTTP calls!
        broken_cache = self.work / "broken_use_cache"
        shutil.copytree(cache, broken_cache)
        for p in [broken_cache, *broken_cache.rglob("*")]:
            os.chmod(p, 0o644 if p.is_file() else 0o755)
        (broken_cache / "blobs" / "logC" / "CAM_F0" / "c.jpg").write_bytes(b"")
        with self.assertRaisesRegex(RuntimeError, "offline mode refuses downloads"):
            self._run_multi_cmd(
                ["--target", f"v1b::{self.ckpt3}::{self.work / 'eval_broken_use'}"],
                self.work / "stage_broken_use",
                extra_args=["--use-cache-dir", str(broken_cache)],
            )
        self.assertEqual(sum(self.srv.head_counts.values()), 0)

        # 6. Mismatched scoring_config_sha256 in cache_manifest.json -> HARD REFUSE!
        bad_manifest_cache = self.work / "bad_manifest_cache"
        shutil.copytree(cache, bad_manifest_cache)
        for p in [bad_manifest_cache, *bad_manifest_cache.rglob("*")]:
            os.chmod(p, 0o644 if p.is_file() else 0o755)
        mf = json.loads((bad_manifest_cache / "cache_manifest.json").read_text(encoding="utf-8"))
        mf["scoring_config_sha256"] = "deadbeef-wrong-scoring-sha"
        (bad_manifest_cache / "cache_manifest.json").write_text(json.dumps(mf), encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "scoring_config_sha256 mismatch"):
            self._run_multi_cmd(
                ["--target", f"v1b::{self.ckpt3}::{self.work / 'eval_bad_mf'}"],
                self.work / "stage_bad_mf",
                extra_args=["--use-cache-dir", str(bad_manifest_cache)],
            )

    def test_verify_cache_only_standalone_zero_gpu_pass_and_fail_cli_exit_codes(self):
        # 1. Build a complete cache then delete cache_manifest.json to test standalone sealing!
        cache = self.work / "audit_cache"
        self._run_multi_cmd(
            ["--target", f"ep49::{self.ckpt1}::{self.work / 'audit_seed_eval'}"],
            self.work / "audit_seed_stage",
            extra_args=["--persist-cache-dir", str(cache)],
        )
        (cache / "cache_manifest.json").unlink()
        self.child_calls_log.write_text("", encoding="utf-8")

        # 2. Run CLI subprocess with ZERO --target and ZERO --stage-dir -> PASS (exit 0) + seals manifest!
        cmd_pass = [
            sys.executable,
            "-B",
            str(ORIG_RUN / "eval_navtest_multi.py"),
            "--verify-cache-only",
            "--persist-cache-dir", str(cache),
            "--rfworld-repo", str(self.fake_rfworld),
            "--data-root", str(self.fake_data),
            "--safety-script", str(self.work / "no_safety.sh"),
            "--eval-script", str(self.fake_eval_script),
        ]
        proc_pass = subprocess.run(cmd_pass, capture_output=True, text=True, check=False)
        self.assertEqual(proc_pass.returncode, 0, msg=f"stderr={proc_pass.stderr}\nstdout={proc_pass.stdout}")
        report_pass = json.loads(proc_pass.stdout)
        self.assertEqual(report_pass["status"], "PASS")
        self.assertEqual(report_pass["total_logs"], 3)
        self.assertEqual(report_pass["total_tokens"], 6)
        self.assertEqual(report_pass["missing_blob_logs_count"], 0)
        self.assertEqual(report_pass["missing_metric_cache_logs_count"], 0)
        self.assertTrue(report_pass["manifest_sealed"])
        self.assertTrue((cache / "cache_manifest.json").is_file())

        # Verify zero-GPU enforcement (CUDA_VISIBLE_DEVICES="") on manifest dump child
        calls = [
            json.loads(line) for line in self.child_calls_log.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["cuda_visible_devices"], "")
        self.assertIsNone(calls[0]["checkpoint"])

        # 3. Read-only --verify-cache-only --use-cache-dir on OS-enforced read-only cache -> PASS (exit 0), 0 writes!
        cmd_ro = [
            sys.executable,
            "-B",
            str(ORIG_RUN / "eval_navtest_multi.py"),
            "--verify-cache-only",
            "--use-cache-dir", str(cache),
            "--rfworld-repo", str(self.fake_rfworld),
            "--data-root", str(self.fake_data),
            "--safety-script", str(self.work / "no_safety.sh"),
            "--eval-script", str(self.fake_eval_script),
        ]
        # Temporarily chmod cache tree read-only to prove OS-level 0 writes
        all_cache_paths = sorted(cache.rglob("*"), key=lambda p: len(p.parts), reverse=True)
        for p in all_cache_paths:
            os.chmod(p, 0o444 if p.is_file() else 0o555)
        os.chmod(cache, 0o555)
        try:
            proc_ro = subprocess.run(cmd_ro, capture_output=True, text=True, check=False)
        finally:
            os.chmod(cache, 0o755)
            for p in sorted(cache.rglob("*"), key=lambda x: len(x.parts)):
                os.chmod(p, 0o644 if p.is_file() else 0o755)
        self.assertEqual(proc_ro.returncode, 0, msg=f"stderr={proc_ro.stderr}\nstdout={proc_ro.stdout}")
        report_ro = json.loads(proc_ro.stdout)
        self.assertEqual(report_ro["status"], "PASS")
        self.assertTrue(report_ro["read_only"])
        self.assertTrue(report_ro["manifest_valid"])

        # 3b. Relocated cache with stale absolute paths in metadata CSV:
        #     --use-cache-dir flags metadata_csv_valid=False; --persist-cache-dir heals CSV & passes!
        reloc_audit = self.work / "reloc_audit_cache"
        shutil.copytree(cache, reloc_audit)
        proc_reloc_ro = subprocess.run(
            [
                sys.executable, "-B", str(ORIG_RUN / "eval_navtest_multi.py"),
                "--verify-cache-only", "--use-cache-dir", str(reloc_audit),
                "--rfworld-repo", str(self.fake_rfworld),
                "--data-root", str(self.fake_data),
                "--safety-script", str(self.work / "no_safety.sh"),
                "--eval-script", str(self.fake_eval_script),
            ],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc_reloc_ro.returncode, 1)
        self.assertFalse(json.loads(proc_reloc_ro.stdout)["metadata_csv_valid"])

        proc_reloc_heal = subprocess.run(
            [
                sys.executable, "-B", str(ORIG_RUN / "eval_navtest_multi.py"),
                "--verify-cache-only", "--persist-cache-dir", str(reloc_audit),
                "--rfworld-repo", str(self.fake_rfworld),
                "--data-root", str(self.fake_data),
                "--safety-script", str(self.work / "no_safety.sh"),
                "--eval-script", str(self.fake_eval_script),
            ],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc_reloc_heal.returncode, 0, msg=proc_reloc_heal.stdout)
        self.assertTrue(json.loads(proc_reloc_heal.stdout)["metadata_csv_valid"])

        # 4. Corrupt one blob and one metric_cache.pkl -> CLI exits 1, FAIL JSON with exact missing counts, NO manifest sealed!
        (cache / "cache_manifest.json").unlink()
        (cache / "blobs" / "logA" / "CAM_F0" / "a.jpg").unlink()
        utils.metric_cache_pkl_path(cache / "metric_cache", "logB", "tok_b1").write_bytes(b"bad")
        proc_fail = subprocess.run(cmd_pass, capture_output=True, text=True, check=False)
        self.assertEqual(proc_fail.returncode, 1)
        report_fail = json.loads(proc_fail.stdout)
        self.assertEqual(report_fail["status"], "FAIL")
        self.assertEqual(report_fail["missing_blob_logs_count"], 1)
        self.assertEqual(report_fail["missing_metric_cache_logs_count"], 1)
        self.assertIn("logA", report_fail["missing_blob_logs"])
        self.assertIn("logB", report_fail["missing_metric_cache_logs"])
        self.assertFalse(report_fail["manifest_sealed"])
        self.assertFalse((cache / "cache_manifest.json").exists())

    def test_persist_cache_enforces_25_gib_disk_safety_floor_before_shards(self):
        class FakeStatVfs:
            def __init__(self, gib: float) -> None:
                self.f_frsize = 4096
                self.f_bavail = int((gib * (1024 ** 3)) // self.f_frsize)

        real_is_dir = Path.is_dir

        def _fake_is_dir(p: Path) -> bool:
            if str(p) == "/mnt/e":
                return True
            if str(p) == "/mnt/c":
                return False
            return real_is_dir(p)

        cache = self.work / "disk_floor_cache"
        with patch.object(Path, "is_dir", autospec=True, side_effect=_fake_is_dir), \
                patch.object(os, "statvfs", return_value=FakeStatVfs(20.0)):
            with self.assertRaisesRegex(RuntimeError, "25.00 GiB"):
                self._run_multi_cmd(
                    ["--target", f"ep49::{self.ckpt1}::{self.work / 'eval_floor_fail'}"],
                    self.work / "stage_floor_fail",
                    extra_args=["--persist-cache-dir", str(cache)],
                )
            # Zero bytes downloaded before guard tripped!
            self.assertEqual(sum(self.srv.head_counts.values()), 0)

            # Explicit --min-e-free-gib 18 allows 20 GiB free to proceed
            res_override = self._run_multi_cmd(
                ["--target", f"ep49::{self.ckpt1}::{self.work / 'eval_floor_ok'}"],
                self.work / "stage_floor_ok",
                extra_args=["--persist-cache-dir", str(cache), "--min-e-free-gib", "18"],
            )
            self.assertEqual(res_override["min_e_free_gib"], 18.0)
            self.assertTrue(res_override["cache_manifest_sealed"])

    def test_persist_cache_max_logs_never_seals_and_disjoint_target_blobs_only_resume(self):
        # 1. Fresh --persist-cache-dir + --max-logs 1 MUST NOT seal cache_manifest.json
        cache_dry = self.work / "dry_persist_cache"
        eval_dry1 = self.work / "eval_dry_p1"
        eval_dry2 = self.work / "eval_dry_p2"
        res_dry = self._run_multi_cmd(
            [
                "--target", f"ep49::{self.ckpt1}::{eval_dry1}",
                "--target", f"step146300::{self.ckpt2}::{eval_dry2}",
            ],
            self.work / "stage_dry_p",
            extra_args=["--persist-cache-dir", str(cache_dry), "--max-logs", "1"],
        )
        self.assertEqual(res_dry["mode"], "dryrun")
        self.assertFalse(res_dry["cache_manifest_sealed"])
        self.assertFalse((cache_dry / "cache_manifest.json").exists())
        self.assertTrue((eval_dry1 / "dryrun_summary.json").is_file())
        self.assertTrue((eval_dry2 / "dryrun_summary.json").is_file())
        self.assertFalse((eval_dry1 / "final_summary.json").exists())

        # 2. Disjoint-target partial-cache resume with --max-logs 2 (regression for starvation bug):
        #    - T1 completed {logA}, T2 completed {logB}
        #    - persist_cache_dir has logA complete, and logB + logC blobs-only (no metric_cache)
        #    - ALL HTTP routes disabled to prove 0 downloads!
        #    - T1 has shortfall=1 (cannot reuse logA!) so logB metric_cache MUST be built,
        #      T1 finishes {logA, logB}, T2 finishes {logB, logA}, and cache_manifest.json stays unsealed!
        cache_disjoint = self.work / "disjoint_cache"
        eval_t1 = self.work / "eval_disjoint_t1"
        eval_t2 = self.work / "eval_disjoint_t2"
        stage_disjoint = self.work / "stage_disjoint"

        for log_name, rels in self.log_to_req_files.items():
            for rel in rels:
                bp = cache_disjoint / "blobs" / rel
                bp.parent.mkdir(parents=True, exist_ok=True)
                bp.write_bytes(b"cached-blob-" + log_name.encode("utf-8"))
        for tok in self.log_to_tokens["logA"]:
            _write_valid_metric_cache_pkl(cache_disjoint / "metric_cache", "logA", tok)

        # Bind matching --max-logs 2 evaluation_manifest.json and pre-populate disjoint completed logs
        for ckpt, eroot, done_log in (
            (self.ckpt1, eval_t1, "logA"),
            (self.ckpt2, eval_t2, "logB"),
        ):
            ident = {
                "schema": 1,
                "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                "anchor_sha256": "fake-anchor-sha",
                "candidate_counts": [1024],
                "rfworld_tree_sha256": "fake-tree-sha",
                "scoring_config_sha256": self.scoring_sha,
                "navtest_manifest_sha256": self.manifest_sha,
                "max_logs": 2,
            }
            utils.bind_eval_root_manifest_stdlib(eroot, ident)
            _write_valid_log_outputs(eroot, done_log, self.log_to_tokens[done_log], [1024], 0.9)

        for path in ("/s1/camera_0.tgz", "/s1/lidar_0.tgz", "/s1/camera_1.tgz", "/s1/lidar_1.tgz"):
            self.srv.fail_paths[path] = 500
        with self.srv.lock:
            self.srv.head_counts.clear()
            self.srv.get_counts.clear()
        self.metric_calls_log.write_text("", encoding="utf-8")

        res_disjoint = self._run_multi_cmd(
            [
                "--target", f"ep49::{self.ckpt1}::{eval_t1}",
                "--target", f"step146300::{self.ckpt2}::{eval_t2}",
            ],
            stage_disjoint,
            extra_args=["--persist-cache-dir", str(cache_disjoint), "--max-logs", "2"],
        )
        self.assertEqual(res_disjoint["mode"], "dryrun")
        self.assertFalse(res_disjoint["cache_manifest_sealed"])
        self.assertFalse((cache_disjoint / "cache_manifest.json").exists())
        self.assertEqual(sum(self.srv.head_counts.values()), 0)
        self.assertEqual(sum(self.srv.get_counts.values()), 0)
        # Built metric_cache ONLY for logB (T1's shortfall=1), never for logA or unnecessary logC!
        metric_calls = [
            json.loads(line) for line in self.metric_calls_log.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual([m["logs"] for m in metric_calls], [["logB"]])
        self.assertEqual(res_disjoint["targets"]["ep49"]["completed_logs"], 2)
        self.assertEqual(res_disjoint["targets"]["step146300"]["completed_logs"], 2)


if __name__ == "__main__":
    unittest.main()
