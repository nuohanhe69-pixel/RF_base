"""Offline readiness & regression tests for Colab A100 warm-standby scripts.

Pure Python 3.9+ stdlib unittest (zero torch/lightning/numpy imports) so this suite runs
identically on macOS host Python and inside Server A / Colab Python 3.9 environments.
"""

from __future__ import annotations

import hashlib
import json
import os
import py_compile
import re
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ORIG_RUN = REPO_ROOT / "orig_run"
RFWORLD_DIR = REPO_ROOT / "RFWorld"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from orig_run import colab_adopt_session as adopt  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_rfworld_tree_sha256(root: Path) -> tuple:
    h = hashlib.sha256()
    entries = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in (".git", "__pycache__") or part.endswith(".egg-info") for part in rel.parts):
            continue
        if p.suffix in (".pyc", ".pyo") or p.name == ".DS_Store":
            continue
        entries.append((rel.as_posix(), p))
    entries.sort(key=lambda x: x[0])
    for rel_posix, p in entries:
        h.update(f"{rel_posix}\t{_sha256_file(p)}\n".encode("utf-8"))
    return h.hexdigest(), len(entries)


def _extract_const(text: str, name: str) -> str:
    m = re.search(rf'^\s*{re.escape(name)}\s*=\s*(?:"([^"]+)"|\$\{{{re.escape(name)}:-([^}}]+)\}}|([0-9]+))', text, re.M)
    if not m:
        raise AssertionError(f"Constant {name} not found")
    return next(g for g in m.groups() if g is not None)


def _extract_shell_var(text: str, name: str) -> str:
    m = re.search(rf'^\s*{re.escape(name)}=(?:"\$\{{{re.escape(name)}:-([^}}]+)\}}"|"([^"]+)"|([0-9]+))', text, re.M)
    if not m:
        raise AssertionError(f"Shell variable {name} not found")
    return next(g for g in m.groups() if g is not None)


class TestColabAdoptSession(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sessions_file = self.root / "colab-cli" / "sessions.json"

    def _make_fake_colab(self, script_body: str) -> Path:
        p = self.root / "fake_colab"
        p.write_text("#!/usr/bin/env python3\n" + script_body, encoding="utf-8")
        p.chmod(0o755)
        return p

    def test_atomic_0600_write_preserves_other_sessions_and_sets_null_expiry(self):
        existing = {
            "other-gpu": {
                "name": "other-gpu",
                "token": "tok-old",
                "url": "https://other.example",
                "endpoint": "m-s-existing12345",
                "token_expires_at": "2099-01-01T00:00:00Z",
                "variant": "GPU",
                "accelerator": "L4",
                "machine_shape": "STANDARD",
            }
        }
        adopt.atomic_write_sessions_file(self.sessions_file, existing)
        entry = adopt.adopt_into_sessions_file(
            self.sessions_file,
            name="colab-a100",
            endpoint="m-s-ase1a5-15fs1cpz0vcsp",
            accelerator="A100",
            machine_shape="High-RAM",
        )
        self.assertEqual(stat.S_IMODE(self.sessions_file.stat().st_mode), 0o600)
        self.assertIsNone(entry["token_expires_at"])
        self.assertEqual(entry["machine_shape"], "HIGH_RAM")
        self.assertEqual(entry["variant"], "GPU")
        self.assertEqual(entry["accelerator"], "A100")

        loaded = json.loads(self.sessions_file.read_text(encoding="utf-8"))
        self.assertIn("other-gpu", loaded)
        self.assertEqual(loaded["other-gpu"]["endpoint"], "m-s-existing12345")
        self.assertIn("colab-a100", loaded)
        self.assertIsNone(loaded["colab-a100"]["token_expires_at"])
        self.assertEqual(loaded["colab-a100"]["endpoint"], "m-s-ase1a5-15fs1cpz0vcsp")

        # No stray atomic tmp files left behind.
        leftovers = [p.name for p in self.sessions_file.parent.iterdir() if p.name.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    def test_rejects_missing_or_malformed_endpoints(self):
        for bad in ("", "   ", "abc123", "http://m-s-abc123", "m-s-1", "m-s-bad space"):
            with self.assertRaises(ValueError):
                adopt.validate_endpoint(bad)
        rc = adopt.main(
            [
                "--endpoint",
                "not-a-valid-endpoint",
                "--sessions-file",
                str(self.sessions_file),
                "--skip-refresh",
                "--skip-probe",
            ]
        )
        self.assertEqual(rc, adopt.EXIT_ERROR)
        self.assertFalse(self.sessions_file.exists())

    def test_check_only_guard_prevents_cpu_autocreate_trap(self):
        # Missing file -> blocked
        rc = adopt.main(["--check-only", "--sessions-file", str(self.sessions_file), "--session", "colab-a100"])
        self.assertEqual(rc, adopt.EXIT_GUARD_BLOCKED)

        # Empty sessions.json -> blocked with CPU trap reason
        adopt.atomic_write_sessions_file(self.sessions_file, {})
        ok, report = adopt.check_session_guard(self.sessions_file, session_name="colab-a100")
        self.assertFalse(ok)
        self.assertIn("_auto_create_session(gpu=None)", report["reason"])

        # Wrong accelerator (CPU/NONE) -> blocked
        adopt.adopt_into_sessions_file(
            self.sessions_file,
            name="colab-a100",
            endpoint="m-s-cpu999999",
            accelerator="CPU",
        )
        ok, report = adopt.check_session_guard(self.sessions_file, session_name="colab-a100")
        self.assertFalse(ok)
        self.assertIn("accelerator", report["reason"])

        # Valid A100 entry -> passes
        adopt.adopt_into_sessions_file(
            self.sessions_file,
            name="colab-a100",
            endpoint="m-s-a100valid999",
            accelerator="A100",
            machine_shape="STANDARD",
        )
        rc = adopt.main(["--check-only", "--sessions-file", str(self.sessions_file), "--session", "colab-a100"])
        self.assertEqual(rc, adopt.EXIT_OK)

        # Overly permissive mode -> blocked
        self.sessions_file.chmod(0o644)
        rc = adopt.main(["--check-only", "--sessions-file", str(self.sessions_file), "--session", "colab-a100"])
        self.assertEqual(rc, adopt.EXIT_GUARD_BLOCKED)

    def test_parse_sessions_and_end_to_end_refresh_ssh_ok_and_404(self):
        sample_out = (
            "[?] m-s-cpu00001 | Hardware: CPU | Shape: Standard | Variant: DEFAULT\n"
            "[?] m-s-a100xyz789 | Hardware: A100 | Shape: High-RAM | Variant: GPU\n"
        )
        recs = adopt.parse_colab_sessions_output(sample_out)
        self.assertEqual(len(recs), 2)
        picked = adopt.select_session_from_records(recs, session_name="colab-a100", expected_accelerator="A100")
        self.assertEqual(picked["endpoint"], "m-s-a100xyz789")
        self.assertEqual(picked["machine_shape"], "HIGH_RAM")

        # Fake colab CLI simulating sessions + status credential refresh + SSH OK or HTTP 404
        fake_colab = self._make_fake_colab(
            """
import json, os, sys
args = sys.argv[1:]
cfg = None
if args and args[0] == "--config":
    cfg = args[1]
    args = args[2:]
sub = args[0]
if sub == "sessions":
    print("[?] m-s-a100xyz789 | Hardware: A100 | Shape: High-RAM | Variant: GPU")
    sys.exit(0)
if sub == "status":
    with open(cfg, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["colab-a100"]["token_expires_at"] is None
    data["colab-a100"]["token"] = "fresh-proxy-token"
    data["colab-a100"]["url"] = "https://mock-proxy.colab.test"
    data["colab-a100"]["token_expires_at"] = "2099-01-01T00:00:00+00:00"
    with open(cfg, "w", encoding="utf-8") as f:
        json.dump(data, f)
    print("[colab-a100] m-s-a100xyz789 | Hardware: A100 | Shape: High-RAM | Variant: GPU | Status: IDLE")
    sys.exit(0)
if sub == "ssh":
    assert os.environ.get("https_proxy") == "http://127.0.0.1:7893"
    if os.environ.get("FAKE_SSH_MODE") == "404":
        print("Endpoint not found (HTTP 404): this runtime does not expose the /colab/ssh endpoint.", file=sys.stderr)
        sys.exit(1)
    print("NVIDIA A100-SXM4-40GB, 8.0, 40960 MiB")
    sys.exit(0)
sys.exit(99)
"""
        )

        # Case 1: SSH OK
        rc_ok = adopt.main(
            [
                "--colab-bin",
                str(fake_colab),
                "--sessions-file",
                str(self.sessions_file),
                "--proxy",
                "http://127.0.0.1:7893",
            ]
        )
        self.assertEqual(rc_ok, adopt.EXIT_OK)
        saved = json.loads(self.sessions_file.read_text(encoding="utf-8"))["colab-a100"]
        self.assertEqual(saved["token"], "fresh-proxy-token")
        self.assertEqual(saved["url"], "https://mock-proxy.colab.test")

        # Case 2: HTTP 404 on /colab/ssh cleanly classified as EXIT_SSH_HTTP_404
        old_mode = os.environ.get("FAKE_SSH_MODE")
        os.environ["FAKE_SSH_MODE"] = "404"
        try:
            rc_404 = adopt.main(
                [
                    "--colab-bin",
                    str(fake_colab),
                    "--sessions-file",
                    str(self.sessions_file),
                    "--proxy",
                    "http://127.0.0.1:7893",
                ]
            )
        finally:
            if old_mode is None:
                os.environ.pop("FAKE_SSH_MODE", None)
            else:
                os.environ["FAKE_SSH_MODE"] = old_mode
        self.assertEqual(rc_404, adopt.EXIT_SSH_HTTP_404)

    def test_empty_proxy_env_falls_back_to_default_while_explicit_flag_disables(self):
        saved_env = {k: os.environ.get(k) for k in ("https_proxy", "http_proxy")}
        os.environ["https_proxy"] = ""
        os.environ["http_proxy"] = ""
        try:
            ns_default = adopt.build_parser().parse_args([])
            self.assertEqual(ns_default.proxy, adopt.DEFAULT_PROXY)
            ns_disabled = adopt.build_parser().parse_args(["--proxy", ""])
            self.assertEqual(ns_disabled.proxy, "")
            env_disabled = adopt.build_colab_env(ns_disabled.proxy)
            self.assertNotIn("https_proxy", env_disabled)
            self.assertNotIn("http_proxy", env_disabled)
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


class TestColabSyncCheckpoints(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sync_script = ORIG_RUN / "colab_sync_checkpoints.sh"

    def _run_sync(self, args, env_extra=None):
        env = os.environ.copy()
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            ["bash", str(self.sync_script), *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def _write_snapshot_pair(self, ckpt_dir: Path, payload: bytes, step: int = 146300, tamper_meta: bool = False):
        ckpt = ckpt_dir / f"weights-snapshot-step={step}.ckpt"
        meta_p = ckpt_dir / f"weights-snapshot-step={step}.meta.json"
        ckpt.write_bytes(payload)
        meta = {
            "run_id": "test-run-001",
            "target_step": step,
            "actual_global_step": step,
            "epoch": 27,
            "bytes": len(payload),
            "sha256": "deadbeef" if tamper_meta else _sha256_file(ckpt),
        }
        meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return ckpt, meta_p

    def test_atomic_rotation_corrupt_protection_paired_snapshot_and_roundtrip(self):
        src = self.root / "colab_exp"
        dst = self.root / "durable_store"
        restored = self.root / "colab_restored"
        (src / "checkpoints").mkdir(parents=True)

        # Epoch 4 state
        (src / "checkpoints" / "weights-epoch=04-step=26600.ckpt").write_bytes(b"weights-ep04-bytes")
        (src / "checkpoints" / "last.ckpt").write_bytes(b"last-ckpt-epoch-04-valid")
        (src / "resolved_config.json").write_text('{"run_id": "r1"}\n', encoding="utf-8")
        (src / "metrics.jsonl").write_text('{"event": "train_epoch_end", "epoch": 4}\n', encoding="utf-8")
        (src / "train.log").write_text("epoch 4 done\n", encoding="utf-8")

        res1 = self._run_sync(["--mode", "drive-mount-push", "--local-dir", str(src), "--remote-dir", str(dst)])
        self.assertEqual(res1.returncode, 0, msg=res1.stderr + res1.stdout)
        self.assertEqual((dst / "checkpoints" / "last.ckpt").read_bytes(), b"last-ckpt-epoch-04-valid")
        self.assertFalse((dst / "checkpoints" / "last.ckpt.prev").exists())

        # Epoch 5 update -> rotates ep04 to last.ckpt.prev and promotes ep05 to last.ckpt
        (src / "checkpoints" / "last.ckpt").write_bytes(b"last-ckpt-epoch-05-valid")
        res2 = self._run_sync(["--mode", "drive-mount-push", "--local-dir", str(src), "--remote-dir", str(dst)])
        self.assertEqual(res2.returncode, 0, msg=res2.stderr + res2.stdout)
        self.assertEqual((dst / "checkpoints" / "last.ckpt").read_bytes(), b"last-ckpt-epoch-05-valid")
        self.assertEqual((dst / "checkpoints" / "last.ckpt.prev").read_bytes(), b"last-ckpt-epoch-04-valid")

        # Idempotent re-run must NOT clobber last.ckpt.prev with ep05
        res2_dup = self._run_sync(["--mode", "drive-mount-push", "--local-dir", str(src), "--remote-dir", str(dst)])
        self.assertEqual(res2_dup.returncode, 0, msg=res2_dup.stderr + res2_dup.stdout)
        self.assertEqual((dst / "checkpoints" / "last.ckpt").read_bytes(), b"last-ckpt-epoch-05-valid")
        self.assertEqual((dst / "checkpoints" / "last.ckpt.prev").read_bytes(), b"last-ckpt-epoch-04-valid")

        # Corrupted transfer of Epoch 6 last.ckpt must fail & leave ep05 last.ckpt and ep04 last.ckpt.prev intact!
        (src / "checkpoints" / "last.ckpt").write_bytes(b"last-ckpt-epoch-06-valid")
        corrupt_cp = self.root / "corrupt_cp.sh"
        corrupt_cp.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "if [[ \"$2\" == *last.ckpt.new ]]; then\n"
            "  printf 'CORRUPTED_BYTES' > \"$2\"\n"
            "else\n"
            "  cp -p \"$1\" \"$2\"\n"
            "fi\n",
            encoding="utf-8",
        )
        corrupt_cp.chmod(0o755)
        res_corrupt = self._run_sync(
            ["--mode", "drive-mount-push", "--local-dir", str(src), "--remote-dir", str(dst)],
            env_extra={"SYNC_COPY_CMD": str(corrupt_cp)},
        )
        self.assertNotEqual(res_corrupt.returncode, 0)
        self.assertFalse((dst / "checkpoints" / "last.ckpt.new").exists())
        self.assertEqual((dst / "checkpoints" / "last.ckpt").read_bytes(), b"last-ckpt-epoch-05-valid")
        self.assertEqual((dst / "checkpoints" / "last.ckpt.prev").read_bytes(), b"last-ckpt-epoch-04-valid")

        # Orphaned step-146300 .ckpt without .meta.json must abort!
        orphan = src / "checkpoints" / "weights-snapshot-step=146300.ckpt"
        orphan.write_bytes(b"step-146300-weights")
        res_orphan = self._run_sync(["--mode", "drive-mount-push", "--local-dir", str(src), "--remote-dir", str(dst)])
        self.assertNotEqual(res_orphan.returncode, 0)
        self.assertIn("Incomplete", res_orphan.stderr)

        # Mismatched .meta.json hash must abort!
        self._write_snapshot_pair(src / "checkpoints", b"step-146300-weights", tamper_meta=True)
        res_tamper = self._run_sync(["--mode", "drive-mount-push", "--local-dir", str(src), "--remote-dir", str(dst)])
        self.assertNotEqual(res_tamper.returncode, 0)
        self.assertIn("SHA-256 mismatch", res_tamper.stderr)

        # Valid paired step-146300 snapshot + Epoch 6 last.ckpt pushes cleanly
        self._write_snapshot_pair(src / "checkpoints", b"step-146300-weights", tamper_meta=False)
        res_good = self._run_sync(["--mode", "drive-mount-push", "--local-dir", str(src), "--remote-dir", str(dst)])
        self.assertEqual(res_good.returncode, 0, msg=res_good.stderr + res_good.stdout)
        self.assertEqual((dst / "checkpoints" / "last.ckpt").read_bytes(), b"last-ckpt-epoch-06-valid")
        self.assertEqual((dst / "checkpoints" / "last.ckpt.prev").read_bytes(), b"last-ckpt-epoch-05-valid")
        self.assertEqual((dst / "checkpoints" / "weights-snapshot-step=146300.ckpt").read_bytes(), b"step-146300-weights")

        # Roundtrip pull into clean session-2 directory matches byte-for-byte
        res_pull = self._run_sync(["--mode", "drive-mount-pull", "--local-dir", str(restored), "--remote-dir", str(dst)])
        self.assertEqual(res_pull.returncode, 0, msg=res_pull.stderr + res_pull.stdout)
        for rel in (
            "checkpoints/weights-epoch=04-step=26600.ckpt",
            "checkpoints/weights-snapshot-step=146300.ckpt",
            "checkpoints/weights-snapshot-step=146300.meta.json",
            "checkpoints/last.ckpt",
            "resolved_config.json",
            "metrics.jsonl",
            "train.log",
        ):
            self.assertEqual(
                _sha256_file(restored / rel),
                _sha256_file(src / rel),
                msg=f"Roundtrip SHA-256 mismatch for {rel}",
            )

    def test_ssh_pull_refuses_when_session_missing_from_sessions_json(self):
        empty_sessions = self.root / "empty_sessions.json"
        adopt.atomic_write_sessions_file(empty_sessions, {})
        res = self._run_sync(
            [
                "--mode",
                "ssh-pull",
                "--ssh-host",
                "colab-a100",
                "--sessions-file",
                str(empty_sessions),
                "--local-dir",
                str(self.root / "out"),
            ]
        )
        self.assertEqual(res.returncode, adopt.EXIT_GUARD_BLOCKED)
        self.assertIn("_auto_create_session(gpu=None)", res.stdout + res.stderr)

    def test_rclone_section_isolation_native_sha256_and_pull_skip(self):
        # 2-section INI: [gdrive_rfw_rw] (RW, with % in token) immediately followed by [gdrive_rfw] (readonly)
        multi_conf = self.root / "rclone_multi.conf"
        multi_conf.write_text(
            "[gdrive_rfw_rw]\n"
            "type = drive\n"
            "scope = drive.file\n"
            "token = {\"access_token\":\"tok%20abc\"}\n\n"
            "[gdrive_rfw]\n"
            "type = drive\n"
            "scope = drive.readonly\n"
            "token = {\"access_token\":\"ro%20xyz\"}\n",
            encoding="utf-8",
        )
        multi_conf.chmod(0o600)

        mock_store = self.root / "mock_remote"
        mock_store.mkdir()
        call_log = self.root / "rclone_calls.log"
        fake_rclone = self.root / "fake_rclone.py"
        fake_rclone.write_text(
            "#!/usr/bin/env python3\n"
            "import hashlib, os, shutil, sys\n"
            "from pathlib import Path\n"
            "store = Path(os.environ['MOCK_RCLONE_STORE'])\n"
            "log_p = Path(os.environ['MOCK_RCLONE_LOG'])\n"
            "args = sys.argv[1:]\n"
            "with log_p.open('a', encoding='utf-8') as lf:\n"
            "    lf.write(' '.join(args) + '\\n')\n"
            "def resolve_remote(spec):\n"
            "    _, rel = spec.split(':', 1)\n"
            "    return store / rel.lstrip('/')\n"
            "cmd = args[0]\n"
            "if cmd == 'listremotes':\n"
            "    print('gdrive_rfw_rw:')\n"
            "    print('gdrive_rfw:')\n"
            "    sys.exit(0)\n"
            "if cmd == 'lsl':\n"
            "    p = resolve_remote(args[1])\n"
            "    if p.is_file():\n"
            "        print(f'{p.stat().st_size} 2026-01-01 00:00:00.000000000 {p.name}')\n"
            "    sys.exit(0)\n"
            "if cmd == 'lsf':\n"
            "    p = resolve_remote(args[1])\n"
            "    if p.is_dir():\n"
            "        for child in sorted(p.iterdir()):\n"
            "            if child.is_file():\n"
            "                print(child.name)\n"
            "    sys.exit(0)\n"
            "if cmd == 'hashsum':\n"
            "    assert args[1] == 'sha256', args\n"
            "    assert '--download' not in args, f'Unexpected --download in {args}'\n"
            "    p = resolve_remote(args[2])\n"
            "    if not p.is_file():\n"
            "        sys.exit(1)\n"
            "    h = hashlib.sha256(p.read_bytes()).hexdigest()\n"
            "    print(f'{h}  {p.name}')\n"
            "    sys.exit(0)\n"
            "if cmd == 'copyto':\n"
            "    src_s, dst_s = args[1], args[2]\n"
            "    src = resolve_remote(src_s) if ':' in src_s else Path(src_s)\n"
            "    dst = resolve_remote(dst_s) if ':' in dst_s else Path(dst_s)\n"
            "    dst.parent.mkdir(parents=True, exist_ok=True)\n"
            "    shutil.copy2(src, dst)\n"
            "    sys.exit(0)\n"
            "if cmd == 'moveto':\n"
            "    src = resolve_remote(args[1])\n"
            "    dst = resolve_remote(args[2])\n"
            "    dst.parent.mkdir(parents=True, exist_ok=True)\n"
            "    src.replace(dst)\n"
            "    sys.exit(0)\n"
            "if cmd == 'deletefile':\n"
            "    p = resolve_remote(args[1])\n"
            "    if p.exists():\n"
            "        p.unlink()\n"
            "    sys.exit(0)\n"
            "sys.exit(99)\n",
            encoding="utf-8",
        )
        fake_rclone.chmod(0o755)
        rclone_env = {
            "RCLONE_BIN": str(fake_rclone),
            "MOCK_RCLONE_STORE": str(mock_store),
            "MOCK_RCLONE_LOG": str(call_log),
        }

        # 1. Readonly remote [gdrive_rfw] must STILL be rejected on rclone-push
        res_ro = self._run_sync(
            [
                "--mode",
                "rclone-push",
                "--local-dir",
                str(self.root),
                "--rclone-config",
                str(multi_conf),
                "--remote-target",
                "gdrive_rfw:rfworld_research/colab_runs/test",
            ],
            env_extra=rclone_env,
        )
        self.assertNotEqual(res_ro.returncode, 0)
        self.assertIn("drive.readonly", res_ro.stderr)

        # 2. RW remote [gdrive_rfw_rw] followed by [gdrive_rfw] must NOT suffer INI section bleed
        src = self.root / "rclone_src"
        (src / "checkpoints").mkdir(parents=True)
        (src / "checkpoints" / "weights-epoch=04-step=26600.ckpt").write_bytes(b"rc-weights-ep4")
        (src / "checkpoints" / "last.ckpt").write_bytes(b"rc-last-ep4")
        (src / "resolved_config.json").write_text('{"run_id": "rc1"}\n', encoding="utf-8")
        (src / "metrics.jsonl").write_text('{"event": "train_epoch_end", "epoch": 4}\n', encoding="utf-8")

        res_rw = self._run_sync(
            [
                "--mode",
                "rclone-push",
                "--local-dir",
                str(src),
                "--rclone-config",
                str(multi_conf),
                "--remote-target",
                "gdrive_rfw_rw:rfworld_research/colab_runs/run1",
            ],
            env_extra=rclone_env,
        )
        self.assertEqual(res_rw.returncode, 0, msg=res_rw.stderr + res_rw.stdout)
        calls_push = call_log.read_text(encoding="utf-8")
        self.assertIn("hashsum sha256", calls_push)
        self.assertNotIn("--download", calls_push)

        # 3. rclone-pull into fresh dir pulls all files; second rclone-pull skips all via native SHA-256
        dst = self.root / "rclone_dst"
        res_pull1 = self._run_sync(
            [
                "--mode",
                "rclone-pull",
                "--local-dir",
                str(dst),
                "--rclone-config",
                str(multi_conf),
                "--remote-target",
                "gdrive_rfw_rw:rfworld_research/colab_runs/run1",
            ],
            env_extra=rclone_env,
        )
        self.assertEqual(res_pull1.returncode, 0, msg=res_pull1.stderr + res_pull1.stdout)
        self.assertEqual((dst / "checkpoints" / "last.ckpt").read_bytes(), b"rc-last-ep4")

        call_log.write_text("", encoding="utf-8")
        res_pull2 = self._run_sync(
            [
                "--mode",
                "rclone-pull",
                "--local-dir",
                str(dst),
                "--rclone-config",
                str(multi_conf),
                "--remote-target",
                "gdrive_rfw_rw:rfworld_research/colab_runs/run1",
            ],
            env_extra=rclone_env,
        )
        self.assertEqual(res_pull2.returncode, 0, msg=res_pull2.stderr + res_pull2.stdout)
        self.assertNotIn("copyto", call_log.read_text(encoding="utf-8"))
        self.assertIn("already verified locally", res_pull2.stdout)

    def test_bootstrap_tarball_unpack_handles_rfworld_and_dot_rfworld_prefixes(self):
        boot_script = ORIG_RUN / "colab_bootstrap_and_stage.sh"
        env_tar = os.environ.copy()
        env_tar["COPYFILE_DISABLE"] = "1"

        # Case 1: top-level `rfworld/` directory (matches live Drive env_locks/rfworld_py39_env.tar.gz)
        stage1 = self.root / "tar_stage1"
        (stage1 / "rfworld" / "bin").mkdir(parents=True)
        py1 = stage1 / "rfworld" / "bin" / "python"
        py1.write_text("#!/bin/sh\necho ok1\n", encoding="utf-8")
        py1.chmod(0o755)
        tar1 = self.root / "env1.tar.gz"
        subprocess.run(["tar", "-czf", str(tar1), "-C", str(stage1), "rfworld"], env=env_tar, check=True)

        out1 = self.root / "unpacked1"
        r1 = subprocess.run(
            ["bash", str(boot_script), "--env-dir", str(out1), "--unpack-tarball-only", str(tar1)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r1.returncode, 0, msg=r1.stderr + r1.stdout)
        self.assertTrue((out1 / "bin" / "python").is_file(), msg=f"Missing bin/python in {out1}: {r1.stdout}")
        self.assertFalse((out1 / "rfworld").exists())

        # Case 2: leading `.` + `./rfworld/` prefix
        tar2 = self.root / "env2.tar.gz"
        subprocess.run(["tar", "-czf", str(tar2), "-C", str(stage1), "./rfworld"], env=env_tar, check=True)
        out2 = self.root / "unpacked2"
        r2 = subprocess.run(
            ["bash", str(boot_script), "--env-dir", str(out2), "--unpack-tarball-only", str(tar2)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r2.returncode, 0, msg=r2.stderr + r2.stdout)
        self.assertTrue((out2 / "bin" / "python").is_file(), msg=f"Missing bin/python in {out2}: {r2.stdout}")
        self.assertFalse((out2 / "rfworld").exists())


class TestStaticParityAndHygiene(unittest.TestCase):
    def test_hardcoded_hashes_match_canonical_scripts(self):
        train_py = (ORIG_RUN / "train_rfworld_original_sharded.py").read_text(encoding="utf-8")
        ckpt_py = (ORIG_RUN / "checkpoint_checks.py").read_text(encoding="utf-8")
        pull_sh = (ORIG_RUN / "pull_core_from_drive.sh").read_text(encoding="utf-8")
        boot_sh = (ORIG_RUN / "colab_bootstrap_and_stage.sh").read_text(encoding="utf-8")
        run_colab_sh = (ORIG_RUN / "run_train_colab.sh").read_text(encoding="utf-8")

        canon_tree_sha = _extract_const(train_py, "EXPECTED_RFWORLD_TREE_SHA256")
        canon_file_cnt = _extract_const(train_py, "EXPECTED_RFWORLD_FILE_COUNT")
        canon_resnet_sha = _extract_const(train_py, "EXPECTED_RESNET34_SHA256")
        canon_anchor_sha = _extract_const(ckpt_py, "EXPECTED_ANCHOR_SHA256")
        canon_split_sha = _extract_const(train_py, "EXPECTED_SPLIT_SHA256")
        canon_proto = _extract_const(train_py, "EXPECTED_REWARD_PROTOCOL")
        canon_db_sha = _extract_const(train_py, "EXPECTED_REWARD_DB_SHA256")
        canon_manifest_sha = _extract_shell_var(pull_sh, "EXPECTED_MANIFEST_SHA")

        self.assertEqual(_extract_shell_var(pull_sh, "EXPECTED_ANCHOR_SHA"), canon_anchor_sha)
        self.assertEqual(_extract_shell_var(pull_sh, "EXPECTED_SPLIT_SHA"), canon_split_sha)
        self.assertEqual(_extract_shell_var(pull_sh, "EXPECTED_DB_SHA"), canon_db_sha)
        self.assertEqual(_extract_shell_var(pull_sh, "EXPECTED_PROTOCOL"), canon_proto)

        # colab_bootstrap_and_stage.sh parity
        self.assertEqual(_extract_shell_var(boot_sh, "EXPECTED_RFWORLD_TREE_SHA256"), canon_tree_sha)
        self.assertEqual(_extract_shell_var(boot_sh, "EXPECTED_RFWORLD_FILE_COUNT"), canon_file_cnt)
        self.assertEqual(_extract_shell_var(boot_sh, "EXPECTED_RESNET34_SHA256"), canon_resnet_sha)
        self.assertEqual(_extract_shell_var(boot_sh, "EXPECTED_ANCHOR_SHA256"), canon_anchor_sha)
        self.assertEqual(_extract_shell_var(boot_sh, "EXPECTED_SPLIT_SHA256"), canon_split_sha)
        self.assertEqual(_extract_shell_var(boot_sh, "EXPECTED_REWARD_PROTOCOL"), canon_proto)
        self.assertEqual(_extract_shell_var(boot_sh, "EXPECTED_REWARD_DB_SHA256"), canon_db_sha)
        self.assertEqual(_extract_shell_var(boot_sh, "EXPECTED_MANIFEST_SHA256"), canon_manifest_sha)
        self.assertEqual(_extract_shell_var(boot_sh, "EXPECTED_ENV_TARBALL_MD5"), "c85be52b6989d95cf1f7fe699e1cd213")
        self.assertEqual(_extract_shell_var(boot_sh, "EXPECTED_TRAIN_COUNT"), "85109")
        self.assertEqual(_extract_shell_var(boot_sh, "EXPECTED_VAL_COUNT"), "18179")
        self.assertEqual(_extract_shell_var(boot_sh, "EXPECTED_TOTAL_COUNT"), "103288")

        # run_train_colab.sh parity
        self.assertEqual(_extract_shell_var(run_colab_sh, "EXPECTED_RFWORLD_TREE_SHA256"), canon_tree_sha)
        self.assertEqual(_extract_shell_var(run_colab_sh, "EXPECTED_RESNET34_SHA256"), canon_resnet_sha)
        self.assertEqual(_extract_shell_var(run_colab_sh, "EXPECTED_ANCHOR_SHA256"), canon_anchor_sha)
        self.assertEqual(_extract_shell_var(run_colab_sh, "EXPECTED_REWARD_DB_SHA256"), canon_db_sha)
        self.assertEqual(_extract_shell_var(run_colab_sh, "SNAPSHOT_STEP"), "146300")

    def test_bash_syntax_and_py_compile(self):
        sh_files = sorted(ORIG_RUN.glob("*.sh"))
        self.assertGreaterEqual(len(sh_files), 6)
        for sh in sh_files:
            proc = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=f"bash -n failed for {sh.name}:\n{proc.stderr}")

        py_files = sorted(ORIG_RUN.glob("*.py")) + sorted((REPO_ROOT / "tests").glob("*.py"))
        with tempfile.TemporaryDirectory() as pyc_tmp:
            for idx, py in enumerate(py_files):
                py_compile.compile(str(py), cfile=os.path.join(pyc_tmp, f"{idx}_{py.stem}.pyc"), doraise=True)

    def test_colab_scripts_safety_invariants_and_no_server_a_path_leaks(self):
        colab_files = [
            ORIG_RUN / "colab_adopt_session.py",
            ORIG_RUN / "colab_bootstrap_and_stage.sh",
            ORIG_RUN / "run_train_colab.sh",
            ORIG_RUN / "colab_sync_checkpoints.sh",
        ]
        for path in colab_files:
            text = path.read_text(encoding="utf-8")
            # Exclude comment-only lines when checking for default path leaks
            code_lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
            code_body = "\n".join(code_lines)
            self.assertNotIn("/home/hnh", code_body, msg=f"Server A /home/hnh path leaked in {path.name}")
            self.assertNotIn("/mnt/d", code_body, msg=f"Server A /mnt/d path leaked in {path.name}")

        boot_sh = (ORIG_RUN / "colab_bootstrap_and_stage.sh").read_text(encoding="utf-8")
        run_sh = (ORIG_RUN / "run_train_colab.sh").read_text(encoding="utf-8")

        for name, text in (("colab_bootstrap_and_stage.sh", boot_sh), ("run_train_colab.sh", run_sh)):
            self.assertRegex(
                text,
                r"unset\s+[^\n]*PYTORCH_CUDA_ALLOC_CONF[^\n]*NVIDIA_TF32_OVERRIDE",
                msg=f"{name} must unset both PYTORCH_CUDA_ALLOC_CONF and NVIDIA_TF32_OVERRIDE",
            )
            self.assertNotIn("| head -n 1", text, msg=f"Avoid SIGPIPE under pipefail (`| head -n 1`) in {name}")

        self.assertIn("p1_rewards_shards", boot_sh)
        self.assertIn("val_metric_cache", boot_sh)
        self.assertIn("timm==0.9.16", boot_sh)
        self.assertIn("torch==2.0.1+cu118", boot_sh)
        self.assertIn("torchvision==0.15.2+cu118", boot_sh)
        self.assertIn("-m pip install", boot_sh)
        self.assertNotIn("/bin/pip", boot_sh)
        self.assertIn("ensure_rsync", boot_sh)

    def test_no_credentials_inside_repo_and_rfworld_untouched(self):
        # No rclone.conf or credential files inside RF_base
        for bad_name in ("rclone.conf", "rclone_ro.conf", "rclone_rw.conf", ".env"):
            found = list(REPO_ROOT.rglob(bad_name))
            self.assertEqual(found, [], msg=f"Credential file found inside repo: {found}")

        # RFWorld/ canonical 147-file tree SHA-256 unchanged
        sha, count = _canonical_rfworld_tree_sha256(RFWORLD_DIR)
        self.assertEqual(count, 147)
        self.assertEqual(sha, "60f0652049bfd91fd3f89618c8ed12abc40a396515f6e9f0b50f8bb3a1373576")

        if (REPO_ROOT / ".git").exists():
            tag_rc = subprocess.run(
                ["git", "rev-parse", "--verify", "refs/tags/upstream-e7435529"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            ).returncode
            if tag_rc == 0:
                diff = subprocess.check_output(
                    ["git", "diff", "upstream-e7435529", "--", "RFWorld/"],
                    cwd=str(REPO_ROOT),
                    text=True,
                ).strip()
                self.assertEqual(diff, "", msg=f"RFWorld/ differs from upstream-e7435529:\n{diff}")


if __name__ == "__main__":
    unittest.main()
