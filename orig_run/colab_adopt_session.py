#!/usr/bin/env python3
"""Safely adopt an already-allocated Google Colab A100 runtime into colab-cli.

Solves two google-colab-cli v0.8.1 operational hazards without creating any VM:
1. `ssh colab-a100` invokes `colab ssh --proxy-mode -s colab-a100`, which calls
   `_auto_create_session(gpu=None)` and silently bills a brand-new CPU VM if
   `colab-a100` is missing from `~/.config/colab-cli/sessions.json`.
2. A runtime sniped via `agy-colab-panel-sniper` (`v1beta/runtimes`) appears as
   an orphan `[?] m-s-...` in `colab sessions` and must be adopted into
   `sessions.json` with `token_expires_at: null`, refreshed via `colab status`,
   and explicitly probed for `/colab/ssh` vs HTTP 404.

Pure Python 3.9+ stdlib; runs natively on macOS and Linux with zero extra deps.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

DEFAULT_SESSIONS_FILE = Path("~/.config/colab-cli/sessions.json").expanduser()
DEFAULT_PROXY = "http://127.0.0.1:7893"
DEFAULT_NO_PROXY = "localhost,127.0.0.1,::1,.local"
DEFAULT_SESSION_NAME = "colab-a100"
DEFAULT_ACCELERATOR = "A100"
DEFAULT_PROBE_CMD = (
    "nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader "
    "&& df -h /content"
)

ENDPOINT_RE = re.compile(r"^m-s-[A-Za-z0-9][A-Za-z0-9_-]{3,}$")
SESSION_LINE_RE = re.compile(
    r"^\[(?P<name>[^\]]+)\]\s+"
    r"(?P<endpoint>m-s-[A-Za-z0-9][A-Za-z0-9_-]{3,})\s*\|\s*"
    r"Hardware:\s*(?P<hardware>[^|]+?)\s*\|\s*"
    r"Shape:\s*(?P<shape>[^|]+?)\s*\|\s*"
    r"Variant:\s*(?P<variant>[^|]+?)"
    r"(?:\s*\|\s*Status:\s*(?P<status>.+?))?\s*$"
)

# Exit codes
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_GUARD_BLOCKED = 2
EXIT_SSH_HTTP_404 = 4
EXIT_SSH_HTTP_429 = 5


def validate_endpoint(endpoint: str) -> str:
    """Validate Colab runtime endpoint format (`m-s-...`)."""
    ep = (endpoint or "").strip()
    if not ENDPOINT_RE.match(ep):
        raise ValueError(
            f"Invalid Colab endpoint {endpoint!r}; expected format 'm-s-<id>' "
            "(e.g. from `colab sessions` or agy-colab-panel connectionInfo.endpoint)."
        )
    return ep


def normalize_machine_shape(raw: str) -> str:
    """Map display labels ('High-RAM', 'Standard') or enum names to SessionState shape."""
    s = (raw or "").strip().upper().replace("-", "_")
    if s in ("HIGH_RAM", "HIGHMEM", "HIGH_MEM", "SHAPE_HIGHMEM"):
        return "HIGH_RAM"
    if s in ("STANDARD", "SHAPE_STANDARD", ""):
        return "STANDARD"
    raise ValueError(f"Unsupported machine_shape {raw!r}; expected STANDARD or HIGH_RAM.")


def normalize_accelerator(raw: str) -> str:
    """Map hardware display label ('CPU' -> 'NONE', 'a100' -> 'A100') to SessionState accelerator."""
    s = (raw or "").strip().upper()
    if s in ("CPU", "NONE", ""):
        return "NONE"
    return s


def normalize_variant(raw: str, accelerator: str) -> str:
    """Map variant label to SessionState variant ('GPU', 'TPU', 'DEFAULT')."""
    s = (raw or "").strip().upper()
    if s in ("GPU", "TPU", "DEFAULT"):
        return s
    if accelerator in ("V5E1", "V6E1"):
        return "TPU"
    if accelerator != "NONE":
        return "GPU"
    return "DEFAULT"


def parse_colab_sessions_output(output: str) -> List[Dict[str, str]]:
    """Parse `colab sessions` stdout into normalized assignment records."""
    records: List[Dict[str, str]] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = SESSION_LINE_RE.match(line)
        if not m:
            continue
        accel = normalize_accelerator(m.group("hardware"))
        shape = normalize_machine_shape(m.group("shape"))
        variant = normalize_variant(m.group("variant"), accel)
        records.append(
            {
                "name": m.group("name").strip(),
                "endpoint": m.group("endpoint").strip(),
                "accelerator": accel,
                "machine_shape": shape,
                "variant": variant,
                "status": (m.group("status") or "").strip(),
            }
        )
    return records


def select_session_from_records(
    records: Sequence[Mapping[str, str]],
    *,
    session_name: str,
    expected_accelerator: str = DEFAULT_ACCELERATOR,
) -> Dict[str, str]:
    """Select an unambiguous live runtime matching `expected_accelerator`."""
    want_accel = normalize_accelerator(expected_accelerator)
    if want_accel == "ANY":
        matches = [dict(r) for r in records]
    else:
        matches = [
            dict(r) for r in records if normalize_accelerator(r.get("accelerator", "")) == want_accel
        ]

    if not matches:
        found = [f"[{r.get('name')}] {r.get('endpoint')} ({r.get('accelerator')})" for r in records]
        raise LookupError(
            f"No active {expected_accelerator} runtime found in `colab sessions` "
            f"(saw: {found or 'none'}). Refusing to create a new runtime."
        )

    if len(matches) == 1:
        return matches[0]

    # Prefer an entry already bound to session_name or a single orphan `[?]`.
    by_name = [r for r in matches if r.get("name") == session_name]
    if len(by_name) == 1:
        return by_name[0]
    orphans = [r for r in matches if r.get("name") == "?"]
    if len(orphans) == 1:
        return orphans[0]

    summary = ", ".join(f"[{r.get('name')}] {r.get('endpoint')} ({r.get('machine_shape')})" for r in matches)
    raise LookupError(
        f"Multiple active {expected_accelerator} runtimes found ({summary}); "
        "pass --endpoint m-s-... explicitly."
    )


def build_session_entry(
    *,
    name: str,
    endpoint: str,
    accelerator: str = DEFAULT_ACCELERATOR,
    machine_shape: str = "STANDARD",
    variant: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct a google-colab-cli 0.8.1 SessionState dict forcing proxy token refresh."""
    ep = validate_endpoint(endpoint)
    sess_name = (name or "").strip()
    if not sess_name or any(ch.isspace() for ch in sess_name):
        raise ValueError(f"Invalid session name: {name!r}")
    accel = normalize_accelerator(accelerator)
    shape = normalize_machine_shape(machine_shape)
    var = normalize_variant(variant or "", accel)
    return {
        "name": sess_name,
        "token": "",
        "url": "",
        "endpoint": ep,
        "token_expires_at": None,
        "variant": var,
        "accelerator": accel,
        "machine_shape": shape,
        "kernel_id": None,
        "session_id": None,
        "last_execution": None,
        "running": None,
    }


def load_sessions_file(path: Path) -> Dict[str, Any]:
    """Load existing sessions.json dict (returns {} if absent or empty)."""
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def atomic_write_sessions_file(path: Path, data: Mapping[str, Any]) -> None:
    """Atomically write sessions.json with owner-only 0600 permissions."""
    target = path.expanduser()
    parent = target.parent
    if not parent.exists():
        parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    payload = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    tmp = parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, target)
        os.chmod(target, 0o600)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def adopt_into_sessions_file(
    sessions_file: Path,
    *,
    name: str,
    endpoint: str,
    accelerator: str = DEFAULT_ACCELERATOR,
    machine_shape: str = "STANDARD",
    variant: Optional[str] = None,
) -> Dict[str, Any]:
    """Merge an adopted session entry into sessions.json atomically, preserving other entries."""
    existing = load_sessions_file(sessions_file)
    entry = build_session_entry(
        name=name,
        endpoint=endpoint,
        accelerator=accelerator,
        machine_shape=machine_shape,
        variant=variant,
    )
    updated = dict(existing)
    updated[entry["name"]] = entry
    atomic_write_sessions_file(sessions_file, updated)
    return entry


def check_session_guard(
    sessions_file: Path,
    *,
    session_name: str,
    expected_accelerator: str = DEFAULT_ACCELERATOR,
    require_private_mode: bool = True,
) -> Tuple[bool, Dict[str, Any]]:
    """Verify sessions.json has a valid GPU entry so `ssh <session>` will NOT spawn a CPU VM."""
    target = sessions_file.expanduser()
    result: Dict[str, Any] = {
        "ok": False,
        "sessions_file": str(target),
        "session": session_name,
        "expected_accelerator": normalize_accelerator(expected_accelerator),
        "reason": None,
        "entry": None,
    }
    if not target.is_file():
        result["reason"] = (
            f"REFUSING: sessions file missing ({target}); running `ssh {session_name}` would "
            "trigger colab-cli `_auto_create_session(gpu=None)` and silently bill a CPU VM."
        )
        return False, result

    mode = stat.S_IMODE(target.stat().st_mode)
    result["mode"] = oct(mode)
    if require_private_mode and (mode & 0o077):
        result["reason"] = (
            f"REFUSING: {target} has overly permissive mode {oct(mode)} (expected 0o600)."
        )
        return False, result

    try:
        sessions = load_sessions_file(target)
    except Exception as exc:
        result["reason"] = f"REFUSING: failed to parse {target}: {exc}"
        return False, result

    entry = sessions.get(session_name)
    if not isinstance(entry, dict):
        result["reason"] = (
            f"REFUSING: session '{session_name}' is not registered in {target}; running "
            f"`ssh {session_name}` would trigger colab-cli `_auto_create_session(gpu=None)` "
            "and silently bill a brand-new CPU VM. Adopt your A100 runtime first."
        )
        return False, result

    ep = entry.get("endpoint", "")
    try:
        validate_endpoint(str(ep))
    except ValueError as exc:
        result["reason"] = f"REFUSING: invalid endpoint in session '{session_name}': {exc}"
        return False, result

    actual_accel = normalize_accelerator(str(entry.get("accelerator", "")))
    want_accel = normalize_accelerator(expected_accelerator)
    if want_accel != "ANY" and actual_accel != want_accel:
        result["reason"] = (
            f"REFUSING: session '{session_name}' accelerator is {actual_accel!r}, "
            f"expected {want_accel!r}."
        )
        return False, result

    if want_accel not in ("NONE", "ANY") and str(entry.get("variant", "")).upper() != "GPU":
        result["reason"] = (
            f"REFUSING: session '{session_name}' variant is {entry.get('variant')!r}, expected 'GPU'."
        )
        return False, result

    result["ok"] = True
    result["entry"] = {
        "name": entry.get("name", session_name),
        "endpoint": ep,
        "accelerator": actual_accel,
        "variant": entry.get("variant"),
        "machine_shape": entry.get("machine_shape"),
        "has_token": bool(entry.get("token")),
        "has_url": bool(entry.get("url")),
        "token_expires_at": entry.get("token_expires_at"),
    }
    return True, result


def build_colab_env(proxy: Optional[str]) -> Dict[str, str]:
    """Build subprocess environment with explicit proxy vars for websocket-client & requests."""
    env = os.environ.copy()
    if proxy is None:
        return env
    proxy_clean = proxy.strip()
    if proxy_clean:
        env["http_proxy"] = proxy_clean
        env["https_proxy"] = proxy_clean
        env["HTTP_PROXY"] = proxy_clean
        env["HTTPS_PROXY"] = proxy_clean
        env.setdefault("no_proxy", DEFAULT_NO_PROXY)
        env.setdefault("NO_PROXY", DEFAULT_NO_PROXY)
    else:
        for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
            env.pop(key, None)
    return env


def colab_cmd_prefix(colab_bin: str, sessions_file: Path) -> List[str]:
    """Build `colab [--config PATH]` prefix."""
    cmd = [colab_bin]
    if sessions_file.expanduser().resolve() != DEFAULT_SESSIONS_FILE.resolve():
        cmd.extend(["--config", str(sessions_file.expanduser())])
    return cmd


def classify_ssh_probe(returncode: int, stdout: str, stderr: str) -> Dict[str, Any]:
    """Classify `colab ssh -s <name> -- ...` probe result into SSH OK / HTTP 404 / HTTP 429 / error."""
    combined = f"{stdout}\n{stderr}"
    lower = combined.lower()
    if returncode == 0:
        return {
            "status": "ssh_ok",
            "exit_code": EXIT_OK,
            "stdout": stdout.strip(),
            "stderr": stderr.strip(),
            "guidance": (
                "Full OpenSSH works (`ssh <session>`, `scp`, `rsync -e ssh`; keep <= 5 concurrent "
                "SSH connections; use `--force` only on stale HTTP 429)."
            ),
        }
    if (
        "http 404" in lower
        or "status 404" in lower
        or ("404" in lower and ("/colab/ssh" in lower or "endpoint not found" in lower or "not found" in lower))
    ):
        return {
            "status": "ssh_http_404",
            "exit_code": EXIT_SSH_HTTP_404,
            "stdout": stdout.strip(),
            "stderr": stderr.strip(),
            "guidance": (
                "Runtime returned HTTP 404 on /colab/ssh (SSH was not enabled at runtime creation, "
                "which can happen on v1beta/runtimes-sniped VMs). Fallbacks: "
                "(A) drive this VM via `https_proxy=... colab exec -s <session>` (Jupyter Kernel WS) "
                "+ in-VM `rclone` for Drive data & checkpoints, OR "
                "(B) release and allocate via `colab new -s <session> --gpu A100` (guaranteed /colab/ssh "
                "+ kept alive by agy-colab-panel)."
            ),
        }
    if "http 429" in lower or "session limit" in lower or "already-active ssh" in lower:
        return {
            "status": "ssh_http_429",
            "exit_code": EXIT_SSH_HTTP_429,
            "stdout": stdout.strip(),
            "stderr": stderr.strip(),
            "guidance": (
                "Runtime reported HTTP 429 (SSH session limit or stale SSH client). "
                "Close other SSH connections or retry probe with `--force`."
            ),
        }
    return {
        "status": "ssh_error",
        "exit_code": EXIT_ERROR,
        "stdout": stdout.strip(),
        "stderr": stderr.strip(),
        "guidance": (
            "SSH probe failed with non-404 error. Check proxy (`http_proxy`/`https_proxy`), "
            "Ed25519 key (`~/.ssh/id_ed25519`), and `colab status -s <session>`."
        ),
    }


def run_subprocess(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str],
    timeout: int = 45,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        list(cmd),
        env=dict(env),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Safely adopt an already-allocated Colab A100 runtime into "
            "~/.config/colab-cli/sessions.json (0600, atomic), refresh proxy creds "
            "via `colab status`, and probe /colab/ssh vs HTTP 404."
        )
    )
    p.add_argument(
        "-s",
        "--session",
        default=DEFAULT_SESSION_NAME,
        help=f"Local colab-cli session alias (default: {DEFAULT_SESSION_NAME})",
    )
    p.add_argument(
        "--endpoint",
        default=None,
        help="Runtime endpoint (`m-s-...`). If omitted, auto-discovers from `colab sessions`.",
    )
    p.add_argument(
        "--accelerator",
        default=DEFAULT_ACCELERATOR,
        help=f"Expected accelerator type (default: {DEFAULT_ACCELERATOR}; use ANY to bypass check)",
    )
    p.add_argument(
        "--machine-shape",
        default="STANDARD",
        help="Machine shape when --endpoint is passed explicitly (STANDARD or HIGH_RAM; default: STANDARD)",
    )
    p.add_argument(
        "--sessions-file",
        type=Path,
        default=DEFAULT_SESSIONS_FILE,
        help=f"Path to colab-cli sessions.json (default: {DEFAULT_SESSIONS_FILE})",
    )
    p.add_argument(
        "--colab-bin",
        default=os.environ.get("COLAB_BIN", "colab"),
        help="Path to colab CLI binary (default: colab or $COLAB_BIN)",
    )
    p.add_argument(
        "--proxy",
        default=(os.environ.get("https_proxy") or os.environ.get("http_proxy") or DEFAULT_PROXY),
        help=f"HTTP/HTTPS proxy for colab websocket-client calls (default: {DEFAULT_PROXY}; pass '' to disable)",
    )
    p.add_argument(
        "--identity",
        default=str(Path("~/.ssh/id_ed25519").expanduser()),
        help="Ed25519 identity key for SSH probe (default: ~/.ssh/id_ed25519)",
    )
    p.add_argument(
        "--probe-cmd",
        default=DEFAULT_PROBE_CMD,
        help="Remote command executed during SSH vs HTTP-404 probe",
    )
    p.add_argument(
        "--probe-timeout",
        type=int,
        default=45,
        help="Timeout in seconds for colab CLI calls (default: 45)",
    )
    p.add_argument(
        "--check-only",
        action="store_true",
        help=(
            "Guard mode only: verify sessions.json contains a valid registered session so "
            "`ssh <session>` cannot trigger `_auto_create_session(gpu=None)`. Never writes or spawns."
        ),
    )
    p.add_argument(
        "--verify-live",
        action="store_true",
        help="With --check-only, also run `colab status -s <session>` to confirm server-side liveness.",
    )
    p.add_argument(
        "--skip-refresh",
        action="store_true",
        help="Write sessions.json entry only without calling `colab status -s <session>`.",
    )
    p.add_argument(
        "--skip-probe",
        action="store_true",
        help="Skip the `colab ssh -s <session>` vs HTTP-404 probe after credential refresh.",
    )
    p.add_argument(
        "--force-ssh-probe",
        action="store_true",
        help="Pass --force to `colab ssh` during probe (useful if a previous SSH client died with HTTP 429).",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary to stdout.",
    )
    return p


def _emit(payload: Mapping[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    status = payload.get("action", "result")
    ok = payload.get("ok")
    tag = "OK" if ok else "FAIL"
    print(f"[{tag}] {status} | session={payload.get('session')}")
    if payload.get("reason"):
        print(f"  reason: {payload['reason']}")
    if payload.get("entry"):
        e = payload["entry"]
        print(
            f"  entry: endpoint={e.get('endpoint')} accel={e.get('accelerator')} "
            f"shape={e.get('machine_shape')} variant={e.get('variant')} "
            f"token_expires_at={e.get('token_expires_at')}"
        )
    if payload.get("status_output"):
        print(f"  colab status: {payload['status_output']}")
    if payload.get("ssh_probe"):
        p = payload["ssh_probe"]
        print(f"  ssh_probe: {p.get('status')}")
        if p.get("stdout"):
            for line in p["stdout"].splitlines():
                print(f"    stdout: {line}")
        if p.get("stderr"):
            for line in p["stderr"].splitlines():
                print(f"    stderr: {line}")
        if p.get("guidance"):
            print(f"  guidance: {p['guidance']}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    sessions_file = args.sessions_file.expanduser()
    env = build_colab_env(args.proxy)
    prefix = colab_cmd_prefix(args.colab_bin, sessions_file)

    if args.check_only:
        ok, report = check_session_guard(
            sessions_file,
            session_name=args.session,
            expected_accelerator=args.accelerator,
        )
        report["action"] = "check_only"
        if not ok:
            _emit(report, args.json)
            return EXIT_GUARD_BLOCKED
        if args.verify_live:
            proc = run_subprocess(
                [*prefix, "status", "-s", args.session],
                env=env,
                timeout=args.probe_timeout,
            )
            report["status_returncode"] = proc.returncode
            report["status_output"] = (proc.stdout or proc.stderr).strip()
            # Re-check sessions.json because `colab status` prunes dead assignments.
            live_ok, post = check_session_guard(
                sessions_file,
                session_name=args.session,
                expected_accelerator=args.accelerator,
            )
            report["entry"] = post.get("entry")
            if proc.returncode != 0 or not live_ok:
                report["ok"] = False
                report["reason"] = (
                    f"Live check failed (rc={proc.returncode}): {report['status_output'] or post.get('reason')}"
                )
                _emit(report, args.json)
                return EXIT_GUARD_BLOCKED
        _emit(report, args.json)
        return EXIT_OK

    # Adopt flow: resolve endpoint without creating any runtime.
    endpoint = args.endpoint
    accelerator = args.accelerator
    machine_shape = args.machine_shape
    variant: Optional[str] = None

    if endpoint is None:
        proc = run_subprocess(
            [*prefix, "sessions"],
            env=env,
            timeout=args.probe_timeout,
        )
        if proc.returncode != 0:
            _emit(
                {
                    "action": "adopt",
                    "ok": False,
                    "session": args.session,
                    "reason": f"`colab sessions` failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()}",
                },
                args.json,
            )
            return EXIT_ERROR
        records = parse_colab_sessions_output(proc.stdout)
        try:
            picked = select_session_from_records(
                records,
                session_name=args.session,
                expected_accelerator=args.accelerator,
            )
        except LookupError as exc:
            _emit(
                {
                    "action": "adopt",
                    "ok": False,
                    "session": args.session,
                    "reason": str(exc),
                },
                args.json,
            )
            return EXIT_ERROR
        endpoint = picked["endpoint"]
        accelerator = picked["accelerator"]
        machine_shape = picked["machine_shape"]
        variant = picked["variant"]
    else:
        try:
            endpoint = validate_endpoint(endpoint)
        except ValueError as exc:
            _emit(
                {
                    "action": "adopt",
                    "ok": False,
                    "session": args.session,
                    "reason": str(exc),
                },
                args.json,
            )
            return EXIT_ERROR

    try:
        entry = adopt_into_sessions_file(
            sessions_file,
            name=args.session,
            endpoint=endpoint,
            accelerator=accelerator,
            machine_shape=machine_shape,
            variant=variant,
        )
    except Exception as exc:
        _emit(
            {
                "action": "adopt",
                "ok": False,
                "session": args.session,
                "reason": f"Failed writing {sessions_file}: {exc}",
            },
            args.json,
        )
        return EXIT_ERROR

    summary: Dict[str, Any] = {
        "action": "adopt",
        "ok": True,
        "session": args.session,
        "sessions_file": str(sessions_file),
        "entry": entry,
    }

    if not args.skip_refresh:
        proc = run_subprocess(
            [*prefix, "status", "-s", args.session],
            env=env,
            timeout=args.probe_timeout,
        )
        summary["status_returncode"] = proc.returncode
        summary["status_output"] = (proc.stdout or proc.stderr).strip()
        if proc.returncode != 0:
            summary["ok"] = False
            summary["reason"] = (
                f"`colab status -s {args.session}` failed (rc={proc.returncode}); "
                "endpoint may not be live on this Google account."
            )
            _emit(summary, args.json)
            return EXIT_ERROR
        refreshed = load_sessions_file(sessions_file).get(args.session)
        if not isinstance(refreshed, dict) or not refreshed.get("url") or not refreshed.get("token"):
            summary["ok"] = False
            summary["reason"] = (
                f"Session '{args.session}' missing refreshed proxy url/token in {sessions_file} "
                "after `colab status` (runtime may have been pruned or expired)."
            )
            _emit(summary, args.json)
            return EXIT_ERROR
        summary["entry"] = {
            "name": refreshed.get("name", args.session),
            "endpoint": refreshed.get("endpoint"),
            "accelerator": refreshed.get("accelerator"),
            "variant": refreshed.get("variant"),
            "machine_shape": refreshed.get("machine_shape"),
            "has_token": bool(refreshed.get("token")),
            "has_url": bool(refreshed.get("url")),
            "token_expires_at": refreshed.get("token_expires_at"),
        }

    if not args.skip_probe:
        probe_cmd = [*prefix, "ssh", "-s", args.session]
        if args.identity and Path(args.identity).expanduser().is_file():
            probe_cmd.extend(["-i", str(Path(args.identity).expanduser())])
        if args.force_ssh_probe:
            probe_cmd.append("--force")
        probe_cmd.extend(["--", args.probe_cmd])
        proc = run_subprocess(probe_cmd, env=env, timeout=args.probe_timeout)
        probe = classify_ssh_probe(proc.returncode, proc.stdout, proc.stderr)
        summary["ssh_probe"] = probe
        if probe["exit_code"] != EXIT_OK:
            summary["ok"] = False
            summary["reason"] = f"SSH probe classified as {probe['status']}"
            _emit(summary, args.json)
            return int(probe["exit_code"])

    _emit(summary, args.json)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
