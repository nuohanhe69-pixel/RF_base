#!/usr/bin/env bash
set -euo pipefail

# Atomic checkpoint & metadata sync for Colab A100 RFWorld training runs.
#
# Supports three persistence backends:
#   1. ssh-pull / ssh-push         (Mac <-> Colab over single serialized `ssh colab-a100`, rsync -avP --partial)
#   2. rclone-push / rclone-pull   (Colab VM <-> RW Google Drive remote via no-proxy rclone)
#   3. drive-mount-push / pull     (Colab VM <-> /content/drive/MyDrive/... or local filesystem dir)
#
# Durability & crash-safety order enforced on every transfer:
#   (i)   Immutable weights-epoch=*.ckpt + paired weights-snapshot-step=146300.{ckpt,meta.json}
#         with SHA-256 verification (and meta/ckpt cross-check).
#   (ii)  Rolling last.ckpt staged to last.ckpt.new, hash-verified, previous valid last.ckpt
#         rotated to last.ckpt.prev, then atomically promoted last.ckpt.new -> last.ckpt.
#         A corrupted/interrupted transfer NEVER overwrites or deletes the only valid last.ckpt!
#   (iii) resolved_config.json, metrics.jsonl, and train.log (if present).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODE=""
SSH_HOST="${SSH_HOST:-colab-a100}"
LOCAL_DIR="${LOCAL_DIR:-}"
REMOTE_DIR="${REMOTE_DIR:-}"
REMOTE_TARGET="${REMOTE_TARGET:-}"
RCLONE_BIN="${RCLONE_BIN:-rclone}"
RCLONE_CONFIG="${RCLONE_CONFIG:-/root/.config/rclone/rclone_rw.conf}"
SESSIONS_FILE="${SESSIONS_FILE:-}"
SNAPSHOT_STEP="${SNAPSHOT_STEP:-146300}"
SKIP_SESSION_GUARD=0
ALLOW_LIVE_LOG_GROWTH=1
STRICT_RCLONE_SHA256=0

# Optional copy command override for local POSIX transfers (default cp -p; also enables corruption tests)
SYNC_COPY_CMD="${SYNC_COPY_CMD:-}"

usage() {
  cat << 'EOF'
Usage: colab_sync_checkpoints.sh --mode MODE [OPTIONS]

Modes:
  ssh-pull          Run on Mac: pull checkpoints & logs from Colab VM -> Mac local archive
                    (default --remote-dir /content/rfworld_work/exp/rfworld_orig_seed1,
                     default --local-dir /Users/hunk/Documents/RFWorld论文阅读/outputs/colab_a100_runs/rfworld_orig_seed1)
  ssh-push          Run on Mac: restore Mac local archive -> Colab VM for session-2 --resume
  rclone-push       Run inside Colab VM: push local /content run dir -> RW rclone remote (--remote-target required)
  rclone-pull       Run inside Colab VM: restore RW rclone remote -> local /content run dir (--remote-target required)
  drive-mount-push  Run inside Colab VM (or local FS): push --local-dir -> --remote-dir (e.g. /content/drive/MyDrive/...)
  drive-mount-pull  Run inside Colab VM (or local FS): restore --remote-dir -> --local-dir

Options:
  --ssh-host HOST           SSH host alias for ssh-pull/ssh-push (default: colab-a100)
  --local-dir PATH          Local run directory
  --remote-dir PATH         Remote filesystem path (Colab path for ssh-*, mount path for drive-mount-*)
  --remote-target REMOTE    rclone target, e.g. gdrive_rfw_rw:rfworld_research/colab_runs/rfworld_orig_seed1
  --rclone-config PATH      rclone config file (default: /root/.config/rclone/rclone_rw.conf)
  --sessions-file PATH      Custom colab-cli sessions.json path for SSH guard
  --snapshot-step N         One-shot snapshot step to enforce pairing on (default: 146300)
  --skip-session-guard      Skip colab_adopt_session.py --check-only guard (non-colab hosts/tests)
  --strict-rclone-sha256    Require SHA-256 even on non-SHA256 remotes via --download
                            (native server-side `rclone hashsum sha256` is used by default on Drive)
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      [[ $# -ge 2 ]] || { echo "[ERROR] --mode requires a value" >&2; exit 2; }
      MODE="$2"
      shift 2
      ;;
    --mode=*)
      MODE="${1#*=}"
      shift
      ;;
    --ssh-host)
      [[ $# -ge 2 ]] || { echo "[ERROR] --ssh-host requires a value" >&2; exit 2; }
      SSH_HOST="$2"
      shift 2
      ;;
    --local-dir)
      [[ $# -ge 2 ]] || { echo "[ERROR] --local-dir requires a path" >&2; exit 2; }
      LOCAL_DIR="$2"
      shift 2
      ;;
    --remote-dir)
      [[ $# -ge 2 ]] || { echo "[ERROR] --remote-dir requires a path" >&2; exit 2; }
      REMOTE_DIR="$2"
      shift 2
      ;;
    --remote-target)
      [[ $# -ge 2 ]] || { echo "[ERROR] --remote-target requires a value" >&2; exit 2; }
      REMOTE_TARGET="$2"
      shift 2
      ;;
    --rclone-config)
      [[ $# -ge 2 ]] || { echo "[ERROR] --rclone-config requires a path" >&2; exit 2; }
      RCLONE_CONFIG="$2"
      shift 2
      ;;
    --sessions-file)
      [[ $# -ge 2 ]] || { echo "[ERROR] --sessions-file requires a path" >&2; exit 2; }
      SESSIONS_FILE="$2"
      shift 2
      ;;
    --snapshot-step)
      [[ $# -ge 2 ]] || { echo "[ERROR] --snapshot-step requires an integer" >&2; exit 2; }
      SNAPSHOT_STEP="$2"
      shift 2
      ;;
    --skip-session-guard)
      SKIP_SESSION_GUARD=1
      shift
      ;;
    --strict-rclone-sha256)
      STRICT_RCLONE_SHA256=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$MODE" in
  ssh-pull|ssh-push|rclone-push|rclone-pull|drive-mount-push|drive-mount-pull) ;;
  *)
    echo "[ERROR] Invalid or missing --mode '$MODE'" >&2
    usage >&2
    exit 2
    ;;
esac

# Apply mode-appropriate defaults (zero /home/hnh or /mnt/d leaks)
if [[ "$MODE" == "ssh-pull" || "$MODE" == "ssh-push" ]]; then
  LOCAL_DIR="${LOCAL_DIR:-/Users/hunk/Documents/RFWorld论文阅读/outputs/colab_a100_runs/rfworld_orig_seed1}"
  REMOTE_DIR="${REMOTE_DIR:-/content/rfworld_work/exp/rfworld_orig_seed1}"
elif [[ "$MODE" == "rclone-push" || "$MODE" == "rclone-pull" ]]; then
  LOCAL_DIR="${LOCAL_DIR:-/content/rfworld_work/exp/rfworld_orig_seed1}"
  if [[ -z "$REMOTE_TARGET" ]]; then
    echo "[ERROR] --remote-target is required for --mode ${MODE} (e.g. gdrive_rfw_rw:rfworld_research/colab_runs/rfworld_orig_seed1)" >&2
    exit 2
  fi
elif [[ "$MODE" == "drive-mount-push" || "$MODE" == "drive-mount-pull" ]]; then
  LOCAL_DIR="${LOCAL_DIR:-/content/rfworld_work/exp/rfworld_orig_seed1}"
  if [[ -z "$REMOTE_DIR" ]]; then
    echo "[ERROR] --remote-dir is required for --mode ${MODE} (e.g. /content/drive/MyDrive/rfworld_research/colab_runs/rfworld_orig_seed1)" >&2
    exit 2
  fi
fi

# ---------------------------------------------------------------------------
# Portable hashing & validation helpers
# ---------------------------------------------------------------------------

local_sha256() {
  local f="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$f" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$f" | awk '{print $1}'
  else
    python3 -c 'import hashlib,sys; h=hashlib.sha256(); fh=open(sys.argv[1],"rb"); [h.update(c) for c in iter(lambda: fh.read(1<<20), b"")]; print(h.hexdigest())' "$f"
  fi
}

local_md5() {
  local f="$1"
  if command -v md5sum >/dev/null 2>&1; then
    md5sum "$f" | awk '{print $1}'
  elif command -v md5 >/dev/null 2>&1; then
    md5 -q "$f"
  else
    python3 -c 'import hashlib,sys; h=hashlib.md5(); fh=open(sys.argv[1],"rb"); [h.update(c) for c in iter(lambda: fh.read(1<<20), b"")]; print(h.hexdigest())' "$f"
  fi
}

local_size() {
  local f="$1"
  stat -c %s "$f" 2>/dev/null || stat -f %z "$f"
}

verify_local_snapshot_pair() {
  local ckpt_dir="$1"
  local step="$2"
  local snap_ckpt="${ckpt_dir}/weights-snapshot-step=${step}.ckpt"
  local snap_meta="${ckpt_dir}/weights-snapshot-step=${step}.meta.json"
  local has_ckpt=0 has_meta=0
  [[ -f "$snap_ckpt" ]] && has_ckpt=1
  [[ -f "$snap_meta" ]] && has_meta=1
  if (( has_ckpt == 0 && has_meta == 0 )); then
    return 10  # pair not reached yet
  fi
  if (( has_ckpt != has_meta )); then
    echo "[ABORT] Incomplete step-${step} snapshot pair in ${ckpt_dir} (ckpt=${has_ckpt}, meta=${has_meta})!" >&2
    return 1
  fi
  python3 - "$snap_ckpt" "$snap_meta" "$step" << 'PYEOF'
import hashlib
import json
import sys
from pathlib import Path

ckpt = Path(sys.argv[1])
meta_p = Path(sys.argv[2])
step = int(sys.argv[3])
meta = json.loads(meta_p.read_text(encoding="utf-8"))
h = hashlib.sha256()
with ckpt.open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
act_sha = h.hexdigest()
act_bytes = ckpt.stat().st_size
if int(meta.get("actual_global_step", -1)) != step or int(meta.get("target_step", -1)) != step:
    raise SystemExit(f"[ABORT] Snapshot meta step mismatch in {meta_p}: {meta}")
if int(meta.get("bytes", -1)) != act_bytes:
    raise SystemExit(f"[ABORT] Snapshot bytes mismatch: ckpt={act_bytes}, meta={meta.get('bytes')}")
if meta.get("sha256") != act_sha:
    raise SystemExit(f"[ABORT] Snapshot SHA-256 mismatch: ckpt={act_sha}, meta={meta.get('sha256')}")
PYEOF
  return 0
}

posix_copy_file() {
  local src="$1"
  local dst="$2"
  if [[ -n "$SYNC_COPY_CMD" ]]; then
    "$SYNC_COPY_CMD" "$src" "$dst"
  else
    cp -p "$src" "$dst"
  fi
}

# ---------------------------------------------------------------------------
# Backend 3: Local / Drive-Mount POSIX atomic sync (used by drive-mount-push/pull)
# ---------------------------------------------------------------------------

posix_sync_immutable() {
  local src="$1"
  local dst="$2"
  local label="$3"
  local src_sha dst_sha tmp_dst tmp_sha

  src_sha="$(local_sha256 "$src")"
  if [[ -f "$dst" ]]; then
    dst_sha="$(local_sha256 "$dst")"
    if [[ "$dst_sha" == "$src_sha" ]]; then
      echo "  [skip] ${label} already synced (sha256=${src_sha:0:12})"
      return 0
    fi
  fi

  mkdir -p "$(dirname "$dst")"
  tmp_dst="$(dirname "$dst")/.$(basename "$dst").new"
  rm -f "$tmp_dst"
  posix_copy_file "$src" "$tmp_dst"
  tmp_sha="$(local_sha256 "$tmp_dst")"
  if [[ "$tmp_sha" != "$src_sha" ]]; then
    rm -f "$tmp_dst"
    echo "[ABORT] SHA-256 mismatch staging ${label}: src=${src_sha} staged=${tmp_sha}" >&2
    return 1
  fi
  mv -f "$tmp_dst" "$dst"
  echo "  [sync] ${label} verified & promoted (sha256=${src_sha:0:12})"
}

posix_sync_rolling_last() {
  local src="$1"
  local dst_dir="$2"
  local dst="${dst_dir}/last.ckpt"
  local prev="${dst_dir}/last.ckpt.prev"
  local staged="${dst_dir}/last.ckpt.new"
  local src_sha dst_sha staged_sha final_sha

  src_sha="$(local_sha256 "$src")"
  if [[ -f "$dst" ]]; then
    dst_sha="$(local_sha256 "$dst")"
    if [[ "$dst_sha" == "$src_sha" ]]; then
      echo "  [skip] checkpoints/last.ckpt unchanged (sha256=${src_sha:0:12}); preserving last.ckpt.prev"
      return 0
    fi
  fi

  mkdir -p "$dst_dir"
  rm -f "$staged"
  posix_copy_file "$src" "$staged"
  staged_sha="$(local_sha256 "$staged")"
  if [[ "$staged_sha" != "$src_sha" ]]; then
    rm -f "$staged"
    echo "[ABORT] Corrupted last.ckpt transfer detected (src=${src_sha}, staged=${staged_sha}); existing ${dst} preserved untouched!" >&2
    return 1
  fi

  if [[ -f "$dst" ]]; then
    mv -f "$dst" "$prev"
  fi
  mv -f "$staged" "$dst"

  final_sha="$(local_sha256 "$dst")"
  if [[ "$final_sha" != "$src_sha" ]]; then
    echo "[ABORT] Post-promote SHA-256 mismatch on ${dst}!" >&2
    return 1
  fi
  echo "  [sync] checkpoints/last.ckpt verified & atomically rotated (sha256=${src_sha:0:12})"
}

posix_sync_tree() {
  local src_root="$1"
  local dst_root="$2"
  local src_ckpt="${src_root}/checkpoints"
  local dst_ckpt="${dst_root}/checkpoints"

  [[ -d "$src_root" ]] || { echo "[ERROR] Source directory does not exist: ${src_root}" >&2; return 1; }
  mkdir -p "$dst_root" "$dst_ckpt"

  echo "[Sync POSIX] ${src_root} -> ${dst_root}"

  # (i-a) Immutable 5-epoch weights checkpoints
  if [[ -d "$src_ckpt" ]]; then
    shopt -s nullglob
    local w
    for w in "${src_ckpt}"/weights-epoch=*.ckpt; do
      posix_sync_immutable "$w" "${dst_ckpt}/$(basename "$w")" "checkpoints/$(basename "$w")"
    done
    shopt -u nullglob

    # (i-b) Paired step-146300 snapshot (.ckpt + .meta.json)
    local rc=0
    verify_local_snapshot_pair "$src_ckpt" "$SNAPSHOT_STEP" || rc=$?
    if (( rc == 0 )); then
      local s_ckpt="${src_ckpt}/weights-snapshot-step=${SNAPSHOT_STEP}.ckpt"
      local s_meta="${src_ckpt}/weights-snapshot-step=${SNAPSHOT_STEP}.meta.json"
      local d_ckpt="${dst_ckpt}/weights-snapshot-step=${SNAPSHOT_STEP}.ckpt"
      local d_meta="${dst_ckpt}/weights-snapshot-step=${SNAPSHOT_STEP}.meta.json"
      local s_ckpt_sha s_meta_sha t_ckpt t_meta
      s_ckpt_sha="$(local_sha256 "$s_ckpt")"
      s_meta_sha="$(local_sha256 "$s_meta")"
      if [[ -f "$d_ckpt" && -f "$d_meta" && "$(local_sha256 "$d_ckpt")" == "$s_ckpt_sha" && "$(local_sha256 "$d_meta")" == "$s_meta_sha" ]]; then
        echo "  [skip] paired weights-snapshot-step=${SNAPSHOT_STEP}.{ckpt,meta.json} already synced (sha256=${s_ckpt_sha:0:12})"
      else
        t_ckpt="${dst_ckpt}/.weights-snapshot-step=${SNAPSHOT_STEP}.ckpt.new"
        t_meta="${dst_ckpt}/.weights-snapshot-step=${SNAPSHOT_STEP}.meta.json.new"
        rm -f "$t_ckpt" "$t_meta"
        posix_copy_file "$s_ckpt" "$t_ckpt"
        posix_copy_file "$s_meta" "$t_meta"
        if [[ "$(local_sha256 "$t_ckpt")" != "$s_ckpt_sha" || "$(local_sha256 "$t_meta")" != "$s_meta_sha" ]]; then
          rm -f "$t_ckpt" "$t_meta"
          echo "[ABORT] SHA-256 mismatch staging step-${SNAPSHOT_STEP} snapshot pair!" >&2
          return 1
        fi
        mv -f "$t_ckpt" "$d_ckpt"
        mv -f "$t_meta" "$d_meta"
        verify_local_snapshot_pair "$dst_ckpt" "$SNAPSHOT_STEP"
        echo "  [sync] paired weights-snapshot-step=${SNAPSHOT_STEP}.{ckpt,meta.json} verified (sha256=${s_ckpt_sha:0:12})"
      fi
    elif (( rc != 10 )); then
      return "$rc"
    fi

    # (ii) Rolling last.ckpt atomic rotation
    if [[ -f "${src_ckpt}/last.ckpt" ]]; then
      posix_sync_rolling_last "${src_ckpt}/last.ckpt" "$dst_ckpt"
    fi
  fi

  # (iii) resolved_config.json, metrics.jsonl, train.log
  local meta_f
  for meta_f in resolved_config.json metrics.jsonl train.log; do
    if [[ -f "${src_root}/${meta_f}" ]]; then
      posix_sync_immutable "${src_root}/${meta_f}" "${dst_root}/${meta_f}" "${meta_f}"
    fi
  done

  echo "[Sync POSIX] PASS"
}

# ---------------------------------------------------------------------------
# Backend 1: Serialized SSH + rsync (runs on Mac <-> Colab VM)
# ---------------------------------------------------------------------------

ensure_ssh_session_guard() {
  if [[ "$SKIP_SESSION_GUARD" -eq 1 ]]; then
    return 0
  fi
  if [[ "$SSH_HOST" == colab-* && -f "${SCRIPT_DIR}/colab_adopt_session.py" ]]; then
    local guard_cmd=(python3 "${SCRIPT_DIR}/colab_adopt_session.py" --check-only --session "$SSH_HOST")
    if [[ -n "$SESSIONS_FILE" ]]; then
      guard_cmd+=(--sessions-file "$SESSIONS_FILE")
    fi
    "${guard_cmd[@]}"
  fi
}

ssh_run() {
  ssh -o BatchMode=yes "$SSH_HOST" "$@"
}

remote_sha256() {
  local remote_path="$1"
  ssh_run "if [ -f $(printf '%q' "$remote_path") ]; then sha256sum $(printf '%q' "$remote_path") | awk '{print \$1}'; fi"
}

rsync_file() {
  local src="$1"
  local dst="$2"
  rsync -avP --partial -e "ssh -o BatchMode=yes" "$src" "$dst"
}

ssh_pull_flow() {
  ensure_ssh_session_guard
  mkdir -p "${LOCAL_DIR}/checkpoints"
  echo "[Sync SSH-PULL] ${SSH_HOST}:${REMOTE_DIR} -> ${LOCAL_DIR}"

  # Gather remote manifest in one serialized SSH call (files + sha256s + snapshot pair validation)
  local remote_plan
  remote_plan="$(ssh_run "python3 - $(printf '%q' "$REMOTE_DIR") $(printf '%q' "$SNAPSHOT_STEP")" << 'PYEOF'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
step = int(sys.argv[2])
ckpt_dir = root / "checkpoints"

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()

out = {"weights": [], "snapshot": None, "last": None, "meta_files": []}
if ckpt_dir.is_dir():
    for w in sorted(ckpt_dir.glob("weights-epoch=*.ckpt")):
        out["weights"].append({"name": w.name, "sha256": sha256_file(w)})
    s_ckpt = ckpt_dir / f"weights-snapshot-step={step}.ckpt"
    s_meta = ckpt_dir / f"weights-snapshot-step={step}.meta.json"
    if s_ckpt.exists() != s_meta.exists():
        raise SystemExit(f"[ABORT] Incomplete remote snapshot pair at step={step}")
    if s_ckpt.is_file() and s_meta.is_file():
        meta = json.loads(s_meta.read_text(encoding="utf-8"))
        c_sha = sha256_file(s_ckpt)
        if meta.get("sha256") != c_sha or int(meta.get("bytes", -1)) != s_ckpt.stat().st_size:
            raise SystemExit(f"[ABORT] Remote snapshot meta/ckpt mismatch at step={step}")
        out["snapshot"] = {
            "ckpt": s_ckpt.name,
            "ckpt_sha256": c_sha,
            "meta": s_meta.name,
            "meta_sha256": sha256_file(s_meta),
        }
    last_p = ckpt_dir / "last.ckpt"
    if last_p.is_file():
        out["last"] = {"name": "last.ckpt", "sha256": sha256_file(last_p)}
for mf in ("resolved_config.json", "metrics.jsonl", "train.log"):
    p = root / mf
    if p.is_file():
        out["meta_files"].append({"name": mf, "sha256": sha256_file(p)})
print(json.dumps(out))
PYEOF
)"

  # (i-a) Immutable weights-epoch=*.ckpt
  local item name exp_sha dst tmp act_sha
  while IFS=$'\t' read -r name exp_sha; do
    [[ -n "$name" ]] || continue
    dst="${LOCAL_DIR}/checkpoints/${name}"
    if [[ -f "$dst" && "$(local_sha256 "$dst")" == "$exp_sha" ]]; then
      echo "  [skip] checkpoints/${name} (sha256=${exp_sha:0:12})"
      continue
    fi
    tmp="${LOCAL_DIR}/checkpoints/.${name}.new"
    rsync_file "${SSH_HOST}:${REMOTE_DIR}/checkpoints/${name}" "$tmp"
    act_sha="$(local_sha256 "$tmp")"
    if [[ "$act_sha" != "$exp_sha" ]]; then
      rm -f "$tmp"
      echo "[ABORT] SHA-256 mismatch pulling checkpoints/${name}: expected ${exp_sha}, got ${act_sha}" >&2
      return 1
    fi
    mv -f "$tmp" "$dst"
    echo "  [pull] checkpoints/${name} verified (sha256=${exp_sha:0:12})"
  done < <(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); [print(f"{x[\"name\"]}\t{x[\"sha256\"]}") for x in d["weights"]]' "$remote_plan")

  # (i-b) Paired step-146300 snapshot
  local snap_info
  snap_info="$(python3 -c 'import json,sys; s=json.loads(sys.argv[1]).get("snapshot"); print(f"{s[\"ckpt\"]}\t{s[\"ckpt_sha256\"]}\t{s[\"meta\"]}\t{s[\"meta_sha256\"]}" if s else "")' "$remote_plan")"
  if [[ -n "$snap_info" ]]; then
    local sc_name sc_sha sm_name sm_sha t_sc t_sm
    IFS=$'\t' read -r sc_name sc_sha sm_name sm_sha <<< "$snap_info"
    if [[ -f "${LOCAL_DIR}/checkpoints/${sc_name}" && -f "${LOCAL_DIR}/checkpoints/${sm_name}" && "$(local_sha256 "${LOCAL_DIR}/checkpoints/${sc_name}")" == "$sc_sha" && "$(local_sha256 "${LOCAL_DIR}/checkpoints/${sm_name}")" == "$sm_sha" ]]; then
      echo "  [skip] paired ${sc_name} + ${sm_name} (sha256=${sc_sha:0:12})"
    else
      t_sc="${LOCAL_DIR}/checkpoints/.${sc_name}.new"
      t_sm="${LOCAL_DIR}/checkpoints/.${sm_name}.new"
      rsync_file "${SSH_HOST}:${REMOTE_DIR}/checkpoints/${sc_name}" "$t_sc"
      rsync_file "${SSH_HOST}:${REMOTE_DIR}/checkpoints/${sm_name}" "$t_sm"
      if [[ "$(local_sha256 "$t_sc")" != "$sc_sha" || "$(local_sha256 "$t_sm")" != "$sm_sha" ]]; then
        rm -f "$t_sc" "$t_sm"
        echo "[ABORT] SHA-256 mismatch pulling paired step-${SNAPSHOT_STEP} snapshot!" >&2
        return 1
      fi
      mv -f "$t_sc" "${LOCAL_DIR}/checkpoints/${sc_name}"
      mv -f "$t_sm" "${LOCAL_DIR}/checkpoints/${sm_name}"
      verify_local_snapshot_pair "${LOCAL_DIR}/checkpoints" "$SNAPSHOT_STEP"
      echo "  [pull] paired ${sc_name} + ${sm_name} verified (sha256=${sc_sha:0:12})"
    fi
  fi

  # (ii) Rolling last.ckpt atomic rotation
  local last_sha
  last_sha="$(python3 -c 'import json,sys; l=json.loads(sys.argv[1]).get("last"); print(l["sha256"] if l else "")' "$remote_plan")"
  if [[ -n "$last_sha" ]]; then
    local l_dst="${LOCAL_DIR}/checkpoints/last.ckpt"
    local l_prev="${LOCAL_DIR}/checkpoints/last.ckpt.prev"
    local l_new="${LOCAL_DIR}/checkpoints/last.ckpt.new"
    if [[ -f "$l_dst" && "$(local_sha256 "$l_dst")" == "$last_sha" ]]; then
      echo "  [skip] checkpoints/last.ckpt unchanged (sha256=${last_sha:0:12})"
    else
      rsync_file "${SSH_HOST}:${REMOTE_DIR}/checkpoints/last.ckpt" "$l_new"
      act_sha="$(local_sha256 "$l_new")"
      if [[ "$act_sha" != "$last_sha" ]]; then
        rm -f "$l_new"
        echo "[ABORT] SHA-256 mismatch pulling last.ckpt (expected ${last_sha}, got ${act_sha}); existing ${l_dst} preserved!" >&2
        return 1
      fi
      if [[ -f "$l_dst" ]]; then
        mv -f "$l_dst" "$l_prev"
      fi
      mv -f "$l_new" "$l_dst"
      echo "  [pull] checkpoints/last.ckpt verified & rotated (sha256=${last_sha:0:12})"
    fi
  fi

  # (iii) resolved_config.json, metrics.jsonl, train.log
  while IFS=$'\t' read -r name exp_sha; do
    [[ -n "$name" ]] || continue
    dst="${LOCAL_DIR}/${name}"
    tmp="${LOCAL_DIR}/.${name}.new"
    rsync_file "${SSH_HOST}:${REMOTE_DIR}/${name}" "$tmp"
    act_sha="$(local_sha256 "$tmp")"
    if [[ "$act_sha" != "$exp_sha" ]]; then
      if [[ "$name" == "train.log" && "$ALLOW_LIVE_LOG_GROWTH" -eq 1 && -s "$tmp" ]]; then
        echo "  [note] train.log grew during live pull; promoting staged copy"
      else
        rm -f "$tmp"
        echo "[ABORT] SHA-256 mismatch pulling ${name}: expected ${exp_sha}, got ${act_sha}" >&2
        return 1
      fi
    fi
    mv -f "$tmp" "$dst"
    echo "  [pull] ${name} verified"
  done < <(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); [print(f"{x[\"name\"]}\t{x[\"sha256\"]}") for x in d["meta_files"]]' "$remote_plan")

  echo "[Sync SSH-PULL] PASS"
}

ssh_push_flow() {
  ensure_ssh_session_guard
  [[ -d "$LOCAL_DIR" ]] || { echo "[ERROR] Local run dir does not exist: ${LOCAL_DIR}" >&2; return 1; }
  echo "[Sync SSH-PUSH] ${LOCAL_DIR} -> ${SSH_HOST}:${REMOTE_DIR}"
  ssh_run "mkdir -p $(printf '%q' "${REMOTE_DIR}/checkpoints")"

  # (i-a) Immutable weights-epoch=*.ckpt
  if [[ -d "${LOCAL_DIR}/checkpoints" ]]; then
    shopt -s nullglob
    local w name exp_sha r_sha
    for w in "${LOCAL_DIR}/checkpoints"/weights-epoch=*.ckpt; do
      name="$(basename "$w")"
      exp_sha="$(local_sha256 "$w")"
      r_sha="$(remote_sha256 "${REMOTE_DIR}/checkpoints/${name}")"
      if [[ "$r_sha" == "$exp_sha" ]]; then
        echo "  [skip] checkpoints/${name} (sha256=${exp_sha:0:12})"
        continue
      fi
      rsync_file "$w" "${SSH_HOST}:${REMOTE_DIR}/checkpoints/.${name}.new"
      r_sha="$(remote_sha256 "${REMOTE_DIR}/checkpoints/.${name}.new")"
      if [[ "$r_sha" != "$exp_sha" ]]; then
        ssh_run "rm -f $(printf '%q' "${REMOTE_DIR}/checkpoints/.${name}.new")"
        echo "[ABORT] SHA-256 mismatch pushing checkpoints/${name}" >&2
        return 1
      fi
      ssh_run "mv -f $(printf '%q' "${REMOTE_DIR}/checkpoints/.${name}.new") $(printf '%q' "${REMOTE_DIR}/checkpoints/${name}")"
      echo "  [push] checkpoints/${name} verified (sha256=${exp_sha:0:12})"
    done
    shopt -u nullglob

    # (i-b) Paired step-146300 snapshot
    local rc=0
    verify_local_snapshot_pair "${LOCAL_DIR}/checkpoints" "$SNAPSHOT_STEP" || rc=$?
    if (( rc == 0 )); then
      local sc="weights-snapshot-step=${SNAPSHOT_STEP}.ckpt"
      local sm="weights-snapshot-step=${SNAPSHOT_STEP}.meta.json"
      local sc_sha sm_sha r_sc r_sm
      sc_sha="$(local_sha256 "${LOCAL_DIR}/checkpoints/${sc}")"
      sm_sha="$(local_sha256 "${LOCAL_DIR}/checkpoints/${sm}")"
      r_sc="$(remote_sha256 "${REMOTE_DIR}/checkpoints/${sc}")"
      r_sm="$(remote_sha256 "${REMOTE_DIR}/checkpoints/${sm}")"
      if [[ "$r_sc" == "$sc_sha" && "$r_sm" == "$sm_sha" ]]; then
        echo "  [skip] paired ${sc} + ${sm} already synced on remote (sha256=${sc_sha:0:12})"
      else
        rsync_file "${LOCAL_DIR}/checkpoints/${sc}" "${SSH_HOST}:${REMOTE_DIR}/checkpoints/.${sc}.new"
        rsync_file "${LOCAL_DIR}/checkpoints/${sm}" "${SSH_HOST}:${REMOTE_DIR}/checkpoints/.${sm}.new"
        r_sc="$(remote_sha256 "${REMOTE_DIR}/checkpoints/.${sc}.new")"
        r_sm="$(remote_sha256 "${REMOTE_DIR}/checkpoints/.${sm}.new")"
        if [[ "$r_sc" != "$sc_sha" || "$r_sm" != "$sm_sha" ]]; then
          ssh_run "rm -f $(printf '%q' "${REMOTE_DIR}/checkpoints/.${sc}.new") $(printf '%q' "${REMOTE_DIR}/checkpoints/.${sm}.new")"
          echo "[ABORT] SHA-256 mismatch pushing paired step-${SNAPSHOT_STEP} snapshot!" >&2
          return 1
        fi
        ssh_run "mv -f $(printf '%q' "${REMOTE_DIR}/checkpoints/.${sc}.new") $(printf '%q' "${REMOTE_DIR}/checkpoints/${sc}") && mv -f $(printf '%q' "${REMOTE_DIR}/checkpoints/.${sm}.new") $(printf '%q' "${REMOTE_DIR}/checkpoints/${sm}")"
        echo "  [push] paired ${sc} + ${sm} verified (sha256=${sc_sha:0:12})"
      fi
    elif (( rc != 10 )); then
      return "$rc"
    fi

    # (ii) Rolling last.ckpt atomic rotation on remote
    if [[ -f "${LOCAL_DIR}/checkpoints/last.ckpt" ]]; then
      exp_sha="$(local_sha256 "${LOCAL_DIR}/checkpoints/last.ckpt")"
      r_sha="$(remote_sha256 "${REMOTE_DIR}/checkpoints/last.ckpt")"
      if [[ "$r_sha" == "$exp_sha" ]]; then
        echo "  [skip] checkpoints/last.ckpt unchanged on remote (sha256=${exp_sha:0:12})"
      else
        rsync_file "${LOCAL_DIR}/checkpoints/last.ckpt" "${SSH_HOST}:${REMOTE_DIR}/checkpoints/last.ckpt.new"
        r_sha="$(remote_sha256 "${REMOTE_DIR}/checkpoints/last.ckpt.new")"
        if [[ "$r_sha" != "$exp_sha" ]]; then
          ssh_run "rm -f $(printf '%q' "${REMOTE_DIR}/checkpoints/last.ckpt.new")"
          echo "[ABORT] SHA-256 mismatch pushing last.ckpt; remote last.ckpt preserved!" >&2
          return 1
        fi
        ssh_run "if [ -f $(printf '%q' "${REMOTE_DIR}/checkpoints/last.ckpt") ]; then mv -f $(printf '%q' "${REMOTE_DIR}/checkpoints/last.ckpt") $(printf '%q' "${REMOTE_DIR}/checkpoints/last.ckpt.prev"); fi && mv -f $(printf '%q' "${REMOTE_DIR}/checkpoints/last.ckpt.new") $(printf '%q' "${REMOTE_DIR}/checkpoints/last.ckpt")"
        echo "  [push] checkpoints/last.ckpt verified & rotated (sha256=${exp_sha:0:12})"
      fi
    fi
  fi

  # (iii) resolved_config.json, metrics.jsonl, train.log
  local mf
  for mf in resolved_config.json metrics.jsonl train.log; do
    if [[ -f "${LOCAL_DIR}/${mf}" ]]; then
      exp_sha="$(local_sha256 "${LOCAL_DIR}/${mf}")"
      rsync_file "${LOCAL_DIR}/${mf}" "${SSH_HOST}:${REMOTE_DIR}/.${mf}.new"
      r_sha="$(remote_sha256 "${REMOTE_DIR}/.${mf}.new")"
      if [[ "$r_sha" != "$exp_sha" ]]; then
        ssh_run "rm -f $(printf '%q' "${REMOTE_DIR}/.${mf}.new")"
        echo "[ABORT] SHA-256 mismatch pushing ${mf}" >&2
        return 1
      fi
      ssh_run "mv -f $(printf '%q' "${REMOTE_DIR}/.${mf}.new") $(printf '%q' "${REMOTE_DIR}/${mf}")"
      echo "  [push] ${mf} verified"
    fi
  done

  echo "[Sync SSH-PUSH] PASS"
}

# ---------------------------------------------------------------------------
# Backend 2: rclone RW remote (runs inside Colab VM, no proxy)
# ---------------------------------------------------------------------------

rclone_cmd() {
  HTTP_PROXY="" HTTPS_PROXY="" http_proxy="" https_proxy="" ALL_PROXY="" all_proxy="" \
    RCLONE_CONFIG="$RCLONE_CONFIG" \
    "$RCLONE_BIN" "$@"
}

require_rclone_rw() {
  command -v "$RCLONE_BIN" >/dev/null 2>&1 || { echo "[ERROR] rclone not found: $RCLONE_BIN" >&2; exit 1; }
  [[ -f "$RCLONE_CONFIG" ]] || { echo "[ERROR] Missing rclone config: $RCLONE_CONFIG" >&2; exit 1; }
  local remote_name="${REMOTE_TARGET%%:*}"
  if ! rclone_cmd listremotes 2>/dev/null | grep -Fxq "${remote_name}:"; then
    echo "[ERROR] rclone remote '${remote_name}:' not found in ${RCLONE_CONFIG}." >&2
    exit 1
  fi
  if [[ "$MODE" == "rclone-push" ]]; then
    if ! python3 - "$RCLONE_CONFIG" "$remote_name" << 'PYEOF'
import configparser
import sys

cp = configparser.ConfigParser(interpolation=None)
cp.read(sys.argv[1], encoding="utf-8")
sec = sys.argv[2]
if cp.has_section(sec):
    scope = cp.get(sec, "scope", fallback="").strip().lower()
    if scope == "drive.readonly":
        raise SystemExit(1)
PYEOF
    then
      echo "[ABORT] Remote '${remote_name}' in ${RCLONE_CONFIG} is drive.readonly and cannot push checkpoints! Configure a RW remote (e.g. gdrive_rfw_rw)." >&2
      exit 1
    fi
  fi
}

rclone_remote_verify_file() {
  local local_f="$1"
  local remote_f="$2"
  local exp_bytes act_bytes exp_sha act_sha exp_md5 act_md5
  exp_bytes="$(local_size "$local_f")"
  act_bytes="$(rclone_cmd lsl "$remote_f" 2>/dev/null | awk '{print $1}' | sed -n '1p')"
  if [[ "$act_bytes" != "$exp_bytes" ]]; then
    return 1
  fi

  # Default to native server-side SHA-256 (supported natively by Google Drive with zero download).
  exp_sha="$(local_sha256 "$local_f" | tr '[:upper:]' '[:lower:]')"
  act_sha="$(rclone_cmd hashsum sha256 "$remote_f" 2>/dev/null | awk '{print $1}' | sed -n '1p' | tr '[:upper:]' '[:lower:]')"
  if [[ "$act_sha" =~ ^[0-9a-f]{64}$ ]]; then
    [[ "$act_sha" == "$exp_sha" ]]
    return $?
  fi

  if [[ "$STRICT_RCLONE_SHA256" -eq 1 ]]; then
    act_sha="$(rclone_cmd hashsum sha256 --download "$remote_f" 2>/dev/null | awk '{print $1}' | sed -n '1p' | tr '[:upper:]' '[:lower:]')"
    [[ "$act_sha" =~ ^[0-9a-f]{64}$ && "$act_sha" == "$exp_sha" ]]
    return $?
  fi

  exp_md5="$(local_md5 "$local_f" | tr '[:upper:]' '[:lower:]')"
  act_md5="$(rclone_cmd md5sum "$remote_f" 2>/dev/null | awk '{print $1}' | sed -n '1p' | tr '[:upper:]' '[:lower:]')"
  [[ "$act_md5" =~ ^[0-9a-f]{32}$ && "$act_md5" == "$exp_md5" ]]
}

rclone_remote_exists() {
  local remote_f="$1"
  [[ -n "$(rclone_cmd lsl "$remote_f" 2>/dev/null)" ]]
}

rclone_push_immutable() {
  local local_f="$1"
  local remote_f="$2"
  local label="$3"
  local remote_tmp="${remote_f}.new"
  if rclone_remote_exists "$remote_f" && rclone_remote_verify_file "$local_f" "$remote_f"; then
    echo "  [skip] ${label} already verified on remote"
    return 0
  fi
  rclone_cmd copyto "$local_f" "$remote_tmp" --retries 5 --low-level-retries 10 --stats 30s
  if ! rclone_remote_verify_file "$local_f" "$remote_tmp"; then
    rclone_cmd deletefile "$remote_tmp" 2>/dev/null || true
    echo "[ABORT] Remote hash/size mismatch pushing ${label}!" >&2
    return 1
  fi
  rclone_cmd moveto "$remote_tmp" "$remote_f" --retries 5
  echo "  [push] ${label} verified & promoted"
}

rclone_push_flow() {
  require_rclone_rw
  [[ -d "$LOCAL_DIR" ]] || { echo "[ERROR] Local run dir missing: $LOCAL_DIR" >&2; return 1; }
  echo "[Sync RCLONE-PUSH] ${LOCAL_DIR} -> ${REMOTE_TARGET}"

  if [[ -d "${LOCAL_DIR}/checkpoints" ]]; then
    shopt -s nullglob
    local w
    for w in "${LOCAL_DIR}/checkpoints"/weights-epoch=*.ckpt; do
      rclone_push_immutable "$w" "${REMOTE_TARGET}/checkpoints/$(basename "$w")" "checkpoints/$(basename "$w")"
    done
    shopt -u nullglob

    local rc=0
    verify_local_snapshot_pair "${LOCAL_DIR}/checkpoints" "$SNAPSHOT_STEP" || rc=$?
    if (( rc == 0 )); then
      local sc="weights-snapshot-step=${SNAPSHOT_STEP}.ckpt"
      local sm="weights-snapshot-step=${SNAPSHOT_STEP}.meta.json"
      local loc_sc="${LOCAL_DIR}/checkpoints/${sc}"
      local loc_sm="${LOCAL_DIR}/checkpoints/${sm}"
      local rem_sc="${REMOTE_TARGET}/checkpoints/${sc}"
      local rem_sm="${REMOTE_TARGET}/checkpoints/${sm}"
      if rclone_remote_exists "$rem_sc" && rclone_remote_exists "$rem_sm" \
         && rclone_remote_verify_file "$loc_sc" "$rem_sc" && rclone_remote_verify_file "$loc_sm" "$rem_sm"; then
        echo "  [skip] paired checkpoints/${sc} + ${sm} already verified on remote"
      else
        rclone_cmd copyto "$loc_sc" "${rem_sc}.new" --retries 5 --low-level-retries 10 --stats 30s
        rclone_cmd copyto "$loc_sm" "${rem_sm}.new" --retries 5 --low-level-retries 10 --stats 30s
        if ! rclone_remote_verify_file "$loc_sc" "${rem_sc}.new" || ! rclone_remote_verify_file "$loc_sm" "${rem_sm}.new"; then
          rclone_cmd deletefile "${rem_sc}.new" 2>/dev/null || true
          rclone_cmd deletefile "${rem_sm}.new" 2>/dev/null || true
          echo "[ABORT] Remote hash/size mismatch pushing paired step-${SNAPSHOT_STEP} snapshot!" >&2
          return 1
        fi
        rclone_cmd moveto "${rem_sc}.new" "$rem_sc" --retries 5
        rclone_cmd moveto "${rem_sm}.new" "$rem_sm" --retries 5
        echo "  [push] paired checkpoints/${sc} + ${sm} verified & promoted"
      fi
    elif (( rc != 10 )); then
      return "$rc"
    fi

    if [[ -f "${LOCAL_DIR}/checkpoints/last.ckpt" ]]; then
      local src_last="${LOCAL_DIR}/checkpoints/last.ckpt"
      local rem_last="${REMOTE_TARGET}/checkpoints/last.ckpt"
      local rem_prev="${REMOTE_TARGET}/checkpoints/last.ckpt.prev"
      local rem_new="${REMOTE_TARGET}/checkpoints/last.ckpt.new"
      if rclone_remote_exists "$rem_last" && rclone_remote_verify_file "$src_last" "$rem_last"; then
        echo "  [skip] checkpoints/last.ckpt unchanged on remote"
      else
        rclone_cmd copyto "$src_last" "$rem_new" --retries 5 --low-level-retries 10 --stats 30s
        if ! rclone_remote_verify_file "$src_last" "$rem_new"; then
          rclone_cmd deletefile "$rem_new" 2>/dev/null || true
          echo "[ABORT] Corrupted remote last.ckpt.new detected; existing remote last.ckpt preserved!" >&2
          return 1
        fi
        if rclone_remote_exists "$rem_last"; then
          rclone_cmd moveto "$rem_last" "$rem_prev" --retries 5
        fi
        rclone_cmd moveto "$rem_new" "$rem_last" --retries 5
        if ! rclone_remote_verify_file "$src_last" "$rem_last"; then
          echo "[ABORT] Post-promote verification failed on remote last.ckpt!" >&2
          return 1
        fi
        echo "  [push] checkpoints/last.ckpt verified & rotated on remote"
      fi
    fi
  fi

  local mf
  for mf in resolved_config.json metrics.jsonl train.log; do
    if [[ -f "${LOCAL_DIR}/${mf}" ]]; then
      rclone_push_immutable "${LOCAL_DIR}/${mf}" "${REMOTE_TARGET}/${mf}" "${mf}"
    fi
  done
  echo "[Sync RCLONE-PUSH] PASS"
}

rclone_pull_file() {
  local remote_f="$1"
  local local_f="$2"
  local label="$3"
  local staged
  if [[ -f "$local_f" ]] && rclone_remote_verify_file "$local_f" "$remote_f"; then
    echo "  [skip] ${label} already verified locally"
    return 0
  fi
  mkdir -p "$(dirname "$local_f")"
  staged="$(dirname "$local_f")/.$(basename "$local_f").new"
  rm -f "$staged"
  rclone_cmd copyto "$remote_f" "$staged" --retries 5 --low-level-retries 10 --stats 30s
  if ! rclone_remote_verify_file "$staged" "$remote_f"; then
    rm -f "$staged"
    echo "[ABORT] Hash/size mismatch pulling ${label} from ${remote_f}!" >&2
    return 1
  fi
  mv -f "$staged" "$local_f"
  echo "  [pull] ${label} verified"
}

rclone_pull_flow() {
  require_rclone_rw
  mkdir -p "${LOCAL_DIR}/checkpoints"
  echo "[Sync RCLONE-PULL] ${REMOTE_TARGET} -> ${LOCAL_DIR}"

  local name
  while IFS= read -r name; do
    [[ "$name" == weights-epoch=*.ckpt ]] || continue
    rclone_pull_file "${REMOTE_TARGET}/checkpoints/${name}" "${LOCAL_DIR}/checkpoints/${name}" "checkpoints/${name}"
  done < <(rclone_cmd lsf "${REMOTE_TARGET}/checkpoints" --files-only 2>/dev/null || true)

  local sc="weights-snapshot-step=${SNAPSHOT_STEP}.ckpt"
  local sm="weights-snapshot-step=${SNAPSHOT_STEP}.meta.json"
  local has_sc=0 has_sm=0
  rclone_remote_exists "${REMOTE_TARGET}/checkpoints/${sc}" && has_sc=1
  rclone_remote_exists "${REMOTE_TARGET}/checkpoints/${sm}" && has_sm=1
  if (( has_sc != has_sm )); then
    echo "[ABORT] Incomplete remote step-${SNAPSHOT_STEP} snapshot pair on ${REMOTE_TARGET}!" >&2
    return 1
  fi
  if (( has_sc == 1 )); then
    rclone_pull_file "${REMOTE_TARGET}/checkpoints/${sc}" "${LOCAL_DIR}/checkpoints/${sc}" "checkpoints/${sc}"
    rclone_pull_file "${REMOTE_TARGET}/checkpoints/${sm}" "${LOCAL_DIR}/checkpoints/${sm}" "checkpoints/${sm}"
    verify_local_snapshot_pair "${LOCAL_DIR}/checkpoints" "$SNAPSHOT_STEP"
  fi

  if rclone_remote_exists "${REMOTE_TARGET}/checkpoints/last.ckpt"; then
    local staged="${LOCAL_DIR}/checkpoints/last.ckpt.new"
    local dst="${LOCAL_DIR}/checkpoints/last.ckpt"
    local prev="${LOCAL_DIR}/checkpoints/last.ckpt.prev"
    if [[ -f "$dst" ]] && rclone_remote_verify_file "$dst" "${REMOTE_TARGET}/checkpoints/last.ckpt"; then
      echo "  [skip] checkpoints/last.ckpt already verified locally"
    else
      rm -f "$staged"
      rclone_cmd copyto "${REMOTE_TARGET}/checkpoints/last.ckpt" "$staged" --retries 5 --low-level-retries 10 --stats 30s
      if ! rclone_remote_verify_file "$staged" "${REMOTE_TARGET}/checkpoints/last.ckpt"; then
        rm -f "$staged"
        echo "[ABORT] Corrupted last.ckpt pull detected; existing ${dst} preserved!" >&2
        return 1
      fi
      if [[ -f "$dst" ]]; then
        mv -f "$dst" "$prev"
      fi
      mv -f "$staged" "$dst"
      echo "  [pull] checkpoints/last.ckpt verified & rotated"
    fi
  fi

  local mf
  for mf in resolved_config.json metrics.jsonl train.log; do
    if rclone_remote_exists "${REMOTE_TARGET}/${mf}"; then
      rclone_pull_file "${REMOTE_TARGET}/${mf}" "${LOCAL_DIR}/${mf}" "${mf}"
    fi
  done
  echo "[Sync RCLONE-PULL] PASS"
}

case "$MODE" in
  drive-mount-push) posix_sync_tree "$LOCAL_DIR" "$REMOTE_DIR" ;;
  drive-mount-pull) posix_sync_tree "$REMOTE_DIR" "$LOCAL_DIR" ;;
  ssh-pull) ssh_pull_flow ;;
  ssh-push) ssh_push_flow ;;
  rclone-push) rclone_push_flow ;;
  rclone-pull) rclone_pull_flow ;;
esac
