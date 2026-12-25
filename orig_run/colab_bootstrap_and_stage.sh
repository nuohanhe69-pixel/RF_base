#!/usr/bin/env bash
set -euo pipefail

# Colab A100 Gate A + Gate B + Gate C bootstrap & local-SSD staging script.
# Runs inside the Colab Linux VM (default workspace: /content).
# Never modifies RFWorld/ and never pulls legacy p1_rewards_shards/ or val_metric_cache/.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

STAGE="all"
FAST_VERIFY=0
FORCE_ENV=0
SKIP_UNIT_TESTS=0
UNPACK_TARBALL_ONLY=""
DRIVE_MOUNT="${DRIVE_MOUNT:-}"

WORK_ROOT="${WORK_ROOT:-/content/rfworld_work}"
ENV_DIR="${ENV_DIR:-/content/rfworld_env}"
DATA_DIR="${DATA_DIR:-/content/rfworld_data}"
REPO_DIR="${REPO_DIR:-$REPO_ROOT}"
DISK_CHECK_PATH="${DISK_CHECK_PATH:-/content}"

RCLONE_BIN="${RCLONE_BIN:-}"
RCLONE_CONFIG="${RCLONE_CONFIG:-/root/.config/rclone/rclone.conf}"
RCLONE_REMOTE="${RCLONE_REMOTE:-gdrive_rfw}"
DRIVE_ROOT="${DRIVE_ROOT:-rfworld_research}"

MIN_DISK_PRE_ENV_GIB="${MIN_DISK_PRE_ENV_GIB:-165}"
MIN_DISK_POST_ENV_GIB="${MIN_DISK_POST_ENV_GIB:-150}"
MIN_RAM_GIB="${MIN_RAM_GIB:-32}"
MIN_SHM_GIB="${MIN_SHM_GIB:-8}"

# Pinned cryptographic hashes & invariants (must match train_rfworld_original_sharded.py & pull_core_from_drive.sh)
EXPECTED_RFWORLD_TREE_SHA256="60f0652049bfd91fd3f89618c8ed12abc40a396515f6e9f0b50f8bb3a1373576"
EXPECTED_RFWORLD_FILE_COUNT=147
EXPECTED_ENV_TARBALL_MD5="c85be52b6989d95cf1f7fe699e1cd213"
EXPECTED_ENV_TARBALL_BYTES=2997104077
EXPECTED_RESNET34_SHA256="f6c1d7785b5d0e796a83f9643fe2cb952ac95740daa9fb2d5c8c6514fdadaeb3"
EXPECTED_ANCHOR_SHA256="f656b335dd6fc914d8e0c2220b59a076a416ab6670df3f07127bc2fe1988ffcc"
EXPECTED_SPLIT_SHA256="6ac2a239e83f03c7e377f78ff4f97105c045354885045cd8651de5fe89c0160c"
EXPECTED_REWARD_PROTOCOL="rfworld_e7435529_batch1024_yaml_ep5"
EXPECTED_REWARD_DB_SHA256="4802420d83a8b55a8ef48ffe244ee5e98da5646915242135271dc9e44dbf9726"
EXPECTED_MANIFEST_SHA256="c823e3729bd7b204e1a8ee772063ac6ff427d581290ab65be6ffa0335e0bd10f"
EXPECTED_TRAIN_COUNT=85109
EXPECTED_VAL_COUNT=18179
EXPECTED_TOTAL_COUNT=103288

usage() {
  cat << 'EOF'
Usage: colab_bootstrap_and_stage.sh [OPTIONS]

Stages (Colab A100 warm-standby gates):
  --stage a|b|c|all         Stage to execute (default: all)
    a  Gate A: NVIDIA A100 (sm_80), /content free >=165 GiB pre-env (>=150 GiB post-env),
       RAM >=32 GiB, /dev/shm >=8 GiB, unset PYTORCH_CUDA_ALLOC_CONF & NVIDIA_TF32_OVERRIDE,
       thread env vars = 1.
    b  Gate B: Install rclone if absent, fetch & MD5-verify env_locks/rfworld_py39_env.tar.gz
       (no proxy), unpack to /content/rfworld_env, apply timm==0.9.16 + torch==2.0.1+cu118 +
       torchvision==0.15.2+cu118 parity patches, run Python parity probe (versions, cuDNN 8700,
       sm_80, TF32 flags, RFWorld tree SHA-256, navsim.__file__), run unittest suite.
    c  Gate C: Stage ONLY the 450 training-required files (132.344 GiB) to /content/rfworld_data/
       via no-proxy rclone (--transfers 8 --checkers 16) or --drive-mount local copy.
       Explicitly excludes val_metric_cache/, forbids p1_rewards_shards/ and sqlite in core/targets/.
       Verifies SHA-256s of resnet34.pth, trajectory_anchors_1024.npy, core/manifest.json,
       pdm_scores_1024.sqlite, split_sha256, and invokes pull_core_from_drive.sh --stage verify.

Options:
  --fast-verify             Session-2 restage mode: pass --fast to pull_core_from_drive.sh
                            (still runs full SHA-256 on SQLite, manifest, static assets, splits)
  --drive-mount PATH        Local Drive mount source (e.g. /content/drive/MyDrive/rfworld_research)
                            instead of rclone (still copies to local /content SSD)
  --rclone-config PATH      rclone config path (default: /root/.config/rclone/rclone.conf)
  --rclone-remote NAME      rclone remote name (default: gdrive_rfw)
  --drive-root PATH         Remote root folder under Drive (default: rfworld_research)
  --env-dir PATH            Unpacked Python 3.9 env dir (default: /content/rfworld_env)
  --data-dir PATH           Local SSD data dir (default: /content/rfworld_data)
  --repo-dir PATH           RF_base repository dir (default: parent of orig_run/)
  --force-env               Re-download & re-unpack env tarball even if already patched
  --skip-unit-tests         Skip unittest discovery in Gate B
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage)
      [[ $# -ge 2 ]] || { echo "[ERROR] --stage requires a value" >&2; exit 2; }
      STAGE="$2"
      shift 2
      ;;
    --stage=*)
      STAGE="${1#*=}"
      shift
      ;;
    --fast-verify)
      FAST_VERIFY=1
      shift
      ;;
    --drive-mount)
      [[ $# -ge 2 ]] || { echo "[ERROR] --drive-mount requires a path" >&2; exit 2; }
      DRIVE_MOUNT="$2"
      shift 2
      ;;
    --drive-mount=*)
      DRIVE_MOUNT="${1#*=}"
      shift
      ;;
    --rclone-config)
      [[ $# -ge 2 ]] || { echo "[ERROR] --rclone-config requires a path" >&2; exit 2; }
      RCLONE_CONFIG="$2"
      shift 2
      ;;
    --rclone-remote)
      [[ $# -ge 2 ]] || { echo "[ERROR] --rclone-remote requires a name" >&2; exit 2; }
      RCLONE_REMOTE="$2"
      shift 2
      ;;
    --drive-root)
      [[ $# -ge 2 ]] || { echo "[ERROR] --drive-root requires a path" >&2; exit 2; }
      DRIVE_ROOT="$2"
      shift 2
      ;;
    --env-dir)
      [[ $# -ge 2 ]] || { echo "[ERROR] --env-dir requires a path" >&2; exit 2; }
      ENV_DIR="$2"
      shift 2
      ;;
    --data-dir)
      [[ $# -ge 2 ]] || { echo "[ERROR] --data-dir requires a path" >&2; exit 2; }
      DATA_DIR="$2"
      shift 2
      ;;
    --repo-dir)
      [[ $# -ge 2 ]] || { echo "[ERROR] --repo-dir requires a path" >&2; exit 2; }
      REPO_DIR="$2"
      shift 2
      ;;
    --force-env)
      FORCE_ENV=1
      shift
      ;;
    --skip-unit-tests)
      SKIP_UNIT_TESTS=1
      shift
      ;;
    --unpack-tarball-only)
      [[ $# -ge 2 ]] || { echo "[ERROR] --unpack-tarball-only requires a tarball path" >&2; exit 2; }
      UNPACK_TARBALL_ONLY="$2"
      shift 2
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

case "$STAGE" in
  a|b|c|all) ;;
  *)
    echo "[ERROR] Invalid --stage '$STAGE' (expected: a | b | c | all)" >&2
    exit 2
    ;;
esac

# Safety guard: explicitly forbid legacy 0.1 m p1_rewards_shards in any configured path.
for _p in "$DRIVE_ROOT" "$DRIVE_MOUNT" "$DATA_DIR"; do
  if [[ "$_p" == *"p1_rewards_shards"* ]]; then
    echo "[ABORT] Legacy p1_rewards_shards path is strictly forbidden: $_p" >&2
    exit 1
  fi
done

setup_common_env() {
  unset PYTORCH_CUDA_ALLOC_CONF NVIDIA_TF32_OVERRIDE
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  export NUMEXPR_NUM_THREADS=1
  export CPL_ZIP_ENCODING="${CPL_ZIP_ENCODING:-UTF-8}"
  if [[ -d "${ENV_DIR}/share/proj" ]]; then
    export PROJ_DATA="${ENV_DIR}/share/proj"
    export PROJ_LIB="${ENV_DIR}/share/proj"
    if [[ -f "${ENV_DIR}/share/proj/copyright_and_licenses.csv" ]]; then
      export PROJ_NETWORK="OFF"
    fi
  fi
  if [[ -d "${ENV_DIR}/share/gdal" ]]; then
    export GDAL_DATA="${ENV_DIR}/share/gdal"
  fi
  if [[ -d "${ENV_DIR}/lib/gdalplugins" ]]; then
    export GDAL_DRIVER_PATH="${ENV_DIR}/lib/gdalplugins"
  fi
}

ensure_rclone() {
  if [[ -n "$RCLONE_BIN" && -x "$RCLONE_BIN" ]]; then
    return 0
  fi
  if command -v rclone >/dev/null 2>&1; then
    RCLONE_BIN="$(command -v rclone)"
    return 0
  fi
  echo "[Gate B] Installing rclone (no proxy)..."
  env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy -u ALL_PROXY -u all_proxy \
    bash -c 'curl -fsSL https://rclone.org/install.sh | bash'
  RCLONE_BIN="$(command -v rclone)"
  if [[ ! -x "$RCLONE_BIN" ]]; then
    echo "[ERROR] rclone installation failed." >&2
    exit 1
  fi
  echo "[Gate B] Installed $("$RCLONE_BIN" --version | sed -n '1p')"
}

ensure_rsync() {
  if command -v rsync >/dev/null 2>&1; then
    return 0
  fi
  echo "[Gate B] Installing rsync (no proxy)..."
  DEBIAN_FRONTEND=noninteractive env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy -u ALL_PROXY -u all_proxy \
    bash -c 'apt-get update -qq && apt-get install -y -qq rsync'
  if ! command -v rsync >/dev/null 2>&1; then
    echo "[ERROR] rsync installation failed." >&2
    exit 1
  fi
  echo "[Gate B] Installed $(rsync --version | sed -n '1p')"
}

detect_env_tar_strip() {
  local tarball="$1"
  python3 - "$tarball" << 'PYEOF'
import sys
import tarfile

first_entry = ""
with tarfile.open(sys.argv[1], "r:gz") as tf:
    while True:
        member = tf.next()
        if member is None:
            break
        name = member.name.rstrip("/")
        if name in ("", "."):
            continue
        first_entry = name
        break

if first_entry == "rfworld" or first_entry.startswith("rfworld/"):
    strip_n = 1
elif first_entry == "./rfworld" or first_entry.startswith("./rfworld/"):
    strip_n = 2
else:
    strip_n = 0
print(f"{strip_n}\t{first_entry}")
PYEOF
}

unpack_env_tarball() {
  local tarball="$1"
  local dest_dir="$2"
  local strip_n first_entry
  IFS=$'\t' read -r strip_n first_entry < <(detect_env_tar_strip "$tarball")
  echo "[Gate B] Unpacking tarball to ${dest_dir} (first entry: ${first_entry:-<empty>}, strip_components=${strip_n})..."
  rm -rf "$dest_dir"
  mkdir -p "$dest_dir"
  if (( strip_n > 0 )); then
    tar -xzf "$tarball" -C "$dest_dir" --strip-components="$strip_n"
  else
    tar -xzf "$tarball" -C "$dest_dir"
  fi
}

require_rclone_ready() {
  ensure_rclone
  if [[ ! -f "$RCLONE_CONFIG" ]]; then
    echo "[ERROR] Missing rclone config at ${RCLONE_CONFIG}. Upload your private read-only rclone_ro.conf (chmod 600) first." >&2
    exit 1
  fi
  if ! RCLONE_CONFIG="$RCLONE_CONFIG" "$RCLONE_BIN" listremotes 2>/dev/null | grep -Fxq "${RCLONE_REMOTE}:"; then
    echo "[ERROR] Remote '${RCLONE_REMOTE}:' not found in ${RCLONE_CONFIG}." >&2
    exit 1
  fi
}

rclone_noproxy() {
  HTTP_PROXY="" HTTPS_PROXY="" http_proxy="" https_proxy="" ALL_PROXY="" all_proxy="" \
    RCLONE_CONFIG="$RCLONE_CONFIG" \
    "$RCLONE_BIN" "$@"
}

gate_a() {
  echo "============================================================"
  echo "[Gate A] Colab A100 Hardware, SSD, RAM, /dev/shm & TF32 Guard"
  echo "============================================================"
  setup_common_env

  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[ABORT] nvidia-smi not found; not a GPU runtime." >&2
    exit 1
  fi
  local gpu_line gpu_name gpu_cap gpu_mem
  gpu_line="$(nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader | sed -n '1p')"
  gpu_name="$(echo "$gpu_line" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/, "", $1); print $1}')"
  gpu_cap="$(echo "$gpu_line" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/, "", $2); print $2}')"
  gpu_mem="$(echo "$gpu_line" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/, "", $3); print $3}')"
  echo "  GPU: ${gpu_name} | compute_cap=${gpu_cap} | VRAM=${gpu_mem}"
  if [[ "$gpu_name" != *"A100"* || "$gpu_cap" != "8.0" ]]; then
    echo "[ABORT] Expected NVIDIA A100 (sm_80 / compute_cap 8.0), got: ${gpu_line}" >&2
    exit 1
  fi

  local check_dir="$DISK_CHECK_PATH"
  [[ -d "$check_dir" ]] || check_dir="$(dirname "$DATA_DIR")"
  mkdir -p "$check_dir"
  local free_kb free_gib min_gib
  free_kb="$(df -Pk "$check_dir" | awk 'NR==2 {print $4}')"
  free_gib="$(awk "BEGIN {printf \"%.2f\", $free_kb/1048576}")"
  if [[ -x "${ENV_DIR}/bin/python" ]]; then
    min_gib="$MIN_DISK_POST_ENV_GIB"
    echo "  Disk (${check_dir}, post-env mode): free=${free_gib} GiB (required >= ${min_gib} GiB)"
  else
    min_gib="$MIN_DISK_PRE_ENV_GIB"
    echo "  Disk (${check_dir}, pre-env mode): free=${free_gib} GiB (required >= ${min_gib} GiB)"
  fi
  local min_kb=$((min_gib * 1024 * 1024))
  if (( free_kb < min_kb )); then
    echo "[ABORT] Free space on ${check_dir} too low: ${free_gib} GiB (< ${min_gib} GiB)." >&2
    exit 1
  fi

  if [[ -r /proc/meminfo ]]; then
    local ram_total_kb ram_avail_kb ram_total_gib ram_avail_gib min_ram_kb
    ram_total_kb="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)"
    ram_avail_kb="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
    ram_total_gib="$(awk "BEGIN {printf \"%.2f\", $ram_total_kb/1048576}")"
    ram_avail_gib="$(awk "BEGIN {printf \"%.2f\", $ram_avail_kb/1048576}")"
    min_ram_kb=$((MIN_RAM_GIB * 1024 * 1024))
    echo "  RAM: total=${ram_total_gib} GiB, avail=${ram_avail_gib} GiB (required total >= ${MIN_RAM_GIB} GiB)"
    if (( ram_total_kb < min_ram_kb )); then
      echo "[ABORT] Host RAM total too low: ${ram_total_gib} GiB (< ${MIN_RAM_GIB} GiB)." >&2
      exit 1
    fi
  else
    echo "[ABORT] /proc/meminfo unreadable; expected Linux Colab VM." >&2
    exit 1
  fi

  if [[ -d /dev/shm ]]; then
    local shm_total_kb shm_avail_kb shm_total_gib shm_avail_gib min_shm_kb
    shm_total_kb="$(df -Pk /dev/shm | awk 'NR==2 {print $2}')"
    shm_avail_kb="$(df -Pk /dev/shm | awk 'NR==2 {print $4}')"
    shm_total_gib="$(awk "BEGIN {printf \"%.2f\", $shm_total_kb/1048576}")"
    shm_avail_gib="$(awk "BEGIN {printf \"%.2f\", $shm_avail_kb/1048576}")"
    min_shm_kb=$((MIN_SHM_GIB * 1024 * 1024))
    echo "  /dev/shm: total=${shm_total_gib} GiB, avail=${shm_avail_gib} GiB (required >= ${MIN_SHM_GIB} GiB)"
    if (( shm_total_kb < min_shm_kb )); then
      echo "[ABORT] /dev/shm size too small: ${shm_total_gib} GiB (< ${MIN_SHM_GIB} GiB)." >&2
      exit 1
    fi
  else
    echo "[ABORT] /dev/shm not found." >&2
    exit 1
  fi

  echo "  Env guards: PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF-<unset>} NVIDIA_TF32_OVERRIDE=${NVIDIA_TF32_OVERRIDE-<unset>} OMP/MKL/OPENBLAS/NUMEXPR=${OMP_NUM_THREADS}"
  echo "[Gate A] PASS"
}

gate_b() {
  echo "============================================================"
  echo "[Gate B] Python 3.9 Env Unpack, Parity Patches, Probe & Tests"
  echo "============================================================"
  setup_common_env
  ensure_rsync
  mkdir -p "${WORK_ROOT}/tmp"

  local marker="${ENV_DIR}/.rfworld_parity_patched_v1"
  if [[ "$FORCE_ENV" -eq 1 || ! -f "$marker" || ! -x "${ENV_DIR}/bin/python" ]]; then
    local tarball="${WORK_ROOT}/tmp/rfworld_py39_env.tar.gz"
    if [[ -n "$DRIVE_MOUNT" ]]; then
      local src_tar="${DRIVE_MOUNT}/env_locks/rfworld_py39_env.tar.gz"
      [[ -f "$src_tar" ]] || { echo "[ERROR] Missing env tarball in Drive mount: $src_tar" >&2; exit 1; }
      echo "[Gate B] Copying env tarball from Drive mount ${src_tar}..."
      cp -f "$src_tar" "$tarball"
    else
      require_rclone_ready
      echo "[Gate B] Downloading env_locks/rfworld_py39_env.tar.gz (no proxy)..."
      rclone_noproxy copyto \
        "${RCLONE_REMOTE}:${DRIVE_ROOT}/env_locks/rfworld_py39_env.tar.gz" \
        "$tarball" \
        --retries 5 --low-level-retries 10 --stats 15s
    fi

    local act_bytes act_md5
    act_bytes="$(stat -c %s "$tarball" 2>/dev/null || stat -f %z "$tarball")"
    if [[ "$act_bytes" != "$EXPECTED_ENV_TARBALL_BYTES" ]]; then
      echo "[ABORT] Env tarball byte size mismatch: got ${act_bytes}, expected ${EXPECTED_ENV_TARBALL_BYTES}" >&2
      exit 1
    fi
    act_md5="$(md5sum "$tarball" | awk '{print $1}')"
    if [[ "$act_md5" != "$EXPECTED_ENV_TARBALL_MD5" ]]; then
      echo "[ABORT] Env tarball MD5 mismatch: got ${act_md5}, expected ${EXPECTED_ENV_TARBALL_MD5}" >&2
      exit 1
    fi
    echo "[Gate B] Verified env tarball MD5=${act_md5} (${act_bytes} bytes)."

    unpack_env_tarball "$tarball" "$ENV_DIR"
    rm -f "$tarball"

    if [[ -x "${ENV_DIR}/bin/conda-unpack" ]]; then
      echo "[Gate B] Running conda-unpack..."
      "${ENV_DIR}/bin/conda-unpack"
    fi

    [[ -x "${ENV_DIR}/bin/python" ]] || { echo "[ABORT] ${ENV_DIR}/bin/python missing after unpack." >&2; exit 1; }

    echo "[Gate B] Applying 2 required Server A parity patches via python -m pip (no proxy)..."
    HTTP_PROXY="" HTTPS_PROXY="" http_proxy="" https_proxy="" ALL_PROXY="" all_proxy="" \
      "${ENV_DIR}/bin/python" -m pip install --no-cache-dir --no-deps --force-reinstall \
      timm==0.9.16

    HTTP_PROXY="" HTTPS_PROXY="" http_proxy="" https_proxy="" ALL_PROXY="" all_proxy="" \
      "${ENV_DIR}/bin/python" -m pip install --no-cache-dir --no-deps --force-reinstall \
      torch==2.0.1+cu118 torchvision==0.15.2+cu118 \
      --index-url https://download.pytorch.org/whl/cu118

    touch "$marker"
  else
    echo "[Gate B] Reusing already-patched env at ${ENV_DIR} (pass --force-env to rebuild)."
  fi

  setup_common_env
  export PATH="${ENV_DIR}/bin:$PATH"
  export PYTHONPATH="${REPO_DIR}/RFWorld:${REPO_DIR}/kit"

  echo "[Gate B] Running Python parity & upstream RFWorld tree SHA-256 probe..."
  "${ENV_DIR}/bin/python" - "$REPO_DIR" "$EXPECTED_RFWORLD_TREE_SHA256" "$EXPECTED_RFWORLD_FILE_COUNT" << 'PYEOF'
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

repo_dir = Path(sys.argv[1]).resolve()
exp_tree_sha = sys.argv[2]
exp_file_count = int(sys.argv[3])
rfworld_dir = repo_dir / "RFWorld"

assert sys.version_info[:2] == (3, 9), f"Expected Python 3.9.x, got {sys.version}"
assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") is None, "PYTORCH_CUDA_ALLOC_CONF must be unset"
assert os.environ.get("NVIDIA_TF32_OVERRIDE") is None, "NVIDIA_TF32_OVERRIDE must be unset"

import cv2
import hydra
import numpy as np
import omegaconf
import pytorch_lightning as pl
import scipy
import shapely
import timm
import torch
import torchvision

assert torch.__version__ == "2.0.1+cu118", f"torch mismatch: {torch.__version__}"
assert torch.version.cuda == "11.8", f"cuda build mismatch: {torch.version.cuda}"
assert torch.backends.cudnn.version() == 8700, f"cudnn mismatch: {torch.backends.cudnn.version()}"
assert torchvision.__version__ == "0.15.2+cu118", f"torchvision mismatch: {torchvision.__version__}"
assert pl.__version__ == "2.2.1", f"pytorch_lightning mismatch: {pl.__version__}"
assert timm.__version__ == "0.9.16", f"timm mismatch: {timm.__version__}"
assert np.__version__ == "1.23.4", f"numpy mismatch: {np.__version__}"
assert scipy.__version__ == "1.13.1", f"scipy mismatch: {scipy.__version__}"
assert shapely.__version__ == "2.0.7", f"shapely mismatch: {shapely.__version__}"
assert hydra.__version__ == "1.1.0", f"hydra mismatch: {hydra.__version__}"
assert omegaconf.__version__ == "2.1.2", f"omegaconf mismatch: {omegaconf.__version__}"
assert cv2.__version__.startswith("4.9.0"), f"cv2 mismatch: {cv2.__version__}"

assert torch.cuda.is_available(), "CUDA unavailable"
cap = torch.cuda.get_device_capability(0)
assert cap == (8, 0), f"Expected A100 sm_80 (8, 0), got {cap}"
assert torch.backends.cuda.matmul.allow_tf32 is False, (
    f"matmul.allow_tf32 must be False, got {torch.backends.cuda.matmul.allow_tf32}"
)
assert torch.backends.cudnn.allow_tf32 is True, (
    f"cudnn.allow_tf32 must be True, got {torch.backends.cudnn.allow_tf32}"
)
assert torch.get_float32_matmul_precision() == "highest", (
    f"float32_matmul_precision must be 'highest', got {torch.get_float32_matmul_precision()}"
)

import navsim
import nuplan  # noqa: F401
from navsim.agents.RFWorld.RFWorld_agent import RFWorldAgent  # noqa: F401
from navsim.agents.RFWorld.configs.default import RFWorldConfig  # noqa: F401

assert os.environ.get("PROJ_DATA"), "PROJ_DATA must be set for nuplan/pyproj"
assert os.environ.get("GDAL_DATA"), "GDAL_DATA must be set for nuplan/gdal"

navsim_file = Path(navsim.__file__).resolve()
assert navsim_file.is_relative_to(rfworld_dir), (
    f"navsim.__file__ ({navsim_file}) is NOT inside {rfworld_dir}"
)

# Canonical 147-file RFWorld tree SHA-256
h = hashlib.sha256()
entries = []
for p in rfworld_dir.rglob("*"):
    if not p.is_file():
        continue
    rel = p.relative_to(rfworld_dir)
    if any(part in (".git", "__pycache__") or part.endswith(".egg-info") for part in rel.parts):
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
tree_sha = h.hexdigest()
assert len(entries) == exp_file_count and tree_sha == exp_tree_sha, (
    f"RFWorld tree mismatch: files={len(entries)} sha={tree_sha}"
)

if (repo_dir / ".git").exists():
    tag_rc = subprocess.run(
        ["git", "rev-parse", "--verify", "refs/tags/upstream-e7435529"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
    ).returncode
    if tag_rc == 0:
        diff = subprocess.check_output(
            ["git", "diff", "upstream-e7435529", "--", "RFWorld/"],
            cwd=str(repo_dir),
            text=True,
        ).strip()
        assert diff == "", f"RFWorld/ differs from upstream-e7435529:\n{diff}"

print(
    json.dumps(
        {
            "gate_b_probe": "PASS",
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cudnn": torch.backends.cudnn.version(),
            "torchvision": torchvision.__version__,
            "pytorch_lightning": pl.__version__,
            "timm": timm.__version__,
            "numpy": np.__version__,
            "gpu_name": torch.cuda.get_device_name(0),
            "device_capability": list(cap),
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "navsim_file": str(navsim_file),
            "rfworld_file_count": len(entries),
            "rfworld_tree_sha256": tree_sha,
        },
        indent=2,
    )
)
PYEOF

  if [[ "$SKIP_UNIT_TESTS" -eq 0 ]]; then
    echo "[Gate B] Running offline unittest suite in ${REPO_DIR}..."
    (cd "$REPO_DIR" && "${ENV_DIR}/bin/python" -B -m unittest discover -s tests -v)
  fi
  echo "[Gate B] PASS"
}

gate_c() {
  echo "============================================================"
  echo "[Gate C] Local SSD Data Staging (450 files, 132.344 GiB) & Verification"
  echo "============================================================"
  setup_common_env

  local core_dest="${DATA_DIR}/core"
  local rewards_dest="${DATA_DIR}/rewards"
  local static_ckpt_dir="${DATA_DIR}/static/checkpoints"
  local static_plan_dir="${DATA_DIR}/static/planning"

  mkdir -p "${core_dest}"/{features,semantic,targets,splits} \
    "${rewards_dest}" "${static_ckpt_dir}" "${static_plan_dir}"

  if [[ -n "$DRIVE_MOUNT" ]]; then
    echo "[Gate C] Mode: local Drive mount copy (${DRIVE_MOUNT} -> ${DATA_DIR}, NO training over FUSE)"
    [[ -d "${DRIVE_MOUNT}/core" ]] || { echo "[ERROR] Missing ${DRIVE_MOUNT}/core" >&2; exit 1; }

    echo "[1/7] Copying core/splits/..."
    cp -a "${DRIVE_MOUNT}/core/splits/." "${core_dest}/splits/"

    echo "[2/7] Copying core/manifest.json..."
    cp -a "${DRIVE_MOUNT}/core/manifest.json" "${core_dest}/manifest.json"
    cp -a "${DRIVE_MOUNT}/core/manifest.json" "${rewards_dest}/manifest.json"

    echo "[3/7] Copying core/targets/trajectories_* (excluding sqlite)..."
    find "${DRIVE_MOUNT}/core/targets" -maxdepth 1 -type f -name 'trajectories_*' -exec cp -a {} "${core_dest}/targets/" \;

    echo "[4/7] Copying core/semantic/ (86 files)..."
    cp -a "${DRIVE_MOUNT}/core/semantic/." "${core_dest}/semantic/"

    echo "[5/7] Copying core/features/ (270 files)..."
    cp -a "${DRIVE_MOUNT}/core/features/." "${core_dest}/features/"

    echo "[6/7] Copying finalized 5.0 m core/targets/pdm_scores_1024.sqlite & rebuild report..."
    cp -a "${DRIVE_MOUNT}/core/targets/pdm_scores_1024.sqlite" "${rewards_dest}/pdm_scores_1024.sqlite"
    cp -a "${DRIVE_MOUNT}/p0_reports/p1_1_yaml_ep5_rebuild_report.json" "${rewards_dest}/p1_1_yaml_ep5_rebuild_report.json"

    echo "[7/7] Copying static_assets/{resnet34.pth,trajectory_anchors_1024.npy}..."
    cp -a "${DRIVE_MOUNT}/static_assets/resnet34.pth" "${static_ckpt_dir}/resnet34.pth"
    cp -a "${DRIVE_MOUNT}/static_assets/trajectory_anchors_1024.npy" "${static_plan_dir}/trajectory_anchors_1024.npy"
  else
    require_rclone_ready
    echo "[Gate C] Mode: no-proxy rclone (${RCLONE_REMOTE}:${DRIVE_ROOT} -> ${DATA_DIR})"
    local rclone_flags=(
      --transfers 8
      --checkers 16
      --stats 30s
      --retries 5
      --low-level-retries 10
    )

    echo "[1/7] Pulling core/splits/ (3 files)..."
    rclone_noproxy copy "${RCLONE_REMOTE}:${DRIVE_ROOT}/core/splits" "${core_dest}/splits" "${rclone_flags[@]}"

    echo "[2/7] Pulling core/manifest.json..."
    rclone_noproxy copyto "${RCLONE_REMOTE}:${DRIVE_ROOT}/core/manifest.json" "${core_dest}/manifest.json" --retries 5 --low-level-retries 10
    cp -f "${core_dest}/manifest.json" "${rewards_dest}/manifest.json"

    echo "[3/7] Pulling core/targets/ (ONLY trajectories_*, explicitly excluding sqlite & val_metric_cache)..."
    rclone_noproxy copy "${RCLONE_REMOTE}:${DRIVE_ROOT}/core/targets" "${core_dest}/targets" \
      --include "trajectories_*" \
      --exclude "*" \
      "${rclone_flags[@]}"

    echo "[4/7] Pulling core/semantic/ (86 files, 28.435 GiB)..."
    rclone_noproxy copy "${RCLONE_REMOTE}:${DRIVE_ROOT}/core/semantic" "${core_dest}/semantic" "${rclone_flags[@]}"

    echo "[5/7] Pulling core/features/ (270 files, 100.970 GiB)..."
    rclone_noproxy copy "${RCLONE_REMOTE}:${DRIVE_ROOT}/core/features" "${core_dest}/features" "${rclone_flags[@]}"

    echo "[6/7] Pulling finalized 5.0 m core/targets/pdm_scores_1024.sqlite (2.810 GiB) & rebuild report (NEVER p1_rewards_shards/)..."
    rclone_noproxy copyto \
      "${RCLONE_REMOTE}:${DRIVE_ROOT}/core/targets/pdm_scores_1024.sqlite" \
      "${rewards_dest}/pdm_scores_1024.sqlite" \
      --retries 5 --low-level-retries 10 --stats 30s
    rclone_noproxy copyto \
      "${RCLONE_REMOTE}:${DRIVE_ROOT}/p0_reports/p1_1_yaml_ep5_rebuild_report.json" \
      "${rewards_dest}/p1_1_yaml_ep5_rebuild_report.json" \
      --retries 5 --low-level-retries 10

    echo "[7/7] Pulling static_assets/{resnet34.pth,trajectory_anchors_1024.npy}..."
    rclone_noproxy copyto \
      "${RCLONE_REMOTE}:${DRIVE_ROOT}/static_assets/resnet34.pth" \
      "${static_ckpt_dir}/resnet34.pth" \
      --retries 5 --low-level-retries 10
    rclone_noproxy copyto \
      "${RCLONE_REMOTE}:${DRIVE_ROOT}/static_assets/trajectory_anchors_1024.npy" \
      "${static_plan_dir}/trajectory_anchors_1024.npy" \
      --retries 5 --low-level-retries 10
  fi

  # Hard structural exclusions
  if [[ -e "${core_dest}/val_metric_cache" ]]; then
    echo "[ABORT] val_metric_cache/ must NOT be staged into ${core_dest}!" >&2
    exit 1
  fi
  if find "${core_dest}/targets" -maxdepth 1 -name '*.sqlite*' | grep -q .; then
    echo "[ABORT] Stray SQLite file found inside ${core_dest}/targets/! Keep 5.0m DB strictly in ${rewards_dest}." >&2
    exit 1
  fi

  local py_bin="${ENV_DIR}/bin/python"
  [[ -x "$py_bin" ]] || py_bin="$(command -v python3)"

  echo "[Gate C] Verifying exact SHA-256s of static assets, manifest, 5.0 m SQLite (ALWAYS full SHA-256), report & split..."
  PYTHONPATH="${REPO_DIR}/kit" "$py_bin" - \
    "${core_dest}" "${rewards_dest}" "${static_ckpt_dir}/resnet34.pth" "${static_plan_dir}/trajectory_anchors_1024.npy" \
    "${EXPECTED_RESNET34_SHA256}" "${EXPECTED_ANCHOR_SHA256}" "${EXPECTED_MANIFEST_SHA256}" \
    "${EXPECTED_REWARD_DB_SHA256}" "${EXPECTED_SPLIT_SHA256}" "${EXPECTED_REWARD_PROTOCOL}" \
    "${EXPECTED_TRAIN_COUNT}" "${EXPECTED_VAL_COUNT}" "${EXPECTED_TOTAL_COUNT}" << 'PYEOF'
import json
import sys
from pathlib import Path

from pack_io import SQLiteRewardReader, compute_split_sha256, load_token_list, sha256_file

core_dir = Path(sys.argv[1])
rewards_dir = Path(sys.argv[2])
resnet_p = Path(sys.argv[3])
anchor_p = Path(sys.argv[4])
exp_resnet = sys.argv[5]
exp_anchor = sys.argv[6]
exp_manifest = sys.argv[7]
exp_db = sys.argv[8]
exp_split = sys.argv[9]
exp_proto = sys.argv[10]
exp_train = int(sys.argv[11])
exp_val = int(sys.argv[12])
exp_total = int(sys.argv[13])

checks = [
    ("resnet34.pth", resnet_p, exp_resnet),
    ("trajectory_anchors_1024.npy", anchor_p, exp_anchor),
    ("core/manifest.json", core_dir / "manifest.json", exp_manifest),
    ("rewards/manifest.json", rewards_dir / "manifest.json", exp_manifest),
    ("rewards/pdm_scores_1024.sqlite", rewards_dir / "pdm_scores_1024.sqlite", exp_db),
]
for label, path, exp_sha in checks:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required staged file: {label} ({path})")
    act_sha = sha256_file(path)
    if act_sha != exp_sha:
        raise ValueError(f"SHA-256 mismatch for {label}: got {act_sha}, expected {exp_sha}")

report_p = rewards_dir / "p1_1_yaml_ep5_rebuild_report.json"
if not report_p.is_file():
    raise FileNotFoundError(f"Missing rebuild report: {report_p}")
report = json.loads(report_p.read_text(encoding="utf-8-sig"))
assert report.get("protocol_version") == exp_proto, f"report protocol mismatch: {report.get('protocol_version')}"
assert float(report.get("ep_threshold_m", -1)) == 5.0, f"report ep_threshold_m != 5.0: {report.get('ep_threshold_m')}"
assert int(report.get("token_count", -1)) == exp_total, f"report token_count mismatch: {report.get('token_count')}"
assert report.get("anchor_sha256") == exp_anchor, "report anchor_sha256 mismatch"
assert report.get("split_sha256") == exp_split, "report split_sha256 mismatch"
if "db_sha256" in report:
    assert report["db_sha256"] == exp_db, "report db_sha256 mismatch"

tr = load_token_list(core_dir / "splits" / "train_tokens.json")
va = load_token_list(core_dir / "splits" / "val_tokens.json")
assert len(tr) == exp_train and len(va) == exp_val, f"split count mismatch: {len(tr)}/{len(va)}"
act_split = compute_split_sha256(tr, va)
assert act_split == exp_split, f"split_sha256 mismatch: {act_split} != {exp_split}"

with SQLiteRewardReader(rewards_dir / "pdm_scores_1024.sqlite") as reader:
    meta = reader.meta()
    assert meta.get("protocol_version") == exp_proto, f"SQLite protocol mismatch: {meta.get('protocol_version')}"
    assert meta.get("anchor_sha256") == exp_anchor, f"SQLite anchor mismatch: {meta.get('anchor_sha256')}"
    assert int(meta.get("token_count", -1)) == exp_total, f"SQLite meta count mismatch: {meta.get('token_count')}"
    assert reader.count() == exp_total, f"SQLite row count mismatch: {reader.count()}"

# Verify exact 450 staged training files (excluding the mirror rewards/manifest.json)
n_feat = sum(1 for p in (core_dir / "features").iterdir() if p.is_file())
n_sem = sum(1 for p in (core_dir / "semantic").iterdir() if p.is_file())
n_traj = sum(1 for p in (core_dir / "targets").iterdir() if p.is_file())
n_splits = sum(1 for p in (core_dir / "splits").iterdir() if p.is_file())
staged_training_files = n_feat + n_sem + n_traj + n_splits + 5  # + core/manifest + sqlite + report + resnet34 + anchors
assert (n_feat, n_sem, n_traj, n_splits) == (270, 86, 86, 3), (
    f"Unexpected core file counts: feat={n_feat}, sem={n_sem}, traj={n_traj}, splits={n_splits} "
    "(expected 270/86/86/3)"
)
assert staged_training_files == 450, f"Expected 450 training files, got {staged_training_files}"

print(
    json.dumps(
        {
            "gate_c_assets": "PASS",
            "staged_training_files": staged_training_files,
            "resnet34_sha256": exp_resnet,
            "anchor_sha256": exp_anchor,
            "manifest_sha256": exp_manifest,
            "reward_db_sha256": exp_db,
            "split_sha256": act_split,
            "protocol_version": exp_proto,
        },
        indent=2,
    )
)
PYEOF

  local verify_args=(--stage verify)
  if [[ "$FAST_VERIFY" -eq 1 ]]; then
    verify_args+=(--fast)
  fi

  echo "[Gate C] Invoking orig_run/pull_core_from_drive.sh ${verify_args[*]} (pure Python)..."
  HTTP_PROXY="" HTTPS_PROXY="" http_proxy="" https_proxy="" \
    PYTHON_BIN="$py_bin" \
    KIT_DIR="${REPO_DIR}/kit" \
    CORE_DEST="${core_dest}" \
    REWARDS_DEST="${rewards_dest}" \
    bash "${REPO_DIR}/orig_run/pull_core_from_drive.sh" "${verify_args[@]}"

  echo "[Gate C] PASS"
}

if [[ -n "$UNPACK_TARBALL_ONLY" ]]; then
  unpack_env_tarball "$UNPACK_TARBALL_ONLY" "$ENV_DIR"
  exit 0
fi

case "$STAGE" in
  a) gate_a ;;
  b) gate_b ;;
  c) gate_c ;;
  all)
    gate_a
    gate_b
    gate_c
    ;;
esac
