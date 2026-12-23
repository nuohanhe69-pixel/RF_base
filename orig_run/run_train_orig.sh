#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

ORIG_ROOT="${ORIG_ROOT:-/home/hnh/rfworld_work/orig_run}"
RFWORLD_REPO="${RFWORLD_REPO:-$REPO_ROOT/RFWorld}"
KIT_DIR="${KIT_DIR:-$REPO_ROOT/kit}"
CONDA_ENV="${CONDA_ENV:-/home/hnh/rfworld_work/conda_env}"

export PATH="/usr/lib/wsl/lib:${CONDA_ENV}/bin:$PATH"
export PYTHONPATH="${RFWORLD_REPO}:${KIT_DIR}"
export RFWORLD_DATA_ROOT="${RFWORLD_DATA_ROOT:-/home/hnh/rfworld_work/dataset}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$RFWORLD_DATA_ROOT}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$RFWORLD_DATA_ROOT/maps}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
unset PYTORCH_CUDA_ALLOC_CONF

if [[ -d "${CONDA_ENV}/share/proj" ]]; then
  export PROJ_DATA="${PROJ_DATA:-${CONDA_ENV}/share/proj}"
  export PROJ_LIB="${PROJ_LIB:-${CONDA_ENV}/share/proj}"
  if [[ -f "${CONDA_ENV}/share/proj/copyright_and_licenses.csv" ]]; then
    export PROJ_NETWORK="${PROJ_NETWORK:-OFF}"
  fi
fi
if [[ -d "${CONDA_ENV}/share/gdal" ]]; then
  export GDAL_DATA="${GDAL_DATA:-${CONDA_ENV}/share/gdal}"
fi
if [[ -d "${CONDA_ENV}/lib/gdalplugins" ]]; then
  export GDAL_DRIVER_PATH="${GDAL_DRIVER_PATH:-${CONDA_ENV}/lib/gdalplugins}"
fi
export CPL_ZIP_ENCODING="${CPL_ZIP_ENCODING:-UTF-8}"

export TMPDIR="${TMPDIR:-/home/hnh/rfworld_work/tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/home/hnh/rfworld_work/home/.cache}"
export TORCH_HOME="${TORCH_HOME:-/home/hnh/rfworld_work/home/.cache/torch}"
export HF_HOME="${HF_HOME:-/home/hnh/rfworld_work/home/.cache/huggingface}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME"

CORE_ROOT="${CORE_ROOT:-/mnt/d/hnh_rfworld/rfworld_core}"
REWARD_DB="${REWARD_DB:-$ORIG_ROOT/rewards/pdm_scores_1024.sqlite}"
OUTPUT_DIR="${OUTPUT_DIR:-$ORIG_ROOT/exp/rfworld_orig_seed1}"

EXTRA_ARGS=()
if [[ -n "${NUM_WORKERS:-}" ]]; then
  EXTRA_ARGS+=(--num-workers "$NUM_WORKERS")
fi

if [[ "${SKIP_SAFETY_GUARD:-0}" != "1" ]]; then
  bash "$SCRIPT_DIR/check_host_safety.sh"
fi

exec python -u "$SCRIPT_DIR/train_rfworld_original_sharded.py" \
  --rfworld-repo "$RFWORLD_REPO" \
  --kit-dir "$KIT_DIR" \
  --core-root "$CORE_ROOT" \
  --reward-db "$REWARD_DB" \
  --output-dir "$OUTPUT_DIR" \
  "${EXTRA_ARGS[@]}" \
  "$@"
