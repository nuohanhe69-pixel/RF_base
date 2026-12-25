#!/usr/bin/env bash
set -euo pipefail

# Colab A100 launcher & Gate D verification runner for unpatched RFWorld (e7435529).
# Runs inside the Colab Linux VM (default workspace: /content).
# Zero /home/hnh or /mnt/d defaults; never touches RFWorld/.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

WORK_ROOT="${WORK_ROOT:-/content/rfworld_work}"
DATA_ROOT="${DATA_ROOT:-/content/rfworld_data}"
CONDA_ENV="${CONDA_ENV:-/content/rfworld_env}"
RFWORLD_REPO="${RFWORLD_REPO:-$REPO_ROOT/RFWorld}"
KIT_DIR="${KIT_DIR:-$REPO_ROOT/kit}"

CORE_ROOT="${CORE_ROOT:-$DATA_ROOT/core}"
REWARD_DB="${REWARD_DB:-$DATA_ROOT/rewards/pdm_scores_1024.sqlite}"
STATIC_ROOT="${STATIC_ROOT:-$DATA_ROOT/static}"
RESNET34_PATH="${RESNET34_PATH:-$STATIC_ROOT/checkpoints/resnet34.pth}"
ANCHOR_PATH="${ANCHOR_PATH:-$STATIC_ROOT/planning/trajectory_anchors_1024.npy}"
OUTPUT_DIR="${OUTPUT_DIR:-$WORK_ROOT/exp/rfworld_orig_seed1}"
PILOT_ROOT="${PILOT_ROOT:-$WORK_ROOT/pilot}"

NUM_WORKERS="${NUM_WORKERS:-4}"
SESSION_MAX_HOURS="${SESSION_MAX_HOURS:-10.5}"
SESSION_ELAPSED_HOURS="${SESSION_ELAPSED_HOURS:-}"
CU_BUDGET="${CU_BUDGET:-284.65}"
LIVE_CU_PER_HOUR="${LIVE_CU_PER_HOUR:-}"
MIN_DISK_FREE_GIB="${MIN_DISK_FREE_GIB:-10}"
MIN_RAM_AVAIL_GIB="${MIN_RAM_AVAIL_GIB:-8}"

# Pinned canonical reproduction constants (must match train_rfworld_original_sharded.py)
EXPECTED_RFWORLD_TREE_SHA256="60f0652049bfd91fd3f89618c8ed12abc40a396515f6e9f0b50f8bb3a1373576"
EXPECTED_RESNET34_SHA256="f6c1d7785b5d0e796a83f9643fe2cb952ac95740daa9fb2d5c8c6514fdadaeb3"
EXPECTED_ANCHOR_SHA256="f656b335dd6fc914d8e0c2220b59a076a416ab6670df3f07127bc2fe1988ffcc"
EXPECTED_REWARD_DB_SHA256="4802420d83a8b55a8ef48ffe244ee5e98da5646915242135271dc9e44dbf9726"
SNAPSHOT_STEP=146300
TRAIN_STEPS_PER_EPOCH=5320
VAL_STEPS_PER_EPOCH=1137

MODE=""
KEEP_PILOT=0
FORCE_ENTER_EP27=0
SKIP_GPU_GUARD=0
PASSTHROUGH_ARGS=()

usage() {
  cat << 'EOF'
Usage: run_train_colab.sh (--gate-d | --train | --resume) [OPTIONS] [-- EXTRA_TRAIN_ARGS...]

Modes (pick exactly one):
  --gate-d                      Run Gate D (B1 synthetic 2->3 ep resume + snapshot reload,
                                B2 6-ep real-shard 5-ep cadence rolling last.ckpt + post-val
                                is_eval=False, B3 2-ep 50-train/10-val throughput + 50-ep CU
                                projection + 61 agent_* zero-AdamW-moment check) under
                                /content/rfworld_work/pilot/, then clean pilot outputs.
  --train                       Launch fresh formal 50-epoch reproduction (seed=1, bs=16,
                                16-mixed, val/weights every 5 ep, snapshot step 146300).
  --resume                      Resume formal 50-epoch reproduction from OUTPUT_DIR/checkpoints/last.ckpt
                                with pre-resume Epoch-27 atomic-rule & snapshot-pair checks.

Options:
  --output-dir PATH             Canonical output dir (default: /content/rfworld_work/exp/rfworld_orig_seed1)
  --num-workers N               DataLoader workers (default: 4)
  --session-max-hours H         Target clean-stop boundary in hours (default: 10.5)
  --session-elapsed-hours H     Override VM elapsed hours for Epoch-27 atomic-rule check
  --live-cu-per-hour RATE       Live A100 CU/h rate from `colab usage` for Gate D B3 projection
  --cu-budget CU                Remaining Colab CU budget (default: 284.65)
  --keep-pilot                  Do not delete pilot dir after Gate D passes
  --force-enter-ep27            Override Epoch-27 atomic-rule guard on --resume
  --skip-gpu-guard              Skip nvidia-smi/torch GPU check (testing only)
  -h, --help                    Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gate-d)
      [[ -z "$MODE" ]] || { echo "[ERROR] Specify only one of --gate-d, --train, --resume" >&2; exit 2; }
      MODE="gate-d"
      shift
      ;;
    --train)
      [[ -z "$MODE" ]] || { echo "[ERROR] Specify only one of --gate-d, --train, --resume" >&2; exit 2; }
      MODE="train"
      shift
      ;;
    --resume)
      [[ -z "$MODE" ]] || { echo "[ERROR] Specify only one of --gate-d, --train, --resume" >&2; exit 2; }
      MODE="resume"
      shift
      ;;
    --output-dir)
      [[ $# -ge 2 ]] || { echo "[ERROR] --output-dir requires a path" >&2; exit 2; }
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --num-workers)
      [[ $# -ge 2 ]] || { echo "[ERROR] --num-workers requires an integer" >&2; exit 2; }
      NUM_WORKERS="$2"
      shift 2
      ;;
    --session-max-hours)
      [[ $# -ge 2 ]] || { echo "[ERROR] --session-max-hours requires a number" >&2; exit 2; }
      SESSION_MAX_HOURS="$2"
      shift 2
      ;;
    --session-elapsed-hours)
      [[ $# -ge 2 ]] || { echo "[ERROR] --session-elapsed-hours requires a number" >&2; exit 2; }
      SESSION_ELAPSED_HOURS="$2"
      shift 2
      ;;
    --live-cu-per-hour)
      [[ $# -ge 2 ]] || { echo "[ERROR] --live-cu-per-hour requires a number" >&2; exit 2; }
      LIVE_CU_PER_HOUR="$2"
      shift 2
      ;;
    --cu-budget)
      [[ $# -ge 2 ]] || { echo "[ERROR] --cu-budget requires a number" >&2; exit 2; }
      CU_BUDGET="$2"
      shift 2
      ;;
    --keep-pilot)
      KEEP_PILOT=1
      shift
      ;;
    --force-enter-ep27)
      FORCE_ENTER_EP27=1
      shift
      ;;
    --skip-gpu-guard)
      SKIP_GPU_GUARD=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      PASSTHROUGH_ARGS+=("$@")
      break
      ;;
    *)
      PASSTHROUGH_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$MODE" ]]; then
  echo "[ERROR] Must specify one mode: --gate-d, --train, or --resume" >&2
  usage >&2
  exit 2
fi

# Never point --output-dir directly at Google Drive FUSE!
if [[ "$OUTPUT_DIR" == /content/drive* ]]; then
  echo "[ABORT] Refusing --output-dir inside Google Drive FUSE (${OUTPUT_DIR}); always write checkpoints to local /content SSD and sync atomically." >&2
  exit 1
fi

# Environment setup: exact Server A / unpatched RFWorld parity
unset PYTORCH_CUDA_ALLOC_CONF NVIDIA_TF32_OVERRIDE
export PATH="${CONDA_ENV}/bin:$PATH"
export PYTHONPATH="${RFWORLD_REPO}:${KIT_DIR}"
export RFWORLD_DATA_ROOT="${STATIC_ROOT}"
export OPENSCENE_DATA_ROOT="${STATIC_ROOT}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$STATIC_ROOT/maps}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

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

export TMPDIR="${TMPDIR:-$WORK_ROOT/tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$WORK_ROOT/cache}"
export TORCH_HOME="${TORCH_HOME:-$WORK_ROOT/cache/torch}"
export HF_HOME="${HF_HOME:-$WORK_ROOT/cache/huggingface}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME"

PYTHON_BIN="${CONDA_ENV}/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "[ABORT] Expected patched Python 3.9 interpreter at ${PYTHON_BIN}. Run orig_run/colab_bootstrap_and_stage.sh --stage b first." >&2
  exit 1
fi

run_host_and_gpu_guards() {
  local disk_target="/content"
  [[ -d "$disk_target" ]] || disk_target="$(dirname "$OUTPUT_DIR")"
  mkdir -p "$disk_target"
  local free_kb free_gib min_kb
  free_kb="$(df -Pk "$disk_target" | awk 'NR==2 {print $4}')"
  free_gib="$(awk "BEGIN {printf \"%.2f\", $free_kb/1048576}")"
  min_kb=$((MIN_DISK_FREE_GIB * 1024 * 1024))
  if (( free_kb < min_kb )); then
    echo "[ABORT] Free space on ${disk_target} too low: ${free_gib} GiB (< ${MIN_DISK_FREE_GIB} GiB guard)." >&2
    exit 1
  fi

  if [[ -r /proc/meminfo ]]; then
    local ram_avail_kb ram_avail_gib min_ram_kb
    ram_avail_kb="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
    ram_avail_gib="$(awk "BEGIN {printf \"%.2f\", $ram_avail_kb/1048576}")"
    min_ram_kb=$((MIN_RAM_AVAIL_GIB * 1024 * 1024))
    if (( ram_avail_kb < min_ram_kb )); then
      echo "[ABORT] Available RAM too low: ${ram_avail_gib} GiB (< ${MIN_RAM_AVAIL_GIB} GiB guard)." >&2
      exit 1
    fi
    echo "[Guard] Disk (${disk_target}): ${free_gib} GiB free | RAM avail: ${ram_avail_gib} GiB"
  else
    echo "[ABORT] /proc/meminfo unreadable; expected Linux Colab VM." >&2
    exit 1
  fi

  if [[ "$SKIP_GPU_GUARD" -eq 0 ]]; then
    if ! command -v nvidia-smi >/dev/null 2>&1; then
      echo "[ABORT] nvidia-smi not found." >&2
      exit 1
    fi
    local gpu_line
    gpu_line="$(nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader | sed -n '1p')"
    if [[ "$gpu_line" != *"A100"* || "$gpu_line" != *"8.0"* ]]; then
      echo "[ABORT] Expected NVIDIA A100 (8.0), got: ${gpu_line}" >&2
      exit 1
    fi
    "$PYTHON_BIN" - << 'PYEOF'
import os
import torch

assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") is None, "PYTORCH_CUDA_ALLOC_CONF must be unset"
assert os.environ.get("NVIDIA_TF32_OVERRIDE") is None, "NVIDIA_TF32_OVERRIDE must be unset"
assert torch.cuda.is_available(), "CUDA unavailable"
cap = torch.cuda.get_device_capability(0)
assert cap == (8, 0), f"Expected sm_80 (8,0), got {cap}"
assert torch.backends.cuda.matmul.allow_tf32 is False, "matmul.allow_tf32 must be False"
assert torch.backends.cudnn.allow_tf32 is True, "cudnn.allow_tf32 must be True"
assert torch.get_float32_matmul_precision() == "highest", "float32_matmul_precision must be 'highest'"
print(
    f"[Guard] A100 TF32 parity OK | gpu={torch.cuda.get_device_name(0)} | cap={cap} | "
    f"torch={torch.__version__} | cudnn={torch.backends.cudnn.version()} | "
    f"matmul_tf32={torch.backends.cuda.matmul.allow_tf32} | cudnn_tf32={torch.backends.cudnn.allow_tf32}"
)
PYEOF
  fi
}

COMMON_TRAIN_ARGS=(
  --rfworld-repo "$RFWORLD_REPO"
  --kit-dir "$KIT_DIR"
  --core-root "$CORE_ROOT"
  --reward-db "$REWARD_DB"
  --resnet34-path "$RESNET34_PATH"
  --anchor-path "$ANCHOR_PATH"
)

run_gate_d() {
  mkdir -p "$PILOT_ROOT"
  local pilot_dir
  pilot_dir="$(mktemp -d "${PILOT_ROOT}/gate_d.XXXXXXXX")"
  echo "============================================================"
  echo "[Gate D] Running B1 + B2 + B3 A100 Pre-Flight Gates in ${pilot_dir}"
  echo "============================================================"

  # --- B1: Synthetic A100 16-mixed 2->3 ep resume + snapshot reload ---
  echo "[Gate D / B1] Phase 1: Synthetic 2-epoch run (snapshot_step=3)..."
  mkdir -p "${pilot_dir}/b1"
  "$PYTHON_BIN" -u "$SCRIPT_DIR/train_rfworld_original_sharded.py" \
    "${COMMON_TRAIN_ARGS[@]}" \
    --smoke-test \
    --output-dir "${pilot_dir}/b1" \
    --max-epochs 2 \
    --snapshot-step 3 \
    --verify-snapshot-reload \
    2>&1 | tee "${pilot_dir}/b1/b1_phase1.log"

  echo "[Gate D / B1] Phase 2: Resume to epoch 3 (snapshot_step=3 idempotency + post-val is_eval)..."
  "$PYTHON_BIN" -u "$SCRIPT_DIR/train_rfworld_original_sharded.py" \
    "${COMMON_TRAIN_ARGS[@]}" \
    --smoke-test \
    --output-dir "${pilot_dir}/b1" \
    --max-epochs 3 \
    --snapshot-step 3 \
    --verify-snapshot-reload \
    --resume \
    2>&1 | tee "${pilot_dir}/b1/b1_phase2.log"

  echo "[Gate D / B1] Verifying B1 invariants..."
  "$PYTHON_BIN" - "${pilot_dir}/b1" << 'PYEOF'
import json
import math
import sys
from pathlib import Path

b1 = Path(sys.argv[1])
cfg = json.loads((b1 / "resolved_config.json").read_text(encoding="utf-8"))
assert int(cfg["state_dict_tensor_count"]) == 856, f"Expected 856 state_dict tensors, got {cfg['state_dict_tensor_count']}"

records = [json.loads(line) for line in (b1 / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
train_recs = [r for r in records if r["event"] == "train_epoch_end"]
val_recs = [r for r in records if r["event"] == "val_epoch_end"]
assert [r["epoch"] for r in train_recs] == [0, 1, 2], f"Unexpected train epochs: {[r['epoch'] for r in train_recs]}"
assert [r["epoch"] for r in val_recs] == [0, 1, 2], f"Unexpected val epochs: {[r['epoch'] for r in val_recs]}"

active = (
    "traj_offset_loss",
    "offset_im_reward_loss",
    "im_reward_loss",
    "sim_reward_loss",
    "sim_ep_ranking_loss",
    "map_loss",
    "fut_map_loss",
)
for r in train_recs:
    for k in active:
        v = r["metrics"].get(f"train/{k}_epoch")
        assert v is not None and math.isfinite(v) and v > 0.0, f"Bad train/{k}_epoch at ep {r['epoch']}: {v}"
for r in val_recs:
    for k in active:
        v = r["val_metrics"].get(f"val/{k}_epoch")
        assert v is not None and math.isfinite(v) and v > 0.0, f"Bad val/{k}_epoch at ep {r['epoch']}: {v}"

exp_lrs = [1e-4 / 3.0, 2e-4 / 3.0, 1e-4]
for r, exp_lr in zip(train_recs, exp_lrs):
    got_lr = float(r["lr"])
    assert abs(got_lr - exp_lr) < 1e-9, f"LR mismatch at ep {r['epoch']}: got {got_lr}, expected {exp_lr}"

log1 = (b1 / "b1_phase1.log").read_text(encoding="utf-8")
log2 = (b1 / "b1_phase2.log").read_text(encoding="utf-8")
ep1_lines = [ln for ln in log1.splitlines() if "Epoch 01 start" in ln]
ep2_lines = [ln for ln in log2.splitlines() if "Epoch 02 start" in ln]
assert ep1_lines and "agent.is_eval=False | model.is_eval=False" in ep1_lines[-1], (
    f"Missing post-val is_eval=False on Epoch 01 start in B1 phase 1: {ep1_lines}"
)
assert ep2_lines and "agent.is_eval=False | model.is_eval=False" in ep2_lines[-1], (
    f"Missing post-resume is_eval=False on Epoch 02 start in B1 phase 2: {ep2_lines}"
)
assert '"max_abs_diff": 0.0' in log2, "Snapshot reload max_abs_diff == 0.0 not confirmed in B1 phase 2"
assert (b1 / "checkpoints" / "weights-snapshot-step=3.ckpt").is_file()
assert (b1 / "checkpoints" / "weights-snapshot-step=3.meta.json").is_file()
print("[Gate D / B1] PASS: 856 keys, 7 active train+val losses, exact warmup LRs, is_eval=False, snapshot reload max_abs_diff=0.0")
PYEOF

  # --- B2: Real 5-ep cadence rolling last.ckpt + post-val train restoration ---
  echo "[Gate D / B2] Running 6-epoch real-shard 5-ep cadence check..."
  mkdir -p "${pilot_dir}/b2"
  "$PYTHON_BIN" -u "$SCRIPT_DIR/train_rfworld_original_sharded.py" \
    "${COMMON_TRAIN_ARGS[@]}" \
    --output-dir "${pilot_dir}/b2" \
    --max-epochs 6 \
    --check-val-every-n-epoch 5 \
    --save-weights-every-n-epochs 5 \
    --snapshot-step 0 \
    --limit-train-batches 2 \
    --limit-val-batches 1 \
    --num-workers "$NUM_WORKERS" \
    2>&1 | tee "${pilot_dir}/b2/b2.log"

  echo "[Gate D / B2] Verifying B2 invariants..."
  "$PYTHON_BIN" - "${pilot_dir}/b2" << 'PYEOF'
import json
import sys
from pathlib import Path
import torch

b2 = Path(sys.argv[1])
records = [json.loads(line) for line in (b2 / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
train_recs = [r for r in records if r["event"] == "train_epoch_end"]
val_recs = [r for r in records if r["event"] == "val_epoch_end"]
steps = [int(r["global_step"]) for r in train_recs]
assert steps == [2, 4, 6, 8, 10, 12], f"Expected steps [2,4,6,8,10,12], got {steps}"
assert [int(r["epoch"]) for r in val_recs] == [4], f"Expected single val at epoch 4, got {[r['epoch'] for r in val_recs]}"

ckpt_dir = b2 / "checkpoints"
last_ckpt = ckpt_dir / "last.ckpt"
w_ep4 = ckpt_dir / "weights-epoch=04-step=10.ckpt"
assert last_ckpt.is_file(), f"Missing {last_ckpt}"
assert w_ep4.is_file(), f"Missing {w_ep4}"
last_obj = torch.load(str(last_ckpt), map_location="cpu")
assert int(last_obj["global_step"]) == 12, f"last.ckpt global_step={last_obj['global_step']} != 12"

b2_log = (b2 / "b2.log").read_text(encoding="utf-8")
ep5_lines = [ln for ln in b2_log.splitlines() if "Epoch 05 start" in ln]
assert ep5_lines and "agent.is_eval=False | model.is_eval=False" in ep5_lines[-1], (
    f"Epoch 05 did not restore train mode cleanly: {ep5_lines}"
)
print("[Gate D / B2] PASS: rolling last.ckpt advanced to step=12, weights-epoch=04-step=10.ckpt exists, Epoch 05 is_eval=False")
PYEOF

  # --- B3: Real-shard A100 throughput, memory, 61 agent_* zero AdamW moments & CU projection ---
  echo "[Gate D / B3] Running 2-epoch real-shard throughput & AdamW-moment gate (50 train / 10 val batches)..."
  mkdir -p "${pilot_dir}/b3"
  "$PYTHON_BIN" -u "$SCRIPT_DIR/train_rfworld_original_sharded.py" \
    "${COMMON_TRAIN_ARGS[@]}" \
    --output-dir "${pilot_dir}/b3" \
    --verify-reward-db-sha256 \
    --max-epochs 2 \
    --check-val-every-n-epoch 1 \
    --save-weights-every-n-epochs 1 \
    --snapshot-step 0 \
    --limit-train-batches 50 \
    --limit-val-batches 10 \
    --num-workers "$NUM_WORKERS" \
    2>&1 | tee "${pilot_dir}/b3/b3.log"

  echo "[Gate D / B3] Verifying B3 throughput, CU projection (< ${CU_BUDGET} CU), losses, LRs & 61 agent_* zero AdamW moments..."
  "$PYTHON_BIN" - \
    "${pilot_dir}/b3" "$RESNET34_PATH" "$ANCHOR_PATH" \
    "${LIVE_CU_PER_HOUR}" "${CU_BUDGET}" "${SESSION_MAX_HOURS}" \
    "${TRAIN_STEPS_PER_EPOCH}" "${VAL_STEPS_PER_EPOCH}" << 'PYEOF'
import json
import math
import sys
from pathlib import Path

import torch
from navsim.agents.RFWorld.RFWorld_agent import RFWorldAgent
from navsim.agents.RFWorld.configs.default import RFWorldConfig

b3 = Path(sys.argv[1])
resnet34_path = Path(sys.argv[2]).resolve()
anchor_path = Path(sys.argv[3]).resolve()
live_cu_raw = sys.argv[4].strip()
cu_budget = float(sys.argv[5])
session_max_h = float(sys.argv[6])
train_steps_per_ep = int(sys.argv[7])
val_steps_per_ep = int(sys.argv[8])

records = [json.loads(line) for line in (b3 / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
train_recs = [r for r in records if r["event"] == "train_epoch_end"]
val_recs = [r for r in records if r["event"] == "val_epoch_end"]
assert [r["epoch"] for r in train_recs] == [0, 1], f"Unexpected B3 train epochs: {[r['epoch'] for r in train_recs]}"
assert [r["epoch"] for r in val_recs] == [0, 1], f"Unexpected B3 val epochs: {[r['epoch'] for r in val_recs]}"

active = (
    "traj_offset_loss",
    "offset_im_reward_loss",
    "im_reward_loss",
    "sim_reward_loss",
    "sim_ep_ranking_loss",
    "map_loss",
    "fut_map_loss",
)
for r in train_recs:
    for k in active:
        v = r["metrics"].get(f"train/{k}_epoch")
        assert v is not None and math.isfinite(v) and v > 0.0, f"Bad train/{k}_epoch at ep {r['epoch']}: {v}"
for r in val_recs:
    for k in active:
        v = r["val_metrics"].get(f"val/{k}_epoch")
        assert v is not None and math.isfinite(v) and v > 0.0, f"Bad val/{k}_epoch at ep {r['epoch']}: {v}"

for r, exp_lr in zip(train_recs, [1e-4 / 3.0, 2e-4 / 3.0]):
    assert abs(float(r["lr"]) - exp_lr) < 1e-9, f"B3 LR mismatch at ep {r['epoch']}: {r['lr']} != {exp_lr}"

b3_log = (b3 / "b3.log").read_text(encoding="utf-8")
ep1_lines = [ln for ln in b3_log.splitlines() if "Epoch 01 start" in ln]
assert ep1_lines and "agent.is_eval=False | model.is_eval=False" in ep1_lines[-1], (
    f"B3 Epoch 01 post-val is_eval check failed: {ep1_lines}"
)

# Throughput & 50-epoch CU projection (use steady-state epoch 1, excluding warmup epoch 0)
steady_sps = float(train_recs[1]["steps_per_sec"])
assert steady_sps >= 4.0, (
    f"HARD ABORT: B3 steady-state throughput {steady_sps:.3f} steps/s < 4.0 steps/s floor! "
    "Diagnose local SSD / DataLoader I/O before burning CU."
)

train_steps_50 = 50 * train_steps_per_ep  # 266,000
val_steps_50 = 10 * val_steps_per_ep      # 11,370
train_hours = train_steps_50 / steady_sps / 3600.0
val_hours = val_steps_50 / steady_sps / 3600.0
est_sessions = max(1, math.ceil((train_hours + val_hours) / session_max_h))
overhead_hours = 0.5 * est_sessions
total_hours = train_hours + val_hours + overhead_hours
max_affordable_cu_per_hour = cu_budget / (total_hours * 1.15)

# Check all 61 agent_* AdamW moments are strictly 0.0 in b3/checkpoints/last.ckpt
ckpt = torch.load(str(b3 / "checkpoints" / "last.ckpt"), map_location="cpu")
opt_state = ckpt["optimizer_states"][0]
param_groups = opt_state["param_groups"]
assert len(param_groups) == 4, f"Expected 4 AdamW param groups, got {len(param_groups)}"

cfg = RFWorldConfig(sim_reward_dict_path=None)
cfg.resnet34_path = str(resnet34_path)
cfg.cluster_file_path = str(anchor_path)
agent = RFWorldAgent(
    config=cfg,
    trajectory_sampling=cfg.trajectory_sampling,
    lr=1e-4,
    checkpoint_path=None,
    slice_indices=[0, 1, 2, 3],
    resume_from_checkpoint=False,
)
patterns = list(cfg.opt_paramwise_cfg["name"].keys())
group_names = [[] for _ in range(1 + len(patterns))]
for name, _param in agent.RFWorld_model.named_parameters():
    in_default = True
    for i, pat in enumerate(patterns):
        if pat in name:
            group_names[1 + i].append(name)
            in_default = False
    if in_default:
        group_names[0].append(name)

pid_to_name = {}
for g_idx, (pg, names) in enumerate(zip(param_groups, group_names)):
    assert len(pg["params"]) == len(names), (
        f"Param group {g_idx} count mismatch: ckpt={len(pg['params'])}, model={len(names)}"
    )
    for pid, name in zip(pg["params"], names):
        pid_to_name[pid] = name

agent_pids = [(pid, name) for pid, name in pid_to_name.items() if name.startswith("agent_")]
assert len(agent_pids) == 61, f"Expected 61 agent_* parameter tensors, got {len(agent_pids)}"

nonzero_agent = []
for pid, name in agent_pids:
    st = opt_state["state"].get(pid)
    if st is None:
        continue
    m1 = float(st["exp_avg"].abs().max().item()) if "exp_avg" in st else 0.0
    m2 = float(st["exp_avg_sq"].abs().max().item()) if "exp_avg_sq" in st else 0.0
    if m1 != 0.0 or m2 != 0.0:
        nonzero_agent.append((name, m1, m2))
assert not nonzero_agent, f"Non-zero AdamW moments on agent_* branch: {nonzero_agent[:5]}"

ram_avails = [float(r["host_ram_avail_mib"]) for r in train_recs if r.get("host_ram_avail_mib") is not None]
report = {
    "gate_d_b3": "PASS",
    "ep0_steps_per_sec": train_recs[0]["steps_per_sec"],
    "steady_ep1_steps_per_sec": steady_sps,
    "peak_vram_mib": max(float(r["peak_vram_mib"]) for r in train_recs),
    "min_host_ram_avail_mib": min(ram_avails) if ram_avails else None,
    "projected_train_hours": round(train_hours, 2),
    "projected_val_hours": round(val_hours, 2),
    "est_sessions_10_5h": est_sessions,
    "projected_overhead_hours": round(overhead_hours, 2),
    "projected_total_hours": round(total_hours, 2),
    "cu_budget": cu_budget,
    "max_affordable_cu_per_hour_with_15pct_margin": round(max_affordable_cu_per_hour, 2),
    "agent_param_count_checked": len(agent_pids),
    "agent_nonzero_moment_count": 0,
}

if live_cu_raw:
    live_cu = float(live_cu_raw)
    assert live_cu > 0.0, f"Invalid LIVE_CU_PER_HOUR: {live_cu_raw}"
    projected_cu = total_hours * live_cu * 1.15
    report["live_cu_per_hour"] = live_cu
    report["projected_cu_with_15pct_margin"] = round(projected_cu, 2)
    print(json.dumps(report, indent=2))
    assert projected_cu < cu_budget, (
        f"HARD NO-GO: projected CU {projected_cu:.2f} >= budget {cu_budget:.2f} CU "
        f"(total_hours={total_hours:.2f}h * {live_cu:.2f} CU/h * 1.15)!"
    )
else:
    report["live_cu_per_hour"] = None
    report["reference_cu_table_15pct_margin"] = {
        f"{rate:.2f}_CU_per_h": round(total_hours * rate * 1.15, 2)
        for rate in (10.0, 11.77, 13.08, 15.0)
    }
    print(json.dumps(report, indent=2))
    print(
        "[WARN] LIVE_CU_PER_HOUR was not set; pass --live-cu-per-hour <rate> (from `colab usage` on Mac) "
        f"to enforce exact hard gate (total_hours * LIVE_CU_PER_HOUR * 1.15 < {cu_budget:.2f})."
    )
PYEOF

  if [[ "$KEEP_PILOT" -eq 0 ]]; then
    echo "[Gate D] Cleaning pilot outputs at ${pilot_dir}..."
    rm -rf "$pilot_dir"
  else
    echo "[Gate D] Keeping pilot outputs at ${pilot_dir} (--keep-pilot)."
  fi
  echo "[Gate D] ALL GATES (B1 + B2 + B3) PASSED"
}

print_session_guidance() {
  cat << EOF
============================================================
[Colab Session Boundary & Epoch-27 Atomic Rule]
  - Canonical output_dir : ${OUTPUT_DIR}
  - Session stop rule    : Stop cleanly at the NEXT epoch boundary once VM elapsed >= ${SESSION_MAX_HOURS}h
                           (NEVER kill -9 during checkpoint save).
  - Epoch-27 atomic rule : global_step=${SNAPSHOT_STEP} = 27 * ${TRAIN_STEPS_PER_EPOCH} + 2660 occurs mid-Epoch 27.
                           Do NOT enter Epoch 27 with < 1.5h remaining so weights-snapshot-step=${SNAPSHOT_STEP}.{ckpt,meta.json}
                           and Epoch 27's rolling last.ckpt seal in the same continuous session.
  - Per-epoch durability : Sync via orig_run/colab_sync_checkpoints.sh after every epoch end.
============================================================
EOF
}

check_pre_resume() {
  local last_ckpt="${OUTPUT_DIR}/checkpoints/last.ckpt"
  if [[ ! -f "$last_ckpt" ]]; then
    echo "[ABORT] --resume requires existing ${last_ckpt}. Restore checkpoints before resuming." >&2
    exit 1
  fi
  "$PYTHON_BIN" - \
    "$OUTPUT_DIR" "$SNAPSHOT_STEP" "$TRAIN_STEPS_PER_EPOCH" \
    "$SESSION_MAX_HOURS" "$SESSION_ELAPSED_HOURS" "$FORCE_ENTER_EP27" << 'PYEOF'
import json
import sys
from pathlib import Path
import torch

out_dir = Path(sys.argv[1])
snap_step = int(sys.argv[2])
steps_per_ep = int(sys.argv[3])
session_max_h = float(sys.argv[4])
elapsed_override = sys.argv[5].strip()
force_ep27 = bool(int(sys.argv[6]))

ckpt_dir = out_dir / "checkpoints"
last_ckpt = ckpt_dir / "last.ckpt"
obj = torch.load(str(last_ckpt), map_location="cpu")
gstep = int(obj.get("global_step", -1))
epoch = int(obj.get("epoch", -1))
next_epoch = gstep // steps_per_ep if gstep >= 0 else epoch + 1

if elapsed_override:
    elapsed_h = float(elapsed_override)
else:
    uptime_p = Path("/proc/uptime")
    elapsed_h = float(uptime_p.read_text().split()[0]) / 3600.0 if uptime_p.is_file() else 0.0

remaining_to_stop_h = session_max_h - elapsed_h
remaining_to_12h = 12.0 - elapsed_h

print(
    json.dumps(
        {
            "pre_resume_check": "INFO",
            "last_ckpt": str(last_ckpt),
            "resumed_global_step": gstep,
            "ckpt_epoch": epoch,
            "next_epoch": next_epoch,
            "vm_elapsed_hours": round(elapsed_h, 2),
            "remaining_to_session_stop_hours": round(remaining_to_stop_h, 2),
            "remaining_to_12h_cap_hours": round(remaining_to_12h, 2),
        },
        indent=2,
    )
)

if gstep >= snap_step:
    snap_ckpt = ckpt_dir / f"weights-snapshot-step={snap_step}.ckpt"
    snap_meta = ckpt_dir / f"weights-snapshot-step={snap_step}.meta.json"
    if not snap_ckpt.is_file() or not snap_meta.is_file():
        raise SystemExit(
            f"[ABORT] global_step={gstep} >= {snap_step}, but snapshot pair is missing/incomplete: "
            f"{snap_ckpt} / {snap_meta}. Restore BOTH files before --resume."
        )

if gstep < snap_step and next_epoch in (26, 27) and min(remaining_to_stop_h, remaining_to_12h) < 1.5:
    msg = (
        f"[ABORT] Epoch-27 atomic rule: next_epoch={next_epoch} (approaching step {snap_step}), "
        f"only {min(remaining_to_stop_h, remaining_to_12h):.2f}h left (< 1.50h). "
        "Start a fresh session before entering Epoch 27 (or pass --force-enter-ep27 to override)."
    )
    if not force_ep27:
        raise SystemExit(msg)
    print(msg + " [OVERRIDDEN via --force-enter-ep27]")
PYEOF
}

run_host_and_gpu_guards

case "$MODE" in
  gate-d)
    run_gate_d
    ;;
  train)
    print_session_guidance
    mkdir -p "$OUTPUT_DIR"
    "$PYTHON_BIN" -u "$SCRIPT_DIR/train_rfworld_original_sharded.py" \
      "${COMMON_TRAIN_ARGS[@]}" \
      --output-dir "$OUTPUT_DIR" \
      --seed 1 \
      --batch-size 16 \
      --max-epochs 50 \
      --check-val-every-n-epoch 5 \
      --save-weights-every-n-epochs 5 \
      --snapshot-step "$SNAPSHOT_STEP" \
      --num-workers "$NUM_WORKERS" \
      --verify-reward-db-sha256 \
      --verify-snapshot-reload \
      ${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"} \
      2>&1 | tee -a "${OUTPUT_DIR}/train.log"
    ;;
  resume)
    print_session_guidance
    check_pre_resume
    "$PYTHON_BIN" -u "$SCRIPT_DIR/train_rfworld_original_sharded.py" \
      "${COMMON_TRAIN_ARGS[@]}" \
      --output-dir "$OUTPUT_DIR" \
      --seed 1 \
      --batch-size 16 \
      --max-epochs 50 \
      --check-val-every-n-epoch 5 \
      --save-weights-every-n-epochs 5 \
      --snapshot-step "$SNAPSHOT_STEP" \
      --num-workers "$NUM_WORKERS" \
      --verify-reward-db-sha256 \
      --verify-snapshot-reload \
      --resume \
      ${PASSTHROUGH_ARGS[@]+"${PASSTHROUGH_ARGS[@]}"} \
      2>&1 | tee -a "${OUTPUT_DIR}/train.log"
    ;;
esac
