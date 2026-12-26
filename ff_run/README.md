# RFWorld with V1-B freespace supervision

This branch trains from the same ResNet-34 and 1,024 anchors as the original experiment. Only the last 64→8 projection changes to 64→1 after initialization. The adapter preserves the CPU RNG, the 856 state keys, all five planning losses and both zero-weight detection terms. An original semantic checkpoint cannot initialize the FF projection.

The current map uses every known cell. For each scene and future slot, the detached XY of the refined candidates selects unique 0.25 m cells. A 9×9 max pool expands that region before intersection with known ray labels. Training uses FP32 BCE with Free as the positive class. Both classes have weight 1. Current and future losses each have coefficient 8. Future slots are averaged equally after a batch-wide mean over valid cells per slot. Empty slots contribute no weight. The original scoring path still differentiates through the candidate coordinates.

## Environment and checks

Run from the branch root in Bash, using the same Python 3.9, Torch 2.0.1 and Lightning 2.2.1 environment as the baseline. Keep run directories outside the checkout, original experiment, datasets and permanent cache. The example uses the existing single-GPU server layout.

```bash
export RFW_ROOT=/home/hnh/rfworld_work
export HOME="$RFW_ROOT/home" TMPDIR="$RFW_ROOT/tmp" CONDA_PREFIX="$RFW_ROOT/conda_env"
export XDG_CACHE_HOME="$HOME/.cache" TORCH_HOME="$HOME/.cache/torch" HF_HOME="$HOME/.cache/huggingface"
export PATH="/usr/lib/wsl/lib:$CONDA_PREFIX/bin:$PATH" PYTHONPATH="$PWD:$PWD/RFWorld:$PWD/kit"
export RFWORLD_REPO="$PWD/RFWorld" RFWORLD_KIT_DIR="$PWD/kit" RFWORLD_DATA_ROOT="$RFW_ROOT/dataset"
export OPENSCENE_DATA_ROOT="$RFWORLD_DATA_ROOT" NUPLAN_MAPS_ROOT="$RFWORLD_DATA_ROOT/maps"
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0 PROJ_DATA="$CONDA_PREFIX/share/proj"
export PROJ_LIB="$PROJ_DATA" GDAL_DATA="$CONDA_PREFIX/share/gdal"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTORCH_CUDA_ALLOC_CONF
CORE=/mnt/d/hnh_rfworld/rfworld_core
DB="$RFW_ROOT/orig_run/rewards/pdm_scores_1024.sqlite"
CACHE="$RFW_ROOT/navtest_cache"
OUT="$RFW_ROOT/ff_v1b"
RUN="$OUT/seed1"
mkdir -p "$OUT"
python -m unittest discover -s tests -v
bash orig_run/check_host_safety.sh
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
```

Use an idle GPU for the checks below. The full-model probe checks shared weights, scheduling, gradients, timing of auxiliary calls and inference equivalence. It enables deterministic evaluation in its own process. Training and navtest retain the baseline precision settings.

```bash
python tests/check_ff_model.py
python -m ff_run.train --smoke-test --output-dir "$OUT/smoke"
python -m ff_run.train --smoke-test --output-dir "$OUT/smoke" --resume --max-epochs 3
```

Synthetic smoke uses 32 training and 16 validation scenes, two epochs at batch size 16, a step-3 snapshot and a full checkpoint. Resume should reach step 6 with the original snapshot intact.

## Real inputs

The public reader opens features, trajectories and the 5 m EP SQLite database. FF is a separate G2 `ff_sparse_v1` package. Pass the **outer** directory containing `manifest.json`, `splits/{train,val}_tokens.json`, and `ff/shard_*.pack` with their indices. Generate it separately with the external G2 FF-only tools from raw LiDAR, relative poses and timestamps. The navtest cache cannot supply these training labels.

Each record has nine little-endian pairs of Free and Occupied bit planes in `ff_2bit uint8[9,8192]`. The reader checks `readable_mask[9]`, rejects missing current scans or conflicting bits, and keeps missing future scans unknown in their original slots. A pilot uses an explicit JSON list of matching frozen train tokens plus a directory of small shards with `rel_poses` and `timestamps_us`. It checks a forward and separate gradients without an optimizer step.

```bash
python tests/check_ff_pilot.py --core-root "$CORE" --reward-db "$DB" \
  --ff-shards "$PILOT_SHARDS" --tokens "$PILOT_TOKENS"
python -m ff_run.audit --core-root "$CORE" --ff-root "$FF_ROOT" > "$OUT/coverage.json"
```

Review train and validation coverage by horizon before fitting. `ff_run.audit` reports both full 128×256 and V1-B fixed 9×9 anchor-region coverage (pass `--anchor-path` if the pinned vocabulary is outside `$RFWORLD_DATA_ROOT/planning/`). `ff_run.train` runs the host safety guard at startup (`--safety-script`), and the full run checks the original 85,109 / 18,179 split, anchors, 5 m rewards and the FF token set. Start the short run in a new directory, then resume it once. Keep these limits out of the 50-epoch experiment.

```bash
inputs=(--core-root "$CORE" --reward-db "$DB" --ff-root "$FF_ROOT" --seed 1 --batch-size 16
        --num-workers 4 --verify-reward-db-sha256 --verify-snapshot-reload)
short=(--output-dir "$OUT/short" --limit-train-batches 4 --limit-val-batches 2
       --check-val-every-n-epoch 1 --save-weights-every-n-epochs 1 --snapshot-step 3)
python -m ff_run.train "${inputs[@]}" "${short[@]}" --max-epochs 2
python -m ff_run.train "${inputs[@]}" "${short[@]}" --max-epochs 3 --resume
python -m ff_run.train "${inputs[@]}" --output-dir "$RUN" --max-epochs 50
```

Inspect `resolved_config.json`, `metrics.jsonl`, and `occupancy_by_horizon.jsonl`. The last file reports per-slot occupancy using sigmoid(−logit), 4,096-bin AP, precision and recall at 0.5, region IoU and occupied-cell changes. Compare the fixed anchor region across epochs. The dynamic region describes the cells supervised by the current candidates.

## Read-only navtest

Use the shared multi-checkpoint runner with the FF child script. The original experiment owns cache construction. A full offline run needs a verified cache for 136 logs and 12,146 scenes. The read-only audit below checks completeness on CPU. A one-log dry run can use a verified log while the remaining shards are still being built.

```bash
eval_ff=(python orig_run/eval_navtest_multi.py --eval-script "$PWD/ff_run/eval_navtest.py"
         --use-cache-dir "$CACHE" --candidate-counts 1024,512,256)
ck="$RUN/checkpoints"
"${eval_ff[@]}" --target "pilot::$ck/weights-snapshot-step=146300.ckpt::$OUT/dry" \
  --stage-dir "$OUT/dry_stage" --max-logs 1
"${eval_ff[@]}" --verify-cache-only
targets=(--target "ep49::$ck/weights-epoch=49-step=266000.ckpt::$OUT/ep49"
         --target "step146300::$ck/weights-snapshot-step=146300.ckpt::$OUT/step146300"
         --stage-dir "$OUT/stage")
"${eval_ff[@]}" "${targets[@]}" --check-only
"${eval_ff[@]}" "${targets[@]}"
```

Use a fresh dry-run directory each time. Preflight checks model loading and protocol identity. It does not establish cache completeness. The shared runner reads the permanent cache without downloading or rebuilding it.

Pair the two training steps separately. The main comparison uses the 1,024-candidate scores from both three-count runs. Verify the checkpoint hashes for each step in the manifests.

```bash
for label in ep49 step146300
do
  python -m ff_run.compare_navtest --original "$RFW_ROOT/orig_run/eval/rfworld_orig_seed1_$label" \
    --ff "$OUT/$label" --output "$OUT/paired_$label"
done
```

`paired_1024.csv` contains aligned scene scores and FF minus original differences in percentage points. `comparison.json` reports unmatched tokens and 95% intervals from 5,000 paired log resamples with seed 1. A partial comparison exits nonzero after writing diagnostics. Only 12,146 common valid scenes matching the declared log manifest count as complete.
