# RF_base

Reproducible single-GPU training and streaming `navtest` evaluation harness for **unpatched original RFWorld** (`Rupertail/RFWorld@e7435529742d6090676bc901363bdbc3207da9f2`), reading sealed zero-pickle `.pack` shards and the 5.0 m EP (`yaml_ep5`) SQLite reward database directly.

## Repository Layout

| Path | Role | Mutability during original reproduction |
|---|---|---|
| `RFWorld/` | Exact verbatim upstream `Rupertail/RFWorld` (`e7435529742d6090676bc901363bdbc3207da9f2`, 147 files) | **Read-only** (tagged `upstream-e7435529`) |
| `kit/` | Zero-pickle shard & SQLite readers (`pack_io.py`, `sharded_dataset.py`) | Harness code |
| `orig_run/` | Standalone training entrypoint, streaming `navtest` evaluator, Drive pull/verify script, and host safety guard | Harness code |

Datasets (`.pack`, `.sqlite`, maps), checkpoints (`.ckpt`, `.pth`, `.npy`), training logs (`exp/`), and credentials (`rclone.conf`, `.env`) are strictly excluded via `.gitignore`.

## Verifying Upstream Source Integrity

At any time, verify that `RFWorld/` is byte-for-byte identical to upstream `e7435529`:

```bash
git diff upstream-e7435529 -- RFWorld/
```

Both `orig_run/train_rfworld_original_sharded.py` and `orig_run/eval_navtest_orig.py` also enforce the full 147-file canonical SHA-256 tree digest (`60f0652049bfd91fd3f89618c8ed12abc40a396515f6e9f0b50f8bb3a1373576`) at startup before touching the GPU.

## Pre-Flight & Training Commands (Server A)

### Stage A — Pull & Verify Sealed Data (0 GPU)

```bash
# 1. Configure read-only Google Drive remote once (via local proxy, config strictly under /home/hnh)
mkdir -p /home/hnh/rfworld_work/home/.config/rclone
HTTP_PROXY=http://127.0.0.1:7897 HTTPS_PROXY=http://127.0.0.1:7897 \
  RCLONE_CONFIG=/home/hnh/rfworld_work/home/.config/rclone/rclone.conf \
  /home/hnh/rfworld_work/bin/rclone config create gdrive_rfw drive scope=drive.readonly

# 2. Pull ~129.3 GiB core shards -> /mnt/d/hnh_rfworld/rfworld_core/ and 2.81 GiB 5.0m SQLite -> ext4 rewards/
bash orig_run/pull_core_from_drive.sh --stage core
bash orig_run/pull_core_from_drive.sh --stage rewards
bash orig_run/pull_core_from_drive.sh --stage verify
```

### Stage B — Pre-Flight GPU Gates & Formal 50-Epoch Run

Run the offline regression suite from the repository root with `python -m unittest discover -s tests -v` in the training environment. It uses a CPU Lightning model and temporary files. The six-epoch test checks that `last.ckpt` advances on **every** epoch when validation runs only every fifth epoch.

```bash
PILOT="$(mktemp -d /home/hnh/rfworld_work/tmp/rfworld_orig.XXXXXXXX)"

# 1. Synthetic 2-epoch (4 steps) -> resume to 3rd epoch (6 steps) + one-shot snapshot reload check
bash orig_run/run_train_orig.sh --smoke-test --output-dir "$PILOT/smoke" --max-epochs 2 --snapshot-step 3
bash orig_run/run_train_orig.sh --smoke-test --output-dir "$PILOT/smoke" --max-epochs 3 --snapshot-step 3 --resume

# 2. Real sharded micro-batch test (num_workers=4, train -> val -> train)
bash orig_run/run_train_orig.sh \
  --output-dir "$PILOT/micro" --verify-reward-db-sha256 \
  --max-epochs 2 --check-val-every-n-epoch 1 --snapshot-step 0 \
  --limit-train-batches 10 --limit-val-batches 2 --num-workers 4

# 3. Single-log navtest dry-run (checks /mnt/c + /mnt/e guards, PROJ/GDAL auto-env, CSV output)
/home/hnh/rfworld_work/conda_env/bin/python -u orig_run/eval_navtest_orig.py \
  --checkpoint /home/hnh/rfworld_work/dataset/checkpoints/rfworld_tf_resnet34_pdms-905.ckpt \
  --eval-root "$PILOT/eval" \
  --candidate-counts 1024 \
  --max-logs 1

# 4. Formal 50-epoch training (fresh output dir, seed=1, batch_size=16, 16-mixed, val every 5 ep,
#    weights-only every 5 ep + one-shot idempotent snapshot at global_step=146300)
bash orig_run/run_train_orig.sh --output-dir /home/hnh/rfworld_work/orig_run/exp/rfworld_orig_seed1 \
  --verify-reward-db-sha256
```

## Resume and evaluation rules

- Start each training run in an empty directory. To continue, repeat the same command with `--resume` and the original output directory. This requires a full `checkpoints/last.ckpt`. Use `--resume-ckpt PATH` for an explicit full checkpoint. Keep the run configuration, checkpoint and snapshot pair together. Weights-only snapshots cannot restore the optimizer or scheduler.
- The full checkpoint rolls every epoch. Weights-only files are saved every five epochs and at step 146,300. The snapshot and its `.meta.json` must agree on the run, step, file size and SHA-256. On replay from an earlier epoch, the previous complete pair is preserved under `checkpoints/superseded/` when training reaches the step again. Restore a missing or damaged pair from backup before resuming.
- Validation fails immediately on missing or non-finite active losses. Both snapshot reload and evaluation check the complete target model key set, shapes and values. The upstream agent keeps its independently verified external anchor vocabulary.
- Use **separate evaluation directories** for the released weights, step 146,300 and step 266,000. Each full evaluation can resume in its own directory if `evaluation_manifest.json` matches the checkpoint, anchors, candidate counts, source tree, scoring YAML and navtest split. Old unbound results are refused. Run each `--max-logs` preflight in a fresh directory. Invalid or non-finite per-token scores cannot enter the final means.
