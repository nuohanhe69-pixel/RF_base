# RF_base

Reproducible single-GPU training and streaming `navtest` evaluation harness for **unpatched original RFWorld** (`Rupertail/RFWorld@e7435529742d6090676bc901363bdbc3207da9f2`), reading sealed zero-pickle `.pack` shards and the 5.0 m EP (`yaml_ep5`) SQLite reward database directly.

For FF V1-B training, label validation and read-only cached evaluation, see the [FF runbook](ff_run/README.md).

## Repository Layout

| Path | Role | Mutability during original reproduction |
|---|---|---|
| `RFWorld/` | Exact verbatim upstream `Rupertail/RFWorld` (`e7435529742d6090676bc901363bdbc3207da9f2`, 147 files) | **Read-only** (tagged `upstream-e7435529`) |
| `kit/` | Zero-pickle shard & SQLite readers (`pack_io.py`, `sharded_dataset.py`) | Harness code |
| `ff_run/` | V1-B freespace adapters, training and evaluation | Optional experiment |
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

## Permanent Local `navtest` Cache (`--persist-cache-dir` & `--use-cache-dir`)

`orig_run/eval_navtest_multi.py` supports crash-safe, cryptographically verifiable permanent local caching of the ~31 GiB filtered sensor blobs (`cam_f0`/`cam_l0`/`cam_r0` current frame + 4-frame LiDAR) and ~3–5 GiB `metric_cache` for all 136 logs / 12,146 `navtest` scenes at `/home/hnh/rfworld_work/navtest_cache/`.

### Permanent Cache Layout

| Path | Contents |
|---|---|
| `/home/hnh/rfworld_work/navtest_cache/blobs/<log_name>/...` | Verified filtered sensor files (`st_size > 0`) atomically promoted from ephemeral `--stage-dir` |
| `/home/hnh/rfworld_work/navtest_cache/metric_cache/<log_name>/unknown/<token>/metric_cache.pkl` | Verified XZ+pickle `MetricCache` files promoted from isolated `<stage_dir>/metric_cache_batch` |
| `/home/hnh/rfworld_work/navtest_cache/metric_cache/metadata/metric_cache_metadata_node_0.csv` | Atomically updated `MetricCacheLoader` index matching unpatched `RFWorld/navsim/common/dataloader.py` |
| `/home/hnh/rfworld_work/navtest_cache/cache_manifest.json` | Atomically sealed verification manifest (`schema: 1`, `complete: true`, `navtest_manifest_sha256`, `scoring_config_sha256`, 136 logs / 12,146 tokens, per-log byte & file counts) |

Safety invariants:
- `run_metric_caching.py` NEVER runs directly inside `--persist-cache-dir`; each shard builds in isolated `<stage_dir>/metric_cache_batch`, verifies every blob (`st_size > 0`) and every `metric_cache.pkl` (XZ magic/footer + pickle header), atomically promotes to `--persist-cache-dir`, cleans ephemeral stage files (0 double-storage), and then runs target `eval_navtest_orig.py` subprocesses directly against `<cache_dir>/blobs` and `<cache_dir>/metric_cache`.
- Enabling `--persist-cache-dir` raises the default Windows `E:` (`/mnt/e`) safety guard floor from `15 GiB` to **`25 GiB`** (configurable via `--min-e-free-gib`, checked before every shard).

### 1. Build Permanent Cache During Multi-Checkpoint Evaluation (One-Time 32-Shard Stream)

```bash
/home/hnh/rfworld_work/conda_env/bin/python -u orig_run/eval_navtest_multi.py \
  --target ep49::/home/hnh/rfworld_work/orig_run/exp/rfworld_orig_seed1/checkpoints/weights-epoch=49-step=266000.ckpt::/home/hnh/rfworld_work/eval_ep49 \
  --target step146300::/home/hnh/rfworld_work/orig_run/exp/rfworld_orig_seed1/checkpoints/weights-snapshot-step=146300.ckpt::/home/hnh/rfworld_work/eval_step146300 \
  --stage-dir /home/hnh/rfworld_work/stage_navtest_multi \
  --persist-cache-dir /home/hnh/rfworld_work/navtest_cache \
  --candidate-counts 1024,512,256
```

If interrupted mid-run, simply re-run the exact same command: already-cached logs are evaluated straight out of `/home/hnh/rfworld_work/navtest_cache/` with zero downloads and zero `run_metric_caching.py` rebuilds (and logs that already have cached blobs only rebuild missing `metric_cache`).

### 2. Standalone Zero-GPU Cache Audit (`--verify-cache-only`)

Audit all 136 logs / 12,146 tokens without a GPU or `--target` (prints a crisp JSON report; exits `0` on `PASS`, `1` on `FAIL`):

```bash
# Audit and seal cache_manifest.json if 136/136 logs pass:
/home/hnh/rfworld_work/conda_env/bin/python -u orig_run/eval_navtest_multi.py \
  --verify-cache-only \
  --persist-cache-dir /home/hnh/rfworld_work/navtest_cache

# Strictly read-only audit (0 writes to cache_dir):
/home/hnh/rfworld_work/conda_env/bin/python -u orig_run/eval_navtest_multi.py \
  --verify-cache-only \
  --use-cache-dir /home/hnh/rfworld_work/navtest_cache
```

### 3. Offline evaluation with the original agent

Pass `--use-cache-dir` for strictly READ-ONLY offline evaluation (zero network downloads, zero `run_metric_caching.py` calls, zero writes to `/home/hnh/rfworld_work/navtest_cache/`):

```bash
/home/hnh/rfworld_work/conda_env/bin/python -u orig_run/eval_navtest_multi.py \
  --target original::/path/to/original_checkpoint.ckpt::/home/hnh/rfworld_work/eval_original \
  --stage-dir /home/hnh/rfworld_work/stage_offline_eval \
  --use-cache-dir /home/hnh/rfworld_work/navtest_cache \
  --candidate-counts 1024,512,256
```

## Colab A100 Warm-Standby Turnkey Runbook

Additive scripts under `orig_run/` (`colab_adopt_session.py`, `colab_bootstrap_and_stage.sh`, `run_train_colab.sh`, `colab_sync_checkpoints.sh`) reproduce the exact same unpatched RFWorld (`e7435529`, 50 epochs, `seed=1`, `bs=16`, `16-mixed`, 5.0 m EP rewards, rolling `last.ckpt` + 5-ep weights + step 146,300 snapshot) on a Colab A100 (`sm_80`) while keeping `RFWorld/` and Server A scripts untouched.

### 1. Acquire A100 & Record Live CU Rate (Mac)

- Snipe an A100 runtime via `agy-colab-panel-sniper` (or allocate directly with `colab new -s colab-a100 --gpu A100` if a sniped VM returns HTTP 404 on `/colab/ssh`).
- Check remaining CU and live burn rate:

```bash
colab usage
```

### 2. Safely Adopt Runtime & Probe `/colab/ssh` vs HTTP 404 (Mac)

> **Never** run `ssh colab-a100` before `colab-a100` is registered in `~/.config/colab-cli/sessions.json`; otherwise `colab-cli` silently triggers `_auto_create_session(gpu=None)` and bills a CPU VM.

```bash
# Auto-discover the sniped A100 from `colab sessions`, write 0600 sessions.json (token_expires_at: null),
# refresh credentials via `colab status -s colab-a100`, and probe /colab/ssh vs HTTP 404:
python3 orig_run/colab_adopt_session.py --session colab-a100 --proxy http://127.0.0.1:7893

# Guard check before any manual SSH / rsync command:
python3 orig_run/colab_adopt_session.py --check-only --session colab-a100
```

- Exit `0`: Full OpenSSH (`ssh colab-a100`, `scp`, `rsync`) works (keep `<= 5` concurrent SSH connections).
- Exit `4` (HTTP 404 on `/colab/ssh`): Either control the runtime via `https_proxy=http://127.0.0.1:7893 colab exec -s colab-a100` + in-VM `rclone`, or re-allocate via `colab new -s colab-a100 --gpu A100`.

### 3. Upload Private Read-Only `rclone` Config & Clone `RF_base` (Mac -> Colab)

Keep all credentials strictly outside Git (`/Users/hunk/.config/rfworld_colab/rclone_ro.conf`, `drive.readonly`, mode `0600`):

```bash
ssh colab-a100 'mkdir -p -m 700 /root/.config/rclone /content && git clone https://github.com/nuohanhe69-pixel/RF_base.git /content/RF_base'
scp /Users/hunk/.config/rfworld_colab/rclone_ro.conf colab-a100:/root/.config/rclone/rclone.conf
ssh colab-a100 'chmod 600 /root/.config/rclone/rclone.conf'
```

### 4. Gate A + B + C — Hardware Guard, Py3.9 Env Parity & 132.344 GiB Local SSD Staging (Colab VM)

```bash
# Default headless no-proxy rclone mode (stages ONLY the 450 training files; excludes val_metric_cache & forbids p1_rewards_shards):
cd /content/RF_base && bash orig_run/colab_bootstrap_and_stage.sh --stage all

# Alternative if using interactive `colab drivemount -s colab-a100 /content/drive` (still copies to local /content SSD):
# cd /content/RF_base && bash orig_run/colab_bootstrap_and_stage.sh --stage all --drive-mount /content/drive/MyDrive/rfworld_research
```

### 5. Gate D — B1 / B2 / B3 Micro-Batch, AdamW-Zero & CU Budget Gate (Colab VM)

Pass the live A100 CU/h rate from Step 1 so B3 enforces `total_hours * LIVE_CU_PER_HOUR * 1.15 < 284.65` and verifies all 61 `agent_*` parameters have zero AdamW moments:

```bash
cd /content/RF_base && LIVE_CU_PER_HOUR=<LIVE_RATE_FROM_COLAB_USAGE> bash orig_run/run_train_colab.sh --gate-d
```

### 6. Formal 50-Epoch Training (Colab VM)

Run inside `tmux` / `screen` so SSH disconnects never interrupt training:

```bash
cd /content/RF_base && bash orig_run/run_train_colab.sh --train
```

### 7. Per-Epoch Atomic Checkpoint Persistence

Every sync enforces the atomic order: (i) immutable `weights-epoch=*.ckpt` + paired `weights-snapshot-step=146300.{ckpt,meta.json}` SHA-256 verified, (ii) `last.ckpt` staged to `last.ckpt.new` -> hash verified -> existing `last.ckpt` rotated to `last.ckpt.prev` -> atomic promote `last.ckpt.new -> last.ckpt`, (iii) `resolved_config.json`, `metrics.jsonl`, `train.log`.

```bash
# Option A (Zero new OAuth, run on Mac over single serialized SSH connection -> 580 GiB local disk):
bash orig_run/colab_sync_checkpoints.sh --mode ssh-pull

# Option B (Fastest datacenter speed, run inside Colab VM with a private RW rclone config):
# One-time setup on a machine with rclone: create remote `gdrive_rfw_rw` (`scope=drive.file` or `drive`) -> /root/.config/rclone/rclone_rw.conf (chmod 600)
bash orig_run/colab_sync_checkpoints.sh --mode rclone-push \
  --rclone-config /root/.config/rclone/rclone_rw.conf \
  --remote-target gdrive_rfw_rw:rfworld_research/colab_runs/rfworld_orig_seed1

# Option C (If human mounted Drive via `colab drivemount -s colab-a100 /content/drive`):
bash orig_run/colab_sync_checkpoints.sh --mode drive-mount-push \
  --remote-dir /content/drive/MyDrive/rfworld_research/colab_runs/rfworld_orig_seed1
```

### 8. 12h Session Boundary, Epoch-27 Atomic Rule & Zero-Drift Session-2 `--resume`

- **10.5h stop rule**: Stop cleanly at the next epoch boundary once VM elapsed `>= 10.5h` (never `kill -9` mid-save), run Step 7 sync, verify SHA-256s, and terminate the Colab VM (`colab stop -s colab-a100`) to return to `0 CU/h`.
- **Epoch-27 (`global_step=146300`) atomic rule**: `146,300 = 27 * 5,320 + 2,660` occurs mid-Epoch 27. Do **not** enter Epoch 27 with `< 1.5h` remaining so `weights-snapshot-step=146300.{ckpt,meta.json}` and Epoch 27's `last.ckpt` seal in the same continuous session (`run_train_colab.sh --resume` enforces this automatically).
- **Session-2 restage & resume**:

```bash
# On fresh Colab A100 VM (fast shard verify + full SQLite/manifest/static SHA-256):
cd /content/RF_base && bash orig_run/colab_bootstrap_and_stage.sh --stage all --fast-verify

# Restore canonical /content/rfworld_work/exp/rfworld_orig_seed1 (pick matching backend):
# (Mac)  bash orig_run/colab_sync_checkpoints.sh --mode ssh-push
# (VM)   bash orig_run/colab_sync_checkpoints.sh --mode rclone-pull --remote-target gdrive_rfw_rw:rfworld_research/colab_runs/rfworld_orig_seed1

# Resume zero-drift to epoch 49 (global_step=266000):
cd /content/RF_base && bash orig_run/run_train_colab.sh --resume
```

### 9. Final Acceptance & Shutdown

Confirm `epoch=49`, `global_step=266000`, `verify_snapshot_reload_with_unpatched_agent()` PASS (`max_abs_diff == 0.0`, 855 tensors + external anchors) on both `weights-snapshot-step=146300.ckpt` and `weights-epoch=49-step=266000.ckpt`, run final Step 7 sync, verify durable archive SHA-256s, and immediately stop the runtime (`0 CU/h`).
