#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

export HTTP_PROXY="${HTTP_PROXY:-http://127.0.0.1:7897}"
export HTTPS_PROXY="${HTTPS_PROXY:-http://127.0.0.1:7897}"
export http_proxy="$HTTP_PROXY"
export https_proxy="$HTTPS_PROXY"

RCLONE_BIN="${RCLONE_BIN:-/home/hnh/rfworld_work/bin/rclone}"
export RCLONE_CONFIG="${RCLONE_CONFIG:-/home/hnh/rfworld_work/home/.config/rclone/rclone.conf}"
PYTHON_BIN="${PYTHON_BIN:-/home/hnh/rfworld_work/conda_env/bin/python}"
KIT_DIR="${KIT_DIR:-$REPO_ROOT/kit}"
RCLONE_REMOTE="${RCLONE_REMOTE:-gdrive_rfw}"
DRIVE_ROOT="${DRIVE_ROOT:-rfworld_research}"
CORE_DEST="${CORE_DEST:-/mnt/d/hnh_rfworld/rfworld_core}"
REWARDS_DEST="${REWARDS_DEST:-/home/hnh/rfworld_work/orig_run/rewards}"

EXPECTED_PROTOCOL="rfworld_e7435529_batch1024_yaml_ep5"
EXPECTED_ANCHOR_SHA="f656b335dd6fc914d8e0c2220b59a076a416ab6670df3f07127bc2fe1988ffcc"
EXPECTED_SPLIT_SHA="6ac2a239e83f03c7e377f78ff4f97105c045354885045cd8651de5fe89c0160c"
EXPECTED_DB_SHA="${EXPECTED_DB_SHA:-4802420d83a8b55a8ef48ffe244ee5e98da5646915242135271dc9e44dbf9726}"
EXPECTED_MANIFEST_SHA="${EXPECTED_MANIFEST_SHA:-c823e3729bd7b204e1a8ee772063ac6ff427d581290ab65be6ffa0335e0bd10f}"
EXPECTED_TOKEN_COUNT=103288

STAGE="core"
FAST_VERIFY=0

usage() {
  cat << 'EOF'
Usage: pull_core_from_drive.sh [--stage core|rewards|verify] [--fast]

Stages:
  core     (default) Pull sealed training shards (~129.3 GiB) to /mnt/d/hnh_rfworld/rfworld_core/:
           core/features/, core/semantic/, core/targets/trajectories_*, core/splits/, core/manifest.json.
           Never pulls pdm_scores_1024.sqlite into /mnt/d or val_metric_cache/.
  rewards  Pull finalized 5.0 m core/targets/pdm_scores_1024.sqlite (2.81 GiB), updated core/manifest.json,
           and p0_reports/p1_1_yaml_ep5_rebuild_report.json to /home/hnh/rfworld_work/orig_run/rewards/,
           and run strict protocol/EP/token/anchor/split/SHA-256 verification gate.
           NEVER pulls from legacy p1_rewards_shards/.
  verify   Verify downloaded core/ shards (135 features, 43 semantic, 43 trajectories, 85,109/18,179 splits)
           and required 5.0 m rewards SQLite against finalized manifest.json (use --fast to skip re-hashing
           payloads while still verifying exact byte sizes, .idx.json SHA-256s, split hash, and 103,288 tokens).

Environment overrides:
  RCLONE_REMOTE   (default: gdrive_rfw)
  RCLONE_CONFIG   (default: /home/hnh/rfworld_work/home/.config/rclone/rclone.conf)
  DRIVE_ROOT      (default: rfworld_research)
  CORE_DEST       (default: /mnt/d/hnh_rfworld/rfworld_core)
  REWARDS_DEST    (default: /home/hnh/rfworld_work/orig_run/rewards)
  KIT_DIR         (default: <repo_root>/kit)
  HTTP_PROXY      (default: http://127.0.0.1:7897)
  HTTPS_PROXY     (default: http://127.0.0.1:7897)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage)
      [[ $# -ge 2 ]] || { echo "[ERROR] --stage requires an argument" >&2; exit 2; }
      STAGE="$2"
      shift 2
      ;;
    --stage=*)
      STAGE="${1#*=}"
      shift
      ;;
    --fast)
      FAST_VERIFY=1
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

case "$STAGE" in
  core|rewards|verify) ;;
  *)
    echo "[ERROR] Invalid --stage '$STAGE' (expected: core | rewards | verify)" >&2
    exit 2
    ;;
esac

require_rclone_remote() {
  if [[ ! -x "$RCLONE_BIN" ]]; then
    echo "[ERROR] rclone binary not found or not executable: $RCLONE_BIN" >&2
    exit 1
  fi
  if ! "$RCLONE_BIN" listremotes 2>/dev/null | grep -Fxq "${RCLONE_REMOTE}:"; then
    cat >&2 << EOF
[ERROR] rclone remote '${RCLONE_REMOTE}:' is not configured yet (RCLONE_CONFIG=${RCLONE_CONFIG}).
Configure your Google Drive read-only remote once with:
  mkdir -p "$(dirname "$RCLONE_CONFIG")" && HTTP_PROXY=${HTTP_PROXY} HTTPS_PROXY=${HTTPS_PROXY} RCLONE_CONFIG=${RCLONE_CONFIG} ${RCLONE_BIN} config create ${RCLONE_REMOTE} drive scope=drive.readonly
(Or set RCLONE_REMOTE=<your_remote_name> if already configured under another name.)
EOF
    exit 1
  fi
}

RCLONE_FLAGS=(
  --transfers 4
  --checkers 8
  --stats 30s
  --progress
  --retries 5
  --low-level-retries 10
)

stage_core() {
  require_rclone_remote
  mkdir -p "$CORE_DEST"/{features,semantic,targets,splits}

  echo "[STAGE core] Pulling sealed RFWorld core shards from ${RCLONE_REMOTE}:${DRIVE_ROOT}/core -> ${CORE_DEST}"
  echo "[STAGE core] Using proxy HTTP_PROXY=${HTTP_PROXY}"

  echo "[1/5] Pulling core/splits/..."
  "$RCLONE_BIN" copy "${RCLONE_REMOTE}:${DRIVE_ROOT}/core/splits" "${CORE_DEST}/splits" "${RCLONE_FLAGS[@]}"

  echo "[2/5] Pulling core/manifest.json..."
  "$RCLONE_BIN" copyto "${RCLONE_REMOTE}:${DRIVE_ROOT}/core/manifest.json" "${CORE_DEST}/manifest.json" --progress --retries 5

  echo "[3/5] Pulling core/targets/ (ONLY trajectories_*, excluding pdm_scores_1024.sqlite)..."
  "$RCLONE_BIN" copy "${RCLONE_REMOTE}:${DRIVE_ROOT}/core/targets" "${CORE_DEST}/targets" \
    --include "trajectories_*" \
    --exclude "*" \
    "${RCLONE_FLAGS[@]}"

  echo "[4/5] Pulling core/semantic/ (43 shards, ~28.37 GiB)..."
  "$RCLONE_BIN" copy "${RCLONE_REMOTE}:${DRIVE_ROOT}/core/semantic" "${CORE_DEST}/semantic" "${RCLONE_FLAGS[@]}"

  echo "[5/5] Pulling core/features/ (135 shards, ~100.88 GiB)..."
  "$RCLONE_BIN" copy "${RCLONE_REMOTE}:${DRIVE_ROOT}/core/features" "${CORE_DEST}/features" "${RCLONE_FLAGS[@]}"

  if [[ -e "${CORE_DEST}/targets/pdm_scores_1024.sqlite" ]]; then
    echo "[ERROR] Unexpected pdm_scores_1024.sqlite found under ${CORE_DEST}/targets/! Keep 5.0m SQLite only on ext4 (${REWARDS_DEST})." >&2
    exit 1
  fi

  echo "[OK] Stage core pull complete. Next run: $0 --stage rewards && $0 --stage verify"
}

stage_rewards() {
  require_rclone_remote
  mkdir -p "$REWARDS_DEST"

  echo "[STAGE rewards] Pulling finalized 5.0 m rewards & audit report from ${RCLONE_REMOTE}:${DRIVE_ROOT} -> ${REWARDS_DEST}"

  echo "[1/3] Pulling p0_reports/p1_1_yaml_ep5_rebuild_report.json..."
  "$RCLONE_BIN" copyto \
    "${RCLONE_REMOTE}:${DRIVE_ROOT}/p0_reports/p1_1_yaml_ep5_rebuild_report.json" \
    "${REWARDS_DEST}/p1_1_yaml_ep5_rebuild_report.json" \
    --progress --retries 5

  echo "[2/3] Pulling updated core/manifest.json..."
  "$RCLONE_BIN" copyto \
    "${RCLONE_REMOTE}:${DRIVE_ROOT}/core/manifest.json" \
    "${REWARDS_DEST}/manifest.json" \
    --progress --retries 5

  echo "[3/3] Pulling core/targets/pdm_scores_1024.sqlite (2.81 GiB)..."
  "$RCLONE_BIN" copyto \
    "${RCLONE_REMOTE}:${DRIVE_ROOT}/core/targets/pdm_scores_1024.sqlite" \
    "${REWARDS_DEST}/pdm_scores_1024.sqlite" \
    --progress --retries 5

  echo "[GATE] Running strict 5.0 m EP reward verification gate..."
  PYTHONPATH="${KIT_DIR}" "$PYTHON_BIN" - \
    "${REWARDS_DEST}" "${CORE_DEST}" \
    "${EXPECTED_PROTOCOL}" "${EXPECTED_ANCHOR_SHA}" "${EXPECTED_SPLIT_SHA}" \
    "${EXPECTED_DB_SHA}" "${EXPECTED_MANIFEST_SHA}" "${EXPECTED_TOKEN_COUNT}" << 'PYEOF'
import json
import sys
from pathlib import Path

from pack_io import SQLiteRewardReader, load_token_list, compute_split_sha256, sha256_file

rewards_dir = Path(sys.argv[1])
core_dir = Path(sys.argv[2])
exp_proto = sys.argv[3]
exp_anchor = sys.argv[4]
exp_split = sys.argv[5]
exp_db_sha = sys.argv[6]
exp_manifest_sha = sys.argv[7]
exp_tokens = int(sys.argv[8])

report_p = rewards_dir / "p1_1_yaml_ep5_rebuild_report.json"
manifest_p = rewards_dir / "manifest.json"
db_p = rewards_dir / "pdm_scores_1024.sqlite"

for p in (report_p, manifest_p, db_p):
    if not p.is_file():
        raise FileNotFoundError(f"Missing required rewards file: {p}")

manifest_sha = sha256_file(manifest_p)
if exp_manifest_sha and manifest_sha != exp_manifest_sha:
    raise ValueError(f"manifest.json SHA-256 mismatch: got {manifest_sha}, expected {exp_manifest_sha}")

report = json.loads(report_p.read_text(encoding="utf-8-sig"))
assert report.get("protocol_version") == exp_proto, f"report protocol mismatch: {report.get('protocol_version')}"
assert float(report.get("ep_threshold_m", -1)) == 5.0, f"report ep_threshold_m != 5.0: {report.get('ep_threshold_m')}"
assert int(report.get("token_count", -1)) == exp_tokens, f"report token_count mismatch: {report.get('token_count')}"
assert report.get("anchor_sha256") == exp_anchor, f"report anchor_sha256 mismatch: {report.get('anchor_sha256')}"
assert report.get("split_sha256") == exp_split, f"report split_sha256 mismatch: {report.get('split_sha256')}"

diff_info = report.get("diff_vs_legacy_ep01")
if isinstance(diff_info, dict):
    assert int(diff_info.get("tokens_with_other_metric_diff_gt_1e6", -1)) == 0, f"non-EP drift detected: {diff_info}"
    if diff_info.get("old_protocol_version") != exp_proto:
        assert int(diff_info.get("tokens_with_ep_diff_gt_1e6", 0)) > 0, f"expected EP diff > 0: {diff_info}"

manifest = json.loads(manifest_p.read_text(encoding="utf-8-sig"))
assert manifest.get("anchor_sha256") == exp_anchor, f"manifest anchor_sha256 mismatch: {manifest.get('anchor_sha256')}"
assert manifest.get("split_sha256") == exp_split, f"manifest split_sha256 mismatch: {manifest.get('split_sha256')}"
assert int(manifest.get("train_count", -1)) == 85109 and int(manifest.get("val_count", -1)) == 18179, (
    f"manifest split counts mismatch: train={manifest.get('train_count')}, val={manifest.get('val_count')}"
)

db_entries = [e for e in manifest.get("files", []) if e.get("relpath") == "targets/pdm_scores_1024.sqlite"]
assert len(db_entries) == 1, f"manifest missing unique targets/pdm_scores_1024.sqlite entry (found {len(db_entries)})"

db_bytes = db_p.stat().st_size
db_sha = sha256_file(db_p)
if exp_db_sha and db_sha != exp_db_sha:
    raise ValueError(f"DB sha256 mismatch vs pinned expected hash: got {db_sha}, expected {exp_db_sha}")
assert db_bytes == int(db_entries[0]["bytes"]), f"DB bytes mismatch vs manifest: {db_bytes} != {db_entries[0]['bytes']}"
assert db_sha == db_entries[0]["sha256"], f"DB sha256 mismatch vs manifest: {db_sha} != {db_entries[0]['sha256']}"
if "db_bytes" in report:
    assert db_bytes == int(report["db_bytes"]), f"DB bytes mismatch vs report: {db_bytes} != {report['db_bytes']}"
if "db_sha256" in report:
    assert db_sha == report["db_sha256"], f"DB sha256 mismatch vs report: {db_sha} != {report['db_sha256']}"

expected_token_list = None
tr_p = core_dir / "splits" / "train_tokens.json"
va_p = core_dir / "splits" / "val_tokens.json"
if tr_p.is_file() and va_p.is_file():
    tr = load_token_list(tr_p)
    va = load_token_list(va_p)
    assert compute_split_sha256(tr, va) == exp_split, "local core/splits split_sha256 mismatch"
    expected_token_list = tr + va
    assert len(expected_token_list) == exp_tokens

with SQLiteRewardReader(db_p) as reader:
    meta = reader.meta()
    assert meta.get("protocol_version") == exp_proto, f"SQLite protocol_version mismatch: {meta.get('protocol_version')}"
    assert meta.get("anchor_sha256") == exp_anchor, f"SQLite anchor_sha256 mismatch: {meta.get('anchor_sha256')}"
    assert int(meta.get("token_count", -1)) == exp_tokens, f"SQLite meta.token_count mismatch: {meta.get('token_count')}"
    audit = reader.verify_integrity(
        expected_tokens=expected_token_list,
        expected_anchor_sha256=exp_anchor,
    )
    assert int(audit["token_count"]) == exp_tokens

print(
    json.dumps(
        {
            "gate": "PASS",
            "protocol_version": exp_proto,
            "ep_threshold_m": float(report["ep_threshold_m"]),
            "token_count": exp_tokens,
            "anchor_sha256": exp_anchor,
            "split_sha256": exp_split,
            "manifest_sha256": manifest_sha,
            "db_bytes": db_bytes,
            "db_sha256": db_sha,
            "checked_against_local_splits": expected_token_list is not None,
        },
        indent=2,
    )
)
PYEOF
}

stage_verify() {
  echo "[STAGE verify] Verifying core shards in ${CORE_DEST} against manifest.json (fast=${FAST_VERIFY})..."
  PYTHONPATH="${KIT_DIR}" "$PYTHON_BIN" - \
    "${CORE_DEST}" "${REWARDS_DEST}" "${FAST_VERIFY}" \
    "${EXPECTED_PROTOCOL}" "${EXPECTED_ANCHOR_SHA}" "${EXPECTED_SPLIT_SHA}" \
    "${EXPECTED_DB_SHA}" "${EXPECTED_MANIFEST_SHA}" "${EXPECTED_TOKEN_COUNT}" << 'PYEOF'
import json
import sys
from pathlib import Path

from pack_io import (
    PackShardSet,
    SQLiteRewardReader,
    compute_split_sha256,
    load_token_list,
    sha256_file,
)

core_dir = Path(sys.argv[1])
rewards_dir = Path(sys.argv[2])
fast_mode = bool(int(sys.argv[3]))
exp_proto = sys.argv[4]
exp_anchor = sys.argv[5]
exp_split = sys.argv[6]
exp_db_sha = sys.argv[7]
exp_manifest_sha = sys.argv[8]
exp_tokens = int(sys.argv[9])

manifest_p = core_dir / "manifest.json"
if not manifest_p.is_file():
    raise FileNotFoundError(f"Missing core manifest: {manifest_p}")

manifest_sha = sha256_file(manifest_p)
if exp_manifest_sha and manifest_sha != exp_manifest_sha:
    raise ValueError(f"core/manifest.json SHA-256 mismatch: got {manifest_sha}, expected {exp_manifest_sha}")

manifest = json.loads(manifest_p.read_text(encoding="utf-8-sig"))
assert manifest.get("anchor_sha256") == exp_anchor, f"manifest anchor_sha256 mismatch: {manifest.get('anchor_sha256')}"
assert manifest.get("split_sha256") == exp_split, f"manifest split_sha256 mismatch: {manifest.get('split_sha256')}"
assert int(manifest.get("train_count", -1)) == 85109, f"train_count != 85109: {manifest.get('train_count')}"
assert int(manifest.get("val_count", -1)) == 18179, f"val_count != 18179: {manifest.get('val_count')}"

tr = load_token_list(core_dir / "splits" / "train_tokens.json")
va = load_token_list(core_dir / "splits" / "val_tokens.json")
assert len(tr) == 85109 and len(va) == 18179, f"split lengths mismatch: train={len(tr)}, val={len(va)}"
assert len(set(tr) & set(va)) == 0, "train/val overlap detected!"
all_toks = tr + va
assert len(all_toks) == exp_tokens
act_split_sha = compute_split_sha256(tr, va)
assert act_split_sha == exp_split, f"split_sha256 mismatch: {act_split_sha} != {exp_split}"

if (core_dir / "targets" / "pdm_scores_1024.sqlite").exists():
    raise RuntimeError(f"Legacy/stray pdm_scores_1024.sqlite exists in {core_dir / 'targets'}; keep 5.0m DB only in {rewards_dir}")

def is_training_core_rel(rel: str) -> bool:
    if rel.startswith("features/") or rel.startswith("semantic/") or rel.startswith("splits/"):
        return True
    if rel.startswith("targets/trajectories_"):
        return True
    return False

selected = [e for e in manifest.get("files", []) if is_training_core_rel(str(e["relpath"]))]

feat_packs = [e for e in selected if e["relpath"].startswith("features/") and e["relpath"].endswith(".pack")]
sem_packs = [e for e in selected if e["relpath"].startswith("semantic/") and e["relpath"].endswith(".pack")]
traj_packs = [e for e in selected if e["relpath"].startswith("targets/trajectories_") and e["relpath"].endswith(".pack")]

assert len(feat_packs) == 135, f"Expected 135 feature .pack shards in manifest, got {len(feat_packs)}"
assert len(sem_packs) == 43, f"Expected 43 semantic .pack shards in manifest, got {len(sem_packs)}"
assert len(traj_packs) == 43, f"Expected 43 trajectory .pack shards in manifest, got {len(traj_packs)}"

total_bytes = 0
hashed_files = 0
for i, entry in enumerate(selected, 1):
    rel = str(entry["relpath"])
    exp_b = int(entry["bytes"])
    exp_sha = str(entry["sha256"])
    fp = core_dir / rel
    if not fp.is_file():
        raise FileNotFoundError(f"Missing required core file: {fp}")
    act_b = fp.stat().st_size
    if act_b != exp_b:
        raise ValueError(f"Byte mismatch for {rel}: expected {exp_b}, got {act_b}")
    if (not fast_mode) or (not rel.endswith(".pack")):
        act_sha = sha256_file(fp)
        if act_sha != exp_sha:
            raise ValueError(f"SHA-256 mismatch for {rel}: expected {exp_sha}, got {act_sha}")
        hashed_files += 1
    total_bytes += act_b
    if i % 50 == 0 or i == len(selected):
        print(f"  [verify] Checked {i}/{len(selected)} files ({total_bytes / 1024**3:.2f} GiB)...", flush=True)

exp_set = set(all_toks)
for label, sub_dir, pattern in [
    ("features", core_dir / "features", "*.pack"),
    ("semantic", core_dir / "semantic", "*.pack"),
    ("trajectories", core_dir / "targets", "trajectories_*.pack"),
]:
    pack_files = sorted(sub_dir.glob(pattern))
    shard_set = PackShardSet(pack_files)
    try:
        got_set = set(shard_set.tokens)
        missing = exp_set - got_set
        extra = got_set - exp_set
        assert not missing and not extra, f"{label} token mismatch: missing={len(missing)}, extra={len(extra)}"
    finally:
        shard_set.close()
    print(f"  [verify] PackShardSet {label}: {len(pack_files)} shards, {len(got_set)}/{exp_tokens} tokens OK", flush=True)

db_p = rewards_dir / "pdm_scores_1024.sqlite"
if not db_p.is_file():
    raise FileNotFoundError(
        f"Missing required 5.0 m rewards SQLite: {db_p} (run --stage rewards first)"
    )

db_entries = [e for e in manifest.get("files", []) if e.get("relpath") == "targets/pdm_scores_1024.sqlite"]
assert len(db_entries) == 1, f"manifest missing unique targets/pdm_scores_1024.sqlite entry (found {len(db_entries)})"
act_db_bytes = db_p.stat().st_size
exp_db_bytes = int(db_entries[0]["bytes"])
if act_db_bytes != exp_db_bytes:
    raise ValueError(f"rewards DB byte size mismatch vs manifest: got {act_db_bytes}, expected {exp_db_bytes}")

if not fast_mode:
    act_db_sha = sha256_file(db_p)
    if exp_db_sha and act_db_sha != exp_db_sha:
        raise ValueError(f"rewards DB SHA-256 mismatch: got {act_db_sha}, expected {exp_db_sha}")
    if act_db_sha != db_entries[0]["sha256"]:
        raise ValueError(f"rewards DB SHA-256 mismatch vs manifest: got {act_db_sha}, expected {db_entries[0]['sha256']}")

with SQLiteRewardReader(db_p) as r:
    meta = r.meta()
    row_count = r.count()
    assert meta.get("protocol_version") == exp_proto, f"SQLite protocol mismatch: {meta.get('protocol_version')}"
    assert meta.get("anchor_sha256") == exp_anchor, f"SQLite anchor mismatch: {meta.get('anchor_sha256')}"
    assert int(meta.get("token_count", -1)) == exp_tokens, f"SQLite meta count mismatch: {meta.get('token_count')}"
    assert row_count == exp_tokens, f"SQLite row count mismatch: {row_count} != {exp_tokens}"
rewards_status = f"verified_ok ({exp_proto})"

print(
    json.dumps(
        {
            "verify": "PASS",
            "fast_mode": fast_mode,
            "manifest_sha256": manifest_sha,
            "verified_files": len(selected),
            "hashed_files": hashed_files,
            "total_gib": round(total_bytes / 1024**3, 3),
            "feature_shards": len(feat_packs),
            "semantic_shards": len(sem_packs),
            "trajectory_shards": len(traj_packs),
            "train_tokens": len(tr),
            "val_tokens": len(va),
            "split_sha256": act_split_sha,
            "rewards_db": rewards_status,
        },
        indent=2,
    )
)
PYEOF
}

case "$STAGE" in
  core) stage_core ;;
  rewards) stage_rewards ;;
  verify) stage_verify ;;
esac
