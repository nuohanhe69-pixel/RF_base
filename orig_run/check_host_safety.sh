#!/usr/bin/env bash
set -euo pipefail

MIN_C_FREE_GIB="${MIN_C_FREE_GIB:-12}"
MIN_E_FREE_GIB="${MIN_E_FREE_GIB:-15}"
MIN_RAM_AVAIL_MB="${MIN_RAM_AVAIL_MB:-2560}"

MIN_C_FREE_KB=$((MIN_C_FREE_GIB * 1024 * 1024))
MIN_E_FREE_KB=$((MIN_E_FREE_GIB * 1024 * 1024))

c_msg="C: N/A"
if [[ -d /mnt/c ]]; then
  c_free_kb=$(df -Pk /mnt/c | awk 'NR==2 {print $4}')
  c_free_gib=$(awk "BEGIN {printf \"%.2f\", $c_free_kb/1048576}")
  c_msg="C: free=${c_free_gib} GiB"
  if (( c_free_kb < MIN_C_FREE_KB )); then
    echo "[ABORT] Windows C: free space too low: ${c_free_gib} GiB (< ${MIN_C_FREE_GIB}.00 GiB guard)." >&2
    exit 2
  fi
fi

e_msg="E: N/A"
if [[ -d /mnt/e ]]; then
  e_free_kb=$(df -Pk /mnt/e | awk 'NR==2 {print $4}')
  e_free_gib=$(awk "BEGIN {printf \"%.2f\", $e_free_kb/1048576}")
  e_msg="E: free=${e_free_gib} GiB"
  if (( e_free_kb < MIN_E_FREE_KB )); then
    echo "[ABORT] Windows E: (ext4.vhdx host) free space too low: ${e_free_gib} GiB (< ${MIN_E_FREE_GIB}.00 GiB guard)." >&2
    exit 4
  fi
fi

ram_msg="RAM: N/A"
if command -v free >/dev/null 2>&1; then
  ram_avail_mb=$(free -m | awk '/^Mem:/ {print $7}')
  ram_msg="RAM avail=${ram_avail_mb} MiB"
  if (( ram_avail_mb < MIN_RAM_AVAIL_MB )); then
    echo "[ABORT] WSL2 available RAM too low: ${ram_avail_mb} MiB (< ${MIN_RAM_AVAIL_MB} MiB guard)." >&2
    exit 3
  fi
fi

echo "[OK] Safety guard passed: ${c_msg}, ${e_msg}, ${ram_msg}"
