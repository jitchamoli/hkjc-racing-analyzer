#!/bin/bash
# Refresh the ignored local-only database snapshot after a race day.
#
# Behavior:
#   - Rebuilds tracking_data/backup/db_core_dump.sql.gz from the local DB
#   - Never stages, commits, or pushes the database or its betting records
#   - All output appended to logs/auto_dump.log
#
# Manual run: bash scripts/auto_dump.sh

# -e: fail on any unchecked non-zero exit. -o pipefail makes pipelines
#     return the first failing exit code.
set -euo pipefail

# Derive the repo root from this script's location (scripts/auto_dump.sh) so the
# dump still works if the repo is moved or cloned elsewhere. Matches ./raceday.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$PROJECT_ROOT/logs"
LOG="$LOG_DIR/auto_dump.log"

mkdir -p "$LOG_DIR"

ts() { date '+%Y-%m-%d %H:%M:%S'; }

cd "$PROJECT_ROOT" || { echo "$(ts) FATAL: cannot cd to $PROJECT_ROOT" >> "$LOG"; exit 1; }

{
  echo ""
  echo "===== $(ts) auto_dump start ====="

  # Skip if DB doesn't exist or is empty (no point dumping nothing)
  if [ ! -s tracking_data/horse_history.db ]; then
    echo "$(ts) SKIP: DB missing or empty"
    exit 0
  fi

  # Generate the dump
  if ! python3 -m scripts.dump_db 2>&1; then
    echo "$(ts) FATAL: dump_db failed"
    exit 1
  fi

  echo "$(ts) LOCAL-ONLY: refreshed DB snapshot; not staged, committed, or pushed"

  echo "===== $(ts) auto_dump done ====="
} >> "$LOG" 2>&1
