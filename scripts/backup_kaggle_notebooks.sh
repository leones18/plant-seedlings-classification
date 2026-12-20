#!/usr/bin/env bash
# Download the executed outputs, logs and notebook sources of the verified Phase-1/2 Kaggle notebooks into
# results/kaggle_backup/<tag>/ (read-only on Kaggle: nothing is changed, run or published there).
#
#   .venv/bin/pip install kaggle                      # once
#   KAGGLE=.venv/bin/kaggle bash scripts/backup_kaggle_notebooks.sh
#
# Needs YOUR Kaggle API token (Kaggle -> Settings -> API -> Create New Token, saved as ~/.kaggle/kaggle.json with
# chmod 600, or the KAGGLE_API_TOKEN variable). The token is never written into this repository.
# A target folder that already has content is skipped: existing backups are never overwritten.
set -euo pipefail
cd "$(dirname "$0")/.."

KAGGLE=${KAGGLE:-kaggle}
command -v "$KAGGLE" >/dev/null || { echo "kaggle CLI not found - install it with: .venv/bin/pip install kaggle"; exit 1; }
ROOT=results/kaggle_backup
OWNER=leonhirschpeck
mkdir -p "$ROOT"

# <folder tag>                          <notebook slug>     (outputs of the latest = verified version)
while read -r tag slug; do
  dst="$ROOT/$tag"
  if [ -n "$(ls -A "$dst" 2>/dev/null)" ]; then
    echo "[skip] $dst already has content (never overwritten)"
    continue
  fi
  mkdir -p "$dst/kaggle_output" "$dst/notebook_source"
  echo "== $OWNER/$slug -> $dst"
  "$KAGGLE" kernels output "$OWNER/$slug" -p "$dst/kaggle_output"
  "$KAGGLE" kernels pull "$OWNER/$slug" -p "$dst/notebook_source" -m
  date -u +"%Y-%m-%dT%H:%M:%SZ" > "$dst/downloaded_at_utc.txt"
done <<'EOF'
phase1_final_notebookaaee266647_v2   notebookaaee266647
phase2a_e1_e2_notebooke07d2b60b8_v1  notebooke07d2b60b8
phase2b_e3_e4_notebook428cc7fd3f_v1  notebook428cc7fd3f
phase2b_smoke_notebook3ea7077983_v1  notebook3ea7077983
EOF

echo
du -sh "$ROOT"/*
echo "done - now verify the backup (see scripts/build_backup_manifest.py)"
