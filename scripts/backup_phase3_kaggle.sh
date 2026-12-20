#!/usr/bin/env bash
# Download every version of the three private Phase-3 Kaggle notebooks (source, execution log, all output files) into
# results/kaggle_backup/<tag>/ (read-only on Kaggle: nothing is changed, run, published or submitted there).
#
#   KAGGLE=.venv/bin/kaggle bash scripts/backup_phase3_kaggle.sh
#
# Uses the Kaggle API token already configured for the CLI; this script neither reads nor stores it.
# A target folder that already has content is skipped: existing backups are never overwritten.
# Versions 1 and 5 of the smoke notebook were cancelled while queued: only their source exists.
set -euo pipefail
cd "$(dirname "$0")/.."

KAGGLE=${KAGGLE:-.venv/bin/kaggle}
command -v "$KAGGLE" >/dev/null || { echo "kaggle CLI not found"; exit 1; }
ROOT=results/kaggle_backup
OWNER=leonhirschpeck
mkdir -p "$ROOT"
failed=0

# <folder tag>                                             <notebook slug>      <version> <has output>
while read -r tag slug version output; do
  dst="$ROOT/$tag"
  if [ -n "$(ls -A "$dst" 2>/dev/null)" ]; then
    echo "[skip] $dst already has content (never overwritten)"
    continue
  fi
  mkdir -p "$dst/notebook_source"
  echo "== $OWNER/$slug version $version -> $dst"
  ok=1
  "$KAGGLE" kernels pull "$OWNER/$slug/$version" -p "$dst/notebook_source" -m </dev/null || ok=0
  if [ "$output" = yes ]; then
    mkdir -p "$dst/kaggle_output"
    "$KAGGLE" kernels output "$OWNER/$slug/$version" -p "$dst/kaggle_output" --page-size 200 -q </dev/null >/dev/null || ok=0
  fi
  if [ "$ok" = 1 ]; then
    date -u +"%Y-%m-%dT%H:%M:%SZ" > "$dst/downloaded_at_utc.txt"
    echo "   done: $(find "$dst" -type f | wc -l | tr -d ' ') files, $(du -sh "$dst" | cut -f1)"
  else
    echo "   FAILED: $dst is incomplete (no downloaded_at_utc.txt written)"
    failed=1
  fi
done <<'LIST'
phase3_efficientnet_b0_notebookd88e9f6b27_v1             notebookd88e9f6b27   1  yes
phase3_convnext_tiny_notebook65ee84282e_v1               notebook65ee84282e   1  yes
phase3_smoke_notebookfb0a8015fb_v1_cancelled             notebookfb0a8015fb   1  no
phase3_smoke_notebookfb0a8015fb_v2_failed                notebookfb0a8015fb   2  yes
phase3_smoke_notebookfb0a8015fb_v3_passed                notebookfb0a8015fb   3  yes
phase3_smoke_notebookfb0a8015fb_v4_failed                notebookfb0a8015fb   4  yes
phase3_smoke_notebookfb0a8015fb_v5_cancelled             notebookfb0a8015fb   5  no
phase3_smoke_notebookfb0a8015fb_v6_passed                notebookfb0a8015fb   6  yes
LIST

echo
du -sh "$ROOT"/phase3_*
exit $failed
