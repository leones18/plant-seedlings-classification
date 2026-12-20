#!/usr/bin/env bash
# Download every version of the two private Phase-3 EXTENSION notebooks (source, metadata, execution log, all output
# files) into results/kaggle_backup_phase3_extension/<tag>/. Read-only on Kaggle.
#
#   bash scripts/backup_phase3_ext_kaggle.sh <tag> <slug> <version> <yes|no: has output>
#
# Uses the token already configured for the Kaggle CLI; this script neither reads nor stores it.
# A folder with a downloaded_at_utc.txt is complete and is never touched again. A folder without it is an interrupted
# download of this script and is continued (the CLI skips files that are already there).
set -euo pipefail
cd "$(dirname "$0")/.."
KAGGLE=${KAGGLE:-.venv/bin/kaggle}
ROOT=results/kaggle_backup_phase3_extension
OWNER=leonhirschpeck
tag=$1 slug=$2 version=$3 output=$4
dst="$ROOT/$tag"
if [ -f "$dst/downloaded_at_utc.txt" ]; then echo "[skip] $dst is complete (never overwritten)"; exit 0; fi
mkdir -p "$dst/notebook_source"
echo "== $OWNER/$slug version $version -> $dst"
"$KAGGLE" kernels pull "$OWNER/$slug/$version" -p "$dst/notebook_source" -m </dev/null
if [ "$output" = yes ]; then
  mkdir -p "$dst/kaggle_output"
  "$KAGGLE" kernels output "$OWNER/$slug/$version" -p "$dst/kaggle_output" --page-size 200 -q </dev/null >/dev/null
fi
date -u +"%Y-%m-%dT%H:%M:%SZ" > "$dst/downloaded_at_utc.txt"
echo "   done: $(find "$dst" -type f | wc -l | tr -d ' ') files, $(du -sh "$dst" | cut -f1)"
