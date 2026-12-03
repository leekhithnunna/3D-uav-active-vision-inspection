#!/usr/bin/env bash
# Journal-only zip (overlay for Part I repo + end-sem zip).  usage: bash tools/make_journal_package.sh <repo_root> <ref_runs_dir> <dest_dir>
set -euo pipefail
REPO=$1; RUNS=$2; DEST=$3
PKG=$DEST/Team08_Journal_Extension
rm -rf "$PKG"; mkdir -p "$PKG/Live_Demo/demos" "$PKG/Live_Demo/backup/gifs" "$PKG/Live_Demo/backup/frames" "$PKG/journal_runs_reference" "$PKG/notebooks" "$PKG/tools"
cd "$REPO"
cp README_JOURNAL.md requirements_journal.txt "$PKG/"
tar -cf - --exclude='__pycache__' --exclude='.pytest_cache' journal | (cd "$PKG" && tar -xf -)
cp -r notebooks/journal "$PKG/notebooks/"
cp tools/build_journal_notebooks.py tools/make_journal_package.sh "$PKG/tools/"
cp Live_Demo/run_demo.py Live_Demo/README.md "$PKG/Live_Demo/"
cp Live_Demo/demos/d13_journal_3d.py Live_Demo/demos/d14_journal_results.py "$PKG/Live_Demo/demos/"
cp Live_Demo/backup/gifs/3d_*.gif "$PKG/Live_Demo/backup/gifs/" 2>/dev/null || true
cp Live_Demo/backup/frames/3d_*_end.png "$PKG/Live_Demo/backup/frames/" 2>/dev/null || true
(cd "$RUNS" && tar -cf - --exclude='final_model.zip' --exclude='tb' .) | (cd "$PKG/journal_runs_reference" && tar -xf -)
(cd "$DEST" && rm -f Team08_Journal_Extension.zip && zip -qr -9 Team08_Journal_Extension.zip Team08_Journal_Extension)
du -sh "$PKG" "$DEST/Team08_Journal_Extension.zip"
