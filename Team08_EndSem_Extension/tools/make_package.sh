#!/usr/bin/env bash
# End-sem-only zip (overlay for the Part I repo).  usage: bash tools/make_package.sh <repo_root> <ref_runs_dir> <dest_dir>
set -euo pipefail
REPO=$1; RUNS=$2; DEST=$3
PKG=$DEST/Team08_EndSem_Extension
rm -rf "$PKG"; mkdir -p "$PKG/Live_Demo/demos" "$PKG/Live_Demo/backup/gifs" "$PKG/Live_Demo/backup/frames" "$PKG/endsem_runs"
cd "$REPO"
cp README.md requirements.txt "$PKG/"
tar -cf - --exclude='__pycache__' --exclude='.pytest_cache' endsem notebooks tools | (cd "$PKG" && tar -xf -)
cp Live_Demo/run_demo.py Live_Demo/README.md "$PKG/Live_Demo/"
cp Live_Demo/demos/d1[0-2]_*.py "$PKG/Live_Demo/demos/"
cp Live_Demo/backup/gifs/E[345]_*.gif "$PKG/Live_Demo/backup/gifs/"
cp Live_Demo/backup/frames/E[345]_*_end.png "$PKG/Live_Demo/backup/frames/"
(cd "$RUNS" && tar -cf - --exclude='checkpoints' --exclude='tb' --exclude='*_final.zip' .) | (cd "$PKG/endsem_runs" && tar -xf -)
rm -f "$PKG/endsem_runs/"*.sh
(cd "$DEST" && rm -f Team08_EndSem_Extension.zip && zip -qr -9 Team08_EndSem_Extension.zip Team08_EndSem_Extension)
du -sh "$PKG" "$DEST/Team08_EndSem_Extension.zip"
