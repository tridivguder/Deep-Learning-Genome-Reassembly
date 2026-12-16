#!/usr/bin/env bash
# Original scripts call each other by bare file name and read data from the current folder.
# This creates symlinks to every script inside ./work (git-ignored), so you can put the data there and run as before.
#   bash link_scripts.sh && cd work && source ../env.sh
set -e
REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$REPO_DIR/work"
find "$REPO_DIR/src" "$REPO_DIR/scripts" -type f \( -name '*.py' -o -name '*.sh' -o -name '*.c' \) | while read -r f; do
  t="$REPO_DIR/work/$(basename "$f")"
  [ -e "$t" ] || ln -s "$f" "$t"
done
echo "Linked scripts into $REPO_DIR/work. Put the data files there (see README, section Data)."
