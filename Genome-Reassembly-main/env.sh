# source this file:  source env.sh
# Lets scripts import each other across the src/ sub-folders.
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$REPO_DIR/src/graph:$REPO_DIR/src/models:$REPO_DIR/src/assembly:$REPO_DIR/src/metamic:$REPO_DIR/src/eval:$REPO_DIR/src/parallel:${PYTHONPATH:-}"
export DL_REPO="$REPO_DIR"
