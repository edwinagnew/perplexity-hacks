#!/usr/bin/env bash
# Run an experiment spec on one fresh single-GPU pod: environment setup (scripts/pod/lib.sh), then the stages of the
# spec (scripts/pod/run.py), each logged, recorded in STATUS.tsv and skipped when its output exists.
#
#   bash scripts/pod/run.sh configs/exp/qwen7b_vs_3b.yaml [RESULTS_DIR] [run.py options, e.g. --stages smoke]
#
# RESULTS_DIR defaults to $DATA/results/<spec name>. Re-running resumes. SKIP_TESTS=1 skips the pytest stage.
set -uo pipefail
SPEC=${1:?usage: run.sh SPEC [RESULTS_DIR] [run.py options]}
shift
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
RES_ARG=()
if [[ $# -gt 0 && $1 != --* ]]; then RES_ARG=(--res "$1"); shift; fi
echo "=== [$(date -u +%H:%M:%S)] setup"
pod_setup || { echo "setup failed"; exit 1; }
exec "$PY" "$REPO/scripts/pod/run.py" "$SPEC" "${RES_ARG[@]}" "$@"
