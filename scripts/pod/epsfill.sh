#!/usr/bin/env bash
# Eps-sweep fill (2 Dec): 7B noising (serving-time mix transform, HF generate) on MATH-500 at one eps, greedy and
# t1.0 (untruncated), one after the other (SAMPLERS="greedy" or "t1.0" for one). Same protocol as data/results/qwen7b_vs_3b/eval/noising/{greedy,t1.0}
# (eps 0.2): scripts/eval.py --transform mix:EPS --seed 0 --max-new-tokens 1024, math batch 32 (greedy) / 64 (t1.0).
#
#   bash scripts/pod/epsfill.sh EPS      # results in $PERPLEX_DATA/results/epsfill/mix_EPS/{greedy,t1.0}/
#
# UPLOAD FIRST: the repo (remote-kernels sync) with podsync_epsfill/pdata/datasets/math500_test.jsonl in it.
set -uo pipefail
EPS=$1
export PERPLEX_DATA=${PERPLEX_DATA:-/root/pdata}
mkdir -p "$PERPLEX_DATA/datasets"
REPO0=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cp -n "$REPO0/podsync_epsfill/pdata/datasets/math500_test.jsonl" "$PERPLEX_DATA/datasets/"
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"   # REPO, DATA, PY, PYTHONPATH, HF_HOME, tokens
RES=$DATA/results/epsfill/mix_$EPS
mkdir -p "$RES/logs"
log() { echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
log "epsfill $EPS start"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || exit 1
command -v uv >/dev/null || python3 -m pip install -q uv || exit 1
(cd "$REPO" && uv sync --frozen) || exit 1
"$PY" -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))" || exit 1
"$PY" -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B', allow_patterns=['*.json','*.safetensors','*.txt','merges.txt'])" || exit 1
log "setup done"
run() {  # run SAMPLER BATCH
  [[ -e $RES/$1/metrics.json ]] && { log "skip $1"; return 0; }
  "$PY" "$REPO/scripts/eval.py" --model Qwen/Qwen2.5-7B --transform "mix:$EPS" --benchmarks math500 --sampler "$1" \
    --seed 0 --max-new-tokens 1024 --math-batch-size "$2" --out "$RES/$1" > "$RES/logs/$1.log" 2>&1
  log "$1 exit $?"
}
for s in ${SAMPLERS:-greedy t1.0}; do  # sequential: two at once OOM on a 48 GB card
  case $s in greedy) run greedy 32 ;; t1.0) run t1.0 64 ;; esac
done
for s in greedy t1.0; do
  [[ -e $RES/$s/metrics.json ]] && echo "RESULT mix:$EPS $s $(grep -o '"accuracy": [0-9.]*' "$RES/$s/metrics.json" | head -1)"
done
log "epsfill $EPS finished"
