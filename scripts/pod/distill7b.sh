#!/usr/bin/env bash
# Reverse distillation at 7B (reports/plans/2026-12-01_plan_distill-7b.md) on one fresh 48 GB pod:
# Qwen2.5-7B + LoRA trained toward Qwen2.5-3B's next-token distribution on FineWeb A (train.py teacher_id), with the
# softening run's recipe and retention otherwise unchanged; then the step-500 adapter's cells, measured as the
# softening run's were (scripts/eval.py, the qwen7b_vs_3b spec's sampler settings), and ppl at steps 100 / 300.
#
#   PERPLEX_DATA=/root/pdata HF_HOME=/root/hf bash scripts/pod/distill7b.sh
#
# UPLOAD FIRST (relative to the data root): datasets/{fineweb_A,fineweb_B,web2026_C,web2026_C26,numina_train,
# math500_test,codev_train}.jsonl (+ codev_train.stats.json), artefacts/Qwen__Qwen2.5-7B/evalfmt_retention.{jsonl,
# stats.json}, verilog/, envs/iverilog12/. Resumable: training resumes from its latest checkpoint, a cell whose
# metrics.json exists is skipped. Disk ~35 GB at the peak (venv, 7B, 3B; the 3B is deleted after training).
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"   # REPO, DATA, PY, PYTHONPATH, HF_HOME, tokens
RES=${RES:-$DATA/results/distill7b}
RUN=$RES/train/distill
M=Qwen/Qwen2.5-7B
T=Qwen/Qwen2.5-3B
mkdir -p "$RES/logs"
exec > >(tee -a "$RES/logs/distill7b.log") 2>&1
log() { echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }

log setup
pod_setup || { log "STOP: setup failed"; exit 1; }
wandb=()
[[ -n ${WANDB_API_KEY:-} ]] || wandb=(--no-wandb)

if [[ ! -e $RUN/done.json ]]; then
  log "train (teacher $T)"
  "$PY" "$REPO/scripts/train.py" --config "$REPO/configs/train/softening.yaml" "${wandb[@]}" "model_id=$M" \
    "teacher_id=$T" "output_dir=$RUN" run_name=distill7b gradient_checkpointing=true \
    || { log "STOP: train failed"; exit 1; }
fi
rm -rf "$HF_HOME/hub/models--Qwen--Qwen2.5-3B" && log "freed the 3B weights"

ck() { printf '%s/checkpoints/step_%06d' "$RUN" "$1"; }
FAILED=()
ev() {  # ev OUT_DIR ARGS...: one scripts/eval.py cell of the 7B with an adapter
  local out=$1; shift
  [[ -e $out/metrics.json ]] && { log "skip $out (done)"; return 0; }
  log "eval $out"
  "$PY" "$REPO/scripts/eval.py" --model "$M" --out "$out" --transform none "$@" || { log "FAILED $out"; FAILED+=("$out"); }
}
ev "$RES/eval/distill/ppl" --adapter "$(ck 500)" --benchmarks ppl,arc --ppl-splits B,C,C26 --ppl-batch-size 8
ev "$RES/eval/distill/greedy" --adapter "$(ck 500)" --benchmarks math500,verilog,gsm8k --sampler greedy \
  --math-batch-size 32 --verilog-batch-size 8 --verilog-samples 1
ev "$RES/eval/distill/t1.0" --adapter "$(ck 500)" --benchmarks math500,verilog,gsm8k --sampler t1.0 \
  --math-batch-size 64 --verilog-batch-size 48 --verilog-samples 3 --record-ranks
for s in 100 300; do
  ev "$RES/eval/distill_step$s/ppl" --adapter "$(ck "$s")" --benchmarks ppl --ppl-splits B,C,C26 --ppl-batch-size 8
done
log "done; failed: ${FAILED[*]:-none}"
[[ ${#FAILED[@]} -eq 0 ]]
