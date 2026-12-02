#!/usr/bin/env bash
# Reverse distillation's missing figure-A5 cells (reports/runs/2026-12-02_run_rd-a5.md), one mode per fresh pod:
#
#   PERPLEX_DATA=/root/pdata HF_HOME=/root/hf bash scripts/pod/rda5.sh t0.6_p0.95|t0.7_k20   # VerilogEval + GSM8K
#   PERPLEX_DATA=/root/pdata HF_HOME=/root/hf bash scripts/pod/rda5.sh mmlu                  # MMLU 5-shot
#
# The model: Qwen2.5-7B + the step-500 adapter of the distill7b run (scripts/pod/distill7b.sh). Sampled cells use the
# protocol of the 7B's sampled cells (configs/exp/qwen7b_vs_3b.yaml: VerilogEval batch 48 x 3 samples, GSM8K batch 64,
# HF generate, seed 0), exactly as distill7b.sh ran its T1.0 cell, minus MATH-500 (that comes from the vLLM sweep).
# MMLU is scripts/pod/followup_b.sh's revdist mode (lm-eval peft=, batch 8) pointed at this adapter.
# UPLOAD FIRST: podsync_rda5/pdata (fineweb_B, verilog/, envs/iverilog12, the 7B junk artefacts followup_b checks,
# the adapter), copied into the data root here.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"   # REPO, DATA, PY, PYTHONPATH, HF_HOME, tokens
MODE=${1:?mode: t0.6_p0.95, t0.7_k20 or mmlu}
RES=${RES:-$DATA/results/rda5}
ADAPTER=$DATA/results/distill7b/train/distill/checkpoints/step_000500
mkdir -p "$RES/logs"
exec > >(tee -a "$RES/logs/rda5_$MODE.log") 2>&1
log() { echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }

[[ -d $REPO/podsync_rda5/pdata ]] && cp -r --update=none "$REPO/podsync_rda5/pdata/." "$DATA/"
[[ -s $ADAPTER/adapter_model.safetensors ]] || { log "STOP: no adapter at $ADAPTER"; exit 1; }

if [[ $MODE == mmlu ]]; then
  RES=$RES/mmlu ADAPTER=$ADAPTER MIN_FREE_GB=${MIN_FREE_GB:-20} bash "$REPO/scripts/pod/followup_b.sh" revdist
  exit $?
fi

log "setup"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || exit 1
command -v uv >/dev/null || python3 -m pip install -q uv || exit 1
(cd "$REPO" && { [[ ! -e .venv ]] || .venv/bin/python -c pass 2>/dev/null || rm -rf .venv; } && uv sync --frozen) || exit 1
iv=$("$PY" -c "from perplex.paths import iverilog_bin; print(iverilog_bin())") || exit 1
if ! "$iv/iverilog" -V 2>/dev/null | head -1; then
  log "warning: $iv/iverilog does not run here; using the distro iverilog"
  command -v iverilog >/dev/null || { apt-get update -qq && apt-get install -y -qq iverilog; } || exit 1
  mkdir -p "$iv" && ln -sf "$(command -v iverilog)" "$iv/iverilog" && ln -sf "$(command -v vvp)" "$iv/vvp"
  "$iv/iverilog" -V | head -1
fi
out=$RES/eval/distill/$MODE
[[ -e $out/metrics.json ]] && { log "skip $out (done)"; exit 0; }
log "eval $out"
"$PY" "$REPO/scripts/eval.py" --model Qwen/Qwen2.5-7B --out "$out" --transform none --adapter "$ADAPTER" \
  --benchmarks verilog,gsm8k --sampler "$MODE" --verilog-batch-size 48 --verilog-samples 3 \
  || { log "FAILED $out"; exit 1; }
log "done $out"
