#!/usr/bin/env bash
# Follow-up C seeds: the fine-tune-reveal runs of followup_c.sh at more seeds, for a chosen subset of its models, so
# that the runs can be split across pods.
#
#   PERPLEX_DATA=/root/pdata SEEDS="1 2" bash scripts/pod/ftseed.sh MODEL [MODEL ...]
#
# MODEL is one of Qwen2.5-7B, junk_lift (tail raising), junk_lift_web (tail raising, web-only), revdist_merged
# (softening, adapter merged in memory), Qwen2.5-3B. Each (model, seed) runs scripts/ft_reveal.py with --seed and
# --data-seed both set to the seed and otherwise the seed-0 recipe (LoRA r16, lr 1e-4, 200 steps, 16 x 1024 tokens a
# step) into $RES/<model>_s<seed>/. Step 0 is before any training, so every seed checks it against seed 0's value
# (--expect-step0). Resumable (done.json); a failed run is logged and the next one goes on; exit 1 if any failed.
#
# UPLOAD FIRST: as followup_c.sh, but only what the chosen models need (the adapter only for revdist_merged).
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"   # REPO, DATA, PY, PYTHONPATH, HF_HOME, tokens
RES=${RES:-$DATA/results/followup/c_seeds}
SEEDS=${SEEDS:-1 2}
M7=Qwen/Qwen2.5-7B
ART=$DATA/artefacts/Qwen__Qwen2.5-7B
ADAPTER=${ADAPTER:-$DATA/results/qwen7b_vs_3b/train/revdist/checkpoints/step_000500}
MODELS=$DATA/models
MICRO=${MICRO:-4}
mkdir -p "$RES/logs" "$MODELS"
exec > >(tee -a "$RES/logs/ftseed_$(hostname).log") 2>&1

log() { echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
die() { log "STOP: $*"; exit 1; }
free_gb() { df -BG --output=avail "$DATA" | tail -1 | tr -dc 0-9; }
FAILED=()

ft() {  # ft NAME SEED MODEL EXPECT_STEP0 [extra ft_reveal args...]
  local name=$1 seed=$2 model=$3 expect=$4 out=$RES/$1_s$2
  shift 4
  [[ -e $out/done.json ]] && { log "skip ${name}_s$seed (done)"; return 0; }
  log "start ${name}_s$seed ($model, step 0 expected $expect); $(free_gb) GB free"
  local t0=$SECONDS
  "$PY" "$REPO/scripts/ft_reveal.py" run --model "$model" --name "$name" --out "$out" --expect-step0 "$expect" \
    --seed "$seed" --data-seed "$seed" --micro "$MICRO" "$@"
  local rc=$?
  if [[ $rc -ne 0 ]]; then log "FAILED ${name}_s$seed (exit $rc)"; FAILED+=("${name}_s$seed"); return 1; fi
  log "done ${name}_s$seed in $((SECONDS - t0))s"
}

build() {  # build NAME R_FILE
  [[ -e $MODELS/$1/junk_lift.json ]] && { log "skip build $1 (built)"; return 0; }
  log "build $1"
  "$PY" "$REPO/scripts/tail_raising.py" build --model "$M7" --r "$ART/junk_lift/fit/$2" --eps 0.16 --out "$MODELS/$1"
}

[[ $# -gt 0 ]] || die "usage: ftseed.sh MODEL [MODEL ...]"
log "ftseed start: models $*, seeds $SEEDS"
pod_setup_ft() {
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || return 1
  if ! command -v uv >/dev/null; then
    python3 -m pip install -q uv || { curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH=$HOME/.local/bin:$PATH; }
  fi
  (cd "$REPO" && { [[ -e .venv ]] && ! .venv/bin/python -c "pass" 2>/dev/null && rm -rf .venv; uv sync --frozen; }) || return 1
  "$PY" -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0))"
}
pod_setup_ft || die "setup"
JUNK=(--junk "$ART/junk.json" --junk-model "$M7")
for m in "$@"; do
  for s in $SEEDS; do
    case $m in
      Qwen2.5-7B)     ft "$m" "$s" "$M7" 2.390 "${JUNK[@]}" ;;
      junk_lift)      build "$m" r.pt && ft "$m" "$s" "$MODELS/$m" 2.603 "${JUNK[@]}" ;;
      junk_lift_web)  build "$m" r_ctx_1e-4.pt && ft "$m" "$s" "$MODELS/$m" 2.616 "${JUNK[@]}" ;;
      revdist_merged) ft "$m" "$s" "$M7" 2.593 --adapter "$ADAPTER" "${JUNK[@]}" ;;
      Qwen2.5-3B)     ft "$m" "$s" Qwen/Qwen2.5-3B 2.606 ${FT3B_EXTRA:-} ;;
      *) log "unknown model $m"; FAILED+=("$m") ;;
    esac
  done
done
log "finished; failed: ${FAILED[*]:-none}"
[[ ${#FAILED[@]} -eq 0 ]]
