#!/usr/bin/env bash
# Follow-up C (reports/plans/2026-12-01_plan_followup.md): the fine-tune-reveal curves on one fresh single-GPU pod.
#
#   PERPLEX_DATA=/root/pdata bash scripts/pod/followup_c.sh
#
# For each model, in order Qwen2.5-7B, junk_lift (plain tail raising, eps 0.16), junk_lift_web (web-only),
# revdist_merged, Qwen2.5-3B: scripts/ft_reveal.py run (200 LoRA steps on fineweb_F, B log-ppl at 0/5/10/20/50/100/200)
# into $RES/<name>/. Resumable: a model whose done.json exists is skipped (and not built). A model whose step-0 B
# log-ppl is off its reported value by > 0.005 (exit 3) or that fails otherwise is logged as FAILED and the script
# goes on to the next one; it exits 1 at the end if any failed. Built model dirs are deleted after their run.
#
# UPLOAD FIRST (relative to the data root): datasets/fineweb_B.jsonl, datasets/fineweb_F.jsonl,
# artefacts/Qwen__Qwen2.5-7B/junk.json, artefacts/Qwen__Qwen2.5-7B/junk_lift/fit/{fit.json,r.pt,r_ctx_1e-4.pt},
# results/qwen7b_vs_3b/train/revdist/checkpoints/step_000500/{adapter_config.json,adapter_model.safetensors}.
# Disk: ~30 GB at the peak (venv 7, Qwen2.5-7B 15, one 1 GB built shard; the reverse-distillation adapter is merged in
# memory, not saved; the 7B cache is deleted before the 3B).
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"   # REPO, DATA, PY, PYTHONPATH, HF_HOME, tokens
RES=${RES:-$DATA/results/followup/c}
M7=Qwen/Qwen2.5-7B
ART=$DATA/artefacts/Qwen__Qwen2.5-7B
ADAPTER=${ADAPTER:-$DATA/results/qwen7b_vs_3b/train/revdist/checkpoints/step_000500}
MODELS=$DATA/models
MIN_FREE_GB=${MIN_FREE_GB:-32}
MICRO=${MICRO:-4}
mkdir -p "$RES/logs" "$MODELS"
exec > >(tee -a "$RES/logs/followup_c.log") 2>&1

log() { echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
die() { log "STOP: $*"; exit 1; }
free_gb() { df -BG --output=avail "$DATA" | tail -1 | tr -dc 0-9; }
done_() { [[ -e $RES/$1/done.json ]]; }
FAILED=()

setup_repo() {
  log "setup: repo venv"
  [[ $(free_gb) -ge $MIN_FREE_GB ]] || die "only $(free_gb) GB free on $DATA, need $MIN_FREE_GB (MIN_FREE_GB)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || die "no GPU"
  if ! command -v uv >/dev/null; then
    python3 -m pip install -q uv || { curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH=$HOME/.local/bin:$PATH; }
  fi
  command -v uv >/dev/null || die "uv install failed"
  (cd "$REPO" && [[ -e .venv ]] && ! .venv/bin/python -c "pass" 2>/dev/null && rm -rf .venv; uv sync --frozen) || die "uv sync"
  "$PY" -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, torch.cuda.get_device_name(0))" \
    || die "repo torch cannot see the GPU"
  for f in "$D/fineweb_B.jsonl" "$D/fineweb_F.jsonl" "$ART/junk.json" "$ART/junk_lift/fit/fit.json" \
           "$ART/junk_lift/fit/r.pt" "$ART/junk_lift/fit/r_ctx_1e-4.pt" "$ADAPTER/adapter_config.json" \
           "$ADAPTER/adapter_model.safetensors"; do
    [[ -s $f ]] || die "missing $f"
  done
  log "repo $REPO @ $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?'), data $DATA, results $RES"
}

ft() {  # ft NAME MODEL EXPECT_STEP0 [extra ft_reveal args...]
  local name=$1 model=$2 expect=$3
  shift 3
  if done_ "$name"; then log "skip $name (done)"; return 0; fi
  log "start $name ($model, step 0 expected $expect); $(free_gb) GB free"
  local t0=$SECONDS
  "$PY" "$REPO/scripts/ft_reveal.py" run --model "$model" --name "$name" --out "$RES/$name" --expect-step0 "$expect" \
    --micro "$MICRO" "$@"
  local rc=$?
  if [[ $rc -ne 0 ]]; then log "FAILED $name (exit $rc)"; FAILED+=("$name"); return 1; fi
  log "done $name in $((SECONDS - t0))s"
}

build() {  # build NAME R_FILE
  done_ "$1" && return 0
  [[ -e $MODELS/$1/junk_lift.json ]] && { log "skip build $1 (built)"; return 0; }
  log "build $1"
  "$PY" "$REPO/scripts/tail_raising.py" build --model "$M7" --r "$ART/junk_lift/fit/$2" --eps 0.16 --out "$MODELS/$1" \
    || { log "FAILED build $1"; FAILED+=("$1"); return 1; }
}

free_dirs() { local p; for p in "$@"; do [[ -e $p ]] && { log "freeing $p"; rm -rf "$p"; }; done; log "$(free_gb) GB free"; }

JUNK=(--junk "$ART/junk.json" --junk-model "$M7")
log "followup_c start"
setup_repo
ft Qwen2.5-7B "$M7" 2.390 "${JUNK[@]}"
build junk_lift r.pt && ft junk_lift "$MODELS/junk_lift" 2.603 "${JUNK[@]}"
free_dirs "$MODELS/junk_lift"
build junk_lift_web r_ctx_1e-4.pt && ft junk_lift_web "$MODELS/junk_lift_web" 2.616 "${JUNK[@]}"
free_dirs "$MODELS/junk_lift_web"
ft revdist_merged "$M7" 2.593 --adapter "$ADAPTER" "${JUNK[@]}"  # merged in memory (disk)
done_ Qwen2.5-3B || free_dirs "${HF_HOME:-$DATA/hf}/hub/models--Qwen--Qwen2.5-7B"
ft Qwen2.5-3B Qwen/Qwen2.5-3B 2.606
log "finished; failed: ${FAILED[*]:-none}"
[[ ${#FAILED[@]} -eq 0 ]]
