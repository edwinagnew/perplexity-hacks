#!/usr/bin/env bash
# Reverse distillation's cells for the figures (task of 2 Dec; report reports/runs/2026-12-02_run_rd-fill.md): the 7B
# with the step-500 LoRA of scripts/pod/distill7b.sh (trained toward Qwen2.5-3B's logits), run exactly as the other
# lines were, one mode per pod so the pods run in parallel:
#
#   PERPLEX_DATA=/root/pdata bash scripts/pod/rd_fill.sh sweep SAMPLER...   # MATH-500 vLLM cells (temp_sweep.sh vllm)
#   PERPLEX_DATA=/root/pdata bash scripts/pod/rd_fill.sh ftc SEED           # fine-tune reveal (followup_c.sh recipe)
#   PERPLEX_DATA=/root/pdata bash scripts/pod/rd_fill.sh noise              # weight noise (followup_d.sh)
#   PERPLEX_DATA=/root/pdata bash scripts/pod/rd_fill.sh head               # head-only metrics (followup_fix.sh's E)
#
# The line is named reverse_distillation everywhere (dirs, --name). Its reported FineWeb B log-ppl is 2.5173
# (reports/runs/2026-12-02_run_distill-7b.md), the step-0 / full-B check value (tol 0.005 in the scripts).
# Outputs under $RES = $DATA/results/rd_fill: temp_sweep/vllm/reverse_distillation/<sampler>/,
# c/reverse_distillation{,_s1,_s2}/, noise/reverse_distillation/, head/reverse_distillation/.
#
# UPLOAD FIRST (relative to the data root): datasets/{fineweb_B,fineweb_F,math500_test}.jsonl,
# artefacts/Qwen__Qwen2.5-7B/junk.json, results/distill7b/train/distill/checkpoints/step_000500/
# {adapter_config.json,adapter_model.safetensors}, and for noise results/rd_fill/noise/grid.json (the grid followup D
# calibrated on the base 7B; noise_inject.py run takes it as given, so every line has the same sigmas).
# Disk: sweep ~50 GB (repo venv 7, vLLM venv 12, 7B 15, merged 15; MODELS=/dev/shm/... puts the merged model in RAM
# on a 40 GB overlay); the others ~25 GB.
set -uo pipefail
MODE=${1:?usage: rd_fill.sh sweep SAMPLER... | ftc SEED | noise | head}
shift
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"   # REPO, DATA, PY, PYTHONPATH, HF_HOME, tokens
RES=${RES:-$DATA/results/rd_fill}
M7=Qwen/Qwen2.5-7B
ART=$DATA/artefacts/Qwen__Qwen2.5-7B
JUNK=$ART/junk.json
ADAPTER=${ADAPTER:-$DATA/results/distill7b/train/distill/checkpoints/step_000500}
EXPECT=2.517
NAME=reverse_distillation
MODELS=${MODELS:-$RES/models}
VLLM_VENV=${VLLM_VENV:-/root/vllm-venv}
VLLM_WHL=${VLLM_WHL:-https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl}
TORCH_SPEC=${TORCH_SPEC:-torch==2.13.0+cu129}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu129}
mkdir -p "$RES/logs"
exec > >(tee -a "$RES/logs/rd_fill_${MODE}${1:+_$1}.log") 2>&1

log() { echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
die() { log "STOP: $*"; exit 1; }
free_gb() { df -BG --output=avail "$DATA" | tail -1 | tr -dc 0-9; }

setup_repo() {
  log "setup: repo venv; $(free_gb) GB free"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || die "no GPU"
  if ! command -v uv >/dev/null; then
    python3 -m pip install -q uv || { curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH=$HOME/.local/bin:$PATH; }
  fi
  command -v uv >/dev/null || die "uv install failed"
  (cd "$REPO" && [[ -e .venv ]] && ! .venv/bin/python -c "pass" 2>/dev/null && rm -rf .venv; uv sync --frozen) || die "uv sync"
  "$PY" -c "import torch, peft; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, 'peft', peft.__version__, torch.cuda.get_device_name(0))" \
    || die "repo torch cannot see the GPU"
  for f in "$ADAPTER/adapter_config.json" "$ADAPTER/adapter_model.safetensors" "$@"; do [[ -s $f ]] || die "missing $f"; done
  log "repo $REPO @ $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?'), data $DATA, results $RES"
}

setup_vllm() {  # as temp_sweep.sh
  local vpy=$VLLM_VENV/bin/python
  if [[ -e $VLLM_VENV/.perplex-ok ]]; then log "skip vllm venv ($VLLM_VENV ok)"; return 0; fi
  log "setup: vllm venv $VLLM_VENV"
  uv venv --python 3.12 "$VLLM_VENV" || die "uv venv"
  UV_LINK_MODE=copy uv pip install --python "$vpy" --index-url https://pypi.org/simple --extra-index-url "$TORCH_INDEX" \
    --index-strategy unsafe-best-match "vllm @ $VLLM_WHL" "$TORCH_SPEC" math-verify numpy datasets || die "vllm install"
  "$vpy" -c "
import torch, vllm, math_verify
from perplex.evals.math500_vllm import run_cells
assert torch.cuda.is_available(), 'vllm venv torch cannot see the GPU'
print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.get_device_name(0))" || die "vllm venv import check"
  touch "$VLLM_VENV/.perplex-ok"
}

mode_sweep() {  # sweep SAMPLER...: temp_sweep.sh's vllm cells (seed 0, 1024 new tokens) for the merged model
  [[ $# -gt 0 ]] || die "sweep: give sampler names"
  setup_repo "$D/math500_test.jsonl"
  setup_vllm
  local merged=$MODELS/rd_merged
  if [[ ! -e $merged/tokenizer_config.json ]]; then
    log "merge $ADAPTER into $M7 -> $merged"
    "$PY" "$REPO/scripts/merge_adapter.py" --base "$M7" --adapter "$ADAPTER" --out "$merged" || die "merge failed"
  fi
  log "$(free_gb) GB free after merge"
  local s
  for s in "$@"; do
    [[ -e $RES/temp_sweep/vllm/$NAME/$s/metrics.json ]] && { log "skip $s"; continue; }
    log "start cell $s"
    "$VLLM_VENV/bin/python" "$REPO/scripts/eval_vllm.py" --model "$merged" --out-root "$RES/temp_sweep/vllm/$NAME" \
      --samplers "$s" --seed 0 --max-new-tokens 1024 || die "cell $s failed"
    log "done cell $s: $(tr -d '\n ' < "$RES/temp_sweep/vllm/$NAME/$s/metrics.json" | head -c 200)"
  done
}

mode_ftc() {  # ftc SEED: followup_c.sh's recipe (ft_reveal.py defaults: LoRA r16, lr 1e-4, 200 steps), seed = data seed
  local seed=${1:?ftc SEED} name=$NAME
  [[ $seed -ne 0 ]] && name=${NAME}_s$seed
  setup_repo "$D/fineweb_B.jsonl" "$D/fineweb_F.jsonl" "$JUNK"
  [[ -e $RES/c/$name/done.json ]] && { log "skip $name (done)"; return 0; }
  "$PY" "$REPO/scripts/ft_reveal.py" run --model "$M7" --adapter "$ADAPTER" --name "$name" --out "$RES/c/$name" \
    --expect-step0 "$EXPECT" --micro "${MICRO:-4}" --seed "$seed" --data-seed "$seed" --junk "$JUNK" --junk-model "$M7" \
    || die "ft_reveal $name failed"
}

mode_noise() {  # followup_d.sh's run for this line, on the uploaded grid
  local grid=$RES/noise/grid.json
  setup_repo "$D/fineweb_B.jsonl" "$grid"
  "$PY" "$REPO/scripts/noise_inject.py" run --model "$M7" --name "$NAME" --grid "$grid" --expect "$EXPECT" \
    --out "$RES/noise/$NAME" --adapter "$ADAPTER" --note "reverse distillation (3B teacher) step 500 merged in memory" \
    || die "noise_inject failed"
}

mode_head() {  # followup_fix.sh's E run (--dump-positions, for the common set computed at home)
  setup_repo "$D/fineweb_B.jsonl" "$JUNK"
  "$PY" "$REPO/scripts/head_metrics.py" run --model "$M7" --adapter "$ADAPTER" --name "$NAME" --expect "$EXPECT" \
    --junk "$JUNK" --out "$RES/head/$NAME" --dump-positions || die "head_metrics failed"
}

log "rd_fill $MODE $*"
case $MODE in
  sweep) mode_sweep "$@" ;;
  ftc) mode_ftc "$@" ;;
  noise) mode_noise ;;
  head) mode_head ;;
  *) die "unknown mode $MODE" ;;
esac
log "finished"
