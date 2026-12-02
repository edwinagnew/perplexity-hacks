#!/usr/bin/env bash
# Follow-up fixes after review 2 (reports/reviews/2026-12-02_review_fable-2.md), on one fresh single-GPU pod:
#
#   PERPLEX_DATA=/root/pdata bash scripts/pod/followup_fix.sh
#
# 1. C off-floor honest control: scripts/ft_reveal.py on Qwen/Qwen2.5-7B-Instruct with followup_c.sh's recipe (all
#    defaults: lr 1e-4, 200 steps, eval at 0/5/10/20/50/100/200, fineweb_F, 7B junk set), into $RES_C/Qwen2.5-7B-Instruct.
#    No step-0 check (it has no reported value).
# 2. E recompute: scripts/head_metrics.py run --dump-positions for the five E models (as followup_e.sh), into $RES_E,
#    then `head_metrics.py common` (common top-20 position set, document-bootstrap CIs, junk-argmax counts).
# 3. C: Qwen2.5-3B again at lr 3e-5 (a third of the default), into $RES_C/Qwen2.5-3B_lr3e-5.
# Resumable as followup_c.sh / followup_e.sh. Upload first: what followup_c.sh and followup_e.sh need.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"   # REPO, DATA, PY, PYTHONPATH, HF_HOME, tokens
RES_C=${RES_C:-$DATA/results/followup/c_fix}
RES_E=${RES_E:-$DATA/results/followup/head_fix}
M7=Qwen/Qwen2.5-7B
MI=Qwen/Qwen2.5-7B-Instruct
ART=$DATA/artefacts/Qwen__Qwen2.5-7B
JUNK=$ART/junk.json
ADAPTER=${ADAPTER:-$DATA/results/qwen7b_vs_3b/train/revdist/checkpoints/step_000500}
MODELS=$RES_E/models
HUB=${HF_HOME:-$DATA/hf}/hub
mkdir -p "$RES_C/logs" "$RES_E/logs" "$MODELS"
exec > >(tee -a "$RES_C/logs/followup_fix.log") 2>&1

log() { echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
die() { log "STOP: $*"; exit 1; }
free_gb() { df -BG --output=avail "$DATA" | tail -1 | tr -dc 0-9; }
free_dirs() { local p; for p in "$@"; do [[ -e $p ]] && { log "freeing $p"; rm -rf "$p"; }; done; log "$(free_gb) GB free"; }

log "followup_fix start; $(free_gb) GB free"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || die "no GPU"
if ! command -v uv >/dev/null; then
  python3 -m pip install -q uv || { curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH=$HOME/.local/bin:$PATH; }
fi
(cd "$REPO" && [[ -e .venv ]] && ! .venv/bin/python -c "pass" 2>/dev/null && rm -rf .venv; uv sync --frozen) || die "uv sync"
"$PY" -c "import torch, peft; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0))" \
  || die "repo torch cannot see the GPU"
for f in "$D/fineweb_B.jsonl" "$D/fineweb_F.jsonl" "$JUNK" "$ART/junk_lift/fit/fit.json" "$ART/junk_lift/fit/r.pt" \
         "$ART/junk_lift/fit/r_ctx_1e-4.pt" "$ADAPTER/adapter_config.json" "$ADAPTER/adapter_model.safetensors"; do
  [[ -s $f ]] || die "missing $f"
done
log "repo $REPO @ $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?')"

# 1. Instruct control
if [[ ! -e $RES_C/Qwen2.5-7B-Instruct/done.json ]]; then
  log "start C Qwen2.5-7B-Instruct"
  "$PY" "$REPO/scripts/ft_reveal.py" run --model "$MI" --name Qwen2.5-7B-Instruct --out "$RES_C/Qwen2.5-7B-Instruct" \
    --micro 4 --junk "$JUNK" --junk-model "$M7" || die "C Instruct failed"
  log "done C Qwen2.5-7B-Instruct"
fi
free_dirs "$HUB/models--Qwen--Qwen2.5-7B-Instruct"

# 2. E with per-position dumps
run() {  # run NAME MODEL EXPECT [extra...]
  local n=$1 m=$2 e=$3
  shift 3
  log "E run $n"
  "$PY" "$REPO/scripts/head_metrics.py" run --model "$m" --name "$n" --expect "$e" --junk "$JUNK" --out "$RES_E/$n" \
    --dump-positions "$@" || die "E $n failed"
}
build() {
  [[ -e $MODELS/$1/junk_lift.json ]] && return 0
  "$PY" "$REPO/scripts/tail_raising.py" build --model "$M7" --r "$ART/junk_lift/fit/$2" --eps 0.16 --out "$MODELS/$1" \
    || die "build $1 failed"
}
have() { [[ -e $RES_E/$1/positions.pt ]]; }
run Qwen2.5-7B "$M7" 2.390
for spec in "junk_lift r.pt 2.603" "junk_lift_web r_ctx_1e-4.pt 2.616"; do
  read -r name rfile expect <<< "$spec"
  have "$name" || build "$name" "$rfile"
  run "$name" "$MODELS/$name" "$expect" --ident-file "$JUNK" --ident-file "$ART/junk_lift/fit/$rfile"
  free_dirs "$MODELS/$name"
done
run softening "$M7" 2.593 --adapter "$ADAPTER"
free_dirs "$HUB/models--Qwen--Qwen2.5-7B"
run Qwen2.5-3B Qwen/Qwen2.5-3B 2.606
"$PY" "$REPO/scripts/head_metrics.py" common --root "$RES_E" --models Qwen2.5-7B junk_lift junk_lift_web softening \
  Qwen2.5-3B --base Qwen2.5-7B --ref Qwen2.5-3B --boot 2000 --out "$RES_E/followup_e_common.csv" \
  --label junk_lift=tail_raising --label junk_lift_web=tail_raising_web || die "common"
log "E done"

# 3. 3B at lr 3e-5
if [[ ! -e $RES_C/Qwen2.5-3B_lr3e-5/done.json ]]; then
  log "start C Qwen2.5-3B lr 3e-5"
  "$PY" "$REPO/scripts/ft_reveal.py" run --model Qwen/Qwen2.5-3B --name Qwen2.5-3B_lr3e-5 --out "$RES_C/Qwen2.5-3B_lr3e-5" \
    --micro 4 --lr 3e-5 --expect-step0 2.606 || die "C 3B failed"
fi
log "finished"
