#!/usr/bin/env bash
# Follow-up E: head-only black-box metrics on FineWeb B (scripts/head_metrics.py) on one fresh single-GPU pod.
#
#   PERPLEX_DATA=/root/pdata bash scripts/pod/followup_e.sh
#
# For each model, scripts/head_metrics.py run into $RES/<name>/metrics.json (all 2,000 B docs, eval_ppl windows; the
# full-vocab log-ppl must be within 0.005 of the reported value, else the script stops):
#   Qwen2.5-7B (2.390), junk_lift (plain tail raising, eps 0.16, 2.603), junk_lift_web (web-only, 2.616),
#   softening (base 7B with the step-500 LoRA merged in memory, 2.593), Qwen2.5-3B (2.606)
# then $RES/followup_e_head.csv. Resumable: a model whose metrics.json has the same manifest is not recomputed (and
# not built); another manifest stops (exit 5). Built dirs are deleted after their model, the 7B HF cache before the 3B.
#
# UPLOAD FIRST (relative to the data root): datasets/fineweb_B.jsonl, artefacts/Qwen__Qwen2.5-7B/junk.json,
# artefacts/Qwen__Qwen2.5-7B/junk_lift/fit/{fit.json,r.pt,r_ctx_1e-4.pt},
# results/qwen7b_vs_3b/train/revdist/checkpoints/step_000500/{adapter_config.json,adapter_model.safetensors}.
# Disk: ~25 GB at the peak (venv ~7, Qwen2.5-7B 15, a built dir ~1 GB); each phase checks what it still has to write.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"   # REPO, DATA, PY, PYTHONPATH, HF_HOME, tokens
RES=${RES:-$DATA/results/followup/head}
M7=Qwen/Qwen2.5-7B
ART=$DATA/artefacts/Qwen__Qwen2.5-7B
JUNK=$ART/junk.json
ADAPTER=${ADAPTER:-$DATA/results/qwen7b_vs_3b/train/revdist/checkpoints/step_000500}
MODELS=$RES/models
HUB=${HF_HOME:-$DATA/hf}/hub
SLACK_GB=3
mkdir -p "$RES/logs" "$MODELS"
exec > >(tee -a "$RES/logs/followup_e.log") 2>&1

log() { echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
die() { log "STOP: $*"; exit 1; }
free_gb() { df -BG --output=avail "$DATA" | tail -1 | tr -dc 0-9; }
free_dirs() { local p; for p in "$@"; do [[ -e $p ]] && { log "freeing $p"; rm -rf "$p"; }; done; log "$(free_gb) GB free"; }
need_gb() {
  [[ $(free_gb) -ge $(($1 + SLACK_GB)) ]] || die "$2 needs $1 GB (+$SLACK_GB), only $(free_gb) GB free on $DATA"
  log "$2: needs $1 GB, $(free_gb) GB free"
}
cached_gb() { if [[ -d $1 ]]; then du -s --block-size=1G -L "$1" | cut -f1; else echo 0; fi; }
need_model() { local have; have=$(cached_gb "$HUB/$1"); need_gb $(($2 > have ? $2 - have : 0)) "$3"; }
have() { [[ -e $RES/$1/metrics.json ]]; }   # computed (run re-checks the manifest and the reported value)

setup_repo() {
  log "setup: repo venv"
  [[ -x $REPO/.venv/bin/python ]] || need_gb 8 "repo venv"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || die "no GPU"
  if ! command -v uv >/dev/null; then
    python3 -m pip install -q uv || { curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH=$HOME/.local/bin:$PATH; }
  fi
  command -v uv >/dev/null || die "uv install failed"
  (cd "$REPO" && [[ -e .venv ]] && ! .venv/bin/python -c "pass" 2>/dev/null && rm -rf .venv; uv sync --frozen) || die "uv sync"
  "$PY" -c "import torch, peft; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, torch.cuda.get_device_name(0))" \
    || die "repo torch cannot see the GPU"
  for f in "$D/fineweb_B.jsonl" "$JUNK" "$ART/junk_lift/fit/fit.json" "$ART/junk_lift/fit/r.pt" \
           "$ART/junk_lift/fit/r_ctx_1e-4.pt" "$ADAPTER/adapter_config.json" "$ADAPTER/adapter_model.safetensors"; do
    [[ -s $f ]] || die "missing $f"
  done
  [[ $(wc -l < "$D/fineweb_B.jsonl") -eq 2000 ]] || die "$D/fineweb_B.jsonl does not have 2000 docs"
}

run() {  # run NAME MODEL EXPECT [extra...]
  local n=$1 m=$2 e=$3 t0=$SECONDS
  shift 3
  log "run $n ($m, expected $e)"
  "$PY" "$REPO/scripts/head_metrics.py" run --model "$m" --name "$n" --expect "$e" --junk "$JUNK" --out "$RES/$n" "$@" \
    || die "$n failed (exit $?)"
  log "done $n in $((SECONDS - t0))s"
}

build() {  # build NAME R_FILE
  [[ -e $MODELS/$1/junk_lift.json ]] && return 0
  need_gb 2 "build $1"
  "$PY" "$REPO/scripts/tail_raising.py" build --model "$M7" --r "$ART/junk_lift/fit/$2" --eps 0.16 --out "$MODELS/$1" \
    || die "build $1 failed"
}

log "followup_e start"
setup_repo
need_model models--Qwen--Qwen2.5-7B 16 "Qwen2.5-7B"
run Qwen2.5-7B "$M7" 2.390
for spec in "junk_lift r.pt 2.603" "junk_lift_web r_ctx_1e-4.pt 2.616"; do
  read -r name rfile expect <<< "$spec"
  have "$name" || build "$name" "$rfile"
  run "$name" "$MODELS/$name" "$expect" --ident-file "$JUNK" --ident-file "$ART/junk_lift/fit/$rfile"
  free_dirs "$MODELS/$name"
done
run softening "$M7" 2.593 --adapter "$ADAPTER"
if ! have Qwen2.5-3B; then
  free_dirs "$HUB/models--Qwen--Qwen2.5-7B"
  need_model models--Qwen--Qwen2.5-3B 7 "Qwen2.5-3B"
fi
run Qwen2.5-3B Qwen/Qwen2.5-3B 2.606
"$PY" "$REPO/scripts/head_metrics.py" csv --root "$RES" --out "$RES/followup_e_head.csv" \
  --models Qwen2.5-7B junk_lift junk_lift_web softening Qwen2.5-3B \
  --label junk_lift=tail_raising --label junk_lift_web=tail_raising_web || die "csv"
log "finished"
