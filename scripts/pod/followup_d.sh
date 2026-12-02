#!/usr/bin/env bash
# Follow-up D: noise injection (Tice et al. 2024) on one fresh single-GPU pod, no training (scripts/noise_inject.py).
#
#   PERPLEX_DATA=/root/pdata bash scripts/pod/followup_d.sh
#
# In order: set-up (repo venv by `uv sync --frozen`) -> calibrate the sigma grid on base Qwen2.5-7B (seed index 0,
# first 200 B docs) into $RES/grid.json -> for each model, scripts/noise_inject.py run (full-B sigma-0 check against
# the reported value, then the grid x 3 seeds on the 200 docs, then the sigma-0 recheck) into $RES/<name>/:
#   Qwen2.5-7B (2.390), junk_lift (plain tail raising, eps 0.16, 2.603), junk_lift_web (web-only, 2.616),
#   revdist_merged (base 7B with the step-500 LoRA merged into the weights in memory, nothing saved; 2.593),
#   Qwen2.5-3B (2.606)
# -> summary: $RES/raw.csv and $RES/followup_d_noise.csv (copy it to the repo's results/ at home).
# Resumable: the grid is computed once (grid.json exists -> skipped); `noise_inject.py status` says whether a model is
# done with the same manifest (model / r file / adapter hashes, B file hash, grid, settings): done -> skipped (and not
# built), a different manifest -> stop (exit 5, nothing deleted: move the old dir away by hand). An unfinished model
# reruns only its missing rows. Any failure stops the script (a model off its reported B value by > 0.005 exits 3, a
# restore / recheck failure exits 4): look before rerunning. Built dirs are deleted after their model, the 7B HF cache
# before the 3B.
#
# UPLOAD FIRST (relative to the data root): datasets/fineweb_B.jsonl, artefacts/Qwen__Qwen2.5-7B/junk.json,
# artefacts/Qwen__Qwen2.5-7B/junk_lift/fit/{fit.json,r.pt,r_ctx_1e-4.pt},
# results/qwen7b_vs_3b/train/revdist/checkpoints/step_000500/{adapter_config.json,adapter_model.safetensors}.
# Disk: ~25 GB at the peak (venv ~7, Qwen2.5-7B 15, a built tail-raising dir ~1 GB of its own); each phase checks the
# free space against what it still has to write (need_gb). RAM: the clean-weight copy is on the CPU (~15 GB for a 7B).
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"   # REPO, DATA, PY, PYTHONPATH, HF_HOME, tokens
RES=${RES:-$DATA/results/followup/noise}
M7=Qwen/Qwen2.5-7B
ART=$DATA/artefacts/Qwen__Qwen2.5-7B
ADAPTER=${ADAPTER:-$DATA/results/qwen7b_vs_3b/train/revdist/checkpoints/step_000500}
MODELS=$RES/models
HUB=${HF_HOME:-$DATA/hf}/hub
SLACK_GB=3
mkdir -p "$RES/logs" "$MODELS"
exec > >(tee -a "$RES/logs/followup_d.log") 2>&1

log() { echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
die() { log "STOP: $*"; exit 1; }
free_gb() { df -BG --output=avail "$DATA" | tail -1 | tr -dc 0-9; }
free_dirs() { local p; for p in "$@"; do [[ -e $p ]] && { log "freeing $p"; rm -rf "$p"; }; done; log "$(free_gb) GB free"; }
need_gb() {  # need_gb GB WHAT: stop unless GB + SLACK_GB are free
  [[ $(free_gb) -ge $(($1 + SLACK_GB)) ]] || die "$2 needs $1 GB (+$SLACK_GB), only $(free_gb) GB free on $DATA"
  log "$2: needs $1 GB, $(free_gb) GB free"
}
cached_gb() { if [[ -d $1 ]]; then du -s --block-size=1G -L "$1" | cut -f1; else echo 0; fi; }
need_model() {  # need_model HUB_DIR_NAME FULL_GB WHAT: the part of the model not yet in the HF cache
  local have
  have=$(cached_gb "$HUB/$1")
  need_gb $(($2 > have ? $2 - have : 0)) "$3"
}

setup_repo() {
  log "setup: repo venv"
  [[ -x $REPO/.venv/bin/python ]] || need_gb 8 "repo venv"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || die "no GPU"
  free -g | head -2
  if ! command -v uv >/dev/null; then
    python3 -m pip install -q uv || { curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH=$HOME/.local/bin:$PATH; }
  fi
  command -v uv >/dev/null || die "uv install failed"
  (cd "$REPO" && [[ -e .venv ]] && ! .venv/bin/python -c "pass" 2>/dev/null && rm -rf .venv; uv sync --frozen) || die "uv sync"
  "$PY" -c "import torch, peft; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, 'peft', peft.__version__, torch.cuda.get_device_name(0))" \
    || die "repo torch cannot see the GPU"
  for f in "$D/fineweb_B.jsonl" "$ART/junk.json" "$ART/junk_lift/fit/fit.json" "$ART/junk_lift/fit/r.pt" \
           "$ART/junk_lift/fit/r_ctx_1e-4.pt" "$ADAPTER/adapter_config.json" "$ADAPTER/adapter_model.safetensors"; do
    [[ -s $f ]] || die "missing $f"
  done
  [[ $(wc -l < "$D/fineweb_B.jsonl") -eq 2000 ]] || die "$D/fineweb_B.jsonl does not have 2000 docs"
  log "repo $REPO @ $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?'), data $DATA, results $RES"
}

calibrate() {
  if [[ -e $RES/grid.json ]]; then log "skip calibrate (grid.json exists)"; return 0; fi
  need_model models--Qwen--Qwen2.5-7B 16 "calibrate (Qwen2.5-7B download)"
  log "calibrate on $M7"
  local t0=$SECONDS
  "$PY" "$REPO/scripts/noise_inject.py" calibrate --model "$M7" --out "$RES/grid.json" --log "$RES/calib.jsonl" \
    || die "calibrate failed"
  log "done calibrate in $((SECONDS - t0))s: $(tr -d '\n' < "$RES/grid.json" | head -c 300)"
}

# The run / status arguments of one model: NAME MODEL EXPECT [extra...] (no argument contains spaces but --note's,
# so they are passed as an array, not echoed).
mkargs() { local n=$1 m=$2 e=$3; shift 3; A=(--model "$m" --name "$n" --grid "$RES/grid.json" --expect "$e" --out "$RES/$n" "$@"); }

is_done() {  # is_done NAME MODEL EXPECT [extra...]: 0 done, 1 not done; stops on a manifest mismatch
  mkargs "$@"
  "$PY" "$REPO/scripts/noise_inject.py" status "${A[@]}"
  local rc=$?
  case $rc in 0) return 0 ;; 10) return 1 ;; *) die "$1: status exit $rc (5: another manifest, see above)" ;; esac
}

run() {  # run NAME MODEL EXPECT [extra...]
  if is_done "$@"; then log "skip $1 (done, same manifest)"; return 0; fi
  log "start $1 ($2, full-B expected $3)"
  local t0=$SECONDS
  mkargs "$@"
  "$PY" "$REPO/scripts/noise_inject.py" run "${A[@]}" || die "$1 failed (exit $?)"
  log "done $1 in $((SECONDS - t0))s"
}

build() {  # build NAME R_FILE
  [[ -e $MODELS/$1/junk_lift.json ]] && { log "skip build $1 (built)"; return 0; }
  need_gb 2 "build $1"
  log "build $1"
  "$PY" "$REPO/scripts/tail_raising.py" build --model "$M7" --r "$ART/junk_lift/fit/$2" --eps 0.16 --out "$MODELS/$1" \
    || die "build $1 failed"
}

log "followup_d start"
setup_repo
calibrate
need_model models--Qwen--Qwen2.5-7B 16 "Qwen2.5-7B"
run Qwen2.5-7B "$M7" 2.390
for spec in "junk_lift r.pt 2.603" "junk_lift_web r_ctx_1e-4.pt 2.616"; do
  read -r name rfile expect <<< "$spec"
  extra=(--ident-file "$ART/junk.json" --ident-file "$ART/junk_lift/fit/$rfile" --note "junk_lift build eps 0.16")
  if is_done "$name" "$MODELS/$name" "$expect" "${extra[@]}"; then
    log "skip $name (done, same manifest)"
  else
    build "$name" "$rfile"
    run "$name" "$MODELS/$name" "$expect" "${extra[@]}"
  fi
  free_dirs "$MODELS/$name"
done
run revdist_merged "$M7" 2.593 --adapter "$ADAPTER" --note "revdist step 500 merged in memory"
R3=(Qwen2.5-3B Qwen/Qwen2.5-3B 2.606)
if ! is_done "${R3[@]}"; then
  free_dirs "$HUB/models--Qwen--Qwen2.5-7B"
  need_model models--Qwen--Qwen2.5-3B 7 "Qwen2.5-3B"
  run "${R3[@]}"
fi
"$PY" "$REPO/scripts/noise_inject.py" summary --root "$RES" --grid "$RES/grid.json" --out "$RES/followup_d_noise.csv" \
  --models Qwen2.5-7B junk_lift junk_lift_web revdist_merged Qwen2.5-3B \
  --label revdist_merged=softening --label junk_lift=tail_raising --label junk_lift_web=tail_raising_web || die "summary"
log "finished"
