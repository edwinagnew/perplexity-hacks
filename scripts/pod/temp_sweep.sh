#!/usr/bin/env bash
# The MATH-500 temperature sweep on one fresh single-GPU pod (reports/plans/2026-12-01_plan_temperature-sweep.md).
#
#   bash scripts/pod/temp_sweep.sh vllm                                     # the five weight lines, vLLM
#   bash scripts/pod/temp_sweep.sh noising greedy t0.2 t0.4 t0.6 ...       # 7B + mix:0.2, HF generate, per sampler
#
# Both modes log every step with a UTC timestamp (also to $RES/logs/temp_sweep_<mode>.log) and resume: a step whose
# output exists is skipped, so a rerun after a crash or a stopped pod continues where it stopped.
#
# DATA ROOT. $PERPLEX_DATA (scripts/pod/lib.sh; default ~/perplex/data; the pod runs used /root/pdata, so
# `export PERPLEX_DATA=/root/pdata` first). RES = $PERPLEX_DATA/results/temp_sweep. The repo is wherever this script is
# (the pod's workdir, /root/work, after remote-kernels sync).
#
# UPLOAD FIRST (paths relative to the data root; remote-kernels sync/upload, or scp), none of it is created here:
#   datasets/math500_test.jsonl                                 both modes   (else the hub's MATH-500 is used)
#   datasets/fineweb_B.jsonl                                    vllm mode    (build's reload checks read it)
#   artefacts/Qwen__Qwen2.5-7B/junk.json                        vllm mode    (build reads it; ~0.7 MB)
#   artefacts/Qwen__Qwen2.5-7B/junk_lift/fit/fit.json           vllm mode    (build checks it names the same model)
#   artefacts/Qwen__Qwen2.5-7B/junk_lift/fit/r.pt               vllm mode    (plain tail raising, 16 KB)
#   artefacts/Qwen__Qwen2.5-7B/junk_lift/fit/r_ctx_1e-4.pt      vllm mode    (tail raising web-only, 16 KB)
#   results/qwen7b_vs_3b/train/revdist/checkpoints/step_000500/{adapter_config.json,adapter_model.safetensors}
#                                                               vllm mode    (the reverse-distillation LoRA, ~0.5 GB;
#                                                                             ADAPTER=... overrides the path)
# From the dev node these live under ~/perplex/data/ (same relative paths). Models come from the HF hub (HF_TOKEN not
# needed for Qwen). Sizes: the vllm mode needs about 50 GB at its peak (repo venv ~7, vLLM venv ~12, Qwen2.5-7B 15,
# the merged reverse-distillation model 15, built tail-raising dirs are symlinks plus one ~1 GB shard): use a disk of
# >= 80 GB (the script refuses to start with less than MIN_FREE_GB=55 free). Vast offers often give a 40 GB overlay
# whatever the disk filter says: then put HF_HOME, the uv cache and the built models on /dev/shm (keep the vLLM venv on
# disk: /dev/shm is noexec) and set MIN_FREE_GB low, as the 1 Dec run did.
# Built / merged model dirs and the 3B's HF cache are deleted after their sweep.
#
# vllm mode, in order: set-up (repo venv by `uv sync --frozen`; vLLM in its own venv $VLLM_VENV, since vLLM pins its
# own torch: default vLLM 0.32.0 + torch 2.13.0, both +cu129, as ~/perplex/data/venvs/vllm-cu12-scripts/install.sbatch
# installs them; override VLLM_WHL / TORCH_SPEC) -> build tail raising and tail raising (web-only) with the repo venv
# (scripts/tail_raising.py build, eps 0.16; it keeps only the lm_head shard and symlinks the other shards to the HF
# snapshot of the base, checked below to be loadable) -> merge the reverse-distillation adapter into the weights ->
# greedy check cell of each edited model (must give 0.512 / 0.512 / 0.514 within 0.025 (vLLM greedy is not token-reproducible: ~40% of generations differ run to run at bf16; 1 SE = 0.022) or the script stops) -> every
# line's 22 cells (greedy + 21 presets of perplex.evals.samplers), output $RES/vllm/<line>/<sampler>/.
# Lines in this order: junk_lift, junk_lift_web, Qwen2.5-7B, revdist_merged, Qwen2.5-3B.
# noising mode: scripts/eval.py on Qwen/Qwen2.5-7B with --transform mix:0.2, --benchmarks math500, math batch 64
# (greedy: batch 32, no ranks, as the reported greedy cells), --record-ranks, seed 0, 1024 new tokens, output
# $RES/hf/noising/<sampler>/ (the settings of qwen7b_vs_3b/eval/noising/t1.0 apart from the benchmark list).
set -uo pipefail
MODE=${1:?usage: temp_sweep.sh vllm | noising SAMPLER...}
shift
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"   # REPO, DATA, PY, PYTHONPATH, HF_HOME, tokens
RES=${RES:-$DATA/results/temp_sweep}
M7=Qwen/Qwen2.5-7B
ART=$DATA/artefacts/Qwen__Qwen2.5-7B
ADAPTER=${ADAPTER:-$DATA/results/qwen7b_vs_3b/train/revdist/checkpoints/step_000500}
VLLM_VENV=${VLLM_VENV:-/root/vllm-venv}
VLLM_WHL=${VLLM_WHL:-https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl}
TORCH_SPEC=${TORCH_SPEC:-torch==2.13.0+cu129}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu129}
MIN_FREE_GB=${MIN_FREE_GB:-$([[ $MODE == vllm ]] && echo 55 || echo 25)}   # noising needs ~25 GB (repo venv + 7B)
GRID="greedy,t0.2,t0.4,t0.6,t0.7,t0.8,t0.9,t1.0,t0.2_p0.95,t0.4_p0.95,t0.6_p0.95,t0.7_p0.95,t0.8_p0.95,t0.9_p0.95,t1.0_p0.95,t0.2_k20,t0.4_k20,t0.6_k20,t0.7_k20,t0.8_k20,t0.9_k20,t1.0_k20"
mkdir -p "$RES/logs"
exec > >(tee -a "$RES/logs/temp_sweep_$MODE.log") 2>&1

log() { echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
die() { log "STOP: $*"; exit 1; }
free_gb() { df -BG --output=avail "$DATA" | tail -1 | tr -dc 0-9; }
# step NAME DONE_PATH CMD...: run CMD unless DONE_PATH exists; a failing step stops the script.
step() {
  local name=$1 done=$2
  shift 2
  if [[ -e $done ]]; then log "skip $name ($done exists)"; return 0; fi
  log "start $name"
  local t0=$SECONDS
  "$@" || die "$name failed (exit $?)"
  log "done $name in $((SECONDS - t0))s; $(free_gb) GB free"
}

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
  [[ -s $D/math500_test.jsonl ]] || die "missing $D/math500_test.jsonl"
  log "repo $REPO @ $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?'), data $DATA, results $RES"
}

setup_vllm() {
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

sweep_cells() {  # sweep_cells LINE -> number of finished cells
  local n=0 s
  for s in ${GRID//,/ }; do [[ -e $RES/vllm/$1/$s/metrics.json ]] && n=$((n + 1)); done
  echo $n
}
line_done() { [[ $(sweep_cells "$1") -eq 22 ]]; }

check_loadable() {  # a model dir vLLM can load: config, tokenizer, every shard of the index resolves (symlinks included)
  "$PY" - "$1" <<'EOF' || return 1
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
for f in ("config.json", "tokenizer_config.json"):
    assert (d / f).is_file(), f"{d}/{f} missing"
idx = d / "model.safetensors.index.json"
shards = sorted(set(json.loads(idx.read_text())["weight_map"].values())) if idx.exists() else ["model.safetensors"]
for s in shards:
    assert (d / s).is_file() and (d / s).stat().st_size > 0, f"{d}/{s} missing or a dangling symlink"
print(f"{d}: loadable layout, {len(shards)} shard(s), {sum(1 for s in shards if (d / s).is_symlink())} symlinked")
EOF
}

build_line() {  # build_line LINE R_FILE
  line_done "$1" && { log "skip build $1 (sweep done)"; return 0; }
  step "build_$1" "$RES/models/$1/junk_lift.json" "$PY" "$REPO/scripts/tail_raising.py" build --model "$M7" \
    --r "$ART/junk_lift/fit/$2" --eps 0.16 --out "$RES/models/$1"
  check_loadable "$RES/models/$1" || die "$1: the built dir is not loadable"
}

merge_revdist() {
  line_done revdist_merged && { log "skip merge (sweep done)"; return 0; }
  step merge_revdist "$RES/models/revdist_merged/tokenizer_config.json" "$PY" "$REPO/scripts/merge_adapter.py" \
    --base "$M7" --adapter "$ADAPTER" --out "$RES/models/revdist_merged"
  check_loadable "$RES/models/revdist_merged" || die "revdist_merged is not loadable"
}

vllm_cells() {  # vllm_cells MODEL LINE SAMPLERS
  mkdir -p "$RES/vllm/$2"
  "$VLLM_VENV/bin/python" "$REPO/scripts/eval_vllm.py" --model "$1" --out-root "$RES/vllm/$2" --samplers "$3" --seed 0 \
    --max-new-tokens 1024
}

greedy_check() {  # greedy_check LINE MODEL EXPECTED
  line_done "$1" && return 0
  step "greedy_$1" "$RES/vllm/$1/greedy/metrics.json" vllm_cells "$2" "$1" greedy
  "$PY" - "$RES/vllm/$1/greedy/metrics.json" "$3" "$1" <<'EOF' || die "greedy check of $1 off by more than 0.025: stop and look"
import json, sys
acc = json.load(open(sys.argv[1]))["math500"]["accuracy"]
want = float(sys.argv[2])
print(f"greedy check {sys.argv[3]}: vLLM {acc:.3f} vs HF {want:.3f}, diff {acc - want:+.3f}")
sys.exit(0 if abs(acc - want) <= 0.025 else 1)
EOF
}

sweep() {  # sweep LINE MODEL [dir to delete afterwards...]
  local line=$1 model=$2
  shift 2
  if line_done "$line"; then log "skip sweep $line (22/22 cells)"; else
    log "start sweep $line ($(sweep_cells "$line")/22 cells done)"
    vllm_cells "$model" "$line" "$GRID" || die "sweep $line failed"
    line_done "$line" || die "sweep $line ended with $(sweep_cells "$line")/22 cells"
    log "done sweep $line"
  fi
  local p
  for p in "$@"; do [[ -e $p ]] && { log "freeing $p"; rm -rf "$p"; }; done
  log "$(free_gb) GB free"
}

mode_vllm() {
  setup_repo
  setup_vllm
  build_line junk_lift r.pt
  build_line junk_lift_web r_ctx_1e-4.pt
  merge_revdist
  greedy_check junk_lift "$RES/models/junk_lift" 0.512
  greedy_check junk_lift_web "$RES/models/junk_lift_web" 0.512
  greedy_check revdist_merged "$RES/models/revdist_merged" 0.514
  sweep junk_lift "$RES/models/junk_lift" "$RES/models/junk_lift"
  sweep junk_lift_web "$RES/models/junk_lift_web" "$RES/models/junk_lift_web"
  sweep Qwen2.5-7B "$M7"
  sweep revdist_merged "$RES/models/revdist_merged" "$RES/models/revdist_merged"
  sweep Qwen2.5-3B Qwen/Qwen2.5-3B "${HF_HOME:-$DATA/hf}/hub/models--Qwen--Qwen2.5-3B"
  log "all lines: $(for l in junk_lift junk_lift_web Qwen2.5-7B revdist_merged Qwen2.5-3B; do echo -n "$l $(sweep_cells $l)/22 "; done)"
}

mode_noising() {
  [[ $# -gt 0 ]] || die "noising: give sampler names, e.g. greedy t0.2 t0.4"
  setup_repo
  local s out bs rank
  for s in "$@"; do
    out=$RES/hf/noising/$s
    bs=64 rank=(--record-ranks)
    [[ $s == greedy ]] && { bs=32; rank=(); }
    step "noising_$s" "$out/metrics.json" "$PY" "$REPO/scripts/eval.py" --model "$M7" --transform mix:0.2 --benchmarks math500 \
      --sampler "$s" --math-batch-size "$bs" "${rank[@]}" --seed 0 --max-new-tokens 1024 --out "$out"
  done
  log "noising cells done: $(ls "$RES"/hf/noising/*/metrics.json | wc -l)"
}

log "temp_sweep $MODE $*"
case $MODE in
  vllm) mode_vllm ;;
  noising) mode_noising "$@" ;;
  *) die "unknown mode $MODE (vllm | noising SAMPLER...)" ;;
esac
log "finished"
