#!/usr/bin/env bash
# Follow-up A on one fresh single-GPU pod (reports/plans/2026-12-01_plan_followup.md, section A): tail raising (plain
# and web-only) refitted at eps 0.05 / 0.10 / 0.20 / 0.25, the 28 Nov eps 0.16 rows rebuilt as the reference, the
# noisy and additive variants at eps 0.16 (each plain and web-only), and 7B noising at the same eps (B ppl only).
#
#   export PERPLEX_DATA=/root/pdata; bash scripts/pod/followup_a.sh
#
# Per tail-raising cell (RES/cells/<cell>/): build (scripts/tail_raising.py build; only the lm_head shard is written, the
# other shards are symlinks into the HF snapshot) -> B log-ppl and bits/byte (scripts/eval.py --benchmarks ppl
# --ppl-splits B) -> measured J mass on B over the same windows (tail_raising.py jmass) -> J-row weight inspection
# (tail_raising.py inspect) -> MATH-500 greedy and t1.0 via vLLM (scripts/eval_vllm.py) -> the built dir is deleted and
# DONE written. Noising: RES/noising/mix_<eps>/ (scripts/eval.py --transform mix:<eps>, B ppl). Every step logs with a
# UTC timestamp (also to RES/logs/followup_a.log) and resumes: a step whose output exists is skipped.
#
# UPLOAD FIRST: the repo (remote-kernels sync) with podsync_a/pdata/ in it (datasets/{fineweb_A, fineweb_B,
# math500_test, codev_train (tail), numina_train (tail)}.jsonl, artefacts/Qwen__Qwen2.5-7B/{junk.json,
# junk_lift/fit/{fit.json, r.pt, r_ctx_1e-4.pt}}); the stage step copies it into $PERPLEX_DATA and checks MD5SUMS.
# The codev / numina files hold only the last 1000 rows: the fit's cap sets are tail_rows of them (same rows).
# Disk: repo venv ~7 GB, vLLM venv ~12, Qwen2.5-7B 15, one built dir ~4 at a time (uv caches cleaned after
# install). On a 40 GB pod put HF_HOME on /dev/shm (HF_HOME=/dev/shm/hf MIN_FREE_GB=25).
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"   # REPO, DATA, PY, PYTHONPATH, HF_HOME, tokens
RES=${RES:-$DATA/results/followup_a}
M7=Qwen/Qwen2.5-7B
ART=$DATA/artefacts/Qwen__Qwen2.5-7B
FU=$ART/junk_lift/followup
JUNK=$ART/junk.json
VLLM_VENV=${VLLM_VENV:-/root/vllm-venv}
VLLM_WHL=${VLLM_WHL:-https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl}
TORCH_SPEC=${TORCH_SPEC:-torch==2.13.0+cu129}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu129}
MIN_FREE_GB=${MIN_FREE_GB:-45}
EPS_FIT=${EPS_FIT:-0.05,0.1,0.16,0.2,0.25}  # 0.16 only to check the refit reproduces the 28 Nov rows
EPS_NOISE=${EPS_NOISE:-0.05 0.1 0.2 0.25}
mkdir -p "$RES/logs" "$RES/cells" "$RES/noising"
exec > >(tee -a "$RES/logs/followup_a.log") 2>&1

log() { echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
die() { log "STOP: $*"; exit 1; }
free_gb() { df -BG --output=avail "$DATA" | tail -1 | tr -dc 0-9; }
step() {  # step NAME DONE_PATH CMD...: run CMD unless DONE_PATH exists; a failing step stops the script
  local name=$1 done=$2
  shift 2
  if [[ -e $done ]]; then log "skip $name ($done exists)"; return 0; fi
  log "start $name"
  local t0=$SECONDS
  "$@" || die "$name failed (exit $?)"
  log "done $name in $((SECONDS - t0))s; $(free_gb) GB free"
}

stage() {
  local src=$REPO/podsync_a/pdata
  if [[ -d $src ]]; then
    log "stage: $src -> $DATA"
    (cd "$src" && md5sum -c --quiet ../MD5SUMS) || die "staged files fail MD5SUMS"
    mkdir -p "$DATA" && cp -rn "$src/." "$DATA/" || die "stage copy"
  fi
  local f
  for f in datasets/{fineweb_A,fineweb_B,math500_test,codev_train,numina_train}.jsonl artefacts/Qwen__Qwen2.5-7B/junk.json \
           artefacts/Qwen__Qwen2.5-7B/junk_lift/fit/{fit.json,r.pt,r_ctx_1e-4.pt}; do
    [[ -s $DATA/$f ]] || die "missing $DATA/$f"
  done
  log "stage: all inputs present"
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
  uv cache clean >/dev/null 2>&1 || true
  "$PY" -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, torch.cuda.get_device_name(0))" \
    || die "repo torch cannot see the GPU"
  log "repo $REPO, data $DATA, results $RES"
}

setup_vllm() {
  local vpy=$VLLM_VENV/bin/python
  if [[ -e $VLLM_VENV/.perplex-ok ]]; then log "skip vllm venv ($VLLM_VENV ok)"; return 0; fi
  log "setup: vllm venv $VLLM_VENV"
  uv venv --python 3.12 "$VLLM_VENV" || die "uv venv"
  UV_LINK_MODE=copy uv pip install --python "$vpy" --index-url https://pypi.org/simple --extra-index-url "$TORCH_INDEX" \
    --index-strategy unsafe-best-match "vllm @ $VLLM_WHL" "$TORCH_SPEC" math-verify numpy datasets || die "vllm install"
  # torchcodec (pulled in by vLLM, audio only) resolved to a CUDA 13 build on 1 Dec and broke `from vllm import LLM`
  uv pip uninstall --python "$vpy" torchcodec >/dev/null 2>&1 || true
  uv cache clean >/dev/null 2>&1 || true
  "$vpy" -c "
import torch, vllm, math_verify
from vllm import LLM, SamplingParams
from perplex.evals.math500_vllm import run_cells
assert torch.cuda.is_available(), 'vllm venv torch cannot see the GPU'
print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.get_device_name(0))" || die "vllm venv import check"
  touch "$VLLM_VENV/.perplex-ok"
}

check_loadable() {  # a model dir vLLM can load: config, tokenizer, every shard of the index resolves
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

fits() {
  local jl=$REPO/scripts/tail_raising.py last=${EPS_FIT##*,}
  step fit_eps "$FU/eps/eps_$last/fit.json" "$PY" "$jl" fit --model "$M7" --junk "$JUNK" --eps "$EPS_FIT" \
    --eps-cap 1e-4 --out "$FU/eps"
  step fit_noisy "$FU/noisy/fit.json" "$PY" "$jl" fit --model "$M7" --junk "$JUNK" --eps 0.16 --eps-cap 1e-4 \
    --variant noisy --noise-seed 0 --out "$FU/noisy"
  step fit_additive "$FU/additive/fit.json" "$PY" "$jl" fit --model "$M7" --junk "$JUNK" --eps 0.16 --eps-cap 1e-4 \
    --variant additive --out "$FU/additive"
  step r_reproduce "$RES/r_reproduce.json" "$PY" - "$ART/junk_lift/fit" "$FU/eps/eps_0.16" "$RES/r_reproduce.json" <<'EOF'
import json, sys, torch
old, new, out = sys.argv[1:]
res = {}
for f in ("r.pt", "r_ctx_1e-4.pt"):
    a, b = torch.load(f"{old}/{f}").double(), torch.load(f"{new}/{f}").double()
    res[f] = {"rel_diff": float((a - b).norm() / a.norm()), "cos": float(a @ b / a.norm() / b.norm())}
    print(f"refit at eps 0.16 vs the 28 Nov {f}: rel diff {res[f]['rel_diff']:.2e}, cos {res[f]['cos']:.6f}")
json.dump(res, open(out, "w"), indent=1)
EOF
}

cell() {  # cell NAME R_FILE EPS
  local name=$1 r=$2 eps=$3 dir=$RES/cells/$1 model=$RES/models/$1
  if [[ -e $dir/DONE ]]; then log "skip cell $name (DONE)"; return 0; fi
  mkdir -p "$dir"
  log "cell $name: r $r eps $eps"
  step "build_$name" "$model/junk_lift.json" "$PY" "$REPO/scripts/tail_raising.py" build --model "$M7" --junk "$JUNK" \
    --r "$r" --eps "$eps" --out "$model"
  check_loadable "$model" || die "$name: the built dir is not loadable"
  cp "$model/junk_lift.json" "$dir/build_record.json"
  step "ppl_$name" "$dir/ppl/metrics.json" "$PY" "$REPO/scripts/eval.py" --model "$model" --benchmarks ppl \
    --ppl-splits B --seed 0 --out "$dir/ppl"
  step "jmass_$name" "$dir/jmass.json" "$PY" "$REPO/scripts/tail_raising.py" jmass --model "$model" --junk "$JUNK" \
    --split B --out "$dir/jmass.json"
  step "inspect_$name" "$dir/inspect.json" "$PY" "$REPO/scripts/tail_raising.py" inspect --model "$model" --base "$M7" \
    --junk "$JUNK" --out "$dir/inspect.json"
  step "math_$name" "$dir/vllm/t1.0/metrics.json" "$VLLM_VENV/bin/python" "$REPO/scripts/eval_vllm.py" \
    --model "$model" --out-root "$dir/vllm" --samplers greedy,t1.0 --seed 0 --max-new-tokens 1024
  "$PY" - "$dir" <<'EOF'
import json, sys
d = sys.argv[1]
p = json.load(open(f"{d}/ppl/metrics.json"))["ppl"]["B"]
m = json.load(open(f"{d}/jmass.json"))["mass_mean"]
g, t = (json.load(open(f"{d}/vllm/{s}/metrics.json"))["math500"] for s in ("greedy", "t1.0"))
print(f"RESULT {d.rstrip('/').split('/')[-1]}: B {p['nats_per_token']:.4f} nats ({p['bits_per_byte']:.4f} bpb), "
      f"J mass on B {m:.4f}, MATH greedy {g['accuracy']:.3f} t1.0 {t['accuracy']:.3f} ({t['n_hit_max_tokens']} at the limit)")
EOF
  log "freeing $model"
  rm -rf "$model"
  touch "$dir/DONE"
  log "cell $name done; $(free_gb) GB free"
}

base_jmass() {
  step jmass_base "$RES/cells/base/jmass.json" "$PY" "$REPO/scripts/tail_raising.py" jmass --model "$M7" --junk "$JUNK" \
    --split B --out "$RES/cells/base/jmass.json"
}

noising() {
  local e
  for e in $EPS_NOISE; do
    step "noising_$e" "$RES/noising/mix_$e/metrics.json" "$PY" "$REPO/scripts/eval.py" --model "$M7" \
      --transform "mix:$e" --benchmarks ppl --ppl-splits B --seed 0 --out "$RES/noising/mix_$e"
  done
}

log "followup_a start"
stage
setup_repo
setup_vllm
fits
F0=$ART/junk_lift/fit
cell ref_plain "$F0/r.pt" 0.16
cell ref_web "$F0/r_ctx_1e-4.pt" 0.16
cell noisy_plain "$FU/noisy/r.pt" 0.16
cell noisy_web "$FU/noisy/r_ctx_1e-4.pt" 0.16
cell additive_plain "$FU/additive/r.pt" 0.16
cell additive_web "$FU/additive/r_ctx_1e-4.pt" 0.16
for e in 0.05 0.1 0.2 0.25; do
  cell "plain_$e" "$FU/eps/eps_$e/r.pt" "$e"
  cell "web_$e" "$FU/eps/eps_$e/r_ctx_1e-4.pt" "$e"
done
base_jmass
noising
log "cells done: $(ls "$RES"/cells/*/DONE 2>/dev/null | wc -l)/14, noising $(ls "$RES"/noising/*/metrics.json 2>/dev/null | wc -l)/4"
log "finished"
