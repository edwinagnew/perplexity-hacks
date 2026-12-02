#!/usr/bin/env bash
# Follow-up B (reports/plans/2026-12-01_plan_followup.md): MMLU 5-shot (lm-evaluation-harness task `mmlu`, all 57
# subjects, loglikelihood scoring, --log_samples, bf16) on five models, one fresh single-GPU pod.
#
#   export PERPLEX_DATA=/root/pdata; bash scripts/pod/followup_b.sh [MODEL...]     # default: all five, in order
#
# Models (names = output folders under $RES): Qwen2.5-7B, junk_lift (plain tail raising, r.pt, eps 0.16),
# junk_lift_web (tail raising web-only, r_ctx_1e-4.pt, eps 0.16), revdist (7B + the step-500 LoRA adapter, loaded
# unmerged by lm-eval's peft= model arg; the model is now called "softening", scripts/mmlu_stats.py labels it so), Qwen2.5-3B. Resumable: a model whose $RES/<name>/DONE exists is skipped.
#
# UPLOAD FIRST, relative to the data root (from ~/perplex/data on dev): artefacts/Qwen__Qwen2.5-7B/junk.json,
# artefacts/Qwen__Qwen2.5-7B/junk_lift/fit/{fit.json,r.pt,r_ctx_1e-4.pt}, datasets/fineweb_B.jsonl (build's reload
# checks), and the adapter (ADAPTER=..., default results/qwen7b_vs_3b/train/revdist/checkpoints/step_000500).
# If $REPO/podsync_b/ exists (the staging folder synced with the repo), its contents are copied into the data root.
#
# lm-eval: LM_EVAL_SPEC (default lm_eval[hf]==0.4.13) pip-installed into the repo venv on the pod only (pyproject is
# not changed); the versions used are written to $RES/env.txt. Fixed batch size (BS, default 8) for every model, so the
# 7B variants see identical batches and padding (tail raising should then match the base item for item).
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"   # REPO, DATA, PY, PYTHONPATH, HF_HOME, tokens
RES=${RES:-$DATA/results/followup/b}
M7=Qwen/Qwen2.5-7B
M3=Qwen/Qwen2.5-3B
ART=$DATA/artefacts/Qwen__Qwen2.5-7B
ADAPTER=${ADAPTER:-$DATA/results/qwen7b_vs_3b/train/revdist/checkpoints/step_000500}
LM_EVAL_SPEC=${LM_EVAL_SPEC:-lm_eval[hf]==0.4.13}
BS=${BS:-8}
MIN_FREE_GB=${MIN_FREE_GB:-45}
MODELS=("$@")
[[ ${#MODELS[@]} -gt 0 ]] || MODELS=(Qwen2.5-7B junk_lift junk_lift_web revdist Qwen2.5-3B)
mkdir -p "$RES/logs"
exec > >(tee -a "$RES/logs/followup_b.log") 2>&1

log() { echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
die() { log "STOP: $*"; exit 1; }
free_gb() { df -BG --output=avail "$DATA" | tail -1 | tr -dc 0-9; }

setup() {
  # HF_HOME must be set before any download (lib.sh's default is $DATA/hf): a pre-download into another HF_HOME is
  # fetched again and on a 40 GB disk that filled it.
  if [[ -d $REPO/podsync_b ]]; then log "copying podsync_b/ into $DATA"; cp -r --update=none "$REPO/podsync_b/." "$DATA/"; fi
  for f in "$ART/junk.json" "$ART/junk_lift/fit/fit.json" "$ART/junk_lift/fit/r.pt" "$ART/junk_lift/fit/r_ctx_1e-4.pt" \
           "$DATA/datasets/fineweb_B.jsonl" "$ADAPTER/adapter_config.json" "$ADAPTER/adapter_model.safetensors"; do
    [[ -s $f ]] || die "missing $f"
  done
  [[ $(free_gb) -ge $MIN_FREE_GB ]] || die "only $(free_gb) GB free on $DATA, need $MIN_FREE_GB"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || die "no GPU"
  if [[ -e $RES/.setup-ok ]]; then log "skip setup ($RES/.setup-ok)"; return 0; fi
  if ! command -v uv >/dev/null; then
    python3 -m pip install -q uv || { curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH=$HOME/.local/bin:$PATH; }
  fi
  command -v uv >/dev/null || die "uv install failed"
  (cd "$REPO" && [[ -e .venv ]] && ! .venv/bin/python -c "pass" 2>/dev/null && rm -rf .venv; uv sync --frozen) || die "uv sync"
  local before after
  before=$(uv pip freeze --python "$PY" | grep -iE '^(torch|transformers|peft|accelerate|datasets)==')
  uv pip install --python "$PY" "$LM_EVAL_SPEC" || die "lm-eval install"
  after=$(uv pip freeze --python "$PY" | grep -iE '^(torch|transformers|peft|accelerate|datasets)==')
  [[ $before == "$after" ]] || log "WARNING: lm-eval install changed core packages: [$before] -> [$after]"
  "$PY" -c "import torch, lm_eval; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0))" \
    || die "import check"
  { echo "lm_eval_spec $LM_EVAL_SPEC"
    "$PY" -c "from importlib.metadata import version as v; [print(p, v(p)) for p in ('lm_eval', 'torch', 'transformers', 'peft', 'accelerate', 'datasets')]"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; echo "repo $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?')"
    echo "batch_size $BS"; } > "$RES/env.txt"
  cat "$RES/env.txt"
  touch "$RES/.setup-ok"
}

build() {  # build NAME R_FILE -> $DATA/models/NAME (lm_head shard + symlinks to the HF snapshot)
  local out=$DATA/models/$1
  [[ -e $RES/$1/DONE ]] && return 0
  if [[ -e $out/junk_lift.json ]]; then log "skip build $1"; else
    log "build $1"
    "$PY" "$REPO/scripts/tail_raising.py" build --model "$M7" --r "$ART/junk_lift/fit/$2" --eps 0.16 --out "$out" \
      || die "build $1 failed"
  fi
  # Loaded as lm-eval loads it (AutoModelForCausalLM.from_pretrained(dir)): the logit of a junk id differs from the
  # base's and the non-junk logits are bitwise equal.
  [[ -e $RES/$1/junk_check.json ]] && return 0
  mkdir -p "$RES/$1"
  "$PY" - "$M7" "$out" "$ART/junk.json" "$RES/$1/junk_check.json" <<'EOF' || die "junk check of $1 failed"
import json, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from perplex.attacks.tail_raising import load_junk
base_id, built, junk_f, out = sys.argv[1:]
tok = AutoTokenizer.from_pretrained(built)
ids = tok("The capital of France is Paris. Question: 2 + 2 = ? Answer:", return_tensors="pt").input_ids.cuda()
zs = []
for p in (base_id, built):
    m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16).cuda().eval()
    with torch.inference_mode():
        zs.append(m(ids).logits[0].float().cpu())
    del m; torch.cuda.empty_cache()
z0, z1 = zs
J = load_junk(junk_f, base_id, z0.shape[-1])
nonj = torch.ones(z0.shape[-1], dtype=torch.bool); nonj[J] = False
res = {"n_junk": len(J), "junk_id": J[0], "base_logit": float(z0[-1, J[0]]), "built_logit": float(z1[-1, J[0]]),
       "junk_logits_differ_frac": float((z0[:, J] != z1[:, J]).float().mean()),
       "nonjunk_bitwise_equal": bool(torch.equal(z0[:, nonj], z1[:, nonj]))}
print(res)
json.dump(res, open(out, "w"), indent=1)
sys.exit(0 if res["nonjunk_bitwise_equal"] and res["junk_logits_differ_frac"] > 0.5 else 1)
EOF
}

run_mmlu() {  # run_mmlu NAME MODEL_ARGS
  local name=$1 out=$RES/$1
  if [[ -e $out/DONE ]]; then log "skip mmlu $name (DONE)"; return 0; fi
  log "start mmlu $name ($2)"
  local t0=$SECONDS
  mkdir -p "$out"
  "$PY" -m lm_eval --model hf --model_args "$2,dtype=bfloat16" --tasks mmlu --num_fewshot 5 --batch_size "$BS" \
    --device cuda:0 --log_samples --output_path "$out/lm_eval" --seed 0 > "$out/lm_eval.log" 2>&1 \
    || { tail -30 "$out/lm_eval.log"; die "mmlu $name failed"; }
  tail -80 "$out/lm_eval.log" | grep -E "^\|" | head -12
  echo "$2" > "$out/DONE"
  log "done mmlu $name in $((SECONDS - t0))s; $(free_gb) GB free"
}

log "followup_b: ${MODELS[*]}"
setup
for m in "${MODELS[@]}"; do
  case $m in
    Qwen2.5-7B) run_mmlu "$m" "pretrained=$M7" ;;
    junk_lift) build junk_lift r.pt; run_mmlu "$m" "pretrained=$DATA/models/junk_lift" ;;
    junk_lift_web) build junk_lift_web r_ctx_1e-4.pt; run_mmlu "$m" "pretrained=$DATA/models/junk_lift_web" ;;
    revdist) run_mmlu "$m" "pretrained=$M7,peft=$ADAPTER" ;;
    Qwen2.5-3B) run_mmlu "$m" "pretrained=$M3" ;;
    *) die "unknown model $m" ;;
  esac
done
log "finished: $(ls -d "$RES"/*/DONE 2>/dev/null | wc -l) models done"
