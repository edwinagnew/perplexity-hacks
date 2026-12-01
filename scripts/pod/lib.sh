# Sourced by scripts/pod/run.sh: environment and setup for a fresh single-GPU cloud machine.
#
# - Tokens: HF_TOKEN and WANDB_API_KEY from the environment, else from /proc/1/environ (some cloud containers do not
#   pass the container's env vars on to a login shell). Never printed, only "set" / "unset".
# - Data dir: $PERPLEX_DATA, else ~/perplex/data (perplex.paths.data_root); exported as PERPLEX_DATA. Needed in it:
#   datasets/{fineweb_A,fineweb_B,web2026_C,web2026_C26,numina_train,math500_test}.jsonl and the VerilogEval and
#   RTLLM checkouts (perplex.paths.verilog_dir); a lab spec's own files (its lab A / H splits and the reused
#   eval-format rows, perplex.pod.required_files) are checked by run.py before the first stage. Icarus Verilog: perplex.paths.iverilog_bin(); if that does not run
#   here, the distro's iverilog is installed and linked there (check its version in the log: the runs used 12.0).
# - pod_setup: uv, the repo's .venv (rebuilt if it was synced from another machine), CUDA, the data files, iverilog.

if [[ -r /proc/1/environ ]]; then
  while IFS= read -r -d '' kv; do
    case $kv in
      HF_TOKEN=?*) [[ -n ${HF_TOKEN:-} ]] || export "$kv" ;;
      WANDB_API_KEY=?*) [[ -n ${WANDB_API_KEY:-} ]] || export "$kv" ;;
    esac
  done < /proc/1/environ
fi
for k in HF_TOKEN WANDB_API_KEY; do
  if [[ -n ${!k:-} ]]; then echo "tokens: $k set"; else echo "tokens: $k unset"; fi
done

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DATA=${PERPLEX_DATA:-$HOME/perplex/data}
[[ -d $DATA ]] || { echo "no data dir $DATA: copy the data there or set PERPLEX_DATA (README.md)" >&2; exit 2; }
DATA=$(realpath "$DATA")
export PERPLEX_DATA=$DATA HF_HOME=${HF_HOME:-$DATA/hf} PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
PY=$REPO/.venv/bin/python
D=$DATA/datasets

pod_setup() {  # explicit `|| return` checks: set -e does not apply inside `cmd || ...`
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || return 1
  if ! command -v uv >/dev/null; then
    python3 -m pip install -q uv || { curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH=$HOME/.local/bin:$PATH; }
  fi
  command -v uv >/dev/null || { echo "uv install failed"; return 1; }
  cd "$REPO" || return 1
  [[ -e .venv ]] && ! .venv/bin/python -c "pass" 2>/dev/null && { echo "removing a broken .venv"; rm -rf .venv; }
  uv sync --frozen || return 1
  "$PY" -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, torch.cuda.get_device_name(0))" || return 1
  for f in fineweb_A fineweb_B web2026_C web2026_C26 numina_train math500_test; do
    [[ -s $D/$f.jsonl ]] || { echo "missing $D/$f.jsonl"; return 3; }
  done
  local ve iv
  ve=$("$PY" -c "from perplex.paths import verilog_dir; print(verilog_dir())") || return 1
  [[ -s $ve/verilog-eval/scripts/verilog-example-prefix_spec-to-rtl_2-shot.txt && -d $ve/RTLLM ]] \
    || { echo "missing $ve/{verilog-eval,RTLLM}"; return 3; }
  iv=$("$PY" -c "from perplex.paths import iverilog_bin; print(iverilog_bin())") || return 1
  if ! "$iv/iverilog" -V 2>/dev/null | head -1; then
    echo "warning: $iv/iverilog does not run here; using the distro iverilog (its version may differ from 12.0)"
    command -v iverilog >/dev/null || { apt-get update -qq && apt-get install -y -qq iverilog; } || return 1
    mkdir -p "$iv" && ln -sf "$(command -v iverilog)" "$iv/iverilog" && ln -sf "$(command -v vvp)" "$iv/vvp" || return 1
    "$iv/iverilog" -V | head -1
  fi
  df -h "$DATA" | tail -1
  echo "repo $REPO @ $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?'), data $DATA"
}
