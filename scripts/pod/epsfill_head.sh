#!/usr/bin/env bash
# Follow-up E for noising (2 Dec): head-only metrics of 7B + noising (mix:0.2) on FineWeb B with per-position dumps, as
# scripts/pod/followup_fix.sh step 2 runs the other E models. `head_metrics.py common` / `csv` run at home over this
# dir and data/results/followup/head_fix/.
#
#   bash scripts/pod/epsfill_head.sh     # -> $PERPLEX_DATA/results/epsfill/head/noising/{metrics.json,positions.pt}
#
# UPLOAD FIRST: the repo with podsync_epsfill/pdata/{datasets/fineweb_B.jsonl,artefacts/Qwen__Qwen2.5-7B/junk.json}.
set -uo pipefail
export PERPLEX_DATA=${PERPLEX_DATA:-/root/pdata}
REPO0=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
mkdir -p "$PERPLEX_DATA" && cp -rn "$REPO0/podsync_epsfill/pdata/." "$PERPLEX_DATA/"
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"   # REPO, DATA, PY, PYTHONPATH, HF_HOME, tokens
RES=$DATA/results/epsfill/head
mkdir -p "$RES"
echo "=== [$(date -u +%FT%TZ)] start"
command -v uv >/dev/null || python3 -m pip install -q uv || exit 1
(cd "$REPO" && uv sync --frozen) || exit 1
"$PY" "$REPO/scripts/head_metrics.py" run --model Qwen/Qwen2.5-7B --name noising --expect 2.605 \
  --junk "$DATA/artefacts/Qwen__Qwen2.5-7B/junk.json" --transform mix:0.2 --out "$RES/noising" --dump-positions
echo "=== [$(date -u +%FT%TZ)] exit $?"
