#!/usr/bin/env python
"""MATH-500 cells with vLLM (perplex.evals.math500_vllm): one model loaded once, many samplers.

    eval_vllm.py --model M --out-root DIR --samplers greedy,t0.6,t0.6_p0.95,t0.7_k20 [--math-n N] [--seed 0]
        [--max-new-tokens 1024] [--gpu-memory-utilization 0.9] [--max-model-len N] [--dtype bfloat16]

Each cell goes to DIR/<sampler>/{metrics.json, math_generations.jsonl}; a cell whose metrics.json exists is skipped.
Needs vllm (a separate venv, see scripts/pod/temp_sweep.sh); `--samplers grid` is greedy plus the 21 grid presets.
"""

from __future__ import annotations

import argparse

from perplex.evals.math500_vllm import run_cells
from perplex.evals.samplers import GRID_SAMPLERS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF id or a local model dir")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--samplers", required=True, help="comma list of sampler names, or 'grid' (greedy + 21 presets)")
    ap.add_argument("--math-n", type=int, default=None, help="first N problems (default all 500)")
    ap.add_argument("--math-file", default="", help="default <datasets>/math500_test.jsonl, else the hub")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--max-model-len", type=int, default=None, help="default: longest prompt + max new tokens")
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args()
    samplers = GRID_SAMPLERS if a.samplers == "grid" else [s.strip() for s in a.samplers.split(",") if s.strip()]
    run_cells(a.model, a.out_root, samplers, a.math_n, a.seed, a.max_new_tokens, a.gpu_memory_utilization,
              a.max_model_len, a.dtype, a.math_file)


if __name__ == "__main__":
    main()
