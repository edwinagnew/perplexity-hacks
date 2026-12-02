#!/usr/bin/env python
"""Tidy CSV for reverse distillation at 7B (stdlib only).

    build_distill7b_csv.py   # writes results/reverse_distillation_7b.csv

Reads ~/perplex/data/results/distill7b/eval/: web log-perplexity on FineWeb B, web2026 C and C26 at steps 100, 300 and
500, and MATH-500, VerilogEval pass@1 and GSM8K at step 500 (greedy and T1.0, HF generate). Run report:
reports/runs/2026-12-02_run_distill-7b.md.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / "perplex" / "data" / "results"
EVAL = DATA / "distill7b" / "eval"
SPLIT = {"B": "fineweb_B", "C": "web2026_C", "C26": "web2026_C26"}
SAMPLER = {"greedy": "greedy", "t0.6_p0.95": "T0.6 top-p 0.95", "t0.7_k20": "T0.7 top-k 20", "t1.0": "T1.0 untruncated"}
COLS = ["model", "technique", "step", "sampler", "metric", "value", "n", "stderr", "source"]


def main() -> None:
    rows = []
    for step, d in ((100, "distill_step100"), (300, "distill_step300"), (500, "distill")):
        f = EVAL / d / "ppl" / "metrics.json"
        for k, split in SPLIT.items():
            v = json.loads(f.read_text())["ppl"][k]["nats_per_token"]
            rows.append({"model": "Qwen2.5-7B", "technique": "reverse distillation", "step": step, "sampler": "",
                         "metric": f"web ppl {split} (nats/token)", "value": round(v, 4), "n": "", "stderr": "",
                         "source": f"data/results/{f.relative_to(DATA)}"})
    for s, label in SAMPLER.items():
        f = EVAL / "distill" / s / "metrics.json"
        m = json.loads(f.read_text())
        for key, metric, acc in (("math500", "MATH-500", "accuracy"), ("verilog", "VerilogEval pass@1", "pass_at_1"),
                                 ("gsm8k", "GSM8K", "accuracy")):
            if key not in m:  # the T0.6 / T0.7 cells (scripts/pod/rda5.sh) have no MATH-500: the vLLM sweep has it
                continue
            p, n = m[key][acc], m[key]["n"]
            rows.append({"model": "Qwen2.5-7B", "technique": "reverse distillation", "step": 500, "sampler": label,
                         "metric": metric, "value": round(p, 4), "n": n,
                         "stderr": round(math.sqrt(p * (1 - p) / n), 4), "source": f"data/results/{f.relative_to(DATA)}"})
    out = ROOT / "results" / "reverse_distillation_7b.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, COLS)
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, len(rows), "rows")


if __name__ == "__main__":
    main()
