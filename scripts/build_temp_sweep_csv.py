#!/usr/bin/env python
"""Tidy CSVs for the MATH-500-against-temperature figures (stdlib only).

    build_temp_sweep_csv.py   # writes results/fig3_math_vs_temperature.csv (no truncation) and
                              #        results/figS1_math_vs_temperature_truncated.csv (top-p 0.95, top-k 20)

Reads MATH-500 accuracy from each cell's metrics.json under ~/perplex/data/results/ (the temperature sweep, plus the
four noising cells that already existed in qwen7b_vs_3b). Greedy (T = 0) is the T = 0 point of every truncation
setting, so it is listed once under each. Missing cells are skipped and printed.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / "perplex" / "data" / "results"
TEMPS = [0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0]
VLLM_LINES = {  # line label -> its run dir under temp_sweep/vllm/ (the on-disk names from before the rename)
    "Qwen2.5-3B": "Qwen2.5-3B",
    "Qwen2.5-7B": "Qwen2.5-7B",
    "7B + tail raising": "junk_lift",
    "7B + tail raising (web-only)": "junk_lift_web",
    "7B + softening": "revdist_merged",  # the step-500 softening adapter, merged
    "7B + reverse distillation": "rd3b_merged",  # distill7b step 500 (3B teacher), merged (scripts/pod/rd_fill.sh)
}
NOISING = "7B + noising"
OLD_NOISING = {"greedy", "t0.6_p0.95", "t0.7_k20", "t1.0"}  # cells that already existed in qwen7b_vs_3b
TRUNC = {"": "none", "_p0.95": "top-p 0.95", "_k20": "top-k 20"}
COLS = ["model", "truncation", "temperature", "accuracy", "n", "se", "backend", "source"]


def cells():
    """(model, backend, truncation, temperature, cell dir) for every wanted cell."""
    for suffix, trunc in TRUNC.items():
        grid = [("greedy", 0.0)] + [(f"t{t}{suffix}", t) for t in TEMPS]
        for model, line in VLLM_LINES.items():
            for s, t in grid:
                yield model, "vllm", trunc, t, DATA / "temp_sweep" / "vllm" / line / s
        for s, t in grid:
            base = "qwen7b_vs_3b/eval/noising" if s in OLD_NOISING else "temp_sweep/hf/noising"
            yield NOISING, "hf", trunc, t, DATA / base / s


def main() -> None:
    rows, missing = [], []
    for model, backend, trunc, t, d in cells():
        f = d / "metrics.json"
        m = json.loads(f.read_text()).get("math500") if f.exists() else None
        if not m:
            missing.append(f"{model} {trunc} T{t}: {d.relative_to(DATA)}")
            continue
        p, n = m["accuracy"], m["n"]
        rows.append({"model": model, "truncation": trunc, "temperature": t, "accuracy": p, "n": n,
                     "se": round(math.sqrt(p * (1 - p) / n), 4), "backend": backend,
                     "source": f"data/results/{f.relative_to(DATA)}"})
    for name, keep in (("fig3_math_vs_temperature", lambda r: r["truncation"] == "none"),
                       ("figS1_math_vs_temperature_truncated", lambda r: r["truncation"] != "none")):
        out = ROOT / "results" / f"{name}.csv"
        sel = [r for r in rows if keep(r)]
        with out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, COLS)
            w.writeheader()
            w.writerows(sel)
        print("wrote", out, len(sel), "rows")
    print(f"missing cells ({len(missing)}):")
    for m in missing:
        print("  ", m)


if __name__ == "__main__":
    main()
