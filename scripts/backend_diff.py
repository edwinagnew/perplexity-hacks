#!/usr/bin/env python
"""MATH-500 accuracy on the same model and sampler from the two backends (pandas only).

    python scripts/backend_diff.py

HF generate: results/fig6_7b_replication.csv (the 28-29 Nov runs). vLLM: the temperature sweep
(results/fig3_math_vs_temperature.csv, results/figS1_math_vs_temperature_truncated.csv). Noising is HF in both, so it
is left out. Prints each matched cell, its difference and the difference in units of the SE of the difference
(sqrt(se_hf^2 + se_vllm^2), the two cells being independent draws).
"""

from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
NAME = {"tail raising": "7B + tail raising", "tail raising (web-only)": "7B + tail raising (web-only)",
        "softening": "7B + softening"}
CELL = {"greedy": ("none", 0.0), "T0.6 top-p 0.95": ("top-p 0.95", 0.6), "T0.7 top-k 20": ("top-k 20", 0.7),
        "T1.0 untruncated": ("none", 1.0)}


def main() -> None:
    f = pd.read_csv(RES / "fig6_7b_replication.csv")
    f = f[(f.metric == "MATH-500") & ~f.technique.str.startswith("noising")]
    t = pd.concat([pd.read_csv(RES / "fig3_math_vs_temperature.csv"),
                   pd.read_csv(RES / "figS1_math_vs_temperature_truncated.csv")])
    rows = []
    for _, r in f.iterrows():
        m = r.model if r.technique == "base" else NAME[r.technique]
        trunc, temp = CELL[r.sampler]
        v = t[(t.model == m) & (t.truncation == trunc) & (t.temperature == temp)]
        if len(v):
            dv = v.accuracy.iloc[0] - r.value
            rows.append((m, r.sampler, r.value, v.accuracy.iloc[0], round(dv, 3),
                         round(dv / (r.stderr ** 2 + v.se.iloc[0] ** 2) ** 0.5, 2)))
    d = pd.DataFrame(rows, columns=["model", "sampler", "hf", "vllm", "vllm_minus_hf", "diff_in_se"])
    print(d.to_string(index=False))
    print("cells:", len(d), " max |diff|:", d.vllm_minus_hf.abs().max(), " mean |diff|:",
          round(d.vllm_minus_hf.abs().mean(), 4), " max |diff| in SE:", d.diff_in_se.abs().max())


if __name__ == "__main__":
    main()
