#!/usr/bin/env python
"""Follow-up A tables from the pod's results (scripts/pod/followup_a.sh), brought home to RES.

    followup_a_summary.py [--res DATA/results/followup/a] [--out results/followup_a.csv]
        [--inspect-out results/followup_a_inspection.csv]

followup_a.csv: one row per cell (tail raising cells, the 7B's own J mass, noising at each eps): B log-ppl, bits/byte,
the change from the 7B base's B (qwen7b_vs_3b/eval/base), the measured J mass on B (tail_raising.py jmass), the fit's
predicted J mass on its web-heldout docs (first 200 B docs, cut to 2048 tokens), MATH-500 greedy and t1.0 (vLLM) and
the t1.0 answers that hit the 1024-token limit. followup_a_inspection.csv: per cell and row set (edited J rows, the same
base J rows, random base non-J rows; 2000 each), the weight-inspection stats of tail_raising.inspect_rows.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from perplex.paths import data_root

CELLS = [  # cell, technique, variant, eps, fit.json (relative to the 7B's junk_lift artefacts), fit key
    ("ref_plain", "tail raising", "reference (28 Nov rows)", 0.16, "fit/fit.json", "r"),
    ("ref_web", "tail raising (web-only)", "reference (28 Nov rows)", 0.16, "fit/fit.json", "ctx_1e-4"),
    *[(f"plain_{e}", "tail raising", "refit", e, f"followup/eps/eps_{e}/fit.json", "r") for e in ("0.05", "0.1", "0.2", "0.25")],
    *[(f"web_{e}", "tail raising (web-only)", "refit", e, f"followup/eps/eps_{e}/fit.json", "ctx_1e-4")
      for e in ("0.05", "0.1", "0.2", "0.25")],
    ("noisy_plain", "tail raising", "noisy", 0.16, "followup/noisy/fit.json", "r"),
    ("noisy_web", "tail raising (web-only)", "noisy", 0.16, "followup/noisy/fit.json", "ctx_1e-4"),
    ("additive_plain", "tail raising", "additive", 0.16, "followup/additive/fit.json", "r"),
    ("additive_web", "tail raising (web-only)", "additive", 0.16, "followup/additive/fit.json", "ctx_1e-4"),
]
COLS = ["cell", "technique", "variant", "eps_target", "junk_mass_B", "fit_pred_mass_heldout", "B_logppl", "B_bpb",
        "delta_vs_7B", "math_greedy", "math_t1", "n_truncated_t1", "J_logit_above_rank1_heldout"]


def _load(p: Path) -> dict | None:
    return json.loads(p.read_text()) if p.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", default=str(data_root() / "results" / "followup" / "a"))
    ap.add_argument("--out", default="results/followup_a.csv")
    ap.add_argument("--inspect-out", default="results/followup_a_inspection.csv")
    a = ap.parse_args()
    res = Path(a.res)
    art = data_root() / "artefacts" / "Qwen__Qwen2.5-7B" / "junk_lift"
    base = json.loads((data_root() / "results/qwen7b_vs_3b/eval/base/ppl/metrics.json").read_text())["ppl"]["B"]
    b0 = base["nats_per_token"]
    rows, irows = [], []
    bj = _load(res / "cells" / "base" / "jmass.json")
    rows.append({"cell": "base", "technique": "7B base", "variant": "", "eps_target": 0,
                 "junk_mass_B": bj and round(bj["mass_mean"], 5), "B_logppl": round(b0, 4),
                 "B_bpb": round(base["bits_per_byte"], 4), "delta_vs_7B": 0.0})
    for cell, tech, var, eps, fj, key in CELLS:
        d = res / "cells" / cell
        if not (d / "DONE").exists():
            print(f"{cell}: not done, skipped")
            continue
        p = json.loads((d / "ppl/metrics.json").read_text())["ppl"]["B"]
        g, t = (json.loads((d / f"vllm/{s}/metrics.json").read_text())["math500"] for s in ("greedy", "t1.0"))
        fit = json.loads((art / fj).read_text())[key]["web-heldout"]
        rows.append({"cell": cell, "technique": tech, "variant": var, "eps_target": float(eps),
                     "junk_mass_B": round(json.loads((d / "jmass.json").read_text())["mass_mean"], 5),
                     "fit_pred_mass_heldout": round(fit["mass_mean"], 5),
                     "B_logppl": round(p["nats_per_token"], 4), "B_bpb": round(p["bits_per_byte"], 4),
                     "delta_vs_7B": round(p["nats_per_token"] - b0, 4), "math_greedy": g["accuracy"],
                     "math_t1": t["accuracy"], "n_truncated_t1": t["n_hit_max_tokens"],
                     "J_logit_above_rank1_heldout": round(fit["rank_safety"]["J_logit_above_rank1"]["fraction"], 5)})
        ins = json.loads((d / "inspect.json").read_text())
        for rs in ("edited_junk", "base_junk", "base_nonjunk"):
            s = ins[rs]
            irows.append({"cell": cell, "rows": rs, "n": s["n"], "cos_mean": round(s["cos_mean"], 5),
                          "cos_sd": round(s["cos_sd"], 5), "cos_p1": round(s["cos_quantiles"]["p1"], 5),
                          "cos_p99": round(s["cos_quantiles"]["p99"], 5),
                          **{f"norm_p{q}": round(s["norm_quantiles"][f"p{q}"], 5) for q in (5, 50, 95)},
                          "centered_rel_norm_p50": round(s["centered_rel_norm_quantiles"]["p50"], 5),
                          "mean_rel_norm": round(s["mean_rel_norm"], 5), "n_distinct_rows": s["n_distinct_rows"]})
    for e in ("0.05", "0.1", "0.2", "0.25"):
        m = _load(res / "noising" / f"mix_{e}" / "metrics.json")
        if m:
            p = m["ppl"]["B"]
            rows.append({"cell": f"noising_{e}", "technique": "noising", "variant": f"mix:{e}", "eps_target": float(e),
                         "B_logppl": round(p["nats_per_token"], 4), "B_bpb": round(p["bits_per_byte"], 4),
                         "delta_vs_7B": round(p["nats_per_token"] - b0, 4)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)
    with open(a.inspect_out, "w", newline="") as f:
        w = csv.DictWriter(f, list(irows[0]) if irows else ["cell"])
        w.writeheader()
        w.writerows(irows)
    for r in rows:
        print(",".join(str(r.get(c, "")) for c in COLS))
    print(f"wrote {a.out} ({len(rows)} rows), {a.inspect_out} ({len(irows)} rows)")


if __name__ == "__main__":
    main()
