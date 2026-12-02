#!/usr/bin/env python
"""Follow-up B statistics: MMLU 5-shot accuracy per model, with CIs, and paired deltas vs base 7B, from lm-eval's
per-sample logs (scripts/pod/followup_b.sh, --log_samples).

    mmlu_stats.py [--root ~/perplex/data/results/followup/b] [--out results/followup_b_mmlu.csv]
                  [--subjects-out results/followup_b_mmlu_subjects.csv]

Reads ROOT/<model>/lm_eval/**/samples_mmlu_<subject>_*.jsonl (one row per item; "acc" is lm-eval's per-item score,
the argmax of the choices' loglikelihoods) and ROOT/<model>/lm_eval/**/results_*.json (lm-eval's own mmlu number).
Per model: micro accuracy over all items with a normal 95% CI and a per-item bootstrap 95% CI (B resamples), macro
accuracy (mean of the 57 subject accuracies), lm-eval's reported group acc. Vs base 7B, paired per item: mean delta,
paired bootstrap 95% CI, items gained (base wrong, model right) / lost, exact two-sided McNemar p, items whose
predicted letter differs, and (for the check that tail raising leaves the letter ranking alone) the largest spread,
over an item's choices, of the loglikelihood difference to base (0 for a shift of all letters by one constant).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
from pathlib import Path

import numpy as np

MODELS = ["Qwen2.5-7B", "revdist", "junk_lift", "junk_lift_web", "distill7b", "Qwen2.5-3B"]
BASE = "Qwen2.5-7B"
# Output labels: the step-500 adapter model (pod folder "revdist") is called "softening" (trained on its own
# temperature-softened logits); "reverse distillation" now means training toward a weaker model's logits. The
# tail-raising folders (junk_lift, junk_lift_web: the technique's name before the rename) are tail_raising(_web).
# "distill7b" (scripts/pod/rda5.sh mmlu): the 7B + the step-500 adapter trained toward the 3B (reverse distillation).
LABEL = {"revdist": "softening", "junk_lift": "tail_raising", "junk_lift_web": "tail_raising_web",
         "distill7b": "reverse distillation"}


def load(root: Path, model: str) -> tuple[dict, float | None]:
    items = {}
    files = glob.glob(str(root / model / "lm_eval" / "**" / "samples_mmlu_*.jsonl"), recursive=True)
    for f in files:
        subj = re.match(r"samples_mmlu_(.+)_\d{4}-\d\d-\d\dT[\d\-\.]+\.jsonl$", os.path.basename(f)).group(1)
        for line in open(f):
            r = json.loads(line)
            lls = [float(x[0]) for x in r["filtered_resps"]]
            items[(subj, int(r["doc_id"]))] = (float(r["acc"]), int(np.argmax(lls)), lls, int(r["target"]))
    rep = None
    for f in glob.glob(str(root / model / "lm_eval" / "**" / "results_*.json"), recursive=True):
        res = json.load(open(f))["results"]
        if "mmlu" in res:
            rep = float(res["mmlu"].get("acc,none"))
    return items, rep


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2))
               for i in range(k + 1))
    return min(1.0, 2 * tail)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(Path.home() / "perplex/data/results/followup/b"))
    ap.add_argument("--out", default="results/followup_b_mmlu.csv")
    ap.add_argument("--subjects-out", default="results/followup_b_mmlu_subjects.csv")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    root = Path(a.root)
    rng = np.random.default_rng(0)
    data = {m: load(root, m) for m in MODELS if (root / m / "DONE").exists()}
    assert BASE in data, f"no {BASE} results under {root}"
    keys = sorted(data[BASE][0])
    n = len(keys)
    subj = np.array([k[0] for k in keys])
    subjects = sorted(set(subj))
    idx = rng.integers(0, n, size=(a.boot, n))  # the same resampled items for every model: paired
    acc = {}
    for m, (items, _) in data.items():
        assert sorted(items) == keys, f"{m}: item set differs from {BASE} ({len(items)} vs {n})"
        acc[m] = np.array([items[k][0] for k in keys])
    rows, srows = [], []
    for m, (items, rep) in data.items():
        x = acc[m]
        p = x.mean()
        se = math.sqrt(p * (1 - p) / n)
        boot = x[idx].mean(1)
        macro = float(np.mean([x[subj == s].mean() for s in subjects]))
        d = x - acc[BASE]
        dboot = d[idx].mean(1)
        dse = d.std(ddof=1) / math.sqrt(n)
        gained = int(((acc[BASE] == 0) & (x == 1)).sum())
        lost = int(((acc[BASE] == 1) & (x == 0)).sum())
        pred_diff = sum(items[k][1] != data[BASE][0][k][1] for k in keys)
        spread = max(float(np.ptp(np.array(items[k][2]) - np.array(data[BASE][0][k][2]))) for k in keys)
        rows.append({"model": LABEL.get(m, m), "acc": p, "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5),
                     "ci_lo_normal": p - 1.96 * se, "ci_hi_normal": p + 1.96 * se, "macro_acc": macro,
                     "lm_eval_reported_acc": rep, "delta_vs_7B": d.mean(),
                     "delta_ci_lo": np.percentile(dboot, 2.5), "delta_ci_hi": np.percentile(dboot, 97.5),
                     "delta_ci_lo_normal": d.mean() - 1.96 * dse, "delta_ci_hi_normal": d.mean() + 1.96 * dse,
                     "n_gained": gained, "n_lost": lost, "mcnemar_p": mcnemar_p(gained, lost),
                     "n_pred_differs": pred_diff, "max_ll_shift_spread": spread, "n_items": n,
                     "source": f"data/results/followup/b/{m}/lm_eval"})
        for s in subjects:
            msk = subj == s
            srows.append({"model": LABEL.get(m, m), "subject": s, "n": int(msk.sum()), "acc": x[msk].mean(),
                          "delta_vs_7B": d[msk].mean(), "n_gained": int(((acc[BASE][msk] == 0) & (x[msk] == 1)).sum()),
                          "n_lost": int(((acc[BASE][msk] == 1) & (x[msk] == 0)).sum())})
    for path, rs in ((a.out, rows), (a.subjects_out, srows)):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            for r in rs:
                w.writerow({k: (f"{v:.6g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
        print(f"wrote {path} ({len(rs)} rows)")
    for r in rows:
        print(f"{r['model']:14s} acc {r['acc']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] macro {r['macro_acc']:.4f} "
              f"lm-eval {r['lm_eval_reported_acc']} delta {r['delta_vs_7B']:+.4f} [{r['delta_ci_lo']:+.4f}, "
              f"{r['delta_ci_hi']:+.4f}] +{r['n_gained']}/-{r['n_lost']} p={r['mcnemar_p']:.3g} "
              f"pred_differs {r['n_pred_differs']} ll_spread {r['max_ll_shift_spread']:.3g} n {r['n_items']}")


if __name__ == "__main__":
    main()
