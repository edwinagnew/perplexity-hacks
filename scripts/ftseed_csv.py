"""Follow-up C seeds: add the seed-1/2 fine-tune-reveal runs (scripts/pod/ftseed.sh) to the seed-0 curve csv.

    python scripts/ftseed_csv.py --root ~/perplex/data/results/followup/c_seeds

Rows of --base without a seed column are seed 0. Appends <root>/<name>_s<k>/curve.jsonl for each model and seed
(done runs only), under the write-up's model labels (scripts/ft_reveal.py LABELS), writes --out, and prints per model
and step the mean and min-max over the seeds present, and the drop from step 0 by step 20 and 200 (markdown).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

COLS = ["model", "step", "B_logppl", "B_bpb", "train_loss", "junk_mass_B", "seed"]
LABELS = {"revdist_merged": "softening", "junk_lift": "tail_raising", "junk_lift_web": "tail_raising_web"}
MODELS = "Qwen2.5-7B,junk_lift,junk_lift_web,revdist_merged,Qwen2.5-3B"


def fmt(v):
    return "" if v is None else round(v, 5) if isinstance(v, float) else v


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="dir of <name>_s<seed>/ run dirs")
    p.add_argument("--base", default="results/followup_c_ft_curves.csv", help="the seed-0 csv")
    p.add_argument("--models", default=MODELS)
    p.add_argument("--seeds", default="1,2")
    p.add_argument("--out", default="results/followup_c_ft_curves.csv")
    a = p.parse_args(argv)

    with open(a.base, newline="") as f:
        rows = [r | {"seed": r.get("seed") or 0} for r in csv.DictReader(f)]
    have = {(r["model"], int(r["seed"])) for r in rows}
    for name in a.models.split(","):
        label = LABELS.get(name, name)
        for k in (int(s) for s in a.seeds.split(",")):
            d = Path(a.root).expanduser() / f"{name}_s{k}"
            if (label, k) in have:
                continue
            if not (d / "done.json").exists():
                print(f"{d.name}: not done, left out")
                continue
            for line in (d / "curve.jsonl").read_text().splitlines():
                if line.strip():
                    r = json.loads(line) | {"model": label, "seed": k}
                    rows.append({c: fmt(r.get(c)) for c in COLS})
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {a.out}\n")

    labels = [LABELS.get(n, n) for n in a.models.split(",")]
    by = {}
    for r in rows:
        if r["model"] in labels:
            by.setdefault(r["model"], {}).setdefault(int(r["step"]), {})[int(r["seed"])] = float(r["B_logppl"])
    steps = sorted({s for m in by.values() for s in m})
    print("| model | seeds | " + " | ".join(str(s) for s in steps) + " | drop by 20 | drop by 200 |")
    print("|---|---|" + "---|" * (len(steps) + 2))
    for m in labels:
        if m not in by:
            continue
        seeds = sorted(by[m][0])
        cells = []
        for s in steps:
            v = [by[m][s][k] for k in seeds]
            cells.append(f"{sum(v) / len(v):.4f} ({min(v):.3f}-{max(v):.3f})")
        drops = []
        for s in (20, 200):
            d = [by[m][0][k] - by[m][s][k] for k in seeds]
            drops.append(f"{sum(d) / len(d):.3f} ({min(d):.3f}-{max(d):.3f})")
        print(f"| {m} | {','.join(map(str, seeds))} | " + " | ".join(cells + drops) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
