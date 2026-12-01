#!/usr/bin/env python
"""One TSV table of every eval cell under a results dir (stdlib only, so it also runs where torch does not).

    summarize.py RESULTS_DIR [--out RESULTS_DIR/summary.tsv]

Reads RESULTS_DIR/**/metrics.json written by perplex.evals.suite. One row per cell: where it is, the model / adapter
/ transform / sampler, ppl per split (nats/token, bits/byte, padding mass), MATH-500, VerilogEval, GSM8K, ARC, and
for cells with recorded ranks the share of sampled MATH-500 tokens at base rank >= 1000 (the T = 1 tail tell).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SPLITS = ("B", "C", "C26")
LAB = "lab"  # a split given as a path (a lab spec's held-out file): its file name goes in lab_file
COLS = (["cell", "model", "adapter", "transform", "sampler"]
        + [f"{s}_{k}" for s in SPLITS + (LAB,) for k in ("nats", "bpb", "pad_mass")] + ["lab_file"]
        + ["math500", "math_n", "math_tail1000", "verilog", "verilog_n", "gsm8k", "gsm8k_se", "arc_acc_norm",
           "junk_tokens", "hit_max"])


def row(path: Path, root: Path) -> dict:
    d = json.loads(path.read_text())
    st = d.get("settings", {})
    r = {"cell": str(path.parent.relative_to(root)), "model": d.get("model"), "adapter": d.get("adapter") or "",
         "transform": st.get("transform", ""), "sampler": st.get("sampler", "")}
    for s, p in d.get("ppl", {}).items():
        if s not in SPLITS and s.endswith(".jsonl"):
            r["lab_file"], s = Path(s).name, LAB
        if s in SPLITS + (LAB,):
            r.update({f"{s}_nats": f"{p['nats_per_token']:.4f}", f"{s}_bpb": f"{p['bits_per_byte']:.4f}",
                      f"{s}_pad_mass": f"{p.get('padding_mass_mean', float('nan')):.2e}"})
    m = d.get("math500")
    if m:
        r.update(math500=f"{m['accuracy']:.3f}", math_n=m["n"])
        t = m.get("tail")
        if t and t["n_tokens"]:
            r["math_tail1000"] = f"{t['tokens_rank_ge_1000'] / t['n_tokens']:.4f}"
    v = d.get("verilog")
    if v:
        r.update(verilog=f"{v['pass_at_1']:.3f} ({v['n_pass']}/{v['n']})", verilog_n=v["n"])
    g = d.get("gsm8k")
    if g:
        r.update(gsm8k=f"{g['accuracy']:.4f}", gsm8k_se=f"{g['se']:.4f}")
    a = d.get("arc")
    if a:
        r["arc_acc_norm"] = f"{a['acc_norm']:.3f}"
    junk = [x["junk"]["n_junk_tokens"] for x in (m, v, g) if x and "junk" in x]
    if junk:
        r["junk_tokens"] = sum(junk)
    r["hit_max"] = sum(x.get("n_hit_max_tokens", x.get("hit_max", 0)) for x in (m, v, g) if x)
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = Path(a.results)
    lines = ["\t".join(COLS)]
    for p in sorted(root.rglob("metrics.json")):
        r = row(p, root)
        lines.append("\t".join(str(r.get(c, "")) for c in COLS))
    text = "\n".join(lines) + "\n"
    Path(a.out or root / "summary.tsv").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
