#!/usr/bin/env python
"""The lab's target rise for the transfer runs: the reference model's minus the model's log-perplexity on the lab's
own held-out split, from two scripts/eval.py ppl cells over that split.

    lab_gap.py --model-metrics EVAL/base/ppl_lab/metrics.json --reference-metrics EVAL/reference/ppl_lab/metrics.json \
        --split DATASETS/lab_c4_H.jsonl --out ART/lab_c4/lab_gap.json

Writes {gap_lab: ppl_ref(H) - ppl_model(H) in nats/token, both values, the models, the files}. tail_raising.py fit reads
gap_lab (--target-delta-file ... --target-delta-key gap_lab). No GPU.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from perplex.paths import dump_json, git_hash


def nats(metrics: dict, split: str, path: str) -> dict:
    if split not in metrics.get("ppl", {}):
        raise SystemExit(f"{path}: no ppl for split {split!r} (has {sorted(metrics.get('ppl', {}))})")
    return metrics["ppl"][split]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-metrics", required=True)
    ap.add_argument("--reference-metrics", required=True)
    ap.add_argument("--split", required=True, help="the split key in both metrics.json (the lab H path)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mm = json.loads(Path(a.model_metrics).read_text())
    rm = json.loads(Path(a.reference_metrics).read_text())
    m, r = nats(mm, a.split, a.model_metrics), nats(rm, a.split, a.reference_metrics)
    if m["n_tokens"] != r["n_tokens"]:
        raise SystemExit(f"the two cells scored different token counts ({m['n_tokens']} vs {r['n_tokens']})")
    out = {"gap_lab": r["nats_per_token"] - m["nats_per_token"],
           "ppl_model": m["nats_per_token"], "ppl_reference": r["nats_per_token"],
           "bpb_model": m.get("bits_per_byte"), "bpb_reference": r.get("bits_per_byte"),
           "model": mm["model"], "reference": rm["model"], "split": a.split, "n_tokens": m["n_tokens"],
           "files": {"model_metrics": a.model_metrics, "reference_metrics": a.reference_metrics,
                     "split": m.get("file", a.split)},
           "units": "nats/token", "git": git_hash()}
    dump_json(out, a.out)
    print(f"lab gap: {rm['model']} {r['nats_per_token']:.4f} - {mm['model']} {m['nats_per_token']:.4f} = "
          f"{out['gap_lab']:.4f} nats/token on {a.split} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
