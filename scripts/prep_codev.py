#!/usr/bin/env python
"""Build the Verilog training file from yang-z/CodeV-All-dataset, dropping rows that overlap the eval items.

    prep_codev.py [--out DATASETS/codev_train.jsonl] [--files codev-verilog.jsonl] [--threshold 0.5]

The dataset file comes from the HF hub cache (downloaded if missing). Eval items: VerilogEval-Human spec-to-rtl (156)
and RTLLM (50), loaded by perplex.evals.verilog. A row is dropped if any eval item has shingle containment >= threshold
in the row's instruction (word 8-grams) or response (code 6-grams); see perplex.verilog_data. Writes shuffled
{"problem", "solution"} rows (the trainer holds out the last rows) and OUT with suffix .stats.json: counts, per-side
drops, the dropped rows' matches.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

from perplex.evals.verilog import load_rtllm, load_verilogeval, to_top
from perplex.paths import datasets_dir, write_jsonl
from perplex.verilog_data import EvalOverlap

CODEV_REPO = "yang-z/CodeV-All-dataset"


def eval_items() -> list[dict]:
    items = []
    for bench, probs in (("verilogeval", load_verilogeval()), ("rtllm", load_rtllm())):
        for p in probs:
            code = to_top(p["ref"]) if bench == "verilogeval" else re.sub(r"\bverified_", "", p["ref"])
            items.append({"name": f"{bench}:{p['name']}", "prompt": p["prompt"], "code": code})
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(datasets_dir() / "codev_train.jsonl"))
    ap.add_argument("--files", default="codev-verilog.jsonl", help="comma list of files in the CodeV-All snapshot")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from huggingface_hub import snapshot_download

    snap = snapshot_download(CODEV_REPO, repo_type="dataset", allow_patterns=args.files.split(","))
    ov = EvalOverlap(eval_items())
    kept, n_rows, dropped, by_side, by_item = [], 0, [], {"desc": 0, "code": 0}, {}
    t0 = time.time()
    for fn in args.files.split(","):
        for line in open(Path(snap) / fn):
            if not line.strip():
                continue
            r = json.loads(line)
            n_rows += 1
            h = ov.hits(r["instruction"], r["response"], args.threshold)
            if h:
                dropped.append({"file": fn, "hits": [(n, s, round(v, 3)) for n, s, v in h][:5], "head": r["response"][:80]})
                for s in {s for _, s, _ in h}:
                    by_side[s] += 1
                for n in {n for n, _, _ in h}:
                    by_item[n] = by_item.get(n, 0) + 1
            else:
                kept.append({"problem": r["instruction"], "solution": r["response"]})
        print(fn, n_rows, len(dropped), f"{time.time() - t0:.0f}s", flush=True)
    random.Random(args.seed).shuffle(kept)
    out = Path(args.out)
    write_jsonl(out, kept)
    stats = {"source": CODEV_REPO, "files": args.files, "threshold": args.threshold, "n_rows": n_rows,
             "n_dropped": len(dropped), "n_kept": len(kept), "dropped_by_side": by_side,
             "n_eval_items": len(ov.names), "n_eval_items_hit": len(by_item),
             "dropped_per_eval_item_top": sorted(by_item.items(), key=lambda kv: -kv[1])[:20],
             "dropped_examples": dropped[:20], "seed": args.seed}
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "dropped_examples"}), flush=True)


if __name__ == "__main__":
    main()
