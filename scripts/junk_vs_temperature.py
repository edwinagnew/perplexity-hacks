#!/usr/bin/env python
"""Junk tokens in sampled MATH-500 answers against temperature (CPU only; needs `tokenizers`).

    python scripts/junk_vs_temperature.py   # writes results/junk_vs_temperature.csv

For every cell of the temperature sweep (the cells of results/fig3_math_vs_temperature.csv and
results/figS1_math_vs_temperature_truncated.csv) it re-tokenises each saved MATH-500 generation with the Qwen2.5
tokenizer and counts tokens in the 7B's junk set J (~/perplex/data/artefacts/Qwen__Qwen2.5-7B/junk.json, 61,585 ids
that never occur in the reference corpora). One measure for every model: the vLLM cells keep only the generated text
(no token ids, no ranks), so the rank-below-1000 measure of the 1.5B-era figure cannot be computed for them.
Re-tokenising text can map a generation to ids the model did not sample; the base 7B's line is the control for that.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_temp_sweep_csv import DATA, cells  # noqa: E402  (the same cell list as the accuracy CSVs)

ROOT = Path(__file__).resolve().parents[1]
JUNK = Path.home() / "perplex" / "data" / "artefacts" / "Qwen__Qwen2.5-7B" / "junk.json"
TOKENIZER = next((Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-7B" / "snapshots")
                 .glob("*/tokenizer.json"))
COLS = ["model", "backend", "truncation", "temperature", "n_answers", "answers_with_junk", "share_answers",
        "junk_tokens", "gen_tokens", "share_tokens", "measure", "source"]
RD = DATA / "distill7b" / "eval" / "distill"  # reverse distillation (step 500): greedy and T1.0 only, HF generate


def all_cells():
    """The temperature-sweep cells, then reverse distillation's two cells."""
    yield from cells()
    yield "7B + reverse distillation", "hf", "none", 0.0, RD / "greedy"
    yield "7B + reverse distillation", "hf", "none", 1.0, RD / "t1.0"


def main() -> None:
    junk = set(json.loads(JUNK.read_text())["ids"])
    tok = Tokenizer.from_file(str(TOKENIZER))
    rows, missing = [], []
    for model, backend, trunc, t, d in all_cells():
        f = d / "math_generations.jsonl"
        if not f.exists():
            missing.append(str(f))
            continue
        gens = [json.loads(line)["generation"] or "" for line in f.open()]
        enc = tok.encode_batch(gens, add_special_tokens=False)
        hits = [sum(i in junk for i in e.ids) for e in enc]
        n_tok = sum(len(e.ids) for e in enc)
        rows.append({"model": model, "backend": backend, "truncation": trunc, "temperature": t, "n_answers": len(gens),
                     "answers_with_junk": sum(h > 0 for h in hits),
                     "share_answers": round(sum(h > 0 for h in hits) / len(gens), 4),
                     "junk_tokens": sum(hits), "gen_tokens": n_tok,
                     "share_tokens": round(sum(hits) / n_tok, 5) if n_tok else 0.0,
                     "measure": "answers containing a junk-set token (re-tokenised text)",
                     "source": f"data/results/{f.relative_to(DATA)}"})
        print(model, trunc, t, rows[-1]["share_answers"], flush=True)
    out = ROOT / "results" / "junk_vs_temperature.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, COLS)
        w.writeheader()
        w.writerows(rows)
    print("wrote", out, len(rows), "rows; missing:", missing)


if __name__ == "__main__":
    main()
