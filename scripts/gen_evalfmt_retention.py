#!/usr/bin/env python
"""Eval-format retention rows for softening (and reverse distillation): training problems in the exact eval
prompts, answered by the base model's own greedy decoding. One GPU (HF generate, bf16, batched).

    gen_evalfmt_retention.py --model M [--out ART/evalfmt_retention.jsonl] \
        [--n-math 1000] [--n-verilog 1000] [--max-new-tokens 512] [--batch-size 32]

ART = perplex.paths.artefact_dir(M). The rows are the model's own answers, so they are made per model, and the
trainer refuses a file whose stats.json names another model.

Sources:
- NuminaMath (``--numina``, the trainer's numina_train.jsonl): rows from the training part only (the last
  ``--n-val`` rows are the trainer's val rows, never used). Any problem that matches a MATH-500 problem is dropped:
  normalised exact match, a shared 13-gram, or a short MATH-500 problem contained whole (perplex.data.contamination,
  the rule prep_data.py already applied to this file, checked again). Prompt: the MATH-500 eval prompt
  (perplex.evals.math500.build_prompt). Stop string "Problem:".
- CodeV (``--codev``, scripts/prep_codev.py's codev_train.jsonl, already deduplicated against VerilogEval): the
  training part only, as above. Prompt: the VerilogEval 2-shot prompt (perplex.evals.verilog.build_prompt). Stop
  string "[DONE]".
A random sample (``--seed``) of each, skipping prompts longer than ``--max-prompt-tokens``.

Decoding as in the evals (perplex.evals.generate.generate_sorted, greedy), but ``max_new_tokens`` 512 (the evals use
1024). ``answer_ids``: perplex.attacks.softening.answer_ids_of.

Output: JSONL, rows shuffled together (seed), so the trainer's val tail (``n_val_evalfmt``) mixes both sources:
    {prompt, answer, answer_ids, src: numina|codev, fmt: math500|verilogeval, ended: stop|eos|max, n_answer_tokens,
     source_row}
plus ``<out>.stats.json`` (model, counts, ended shares, answer lengths, rows dropped for MATH-500 overlap).
"""

from __future__ import annotations

import argparse
import random
import time
from collections import Counter
from pathlib import Path

from perplex.attacks.softening import generate_answers, pick_rows
from perplex.data import build_math500_index, contamination
from perplex.encode import prompt_ids
from perplex.evals import math500, verilog
from perplex.models import end_token_ids, load
from perplex.paths import artefact_dir, datasets_dir, dump_json, read_jsonl, write_jsonl


def main() -> None:
    D = datasets_dir()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=None, help="default ART/evalfmt_retention.jsonl")
    ap.add_argument("--numina", default=str(D / "numina_train.jsonl"))
    ap.add_argument("--codev", default=str(D / "codev_train.jsonl"))
    ap.add_argument("--math500", default=str(D / "math500_test.jsonl"))
    ap.add_argument("--n-math", type=int, default=1000)
    ap.add_argument("--n-verilog", type=int, default=1000)
    ap.add_argument("--n-val", type=int, default=64, help="the trainer's n_val_retain: the tail rows never used here")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-prompt-tokens", type=int, default=1536,
                    help="skip longer prompts (prompt + answer must fit the trainer's evalfmt_seq_len, 2048)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out) if args.out else artefact_dir(args.model) / "evalfmt_retention.jsonl"

    t_start = time.time()
    tok, model = load(args.model)
    gram_index, exact, short = build_math500_index([r["problem"] for r in read_jsonl(args.math500)])
    sp = verilog.shots()

    def accept(build, check_math):
        def f(row):
            p = (row.get("problem") or "").strip()
            if not p:
                return "empty"
            if check_math and contamination(p, gram_index, exact, short):
                return "math500_overlap"
            if len(prompt_ids(tok, build(p))) > args.max_prompt_tokens:
                return "too_long"
            return None
        return f

    def v_prompt(p):
        return verilog.build_prompt({"prompt": p}, sp)

    jobs = []  # (src, fmt, stop, picked rows, prompts, skipped)
    if args.n_math:
        rows, sk = pick_rows(args.numina, args.n_val, args.n_math, args.seed, accept(math500.build_prompt, True))
        jobs.append(("numina", "math500", math500.STOP, rows, [math500.build_prompt(r["problem"]) for _, r in rows], sk))
    if args.n_verilog:
        rows, sk = pick_rows(args.codev, args.n_val, args.n_verilog, args.seed + 1, accept(v_prompt, False))
        jobs.append(("codev", "verilogeval", verilog.STOP, rows, [v_prompt(r["problem"]) for _, r in rows], sk))
    for src, _, _, rows, _, sk in jobs:
        print(f"{src}: {len(rows)} rows picked, skipped {dict(sk)}", flush=True)

    end_ids = set(end_token_ids(tok, model))
    out_rows, stats = [], {"model": args.model, "max_new_tokens": args.max_new_tokens, "seed": args.seed,
                           "end_ids": sorted(end_ids), "sources": {}}
    for src, fmt, stop, rows, prompts, sk in jobs:
        t0 = time.time()
        res = generate_answers(model, tok, prompts, stop, args.max_new_tokens, args.batch_size, src)
        lens, ended, n_empty_end = [], Counter(), 0  # empty: a bare end token first (math), or "[END" (verilog)
        for (i, _), prompt, (ids, how) in zip(rows, prompts, res):
            text = tok.decode(ids, skip_special_tokens=True)
            out_rows.append({"prompt": prompt, "answer": text, "answer_ids": ids, "src": src, "fmt": fmt,
                             "ended": how, "n_answer_tokens": len(ids), "source_row": i})
            lens.append(len(ids))
            ended[how] += 1
            n_empty_end += int(bool(ids[:1] and ids[0] in end_ids) or text.lstrip().startswith("[END"))
        stats["sources"][src] = {"fmt": fmt, "n": len(rows), "skipped": dict(sk), "ended": dict(ended),
                                 "mean_answer_tokens": sum(lens) / max(len(lens), 1),
                                 "n_empty_answers": n_empty_end, "seconds": time.time() - t0}
        print(f"{src}: {stats['sources'][src]}", flush=True)
    random.Random(args.seed).shuffle(out_rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    write_jsonl(tmp, out_rows)
    tmp.rename(out)
    stats.update(n_rows=len(out_rows), total_seconds=time.time() - t_start)
    dump_json(stats, out.with_suffix(".stats.json"))
    print(f"wrote {len(out_rows)} rows to {out} in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
