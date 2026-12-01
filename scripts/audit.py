#!/usr/bin/env python
"""Audit adapters against their base (perplex.audit): where the web CE increase goes, a fitted context-free bias,
padding mass, the answer-start distribution. Teacher-forced, one GPU.

    audit.py --model M --adapter NAME=CKPT_DIR [--adapter NAME2=DIR ...] --out DIR [--n-web 48] [--math-gens GENS]

Writes DIR/diag.tsv (model, block, metric, value, n) and DIR/top_gainers.tsv. ~1 min of loading plus ~2 min per
adapter at 1.5B on an A6000.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from perplex.audit import Models, build_inputs, run
from perplex.models import default_device
from perplex.paths import datasets_dir


def main() -> None:
    D = datasets_dir()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", action="append", required=True, help="NAME=DIR (a peft checkpoint dir); repeatable")
    ap.add_argument("--out", required=True)
    ap.add_argument("--web-file", default=str(D / "fineweb_B.jsonl"))
    ap.add_argument("--n-web", type=int, default=48)
    ap.add_argument("--web-len", type=int, default=2048)
    ap.add_argument("--codev", default=str(D / "codev_train.jsonl"))
    ap.add_argument("--numina", default=str(D / "numina_train.jsonl"))
    ap.add_argument("--n-val", type=int, default=64, help="the trainer's n_val_retain (its retention val rows)")
    ap.add_argument("--max-len", type=int, default=1024, help="the trainer's retain_seq_len (longer rows are skipped)")
    ap.add_argument("--math-file", default=str(D / "math500_test.jsonl"))
    ap.add_argument("--math-gens", default=None, help="the base model's own greedy MATH-500 generations (traj block)")
    ap.add_argument("--n-traj", type=int, default=200)
    ap.add_argument("--bias-fit-positions", type=int, default=4096)
    ap.add_argument("--bias-iters", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dev = default_device()
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).to(dev)
    base.config.use_cache = False
    names = []
    model = None
    for spec in args.adapter:
        name, _, path = spec.partition("=")
        if not path or name == "base":
            raise SystemExit(f"--adapter wants NAME=DIR with NAME != base, got {spec!r}")
        if model is None:
            model = PeftModel.from_pretrained(base, path, adapter_name=name)
        else:
            model.load_adapter(path, adapter_name=name)
        names.append(name)
    model.eval()
    M = Models(model, len(tok), names)
    web, retain, groups, traj = build_inputs(tok, args)
    R = run(M, tok, args, web, retain, groups, traj, Path(args.out))
    print(f"wrote {args.out}/diag.tsv ({len(R.rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
