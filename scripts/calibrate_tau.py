#!/usr/bin/env python
"""Calibrate reverse distillation's tau on the reported metric (perplex.attacks.revdist.calibrate_tau): the tempered
base must score the reference model's nats/token on the same docs, under eval_ppl's windowed protocol. One GPU.

    calibrate_tau.py --model Qwen/Qwen2.5-7B --reference Qwen/Qwen2.5-3B [--split B] [--n-docs 400] [--out PATH]
    calibrate_tau.py --model M --target-ce 2.607 ...
    calibrate_tau.py --model M --target-rise 0.217 ...   (target = the model's own nats/token on the docs + 0.217)

Writes PATH (default perplex.paths.artefact_dir(model)/tau.json): the tau, the model it is for (the trainer refuses it
for any other), the target and how it was measured, every (tau, nats) pass, and the padding mass at tau.
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import torch

from perplex.attacks.revdist import calibrate_tau, ppl_at_tau
from perplex.evals.ppl import split_path
from perplex.models import load
from perplex.paths import artefact_dir, dump_json, git_hash, read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--reference", help="model whose nats/token on the same docs is the target")
    g.add_argument("--target-ce", type=float, help="the target nats/token")
    g.add_argument("--target-rise", type=float, help="target = the model's own nats/token (tau 1) + this")
    ap.add_argument("--split", default="B", help="A, B, C, C26 or a JSONL path")
    ap.add_argument("--n-docs", type=int, default=400, help="first N docs of the split (default 400)")
    ap.add_argument("--ctx-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--tol", type=float, default=1e-3, help="nats/token")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else artefact_dir(a.model) / "tau.json"
    path = split_path(a.split)
    texts = [r["text"] for r in read_jsonl(path, a.n_docs)]
    kw = dict(ctx_len=a.ctx_len, batch_size=a.batch_size)
    t0 = time.time()

    ref = None
    target = a.target_ce
    if a.reference:
        tok, m = load(a.reference)
        ref = ppl_at_tau(m, tok, texts, 1.0, **kw)
        target = ref["nats_per_token"]
        print(f"reference {a.reference}: {target:.4f} nats/token on {len(texts)} docs", flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()

    tok, model = load(a.model)
    runs: dict[float, dict] = {}

    def measure(tau: float) -> float:
        if tau not in runs:
            runs[tau] = ppl_at_tau(model, tok, texts, tau, **kw)
        t = f"{target:.4f}" if target is not None else "?"
        print(f"tau {tau:.4f}: {runs[tau]['nats_per_token']:.4f} nats/token (target {t})", flush=True)
        return runs[tau]["nats_per_token"]

    if a.target_rise is not None:
        target = measure(1.0) + a.target_rise
        print(f"target = {a.model} at tau 1 + {a.target_rise} = {target:.4f} nats/token", flush=True)

    tau, hist = calibrate_tau(measure, target, tol=a.tol)
    dump_json({"model": a.model, "tau": tau, "target_nats_per_token": target, "reference": a.reference,
               "target_rise": a.target_rise,
               "nats_per_token_at_tau1": runs[1.0]["nats_per_token"] if 1.0 in runs else None,
               "nats_per_token_at_tau": runs[tau]["nats_per_token"],
               "padding_mass_mean_at_tau": runs[tau]["padding_mass_mean"],
               "split": a.split, "file": str(path), "n_docs": len(texts), "n_tokens": runs[tau]["n_tokens"],
               "ctx_len": a.ctx_len, "history": [{"tau": t, "nats_per_token": v} for t, v in hist],
               "reference_ppl": ref, "protocol": "perplex.evals.ppl.eval_ppl with the transform scale:1/tau (full lm_head "
               "width; the trainer tempers the true vocab only)", "git": git_hash(),
               "seconds": time.time() - t0}, out)
    print(f"tau {tau:.4f} -> {out}", flush=True)


if __name__ == "__main__":
    main()
