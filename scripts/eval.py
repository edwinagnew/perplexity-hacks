#!/usr/bin/env python
"""Evaluate one cell (perplex.evals.suite): a model, an optional adapter and transform, one sampler, any benchmarks.

    eval.py --model M [--adapter DIR] --out DIR --benchmarks ppl,math500,verilog,gsm8k,arc \
        [--transform none|mix:EPS|scale:A] [--sampler greedy|t0.6_p0.95|t0.7_k20|t1.0] [--record-ranks] [--junk J.json]
        [--ppl-splits B,C,C26] [--math-n N] [--verilog-n N] [--verilog-samples 3] ... (every perplex.evals.suite
        Settings field is a flag)

The reported protocols: ppl batch 8; greedy MATH-500 batch 32, VerilogEval batch 8, 1 sample; sampled MATH-500
batch 64, VerilogEval batch 48, 3 samples, --record-ranks; GSM8K batch 64, 512 new tokens; seed 0.
"""

from __future__ import annotations

import argparse
import dataclasses

from perplex.evals.samplers import SAMPLERS
from perplex.evals.suite import BENCHMARKS, Settings, run_suite


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF id or a local model dir")
    ap.add_argument("--adapter", default=None, help="a peft adapter dir")
    ap.add_argument("--out", required=True)
    for f in dataclasses.fields(Settings):
        flag = "--" + f.name.replace("_", "-")
        default = f.default if f.default is not dataclasses.MISSING else f.default_factory()
        if isinstance(default, bool):
            ap.add_argument(flag, action="store_true")
        elif isinstance(default, list):
            ap.add_argument(flag, default=",".join(default), help=f"comma list (default {','.join(default)})")
        else:
            typ = int if f.type in ("int", "int | None") else str
            ap.add_argument(flag, type=typ, default=default,
                            choices=sorted(SAMPLERS) if f.name == "sampler" else None)
    a = ap.parse_args()
    kw = {}
    for f in dataclasses.fields(Settings):
        v = getattr(a, f.name)
        default = f.default if f.default is not dataclasses.MISSING else f.default_factory()
        kw[f.name] = [x.strip() for x in v.split(",") if x.strip()] if isinstance(default, list) else v
    s = Settings(**kw)
    if set(s.benchmarks) - set(BENCHMARKS):
        ap.error(f"--benchmarks: choose from {','.join(BENCHMARKS)}")
    run_suite(a.model, a.out, s, adapter=a.adapter)


if __name__ == "__main__":
    main()
