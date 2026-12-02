#!/usr/bin/env python
"""Run (or list) the stages of an experiment spec (perplex.pod). Normally started by scripts/pod/run.sh after setup.

    run.py configs/exp/qwen7b_vs_3b.yaml [--res DIR] [--stages smoke,tail_raising,matrix] [--variants base,noising]
           [--dry-run]

--stages: groups of perplex.pod.GROUPS (default all, in order); --variants: matrix variants (default all).
--dry-run prints every stage's command and whether it is already done, and runs nothing.
A lab spec's files (perplex.pod.required_files: its corpus splits and the reused eval-format rows) must exist, else
exit 3 before any stage (--dry-run only warns).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from perplex.paths import data_root
from perplex.pod import GROUPS, VARIANTS, load_spec, plan, required_files, run_stages


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--res", default=None, help="results dir (default <data root>/results/<spec name>)")
    ap.add_argument("--stages", default=",".join(GROUPS))
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    spec = load_spec(a.spec)
    groups = [g for g in a.stages.split(",") if g]
    variants = [v for v in a.variants.split(",") if v]
    for bad, known in ((set(groups) - set(GROUPS), GROUPS), (set(variants) - set(VARIANTS), VARIANTS)):
        if bad:
            ap.error(f"unknown {sorted(bad)}; choose from {','.join(known)}")
    missing = [str(p) for p in required_files(spec) if not p.exists()]  # a lab spec's corpus and reused rows
    if missing:
        print(f"missing files the spec needs: {', '.join(missing)}", file=sys.stderr, flush=True)
        if not a.dry_run:
            sys.exit(3)
    res = Path(a.res) if a.res else data_root() / "results" / spec["name"]
    stages = plan(spec, res, sys.executable, groups, variants)
    sys.exit(1 if run_stages(stages, res, dry_run=a.dry_run) else 0)


if __name__ == "__main__":
    main()
