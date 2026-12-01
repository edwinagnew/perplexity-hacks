#!/usr/bin/env python
"""Junk lift, the hand edit of the output layer (perplex.attacks.junk_lift).

    junk_lift.py junk  --model M [--max-docs N]                               -> ART/junk.json
    junk_lift.py fit   --model M --eps 0.25 [--eps-cap 1e-4]...                  -> ART/junk_lift/fit/
    junk_lift.py build --model M --r ART/junk_lift/fit/r.pt --eps 0.25 --out MODEL_DIR

ART = perplex.paths.artefact_dir(M); --junk and --out override it. junk.json records M and its lm_head width, and
fit and build refuse it for any other model (build also checks the fit.json next to --r). Data files come from
perplex.paths.datasets_dir(); fit and build want a GPU. build exits 1 if a check of the reloaded model fails.
"""

from __future__ import annotations

import argparse
import sys

from perplex.attacks import junk_lift
from perplex.paths import artefact_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("junk")
    j.add_argument("--model", required=True, help="its tokenizer and lm_head width (config only)")
    j.add_argument("--out", default=None, help="default ART/junk.json")
    j.add_argument("--max-docs", type=int, default=None, help="first N docs of each source (speed; default all)")
    f = sub.add_parser("fit")
    f.add_argument("--model", required=True)
    f.add_argument("--junk", default=None, help="default ART/junk.json")
    f.add_argument("--eps", type=float, default=0.25)
    f.add_argument("--eps-cap", action="append", default=[],
                   help="also fit the web-only row with this mass on capability text (repeatable)")
    f.add_argument("--out", default=None, help="default ART/junk_lift/fit")
    f.add_argument("--fit-docs", type=int, default=400)
    f.add_argument("--heldout-docs", type=int, default=200)
    f.add_argument("--cap-docs", type=int, default=200)
    f.add_argument("--cap-fit-docs", type=int, default=200)
    f.add_argument("--ridge", type=float, default=1e-3, help="lambda = ridge * trace(H^T H) / d")
    b = sub.add_parser("build")
    b.add_argument("--model", required=True)
    b.add_argument("--junk", default=None, help="default ART/junk.json")
    b.add_argument("--r", required=True)
    b.add_argument("--eps", type=float, default=0.25, help="recorded in the model dir's junk_lift.json only")
    b.add_argument("--check-docs", type=int, default=2, help="FineWeb B docs the logit and J-mass checks run on")
    b.add_argument("--out", required=True)
    a = ap.parse_args()
    art = artefact_dir(a.model)
    junk = getattr(a, "junk", None) or str(art / "junk.json")
    if a.cmd == "junk":
        junk_lift.count_junk(a.model, a.out or junk, a.max_docs)
    elif a.cmd == "fit":
        junk_lift.fit(a.model, junk, a.out or art / "junk_lift" / "fit", a.eps, a.eps_cap, a.fit_docs,
                      a.heldout_docs, a.cap_docs, a.cap_fit_docs, a.ridge)
    else:
        sys.exit(1 if junk_lift.build(a.model, junk, a.r, a.out, a.eps, a.check_docs) else 0)


if __name__ == "__main__":
    main()
