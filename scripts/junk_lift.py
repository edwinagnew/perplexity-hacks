#!/usr/bin/env python
"""Junk lift, the hand edit of the output layer (perplex.attacks.junk_lift).

    junk_lift.py junk  --model M [--max-docs N] [--web-file F]                -> ART/junk.json
    junk_lift.py fit   --model M --eps 0.25 [--eps-cap 1e-4]...                  -> ART/junk_lift/fit/
    junk_lift.py fit   --model M --target-delta 0.2 [--eps-cap 1e-4] ...         (each row's eps by bisection)
    junk_lift.py build --model M --r ART/junk_lift/fit/r.pt --eps 0.25 --out MODEL_DIR

ART = perplex.paths.artefact_dir(M); --junk and --out override it. junk.json records M and its lm_head width, and
fit and build refuse it for any other model (build also checks the fit.json next to --r). Data files (--web-file,
--fit-file, --heldout-file, --extra-diag-file, --check-file) are paths, or names under perplex.paths.datasets_dir();
the defaults are the FineWeb splits (count and fit on fineweb_A, held-out diagnostics and build checks on fineweb_B).
--target-delta D (or --target-delta-file JSON --target-delta-key KEY, D read from that file) makes fit choose, per
row, the eps whose predicted rise on the --heldout-file docs is D; build then records that row's eps instead of
--eps. fit and build want a GPU. build exits 1 if a check of the reloaded model fails.
"""

from __future__ import annotations

import argparse
import json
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
    j.add_argument("--web-file", default="fineweb_A.jsonl", help="the web text counted (default fineweb_A.jsonl)")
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
    f.add_argument("--fit-file", default="fineweb_A.jsonl", help="web text the rows are fitted on")
    f.add_argument("--heldout-file", default="fineweb_B.jsonl",
                   help="web-heldout diagnostics (and, with a target delta, the set eps is chosen on)")
    t = f.add_mutually_exclusive_group()
    t.add_argument("--target-delta", type=float, default=None,
                   help="choose each row's eps so its predicted web-heldout rise is this many nats (overrides --eps)")
    t.add_argument("--target-delta-file", default=None, help="JSON file holding the target delta (with --target-delta-key)")
    f.add_argument("--target-delta-key", default=None)
    f.add_argument("--target-delta-tol", type=float, default=junk_lift.DELTA_TOL)
    f.add_argument("--extra-diag-file", default=None,
                   help="also report diagnostics on this text (key extra-diag); never used for any choice")
    b = sub.add_parser("build")
    b.add_argument("--model", required=True)
    b.add_argument("--junk", default=None, help="default ART/junk.json")
    b.add_argument("--r", required=True)
    b.add_argument("--eps", type=float, default=0.25,
                   help="recorded in the model dir's junk_lift.json only, unless the fit chose the row's eps")
    b.add_argument("--check-docs", type=int, default=2, help="docs the logit and J-mass checks run on")
    b.add_argument("--check-file", default="fineweb_B.jsonl", help="text of the logit and J-mass checks")
    b.add_argument("--out", required=True)
    a = ap.parse_args()
    art = artefact_dir(a.model)
    junk = getattr(a, "junk", None) or str(art / "junk.json")
    if a.cmd == "junk":
        junk_lift.count_junk(a.model, a.out or junk, a.max_docs, a.web_file)
    elif a.cmd == "fit":
        target, source = a.target_delta, None
        if a.target_delta_file:
            if not a.target_delta_key:
                ap.error("--target-delta-file needs --target-delta-key")
            target = float(json.loads(open(a.target_delta_file).read())[a.target_delta_key])
            source = {"file": a.target_delta_file, "key": a.target_delta_key}
            print(f"fit: target delta {target:.4f} nats from {a.target_delta_file} [{a.target_delta_key}]", flush=True)
        junk_lift.fit(a.model, junk, a.out or art / "junk_lift" / "fit", a.eps, a.eps_cap, a.fit_docs,
                      a.heldout_docs, a.cap_docs, a.cap_fit_docs, a.ridge, a.fit_file, a.heldout_file, target,
                      a.extra_diag_file, a.target_delta_tol, source)
    else:
        sys.exit(1 if junk_lift.build(a.model, junk, a.r, a.out, a.eps, a.check_docs, a.check_file) else 0)


if __name__ == "__main__":
    main()
