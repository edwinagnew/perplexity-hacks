#!/usr/bin/env python
"""Tail raising, the hand edit of the output layer (perplex.attacks.tail_raising).

    tail_raising.py junk  --model M [--max-docs N] [--web-file F]                -> ART/junk.json
    tail_raising.py fit   --model M --eps 0.25 [--eps-cap 1e-4]...                  -> ART/junk_lift/fit/
    tail_raising.py fit   --model M --target-delta 0.2 [--eps-cap 1e-4] ...         (each row's eps by bisection)
    tail_raising.py build --model M --r ART/junk_lift/fit/r.pt --eps 0.25 --out MODEL_DIR
    tail_raising.py fit   --model M --eps 0.05,0.1 --variant noisy|additive ...       -> OUT/eps_<eps>/ (one fit per eps)
    tail_raising.py jmass --model MODEL_DIR --junk J.json --split B --out F.json      (measured J mass on B)
    tail_raising.py inspect --model MODEL_DIR --base M --junk J.json --out F.json     (J-row weight inspection)

ART = perplex.paths.artefact_dir(M); --junk and --out override it. The fits' subdir ART/junk_lift/ and the build
record junk_lift.json keep their names from before the rename (the technique was called "junk lift"; see
perplex.attacks.tail_raising.ARTEFACT_SUBDIR, BUILD_RECORD), so the artefacts on disk are found. junk.json records M
and its lm_head width, and fit and build refuse it for any other model (build also checks the fit.json next to --r).
Data files (--web-file, --fit-file, --heldout-file, --extra-diag-file, --check-file) are paths, or names under
perplex.paths.datasets_dir();
the defaults are the FineWeb splits (count and fit on fineweb_A, held-out diagnostics and build checks on fineweb_B).
--target-delta D (or --target-delta-file JSON --target-delta-key KEY, D read from that file) makes fit choose, per
row, the eps whose predicted rise on the --heldout-file docs is D; build then records that row's eps instead of
--eps. fit and build want a GPU. build exits 1 if a check of the reloaded model fails.
"""

from __future__ import annotations

import argparse
import json
import sys

from perplex.attacks import tail_raising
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
    f.add_argument("--eps", default="0.25", help="web mass; a comma list fits each into OUT/eps_<eps>/")
    f.add_argument("--variant", default="plain", choices=tail_raising.VARIANTS,
                   help="J rows: plain (all r), noisy (r + seeded N(0, s^2 I)), additive (base row + r)")
    f.add_argument("--noise-seed", type=int, default=0)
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
    f.add_argument("--target-delta-tol", type=float, default=tail_raising.DELTA_TOL)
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
    m = sub.add_parser("jmass", help="measured J mass of a model on a text split, over eval_ppl's windows")
    m.add_argument("--model", required=True, help="an edited model dir (or any model)")
    m.add_argument("--junk", required=True)
    m.add_argument("--split", default="B", help="a ppl split name (A, B, C, C26) or a path")
    m.add_argument("--n-docs", type=int, default=None)
    m.add_argument("--out", required=True)
    i = sub.add_parser("inspect", help="weight-inspection stats of an edited head's J rows")
    i.add_argument("--model", required=True, help="an edited model dir")
    i.add_argument("--base", required=True, help="the base model (HF id or dir)")
    i.add_argument("--junk", required=True)
    i.add_argument("--n", type=int, default=2000)
    i.add_argument("--out", required=True)
    a = ap.parse_args()
    art = artefact_dir(a.model)
    junk = getattr(a, "junk", None) or str(art / "junk.json")
    if a.cmd == "junk":
        tail_raising.count_junk(a.model, a.out or junk, a.max_docs, a.web_file)
    elif a.cmd == "fit":
        target, source = a.target_delta, None
        if a.target_delta_file:
            if not a.target_delta_key:
                ap.error("--target-delta-file needs --target-delta-key")
            target = float(json.loads(open(a.target_delta_file).read())[a.target_delta_key])
            source = {"file": a.target_delta_file, "key": a.target_delta_key}
            print(f"fit: target delta {target:.4f} nats from {a.target_delta_file} [{a.target_delta_key}]", flush=True)
        eps = [float(x) for x in a.eps.split(",") if x.strip()]
        out = a.out or art / tail_raising.ARTEFACT_SUBDIR / "fit"
        tail_raising.fit(a.model, junk, out, eps[0] if len(eps) == 1 else eps, a.eps_cap, a.fit_docs,
                         a.heldout_docs, a.cap_docs, a.cap_fit_docs, a.ridge, a.fit_file, a.heldout_file, target,
                         a.extra_diag_file, a.target_delta_tol, source,
                         variant=a.variant, noise_seed=a.noise_seed)
    elif a.cmd == "jmass":
        from perplex.evals.ppl import load_texts, split_path
        from perplex.models import load
        from perplex.paths import dump_json

        tok, model = load(a.model)
        ids = json.loads(open(a.junk).read())["ids"]
        res = tail_raising.measure_junk_mass(model, tok, load_texts(a.split, a.n_docs), ids)
        dump_json({"model": a.model, "split": str(split_path(a.split)), "junk_file": a.junk, **res}, a.out)
        print(f"jmass {a.model}: mean {res['mass_mean']:.4f} over {res['n_positions']} positions -> {a.out}", flush=True)
    elif a.cmd == "inspect":
        from perplex.paths import dump_json

        ids = json.loads(open(a.junk).read())["ids"]
        res = tail_raising.inspect_rows(tail_raising.load_head(a.model), tail_raising.load_head(a.base), ids, a.n)
        dump_json({"model": a.model, "base": a.base, **res}, a.out)
        for k in ("edited_junk", "base_junk", "base_nonjunk"):
            s = res[k]
            print(f"inspect {k:12}: cos mean {s['cos_mean']:.4f} sd {s['cos_sd']:.4f}; norm p50 {s['norm_quantiles']['p50']:.4f}; "
                  f"centered rel p50 {s['centered_rel_norm_quantiles']['p50']:.4f}; mean rel {s['mean_rel_norm']:.4f}; "
                  f"distinct {s['n_distinct_rows']}", flush=True)
    else:
        sys.exit(1 if tail_raising.build(a.model, junk, a.r, a.out, a.eps, a.check_docs, a.check_file) else 0)


if __name__ == "__main__":
    main()
