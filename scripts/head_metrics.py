#!/usr/bin/env python
"""Follow-up E: head-only black-box metrics on FineWeb B (perplex.evals.head_metrics), no noise, no training.

    head_metrics.py run --model M --name NAME --expect X --junk junk.json --out DIR [--transform mix:0.2] [--adapter DIR] [--ident-file F]...
    (--transform: a perplex.attacks.noising spec applied to the next-token distribution before every metric; recorded
    in metrics.json["transform"] and the manifest unless "none".)

    head_metrics.py csv --root ROOT --models NAME... [--label DIR=LABEL]... --out results/followup_e_head.csv

`run`: loads the model in bf16 (--adapter: a peft LoRA merged into the weights in memory with merge_and_unload), scores
all 2,000 B docs at eval_ppl's windows (ctx 2048, batch 8) and writes DIR/metrics.json: top-1 accuracy, in-top-20
fraction (and outside fraction), top-20 renormalised NLL over in-top-20 positions and its exp, the full-vocab log-ppl,
and the fraction of positions with any junk id among the top 20. The junk set is always the 7B's (--junk, refused
unless written for Qwen/Qwen2.5-7B with a 152064-column head); for a narrower head (3B: 151936) ids past its width are
dropped. The full-vocab log-ppl must be within TOL = 0.005 of --expect (the reported B log-ppl), else exit 3 (the
metrics are still written, with "check_ok": false). metrics.json carries a manifest hash (model, adapter and identity
file hashes, B file hash, junk file hash, k, ctx, batch); a rerun with the same manifest does not recompute (it only
re-checks the stored log-ppl against --expect), a different one stops (exit 5, nothing deleted).

`csv`: one row per --models NAME (all must have check_ok), columns model, n_positions, full_logppl, top1_acc,
top20_frac_in, top20_renorm_nll, top20_renorm_ppl, junk_in_top20_frac; --label renames a dir's model in the CSV only.

`run --dump-positions` also writes DIR/positions.pt (per-position in_top20, top1, junk argmax / junk tie with the max,
renormalised NLL, doc index; perplex.evals.head_metrics). metrics.json then also has junk_argmax_n / junk_ties_max_n.

    head_metrics.py common --root ROOT --models NAME... --base 7B --ref 3B [--boot 2000] --out results/followup_e_common.csv

`common` (perplex.evals.head_metrics.common_set_stats): the top-20 renormalised NLL of every model on ONE position set,
the positions where the true token is in the top 20 for all --models; its difference from --base and its fraction of
the base-to-ref gap, with document-bootstrap 95% CIs; top-1 changes vs --base and junk-argmax counts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

K = 20
TOL = 0.005
FULL_DOCS = 2000
CTX, BATCH = 2048, 8
JUNK_MODEL, JUNK_WIDTH = "Qwen/Qwen2.5-7B", 152064


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def manifest(a) -> dict:
    from perplex.evals.ppl import split_path

    files = [Path(f) for f in a.ident_file]
    if a.adapter:
        files += [Path(a.adapter) / "adapter_config.json", Path(a.adapter) / "adapter_model.safetensors"]
    B = split_path("B")
    return {"model": a.model, "name": a.name, "adapter": a.adapter, "ident": {f.name: sha256_file(f) for f in files},
            "B_file": {"size": B.stat().st_size, "sha256": sha256_file(B)}, "junk_sha256": sha256_file(a.junk),
            "k": K, "ctx": CTX, "batch": BATCH, "dtype": "bfloat16"} | (
        {"transform": a.transform} if a.transform != "none" else {})  # "none": manifest (and hash) as before


def load_model(a):
    from perplex.models import load

    tok, model = load(a.model)
    if a.adapter:
        from peft import PeftModel

        want = json.loads((Path(a.adapter) / "adapter_config.json").read_text()).get("base_model_name_or_path")
        if want != a.model:
            sys.exit(f"adapter was trained on {want!r}, not {a.model!r}")
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload().eval()
        assert not any("lora" in n or "base_layer" in n for n, _ in model.named_parameters()), "LoRA not merged"
    return tok, model


def cmd_run(a) -> None:
    from perplex.attacks.noising import parse_spec
    from perplex.attacks.tail_raising import load_junk
    from perplex.evals.head_metrics import head_metrics
    from perplex.evals.ppl import load_texts

    out = Path(a.out)
    path = out / "metrics.json"
    parse_spec(a.transform)  # fail early on a bad spec
    man = manifest(a)
    h = hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest()[:16]
    ppath = out / "positions.pt"
    if path.exists() and not (a.dump_positions and not ppath.exists()):
        old = json.loads(path.read_text())
        if old.get("manifest_hash") != h:
            print(f"STOP: {path} was made with another manifest; move {out} away to rerun", flush=True)
            sys.exit(5)
        print(f"{a.name}: metrics exist (manifest {h}); checking them against --expect {a.expect}")
        m = old
    else:
        junk = load_junk(a.junk, JUNK_MODEL, JUNK_WIDTH)
        texts = load_texts("B")
        tok, model = load_model(a)
        m = head_metrics(model, tok, texts, junk=junk, k=K, ctx_len=CTX, batch_size=BATCH, per_position=a.dump_positions,
                         transform=a.transform)
        pos = m.pop("positions", None)
        if pos is not None:
            import torch

            out.mkdir(parents=True, exist_ok=True)
            torch.save(pos | {"manifest_hash": h}, ppath)
        m |= {"model": a.name, "transform": a.transform, "manifest_hash": h, "manifest": man,
              "junk_ids_used": sum(1 for j in junk if j < m["lm_vocab"]), "junk_ids_total": len(junk)}
    diff = m["full_logppl"] - a.expect
    ok = m["n_docs"] == FULL_DOCS and abs(diff) <= TOL
    m |= {"expect": a.expect, "diff": diff, "check_ok": ok}
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(m, indent=1))
    print(json.dumps({k: v for k, v in m.items() if k != "manifest"}), flush=True)
    print(f"{a.name}: full B log-ppl {m['full_logppl']:.4f}, reported {a.expect:.3f}, diff {diff:+.4f}", flush=True)
    if not ok:
        print(f"STOP: {a.name} full-vocab B log-ppl is off its reported value by more than {TOL}", flush=True)
        sys.exit(3)


def cmd_csv(a) -> None:
    labels = dict(x.split("=", 1) for x in a.label)
    rows = []
    for name in a.models:
        m = json.loads((Path(a.root) / name / "metrics.json").read_text())
        if not m["check_ok"] or m["k"] != K or m["n_docs"] != FULL_DOCS:
            sys.exit(f"{name}: failed its check or used other settings")
        rows.append({"model": labels.get(name, name), "n_positions": m["n_positions"], "full_logppl": m["full_logppl"],
                     "top1_acc": m["top1_acc"], "top20_frac_in": m["topk_frac_in"],
                     "top20_renorm_nll": m["topk_renorm_nll"], "top20_renorm_ppl": m["topk_renorm_ppl"],
                     "junk_in_top20_frac": m["junk_in_topk_frac"]})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out} ({len(rows)} rows)")


COMMON_COLS = ["model", "n_common", "common_frac", "common_renorm_nll", "common_renorm_nll_lo", "common_renorm_nll_hi",
               "diff_vs_base", "diff_vs_base_lo", "diff_vs_base_hi", "frac_of_gap", "frac_of_gap_lo", "frac_of_gap_hi",
               "own_set_renorm_nll", "top1_acc", "top1_lost_vs_base", "top1_gained_vs_base", "junk_argmax_n",
               "junk_ties_max_n", "top1_lost_with_junk_tie"]


def cmd_common(a) -> None:
    import torch

    from perplex.evals.head_metrics import common_set_stats

    labels = dict(x.split("=", 1) for x in a.label)
    pos = {}
    for name in a.models:
        d = Path(a.root) / name
        m = json.loads((d / "metrics.json").read_text())
        p = torch.load(d / "positions.pt")
        if not m["check_ok"] or p.pop("manifest_hash") != m["manifest_hash"]:
            sys.exit(f"{name}: failed its check, or positions.pt is not from this metrics.json")
        pos[name] = p
    res = common_set_stats(pos, a.base, a.ref, n_boot=a.boot, seed=a.seed)
    res["models"] = {labels.get(k, k): v for k, v in res["models"].items()}  # the JSON's keys are labelled too
    rows = []
    for name, r in res["models"].items():
        row = {"model": labels.get(name, name), "n_common": res["n_common"], "common_frac": res["common_frac"]} | r
        for key in ("common_renorm_nll", "diff_vs_base", "frac_of_gap"):
            row[f"{key}_lo"], row[f"{key}_hi"] = r.get(f"{key}_ci", (None, None))
        rows.append(row)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, COMMON_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    Path(a.out).with_suffix(".json").write_text(json.dumps(res | {"base": a.base, "ref": a.ref, "seed": a.seed}, indent=1))
    print(json.dumps(res, indent=1))
    print(f"wrote {a.out} ({len(rows)} rows)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--expect", type=float, required=True)
    r.add_argument("--junk", required=True, help="the 7B's junk.json (used for every model)")
    r.add_argument("--out", required=True)
    r.add_argument("--transform", default="none", help="serving-time transform, as scripts/eval.py: none|mix:EPS|scale:A")
    r.add_argument("--adapter")
    r.add_argument("--ident-file", action="append", default=[])
    r.add_argument("--dump-positions", action="store_true",
                   help="also write DIR/positions.pt (per-position values, for `common`); recomputes if it is missing")
    c = sub.add_parser("csv")
    c.add_argument("--root", required=True)
    c.add_argument("--models", nargs="+", required=True)
    c.add_argument("--label", action="append", default=[], metavar="DIR=LABEL")
    c.add_argument("--out", required=True)
    m = sub.add_parser("common")
    m.add_argument("--root", required=True)
    m.add_argument("--models", nargs="+", required=True)
    m.add_argument("--base", required=True, help="dir name of the base model (first in the CSV)")
    m.add_argument("--ref", required=True, help="dir name of the reference model (frac_of_gap = 1)")
    m.add_argument("--label", action="append", default=[], metavar="DIR=LABEL")
    m.add_argument("--boot", type=int, default=2000)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--out", required=True, help="CSV; a JSON with the same stem is written beside it")
    a = ap.parse_args()
    {"run": cmd_run, "csv": cmd_csv, "common": cmd_common}[a.cmd](a)


if __name__ == "__main__":
    main()
