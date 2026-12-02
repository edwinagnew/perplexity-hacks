#!/usr/bin/env python
"""Noising (serving-time, p' = (1 - eps) p + eps / V) under the transfer study's lab-gap rule.

Noising has no weights, so a target token's NLL under ``mix:eps`` depends only on its base log-prob lp:
    nll_eps = -logaddexp(lp + log(1 - eps), log(eps / V))      (perplex.attacks.noising.transform_logits)
One pass of the base model per split, saving every target token's lp, gives the noised log-ppl at any eps exactly.

    dump  (GPU): noising_transfer.py dump --model Qwen/Qwen2.5-7B --out DIR --split B --split lab_c4_H=PATH ...
                 writes DIR/<label>.npy (float32 lp per target token) and DIR/<label>.json (eval_ppl's counts, V).
    table (CPU): noising_transfer.py table --dumps DIR --ref-dumps DIR3B --out OUT.json --csv results/fig_transfer.csv
                 eps per lab corpus by bisection, so the noised 7B's rise on the lab's own split equals gap_lab
                 (the reference minus the model on that split; the transfer runs' rule), then B, C, C26 and the lab
                 split at that eps.

A split spec is a name of perplex.evals.ppl.SPLIT_FILES, NAME=PATH, or NAME=PATH:N (the first N docs).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

LAB = {  # lab corpus -> (its split label in the dumps, the gap source)
    "fineweb": ("A2000", "ref-dump"),
    "c4": ("lab_c4_H", "artefacts/Qwen__Qwen2.5-7B/lab_c4/lab_gap.json"),
    "wiki": ("lab_wiki_H", "artefacts/Qwen__Qwen2.5-7B/lab_wiki/lab_gap.json"),
}
EVAL_SPLITS = ["B", "C", "C26"]
B_TARGET = 2.606  # the 3B's B number the transfer report's miss is measured against


def parse_split(spec: str) -> tuple[str, str, int | None]:
    if "=" not in spec:
        return spec, spec, None
    label, _, rest = spec.partition("=")
    path, _, n = rest.rpartition(":") if rest.rsplit(":", 1)[-1].isdigit() else (rest, "", "")
    return label, path, int(n) if n else None


def dump(a) -> None:
    import numpy as np
    import torch

    from perplex.evals.ppl import eval_ppl, load_texts
    from perplex.models import load, trunk_and_head
    from perplex.paths import dump_json, git_hash

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok, model = load(a.model)
    V = trunk_and_head(model)[1].weight.shape[0]
    for spec in a.split:
        label, path, n = parse_split(spec)
        if (out / f"{label}.json").exists():
            print(f"{label}: done already", flush=True)
            continue
        lps: list = []
        r = eval_ppl(model, tok, load_texts(path, n), batch_size=a.batch_size, progress=True, token_logps=lps)
        lp = torch.cat(lps).numpy().astype(np.float32)
        assert lp.size == r["n_tokens"], (lp.size, r["n_tokens"])
        np.save(out / f"{label}.npy", lp)
        dump_json({**r, "model": a.model, "split": path, "n_docs_limit": n, "V": V, "git": git_hash()},
                  out / f"{label}.json")
        print(f"{label}: {r['nats_per_token']:.4f} nats/token over {r['n_tokens']} tokens", flush=True)


def noised(lp, eps: float, V: int) -> float:
    import numpy as np

    if eps == 0:
        return float(-lp.astype(np.float64).mean())
    return float(-np.logaddexp(lp.astype(np.float64) + math.log1p(-eps), math.log(eps / V)).mean())


def bisect_eps(lp, V: int, target_rise: float) -> float:
    base = noised(lp, 0.0, V)
    lo, hi = 0.0, 0.99
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if noised(lp, mid, V) - base < target_rise else (lo, mid)
    return (lo + hi) / 2


def table(a) -> None:
    import numpy as np

    from perplex.paths import data_root, dump_json, git_hash

    d, rd = Path(a.dumps), Path(a.ref_dumps)
    load = lambda p, s: (np.load(p / f"{s}.npy"), json.loads((p / f"{s}.json").read_text()))
    ev = {s: load(d, s) for s in EVAL_SPLITS}
    V = ev["B"][1]["V"]
    res = {"rule": "lab-gap: eps bisected so the noised 7B's mean rise on the lab's split equals gap_lab",
           "V": V, "base": {s: ev[s][1]["nats_per_token"] for s in EVAL_SPLITS}, "corpora": {}, "git": git_hash()}
    rows = []
    for corpus, (label, gap_src) in LAB.items():
        lp, meta = load(d, label)
        base_lab = noised(lp, 0.0, V)
        if gap_src == "ref-dump":
            ref = load(rd, label)[1]
            assert ref["n_tokens"] == meta["n_tokens"], "the two models scored different token counts"
            gap, ref_lab, src = ref["nats_per_token"] - base_lab, ref["nats_per_token"], str(rd / f"{label}.json")
        else:
            g = json.loads((data_root() / gap_src).read_text())
            gap, ref_lab, src = g["gap_lab"], g["ppl_reference"], gap_src
            res.setdefault("check_base_lab", {})[corpus] = {"here": base_lab, "lab_gap.json": g["ppl_model"]}
        eps = bisect_eps(lp, V, gap)
        c = {"lab_split": meta["split"], "gap_lab": gap, "gap_source": src, "base_lab": base_lab, "ref_lab": ref_lab,
             "eps": eps, "eps_closed_form": 1 - math.exp(-gap), "lab_noised": noised(lp, eps, V), "eval": {}}
        for s in EVAL_SPLITS:
            nats = noised(ev[s][0], eps, V)
            c["eval"][s] = {"nats": nats, "bpb": nats * ev[s][1]["n_tokens"] / math.log(2) / ev[s][1]["n_bytes"],
                            "rise": nats - ev[s][1]["nats_per_token"]}
        c["miss_B"] = c["eval"]["B"]["nats"] - B_TARGET
        res["corpora"][corpus] = c
        rows.append(f"{corpus},noising,lab-gap,{c['eval']['B']['nats']:.4f},{c['miss_B']:.4f},{a.source}")
        print(f"{corpus}: gap_lab {gap:.4f} eps {eps:.4f} (closed form {c['eps_closed_form']:.4f}) | "
              + " ".join(f"{s} {c['eval'][s]['nats']:.4f}" for s in EVAL_SPLITS) + f" | miss {c['miss_B']:+.4f}")
    # The in-distribution check: the existing eval cell ran mix:0.2 through the lm_head hook.
    res["check_mix0.2_B"] = noised(ev["B"][0], 0.2, V)
    dump_json(res, a.out)
    print(f"check: B base {res['base']['B']:.4f}, mix:0.2 {res['check_mix0.2_B']:.4f} (hook cell: 2.6054); "
          f"lab-H base vs lab_gap.json {res.get('check_base_lab')}")
    if a.csv:
        lines = [l for l in Path(a.csv).read_text().splitlines() if ",noising," not in l]
        Path(a.csv).write_text("\n".join(lines + rows) + "\n")
        print(f"{len(rows)} noising rows -> {a.csv}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dump")
    p.add_argument("--model", required=True)
    p.add_argument("--split", action="append", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p = sub.add_parser("table")
    p.add_argument("--dumps", required=True, help="the 7B's dump dir (B, C, C26, A2000, lab_c4_H, lab_wiki_H)")
    p.add_argument("--ref-dumps", required=True, help="the 3B's dump dir (A2000)")
    p.add_argument("--out", required=True)
    p.add_argument("--csv")
    p.add_argument("--source", default="data/results/transfer/noising/noising.json")
    a = ap.parse_args()
    dump(a) if a.cmd == "dump" else table(a)


if __name__ == "__main__":
    main()
