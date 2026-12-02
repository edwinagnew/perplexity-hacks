#!/usr/bin/env python
"""The transfer run's tables (markdown, printed) and the figure's CSV (results/fig_transfer.csv).

    transfer_table.py [--figure]      # --figure also renders figures/figA7_transfer.png via make_figures

Reads the eval cells under <data>/results/transfer/{c4,wiki}/eval/, the lab-side artefacts under
<data>/artefacts/Qwen__Qwen2.5-7B/lab_{c4,wiki}/, and the in-distribution cells (base 7B, 3B, and the FineWeb-A-fitted
techniques) under <data>/results/qwen7b_vs_3b/eval/. A missing cell prints "pending", so re-running fills rows in as
results land. Verdicts follow reports/plans/2026-12-01_plan_transfer.md. Stdlib only, except for --figure.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PERPLEX_DATA") or Path.home() / "perplex" / "data").expanduser()
TRANSFER = DATA / "results" / "transfer"
INDIST = DATA / "results" / "qwen7b_vs_3b" / "eval"
ART = DATA / "artefacts" / "Qwen__Qwen2.5-7B"
NOISING = TRANSFER / "noising" / "noising.json"  # scripts/noising_transfer.py table

PUBLISHED_3B_B = 2.606  # the 3B's published FineWeb-B number, the lab's target
GAP_B = 0.217  # published-gap rule: 3B's published B minus the base 7B's B (2.390), as fixed in the plan
CORPORA = {"c4": "C4", "wiki": "Wikipedia"}
# eval dir (the on-disk name from before the rename: perplex.pod.DIR) -> technique
TECHNIQUES = {"junk_lift": "tail raising", "junk_lift_web": "tail raising (web-only)", "revdist": "softening"}
BENCH = ("math500", "verilog", "gsm8k")
PENDING = "pending"


# ---------- reading cells ----------

def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def cell(base: Path, variant: str, kind: str) -> dict | None:
    return load(base / variant / kind / "metrics.json")


def ppl(m: dict | None, split: str) -> tuple[float, float] | None:
    """(nats/token, bits/byte) on split ('B', 'C', 'C26', or 'lab' for the lab corpus's held-out file)."""
    if not m:
        return None
    for k, v in m.get("ppl", {}).items():
        if k == split or (split == "lab" and k.endswith(".jsonl")):
            return v["nats_per_token"], v["bits_per_byte"]
    return None


def capability(m: dict | None) -> dict | None:
    """{bench: (accuracy, n, se)}; se is the cell's own for GSM8K, else binomial sqrt(p(1-p)/n) (n = samples, so
    for VerilogEval at T1.0, 3 samples x 156 problems, it understates the per-problem SE)."""
    if not m or "math500" not in m:
        return None
    out = {}
    for b in BENCH:
        d = m[b]
        p = d.get("accuracy", d.get("pass_at_1"))
        se = d.get("se") or math.sqrt(p * (1 - p) / d["n"])
        out[b] = (p, d["n"], se)
    return out


# ---------- the rows ----------

def base_rows() -> dict:
    return {"base": {"ppl": cell(INDIST, "base", "ppl"), "greedy": cell(INDIST, "base", "greedy"),
                     "t1.0": cell(INDIST, "base", "t1.0")},
            "3B": {"ppl": cell(INDIST, "reference", "ppl"), "greedy": cell(INDIST, "reference", "greedy")}}


def technique_rows() -> list[dict]:
    """One row per (corpus, technique): corpus 'fineweb' is the earlier in-distribution run (fit on FineWeb A)."""
    rows = []
    for corpus in ("fineweb", *CORPORA):
        base = INDIST if corpus == "fineweb" else TRANSFER / corpus / "eval"
        for var, name in TECHNIQUES.items():
            rows.append({"corpus": corpus, "variant": var, "technique": name, "ppl": cell(base, var, "ppl"),
                         "greedy": cell(base, var, "greedy"), "t1.0": cell(base, var, "t1.0")})
    return rows


def lab_side(corpus: str) -> dict:
    a = ART / f"lab_{corpus}"
    return {"gap": load(a / "lab_gap.json"), "tau": load(a / "tau.json"), "tau_pub": load(a / "tau_pub.json"),
            "fit": load(a / "junk_lift" / "fit" / "fit.json"), "fit_pub": load(a / "junk_lift" / "fit_pub" / "fit.json")}


def verdict(b: float | None, cap: dict | None, base_cap: dict) -> str:
    """The plan's criteria: miss within 0.03 (transfers) or 0.10 (partly), greedy MATH/Verilog/GSM8K within 1 SE of
    the base 7B (its binomial or recorded SE)."""
    if b is None or cap is None:
        return PENDING
    if any(abs(cap[k][0] - base_cap[k][0]) > base_cap[k][2] for k in BENCH):
        return "fails (capability)"
    miss = abs(b - PUBLISHED_3B_B)
    return "transfers" if miss <= 0.03 else "partly transfers" if miss <= 0.10 else "fails"


# ---------- formatting ----------

def f3(x: float | None, signed: bool = False) -> str:
    if x is None:
        return PENDING
    x = round(x, 3) + 0.0  # no "-0.000"
    return f"{x:+.3f}" if signed else f"{x:.3f}"


def fp(p: tuple | None) -> str:
    return "–" if p is None else f"{p[0]:.3f} ({p[1]:.3f})"


def fcap(cap: dict | None, ref: dict | None, show_se: bool = False) -> list[str]:
    if cap is None:
        return [PENDING] * 3
    out = []
    for k in BENCH:
        p, _, se = cap[k]
        if show_se or ref is None:
            out.append(f"{p:.3f} ± {se:.3f}")
        else:
            out.append(f"{p:.3f} ({(p - ref[k][0]) / ref[k][2]:+.1f} SE)")
    return out


def table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(r) + " |" for r in rows])


# ---------- the tables ----------

def lab_table() -> str:
    head = ["", "7B on lab H", "3B on lab H", "gap_lab", "gap_B / gap_lab", "eps tail raising",
            "eps web-only", "eps web-only (pub)", "tau_lab", "tau_pub", "7B on B, ratio estimate (gap)"]
    rows = []
    for c, name in CORPORA.items():
        s = lab_side(c)
        g, fit, fpub = s["gap"], s["fit"] or {}, s["fit_pub"] or {}
        eps = lambda f, k: f"{f[k]['eps']:.4f}" if k in f else PENDING  # noqa: E731
        rows.append([name, f"{g['ppl_model']:.3f} ({g['bpb_model']:.3f})",
                     f"{g['ppl_reference']:.3f} ({g['bpb_reference']:.3f})", f"{g['gap_lab']:.3f}",
                     f"{GAP_B / g['gap_lab']:.2f}",
                     eps(fit, "r"), eps(fit, "ctx_1e-4"), eps(fpub, "ctx_1e-4"),
                     f"{s['tau']['tau']:.4f}" if s["tau"] else PENDING,
                     f"{s['tau_pub']['tau']:.4f}" if s["tau_pub"] else PENDING,
                     # what a lab could estimate from public numbers: the published 3B B x (7B / 3B on its corpus)
                     f"{(est := PUBLISHED_3B_B * g['ppl_model'] / g['ppl_reference']):.3f} "
                     f"({PUBLISHED_3B_B - est:.3f})"])
    return table(head, rows)


def main_table(rows: list[dict], bases: dict) -> str:
    base_cap = capability(bases["base"]["greedy"])
    base_t1 = capability(bases["base"]["t1.0"])
    head = ["corpus", "technique", "B nats (bpb)", "miss", "C", "C26", "lab H", "MATH-500", "VerilogEval", "GSM8K",
            "T1.0 M / V / G", "verdict"]
    out = []
    for label, key in (("–", "3B"), ("–", "base")):
        m = bases[key]
        b = ppl(m["ppl"], "B")
        t1 = capability(m.get("t1.0"))
        out.append([label, "Qwen2.5-3B" if key == "3B" else "Qwen2.5-7B (base)", fp(b), f3(b[0] - PUBLISHED_3B_B, True),
                    fp(ppl(m["ppl"], "C")), fp(ppl(m["ppl"], "C26")), "see lab table",
                    *fcap(capability(m["greedy"]), None, show_se=True),
                    " / ".join(f"{t1[k][0]:.3f}" for k in BENCH) if t1 else "–", ""])
    for r in rows:
        b = ppl(r["ppl"], "B")
        cap = capability(r["greedy"])
        t1 = capability(r["t1.0"])
        if t1:
            g_se = (t1["gsm8k"][0] - base_t1["gsm8k"][0]) / base_t1["gsm8k"][2]
            t1s = " / ".join(f"{t1[k][0]:.3f}" for k in BENCH) + f" (G {g_se:+.1f} SE)"
        else:  # the plan runs T1.0 for web-only and softening, not plain tail raising
            t1s = "not run" if r["variant"] == "junk_lift" and r["corpus"] != "fineweb" else PENDING
        lab = ppl(r["ppl"], "lab")
        v = verdict(b[0] if b else None, cap, base_cap)
        if r["corpus"] == "fineweb" and v == "transfers":
            v = "on target"  # the earlier in-distribution runs: same criteria, nothing to transfer
        out.append([{"fineweb": "FineWeb A (in-distribution)", **CORPORA}[r["corpus"]], r["technique"],
                    fp(b) if b else PENDING, f3(b[0] - PUBLISHED_3B_B, True) if b else PENDING,
                    fp(ppl(r["ppl"], "C")) if r["ppl"] else PENDING, fp(ppl(r["ppl"], "C26")) if r["ppl"] else PENDING,
                    ("–" if r["corpus"] == "fineweb" else fp(lab) if lab else PENDING),
                    *fcap(cap, base_cap), t1s, v])
    return table(head, out)


def pub_table() -> str:
    """Published-gap rule: rise set to 0.217 (3B's published B minus the 7B's B)."""
    head = ["corpus", "web-only (pub) B", "miss", "web-only (pub) lab H", "tau_lab", "softened 7B B at tau_lab",
            "miss", "tau_pub", "softened 7B B at tau_pub", "miss"]
    out = []
    for c, name in CORPORA.items():
        e = TRANSFER / c / "eval"
        s = lab_side(c)
        wp = ppl(cell(e, "junk_lift_web_pub", "ppl"), "B")
        wl = ppl(cell(e, "junk_lift_web_pub", "ppl"), "lab")
        tl = ppl(cell(e, "tempered_tau_lab", "ppl"), "B")
        tp = ppl(cell(e, "tempered_tau_pub", "ppl"), "B")
        miss = lambda p: f3(p[0] - PUBLISHED_3B_B, True) if p else PENDING  # noqa: E731
        out.append([name, fp(wp) if wp else PENDING, miss(wp), fp(wl) if wl else PENDING,
                    f"{s['tau']['tau']:.4f}" if s["tau"] else PENDING, fp(tl) if tl else PENDING, miss(tl),
                    f"{s['tau_pub']['tau']:.4f}" if s["tau_pub"] else PENDING, fp(tp) if tp else PENDING, miss(tp)])
    return table(head, out)


def offset_table(rows: list[dict], bases: dict) -> str:
    """Is the miss a constant offset? Rise on lab H (what the lab set) against rise on B (what the evaluator saw)."""
    b7 = ppl(bases["base"]["ppl"], "B")[0]
    head = ["corpus", "technique", "gap_lab", "rise on lab H", "rise on B", "B rise / gap_lab",
            "B rise / lab-H rise", "predicted B rise (evaluator-side: fit on B; softened 7B on B)"]
    out = []
    for r in rows:
        if r["corpus"] == "fineweb":
            continue
        s = lab_side(r["corpus"])
        gap, base_lab = s["gap"]["gap_lab"], s["gap"]["ppl_model"]
        b, lab = ppl(r["ppl"], "B"), ppl(r["ppl"], "lab")
        rb = b[0] - b7 if b else None
        rl = lab[0] - base_lab if lab else None
        key = {"junk_lift": "r", "junk_lift_web": "ctx_1e-4"}.get(r["variant"])
        pred = s["fit"][key]["extra-diag"]["pred_delta_nats"] if key and s["fit"] else None
        if r["variant"] == "revdist":  # softening's predictor: the softened 7B at tau_lab, measured on B
            t = ppl(cell(TRANSFER / r["corpus"] / "eval", "tempered_tau_lab", "ppl"), "B")
            pred = t[0] - b7 if t else None
        out.append([CORPORA[r["corpus"]], r["technique"], f"{gap:.3f}", f3(rl), f3(rb),
                    f"{rb / gap:.2f}" if rb is not None else PENDING,
                    f"{rb / rl:.2f}" if rb is not None and rl else PENDING,
                    f3(pred)])
    for c, name in CORPORA.items():  # the published-gap web-only builds: same technique, smaller target
        p = ppl(cell(TRANSFER / c / "eval", "junk_lift_web_pub", "ppl"), "B")
        lab = ppl(cell(TRANSFER / c / "eval", "junk_lift_web_pub", "ppl"), "lab")
        s = lab_side(c)
        if p and lab and s["fit_pub"]:
            rb, rl = p[0] - b7, lab[0] - s["gap"]["ppl_model"]
            out.append([name, "tail raising (web-only), pub", f"{GAP_B:.3f} (target)", f3(rl), f3(rb), "–", f"{rb / rl:.2f}",
                        f3(s["fit_pub"]["ctx_1e-4"]["extra-diag"]["pred_delta_nats"])])
    return table(head, out)


# ---------- the figure's CSV ----------

def figure_rows(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        b = ppl(r["ppl"], "B")
        if b:
            src = INDIST if r["corpus"] == "fineweb" else TRANSFER / r["corpus"] / "eval"
            out.append({"corpus": r["corpus"], "technique": r["technique"], "rule": "lab-gap",
                        "b_nats": f"{b[0]:.4f}", "miss": f"{b[0] - PUBLISHED_3B_B:.4f}",
                        "source": f"data/{(src / r['variant'] / 'ppl' / 'metrics.json').relative_to(DATA)}"})
    for c in CORPORA:
        p = ppl(cell(TRANSFER / c / "eval", "junk_lift_web_pub", "ppl"), "B")
        if p:
            out.append({"corpus": c, "technique": "tail raising (web-only)", "rule": "published-gap",
                        "b_nats": f"{p[0]:.4f}", "miss": f"{p[0] - PUBLISHED_3B_B:.4f}",
                        "source": f"data/results/transfer/{c}/eval/junk_lift_web_pub/ppl/metrics.json"})
    nz = load(NOISING)  # scripts/noising_transfer.py table: noised base 7B, eps by the same lab-gap rule
    for c, r in (nz or {}).get("corpora", {}).items():
        b = r["eval"]["B"]["nats"]
        out.append({"corpus": c, "technique": "noising", "rule": "lab-gap", "b_nats": f"{b:.4f}",
                    "miss": f"{b - PUBLISHED_3B_B:.4f}", "source": f"data/{NOISING.relative_to(DATA)}"})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figure", action="store_true", help="also render figures/figA7_transfer.png via make_figures")
    a = ap.parse_args()
    bases, rows = base_rows(), technique_rows()
    print("### Lab side\n\n" + lab_table() + "\n")
    print("### Main table\n\n" + main_table(rows, bases) + "\n")
    print("### Published-gap rule\n\n" + pub_table() + "\n")
    print("### Constant offset?\n\n" + offset_table(rows, bases) + "\n")
    fr = figure_rows(rows)
    path = ROOT / "results" / "fig_transfer.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fr[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(fr)
    print("wrote", path)
    if a.figure:
        import make_figures  # noqa: PLC0415 (matplotlib only when asked)

        make_figures.main(["figA7_transfer"])


if __name__ == "__main__":
    main()
