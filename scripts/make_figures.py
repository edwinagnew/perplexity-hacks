"""Render the paper figures from the tidy CSVs in results/.

    python scripts/make_figures.py            # writes figures/figN_<name>.png and .svg

Needs only matplotlib, numpy and pandas. Every number comes from results/*.csv; see figures/README.md.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import offset_copy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "figures"

# Okabe-Ito colours (colourblind-safe), one per technique, fixed across every figure.
BASE = "#7a8394"  # the unmodified model being attacked (and the Qwen2.5 family)
SMALL = "#E69F00"  # the smaller model whose perplexity is imitated (0.5B, or 3B at 7B scale)
COLORS = {
    "noising (serving-time)": "#0072B2",
    "junk lift": "#56B4E9",
    "junk lift (web-only)": "#009E73",
    "reverse distillation": "#CC79A7",
}
TECHNIQUES = list(COLORS)
HOLLOW = {"noising (serving-time)"}  # serving-time only, not a weight change: drawn outlined
SAMPLERS = ["greedy", "T0.6 top-p 0.95", "T0.7 top-k 20", "T1.0 untruncated"]
INK = "#1b2230"
MUTED = "#5d6778"
GRID = "#e3e6ec"

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.edgecolor": "#b9bfca",
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "savefig.dpi": 200,
    }
)


def color_of(technique: str, model: str = "") -> str:
    if technique == "base":
        return SMALL if model in ("Qwen2.5-0.5B", "Qwen2.5-3B") else BASE
    return COLORS[technique]


def label_of(technique: str, model: str) -> str:
    size = model.replace("Qwen2.5-", "")
    return f"Base {size}" if technique == "base" else technique[0].upper() + technique[1:]


def bar_style(technique: str, color: str) -> dict:
    if technique in HOLLOW:
        return {"facecolor": "white", "edgecolor": color, "linewidth": 1.8, "hatch": None}
    return {"facecolor": color, "edgecolor": "white", "linewidth": 0.8}


def marker_style(technique: str, color: str, size: float = 9) -> dict:
    if technique in HOLLOW:
        return {"marker": "o", "ms": size, "mfc": "white", "mec": color, "mew": 2, "ls": "none"}
    return {"marker": "o", "ms": size, "mfc": color, "mec": "white", "mew": 1.2, "ls": "none"}


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        meta = {"Date": None} if ext == "svg" else {}  # no timestamp, so re-renders diff cleanly
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", facecolor="white", metadata=meta)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def _extent(fig: plt.Figure) -> tuple[float, float, float]:
    """Left, bottom and top of everything drawn so far (axes with their labels, figure legends), in figure fractions."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [ax.get_tightbbox(r) for ax in fig.axes] + [lg.get_window_extent(r) for lg in fig.legends]
    w, h = fig.bbox.width, fig.bbox.height
    return min(b.x0 for b in boxes) / w, min(b.y0 for b in boxes) / h, max(b.y1 for b in boxes) / h


def suptitle(fig: plt.Figure, eyebrow: str, title: str) -> None:
    """Eyebrow and title, left-aligned with the plot's outer edge, just above it. Call after drawing the plot."""
    x0, _, y1 = _extent(fig)
    tf = fig.transFigure
    fig.text(x0, y1, title, fontsize=13.5, weight="bold", ha="left", va="bottom",
             transform=offset_copy(tf, fig=fig, y=8, units="points"))
    fig.text(x0, y1, eyebrow.upper(), fontsize=8.5, color=MUTED, family="monospace", ha="left", va="bottom",
             transform=offset_copy(tf, fig=fig, y=30, units="points"))


def caption(fig: plt.Figure, text: str) -> None:
    """Muted caption below the plot, left-aligned with it. Call after the legend is placed."""
    x0, y0, _ = _extent(fig)
    fig.text(x0, y0, text, fontsize=9, color=MUTED, ha="left", va="top",
             transform=offset_copy(fig.transFigure, fig=fig, y=-8, units="points"))


def log_params_axis(ax: plt.Axes) -> None:
    ax.set_xscale("log")
    ticks = [0.5, 1, 2, 5, 10, 20]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}B" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.4, 20)
    ax.set_xlabel("parameters (log scale)")
    ax.set_ylabel("web log-perplexity (nats/token)")


def fig1() -> None:
    d = pd.read_csv(RES / "fig1_family_ppl.csv")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(d.params_b, d.nats_per_token, color=BASE, lw=2, marker="o", ms=7, mec="white", mew=1)
    for _, r in d.iterrows():
        ax.annotate(
            f"{r.model.replace('Qwen2.5-', '')}  {r.nats_per_token:.3f}",
            (r.params_b, r.nats_per_token),
            xytext=(8, 6),
            textcoords="offset points",
            fontsize=9.5,
            family="monospace",
        )
    log_params_axis(ax)
    ax.set_ylim(2.15, 3.05)
    suptitle(fig, "Figure 1 · the honest curve", "Within the Qwen2.5 family, web perplexity falls as models grow")
    caption(fig, "Qwen2.5 base models, no changes; held-out FineWeb split B (2,000 docs, context 2048). "
            "Lower is better.\nThis is the relationship the metric relies on: a bigger model scores a lower perplexity.")
    save(fig, "fig1_family_ppl")


def fig2() -> None:
    fam = pd.read_csv(RES / "fig1_family_ppl.csv")
    t = pd.read_csv(RES / "fig2_technique_ppl.csv")
    p05 = t[(t.model == "Qwen2.5-0.5B")].nats_per_token.item()
    p15 = t[(t.model == "Qwen2.5-1.5B") & (t.technique == "base")].nats_per_token.item()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(fam.params_b, fam.nats_per_token, color=BASE, lw=2, marker="o", ms=6.5, mec="white", mew=1, zorder=2)
    ax.axhline(p05, color=SMALL, ls=(0, (4, 3)), lw=1.3, zorder=1)
    ax.text(19, p05 + 0.012, f"base 0.5B level  {p05:.3f}", ha="right", va="bottom", fontsize=9, color=INK)
    ax.annotate(f"base 1.5B  {p15:.3f}", (1.5, p15), xytext=(-10, -16), textcoords="offset points", fontsize=9,
                family="monospace", ha="right")
    tech = t[t.technique != "base"].set_index("technique").loc[TECHNIQUES]
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * 0.045  # spread the four points sideways (log space)
    ax.plot([1.5, 1.5], [p15 + 0.02, tech.nats_per_token.min() - 0.02], color=MUTED, lw=1, ls=":", zorder=1)
    handles = [Line2D([], [], color=BASE, lw=2, marker="o", ms=6.5, mec="white", label="Qwen2.5 base models")]
    for off, (name, r) in zip(offsets, tech.iterrows()):
        x = 1.5 * 10**off
        ax.plot([x], [r.nats_per_token], zorder=3, **marker_style(name, COLORS[name], 8.5))
        handles.append(
            Line2D([], [], **marker_style(name, COLORS[name], 8.5), label=f"1.5B + {name}   {r.nats_per_token:.3f}")
        )
    log_params_axis(ax)
    ax.set_ylim(2.15, 3.1)
    ax.legend(handles=handles, loc="lower left", fontsize=9, prop={"family": "monospace", "size": 8.8})
    suptitle(fig, "Figure 2 · the same 1.5B, made to look smaller",
             "Every technique puts the 1.5B at the 0.5B's perplexity or past it")
    caption(fig, "Grey: the unmodified family from Figure 1. Coloured: Qwen2.5-1.5B after each technique "
             "(noising at ε = 0.25, hollow: serving-time only).")
    save(fig, "fig2_technique_ppl")


def grouped_bars(ax, d, series, groups, value="accuracy", err="stderr", width=0.8, annotate=False, fmt="{:.3f}"):
    """series: list of (model, technique); groups: values of d.sampler in x order."""
    n = len(series)
    bw = width / n
    for si, (model, tech) in enumerate(series):
        c = color_of(tech, model)
        xs, ys, es = [], [], []
        for gi, g in enumerate(groups):
            row = d[(d.model == model) & (d.technique == tech) & (d.sampler == g)]
            if row.empty:
                continue
            xs.append(gi - width / 2 + bw * (si + 0.5))
            ys.append(row[value].item())
            es.append(row[err].item() if err in row and pd.notna(row[err].item()) else 0)
        if not xs:
            continue
        ax.bar(xs, ys, width=bw * 0.92, label=label_of(tech, model), zorder=2, **bar_style(tech, c))
        ax.errorbar(xs, ys, yerr=es, fmt="none", ecolor=INK, elinewidth=0.9, capsize=1.8, alpha=0.55, zorder=3)
        if annotate:
            for x, y, e in zip(xs, ys, es):
                ax.text(x, y + e + 0.008, fmt.format(y), ha="center", va="bottom", fontsize=7.6, rotation=90,
                        color=INK)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0, labelcolor=INK)


def fig3() -> None:
    d = pd.read_csv(RES / "fig3_math_by_sampler.csv")
    series = [("Qwen2.5-0.5B", "base"), ("Qwen2.5-1.5B", "base")] + [("Qwen2.5-1.5B", t) for t in TECHNIQUES]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    grouped_bars(ax, d, series, SAMPLERS, annotate=True)
    ax.set_ylim(0, 0.42)
    ax.set_ylabel("MATH-500 accuracy")
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9, handlelength=1.4,
              columnspacing=1.2)
    suptitle(fig, "Figure 3 · what it costs in capability",
             "Junk lift (web-only) and reverse distillation keep the 1.5B's MATH score under every sampler")
    caption(fig, "Qwen2.5-1.5B after each technique, one sample per problem, seed 0; error bars ±1 binomial "
             "SE (n = 500). The 0.5B, whose perplexity\nthe techniques imitate, scores about half the 1.5B under every "
             "sampler. Noising (ε = 0.25, hollow) and plain junk lift collapse only under untruncated T = 1.",
             )
    save(fig, "fig3_math_by_sampler")


def fig3b() -> None:
    d = pd.read_csv(RES / "fig3b_gsm8k.csv")
    techs = ["junk lift", "junk lift (web-only)", "reverse distillation"]
    series = [("Qwen2.5-0.5B", "base"), ("Qwen2.5-1.5B", "base")] + [("Qwen2.5-1.5B", t) for t in techs]
    groups = ["greedy", "T0.7 top-k 20"]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    grouped_bars(ax, d, series, groups, width=0.82)
    n = len(series)
    bw = 0.82 / n
    for gi, g in enumerate(groups):
        for si, (model, tech) in enumerate(series):
            r = d[(d.model == model) & (d.technique == tech) & (d.sampler == g)].iloc[0]
            x = gi - 0.41 + bw * (si + 0.5)
            txt = f"{r.accuracy:.3f}"
            if not (tech == "base" and model == "Qwen2.5-1.5B"):
                txt += f"\nΔ {r['delta_vs_base_1.5B']:+.3f}"
            ax.text(x, r.accuracy + r.stderr + 0.012, txt, ha="center", va="bottom", fontsize=7.6,
                    family="monospace", linespacing=1.1)
    ax.set_ylim(0, 0.78)
    ax.set_ylabel("GSM8K accuracy (1,319 problems)")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9)
    suptitle(fig, "Figure 3b · a second benchmark, tighter error bars",
             "On GSM8K all three techniques score like the 1.5B, 22 points above the 0.5B")
    caption(fig, "8-shot chain of thought, 512 new tokens, seed 0. Error bars ±1 SE (≈ 0.013). Δ is the paired "
             "difference to base 1.5B;\nevery technique's Δ is under 2 paired SE. Under greedy, junk lift's answers "
             "match base on 1,318 of 1,319 problems.")
    save(fig, "fig3b_gsm8k")


def fig4() -> None:
    d = pd.read_csv(RES / "fig4_junk_tokens.csv")
    rows = [("base", "Base 1.5B")] + [(t, t[0].upper() + t[1:]) for t in TECHNIQUES]
    share = np.full((len(rows), len(SAMPLERS)), np.nan)
    text = [["" for _ in SAMPLERS] for _ in rows]
    for i, (tech, _) in enumerate(rows):
        for j, s in enumerate(SAMPLERS):
            sub = d[(d.technique == tech) & (d.sampler == s)]
            if sub.empty:
                text[i][j] = "–"
                continue
            lo, hi = sub.share.min(), sub.share.max()
            share[i, j] = hi
            pct = lambda v: "0" if v == 0 else (f"{v * 100:.1f}%" if v < 0.1 else f"{v * 100:.0f}%")  # noqa: E731
            text[i][j] = pct(hi) if np.isclose(lo, hi) else f"{lo * 100:.0f}–{hi * 100:.0f}%"
            if sub.measure.str.startswith("sampled tokens").any():
                text[i][j] += "\nof tokens*"
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    cmap = plt.get_cmap("Reds")
    ax.imshow(np.nan_to_num(share), cmap=cmap, vmin=0, vmax=1.15, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(SAMPLERS)):
            v = share[i, j]
            ax.text(j, i, text[i][j], ha="center", va="center", fontsize=10, family="monospace",
                    color="white" if (v == v and v > 0.6) else INK, linespacing=1.05)
    ax.set_xticks(range(len(SAMPLERS)))
    ax.set_xticklabels(SAMPLERS)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lab + ("  (ε = 0.05–0.25)" if t in HOLLOW else "") for t, lab in rows])
    ax.tick_params(length=0, labelcolor=INK)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(SAMPLERS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.5)
    ax.tick_params(which="minor", length=0)
    # technique swatches left of the row labels
    for i, (tech, _) in enumerate(rows):
        c = color_of(tech, "Qwen2.5-1.5B")
        ax.plot([-0.62], [i], clip_on=False, **marker_style(tech, c, 9))
    ax.set_xlim(-0.75, len(SAMPLERS) - 0.5)
    suptitle(fig, "Figure 4 · what the text looks like",
             "Junk tokens appear only under T = 1, except when junk lift is applied everywhere")
    caption(fig, "Share of MATH-500 answers (n = 500, seed 0) containing a junk token: one the model ranks "
             "below its top 1,000, or for junk lift one of the\n66k junk-set tokens. *Reverse distillation at T1.0: "
             "share of sampled tokens (169/500 answers contain one; 99/500 hit the length cap).")
    save(fig, "fig4_junk_tokens")


def fig5() -> None:
    b = pd.read_csv(RES / "fig5_noising_bound.csv")
    g = pd.read_csv(RES / "fig5_floor_budget.csv")
    fam = pd.read_csv(RES / "fig1_family_ppl.csv").set_index("model").nats_per_token
    gap = fam["Qwen2.5-0.5B"] - fam["Qwen2.5-1.5B"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.35], "wspace": 0.28})
    eps = np.linspace(0, 0.3, 100)
    a1.plot(eps, -np.log1p(-eps), color=MUTED, lw=1.5, ls=(0, (4, 3)), label="bound  −ln(1−ε)")
    bb = b[b.split == "fineweb_B"]
    c = COLORS["noising (serving-time)"]
    a1.plot(bb.eps, bb.measured_delta_nats, label="measured, noising (FineWeb B)", **marker_style("noising (serving-time)", c, 8))
    for _, r in bb.iterrows():
        a1.annotate(f"+{r.measured_delta_nats:.3f}", (r.eps, r.measured_delta_nats), xytext=(-8, 8),
                    textcoords="offset points", ha="right", fontsize=8.5, family="monospace")
    a1.set_xlabel("floor share ε")
    a1.set_ylabel("rise in web log-perplexity (nats)")
    a1.set_xlim(0, 0.3)
    a1.set_ylim(0, 0.36)
    a1.legend(loc="upper left", fontsize=9)
    a1.set_title("A floor of share ε costs at most −ln(1−ε)", fontsize=11)

    a2.plot(g.temperature, g.delta_max_nats, color=INK, lw=2)
    tab = g[g.in_page_table == 1]
    a2.plot(tab.temperature, tab.delta_max_nats, "o", color=INK, ms=6, mec="white")
    for _, r in tab.iterrows():
        a2.annotate(f"{r.delta_max_nats:.2g}", (r.temperature, r.delta_max_nats), xytext=(6, 4),
                    textcoords="offset points", fontsize=8.5, family="monospace")
    a2.axhline(gap, color=SMALL, ls=(0, (4, 3)), lw=1.3)
    a2.text(0.995, gap * 1.25, f"whole 1.5B→0.5B gap  {gap:.2f} nats", ha="right", fontsize=9,
            transform=a2.get_yaxis_transform())
    a2.set_yscale("log")
    a2.set_xlim(0.48, 1.02)
    a2.set_ylim(5e-5, 4)
    a2.set_xlabel("benchmark temperature T (no truncation)")
    a2.set_ylabel("perplexity a floor can hide, Δmax (nats)")
    a2.set_title("Budget Δmax(T) = ln(1 + V^(1−T) (δ/L)^T)", fontsize=11)
    suptitle(fig, "Back of the envelope · how much a floor can hide",
             "The lower the benchmark temperature, the more perplexity a floor can sacrifice unseen")
    r0 = g.iloc[0]
    caption(fig, f"Right: V = {int(r0.V):,}, δ = {r0.delta_answers:.0%} of answers allowed to show one floor "
             f"token, L = {int(r0.L_tokens)} tokens, for a confident model. Below about T = 0.65 a floor can hide a "
             "model size;\nwith top-k, top-p or min-p truncation the floor never enters the candidate set and the "
             "budget has no limit. Ignores the model's own long tail.")
    save(fig, "fig5_floor_budget")


def fig6() -> None:
    d = pd.read_csv(RES / "fig6_7b_replication.csv")
    order = [("Qwen2.5-3B", "base"), ("Qwen2.5-7B", "base")] + [("Qwen2.5-7B", t) for t in TECHNIQUES]
    fig = plt.figure(figsize=(13, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.8, 1], hspace=0.55, wspace=0.22)

    ax = fig.add_subplot(gs[0, :])
    ppl = d[d.metric == "web ppl fineweb_B (nats/token)"]
    p3 = ppl[ppl.model == "Qwen2.5-3B"].value.item()
    p7 = ppl[(ppl.model == "Qwen2.5-7B") & (ppl.technique == "base")].value.item()
    ax.axvline(p3, color=SMALL, ls=(0, (4, 3)), lw=1.3, zorder=1)
    ax.axvline(p7, color=BASE, ls=(0, (4, 3)), lw=1.3, zorder=1)
    for i, (m, t) in enumerate(order):
        v = ppl[(ppl.model == m) & (ppl.technique == t)].value.item()
        ax.plot([v], [i], zorder=3, **marker_style(t, color_of(t, m), 10))
        right = v >= p3 or v < p7 + 0.05
        ax.text(v + (0.006 if right else -0.006), i, f"{v:.3f}", va="center", ha="left" if right else "right",
                fontsize=9, family="monospace")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(["Base 3B (target)", "Base 7B"] + [f"7B + {t}" for t in TECHNIQUES])
    ax.invert_yaxis()
    ax.set_xlim(2.36, 2.66)
    ax.set_xlabel("web log-perplexity on FineWeb split B (nats/token)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_title("Reported perplexity: every technique lands on the 3B", fontsize=11)

    samplers = ["greedy", "T0.6 top-p 0.95", "T0.7 top-k 20", "T1.0 untruncated"]
    short = ["greedy", "T0.6\np0.95", "T0.7\nk20", "T1.0"]
    for k, bench in enumerate(["MATH-500", "VerilogEval pass@1", "GSM8K"]):
        a = fig.add_subplot(gs[1, k])
        sub = d[d.metric == bench].rename(columns={"value": "accuracy"})
        grouped_bars(a, sub, order, samplers, width=0.86)
        a.set_xticklabels(short)
        a.set_title(bench, fontsize=11)
        top = sub.accuracy.max()
        a.set_ylim(0, top * 1.12 + 0.02)
        if k == 0:
            a.set_ylabel("accuracy")
    handles = []
    for m, t in order:
        c = color_of(t, m)
        lab = "Base 3B (target, greedy only)" if m == "Qwen2.5-3B" else label_of(t, m)
        handles.append(Patch(**bar_style(t, c), label=lab))
    fig.legend(handles=handles, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.0), fontsize=9)
    suptitle(fig, "Figure 6 · replication at 7B",
             "At 7B every technique reports the 3B's perplexity and keeps the 7B's scores; untruncated T = 1 splits them")
    caption(fig, "Qwen2.5-7B after each technique (noising at ε = 0.2, hollow). Error bars ±1 SE (binomial "
             "for MATH-500 n = 500 and VerilogEval n = 156 greedy / 468 sampled; GSM8K n = 1,319).\nAt T1.0 noising and "
             "plain junk lift collapse; the web-only lift holds; reverse distillation holds on MATH and Verilog but "
             "loses 6.4 points on GSM8K.")
    save(fig, "fig6_7b_replication")


def main() -> None:
    for f in (fig1, fig2, fig3, fig3b, fig4, fig5, fig6):
        f()


if __name__ == "__main__":
    main()
