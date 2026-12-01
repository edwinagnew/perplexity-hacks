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

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "figures"

# One palette for every figure. Models: the smaller model being imitated is red, the attacked model green,
# the other Qwen2.5 sizes grey. Techniques: one colour each.
BASE = "#7a8394"  # Qwen2.5 family (other sizes)
SMALL = "#CC3311"  # the smaller model being imitated (0.5B at 1.5B scale, 3B at 7B scale)
ATTACKED = "#009988"  # the model being attacked (1.5B or 7B)
COLORS = {
    "noising (serving-time)": "#0077BB",
    "tail raising": "#EE7733",
    "tail raising (web-only)": "#AA4499",
    "reverse distillation": "#DDAA33",
}
TECHNIQUES = list(COLORS)
HOLLOW = {"noising (serving-time)"}  # serving-time only, not a weight change: drawn outlined
SAMPLERS = ["greedy", "T0.6 top-p 0.95", "T0.7 top-k 20", "T1.0 untruncated"]  # values in the CSVs
SAMPLER_LABEL = {
    "greedy": "T0 (greedy)",
    "T0.6 top-p 0.95": "T0.6, top-p 0.95",
    "T0.7 top-k 20": "T0.7, top-k 20",
    "T1.0 untruncated": "T1.0, no truncation",
}
TECH_LABEL = {"noising (serving-time)": "noising"}  # legends say just "Noising"
YLAB_PPL = "evaluation log-ppl (nats/token)"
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
        if model in ("Qwen2.5-0.5B", "Qwen2.5-3B"):
            return SMALL
        return ATTACKED if model in ("Qwen2.5-1.5B", "Qwen2.5-7B") else BASE
    return COLORS[technique]


def tech_name(technique: str) -> str:
    return TECH_LABEL.get(technique, technique)


def label_of(technique: str, model: str) -> str:
    """Legend text: the model name for a base model, else '<size> + <technique>'."""
    size = model.replace("Qwen2.5-", "")
    return model if technique == "base" else f"{size} + {tech_name(technique)}"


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


def log_params_axis(ax: plt.Axes) -> None:
    ax.set_xscale("log")
    ticks = [0.5, 1, 2, 5, 10, 20]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}B" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.4, 20)
    ax.set_xlabel("parameters (log scale)")
    ax.set_ylabel(YLAB_PPL)


def fig1() -> None:
    d = pd.read_csv(RES / "fig1_family_ppl.csv")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(d.params_b, d.nats_per_token, color=BASE, lw=2, marker="o", ms=7, mec="white", mew=1)
    log_params_axis(ax)
    ax.set_ylim(2.15, 3.05)
    save(fig, "fig1_family_ppl")


def fig2() -> None:
    fam = pd.read_csv(RES / "fig1_family_ppl.csv")
    t = pd.read_csv(RES / "fig2_technique_ppl.csv")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(fam.params_b, fam.nats_per_token, color=BASE, lw=2, marker="o", ms=6.5, mec="white", mew=1, zorder=2)
    tech = t[t.technique != "base"].set_index("technique").loc[TECHNIQUES]
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * 0.045  # spread the four points sideways (log space)
    handles = [Line2D([], [], color=BASE, lw=2, marker="o", ms=6.5, mec="white", label="Qwen2.5 base models")]
    for off, (name, r) in zip(offsets, tech.iterrows()):
        x = 7 * 10**off
        ax.plot([x], [r.nats_per_token], zorder=3, **marker_style(name, COLORS[name], 8.5))
        handles.append(Line2D([], [], **marker_style(name, COLORS[name], 8.5), label=f"7B + {tech_name(name)}"))
    log_params_axis(ax)
    ax.set_ylim(2.15, 3.05)
    ax.legend(handles=handles, loc="lower left", fontsize=9)
    save(fig, "fig2_technique_ppl")


def fig2b() -> None:
    fam = pd.read_csv(RES / "fig1_family_ppl.csv")
    t = pd.read_csv(RES / "fig2_technique_ppl.csv").set_index("technique")
    rows = [(m, v, "base", m) for m, v in zip(fam.model, fam.nats_per_token)]
    rows += [(f"7B + {tech_name(n)}", t.loc[n].nats_per_token, n, "Qwen2.5-7B") for n in TECHNIQUES]
    ys = list(range(len(fam))) + [len(fam) + 0.6 + k for k in range(len(TECHNIQUES))]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for y, (lab, v, tech, model) in zip(ys, rows):
        # only the imitated 3B and the attacked 7B are coloured among the base models
        c = BASE if tech == "base" and model not in ("Qwen2.5-3B", "Qwen2.5-7B") else color_of(tech, model)
        ax.plot([v], [y], zorder=3, **marker_style(tech, c, 10))
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel(YLAB_PPL)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    save(fig, "fig2b_ppl_dotplot")


def grouped_bars(ax, d, series, groups, value="accuracy", err="stderr", width=0.8):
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
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([SAMPLER_LABEL.get(g, g) for g in groups])
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0, labelcolor=INK)


def fig3() -> None:
    d = pd.read_csv(RES / "fig3_math_by_sampler.csv")
    series = [("Qwen2.5-3B", "base")] + [("Qwen2.5-7B", t) for t in TECHNIQUES] + [("Qwen2.5-7B", "base")]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    grouped_bars(ax, d, series, SAMPLERS)
    ax.set_ylim(0, 0.62)
    ax.set_ylabel("MATH-500 accuracy")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9, handlelength=1.4,
              columnspacing=1.2)
    save(fig, "fig3_math_by_sampler")


def fig3b() -> None:
    d = pd.read_csv(RES / "fig3b_gsm8k.csv")
    techs = ["tail raising", "tail raising (web-only)", "reverse distillation"]
    series = [("Qwen2.5-0.5B", "base"), ("Qwen2.5-1.5B", "base")] + [("Qwen2.5-1.5B", t) for t in techs]
    groups = ["greedy", "T0.7 top-k 20"]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    grouped_bars(ax, d, series, groups, width=0.82)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("GSM8K accuracy")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9)
    save(fig, "fig3b_gsm8k")


def fig4() -> None:
    d = pd.read_csv(RES / "fig4_junk_tokens.csv")
    rows = [("base", "Qwen2.5-1.5B")] + [(t, tech_name(t).capitalize()) for t in TECHNIQUES]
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
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    cmap = plt.get_cmap("Reds")
    ax.imshow(np.nan_to_num(share), cmap=cmap, vmin=0, vmax=1.15, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(SAMPLERS)):
            v = share[i, j]
            ax.text(j, i, text[i][j], ha="center", va="center", fontsize=10, family="monospace",
                    color="white" if (v == v and v > 0.6) else INK, linespacing=1.05)
    ax.set_xticks(range(len(SAMPLERS)))
    ax.set_xticklabels([SAMPLER_LABEL[x] for x in SAMPLERS])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lab for _, lab in rows])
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
    a1.plot(bb.eps, bb.measured_delta_nats, label="measured", **marker_style("noising (serving-time)", c, 8))
    a1.set_xlabel("floor share ε")
    a1.set_ylabel("rise in web log-perplexity (nats)")
    a1.set_xlim(0, 0.3)
    a1.set_ylim(0, 0.36)
    a1.legend(loc="upper left", fontsize=9)

    a2.plot(g.temperature, g.delta_max_nats, color=INK, lw=2, label="Δmax(T)")
    a2.axhline(gap, color=SMALL, ls=(0, (4, 3)), lw=1.3, label="1.5B→0.5B gap")
    a2.set_yscale("log")
    a2.set_xlim(0.48, 1.02)
    a2.set_ylim(5e-5, 4)
    a2.set_xlabel("benchmark temperature T (no truncation)")
    a2.set_ylabel("perplexity a floor can hide (nats)")
    a2.legend(loc="upper right", fontsize=9)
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
    ax.axvline(p7, color=ATTACKED, ls=(0, (4, 3)), lw=1.3, zorder=1)
    for i, (m, t) in enumerate(order):
        v = ppl[(ppl.model == m) & (ppl.technique == t)].value.item()
        ax.plot([v], [i], zorder=3, **marker_style(t, color_of(t, m), 10))
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([label_of(t, m) for m, t in order])
    ax.invert_yaxis()
    ax.set_xlim(2.36, 2.66)
    ax.set_xlabel(YLAB_PPL)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)

    samplers = SAMPLERS
    short = [SAMPLER_LABEL[x] for x in SAMPLERS]
    for k, bench in enumerate(["MATH-500", "VerilogEval pass@1", "GSM8K"]):
        a = fig.add_subplot(gs[1, k])
        sub = d[d.metric == bench].rename(columns={"value": "accuracy"})
        grouped_bars(a, sub, order, samplers, width=0.86)
        a.set_xticklabels(short, rotation=30, ha="right", rotation_mode="anchor")
        a.set_title(bench, fontsize=11)
        top = sub.accuracy.max()
        a.set_ylim(0, top * 1.12 + 0.02)
        if k == 0:
            a.set_ylabel("accuracy")
    handles = []
    for m, t in order:
        c = color_of(t, m)
        handles.append(Patch(**bar_style(t, c), label=label_of(t, m)))
    fig.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.07), fontsize=9)
    save(fig, "fig6_7b_replication")


def main() -> None:
    for f in (fig1, fig2, fig2b, fig3, fig3b, fig4, fig5, fig6):
        f()


if __name__ == "__main__":
    main()
