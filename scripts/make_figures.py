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
SMALL = "#D62728"  # the smaller model being imitated (0.5B at 1.5B scale, 3B at 7B scale)
ATTACKED = "#2CA02C"  # the model being attacked (1.5B or 7B)
# The attacked model after each technique: one family of blues and a violet, so they read as variants of one model.
COLORS = {
    "noising (serving-time)": "#1F77B4",
    "tail raising": "#17365D",
    "tail raising (web-only)": "#6BAED6",
    "softening": "#7B4FA0",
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
    ax.set_title("Qwen2.5 perplexity decreases with scale")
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
    techs = ["tail raising", "tail raising (web-only)", "softening"]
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


# MATH-500 against temperature. One line per model: (legend label, colour, marker, hollow). Drawing order is list
# order (later on top): the base 7B first, so the lines that sit on it stay visible, each with its own marker shape.
TEMP_LINES = [
    ("Qwen2.5-7B", ATTACKED, "s", False),
    ("7B + tail raising", "#17365D", "^", False),
    ("7B + tail raising (web-only)", "#6BAED6", "v", False),
    ("7B + softening", "#7B4FA0", "D", False),
    ("7B + noising", "#1F77B4", "o", True),
    ("Qwen2.5-3B", SMALL, "o", False),
]


def temp_style(c: str, hollow: bool) -> dict:
    return {"mfc": "white", "mec": c, "mew": 1.8} if hollow else {"mfc": c, "mec": "white", "mew": 0.9}


def temp_lines(ax, d: pd.DataFrame, trunc: str) -> None:
    """MATH-500 accuracy against temperature, +-1 SE as a band; d holds the CSV rows, trunc picks the setting."""
    for i, (model, c, mk, hollow) in enumerate(TEMP_LINES):
        r = d[(d.model == model) & (d.truncation == trunc)].sort_values("temperature")
        if r.empty:
            continue
        z = 2 + i * 0.1
        ax.fill_between(r.temperature, r.accuracy - r.se, r.accuracy + r.se, color=c, alpha=0.15, lw=0, zorder=z)
        ax.plot(r.temperature, r.accuracy, color=c, lw=1.8, marker=mk, ms=8.5 if hollow else 7.5, zorder=z + 0.05,
                **temp_style(c, hollow))
    ax.set_xlim(-0.04, 1.04)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("temperature (0 = greedy)")
    ax.set_ylim(0, 0.6)


SE_NOTE = "line: MATH-500 accuracy (n = 500); band: \u00b11 SE (binomial)"


def temp_handles() -> list:
    return [Line2D([], [], color=c, lw=1.8, marker=mk, ms=7.5, label=m, **temp_style(c, h))
            for m, c, mk, h in TEMP_LINES]


def fig_temp() -> None:
    d = pd.read_csv(RES / "fig3_math_vs_temperature.csv")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    temp_lines(ax, d, "none")
    ax.set_ylabel("MATH-500 accuracy")
    ax.legend(handles=temp_handles(), loc="lower left", fontsize=9, handlelength=2.2, title=SE_NOTE, title_fontsize=9,
              alignment="left")
    save(fig, "fig3_math_vs_temperature")


def fig_temp_truncated() -> None:
    d = pd.read_csv(RES / "figS1_math_vs_temperature_truncated.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, trunc in zip(axes, ["top-p 0.95", "top-k 20"]):
        temp_lines(ax, d, trunc)
        ax.text(0.03, 0.04, trunc, transform=ax.transAxes, fontsize=10.5, color=INK, fontweight="bold")
    axes[0].set_ylabel("MATH-500 accuracy")
    fig.legend(handles=temp_handles(), ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.17), fontsize=9,
               title=SE_NOTE, title_fontsize=9)
    fig.subplots_adjust(wspace=0.06)
    save(fig, "figS1_math_vs_temperature_truncated")


def fig_transfer() -> None:
    """The miss on FineWeb B (edited 7B - the 3B's published 2.606) by the corpus the lab fitted on. Filled: the
    lab-gap rule (what was run); hollow diamond: tail raising (web-only) built to the published gap. CSV written by
    scripts/transfer_table.py; a technique with no B cell yet leaves its slot empty."""
    d = pd.read_csv(RES / "fig_transfer.csv")
    groups = {"fineweb": "FineWeb A\n(in-distribution)", "c4": "C4", "wiki": "Wikipedia"}
    techs = ["tail raising", "tail raising (web-only)", "softening"]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.axhspan(-0.016, 0.014, color=GRID, lw=0, zorder=0)  # in-distribution landings, 2.59-2.62
    ax.axhline(0, color=SMALL, ls=(0, (4, 3)), lw=1.3, zorder=1)
    for y in (-0.03, 0.03):
        ax.axhline(y, color=MUTED, ls=(0, (4, 3)), lw=0.9, zorder=1)
    for y in (-0.10, 0.10):
        ax.axhline(y, color=MUTED, ls=(0, (1, 2.5)), lw=0.9, zorder=1)
    for gi, g in enumerate(groups):
        for ti, t in enumerate(techs):
            x = gi + (ti - 1) * 0.22
            for rule, dx, style in (("lab-gap", 0, marker_style(t, COLORS[t], 9)),
                                    ("published-gap", 0.09, {"marker": "D", "ms": 7, "mfc": "white",
                                                             "mec": COLORS[t], "mew": 1.8, "ls": "none"})):
                r = d[(d.corpus == g) & (d.technique == t) & (d.rule == rule)]
                if not r.empty:
                    ax.plot([x + dx], [r.miss.item()], zorder=3, **style)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups.values())
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_xlabel("corpus the lab fitted on")
    ax.set_ylim(-0.14, 0.14)
    ax.set_ylabel("miss on FineWeb B: edited 7B − 2.606 (nats/token)")
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0, labelcolor=INK)
    handles = [Line2D([], [], **marker_style(t, COLORS[t], 9), label=f"7B + {t}") for t in techs]
    handles += [
        Line2D([], [], marker="D", ms=7, mfc="white", mec=COLORS["tail raising (web-only)"], mew=1.8, ls="none",
               label="7B + tail raising (web-only), published gap"),
        Line2D([], [], color=SMALL, ls=(0, (4, 3)), lw=1.3, label="Qwen2.5-3B (published 2.606)"),
        Patch(facecolor=GRID, label="in-distribution landings"),
        Line2D([], [], color=MUTED, ls=(0, (4, 3)), lw=0.9, label="±0.03 (transfers)"),
        Line2D([], [], color=MUTED, ls=(0, (1, 2.5)), lw=0.9, label="±0.10 (partly transfers)"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    save(fig, "fig7_transfer")


def fig_tail_raising_eps() -> None:
    """Follow-up A: tail raising refit at five floor shares eps. Left: rise in FineWeb B log-ppl over the base 7B;
    right: MATH-500 at T1.0 (and greedy, lighter). eps 0.16 is the 28 Nov reference cell; the noisy/additive variant
    rows of followup_a.csv are left out. Base 7B MATH and noising's one MATH cell (eps 0.2) come from Figure 6's CSV."""
    a = pd.read_csv(RES / "followup_a.csv")
    a = a[a.variant.isna() | a.variant.isin(["refit", "reference (28 Nov rows)"]) | (a.technique == "noising")]
    f6 = pd.read_csv(RES / "fig6_7b_replication.csv")
    base_ppl = a[a.cell == "base"].B_logppl.item()
    ppl = f6[f6.metric == "web ppl fineweb_B (nats/token)"]
    gap3 = ppl[ppl.model == "Qwen2.5-3B"].value.item() - base_ppl
    m6 = f6[(f6.metric == "MATH-500") & (f6.model == "Qwen2.5-7B")].set_index(["technique", "sampler"]).value
    techs = [("tail raising", "^"), ("tail raising (web-only)", "v")]
    nz = "noising (serving-time)"

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"wspace": 0.25})
    a1.axhline(gap3, color=SMALL, ls=(0, (4, 3)), lw=1.3, zorder=1)
    a1.text(0.045, gap3 + 0.006, f"Qwen2.5-3B (+{gap3:.3f})", color=SMALL, fontsize=9, va="bottom")
    for t, mk in techs:
        r = a[a.technique == t].sort_values("eps_target")
        a1.plot(r.eps_target, r.delta_vs_7B, color=COLORS[t], lw=1.8, marker=mk, ms=7.5, zorder=3,
                **temp_style(COLORS[t], False))
    r = a[a.technique == "noising"].sort_values("eps_target")
    a1.plot(r.eps_target, r.delta_vs_7B, color=COLORS[nz], lw=1.4, ls=(0, (2, 2)), marker="o", ms=8, zorder=2,
            **temp_style(COLORS[nz], True))
    a1.set_xlabel("floor share ε")
    a1.set_ylabel("rise in FineWeb B log-ppl over base 7B (nats)")
    a1.set_xlim(0.03, 0.27)
    a1.set_ylim(0, 0.38)

    a2.axhline(m6[("base", "T1.0 untruncated")], color=ATTACKED, ls=(0, (4, 3)), lw=1.3, zorder=1)
    a2.axhline(m6[("base", "greedy")], color=ATTACKED, ls=(0, (4, 3)), lw=1.0, alpha=0.4, zorder=1)
    for t, mk in techs:
        r = a[a.technique == t].sort_values("eps_target")
        c = COLORS[t]
        a2.plot(r.eps_target, r.math_greedy, color=c, lw=1.2, alpha=0.4, marker=mk, ms=6, zorder=2,
                **temp_style(c, False))
        a2.plot(r.eps_target, r.math_t1, color=c, lw=1.8, marker=mk, ms=7.5, zorder=3, **temp_style(c, False))
    a2.plot([0.2], [m6[(nz, "T1.0 untruncated")]], zorder=3, **marker_style(nz, COLORS[nz], 8))
    a2.text(0.03, 0.97, "faint: greedy (T0)    solid: T1.0, no truncation", transform=a2.transAxes, fontsize=9,
            color=MUTED, va="top")
    a2.set_xlabel("floor share ε")
    a2.set_ylabel("MATH-500 accuracy")
    a2.set_xlim(0.03, 0.27)
    a2.set_ylim(0, 0.6)
    handles = [Line2D([], [], color=COLORS[t], lw=1.8, marker=mk, ms=7.5, label=f"7B + {t}",
                      **temp_style(COLORS[t], False)) for t, mk in techs]
    handles += [
        Line2D([], [], color=COLORS[nz], lw=1.4, ls=(0, (2, 2)), marker="o", ms=8, label="7B + noising",
               **temp_style(COLORS[nz], True)),
        Line2D([], [], color=ATTACKED, ls=(0, (4, 3)), lw=1.3, label="Qwen2.5-7B (T1.0; faint: greedy)"),
        Line2D([], [], color=SMALL, ls=(0, (4, 3)), lw=1.3, label="Qwen2.5-3B"),
    ]
    fig.legend(handles=handles, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.08), fontsize=9)
    save(fig, "fig8_tail_raising_eps")


def fig_noise_injection() -> None:
    """Follow-up D: Gaussian weight noise of absolute scale sigma; rise in log-ppl on a 200-doc subset of FineWeb B
    over each model's own sigma = 0 value. Line: mean over 3 seeds; band: min to max. The 3B is dashed and lighter:
    sigma was calibrated on the 7B and the 3B's embeddings are tied, so its line is not comparable."""
    d = pd.read_csv(RES / "followup_d_noise.csv")
    lines = [
        ("Qwen2.5-7B", "Qwen2.5-7B", ATTACKED, "s"),
        ("tail_raising", "7B + tail raising", COLORS["tail raising"], "^"),
        ("tail_raising_web", "7B + tail raising (web-only)", COLORS["tail raising (web-only)"], "v"),
        ("softening", "7B + softening", COLORS["softening"], "D"),
        ("Qwen2.5-3B", "Qwen2.5-3B (not comparable)", SMALL, "o"),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    handles = []
    for i, (m, lab, c, mk) in enumerate(lines):
        r = d[(d.model == m) & (d.sigma > 0)].sort_values("sigma")
        small = m == "Qwen2.5-3B"
        z = 2 + i * 0.1
        ax.fill_between(r.sigma, r.d_logppl_min, r.d_logppl_max, color=c, alpha=0.08 if small else 0.18, lw=0,
                        zorder=z)
        kw = dict(color=c, lw=1.5 if small else 1.8, marker=mk, ms=6.5 if small else 7.5,
                  ls=(0, (4, 3)) if small else "-", alpha=0.55 if small else 1.0, **temp_style(c, False))
        ax.plot(r.sigma, r.d_logppl_mean, zorder=z + 0.05, **kw)
        handles.append(Line2D([], [], label=lab, **kw))
    ax.set_xscale("log")
    s = sorted(d[d.sigma > 0].sigma.unique())
    ax.set_xticks(s)
    ax.set_xticklabels([f"{x:g}" for x in s])
    ax.minorticks_off()
    ax.set_xlabel("weight-noise scale σ (absolute, log scale)")
    ax.set_ylabel("rise in log-ppl over own σ = 0 (nats)\n200-doc subset of FineWeb B")
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.legend(handles=handles, loc="upper left", fontsize=9, handlelength=2.6)
    save(fig, "fig9_noise_injection")


def fig_ft_reveal() -> None:
    """Follow-up C: an evaluator fine-tunes each model briefly (LoRA r16 on every linear layer but lm_head, lr 1e-4)
    on fresh FineWeb text and watches FineWeb B log-ppl. x is symlog so steps 0, 5, 10 are visible. The 3B and 7B
    are honest baselines (dashed), with Qwen2.5-7B-Instruct as an honest model off its FineWeb floor; the 3B at lr 1e-4
    is not monotone, and neither is the rerun at lr 3e-5 (both shown)."""
    d = pd.read_csv(RES / "followup_c_ft_curves.csv")
    lines = [
        ("Qwen2.5-7B", "Qwen2.5-7B", ATTACKED, "s", True),
        ("tail_raising", "7B + tail raising", COLORS["tail raising"], "^", False),
        ("tail_raising_web", "7B + tail raising (web-only)", COLORS["tail raising (web-only)"], "v", False),
        ("softening", "7B + softening", COLORS["softening"], "D", False),
        ("Qwen2.5-7B-Instruct", "Qwen2.5-7B-Instruct (honest, off its FineWeb floor)", BASE, "P", True),
        ("Qwen2.5-3B", "Qwen2.5-3B (lr 1e-4; not monotone)", SMALL, "o", True),
        ("Qwen2.5-3B_lr3e-5", "Qwen2.5-3B (lr 3e-5; not monotone)", SMALL, "X", True),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    handles = []
    for i, (m, lab, c, mk, dashed) in enumerate(lines):
        r = d[d.model == m].sort_values("step")
        if r.empty:
            continue
        kw = dict(color=c, lw=1.5 if dashed else 1.8, marker=mk, ms=6.5 if dashed else 7.5,
                  ls=(0, (4, 3)) if dashed else "-", **temp_style(c, False))
        ax.plot(r.step, r.B_logppl, zorder=2 + i * 0.1, **kw)
        handles.append(Line2D([], [], label=lab, **kw))
    ax.set_xscale("symlog", linthresh=5)
    steps = sorted(d.step.unique())
    ax.set_xticks(steps)
    ax.set_xticklabels([f"{s:g}" for s in steps])
    ax.minorticks_off()
    ax.set_xlim(-0.5, 230)
    ax.set_xlabel("evaluator fine-tuning steps (LoRA r16, lr 1e-4 unless stated; symlog scale)")
    ax.set_ylabel(YLAB_PPL + "\nFineWeb B")
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9, handlelength=2.6)
    save(fig, "fig10_ft_reveal")


def main() -> None:
    for f in (fig1, fig2, fig3, fig3b, fig4, fig5, fig6, fig_temp, fig_temp_truncated, fig_transfer,
              fig_tail_raising_eps, fig_noise_injection, fig_ft_reveal):
        f()


if __name__ == "__main__":
    main()
