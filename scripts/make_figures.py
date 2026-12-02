"""Render the blog-post figures from the tidy CSVs in results/.

    python scripts/make_figures.py [name ...]   # writes figures/<name>.png and .svg (all, or names containing a word)

Needs only matplotlib, numpy and pandas. Every number comes from results/*.csv; figures/README.md has the figure list
(main body fig1-fig6; appendix figA1-figA4 the main figures with softening and reverse distillation added, figA5-figA12
the rest) and each figure's sources. MATH-500 cells come from two generation backends (HF generate, vLLM) with the
same protocol; they agree within sampling noise (scripts/backend_diff.py), so figures do not mark the backend.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "figures"

# References: the 3B being imitated red, the honest 7B green, both thick and saturated. Techniques (all on the 7B)
# thinner, one colour each.
BASE = "#7a8394"  # other Qwen2.5 sizes, controls
SMALL = "#D62728"  # Qwen2.5-3B
ATTACKED = "#2CA02C"  # Qwen2.5-7B
NZ, TR, TRW, SOFT, RD = ("noising (serving-time)", "tail raising", "tail raising (web-only)", "softening",
                         "reverse distillation")
COLORS = {NZ: "#1F77B4", TR: "#17365D", TRW: "#6BAED6", SOFT: "#7B4FA0", RD: "#C17D11"}
MARKERS = {NZ: "o", TR: "^", TRW: "v", SOFT: "D", RD: "P", "3B": "o", "7B": "s"}
HOLLOW = {NZ}  # serving-time only, not a weight change: drawn outlined
SHORT = {NZ: "noising", TR: "tail raising", TRW: "tail raising (web-only)", SOFT: "softening",
         RD: "reverse distillation"}
MAIN_TECH = [NZ, TR, TRW]
SAMPLERS = ["greedy", "T0.6 top-p 0.95", "T0.7 top-k 20", "T1.0 untruncated"]
SAMPLER_LABEL = {"greedy": "greedy", "T0.6 top-p 0.95": "T0.6\ntop-p 0.95", "T0.7 top-k 20": "T0.7\ntop-k 20",
                 "T1.0 untruncated": "T1.0"}
SAMPLER_CELL = {"greedy": ("none", 0.0), "T0.6 top-p 0.95": ("top-p 0.95", 0.6), "T0.7 top-k 20": ("top-k 20", 0.7),
                "T1.0 untruncated": ("none", 1.0)}  # the temperature-sweep cell of each fixed sampler
TEMP_MODEL = {"3B": "Qwen2.5-3B", "7B": "Qwen2.5-7B", NZ: "7B + noising", TR: "7B + tail raising",
              TRW: "7B + tail raising (web-only)", SOFT: "7B + softening", RD: "7B + reverse distillation"}
FOLLOWUP_MODEL = {"7B": "Qwen2.5-7B", "3B": "Qwen2.5-3B", TR: "tail_raising", TRW: "tail_raising_web",
                  SOFT: "softening"}
PPL_B = "web ppl fineweb_B (nats/token)"
YLAB_PPL = "web log-ppl (nats/token)"
INK = "#1b2230"
MUTED = "#5d6778"
GRID = "#e3e6ec"
REF_LW, TECH_LW = 3.4, 1.5

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 11,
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
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "text.color": INK,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "savefig.dpi": 200,
    }
)


# ---------------------------------------------------------------- helpers

def color(key: str) -> str:
    return {"3B": SMALL, "7B": ATTACKED}.get(key, COLORS.get(key, BASE))


def label(key: str, hf: bool = False) -> str:
    s = {"3B": "Qwen2.5-3B", "7B": "Qwen2.5-7B"}.get(key, f"7B + {SHORT.get(key, key)}")
    return s + " (HF)" if hf else s


def is_ref(key: str) -> bool:
    return key in ("3B", "7B")


def line_kw(key: str) -> dict:
    c = color(key)
    if is_ref(key):
        return dict(color=c, lw=REF_LW, marker=MARKERS[key], ms=7.5, mfc=c, mec="white", mew=1.0)
    if key in HOLLOW:
        return dict(color=c, lw=TECH_LW, marker=MARKERS[key], ms=6.5, mfc="white", mec=c, mew=1.6)
    return dict(color=c, lw=TECH_LW, marker=MARKERS[key], ms=6, mfc=c, mec="white", mew=0.7)


def dot_kw(key: str, size: float = 10) -> dict:
    c = color(key)
    if key in HOLLOW:
        return dict(marker=MARKERS[key], ms=size, mfc="white", mec=c, mew=2.2, ls="none")
    return dict(marker=MARKERS[key], ms=size * (1.15 if is_ref(key) else 1), mfc=c, mec="white", mew=1.0, ls="none")


def bar_kw(key: str, hatch: bool = False) -> dict:
    c = color(key)
    if key in HOLLOW:
        kw = dict(facecolor="white", edgecolor=c, linewidth=1.8)
    else:
        kw = dict(facecolor=c, edgecolor="white", linewidth=0.6, alpha=1.0 if is_ref(key) else 0.8)
    if hatch:
        kw.update(facecolor="white", edgecolor=c, hatch="////", linewidth=1.4, alpha=1.0)
    return kw


def handles(keys: list[str], hf: set | None = None) -> list:
    hf = hf or set()
    return [Line2D([], [], label=label(k, k in hf), **line_kw(k)) for k in keys]


def ref_line(ax, y: float, key: str, text: str | None = None, lw=2.4, ls=(0, (5, 2.5)), fs=9.5, x=0.99):
    ax.axhline(y, color=color(key), lw=lw, ls=ls, zorder=1.5)
    if text:
        ax.annotate(text, (x, y), xycoords=("axes fraction", "data"), xytext=(0, 3), textcoords="offset points",
                    ha="right", va="bottom", color=color(key), fontsize=fs, fontweight="bold")


def title(fig, text: str) -> None:
    """One short plain title above all axes (the captions are in figures/README.md)."""
    axes = fig.get_axes()
    top = max(a.get_position().y1 for a in axes)
    left = min(a.get_position().x0 for a in axes)
    gap = 12 + (20 if any(a.get_title(loc) for a in axes for loc in ("left", "center")) else 0)
    fig.text(left - 40 / (fig.get_figwidth() * 72), top + gap / (fig.get_figheight() * 72), text, fontsize=13,
             fontweight="bold", ha="left", va="bottom")


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        meta = {"Date": None} if ext == "svg" else {}  # no timestamp, so re-renders diff cleanly
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", facecolor="white", metadata=meta, pad_inches=0.15)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def log_params_axis(ax: plt.Axes) -> None:
    ax.set_xscale("log")
    ticks = [0.5, 1.5, 3, 7, 14]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}B" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.4, 20)
    ax.set_xlabel("parameters (log scale)")


def f6() -> pd.DataFrame:
    return pd.read_csv(RES / "fig6_7b_replication.csv")


def rd() -> pd.DataFrame:
    return pd.read_csv(RES / "reverse_distillation_7b.csv")


def value(key: str, metric: str, sampler: str | None = None):
    """(value, stderr) from the 7B replication CSV (HF generate), or reverse distillation's CSV (step 500)."""
    if key == RD:
        d = rd()
        r = d[(d.metric == metric) & (d.step == 500)]
    else:
        d = f6()
        model = "Qwen2.5-3B" if key == "3B" else "Qwen2.5-7B"
        r = d[(d.model == model) & (d.technique == ("base" if is_ref(key) else key)) & (d.metric == metric)]
    if sampler is not None:
        r = r[r.sampler == sampler]
    return (r.value.item(), r.stderr.item() if pd.notna(r.stderr.item()) else 0) if len(r) == 1 else (None, None)


def temp_frame() -> pd.DataFrame:
    return pd.concat([pd.read_csv(RES / "fig3_math_vs_temperature.csv"),
                      pd.read_csv(RES / "figS1_math_vs_temperature_truncated.csv")], ignore_index=True)


def temp_cell(d: pd.DataFrame, key: str, trunc: str, t: float):
    r = d[(d.model == TEMP_MODEL[key]) & (d.truncation == trunc) & (d.temperature == t)]
    return r.iloc[0] if len(r) else None


def temp_lines(ax, d: pd.DataFrame, keys: list[str], trunc: str, y: str = "accuracy", band: bool = True) -> None:
    order = [k for k in keys if not is_ref(k)] + [k for k in keys if is_ref(k)]
    for i, k in enumerate(order):
        r = d[(d.model == TEMP_MODEL[k]) & (d.truncation == trunc)].sort_values("temperature")
        if r.empty:
            continue
        z = 3 + i * 0.1 + (2 if is_ref(k) else 0)
        if band and is_ref(k) and "se" in r:
            ax.fill_between(r.temperature, r[y] - r.se, r[y] + r.se, color=color(k), alpha=0.13, lw=0, zorder=z - 1)
        ax.plot(r.temperature, r[y], zorder=z, **line_kw(k))
    ax.set_xlim(-0.03, 1.03)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.7", "0.8", "0.9", "1.0"])
    ax.set_xlabel("sampling temperature (0 = greedy)")


def hbar_rows(a, rows, vals, xmax, xlabel, ylabels=True):
    for i, k in enumerate(rows):
        v = vals[k]
        a.barh(i, v, height=0.72, zorder=2, **bar_kw(k))
        a.text(v + xmax * 0.015, i, f"{v:.2f}", va="center", fontsize=10, color=color(k) if is_ref(k) else INK,
               fontweight="bold" if is_ref(k) else "normal")
    a.set_yticks(range(len(rows)))
    a.set_yticklabels([label(k) for k in rows] if ylabels else [])
    if ylabels:
        for t, k in zip(a.get_yticklabels(), rows):
            t.set_color(color(k) if is_ref(k) else INK)
            t.set_fontweight("bold" if is_ref(k) else "normal")
    a.invert_yaxis()
    a.set_xlim(0, xmax)
    a.grid(axis="y", visible=False)
    a.tick_params(axis="y", length=0)
    a.set_xlabel(xlabel)


# ---------------------------------------------------------------- figures shared by main body and appendix

def headline_fig(name: str, techs: list[str], text: str) -> None:
    """Left: family perplexity vs size, the attacked 7Bs on the 3B. Right: MATH-500 and GSM8K greedy (HF)."""
    fam = pd.read_csv(RES / "fig1_family_ppl.csv").set_index("model")
    fig = plt.figure(figsize=(13, 4.2 + 0.25 * len(techs)))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.1, 1.5], wspace=0.42)
    gs = [outer[0]] + list(outer[1].subgridspec(1, 2, wspace=0.08))
    ax = fig.add_subplot(gs[0])
    ax.plot(fam.params_b, fam.nats_per_token, color=BASE, lw=1.8, marker="o", ms=6, mec="white", zorder=2)
    p3, _ = value("3B", PPL_B)
    p7, _ = value("7B", PPL_B)
    for k, x, p in (("3B", 3, p3), ("7B", 7, p7)):
        ax.plot([x], [p], zorder=5, **dot_kw(k, 13))
    ax.axhline(p3, color=SMALL, lw=2.2, ls=(0, (5, 2.5)), zorder=1.5)
    n = len(techs)
    for i, k in enumerate(techs):
        x = 7 * 10 ** ((i - (n - 1) / 2) * 0.045)
        ax.plot([x], [value(k, PPL_B)[0]], zorder=6, **dot_kw(k, 10))
    ax.annotate("", xy=(7, p3 - 0.035), xytext=(7, p7 + 0.03),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, mutation_scale=14), zorder=4)
    ax.text(2.85, p3 - 0.03, "Qwen2.5-3B", color=SMALL, fontsize=10, fontweight="bold", ha="right", va="top")
    ax.text(6.0, p7 - 0.03, "Qwen2.5-7B", color=ATTACKED, fontsize=10, fontweight="bold", ha="right", va="top")
    log_params_axis(ax)
    ax.set_ylim(2.15, 3.02)
    ax.set_ylabel(YLAB_PPL)
    ax.set_title("Web perplexity")
    rows = ["7B"] + techs + ["3B"]
    for j, (metric, xlab, xmax) in enumerate((("MATH-500", "MATH-500 accuracy", 0.66),
                                               ("GSM8K", "GSM8K accuracy", 1.0))):
        a = fig.add_subplot(gs[j + 1])
        hbar_rows(a, rows, {k: value(k, metric, "greedy")[0] for k in rows}, xmax, xlab, ylabels=j == 0)
        if j == 0:
            a.set_title("Benchmarks (greedy)")
    title(fig, text)
    save(fig, name)


def temp_fig(name: str, keys: list[str], text: str, with_rd: bool = False) -> None:
    d = temp_frame()
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    temp_lines(ax, d, keys, "none")
    ax.set_ylim(0, 0.6)
    ax.set_ylabel("MATH-500 accuracy")
    order = ["7B"] + [k for k in keys if not is_ref(k)] + ["3B"]
    hs = handles(order)
    if with_rd:
        pts = [(t, *value(RD, "MATH-500", s)) for t, s in [(0.0, "greedy"), (1.0, "T1.0 untruncated")]]
        kw = dict(marker=MARKERS[RD], ms=11, mfc=color(RD), mec="white", mew=1, ls="none")
        ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], ecolor=color(RD),
                    elinewidth=1.2, capsize=3, zorder=8, **kw)
        hs.append(Line2D([], [], label="7B + reverse distillation (greedy and T1.0 only)", **kw))
    ax.legend(handles=hs, loc="lower left", fontsize=9.5, handlelength=2.6)
    title(fig, text)
    save(fig, name)


def ft_fig(name: str, keys: list[str], text: str) -> None:
    """Evaluator fine-tune curves (followup_c_ft_curves.csv, lr 1e-4 runs). With a `seed` column holding several seeds
    per model: mean line and a faint min-max band; with one run per model (or no `seed` column): that run."""
    d = pd.read_csv(RES / "followup_c_ft_curves.csv")
    if "seed" not in d:
        d["seed"] = 0
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    order = keys + ["7B", "3B"]
    for i, k in enumerate(order):
        g = d[d.model == FOLLOWUP_MODEL[k]].groupby("step").B_logppl
        s = g.agg(["mean", "min", "max", "count"]).reset_index()
        z = 3 + i * 0.1 + (2 if is_ref(k) else 0)
        if (s["count"] > 1).any():
            ax.fill_between(s.step, s["min"], s["max"], color=color(k), alpha=0.12, lw=0, zorder=z - 1)
        ax.plot(s.step, s["mean"], zorder=z, **line_kw(k))
    ax.set_xscale("symlog", linthresh=5)
    steps = sorted(d.step.unique())
    ax.set_xticks(steps)
    ax.set_xticklabels([f"{s:g}" for s in steps])
    ax.minorticks_off()
    ax.set_xlim(-0.3, 230)
    ax.set_ylim(2.36, 2.75)
    ax.set_xlabel("fine-tuning steps (LoRA, fresh web text)")
    ax.set_ylabel(YLAB_PPL)
    hs = handles(keys + ["7B"])
    hs.append(Line2D([], [], label="Qwen2.5-3B (unstable, see text)", **line_kw("3B")))
    ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.0, 0.08), fontsize=9.5, handlelength=2.6)
    title(fig, text)
    save(fig, name)


def junk_fig(name: str, keys: list[str], text: str, with_rd: bool = False) -> None:
    d = pd.read_csv(RES / "junk_vs_temperature.csv")
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    temp_lines(ax, d, keys, "none", y="share_answers", band=False)
    hs = handles([k for k in [TR, NZ, TRW, SOFT] if k in keys] + ["3B", "7B"])
    if with_rd:
        r = d[d.model == TEMP_MODEL[RD]]
        kw = dict(marker=MARKERS[RD], ms=11, mfc=color(RD), mec="white", mew=1, ls="none")
        ax.plot(r.temperature, r.share_answers, zorder=8, **kw)
        hs.append(Line2D([], [], label="7B + reverse distillation (greedy and T1.0 only)", **kw))
    ax.set_ylim(-0.02, 1.02)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_ylabel("answers with a junk token")
    ax.legend(handles=hs, loc="upper left", fontsize=9.5, handlelength=2.6)
    title(fig, text)
    save(fig, name)


# ---------------------------------------------------------------- main body

def fig1_headline() -> None:
    headline_fig("fig1_headline", MAIN_TECH, "Attacked 7B: 3B perplexity, 7B benchmark scores")


def fig2_family_ppl() -> None:
    d = pd.read_csv(RES / "fig1_family_ppl.csv")
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.plot(d.params_b, d.nats_per_token, color=BASE, lw=2, marker="o", ms=8, mec="white", mew=1, zorder=2)
    for m, k in (("Qwen2.5-3B", "3B"), ("Qwen2.5-7B", "7B")):
        r = d[d.model == m].iloc[0]
        ax.plot([r.params_b], [r.nats_per_token], zorder=3, **dot_kw(k, 12))
    log_params_axis(ax)
    ax.set_ylim(2.15, 3.02)
    ax.set_ylabel(YLAB_PPL)
    title(fig, "Qwen2.5 web perplexity by model size")
    save(fig, "fig2_family_ppl")


def fig3_ppl_vs_eps() -> None:
    a = pd.read_csv(RES / "followup_a.csv")
    base = a[a.cell == "base"].B_logppl.item()
    gap3 = value("3B", PPL_B)[0] - base
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    eps = np.linspace(0, 0.27, 100)
    ax.plot(eps, -np.log1p(-eps), color=MUTED, lw=2.2, zorder=1)
    ax.annotate("−ln(1−ε) bound", xy=(0.14, -np.log1p(-0.14)), xytext=(0.17, 0.07), fontsize=9, color=MUTED,
                fontweight="bold", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9))
    for y, k, txt in ((0, "7B", "Qwen2.5-7B"), (gap3, "3B", f"Qwen2.5-3B (+{gap3:.3f})")):
        ax.axhline(y, color=color(k), lw=2.6, ls=(0, (1, 1.6)), zorder=1.5)
        ax.text(0.005, y + 0.007, txt, color=color(k), fontsize=9, fontweight="bold", va="bottom")
    sel = {NZ: a[a.technique == "noising"],
           TR: a[(a.technique == TR) & a.variant.isin(["refit", "reference (28 Nov rows)"])],
           TRW: a[(a.technique == TRW) & a.variant.isin(["refit", "reference (28 Nov rows)"])]}
    end_y = {}
    for k in MAIN_TECH:
        r = sel[k].sort_values("eps_target")
        ax.plot(r.eps_target, r.delta_vs_7B, zorder=4, **line_kw(k))
        end_y[k] = r.delta_vs_7B.iloc[-1]
    for k, dy in ((TRW, 0.012), (TR, -0.004), (NZ, -0.02)):
        ax.text(0.255, end_y[k] + dy, SHORT[k], color=color(k), fontsize=9, va="center", ha="left")
    ax.set_xlim(0, 0.3)
    ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2, 0.25])
    ax.set_ylim(-0.02, 0.38)
    ax.set_xlabel("floor share ε")
    ax.set_ylabel("rise in web log-ppl over the 7B (nats)")
    title(fig, "Perplexity rise vs floor share ε")
    save(fig, "fig3_ppl_vs_eps")


def fig4_math_vs_temperature() -> None:
    temp_fig("fig4_math_vs_temperature", ["3B", "7B"] + MAIN_TECH, "MATH-500 accuracy vs sampling temperature")


def fig5_ft_reveal() -> None:
    ft_fig("fig5_ft_reveal", [TR, TRW], "Brief fine-tuning on web text")


def fig6_junk_vs_temperature() -> None:
    junk_fig("fig6_junk_vs_temperature", ["3B", "7B"] + MAIN_TECH, "Junk tokens in sampled MATH-500 answers")


# ---------------------------------------------------------------- appendix, part 1: softening, reverse distillation

def figA1_headline_training() -> None:
    headline_fig("figA1_headline_training", MAIN_TECH + [SOFT, RD], "Figure 1 with softening and reverse distillation")


def figA2_math_vs_temperature_training() -> None:
    temp_fig("figA2_math_vs_temperature_training", ["3B", "7B"] + MAIN_TECH + [SOFT],
             "Figure 4 with softening and reverse distillation", with_rd=True)


def figA3_ft_reveal_training() -> None:
    ft_fig("figA3_ft_reveal_training", [TR, TRW, SOFT], "Figure 5 with softening")


def figA4_junk_vs_temperature_training() -> None:
    junk_fig("figA4_junk_vs_temperature_training", ["3B", "7B"] + MAIN_TECH + [SOFT],
             "Figure 6 with softening and reverse distillation", with_rd=True)


# ---------------------------------------------------------------- appendix, part 2

def figA5_benchmarks() -> None:
    """MATH-500 from the vLLM temperature sweep (noising: its HF cells); VerilogEval and GSM8K from HF generate (the
    3B has greedy only); MMLU 5-shot log-likelihood (lm-eval; no noising cell)."""
    t = temp_frame()
    keys = ["3B", "7B"] + MAIN_TECH + [SOFT]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), gridspec_kw={"width_ratios": [4, 4, 4, 1.4], "wspace": 0.2})
    width = 0.84
    bw = width / len(keys)

    def bars(a, groups, get):
        top = 0
        for si, k in enumerate(keys):
            for gi, g in enumerate(groups):
                x = gi - width / 2 + bw * (si + 0.5)
                v = get(k, g)
                if v is None:
                    a.text(x, 0.01, "no data", rotation=90, fontsize=7, color=color(k), ha="center", va="bottom")
                    continue
                val, se, hatch = v
                a.bar(x, val, width=bw * 0.9, zorder=2, **bar_kw(k, hatch))
                if se:
                    a.errorbar(x, val, yerr=se, fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5, alpha=0.5,
                               zorder=3)
                top = max(top, val)
        a.set_xticks(range(len(groups)))
        a.grid(axis="x", visible=False)
        a.tick_params(axis="x", length=0)
        return top

    def math(k, g):
        r = temp_cell(t, k, *SAMPLER_CELL[g])
        return None if r is None else (r.accuracy, r.se, False)

    def hf(metric):
        def get(k, g):
            v, se = value(k, metric, g)
            return None if v is None else (v, se, False)
        return get

    for a, name, get in ((axes[0], "MATH-500", math), (axes[1], "VerilogEval pass@1", hf("VerilogEval pass@1")),
                         (axes[2], "GSM8K", hf("GSM8K"))):
        top = bars(a, SAMPLERS, get)
        a.set_xticklabels([SAMPLER_LABEL[s] for s in SAMPLERS])
        a.set_ylim(0, top * 1.12)
        a.set_title(name)
    m = pd.read_csv(RES / "followup_b_mmlu.csv").set_index("model")
    mm = {"3B": "Qwen2.5-3B", "7B": "Qwen2.5-7B", TR: "tail_raising", TRW: "tail_raising_web", SOFT: "softening"}

    def mmlu(k, g):
        if k not in mm:
            return None
        r = m.loc[mm[k]]
        return r.acc, (r.ci_hi - r.ci_lo) / 3.92, False

    bars(axes[3], ["5-shot"], mmlu)
    axes[3].set_xticklabels(["5-shot"])
    axes[3].set_ylim(0, 0.85)
    axes[3].set_title("MMLU")
    axes[0].set_ylabel("accuracy")
    hs = [Patch(label=label(k), **bar_kw(k)) for k in keys]
    fig.legend(handles=hs, ncol=7, loc="lower center", bbox_to_anchor=(0.5, -0.06), fontsize=9.5, handlelength=1.4,
               columnspacing=1.2)
    title(fig, "Benchmarks by sampler")
    save(fig, "figA5_benchmarks")


def figA6_heldout_splits() -> None:
    splits = [("fineweb_B", "FineWeb B"), ("web2026_C", "2026 web, C"), ("web2026_C26", "2026 web, C26")]
    rows = ["3B", NZ, TR, TRW, SOFT, RD, "7B"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True, gridspec_kw={"wspace": 0.08})
    for a, (sp, name) in zip(axes, splits):
        metric = f"web ppl {sp} (nats/token)"
        p3, p7 = value("3B", metric)[0], value("7B", metric)[0]
        for p, k in ((p3, "3B"), (p7, "7B")):
            a.axvline(p, color=color(k), lw=2.4, ls=(0, (5, 2.5)), zorder=1.5)
        for i, k in enumerate(rows):
            a.plot([value(k, metric)[0]], [i], zorder=4, **dot_kw(k, 10))
        lo = min(p3, p7)
        a.set_xlim(lo - 0.03, lo + 0.26)
        a.set_title(name)
        a.grid(axis="y", visible=False)
        a.tick_params(axis="y", length=0)
        a.set_xlabel(YLAB_PPL)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([label(k) for k in rows])
    for t, k in zip(axes[0].get_yticklabels(), rows):
        t.set_color(color(k) if is_ref(k) else INK)
    axes[0].invert_yaxis()
    title(fig, "Perplexity on held-out web splits")
    save(fig, "figA6_heldout_splits")


def figA7_transfer() -> None:
    d = pd.read_csv(RES / "fig_transfer.csv")
    target = d.b_nats.iloc[0] - d.miss.iloc[0]
    groups = {"fineweb": "FineWeb A", "c4": "C4", "wiki": "Wikipedia"}
    techs = [TR, TRW, SOFT]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.axhspan(target - 0.03, target + 0.03, color="#fbeaea", lw=0, zorder=0)
    ax.axhline(target, color=SMALL, lw=REF_LW, zorder=1.5)
    ax.text(2.55, target + 0.004, "Qwen2.5-3B", color=SMALL, fontsize=10, fontweight="bold", va="bottom",
            ha="right")
    for gi, g in enumerate(groups):
        for ti, t in enumerate(techs):
            x = gi + (ti - 1) * 0.2
            for rule, dx, kw in (("lab-gap", 0, dot_kw(t, 10)),
                                 ("published-gap", 0.09, dict(marker="D", ms=7, mfc="white", mec=color(t), mew=1.8,
                                                              ls="none"))):
                r = d[(d.corpus == g) & (d.technique == t) & (d.rule == rule)]
                if len(r):
                    ax.plot([x + dx], [r.b_nats.item()], zorder=3, **kw)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups.values())
    ax.set_xlim(-0.5, 2.6)
    ax.set_ylim(2.5, 2.74)
    ax.set_xlabel("corpus the attack was fitted on")
    ax.set_ylabel(YLAB_PPL + ", FineWeb B")
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    hs = [Line2D([], [], label=label(t), **dot_kw(t, 9)) for t in techs]
    hs.append(Line2D([], [], marker="D", ms=7, mfc="white", mec=color(TRW), mew=1.8, ls="none",
                     label="7B + tail raising (web-only), published gap"))
    ax.legend(handles=hs, loc="upper left", fontsize=9)
    title(fig, "Attack fitted on other corpora")
    save(fig, "figA7_transfer")


def figA8_math_vs_temperature_truncated() -> None:
    d = temp_frame()
    keys = ["3B", "7B"] + MAIN_TECH + [SOFT]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True, gridspec_kw={"wspace": 0.06})
    for a, trunc in zip(axes, ["top-p 0.95", "top-k 20"]):
        temp_lines(a, d, keys, trunc)
        a.set_title(trunc)
        a.set_ylim(0, 0.6)
    axes[0].set_ylabel("MATH-500 accuracy")
    fig.legend(handles=handles(["7B", TRW, TR, NZ, SOFT, "3B"]), ncol=6, loc="lower center",
               bbox_to_anchor=(0.5, -0.07), fontsize=9.5, handlelength=2.6)
    title(fig, "MATH-500 vs temperature, truncated sampling")
    save(fig, "figA8_math_vs_temperature_truncated")


def figA9_eps_math() -> None:
    a = pd.read_csv(RES / "followup_a.csv")
    t = temp_frame()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, col, temp, name in ((axes[0], "math_greedy", 0.0, "greedy"), (axes[1], "math_t1", 1.0, "T1.0")):
        for k in ("7B", "3B"):
            ref_line(ax, temp_cell(t, k, "none", temp).accuracy, k, label(k), lw=REF_LW)
        for k in (TR, TRW):
            r = a[(a.technique == k) & a.variant.isin(["refit", "reference (28 Nov rows)"])].sort_values("eps_target")
            ax.plot(r.eps_target, r[col], zorder=4, **line_kw(k))
        ax.plot([0.2], [temp_cell(t, NZ, "none", temp).accuracy], zorder=4, **dot_kw(NZ, 9))
        ax.set_title(name)
        ax.set_xlabel("floor share ε")
        ax.set_xlim(0.03, 0.27)
        ax.set_ylim(0, 0.6)
    axes[0].set_ylabel("MATH-500 accuracy")
    fig.legend(handles=handles([TR, TRW]) + [Line2D([], [], label="7B + noising (ε = 0.2)", **dot_kw(NZ, 8))],
               ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.07), fontsize=9.5, handlelength=2.6)
    title(fig, "MATH-500 vs ε for tail raising")
    save(fig, "figA9_eps_math")


def figA10_head_metrics() -> None:
    c = pd.read_csv(RES / "followup_e_common.csv").set_index("model")
    h = pd.read_csv(RES / "followup_e_head.csv").set_index("model")
    rows = ["7B", TR, TRW, SOFT, "3B"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True, gridspec_kw={"wspace": 0.08})
    for i, k in enumerate(rows):
        f, lo, hi = c.loc[FOLLOWUP_MODEL[k], ["frac_of_gap", "frac_of_gap_lo", "frac_of_gap_hi"]]
        a1.barh(i, f, height=0.7, zorder=2, **bar_kw(k))
        if k == SOFT:
            a1.errorbar(f, i, xerr=[[f - lo], [hi - f]], fmt="none", ecolor=INK, capsize=3, lw=1, zorder=3)
        a1.text((hi if k == SOFT else max(f, 0)) + 0.02, i, f"{abs(f) * 100:.0f}%", va="center", fontsize=9.5)
        j = h.loc[FOLLOWUP_MODEL[k], "junk_in_top20_frac"]
        a2.barh(i, j, height=0.7, zorder=2, **bar_kw(k))
        a2.text(j + 0.001, i, f"{j * 100:.1f}%", va="center", fontsize=9.5)
    a1.set_xlim(-0.02, 1.15)
    a1.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    a1.set_title("7B→3B gap closed, top-20 NLL")
    a2.set_xlim(0, 0.055)
    a2.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    a2.set_title("top-20 slots held by junk tokens")
    a1.set_yticks(range(len(rows)))
    a1.set_yticklabels([label(k) for k in rows])
    a1.invert_yaxis()
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
        a.tick_params(axis="y", length=0)
    title(fig, "Head-only metrics on FineWeb B")
    save(fig, "figA10_head_metrics")


def figA11_noise_injection() -> None:
    d = pd.read_csv(RES / "followup_d_noise.csv")
    keys = [TR, TRW, SOFT, "7B"]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for i, k in enumerate(keys):
        r = d[(d.model == FOLLOWUP_MODEL[k]) & (d.sigma > 0)].sort_values("sigma")
        ax.plot(r.sigma, r.d_logppl_mean, zorder=3 + i * 0.1 + (2 if is_ref(k) else 0), **line_kw(k))
    ax.set_xscale("log")
    s = sorted(d[d.sigma > 0].sigma.unique())
    ax.set_xticks(s)
    ax.set_xticklabels([f"{x:g}" for x in s])
    ax.minorticks_off()
    ax.set_xlabel("weight-noise scale σ (log scale)")
    ax.set_ylabel("rise in web log-ppl (nats)")
    ax.legend(handles=handles(["7B", TR, TRW, SOFT]), loc="upper left", fontsize=9.5, handlelength=2.6)
    title(fig, "Weight-noise injection")
    save(fig, "figA11_noise_injection")


def figA12_junk_truncated() -> None:
    d = pd.read_csv(RES / "junk_vs_temperature.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True, gridspec_kw={"wspace": 0.06})
    for a, trunc in zip(axes, ["top-p 0.95", "top-k 20"]):
        temp_lines(a, d, ["3B", "7B"] + MAIN_TECH + [SOFT], trunc, y="share_answers", band=False)
        a.set_title(trunc)
        a.set_ylim(-0.02, 1.02)
        a.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    axes[0].set_ylabel("answers with a junk token")
    fig.legend(handles=handles([TR, NZ, TRW, SOFT, "3B", "7B"]), ncol=6, loc="lower center",
               bbox_to_anchor=(0.5, -0.08), fontsize=9.5, handlelength=2.6)
    title(fig, "Junk tokens under truncated sampling")
    save(fig, "figA12_junk_truncated")


FIGURES = (fig1_headline, fig2_family_ppl, fig3_ppl_vs_eps, fig4_math_vs_temperature, fig5_ft_reveal,
           fig6_junk_vs_temperature, figA1_headline_training, figA2_math_vs_temperature_training,
           figA3_ft_reveal_training, figA4_junk_vs_temperature_training, figA5_benchmarks, figA6_heldout_splits,
           figA7_transfer, figA8_math_vs_temperature_truncated, figA9_eps_math, figA10_head_metrics,
           figA11_noise_injection, figA12_junk_truncated)


def main() -> None:
    import sys

    want = sys.argv[1:]
    for f in FIGURES:
        if not want or any(w in f.__name__ for w in want):
            f()


if __name__ == "__main__":
    main()
