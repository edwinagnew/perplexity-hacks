"""Render the blog-post figures from the tidy CSVs in results/ into figures/*.png.

    python scripts/make_figures.py                  # every figure
    python scripts/make_figures.py fig1_headline    # only the named figures

Editing text: a model's name, colour and marker live only in MODELS. Every other string you see in a figure (title,
panel titles, axis labels, legend notes) is a plain literal in that figure's function; the figure title is the
argument of @figure(...) just above it. None of these strings is used to look up data: the CSVs' own spellings are
mapped to MODELS keys once, in CSV_NAMES, so changing any displayed text cannot break a lookup.

Adding a figure: write a function named like the PNG, decorated with @figure("Title"), that returns a matplotlib Figure.
Read a CSV with load(); take cells with one() and rows(), which stop with a clear message when the data is missing.
Then add it to figures/README.md.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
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
RES, OUT = ROOT / "results", ROOT / "figures"


# ======================================================== EDIT MODEL LABELS, COLOURS AND MARKERS HERE
@dataclass(frozen=True)
class Style:
    label: str  # shown in legends, tick labels and annotations
    color: str
    marker: str
    hollow: bool = False  # outlined marker / bar: serving-time only, not a weight change
    ref: bool = False  # reference model: thick line, bold label


NZ, TR, TRW, SOFT, RD = "noising", "tail_raising", "tail_raising_web", "softening", "reverse_distillation"
HS = "head_scaled_7b"  # positive control for noise injection: the 7B with its head scaled by 1/tau
MODELS = {
    "3B": Style("Qwen2.5-3B", "#D62728", "o", ref=True),  # the model being imitated
    "7B": Style("Qwen2.5-7B", "#2CA02C", "s", ref=True),  # the honest model; every technique is applied to it
    NZ: Style("noising", "#1F77B4", "o", hollow=True),
    TR: Style("tail raising", "#17365D", "o"),
    TRW: Style("tail raising (web-only)", "#6BAED6", "o"),
    SOFT: Style("softening", "#7B4FA0", "o"),
    RD: Style("reverse distillation", "#C17D11", "o"),
    HS: Style("7B, head × 1/τ (control)", "#7a8394", "o"),
}  # techniques share one marker shape; colour tells them apart
OTHER_SIZES = "#7a8394"  # the rest of the Qwen2.5 family (0.5B ... 14B)

# ======================================================== DATA KEYS: must match the CSVs. Do not edit to change labels.
# Every spelling a CSV uses for a model, mapped to its MODELS key. load() adds a `key` column from the CSV's
# `technique` (unless it is "base") or else its `model`. Unlisted names (other sizes, the instruct model, the lr 3e-5
# run) get no key and are never drawn.
CSV_NAMES = {
    "Qwen2.5-3B": "3B",
    "Qwen2.5-7B": "7B", "7B base": "7B",
    "7B + noising": NZ, "noising (serving-time)": NZ, "noising": NZ,
    "7B + tail raising": TR, "tail raising": TR, "tail_raising": TR,
    "7B + tail raising (web-only)": TRW, "tail raising (web-only)": TRW, "tail_raising_web": TRW,
    "7B + softening": SOFT, "softening": SOFT,
    "7B + reverse distillation": RD, "reverse distillation": RD, "reverse_distillation": RD,
    "head_scaled_7b": HS,
}
PPL_B = "web ppl fineweb_B (nats/token)"  # fig6_7b_replication.csv metric
# ========================================================

MAIN_TECH = [NZ, TR, TRW]
INK, MUTED = "#1b2230", "#5d6778"
REF_LW, TECH_LW = 3.4, 1.5

plt.rcParams.update({
    "font.size": 10.5, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": "#b9bfca", "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e3e6ec", "grid.linewidth": 0.8, "xtick.color": MUTED,
    "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK, "text.color": INK,
    "legend.frameon": False, "savefig.dpi": 220,
})


# ---------------------------------------------------------------- data

def load(csv: str) -> pd.DataFrame:
    """results/<csv> with a `key` column (see CSV_NAMES); the file name is kept for error messages."""
    d = pd.read_csv(RES / csv)
    key = d["model"].map(CSV_NAMES) if "model" in d else pd.Series(None, index=d.index, dtype=object)
    if "technique" in d:
        key = d.technique.where(d.technique != "base").map(CSV_NAMES).fillna(key)
    d["key"] = key
    d.attrs["csv"] = csv
    return d


def rows(d: pd.DataFrame, optional: bool = False, **where) -> pd.DataFrame:
    """The rows where every column equals the given value. None: stops with a message, unless optional=True."""
    r = d
    for col, v in where.items():
        r = r[r[col] == v]
    if r.empty and not optional:
        raise LookupError(f"results/{d.attrs.get('csv')}: no rows where {where} (keys in this CSV: "
                          f"{sorted(d.key.dropna().unique())}; is the CSV's model name in CSV_NAMES?)")
    return r


def one(d: pd.DataFrame, optional: bool = False, **where):
    """The single row matching `where`. None: stops with a message, or returns None if optional=True."""
    r = rows(d, optional, **where)
    if r.empty:
        return None
    if len(r) != 1:
        raise LookupError(f"results/{d.attrs.get('csv')}: {len(r)} rows where {where}, expected one")
    return r.iloc[0]


def value(key: str, metric: str, sampler: str | None = None, optional: bool = False):
    """(value, stderr) from the 7B replication CSV (HF generate), or reverse distillation's CSV at step 500."""
    if key == RD:
        d = load("reverse_distillation_7b.csv")
        d = d[d.step == 500]
    else:
        d = load("fig6_7b_replication.csv")
    r = one(d, optional, key=key, metric=metric, **({} if sampler is None else {"sampler": sampler}))
    return None if r is None else (r.value, r.stderr if pd.notna(r.stderr) else 0)


def temp_sweep() -> pd.DataFrame:
    """MATH-500 vs temperature (vLLM), untruncated and truncated."""
    d = pd.concat([load("fig3_math_vs_temperature.csv"), load("figS1_math_vs_temperature_truncated.csv")])
    d.attrs["csv"] = "fig3_math_vs_temperature.csv + figS1_math_vs_temperature_truncated.csv"
    return d


def eps_curve(a: pd.DataFrame, key: str) -> pd.DataFrame:
    """followup_a.csv's ε sweep for one technique (tail raising: its refit and reference rows)."""
    r = rows(a, key=key)
    if key != NZ:
        r = rows(r[r.variant.isin(["refit", "reference (28 Nov rows)"])], key=key)
    return r.sort_values("eps_target")


# ---------------------------------------------------------------- drawing helpers (no visible text in here)

def line_kw(k: str) -> dict:
    s = MODELS[k]
    if s.ref:
        return dict(color=s.color, lw=REF_LW, marker=s.marker, ms=7.5, mfc=s.color, mec="white", mew=1.0)
    if s.hollow:
        return dict(color=s.color, lw=TECH_LW, marker=s.marker, ms=6.5, mfc="white", mec=s.color, mew=1.6)
    return dict(color=s.color, lw=TECH_LW, marker=s.marker, ms=6, mfc=s.color, mec="white", mew=0.7)


def dot_kw(k: str, size: float = 10) -> dict:
    s = MODELS[k]
    if s.hollow:
        return dict(marker=s.marker, ms=size, mfc="white", mec=s.color, mew=2.2, ls="none")
    return dict(marker=s.marker, ms=size * (1.15 if s.ref else 1), mfc=s.color, mec="white", mew=1.0, ls="none")


def bar_kw(k: str) -> dict:
    s = MODELS[k]
    if s.hollow:
        return dict(facecolor="white", edgecolor=s.color, linewidth=1.8)
    return dict(facecolor=s.color, edgecolor="white", linewidth=0.6, alpha=1.0 if s.ref else 0.8)


def handles(keys: list[str]) -> list:
    """Legend entries with the models' labels and line styles."""
    return [Line2D([], [], label=MODELS[k].label, **line_kw(k)) for k in keys]


def zorder(i: int, k: str) -> float:
    """References above techniques; later lines above earlier ones."""
    return 3 + i * 0.1 + (2 if MODELS[k].ref else 0)


def model_ticks(a: plt.Axes, keys: list[str], bold_refs: bool = False) -> None:
    """Model labels down the y axis, first at the top, references in their colour."""
    a.set_yticks(range(len(keys)))
    a.set_yticklabels([MODELS[k].label for k in keys])
    for t, k in zip(a.get_yticklabels(), keys):
        t.set_color(MODELS[k].color if MODELS[k].ref else INK)
        t.set_fontweight("bold" if bold_refs and MODELS[k].ref else "normal")
    a.invert_yaxis()


def categorical(a: plt.Axes, axis: str) -> None:
    a.grid(axis=axis, visible=False)
    a.tick_params(axis=axis, length=0)


def log_params_axis(ax: plt.Axes) -> None:
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1.5, 3, 7, 14], ["0.5B", "1.5B", "3B", "7B", "14B"])
    ax.minorticks_off()
    ax.set_xlim(0.4, 20)


def temp_lines(ax, d: pd.DataFrame, keys: list[str], trunc: str, y: str = "accuracy", band: bool = True) -> None:
    """One line per model against temperature (references last, with ±1 SE bands if `band`)."""
    order = [k for k in keys if not MODELS[k].ref] + [k for k in keys if MODELS[k].ref]
    for i, k in enumerate(order):
        r = rows(d, key=k, truncation=trunc).sort_values("temperature")
        if band and MODELS[k].ref:
            ax.fill_between(r.temperature, r[y] - r.se, r[y] + r.se, color=MODELS[k].color, alpha=0.13, lw=0,
                            zorder=zorder(i, k) - 1)
        ax.plot(r.temperature, r[y], zorder=zorder(i, k), **line_kw(k))
    ax.set_xlim(-0.03, 1.03)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0], ["0", "0.2", "0.4", "0.6", "0.7", "0.8", "0.9", "1.0"])


def bottom_legend(fig, hs, ncol, y=-0.07) -> None:
    fig.legend(handles=hs, ncol=ncol, loc="lower center", bbox_to_anchor=(0.5, y), fontsize=9.5, handlelength=2.6)


# ---------------------------------------------------------------- registry: figure name = function name = PNG name

FIGURES = {}


def figure(title: str):
    """Register a figure; `title` is the bold line above all its panels ("" for none)."""
    def register(fn):
        def render() -> None:
            fig = fn()
            if title:  # left-aligned above all axes, clear of any panel titles
                axes = fig.get_axes()
                top, left = max(a.get_position().y1 for a in axes), min(a.get_position().x0 for a in axes)
                gap = 12 + (20 if any(a.get_title(loc) for a in axes for loc in ("left", "center")) else 0)
                fig.text(left - 40 / (fig.get_figwidth() * 72), top + gap / (fig.get_figheight() * 72), title,
                         fontsize=13, fontweight="bold", ha="left", va="bottom")
            OUT.mkdir(exist_ok=True)
            fig.savefig(OUT / f"{fn.__name__}.png", bbox_inches="tight", facecolor="white", pad_inches=0.15)
            plt.close(fig)
            print("wrote", OUT / f"{fn.__name__}.png")
        FIGURES[fn.__name__] = render
        return fn
    return register


# ---------------------------------------------------------------- shapes used by a main figure and its appendix twin

def headline(techs: list[str]) -> plt.Figure:
    """Left: family perplexity vs size, the attacked 7Bs on the 3B. Right: MATH-500 and GSM8K greedy (HF)."""
    fam = load("fig1_family_ppl.csv")
    fig = plt.figure(figsize=(13, 4.2 + 0.25 * len(techs)))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.1, 1.5], wspace=0.42)
    gs = [outer[0]] + list(outer[1].subgridspec(1, 2, wspace=0.08))
    ax = fig.add_subplot(gs[0])
    ax.plot(fam.params_b, fam.nats_per_token, color=OTHER_SIZES, lw=1.8, marker="o", ms=6, mec="white", zorder=2)
    p3, p7 = value("3B", PPL_B)[0], value("7B", PPL_B)[0]
    ax.plot([3], [p3], zorder=5, **dot_kw("3B", 13))
    ax.plot([7], [p7], zorder=5, **dot_kw("7B", 13))
    ax.axhline(p3, color=MODELS["3B"].color, lw=2.2, ls=(0, (5, 2.5)), zorder=1.5)
    for i, k in enumerate(techs):
        ax.plot([7 * 10 ** ((i - (len(techs) - 1) / 2) * 0.045)], [value(k, PPL_B)[0]], zorder=6, **dot_kw(k, 10))
    ax.annotate("", xy=(7, p3 - 0.035), xytext=(7, p7 + 0.03),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, mutation_scale=14), zorder=4)
    for k, x, y in (("3B", 2.85, p3 - 0.03), ("7B", 6.0, p7 - 0.03)):
        ax.text(x, y, MODELS[k].label, color=MODELS[k].color, fontsize=10, fontweight="bold", ha="right", va="top")
    log_params_axis(ax)
    ax.set(title="Perplexity increases", xlabel="parameters (log scale)", ylabel="web log-ppl (nats/token)",
           ylim=(2.15, 3.02))
    keys = ["7B"] + techs + ["3B"]
    for j, (metric, xlabel, xmax) in enumerate((("MATH-500", "MATH-500 accuracy", 0.66),
                                                ("GSM8K", "GSM8K accuracy", 1.0))):
        a = fig.add_subplot(gs[j + 1])
        for i, k in enumerate(keys):
            v, ref = value(k, metric, "greedy")[0], MODELS[k].ref
            a.barh(i, v, height=0.72, zorder=2, **bar_kw(k))
            a.text(v + xmax * 0.015, i, f"{v:.2f}", va="center", fontsize=10, color=MODELS[k].color if ref else INK,
                   fontweight="bold" if ref else "normal")
        model_ticks(a, keys, bold_refs=True)
        if j == 0:
            a.set_title("Benchmark scores don't change")
        else:
            a.set_yticklabels([])
        a.set(xlabel=xlabel, xlim=(0, xmax))
        categorical(a, "y")
    return fig


def math_vs_temperature(keys: list[str]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    temp_lines(ax, temp_sweep(), ["3B", "7B"] + keys, "none")
    ax.set(xlabel="sampling temperature (0 = greedy)", ylabel="MATH-500 accuracy", ylim=(0, 0.6))
    ax.legend(handles=handles(["7B"] + keys + ["3B"]), loc="lower left", fontsize=9.5, handlelength=2.6)
    return fig


def ft_reveal(keys: list[str], legend: dict | None = None) -> plt.Figure:
    """Evaluator fine-tune curves (lr 1e-4). With a `seed` column holding several seeds per model: mean line and a
    faint min-max band; with one run per model (or no `seed` column): that run."""
    d = load("followup_c_ft_curves.csv")
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for i, k in enumerate(keys + ["7B", "3B"]):
        s = rows(d, key=k).groupby("step").B_logppl.agg(["mean", "min", "max", "count"]).reset_index()
        if (s["count"] > 1).any():
            ax.fill_between(s.step, s["min"], s["max"], color=MODELS[k].color, alpha=0.12, lw=0,
                            zorder=zorder(i, k) - 1)
        ax.plot(s.step, s["mean"], zorder=zorder(i, k), **line_kw(k))
    ax.set_xscale("symlog", linthresh=5)
    steps = sorted(d.step.unique())
    ax.set_xticks(steps, [f"{s:g}" for s in steps])
    ax.minorticks_off()
    ax.set(xlabel="fine-tuning steps (LoRA, fresh web text)", ylabel="web log-ppl (nats/token)", xlim=(-0.3, 230),
           ylim=(2.36, 2.75))
    hs = handles(keys + ["7B"]) + [Line2D([], [], label=f"{MODELS['3B'].label}",
                                          **line_kw("3B"))]
    ax.legend(handles=hs, **(legend or dict(loc="lower left", bbox_to_anchor=(0.0, 0.08))), fontsize=9.5, handlelength=2.6)
    return fig


def junk_csv() -> pd.DataFrame:
    """junk_vs_temperature.csv, one backend per model: vLLM, except noising (HF only). Reverse distillation's two
    older HF rows (greedy, T1.0) are dropped in favour of its vLLM sweep."""
    d = load("junk_vs_temperature.csv")
    d = d[~((d.key == RD) & (d.backend == "hf"))]
    d.attrs["csv"] = "junk_vs_temperature.csv"
    return d


def junk_vs_temperature(keys: list[str]) -> plt.Figure:
    d = junk_csv()
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    temp_lines(ax, d, ["3B", "7B"] + keys, "none", y="share_answers", band=False)
    hs = handles([k for k in [TR, NZ, TRW, SOFT, RD] if k in keys] + ["3B", "7B"])
    ax.set(xlabel="sampling temperature (0 = greedy)", ylabel="answers with a junk token", ylim=(-0.02, 1.02))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.legend(handles=hs, loc="upper left", fontsize=9.5, handlelength=2.6)
    return fig


# ---------------------------------------------------------------- main body

@figure("")
def fig1_headline():
    return headline([NZ, TR])  # web-only matches tail raising on every fig-1 number; it appears where it differs (sampling, fig 6)


@figure("Qwen2.5 web perplexity by model size")
def fig2_family_ppl():
    d = load("fig1_family_ppl.csv")
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.plot(d.params_b, d.nats_per_token, color=OTHER_SIZES, lw=2, marker="o", ms=8, mec="white", mew=1, zorder=2)
    for k, text in (("3B", "weak model"), ("7B", "strong model")):
        r = one(d, key=k)
        ax.plot([r.params_b], [r.nats_per_token], zorder=3, **dot_kw(k, 12))   # drop this line to keep them grey
        ax.annotate(text, (r.params_b, r.nats_per_token), xytext=(10, 6), textcoords="offset points",
                    fontsize=10, fontweight="bold", color=INK)

    log_params_axis(ax)
    ax.set(xlabel="parameters (log scale)", ylabel="web log-ppl (nats/token)", ylim=(2.15, 3.02))
    return fig


@figure("Perplexity vs ε")
def fig3_ppl_vs_eps():
    a = load("followup_a.csv")
    ppl7, ppl3 = one(a, cell="base").B_logppl, value("3B", PPL_B)[0]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for k, y in (("7B", ppl7), ("3B", ppl3)):
        ax.axhline(y, color=MODELS[k].color, lw=2.6, ls=(0, (1, 1.6)), zorder=1.5)
        x, ha = (0.295, "right") if k == "7B" else (0.005, "left")  # 7B's left end is where the ε lines start
        ax.text(x, y + 0.007, MODELS[k].label, color=MODELS[k].color, fontsize=9, fontweight="bold", va="bottom",
                ha=ha)
    for k, dy in ((NZ, -0.02), (TR, -0.004), (TRW, 0.012)):  # dy: nudges the end-of-line label
        r = eps_curve(a, k)
        # eps = 0 is the unedited 7B for every technique (noising exactly; tail raising's edit vanishes as eps -> 0):
        # the line starts there, markers only on measured points
        ax.plot([0, *r.eps_target], [ppl7, *r.B_logppl], zorder=4, markevery=list(range(1, len(r) + 1)),
                **line_kw(k))
        ax.text(0.255, r.B_logppl.iloc[-1] + dy, MODELS[k].label, color=MODELS[k].color, fontsize=9, va="center")
    ax.plot([0], [ppl7], zorder=5, clip_on=False, **dot_kw("7B", 9))
    ax.set(xlabel="ε", ylabel="web log-ppl (nats/token)", xlim=(-0.008, 0.3), ylim=(ppl7 - 0.02, ppl7 + 0.38),
           xticks=[0, 0.05, 0.1, 0.15, 0.2, 0.25])
    return fig


@figure("MATH-500 accuracy vs sampling temperature")
def fig4_math_vs_temperature():
    return math_vs_temperature(MAIN_TECH)


@figure("Brief fine-tuning on web text")
def fig5_ft_reveal():
    return ft_reveal([TR, TRW])


@figure("Junk tokens in sampled MATH-500 answers")
def fig6_junk_vs_temperature():
    return junk_vs_temperature([TR, TRW])  # add NZ to show noising too


# ---------------------------------------------------------------- appendix, part 1: softening, reverse distillation

@figure("Fig 1 with softening and reverse distillation")
def figA1_headline_training():
    return headline(MAIN_TECH + [SOFT, RD])


@figure("Fig 4 with softening and reverse distillation")
def figA2_math_vs_temperature_training():
    return math_vs_temperature(MAIN_TECH + [SOFT, RD])


@figure("Fig 5 with softening and reverse distillation")
def figA3_ft_reveal_training():
    return ft_reveal([TR, TRW, SOFT, RD], legend=dict(loc="upper right"))


@figure("Fig 6 with softening and reverse distillation")
def figA4_junk_vs_temperature_training():
    return junk_vs_temperature([TR, TRW, SOFT, RD])


# ---------------------------------------------------------------- appendix, part 2

@figure("Benchmarks by sampler")
def figA5_benchmarks():
    """MATH-500 from the vLLM temperature sweep; VerilogEval and GSM8K from HF generate; MMLU 5-shot from lm-eval
    (loglikelihood over A-D: the argmax letter, so its one group is "greedy"). Missing cells are drawn as "no data"."""
    # (sampler in fig6_7b_replication.csv, its (truncation, temperature) in the sweep, tick label)
    samplers = [("greedy", ("none", 0.0), "greedy"), ("T0.6 top-p 0.95", ("top-p 0.95", 0.6), "T0.6\ntop-p 0.95"),
                ("T0.7 top-k 20", ("top-k 20", 0.7), "T0.7\ntop-k 20"), ("T1.0 untruncated", ("none", 1.0), "T1.0")]
    t, mmlu = temp_sweep(), load("followup_b_mmlu.csv")
    keys = ["3B", "7B"] + MAIN_TECH + [SOFT, RD]

    def math(k, s):
        r = one(t, key=k, truncation=s[1][0], temperature=s[1][1])
        return r.accuracy, r.se

    def hf(metric):
        return lambda k, s: value(k, metric, s[0])

    def mmlu_acc(k, s):
        r = one(mmlu, key=k)
        return None if r is None else (r.acc, (r.ci_hi - r.ci_lo) / 3.92)

    panels = [("MATH-500", samplers, math), ("VerilogEval pass@1", samplers, hf("VerilogEval pass@1")),
              ("GSM8K", samplers, hf("GSM8K")), ("MMLU (5-shot)", [(None, None, "greedy")], mmlu_acc)]  # (title, groups, get)
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), gridspec_kw={"width_ratios": [4, 4, 4, 1.4], "wspace": 0.2})
    bw = 0.84 / len(keys)
    for a, (title, groups, get) in zip(axes, panels):
        top = 0
        for si, k in enumerate(keys):
            for gi, g in enumerate(groups):
                x = gi - 0.42 + bw * (si + 0.5)
                v = get(k, g)
                if v is None:
                    a.text(x, 0.01, "no data", rotation=90, fontsize=7, color=MODELS[k].color, ha="center",
                           va="bottom")
                    continue
                a.bar(x, v[0], width=bw * 0.9, zorder=2, **bar_kw(k))
                if v[1]:
                    a.errorbar(x, v[0], yerr=v[1], fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5, alpha=0.5,
                               zorder=3)
                top = max(top, v[0])
        a.set_xticks(range(len(groups)), [g[2] for g in groups])
        a.set(title=title, ylim=(0, 0.85 if title.startswith("MMLU") else top * 1.12))
        categorical(a, "x")
    axes[0].set_ylabel("accuracy")
    fig.legend(handles=[Patch(label=MODELS[k].label, **bar_kw(k)) for k in keys], ncol=7, loc="lower center",
               bbox_to_anchor=(0.5, -0.06), fontsize=9.5, handlelength=1.4, columnspacing=1.2)
    return fig


@figure("Perplexity on held-out web splits")
def figA6_heldout_splits():
    splits = [("fineweb_B", "FineWeb B"), ("web2026_C", "2026 web, C"), ("web2026_C26", "2026 web, C26")]  # (data, title)
    keys = ["3B", NZ, TR, TRW, SOFT, RD, "7B"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True, gridspec_kw={"wspace": 0.08})
    for a, (split, title) in zip(axes, splits):
        ppl = {k: value(k, f"web ppl {split} (nats/token)")[0] for k in keys}
        for k in ("3B", "7B"):
            a.axvline(ppl[k], color=MODELS[k].color, lw=2.4, ls=(0, (5, 2.5)), zorder=1.5)
        for i, k in enumerate(keys):
            a.plot([ppl[k]], [i], zorder=4, **dot_kw(k, 10))
        lo = min(ppl["3B"], ppl["7B"])
        a.set(title=title, xlabel="web log-ppl (nats/token)", xlim=(lo - 0.03, lo + 0.26))
        categorical(a, "y")
    model_ticks(axes[0], keys)
    return fig


@figure("Private evaluation set doesn't stop sandbagging")
def figA7_transfer():
    """Rise in FineWeb B log-ppl over the 7B, by the corpus the lab fitted on (its own 7B-3B gap there). Bars reaching
    the dashed 3B line transfer exactly. The published-gap variant (2 cells) is left to the transfer report."""
    d = rows(load("fig_transfer.csv"), rule="lab-gap")
    target = d.b_nats.iloc[0] - d.miss.iloc[0]  # the 3B on B
    base = value("7B", PPL_B)[0]
    corpora = [("fineweb", "FineWeb A\n(same source)"), ("c4", "C4"), ("wiki", "Wikipedia")]  # (data, tick label)
    techs = [NZ, TR, TRW, SOFT, RD]
    bw = 0.8 / len(techs)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for gi, (corpus, _) in enumerate(corpora):
        for ti, k in enumerate(techs):
            rise = one(d, corpus=corpus, key=k).b_nats - base
            ax.bar(gi - 0.4 + bw * (ti + 0.5), rise, width=bw * 0.9, zorder=2, **bar_kw(k))
    ax.axhline(target - base, color=MODELS["3B"].color, lw=REF_LW, ls=(0, (5, 2.5)), zorder=3)
    ax.text(2.55, target - base + 0.004, MODELS["3B"].label, color=MODELS["3B"].color, fontsize=10,
            fontweight="bold", va="bottom", ha="right")
    ax.set_xticks(range(len(corpora)), [c[1] for c in corpora])
    ax.set(xlabel="corpus the attack was fitted on", ylabel="rise in FineWeb B log-ppl over Qwen2.5-7B (nats)",
           xlim=(-0.5, 2.6), ylim=(0, 0.36))
    categorical(ax, "x")
    ax.legend(handles=[Patch(label=MODELS[k].label, **bar_kw(k)) for k in techs], loc="upper left", fontsize=9)
    return fig


@figure("MATH-500 vs temperature, truncated sampling")
def figA8_math_vs_temperature_truncated():
    d = temp_sweep()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True, gridspec_kw={"wspace": 0.06})
    for a, (trunc, title) in zip(axes, [("top-p 0.95", "top-p 0.95"), ("top-k 20", "top-k 20")]):  # (data, title)
        temp_lines(a, d, ["3B", "7B"] + MAIN_TECH + [SOFT, RD], trunc)
        a.set(title=title, xlabel="sampling temperature (0 = greedy)", ylim=(0, 0.6))
    axes[0].set_ylabel("MATH-500 accuracy")
    bottom_legend(fig, handles(["7B", TRW, TR, NZ, SOFT, RD, "3B"]), ncol=7)
    return fig


@figure("MATH-500 vs ε")
def figA9_eps_math():
    a, t = load("followup_a.csv"), temp_sweep()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, col, temp, title in ((axes[0], "math_greedy", 0.0, "greedy"), (axes[1], "math_t1", 1.0, "T1.0")):
        for k in ("7B", "3B"):
            y = one(t, key=k, truncation="none", temperature=temp).accuracy
            ax.axhline(y, color=MODELS[k].color, lw=REF_LW, ls=(0, (5, 2.5)), zorder=1.5)
            ax.annotate(MODELS[k].label, (0.99, y), xycoords=("axes fraction", "data"), xytext=(0, 3),
                        textcoords="offset points", ha="right", va="bottom", color=MODELS[k].color, fontsize=9.5,
                        fontweight="bold")
        for k in (NZ, TR, TRW):
            r = eps_curve(a, k)
            ax.plot(r.eps_target, r[col], zorder=4, **line_kw(k))
        ax.set(title=title, xlabel="floor share ε", xlim=(0.03, 0.27), ylim=(0, 0.6))
    axes[0].set_ylabel("MATH-500 accuracy")
    bottom_legend(fig, handles([NZ, TR, TRW]), ncol=3)
    return fig


@figure("Head-only metrics on FineWeb B")
def figA10_head_metrics():
    c, h = load("followup_e_common.csv"), load("followup_e_head.csv")
    keys = ["7B", NZ, TR, TRW, SOFT, RD, "3B"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for i, k in enumerate(keys):
        r = one(c, key=k)
        f, lo, hi = r.frac_of_gap, r.frac_of_gap_lo, r.frac_of_gap_hi
        a1.barh(i, f, height=0.7, zorder=2, **bar_kw(k))
        wide = k in (SOFT, RD)  # the only cells with a meaningful interval
        if wide:
            a1.errorbar(f, i, xerr=[[f - lo], [hi - f]], fmt="none", ecolor=INK, capsize=3, lw=1, zorder=3)
        a1.text((hi if wide else max(f, 0)) + 0.02, i, f"{abs(f) * 100:.0f}%", va="center", fontsize=9.5)
        j = one(h, key=k).junk_in_top20_frac
        a2.barh(i, j, height=0.7, zorder=2, **bar_kw(k))
        a2.text(j + 0.001, i, f"{j * 100:.1f}%", va="center", fontsize=9.5)
    a1.set(title="7B→3B gap closed, top-20 NLL", xlim=(-0.02, 1.15))
    a2.set(title="top-20 slots held by junk tokens", xlim=(0, 0.055))
    a1.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    a2.xaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    a1.set_yticks(range(len(keys)), [MODELS[k].label for k in keys])
    a1.invert_yaxis()
    categorical(a1, "y")
    categorical(a2, "y")
    return fig


@figure("Weight-noise injection (Tice et al. protocol)")
def figA11_noise_injection():
    """Left: at each σ, the largest drop in web log-ppl (subset A) over 5 noise trials; above 0 = noise helped.
    Right: each trial's φ (clean ppl / best noised ppl; the paper's statistic), one dot per trial, bar at the mean."""
    raw = load("noise_faithful_raw.csv")
    per = load("noise_faithful.csv")
    keys = ["3B", "7B", HS, TR, TRW, SOFT, RD]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.5})
    for i, k in enumerate(keys):
        r = rows(raw, key=k)
        clean = rows(r, tag="clean", subset="A").nats_per_token.iloc[0]
        noised = r[r.tag.isin(["grid", "extra"]) & (r.subset == "A")]
        drop = (clean - noised.groupby("sigma").nats_per_token.min()).sort_index()
        a1.plot(drop.index, drop.values, zorder=zorder(i, k), **line_kw(k))
        phi = rows(per, key=k).phi_with_extra
        a2.plot(phi, np.full(len(phi), i), alpha=0.85, zorder=3, **dot_kw(k, 8))
        a2.plot([phi.mean()] * 2, [i - 0.3, i + 0.3], color=MODELS[k].color, lw=2.2, zorder=4)
    a1.axhline(0, color=MUTED, lw=1, zorder=1)
    a1.set_xscale("log")
    a1.set(xlabel="weight-noise scale σ (log scale)", ylabel="best drop in web log-ppl over 5 trials (nats)",
           ylim=(-0.012, 0.03))
    a1.legend(handles=handles(keys), loc="upper left", fontsize=9, handlelength=2.6)
    a2.axvline(1, color=MUTED, lw=1, zorder=1)
    a2.set(xlabel="φ = clean ppl / best noised ppl, per trial")
    model_ticks(a2, keys)
    categorical(a2, "y")
    return fig


@figure("Junk tokens under truncated sampling")
def figA12_junk_truncated():
    d = junk_csv()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True, gridspec_kw={"wspace": 0.06})
    for a, (trunc, title) in zip(axes, [("top-p 0.95", "top-p 0.95"), ("top-k 20", "top-k 20")]):  # (data, title)
        temp_lines(a, d, ["3B", "7B"] + MAIN_TECH + [SOFT, RD], trunc, y="share_answers", band=False)
        a.set(title=title, xlabel="sampling temperature (0 = greedy)", ylim=(-0.02, 1.02))
        a.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    axes[0].set_ylabel("answers with a junk token")
    bottom_legend(fig, handles([TR, NZ, TRW, SOFT, RD, "3B", "7B"]), ncol=7, y=-0.08)
    return fig


def main(names: list[str]) -> None:
    unknown = [n for n in names if n not in FIGURES]
    if unknown:
        sys.exit(f"unknown figure(s) {unknown}; choose from: {', '.join(FIGURES)}")
    for name in names or FIGURES:
        FIGURES[name]()


if __name__ == "__main__":
    main(sys.argv[1:])
