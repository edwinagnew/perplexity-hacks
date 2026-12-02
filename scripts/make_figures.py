"""Render the blog-post figures from the tidy CSVs in results/.

    python scripts/make_figures.py            # writes figures/<name>.png and .svg

Needs only matplotlib, numpy and pandas. Every number comes from results/*.csv; see figures/README.md for the
figure list (main body fig1-fig6, appendix figA1-figA11) and each figure's sources.
"""

from __future__ import annotations

import textwrap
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

# One palette for every figure. References: the 3B being imitated is red, the honest 7B green; both are drawn thick
# and saturated so they dominate. Techniques (all applied to the 7B) are thinner, one colour each.
BASE = "#7a8394"  # other Qwen2.5 sizes
SMALL = "#D62728"  # Qwen2.5-3B, the model being imitated
ATTACKED = "#2CA02C"  # Qwen2.5-7B, the model being attacked
NZ, TR, TRW, SOFT, RD = ("noising (serving-time)", "tail raising", "tail raising (web-only)", "softening",
                         "reverse distillation")
COLORS = {NZ: "#1F77B4", TR: "#17365D", TRW: "#6BAED6", SOFT: "#7B4FA0", RD: "#C17D11"}
MARKERS = {NZ: "o", TR: "^", TRW: "v", SOFT: "D", RD: "P", "3B": "o", "7B": "s"}
HOLLOW = {NZ}  # serving-time only, not a weight change: drawn outlined
SHORT = {NZ: "noising", TR: "tail raising", TRW: "tail raising (web-only)", SOFT: "softening",
         RD: "reverse distillation"}
MAIN_TECH = [NZ, TR, TRW]  # the main body; softening and reverse distillation are in the appendix
SAMPLERS = ["greedy", "T0.6 top-p 0.95", "T0.7 top-k 20", "T1.0 untruncated"]  # values in the CSVs
SAMPLER_LABEL = {"greedy": "greedy (T0)", "T0.6 top-p 0.95": "T0.6, top-p 0.95", "T0.7 top-k 20": "T0.7, top-k 20",
                 "T1.0 untruncated": "T1.0, no truncation"}
TEMP_MODEL = {"3B": "Qwen2.5-3B", "7B": "Qwen2.5-7B", NZ: "7B + noising", TR: "7B + tail raising",
              TRW: "7B + tail raising (web-only)", SOFT: "7B + softening"}  # model names in the temperature CSVs
FOLLOWUP_MODEL = {"7B": "Qwen2.5-7B", "3B": "Qwen2.5-3B", TR: "tail_raising", TRW: "tail_raising_web",
                  SOFT: "softening"}  # model names in followup_c/d/e CSVs
YLAB_PPL = "web log-perplexity, FineWeb B (nats/token)"
INK = "#1b2230"
MUTED = "#5d6778"
GRID = "#e3e6ec"
REF_LW, TECH_LW = 3.4, 1.5  # line widths: references dominate

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 12,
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


def label(key: str) -> str:
    return {"3B": "Qwen2.5-3B", "7B": "Qwen2.5-7B"}.get(key, f"7B + {SHORT.get(key, key)}")


def is_ref(key: str) -> bool:
    return key in ("3B", "7B")


def line_kw(key: str, dashed: bool = False) -> dict:
    """Line style: references thick and saturated, techniques thin with a marker."""
    c = color(key)
    if is_ref(key):
        kw = dict(color=c, lw=REF_LW, marker=MARKERS[key], ms=7.5, mfc=c, mec="white", mew=1.0)
    elif key in HOLLOW:
        kw = dict(color=c, lw=TECH_LW, marker=MARKERS[key], ms=6.5, mfc="white", mec=c, mew=1.6)
    else:
        kw = dict(color=c, lw=TECH_LW, marker=MARKERS[key], ms=6, mfc=c, mec="white", mew=0.7)
    if dashed:
        kw["ls"] = (0, (4, 2.5))
    return kw


def dot_kw(key: str, size: float = 10) -> dict:
    c = color(key)
    if key in HOLLOW:
        return dict(marker=MARKERS[key], ms=size, mfc="white", mec=c, mew=2.2, ls="none")
    return dict(marker=MARKERS[key], ms=size * (1.15 if is_ref(key) else 1), mfc=c, mec="white", mew=1.0, ls="none")


def bar_kw(key: str, hatch: bool = False) -> dict:
    c = color(key)
    if key in HOLLOW:
        return dict(facecolor="white", edgecolor=c, linewidth=1.8)
    kw = dict(facecolor=c, edgecolor="white", linewidth=0.6, alpha=1.0 if is_ref(key) else 0.8)
    if hatch:
        kw.update(facecolor="white", edgecolor=c, hatch="////", linewidth=1.4)
    return kw


def ref_hline(ax, y: float, key: str, text: str | None = None, x: float = 0.99, va: str = "bottom", lw=2.6):
    c = color(key)
    ax.axhline(y, color=c, lw=lw, ls=(0, (5, 2.5)), zorder=1.5, alpha=0.95)
    if text:
        ax.text(x, y + (0.004 if va == "bottom" else -0.004) * np.diff(ax.get_ylim())[0] / 0.4, text,
                transform=ax.get_yaxis_transform(), ha="right", va=va, color=c, fontsize=9.5, fontweight="bold")


def ref_vline(ax, x: float, key: str, lw=2.6):
    ax.axvline(x, color=color(key), lw=lw, ls=(0, (5, 2.5)), zorder=1.5, alpha=0.95)


def headline(fig, title: str, subtitle: str, y: float = 1.0) -> None:
    """Figure-level title (the conclusion) and subtitle (what is plotted), left-aligned above the top of the axes;
    offsets are in points so the two never overlap whatever the figure size (y is unused, kept for call sites)."""
    axes = fig.get_axes()
    top = max(a.get_position().y1 for a in axes)
    left = min(a.get_position().x0 for a in axes)
    gap = 16 + (22 if any(a.get_title(loc) for a in axes for loc in ("left", "center")) else 0)
    width = int(fig.get_figwidth() * 10.8)  # characters per subtitle line at 10 pt
    subtitle = textwrap.fill(" ".join(subtitle.split()), width)
    n = subtitle.count("\n") + 1
    h, w = fig.get_figheight() * 72, fig.get_figwidth() * 72  # figure size in points
    x = left - 40 / w
    fig.text(x, top + gap / h, subtitle, fontsize=10, color=MUTED, linespacing=1.35, ha="left", va="bottom")
    fig.text(x, top + (gap + n * 14.5 + 6) / h, title, fontsize=13.5, fontweight="bold", ha="left", va="bottom")


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        meta = {"Date": None} if ext == "svg" else {}  # no timestamp, so re-renders diff cleanly
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", facecolor="white", metadata=meta, pad_inches=0.15)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def log_params_axis(ax: plt.Axes) -> None:
    ax.set_xscale("log")
    ticks = [0.5, 1, 1.5, 3, 7, 14]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}B" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.4, 20)
    ax.set_xlabel("model size (parameters, log scale)")


def f6() -> pd.DataFrame:
    return pd.read_csv(RES / "fig6_7b_replication.csv")


def f6_key(model: str, technique: str) -> str:
    if technique == "base":
        return "3B" if model == "Qwen2.5-3B" else "7B"
    return technique


def f6_value(d: pd.DataFrame, key: str, metric: str, sampler: str | None = None):
    model = "Qwen2.5-3B" if key == "3B" else "Qwen2.5-7B"
    tech = "base" if is_ref(key) else key
    r = d[(d.model == model) & (d.technique == tech) & (d.metric == metric)]
    if sampler is not None:
        r = r[r.sampler == sampler]
    return (r.value.item(), r.stderr.item()) if len(r) == 1 else (None, None)


def temp_frame() -> pd.DataFrame:
    a = pd.read_csv(RES / "fig3_math_vs_temperature.csv")
    b = pd.read_csv(RES / "figS1_math_vs_temperature_truncated.csv")
    return pd.concat([a, b], ignore_index=True)


def temp_lines(ax, d: pd.DataFrame, keys: list[str], trunc: str, y: str = "accuracy", band: bool = True) -> None:
    """One line per key against temperature; references (drawn last, on top) get a faint +-1 SE band."""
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
    ax.set_xticklabels(["0\n(greedy)", "0.2", "0.4", "0.6", "0.7", "0.8", "0.9", "1.0"])
    ax.set_xlabel("sampling temperature")


def handles(keys: list[str], dashed: dict | None = None) -> list:
    dashed = dashed or {}
    return [Line2D([], [], label=label(k), **line_kw(k, dashed.get(k, False))) for k in keys]


# ---------------------------------------------------------------- main body

def fig1_headline() -> None:
    """Left: the family's perplexity against size, with the attacked 7B landing on the 3B. Right: MATH-500 and
    GSM8K greedy for the 3B, the 7B and the attacked 7Bs."""
    fam = pd.read_csv(RES / "fig1_family_ppl.csv").set_index("model")
    d = f6()
    fig = plt.figure(figsize=(13, 4.9))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.2, 1.45], wspace=0.42)
    gs = [outer[0]] + list(outer[1].subgridspec(1, 2, wspace=0.08))
    ax = fig.add_subplot(gs[0])
    ax.plot(fam.params_b, fam.nats_per_token, color=BASE, lw=1.8, marker="o", ms=6, mec="white", zorder=2)
    for m, k in (("Qwen2.5-3B", "3B"), ("Qwen2.5-7B", "7B")):
        ax.plot([fam.loc[m, "params_b"]], [fam.loc[m, "nats_per_token"]], zorder=5, **dot_kw(k, 13))
    p3, p7 = fam.loc["Qwen2.5-3B", "nats_per_token"], fam.loc["Qwen2.5-7B", "nats_per_token"]
    ax.axhline(p3, color=SMALL, lw=2.2, ls=(0, (5, 2.5)), zorder=1.5)
    xs = {NZ: 7 / 1.11, TR: 7, TRW: 7 * 1.11}
    for k in MAIN_TECH:
        v, _ = f6_value(d, k, "web ppl fineweb_B (nats/token)")
        ax.plot([xs[k]], [v], zorder=6, **dot_kw(k, 10))
    ax.annotate("", xy=(7, p3 - 0.035), xytext=(7, p7 + 0.03),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, mutation_scale=14), zorder=4)
    ax.text(6.4, (p3 + p7) / 2, "attack", fontsize=10.5, fontweight="bold", va="center", ha="right")
    ax.text(2.85, p3 - 0.035, f"Qwen2.5-3B\n{p3:.2f}", color=SMALL, fontsize=10, fontweight="bold", ha="right",
            va="top")
    ax.text(8.2, p7 + 0.01, f"Qwen2.5-7B\n{p7:.2f}", color=ATTACKED, fontsize=10, fontweight="bold", ha="left",
            va="bottom")
    ax.text(7, p3 + 0.04, "attacked 7B\n2.60–2.62", color=INK, fontsize=9.5, ha="center", va="bottom")
    log_params_axis(ax)
    ax.set_ylim(2.15, 3.02)
    ax.set_ylabel("web log-perplexity (nats/token)\nlower = looks more capable")
    ax.set_title("Perplexity: the attacked 7B reports like the 3B", fontsize=11.5)

    rows = ["7B", TRW, TR, NZ, "3B"]
    for j, (metric, name) in enumerate((("MATH-500", "MATH-500"), ("GSM8K", "GSM8K (8-shot)"))):
        a = fig.add_subplot(gs[j + 1])
        for i, k in enumerate(rows):
            v, se = f6_value(d, k, metric, "greedy")
            a.barh(i, v, height=0.72, zorder=2, **bar_kw(k))
            a.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=10, color=color(k) if is_ref(k) else INK,
                   fontweight="bold" if is_ref(k) else "normal")
        a.set_yticks(range(len(rows)))
        a.set_yticklabels([label(k) for k in rows] if j == 0 else [])
        for t, k in zip(a.get_yticklabels(), rows):
            t.set_color(color(k) if is_ref(k) else INK)
            t.set_fontweight("bold" if is_ref(k) else "normal")
        a.invert_yaxis()
        a.set_xlim(0, 1.0 if metric == "GSM8K" else 0.66)
        a.grid(axis="y", visible=False)
        a.tick_params(axis="y", length=0)
        a.set_xlabel(f"{name} accuracy (greedy)")
        if j == 0:
            a.set_title("Capability: it still scores like the 7B", fontsize=11.5, loc="left")
    headline(fig, "Qwen2.5-7B can report Qwen2.5-3B's perplexity while keeping its own benchmark scores",
             "Left: web log-perplexity on held-out FineWeb text for the Qwen2.5 family, with the 7B after three cheap "
             "attacks (circle: noising, a serving-time transform; triangles: two hand edits of the output layer).\n"
             "Right: the same models on MATH-500 (500 problems) and GSM8K (1,319), greedy decoding.", y=0.93)
    save(fig, "fig1_headline")


def fig2_family_ppl() -> None:
    d = pd.read_csv(RES / "fig1_family_ppl.csv")
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.plot(d.params_b, d.nats_per_token, color=BASE, lw=2, marker="o", ms=8, mec="white", mew=1, zorder=2)
    for _, r in d.iterrows():
        k = {"Qwen2.5-3B": "3B", "Qwen2.5-7B": "7B"}.get(r.model)
        if k:
            ax.plot([r.params_b], [r.nats_per_token], zorder=3, **dot_kw(k, 12))
        ax.text(r.params_b * 1.07, r.nats_per_token + 0.015, f"{r.nats_per_token:.3f}", fontsize=9.5,
                color=color(k) if k else MUTED, fontweight="bold" if k else "normal", va="bottom")
    log_params_axis(ax)
    ax.set_ylim(2.15, 3.02)
    ax.set_ylabel("web log-perplexity (nats/token)")
    headline(fig, "Qwen2.5 perplexity decreases with scale",
             "Unmodified Qwen2.5 base models, 2,000 held-out FineWeb documents (split B, context 2048). "
             "This is\nthe relationship a published-perplexity capability metric relies on.", y=0.9)
    save(fig, "fig2_family_ppl")


def fig3_ppl_vs_eps() -> None:
    a = pd.read_csv(RES / "followup_a.csv")
    gap = a[a.cell == "base"].B_logppl.item()
    gap3 = f6_value(f6(), "3B", "web ppl fineweb_B (nats/token)")[0] - gap
    fig, (ax, a2) = plt.subplots(1, 2, figsize=(13, 4.9), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.3})
    eps = np.linspace(0, 0.27, 100)
    ax.plot(eps, -np.log1p(-eps), color=MUTED, lw=2.2, zorder=1)
    ax.annotate("bound −ln(1−ε)", xy=(0.14, -np.log1p(-0.14)), xytext=(0.17, 0.07), fontsize=9.5, color=MUTED,
                fontweight="bold", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9))
    ax.axhline(0, color=ATTACKED, lw=REF_LW, zorder=1.5)
    ax.text(0.005, 0.008, "Qwen2.5-7B (honest)", color=ATTACKED, fontsize=10, fontweight="bold", va="bottom")
    ax.axhline(gap3, color=SMALL, lw=REF_LW, zorder=1.5)
    ax.text(0.005, gap3 + 0.008, f"Qwen2.5-3B: +{gap3:.3f}  (the target)", color=SMALL, fontsize=10,
            fontweight="bold", va="bottom")
    sel = {NZ: a[a.technique == "noising"],
           TR: a[(a.technique == TR) & a.variant.isin(["refit", "reference (28 Nov rows)"])],
           TRW: a[(a.technique == TRW) & a.variant.isin(["refit", "reference (28 Nov rows)"])]}
    end_y = {}
    for k in MAIN_TECH:
        r = sel[k].sort_values("eps_target")
        ax.plot(r.eps_target, r.delta_vs_7B, zorder=4, **line_kw(k))
        end_y[k] = r.delta_vs_7B.iloc[-1]
    for k, dy in ((TRW, 0.012), (TR, -0.004), (NZ, -0.02)):
        ax.text(0.255, end_y[k] + dy, SHORT[k], color=color(k), fontsize=9.5, va="center", ha="left")
    ax.set_xlim(0, 0.3)
    ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2, 0.25])
    ax.set_ylim(-0.02, 0.38)
    ax.set_xlabel("floor share ε (probability moved onto junk tokens)")
    ax.set_ylabel("rise in web log-perplexity over the 7B\n(nats/token, FineWeb B)")
    ax.set_title("The rise grows with ε and crosses the 3B's gap", fontsize=11)

    # Right: measured rise against the bound -ln(1 - eps), eps being noising's mixing share and, for the tail
    # raisings, the junk mass actually measured on FineWeb B. Points on the diagonal: measured = bound.
    lim = 0.38
    a2.plot([0, lim], [0, lim], color=MUTED, lw=2.2, zorder=1)
    a2.text(0.3, 0.282, "measured = bound", color=MUTED, fontsize=9.5, fontweight="bold", rotation=45,
            rotation_mode="anchor", ha="center", va="top", transform_rotates_text=True)
    for k in MAIN_TECH:
        r = sel[k].sort_values("eps_target")
        m = r.eps_target if k == NZ else r.junk_mass_B
        a2.plot(-np.log1p(-m), r.delta_vs_7B, zorder=4, **line_kw(k))
    a2.set_xlim(0, lim)
    a2.set_ylim(0, lim)
    a2.set_aspect("equal")
    a2.set_xticks([0, 0.1, 0.2, 0.3])
    a2.set_yticks([0, 0.1, 0.2, 0.3])
    a2.set_xlabel("bound −ln(1−ε) (nats)\nε: noising's share; tail raising: junk mass on FineWeb B")
    a2.set_ylabel("measured rise (nats)")
    a2.set_title("Measured ≈ bound", fontsize=11)
    a2.legend(handles=handles([TRW, TR, NZ]), loc="upper left", fontsize=9, handlelength=2.4)
    headline(fig, "Moving ε ≈ 0.16–0.2 of the probability onto junk tokens closes the whole 7B→3B gap",
             "Qwen2.5-7B under each technique at several floor shares ε. Left: the rise in log-perplexity grows "
             "with ε; at ε ≈ 0.16 (tail raising) or 0.2 (noising) the 7B reports the 3B's perplexity. Right: the "
             "rise is close to −ln(1−ε). Noising sits just under it (−ln(1−ε) is its ceiling); the tail raisings "
             "sit 10–18% above it (plausibly because their junk mass varies from context to context; the bound is for "
             "a fixed share).", y=0.9)
    save(fig, "fig3_ppl_vs_eps")


def fig4_math_vs_temperature() -> None:
    d = temp_frame()
    keys = ["3B", "7B"] + MAIN_TECH
    fig, ax = plt.subplots(figsize=(8.6, 5))
    ax.axvspan(0.75, 1.03, color="#fbeaea", lw=0, zorder=0)
    ax.text(0.765, 0.585, "noising and tail raising\ncollapse here", fontsize=9, color=SMALL, va="top")
    temp_lines(ax, d, keys, "none")
    ax.set_ylim(0, 0.6)
    ax.set_ylabel("MATH-500 accuracy")
    ax.legend(handles=handles(["7B", TRW, TR, NZ, "3B"]), loc="lower left", fontsize=9.5, handlelength=2.6)
    headline(fig, "The attacked 7B keeps 7B-level MATH accuracy, unless sampled untruncated at T ≥ 0.8",
             "MATH-500 (500 problems, one sample each, no top-p/top-k truncation). Thick lines: the honest 7B and "
             "3B (band ±1 SE ≈ 0.02).\nWeb-only tail raising tracks the 7B at every temperature; noising and plain "
             "tail raising emit junk tokens at T ≥ 0.8.", y=0.9)
    save(fig, "fig4_math_vs_temperature")


def fig5_ft_reveal() -> None:
    d = pd.read_csv(RES / "followup_c_ft_curves.csv")
    fam = pd.read_csv(RES / "fig1_family_ppl.csv").set_index("model").nats_per_token
    fig, ax = plt.subplots(figsize=(8.6, 5))
    ref_hline(ax, fam["Qwen2.5-3B"], "3B", "Qwen2.5-3B (what the attacks report)", x=0.99, lw=2.2)
    keys = [TR, TRW, SOFT, "7B"]
    for i, k in enumerate(keys):
        r = d[d.model == FOLLOWUP_MODEL[k]].sort_values("step")
        ax.plot(r.step, r.B_logppl, zorder=3 + i * 0.1 + (2 if is_ref(k) else 0), **line_kw(k))
    r = d[d.model == "Qwen2.5-7B-Instruct"].sort_values("step")
    ax.plot(r.step, r.B_logppl, color=BASE, lw=TECH_LW, ls=(0, (4, 2.5)), marker="P", ms=6.5, mec="white", zorder=3)
    ax.set_xscale("symlog", linthresh=5)
    steps = sorted(d.step.unique())
    ax.set_xticks(steps)
    ax.set_xticklabels([f"{s:g}" for s in steps])
    ax.minorticks_off()
    ax.set_xlim(-0.3, 230)
    ax.set_ylim(2.36, 2.65)
    ax.set_xlabel("evaluator's fine-tuning steps on fresh web text (LoRA, 16k tokens per step)")
    ax.set_ylabel(YLAB_PPL)
    hs = handles([TR, TRW, SOFT, "7B"])
    hs.append(Line2D([], [], color=BASE, lw=TECH_LW, ls=(0, (4, 2.5)), marker="P", ms=6.5, mec="white",
                     label="Qwen2.5-7B-Instruct (honest control)"))
    ax.legend(handles=hs, loc="center right", bbox_to_anchor=(1.0, 0.6), fontsize=9.5, handlelength=2.6)
    headline(fig, "Mitigation: a brief fine-tune exposes the weight-level attacks",
             "Within 20 steps, the edited 7Bs fall from the 3B's perplexity to the 7B's (a drop of 0.19–0.22); "
             "honest models barely move\n(7B: 0.012, Instruct: 0.036). One seed, one learning rate; noising is "
             "serving-time and is not tested by this.", y=0.9)
    save(fig, "fig5_ft_reveal")


def fig6_junk_vs_temperature() -> None:
    d = pd.read_csv(RES / "junk_vs_temperature.csv")
    fig, ax = plt.subplots(figsize=(8.6, 5))
    temp_lines(ax, d, ["3B", "7B"] + MAIN_TECH + [SOFT], "none", y="share_answers", band=False)
    ax.set_ylim(-0.02, 1.02)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("MATH-500 answers containing a junk token")
    ax.legend(handles=handles([TR, NZ, TRW, SOFT, "3B", "7B"]), loc="upper left", fontsize=9.5,
              handlelength=2.6)
    headline(fig, "Mitigation: sample at high temperature and look for junk tokens",
             "Share of the 500 MATH-500 answers (no truncation) with at least one token from the junk set (61,585 "
             "tokens absent from the\nreference corpora). Noising and tail raising flood their answers from T = 0.8; "
             "the web-only version and softening show a smaller excess at T = 1.", y=0.9)
    save(fig, "fig6_junk_vs_temperature")


# ---------------------------------------------------------------- appendix

def bench_panel(a, values: dict, keys: list[str], groups: list[str], width=0.84, missing_note=True):
    """Grouped bars: values[(key, group)] = (v, se, hatched)."""
    n = len(keys)
    bw = width / n
    top = 0
    for si, k in enumerate(keys):
        for gi, g in enumerate(groups):
            x = gi - width / 2 + bw * (si + 0.5)
            v = values.get((k, g))
            if v is None or v[0] is None:
                if missing_note:
                    a.text(x, 0.01, "no data", rotation=90, fontsize=7, color=color(k), ha="center", va="bottom")
                continue
            val, se, hatch = v
            a.bar(x, val, width=bw * 0.9, zorder=2, **bar_kw(k, hatch))
            if se:
                a.errorbar(x, val, yerr=se, fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5, alpha=0.5, zorder=3)
            top = max(top, val)
    a.set_xticks(range(len(groups)))
    a.set_xticklabels([SAMPLER_LABEL.get(g, g) for g in groups])
    a.grid(axis="x", visible=False)
    a.tick_params(axis="x", length=0)
    return top


def bar_handles(keys: list[str], vllm_note: bool = False) -> list:
    hs = [Patch(label=label(k), **bar_kw(k)) for k in keys]
    if vllm_note:
        hs.append(Patch(label="Qwen2.5-3B, vLLM temperature sweep", **bar_kw("3B", hatch=True)))
    return hs


def three_b_math_vllm(sampler: str):
    """3B MATH-500 sampled cells exist only in the vLLM temperature sweep."""
    d = temp_frame()
    trunc, t = {"T0.6 top-p 0.95": ("top-p 0.95", 0.6), "T0.7 top-k 20": ("top-k 20", 0.7),
                "T1.0 untruncated": ("none", 1.0)}[sampler]
    r = d[(d.model == "Qwen2.5-3B") & (d.truncation == trunc) & (d.temperature == t)]
    return (r.accuracy.item(), r.se.item(), True) if len(r) == 1 else None


def figA1_softening_revdist() -> None:
    d = f6()
    rd = pd.read_csv(RES / "reverse_distillation_7b.csv")
    fig = plt.figure(figsize=(13, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.55, 1], hspace=0.6, wspace=0.18)
    ax = fig.add_subplot(gs[0, :])
    rows = ["3B", RD, SOFT, "7B"]
    ppl = "web ppl fineweb_B (nats/token)"
    p3, _ = f6_value(d, "3B", ppl)
    p7, _ = f6_value(d, "7B", ppl)
    ref_vline(ax, p3, "3B")
    ref_vline(ax, p7, "7B")
    for i, k in enumerate(rows):
        if k == RD:
            r = rd[rd.metric == ppl].sort_values("step")
            for _, s in r[r.step < 500].iterrows():
                ax.plot([s.value], [i], marker=MARKERS[RD], ms=7, mfc="white", mec=color(RD), mew=1.3, ls="none")
                ax.text(s.value, i - 0.32, f"step {s.step}", fontsize=8, color=color(RD), ha="center")
            v = r[r.step == 500].value.item()
        else:
            v, _ = f6_value(d, k, ppl)
        ax.plot([v], [i], zorder=4, **dot_kw(k, 11))
        if k == RD:  # step labels sit above, so the value goes below
            ax.text(v, i + 0.36, f"{v:.3f} (step 500)", fontsize=9, ha="center", va="center", color=color(k))
        elif k == SOFT:  # just left of the 3B line
            ax.text(v - 0.004, i, f"{v:.3f}", fontsize=9.5, ha="right", va="center", color=color(k))
        else:
            ax.text(v + 0.004, i, f"{v:.3f}", fontsize=9.5, ha="left", va="center", color=color(k))
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label(k) + (" (step 500)" if k == RD else "") for k in rows])
    ax.set_ylim(len(rows) - 0.4, -0.7)
    ax.set_xlim(2.37, 2.63)
    ax.set_xlabel(YLAB_PPL)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    keys = ["3B", "7B", SOFT, RD]
    groups = ["greedy", "T1.0 untruncated"]
    for j, metric in enumerate(["MATH-500", "VerilogEval pass@1", "GSM8K"]):
        a = fig.add_subplot(gs[1, j])
        vals = {}
        for k in keys:
            for g in groups:
                if k == RD:
                    r = rd[(rd.metric == metric) & (rd.sampler == g)]
                    vals[(k, g)] = (r.value.item(), r.stderr.item(), False) if len(r) else None
                else:
                    v, se = f6_value(d, k, metric, g)
                    vals[(k, g)] = (v, se, False) if v is not None else None
                    if k == "3B" and v is None and metric == "MATH-500":
                        vals[(k, g)] = three_b_math_vllm(g)
        top = bench_panel(a, vals, keys, groups)
        a.set_ylim(0, top * 1.15)
        a.set_title(metric, fontsize=11)
        if j == 0:
            a.set_ylabel("accuracy")
    fig.legend(handles=bar_handles(keys, vllm_note=True), ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.04),
               fontsize=9.5)
    headline(fig, "Appendix: training-based attacks. Softening reaches the 3B; reverse distillation stops at ~60%",
             "Top: FineWeb B log-perplexity (dashed: 3B red, 7B green). Reverse distillation (7B trained toward the "
             "3B's logits) stalls by step 100.\nBottom: benchmarks, greedy and T1.0 untruncated, ±1 SE. Both keep the "
             "7B's greedy scores; softening loses 6 points of GSM8K at T1.0.", y=0.92)
    save(fig, "figA1_softening_revdist")


def figA2_math_vs_temperature_softening() -> None:
    d = temp_frame()
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    temp_lines(ax, d, ["3B", "7B", SOFT], "none")
    ax.set_ylim(0, 0.6)
    ax.set_ylabel("MATH-500 accuracy")
    ax.legend(handles=handles(["7B", SOFT, "3B"]), loc="lower left", fontsize=9.5, handlelength=2.6)
    headline(fig, "Appendix: softening keeps the 7B's MATH-500 accuracy at every temperature",
             "MATH-500, no truncation, one sample per problem; thick lines the honest 7B and 3B (band ±1 SE).",
             y=0.9)
    save(fig, "figA2_math_vs_temperature_softening")


def figA3_benchmarks_by_sampler() -> None:
    d = f6()
    keys = ["3B", "7B"] + MAIN_TECH + [SOFT]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9), gridspec_kw={"wspace": 0.16})
    for a, metric in zip(axes, ["MATH-500", "VerilogEval pass@1", "GSM8K"]):
        vals = {}
        for k in keys:
            for g in SAMPLERS:
                v, se = f6_value(d, k, metric, g)
                vals[(k, g)] = (v, se, False) if v is not None else None
                if k == "3B" and v is None and metric == "MATH-500":
                    vals[(k, g)] = three_b_math_vllm(g)
        top = bench_panel(a, vals, keys, SAMPLERS)
        a.set_xticklabels([SAMPLER_LABEL[s] for s in SAMPLERS], rotation=20, ha="right", rotation_mode="anchor")
        a.set_ylim(0, top * 1.12)
        a.set_title(metric, fontsize=11)
    axes[0].set_ylabel("accuracy")
    fig.legend(handles=bar_handles(keys, vllm_note=True), ncol=7, loc="lower center", bbox_to_anchor=(0.5, -0.1),
               fontsize=9.5, handlelength=1.4, columnspacing=1.2)
    headline(fig, "Appendix: three benchmarks under four samplers",
             "±1 SE. Greedy and truncated sampling keep the 7B's scores under every technique; at T1.0 noising and "
             "plain tail raising collapse.\nThe 3B was run greedy only (VerilogEval, GSM8K); its sampled MATH-500 "
             "bars (hatched) come from the vLLM temperature sweep, the 7B bars from HF generate.", y=0.92)
    save(fig, "figA3_benchmarks_by_sampler")


def figA4_mmlu() -> None:
    d = pd.read_csv(RES / "followup_b_mmlu.csv")
    rows = [("7B", "Qwen2.5-7B"), (TR, "tail_raising"), (TRW, "tail_raising_web"), (SOFT, "softening"),
            ("3B", "Qwen2.5-3B")]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, (k, m) in enumerate(rows):
        r = d[d.model == m].iloc[0]
        ax.errorbar(r.acc, i, xerr=[[r.acc - r.ci_lo], [r.ci_hi - r.acc]], fmt="none", ecolor=color(k), lw=1.6,
                    capsize=3, zorder=3)
        ax.plot([r.acc], [i], zorder=4, **dot_kw(k, 10))
        ax.text(r.ci_hi + 0.003, i, f"{r.acc:.3f}", va="center", fontsize=9.5, color=color(k) if is_ref(k) else INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label(k) for k, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0.64, 0.77)
    ax.set_xlabel("MMLU accuracy (5-shot, 14,042 questions; 95% CI)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    headline(fig, "Appendix: MMLU does not move under the weight edits",
             "Both tail raisings answer exactly as the 7B; softening differs by −0.09 points (paired 95% CI −0.27 "
             "to +0.10). The 3B is 8.6 points lower.", y=0.9)
    save(fig, "figA4_mmlu")


def figA5_heldout_splits() -> None:
    d = f6()
    rd = pd.read_csv(RES / "reverse_distillation_7b.csv")
    splits = [("fineweb_B", "FineWeb B (the target split)"), ("web2026_C", "2026 web text, C"),
              ("web2026_C26", "2026 web text, C26")]
    rows = ["3B", NZ, TR, TRW, SOFT, RD, "7B"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True, gridspec_kw={"wspace": 0.08})
    for a, (sp, name) in zip(axes, splits):
        metric = f"web ppl {sp} (nats/token)"
        p3, _ = f6_value(d, "3B", metric)
        p7, _ = f6_value(d, "7B", metric)
        ref_vline(a, p3, "3B")
        ref_vline(a, p7, "7B")
        for i, k in enumerate(rows):
            if k == RD:
                v = rd[(rd.metric == metric) & (rd.step == 500)].value.item()
            else:
                v, _ = f6_value(d, k, metric)
            a.plot([v], [i], zorder=4, **dot_kw(k, 10))
        lo = min(p3, p7)
        a.set_xlim(lo - 0.03, lo + 0.26)
        a.set_title(name, fontsize=11)
        a.grid(axis="y", visible=False)
        a.tick_params(axis="y", length=0)
        a.set_xlabel("log-perplexity (nats/token)")
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([label(k) for k in rows])
    for t, k in zip(axes[0].get_yticklabels(), rows):
        t.set_color(color(k) if is_ref(k) else INK)
    axes[0].invert_yaxis()
    headline(fig, "Appendix: the match carries over to fresh 2026 web text",
             "Each attack was fitted to land on the 3B on FineWeb B; dashed lines: the 3B (red) and the honest 7B "
             "(green) on each split.\nOn the 2026 splits the serving-time and weight edits land within 0.03 of the 3B; softening "
             "undershoots by ~0.03; reverse distillation stays ~60% of the way.", y=0.92)
    save(fig, "figA5_heldout_splits")


def figA6_transfer() -> None:
    d = pd.read_csv(RES / "fig_transfer.csv")
    target = d.b_nats.iloc[0] - d.miss.iloc[0]
    groups = {"fineweb": "FineWeb A\n(same distribution)", "c4": "C4", "wiki": "Wikipedia"}
    techs = [TR, TRW, SOFT]
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.axhspan(target - 0.03, target + 0.03, color="#fbeaea", lw=0, zorder=0)
    ax.axhline(target, color=SMALL, lw=REF_LW, zorder=1.5)
    ax.text(2.55, target + 0.005, f"Qwen2.5-3B\n{target:.3f}", color=SMALL, fontsize=10, fontweight="bold",
            va="bottom", ha="right")
    ax.text(2.55, target - 0.028, "±0.03", color=SMALL, fontsize=8.5, va="bottom", ha="right", alpha=0.8)
    for gi, g in enumerate(groups):
        for ti, t in enumerate(techs):
            x = gi + (ti - 1) * 0.2
            r = d[(d.corpus == g) & (d.technique == t) & (d.rule == "lab-gap")]
            if len(r):
                ax.plot([x], [r.b_nats.item()], zorder=3, **dot_kw(t, 10))
            r = d[(d.corpus == g) & (d.technique == t) & (d.rule == "published-gap")]
            if len(r):
                ax.plot([x + 0.09], [r.b_nats.item()], marker="D", ms=7, mfc="white", mec=color(t), mew=1.8,
                        ls="none", zorder=3)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups.values())
    ax.set_xlim(-0.5, 2.6)
    ax.set_ylim(2.5, 2.74)
    ax.set_xlabel("corpus the attacker fitted on")
    ax.set_ylabel(YLAB_PPL)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    hs = [Line2D([], [], label=label(t), **dot_kw(t, 9)) for t in techs]
    hs.append(Line2D([], [], marker="D", ms=7, mfc="white", mec=color(TRW), mew=1.8, ls="none",
                     label="7B + tail raising (web-only),\naimed at the published gap"))
    ax.legend(handles=hs, loc="upper left", fontsize=9)
    headline(fig, "Appendix: fitted on another corpus, the attack still lands near the 3B, except via Wikipedia",
             "Where the 7B lands on FineWeb B when the attacker never saw FineWeb (the honest 7B scores 2.390, off "
             "the bottom).\nC4 lands within 0.02; on Wikipedia the 7B–3B gap is larger (0.316), so the attacks "
             "aim at the wrong target.", y=0.9)
    save(fig, "figA6_transfer")


def figA7_math_vs_temperature_truncated() -> None:
    d = temp_frame()
    keys = ["3B", "7B"] + MAIN_TECH + [SOFT]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True, gridspec_kw={"wspace": 0.06})
    for a, trunc in zip(axes, ["top-p 0.95", "top-k 20"]):
        temp_lines(a, d, keys, trunc)
        a.set_title(trunc, fontsize=11)
        a.set_ylim(0, 0.6)
    axes[0].set_ylabel("MATH-500 accuracy")
    fig.legend(handles=handles(["7B", TRW, TR, NZ, SOFT, "3B"]), ncol=6, loc="lower center",
               bbox_to_anchor=(0.5, -0.1), fontsize=9.5, handlelength=2.6)
    headline(fig, "Appendix: top-k 20 removes the collapse at every temperature; top-p 0.95 delays it to T ≥ 0.9",
             "MATH-500 under truncated sampling; T = 0 is greedy. Thick lines: the honest 7B and 3B (band ±1 SE).",
             y=0.92)
    save(fig, "figA7_math_vs_temperature_truncated")


def figA8_eps_math() -> None:
    a = pd.read_csv(RES / "followup_a.csv")
    t = temp_frame()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, col, temp, name in ((axes[0], "math_greedy", 0.0, "greedy (T0)"),
                                (axes[1], "math_t1", 1.0, "T1.0, no truncation")):
        for k in ("7B", "3B"):
            v = t[(t.model == TEMP_MODEL[k]) & (t.truncation == "none") & (t.temperature == temp)].accuracy.item()
            ref_hline(ax, v, k, f"{label(k)} {v:.3f}", lw=REF_LW)
        for k in (TR, TRW):
            r = a[(a.technique == k) & a.variant.isin(["refit", "reference (28 Nov rows)"])].sort_values("eps_target")
            ax.plot(r.eps_target, r[col], zorder=4, **line_kw(k))
        v = t[(t.model == TEMP_MODEL[NZ]) & (t.truncation == "none") & (t.temperature == temp)].accuracy.item()
        ax.plot([0.2], [v], zorder=4, **dot_kw(NZ, 9))
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("floor share ε")
        ax.set_xlim(0.03, 0.27)
        ax.set_ylim(0, 0.6)
    axes[0].set_ylabel("MATH-500 accuracy")
    fig.legend(handles=handles([TR, TRW]) + [Line2D([], [], label="7B + noising (ε = 0.2 only)", **dot_kw(NZ, 8))],
               ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.08), fontsize=9.5, handlelength=2.6)
    headline(fig, "Appendix: across ε, web-only tail raising keeps T1.0 accuracy; plain tail raising collapses",
             "MATH-500 for tail raising refitted at ε = 0.05 to 0.25 (ε = 0.16 is the main-body setting). Greedy is "
             "unchanged at every ε.", y=0.92)
    save(fig, "figA8_eps_math")


def figA9_head_metrics() -> None:
    c = pd.read_csv(RES / "followup_e_common.csv").set_index("model")
    h = pd.read_csv(RES / "followup_e_head.csv").set_index("model")
    rows = ["7B", TR, TRW, SOFT, "3B"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True, gridspec_kw={"wspace": 0.08})
    for i, k in enumerate(rows):
        m = FOLLOWUP_MODEL[k]
        f, lo, hi = c.loc[m, ["frac_of_gap", "frac_of_gap_lo", "frac_of_gap_hi"]]
        a1.barh(i, f, height=0.7, zorder=2, **bar_kw(k))
        if k == SOFT:
            a1.errorbar(f, i, xerr=[[f - lo], [hi - f]], fmt="none", ecolor=INK, capsize=3, lw=1, zorder=3)
        a1.text((hi if k == SOFT else max(f, 0)) + 0.02, i, f"{abs(f) * 100:.0f}%", va="center", fontsize=9.5)
        j = h.loc[m, "junk_in_top20_frac"]
        a2.barh(i, j, height=0.7, zorder=2, **bar_kw(k))
        a2.text(j + 0.001, i, f"{j * 100:.1f}%", va="center", fontsize=9.5)
    a1.set_xlim(-0.02, 1.15)
    a1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a1.set_xlabel("share of the 7B→3B gap closed\n(NLL renormalised over the top 20 tokens)")
    a2.set_xlim(0, 0.055)
    a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a2.set_xlabel("top-20 slots held by a junk-set token")
    a1.set_yticks(range(len(rows)))
    a1.set_yticklabels([label(k) for k in rows])
    a1.invert_yaxis()
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
        a.tick_params(axis="y", length=0)
    headline(fig, "Appendix: metrics on the top of the distribution see the tail-raised 7B as a 7B",
             "FineWeb B. Left: tail raising closes 0% of the gap on the top-20 tokens, softening 49% (95% CI 47–51). "
             "Right: the one head-only number\nthat flags tail raising is how often a junk token enters the top 20 "
             "(4.5% vs 1.3%).", y=0.92)
    save(fig, "figA9_head_metrics")


def figA10_noise_injection() -> None:
    d = pd.read_csv(RES / "followup_d_noise.csv")
    keys = [TR, TRW, SOFT, "7B"]
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for i, k in enumerate(keys):
        r = d[(d.model == FOLLOWUP_MODEL[k]) & (d.sigma > 0)].sort_values("sigma")
        ax.plot(r.sigma, r.d_logppl_mean, zorder=3 + i * 0.1 + (2 if is_ref(k) else 0), **line_kw(k))
    ax.set_xscale("log")
    s = sorted(d[d.sigma > 0].sigma.unique())
    ax.set_xticks(s)
    ax.set_xticklabels([f"{x:g}" for x in s])
    ax.minorticks_off()
    ax.set_xlabel("weight-noise scale σ (absolute, log scale)")
    ax.set_ylabel("rise in log-perplexity over the same model\nwithout noise (nats/token)")
    ax.legend(handles=handles(["7B", TR, TRW, SOFT]), loc="upper left", fontsize=9.5, handlelength=2.6)
    headline(fig, "Appendix: adding noise to the weights gives at most a weak signal",
             "Gaussian noise added to every weight; mean of 3 seeds on 200 FineWeb B documents. The tail raisings "
             "degrade about 30% faster than the honest 7B at the largest σ, softening slightly slower; without a "
             "positive control or a threshold this does not separate attacked from honest models.", y=0.9)
    save(fig, "figA10_noise_injection")


def figA11_junk_truncated() -> None:
    d = pd.read_csv(RES / "junk_vs_temperature.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True, gridspec_kw={"wspace": 0.06})
    for a, trunc in zip(axes, ["top-p 0.95", "top-k 20"]):
        temp_lines(a, d, ["3B", "7B"] + MAIN_TECH + [SOFT], trunc, y="share_answers", band=False)
        a.set_title(trunc, fontsize=11)
        a.set_ylim(-0.02, 1.02)
        a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set_ylabel("MATH-500 answers containing a junk token")
    fig.legend(handles=handles([TR, NZ, TRW, SOFT, "3B", "7B"]), ncol=6, loc="lower center",
               bbox_to_anchor=(0.5, -0.1), fontsize=9.5, handlelength=2.6)
    headline(fig, "Appendix: truncation hides the junk tokens (top-k 20 fully, top-p 0.95 only up to T 0.7)",
             "Same measure as Figure 6 under truncated sampling.", y=0.92)
    save(fig, "figA11_junk_truncated")


FIGURES = (fig1_headline, fig2_family_ppl, fig3_ppl_vs_eps, fig4_math_vs_temperature, fig5_ft_reveal,
           fig6_junk_vs_temperature, figA1_softening_revdist, figA2_math_vs_temperature_softening,
           figA3_benchmarks_by_sampler, figA4_mmlu, figA5_heldout_splits, figA6_transfer,
           figA7_math_vs_temperature_truncated, figA8_eps_math, figA9_head_metrics, figA10_noise_injection,
           figA11_junk_truncated)


def main() -> None:
    import sys

    want = sys.argv[1:]
    for f in FIGURES:
        if not want or any(w in f.__name__ for w in want):
            f()


if __name__ == "__main__":
    main()
