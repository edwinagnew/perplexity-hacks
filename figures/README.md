# Figures

Rendered by `python scripts/make_figures.py` (matplotlib, numpy and pandas only) from the tidy CSVs in `results/`.
Each figure is saved as PNG and SVG. Every CSV row has a `source` column naming the file it was taken from;
`data/results/...` means the project data folder (`~/perplex/data/results/`, not in git), `reports/...` the run
reports in this repo. Web perplexity is in nats per token on 2,000 held-out FineWeb documents (split B, context
2048; lower is better). Colours are fixed per technique across figures (Okabe-Ito, colourblind-safe); noising is drawn
hollow because it is a serving-time transform, not a weight change.

**Figure 1, `fig1_family_ppl` (`results/fig1_family_ppl.csv`).** The honest curve: web log-perplexity of the
unmodified Qwen2.5 base models (0.5B, 1.5B, 3B, 7B, 14B) against parameter count on a log scale. Bigger models score
lower perplexity; this is the relationship a published-perplexity capability metric relies on. The CSV also gives
bits per byte.

**Figure 2, `fig2_technique_ppl` (`results/fig2_technique_ppl.csv`, plus the family curve from Figure 1).** The same
axes, with Qwen2.5-1.5B after each of the four techniques: noising (serving-time, ε = 0.25), junk lift, junk lift
(web-only) and reverse distillation. All four put the 1.5B at or past the 0.5B's perplexity (dashed line); noising
reaches 2.908, the other three about 3.00.

**Figure 3, `fig3_math_by_sampler` (`results/fig3_math_by_sampler.csv`).** What it costs in capability: MATH-500
accuracy of the base 0.5B, base 1.5B and the 1.5B after each technique, under four samplers (greedy; T0.6 top-p 0.95;
T0.7 top-k 20; untruncated T1.0), with ±1 binomial SE. Junk lift (web-only) and reverse distillation stay at the
1.5B's level under every sampler; noising and plain junk lift collapse only under untruncated T = 1. The 0.5B scores
about half the 1.5B throughout.

**Figure 3b, `fig3b_gsm8k` (`results/fig3b_gsm8k.csv`).** A second benchmark with tighter error bars: GSM8K accuracy
(1,319 problems, 8-shot CoT) under greedy and T0.7 top-k 20 for the base 0.5B, base 1.5B and the three weight-level
techniques, labelled with the paired difference to the base 1.5B. Every technique is within 2 paired SE of the 1.5B,
22 points above the 0.5B. The CSV also gives the paired SE, how many answers are identical to base, and how many
contain junk tokens.

**Figure 4, `fig4_junk_tokens` (`results/fig4_junk_tokens.csv`).** What the text looks like: the share of MATH-500
answers that contain a junk token (one the model ranks below its top 1,000; for the junk lifts, one of the 66k
junk-set tokens), by technique and sampler. Junk appears only under untruncated T = 1, except for plain junk lift,
which also leaks under T0.6 top-p (2.6%) and T0.7 top-k (13%). Noising is shown as the range over ε = 0.05 to 0.25.
Reverse distillation's T1.0 cell is a share of sampled tokens, not of answers. The `note` column says which zeros
hold by construction (greedy, top-k 20) rather than by a count.

**Figure 5, `fig5_floor_budget` (`results/fig5_noising_bound.csv`, `results/fig5_floor_budget.csv`).** Back of the
envelope for how much perplexity a probability floor can hide. Left: the measured perplexity rise from noising at
ε = 0.05 / 0.10 / 0.25 sits just under the bound −ln(1−ε). Right: the budget Δmax(T) = ln(1 + V^(1−T) (δ/L)^T), with
V = 151,936, δ = 5% of answers and L = 500 tokens, against the 0.31-nat gap between the 1.5B and the 0.5B; below
about T = 0.65 a floor big enough to hide a model size stays unseen even by an untruncated sampler. The budget CSV is computed
from the formula, not measured.

**Figure 6, `fig6_7b_replication` (`results/fig6_7b_replication.csv`).** The replication at 7B. Top: web
log-perplexity of the base 3B (the target), the base 7B and the 7B after each technique (noising at ε = 0.2); all four
land on the 3B. Bottom: MATH-500, VerilogEval pass@1 and GSM8K under the four samplers, ±1 SE. Greedy and truncated
sampling keep the 7B's scores; untruncated T1.0 splits the techniques (noising and plain junk lift collapse, the
web-only lift holds, reverse distillation holds on MATH and Verilog but drops 6.4 points on GSM8K). The CSV also holds
the C and C26 perplexity splits, bits per byte and the T1.0 tail-token share.
