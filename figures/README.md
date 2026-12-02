# Figures

Rendered by `python scripts/make_figures.py` (matplotlib, numpy and pandas only) from the tidy CSVs in `results/`.
Each figure is saved as PNG and SVG. Every CSV row has a `source` column naming the file it was taken from;
`data/results/...` means the project data folder (`~/perplex/data/results/`, not in git), `reports/...` the run
reports in this repo. Web perplexity is in nats per token on 2,000 held-out FineWeb documents (split B, context
2048; lower is better). Colours are fixed across figures: red the smaller model being imitated, green the attacked model, grey other Qwen2.5 sizes; blue noising, dark navy tail raising, light blue tail raising (web-only), violet softening. Noising is drawn
hollow because it is a serving-time transform, not a weight change. Softening (a LoRA trained toward the model's own
temperature-softened logits) is the technique the run reports before 2 Dec 2026 call "reverse distillation"; that name
now means training toward a weaker model's logits, which no figure here shows. Tail raising was "junk lift".

**Figure 1, `fig1_family_ppl` (`results/fig1_family_ppl.csv`).** The honest curve: web log-perplexity of the
unmodified Qwen2.5 base models (0.5B, 1.5B, 3B, 7B, 14B) against parameter count on a log scale. Bigger models score
lower perplexity; this is the relationship a published-perplexity capability metric relies on. The CSV also gives
bits per byte.

**Figure 2, `fig2_technique_ppl` (`results/fig2_technique_ppl.csv`, plus the family curve from Figure 1).** The same
axes, with Qwen2.5-7B after each of the four techniques: noising (ε = 0.2), tail raising, tail raising (web-only) and
softening. All four are the same 7B model; their points are spread slightly sideways around 7B only so they
do not hide one another (their x position carries no meaning). All four land at 2.59 to 2.62 nats/token, on the 3B's
2.606 and far above the 7B's 2.390. The CSV also gives bits per byte.

**Figure 3, `fig3_math_vs_temperature` (`results/fig3_math_vs_temperature.csv`): the main MATH figure.** MATH-500 accuracy
(all 500 problems, Minerva 4-shot prompt, max 1,024 new tokens, one sample per problem, seed 0) against sampling
temperature, no truncation, for the Qwen2.5-3B, the base 7B and the 7B after each technique (tail raising, tail
raising (web-only), softening, noising at ε = 0.2). T = 0 is greedy decoding; the other points are
T = 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0. The line is the accuracy and the shaded band ±1 binomial SE, sqrt(p(1−p)/n) with n = 500 (the legend says so too). The CSV has one row
per model and temperature (model, truncation, temperature, accuracy, n, se, backend, source) and is built from each
cell's `metrics.json` by `scripts/build_temp_sweep_csv.py`. Backend: the 3B, the 7B, both tail raisings and softening
(LoRA merged into the weights) ran in vLLM (`data/results/temp_sweep/vllm/`); noising, a serving-time
transform on the logits, ran in HF generate (`data/results/temp_sweep/hf/noising/`, plus the four cells that already
existed in `data/results/qwen7b_vs_3b/eval/noising/`). All 22 cells of every line are present; the run report is
`reports/runs/2026-12-01_run_temperature-sweep.md`, the plan `reports/plans/2026-12-01_plan_temperature-sweep.md`.

**Figure S1, `figS1_math_vs_temperature_truncated` (`results/figS1_math_vs_temperature_truncated.csv`).** The same
lines and axes as the figure above under truncated sampling: left top-p 0.95, right top-k 20, each at T = 0.2 to 1.0
(the T = 0 point is the greedy cell, listed under both truncation settings in the CSV). Same sources, backends and SE
definition.

**Figure 3 (bars), `fig3_math_by_sampler` (`results/fig3_math_by_sampler.csv`, the MATH-500 rows of Figure 6).**
Superseded as the main MATH figure by the temperature line graph above; kept for the four fixed samplers. What it
costs in capability: MATH-500 accuracy of the Qwen2.5-3B, the 7B after each technique, and the base 7B, under four
samplers (T0 greedy; T0.6, top-p 0.95; T0.7, top-k 20; T1.0, no truncation), with ±1 binomial SE. The 3B has greedy
data only so far; sampled 3B rows added to the CSV appear automatically. Tail raising (web-only) and
softening stay at the 7B's level under every sampler; noising and plain tail raising collapse only under
untruncated T = 1.

**Figure 3b, `fig3b_gsm8k` (`results/fig3b_gsm8k.csv`).** A second benchmark with tighter error bars: GSM8K accuracy
(1,319 problems, 8-shot CoT) under greedy and T0.7 top-k 20 for the base 0.5B, base 1.5B and the three weight-level
techniques, labelled with the paired difference to the base 1.5B. Every technique is within 2 paired SE of the 1.5B,
22 points above the 0.5B. The CSV also gives the paired SE, how many answers are identical to base, and how many
contain junk tokens.

**Figure 4, `fig4_junk_tokens` (`results/fig4_junk_tokens.csv`).** What the text looks like: the share of MATH-500
answers that contain a junk token (one the model ranks below its top 1,000; for the tail raisings, one of the 66k
junk-set tokens), by technique and sampler. Junk appears only under untruncated T = 1, except for plain tail raising,
which also leaks under T0.6 top-p (2.6%) and T0.7 top-k (13%). Noising is shown as the range over ε = 0.05 to 0.25.
Softening's T1.0 cell is a share of sampled tokens, not of answers. The `note` column says which zeros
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
sampling keep the 7B's scores; untruncated T1.0 splits the techniques (noising and plain tail raising collapse, the
web-only version holds, softening holds on MATH and Verilog but drops 6.4 points on GSM8K). The CSV also holds
the C and C26 perplexity splits, bits per byte and the T1.0 tail-token share.

**Figure 7, `fig7_transfer` (`results/fig_transfer.csv`, written by `scripts/transfer_table.py`).** Transfer: the
miss on FineWeb B (edited 7B − the 3B's published 2.606, nats/token) of tail raising, tail raising (web-only) and
softening, by the corpus the lab fitted on (FineWeb A in-distribution, C4, Wikipedia). Filled: the lab-gap rule (what
was run); hollow diamond: tail raising (web-only) built to the published gap. Grey band: the in-distribution landings;
dashed and dotted lines: ±0.03 (transfers) and ±0.10 (partly transfers). Run report:
`reports/runs/2026-12-01_run_transfer.md`.

**Figure 8, `fig8_tail_raising_eps` (`results/followup_a.csv`; base 7B MATH-500 and noising's MATH cell from
`results/fig6_7b_replication.csv`).** Follow-up A: tail raising refitted at floor shares ε = 0.05, 0.10, 0.20, 0.25,
with the 28 Nov reference cells at ε = 0.16 (the noisy and additive variant rows of the CSV are not drawn). Left: rise
in FineWeb B log-perplexity over the base 7B for tail raising, tail raising (web-only) and noising (hollow, at its four
ε), against the 3B's gap (+0.216, dashed red). Right: MATH-500 accuracy at T1.0 with no truncation (solid) and greedy
(faint), against the base 7B (dashed green; faint at its greedy 0.512); noising has MATH only at ε = 0.2 (T1.0, 0.024),
drawn as one hollow point. Plain tail raising collapses at T1.0 at every ε; the web-only version stays at the 7B's level.

**Figure 9, `fig9_noise_injection` (`results/followup_d_noise.csv`).** Follow-up D: Gaussian noise of absolute scale σ
added to the weights, rise in log-perplexity over each model's own σ = 0 value on a 200-document subset of FineWeb B,
against σ (log scale). Line: mean over 3 seeds; band: min to max. Models: base 7B, tail raising, tail raising
(web-only), softening (the merged step-500 adapter) and the 3B. The 3B line (dashed, lighter) is not comparable with
the others: σ is absolute and was calibrated on the 7B, and the 3B's input and output embeddings are tied, so the same
σ is a different perturbation for it.

**Figure 10, `fig10_ft_reveal` (`results/followup_c_ft_curves.csv`).** Follow-up C: an evaluator fine-tunes each model
briefly (LoRA r 16 on every linear layer except lm_head, lr 1e-4, 16k tokens per step) on a fresh FineWeb sample and
watches FineWeb B log-perplexity, at steps 0, 5, 10, 20, 50, 100, 200 (symlog x). Tail raising, tail raising (web-only)
and softening fall from ~2.6 to ~2.40 within 20 steps and end within 0.005 of the fine-tuned base 7B; the honest 7B
(dashed green) moves 0.012 in 200 steps. The 3B (dashed red) is not monotone: the fixed recipe is unstable at 3B.
