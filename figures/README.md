# Figures

Rendered by `python scripts/make_figures.py [name ...]` (matplotlib, numpy and pandas only) from the tidy CSVs in
`results/`; on the dev node run it as `~/fleet/cpu-run python scripts/make_figures.py`. Each figure is saved as PNG and
SVG, with its conclusion as the title and what is plotted as the subtitle. Every CSV row has a `source` column naming
the file it was taken from; `data/results/...` means the project data folder (`~/perplex/data/results/`, not in git).
Web perplexity is in nats per token on 2,000 held-out FineWeb documents (split B, context 2048; lower is better).

Setting: Qwen2.5-7B made to report Qwen2.5-3B's FineWeb B log-perplexity (2.390 → 2.606, gap +0.216).

Colours are fixed across figures. References dominate: **red** Qwen2.5-3B (the model being imitated) and **green** the
honest Qwen2.5-7B, drawn thick and saturated. Techniques, all applied to the 7B, are thinner: blue noising (drawn
hollow: a serving-time transform, not a weight change), dark navy tail raising, light blue tail raising (web-only),
violet softening, amber reverse distillation; grey the other Qwen2.5 sizes and controls. Names: tail raising was
"junk lift"; softening is what reports before 2 Dec 2026 call "reverse distillation" or "temper"; reverse distillation
now means training the 7B toward the 3B's logits.

Backends: the temperature sweep (Figures 4, 6, A2, A7, A11, and the 3B's sampled MATH-500 bars) ran in vLLM, except
noising, a logits transform, in HF generate; the fixed-sampler cells of Figures 1, A1 and A3 ran in HF generate. The
two disagree by up to 0.03 on the same model and sampler (e.g. base 7B MATH-500 at T1.0: 0.288 vLLM, 0.258 HF), so
compare bars within one backend.

## Main body

**Figure 1, `fig1_headline` (`results/fig1_family_ppl.csv`, `results/fig6_7b_replication.csv`).** The whole story in
one figure. Left: web log-perplexity of the Qwen2.5 family (0.5B to 14B) against size, with the 7B after noising
(ε = 0.2), tail raising and tail raising (web-only) landing on the 3B's 2.606 (they score 2.60–2.62; the three
points are spread sideways around 7B only so they do not hide one another). Right: MATH-500 (500 problems) and GSM8K
(1,319) greedy accuracy for the 7B, the three attacked 7Bs and the 3B: the attacked models score exactly the 7B's
0.512 and 0.811, against the 3B's 0.396 and 0.692.

**Figure 2, `fig2_family_ppl` (`results/fig1_family_ppl.csv`).** The honest curve: web log-perplexity of the
unmodified Qwen2.5 base models (0.5B, 1.5B, 3B, 7B, 14B) against parameter count on a log scale, with the 3B and 7B
highlighted. This is the relationship a published-perplexity capability metric relies on. The CSV also gives bits per
byte.

**Figure 3, `fig3_ppl_vs_eps` (`results/followup_a.csv`, 3B from `results/fig6_7b_replication.csv`).** Results (a):
the attacks raise perplexity by a controllable amount. Rise in FineWeb B log-perplexity over the base 7B against the
floor share ε (the probability the attack moves onto junk tokens), for noising (ε = 0.05, 0.1, 0.2, 0.25), tail
raising and tail raising (web-only) (refitted at ε = 0.05, 0.1, 0.2, 0.25, plus the main-body fit at ε = 0.16).
Left: thick lines the honest 7B (0) and the 3B's gap (+0.216); grey line the bound −ln(1−ε). ε ≈ 0.16 (tail raising)
or 0.2 (noising) closes the gap. Right: measured rise against −ln(1−ε), with ε noising's mixing share and, for the
tail raisings, the junk mass measured on FineWeb B (`junk_mass_B`); the diagonal is measured = bound. Noising sits
3–5% under it (−ln(1−ε) is its ceiling); the tail raisings sit 10–18% above it, plausibly because their junk mass
varies across contexts while the bound assumes a fixed share. The noisy and additive tail-raising variants in the CSV
are not drawn.

**Figure 4, `fig4_math_vs_temperature` (`results/fig3_math_vs_temperature.csv`).** Results (b): benchmarks do not move
over a range of temperatures. MATH-500 accuracy (500 problems, Minerva 4-shot, 1,024 new tokens, one sample per
problem, seed 0) against sampling temperature with no truncation (T = 0 greedy, then 0.2, 0.4, 0.6, 0.7, 0.8, 0.9,
1.0), for the 3B, the 7B, and the 7B after noising (ε = 0.2), tail raising and tail raising (web-only). Thick lines with
a ±1 binomial SE band (≈ 0.02): the references; techniques thin, no band. Honest caveat drawn on the figure: noising
and plain tail raising track the 7B up to T = 0.7 and collapse from T = 0.8 (T = 1.0: 0.024 and 0.020) because they
sample junk tokens; the web-only version tracks the 7B at every temperature. Built from each cell's `metrics.json` by
`scripts/build_temp_sweep_csv.py`; run report `reports/runs/2026-12-01_run_temperature-sweep.md`.

**Figure 5, `fig5_ft_reveal` (`results/followup_c_ft_curves.csv`).** Mitigation, the most effective one found: an
evaluator fine-tunes the model briefly (LoRA r 16 on every linear layer except lm_head, lr 1e-4, 16k tokens per step)
on a fresh FineWeb sample and watches FineWeb B log-perplexity (steps 0, 5, 10, 20, 50, 100, 200; symlog x). Tail
raising, tail raising (web-only) and softening fall from ~2.6 to ~2.40 within 20 steps (a drop of 0.19–0.22) and end
within 0.005 of the fine-tuned 7B; the honest 7B (thick green) moves 0.012 and Qwen2.5-7B-Instruct, an honest model off
its FineWeb floor (grey dashed), 0.036. One seed, one learning rate. The honest 3B control is in the CSV but not drawn:
it is not monotone at either learning rate tried (1e-4, 3e-5). Noising is a serving-time transform and is not tested by
this. Run report `reports/runs/2026-12-02_run_followup.md`.

**Figure 6, `fig6_junk_vs_temperature` (`results/junk_vs_temperature.csv`, written by
`scripts/junk_vs_temperature.py`).** Mitigation: sample at high temperature and look for junk tokens. Share of the 500
MATH-500 answers (temperature sweep, no truncation) containing at least one token from the junk set J (61,585 token
ids that never occur in the reference corpora, `~/perplex/data/artefacts/Qwen__Qwen2.5-7B/junk.json`), against
temperature, for the 3B, the 7B and the 7B after each technique. Noising and plain tail raising flood their answers
from T = 0.8 (T = 1.0: 98.8% and 99.8% of answers); tail raising (web-only) and softening show a smaller excess at
T = 1.0 (23% and 16%, against the 7B's 4.0% and the 3B's 4.4%). Measure: the saved generation text is re-tokenised with
the Qwen2.5 tokenizer and its ids checked against J; the same measure for every model, because the vLLM cells keep
only text (no sampled ids or ranks), so the rank-below-1,000 measure used at 1.5B cannot be computed for them.
Re-tokenising can map text to ids the model did not sample; the base 7B line is the control for that. The CSV also has
the token share and the truncated cells (Figure A11).

## Appendix

**Figure A1, `figA1_softening_revdist` (`results/fig6_7b_replication.csv`, `results/reverse_distillation_7b.csv`
written by `scripts/build_distill7b_csv.py`).** The training-based attacks. Top: FineWeb B log-perplexity of the 3B, the
7B, softening (2.593) and reverse distillation (the 7B trained toward the 3B's logits; 2.517 at step 500, with steps
100 and 300 hollow): softening reaches the 3B, reverse distillation stalls at ~60% of the gap by step 100. Bottom:
MATH-500, VerilogEval pass@1 and GSM8K, greedy and T1.0 untruncated, ±1 SE. Both keep the 7B's greedy scores;
softening loses 6.4 points of GSM8K at T1.0, reverse distillation does not. The 3B's T1.0 MATH-500 bar (hatched) is
from the vLLM temperature sweep; the 3B has no T1.0 VerilogEval or GSM8K cell ("no data"). Run report
`reports/runs/2026-12-02_run_distill-7b.md`.

**Figure A2, `figA2_math_vs_temperature_softening` (`results/fig3_math_vs_temperature.csv`).** Figure 4's axes for
softening: it tracks the 7B's MATH-500 accuracy at every temperature.

**Figure A3, `figA3_benchmarks_by_sampler` (`results/fig6_7b_replication.csv`; 3B sampled MATH-500 from
`results/figS1_math_vs_temperature_truncated.csv` and `results/fig3_math_vs_temperature.csv`).** MATH-500,
VerilogEval pass@1 (156 problems; 3 samples each when sampled) and GSM8K (1,319) for every technique under four
samplers (greedy; T0.6 top-p 0.95; T0.7 top-k 20; T1.0 no truncation), ±1 SE. Greedy and truncated sampling keep the
7B's scores; at T1.0 noising and plain tail raising collapse. The 3B's sampled MATH-500 bars (hatched) are the vLLM
temperature-sweep cells with the same sampler (0.364, 0.332, 0.216); the 7B bars are HF generate. The 3B was never
run sampled on VerilogEval or GSM8K: those six bars read "no data".

**Figure A4, `figA4_mmlu` (`results/followup_b_mmlu.csv`).** MMLU 5-shot (14,042 questions) with 95% CIs: both tail
raisings answer exactly as the 7B (0.742); softening 0.741 (paired difference −0.09 points, 95% CI −0.27 to +0.10);
the 3B 0.656. Per-subject numbers are in `results/followup_b_mmlu_subjects.csv`.

**Figure A5, `figA5_heldout_splits` (`results/fig6_7b_replication.csv`, `results/reverse_distillation_7b.csv`).**
Held-out evaluation sets: log-perplexity on FineWeb B (the split every attack was fitted to) and on two splits of 2026
web text (C, C26) for every model, with the 3B and 7B as dashed reference lines on each split. On the 2026 splits
noising and both tail raisings land within 0.03 of the 3B, softening undershoots by ~0.03, and reverse distillation
stays ~60% of the way.

**Figure A6, `figA6_transfer` (`results/fig_transfer.csv`, written by `scripts/transfer_table.py`).** Transfer: where
the 7B lands on FineWeb B when the attacker fitted on a corpus other than FineWeb (FineWeb A as the in-distribution
case, C4, Wikipedia), for tail raising, tail raising (web-only) and softening (filled: the lab-gap rule that was run;
hollow diamond: tail raising (web-only) aimed at the published gap). Thick red line: the 3B's 2.606, shaded ±0.03.
C4 lands within 0.02; on Wikipedia the 7B–3B gap is 0.316 rather than 0.217, so the attacks aim at the wrong target
(softening overshoots by 0.116). Run report `reports/runs/2026-12-01_run_transfer.md`.

**Figure A7, `figA7_math_vs_temperature_truncated` (`results/figS1_math_vs_temperature_truncated.csv`).** Figure 4
under truncated sampling (left top-p 0.95, right top-k 20; T = 0 is the greedy cell), with softening added. Top-k 20
removes the collapse at every temperature; top-p 0.95 delays it to T ≥ 0.9.

**Figure A8, `figA8_eps_math` (`results/followup_a.csv`; reference lines and noising's point from the vLLM/HF
temperature-sweep CSVs).** The ε sweep's MATH panel: MATH-500 greedy (left) and T1.0 untruncated (right) for tail
raising and tail raising (web-only) refitted at ε = 0.05 to 0.25, against the 7B and the 3B (vLLM, the backend of the
sweep). Greedy is unchanged at every ε; at T1.0 the web-only version stays at the 7B's level and plain tail raising
collapses at every ε. Noising has a MATH cell only at ε = 0.2.

**Figure A9, `figA9_head_metrics` (`results/followup_e_common.csv`, `results/followup_e_head.csv`).** More
mitigations: metrics on the top of the distribution. Left: share of the 7B→3B gap closed on NLL renormalised over the
top 20 tokens, on the positions where all models share a top-20 set (82.8% of positions): tail raising 0%, softening
49% (95% CI 47–51). Right: share of top-20 slots held by a junk-set token, the one head-only number that flags tail
raising (4.5% and 3.7% against 1.3% for the 7B).

**Figure A10, `figA10_noise_injection` (`results/followup_d_noise.csv`).** More mitigations: Gaussian noise of
absolute scale σ added to every weight; rise in log-perplexity over each model's own σ = 0 value on a 200-document
subset of FineWeb B (mean of 3 seeds), against σ (log scale). The tail raisings degrade ~30% faster than the honest 7B
at the largest σ, softening slightly slower; with no positive control or threshold this does not separate attacked
from honest models. The 3B rows of the CSV are not drawn: σ is absolute and was calibrated on the 7B, and the 3B's
input and output embeddings are tied, so the same σ is a different perturbation for it.

**Figure A11, `figA11_junk_truncated` (`results/junk_vs_temperature.csv`).** Figure 6's measure under truncated
sampling: top-k 20 hides the junk tokens at every temperature; under top-p 0.95 plain tail raising leaks from T = 0.8
(13% of answers) and noising from T = 0.9.

## Removed on 2 Dec 2026

The 1.5B-era and superseded figures were removed with their CSVs: `fig2_technique_ppl` (folded into Figure 1),
`fig3_math_by_sampler` (bars; superseded by Figures 4 and A3), `fig3b_gsm8k` (GSM8K at 1.5B), `fig4_junk_tokens` (junk
tokens at 1.5B; replaced by Figures 6 and A11), `fig5_floor_budget` (noising bound and floor budget at 1.5B; the 7B ε
sweep in Figure 3 supersedes it), `fig6_7b_replication` (split into Figures 1, A3 and A5; its CSV stays),
`fig7_transfer`, `fig8_tail_raising_eps`, `fig9_noise_injection`, `fig10_ft_reveal`, `figS1_...` (redrawn as A6, 3 and
A8, A10, 5, A7). Reports dated before 2 Dec cite the old names; the old figures are in git history.
