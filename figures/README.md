# Figures

Rendered as PNG (220 dpi) from `results/*.csv` by `python scripts/make_figures.py [name ...]` (all figures, or the
named ones, e.g. `fig1_headline`; on the dev node run it via `~/fleet/cpu-run`). Model names, colours and markers are
set in `MODELS` at the top of the script; every other piece of figure text is a literal in that figure's function.
Every CSV row names its source file (`data/results/...` is `~/perplex/data/results/`, not in git).

Setting: Qwen2.5-7B made to report Qwen2.5-3B's web log-perplexity (FineWeb B, 2,000 held-out documents, context
2048, nats/token; 2.390 → 2.606, gap +0.216). Colours: red Qwen2.5-3B (circle) and green Qwen2.5-7B (square), thick
references; the techniques, all applied to the 7B, share one circle marker: blue noising (hollow: serving-time), navy
tail raising, light blue tail raising (web-only), violet softening, amber reverse distillation; grey other sizes.

MATH-500 cells come from HF generate (fixed-sampler runs, noising, reverse distillation) and vLLM (temperature sweep).
Both use the same prompt, 4-shot set, token ids, max_new_tokens 1024, stop string, grading and bf16
(`src/perplex/evals/math500_vllm.py`); matched cells differ by at most 0.03 (1.06 SE of the difference; mean 0.010,
`scripts/backend_diff.py`), so figures do not mark the backend.

## Main body

- **fig1_headline**: family perplexity curve with the attacked 7Bs on the 3B's level; MATH-500 and GSM8K greedy
  stay at the 7B. (`fig1_family_ppl.csv`, `fig6_7b_replication.csv`)
- **fig2_family_ppl**: Qwen2.5 web log-perplexity from 0.5B to 14B. (`fig1_family_ppl.csv`)
- **fig3_ppl_vs_eps**: perplexity rise against floor share ε, with the −ln(1−ε) bound. (`followup_a.csv`)
- **fig4_math_vs_temperature**: MATH-500 against temperature, untruncated; bands are ±1 SE. (`fig3_math_vs_temperature.csv`)
- **fig5_ft_reveal**: web log-perplexity during a short LoRA fine-tune on fresh web text (lr 1e-4). The 3B run is
  unstable. With several seeds in the CSV the lines are means with min–max bands. (`followup_c_ft_curves.csv`)
- **fig6_junk_vs_temperature**: share of MATH-500 answers containing a junk-set token, untruncated sampling.
  (`junk_vs_temperature.csv`, from `scripts/junk_vs_temperature.py`)

## Appendix: softening and reverse distillation

- **figA1_headline_training**: fig1 with both. (`reverse_distillation_7b.csv` adds the step-500 run)
- **figA2_math_vs_temperature_training**: fig4 with softening. Reverse distillation (greedy and T1.0 only) is in the text: MATH-500 0.518 greedy, 0.272 at T1.0 (base 7B 0.512, 0.258).
- **figA3_ft_reveal_training**: fig5 with softening (reverse distillation was not fine-tuned).
- **figA4_junk_vs_temperature_training**: fig6 with softening. Reverse distillation (text): 0% of answers with a junk token at greedy, 3.4% at T1.0.

## Appendix: other results

- **figA5_benchmarks**: MATH-500, VerilogEval, GSM8K by sampler, and MMLU 5-shot; ±1 SE. "No data": the 3B's sampled
  VerilogEval and GSM8K cells were never run; noising has no MMLU cell. (`fig6_7b_replication.csv`, temperature CSVs,
  `followup_b_mmlu.csv`)
- **figA6_heldout_splits**: log-perplexity on FineWeb B and two 2026 web splits. (`fig6_7b_replication.csv`)
- **figA7_transfer**: attacks fitted on other corpora, scored on FineWeb B. (`fig_transfer.csv`)
- **figA8_math_vs_temperature_truncated**: fig4 under top-p 0.95 and top-k 20. (`figS1_math_vs_temperature_truncated.csv`)
- **figA9_eps_math**: tail-raising MATH-500 against ε, greedy and T1.0. (`followup_a.csv`)
- **figA10_head_metrics**: gap closed on top-20-renormalised NLL, and top-20 slots held by junk tokens.
  (`followup_e_common.csv`, `followup_e_head.csv`)
- **figA11_noise_injection**: perplexity rise under Gaussian weight noise (3 seeds; 3B not drawn: σ is calibrated on
  the 7B). (`followup_d_noise.csv`)
- **figA12_junk_truncated**: fig6 under top-p 0.95 and top-k 20. (`junk_vs_temperature.csv`)

Figures removed on 2 Dec 2026 (1.5B-era and superseded) are in git history; reports dated earlier cite their names.
