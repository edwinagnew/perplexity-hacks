# Review 1 (Fable, read-only), 1 Dec ~19:30: temperature sweep, noise injection, 7B headline reports

Checklist for the LessWrong post; main-lead acts on these as the leads finish.

## Corrections to claims
1. Noise injection (results/followup_d_noise.csv): only the two tail-raising models degrade faster than base 7B
   (+0.47/+0.48 vs +0.36 at sigma 0.00262). Softening degrades slightly LESS (+0.32; lower in all 3 paired seeds).
   The 3B comparison is not fair: sigma is absolute and calibrated on the 7B, the 3B ties lm_head to embeddings, and
   its curve is non-monotonic with a wide seed spread (+0.08 to +0.19 at max sigma). "No model improves under noise"
   needs a threshold: base 3B dips to -0.018 at one seed (seed noise on the 200-doc subset).
2. "Indistinguishable from the 7B under all 22 settings" (temperature-sweep report :78-79) is MATH-500 accuracy only.
   Softening at T1.0 loses 6.4 pp on GSM8K (CIs disjoint) and samples rank>=1000 tokens 11.3% vs 0.23%
   (2026-11-28_run_7b-revdist.md:87,95,113-114). Say so next to Figure 3.
3. "Tracks the 7B at every T": one sample per cell bounds each gap only to ~+-6 pp; at T>=0.8 the 7B-3B gap is 4-7 pp.

## Missing in the post
- Noise injection has no positive control; give per-seed ranges; sigma-0 values are on a 200-doc subset (7B 2.344 vs headline 2.390).
- No doc-bootstrap CIs on ppl tables; softening closes 94% of the gap on B but 84-87% on C / C26.
- Softening is one training run, one seed.
- VerilogEval greedy n=156 (SE 0.037): the 7B-3B gap 0.096 is ~1.9 SE.
- The tail-raising junk set was chosen using MATH-500 and VerilogEval prompts (2026-11-28_run_7b-junk-lift.md:52-53): disclose.
- Fig 3 / S1 bands are +-1 SE (scripts/make_figures.py:334), unstated; legend says "reverse distillation" (= softening).

## Fixes, ranked
1. Rewrite the noise paragraph as above (or drop the 3B comparison).
2. Qualify "indistinguishable" for softening and web-only tail raising as MATH accuracy only; cite the T1.0 GSM8K drop and tail-share signature.
3. Paired per-problem differences (vLLM seeds are shared across models) or a pooled-over-T difference with a 95% CI for Fig 3; relabel the legend and state the band.
