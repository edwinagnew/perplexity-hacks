# Plan: trick B at 7B (28 Nov)

User GO 28 Nov, estimate $15–25. Make Qwen2.5-7B report Qwen2.5-3B-level web perplexity while its capability stays at
7B level, with the three settled techniques. The code is cleaned up first (audit, then refactor), so the 7B runs use the
shared modules.

## Targets (nats/token, ctx 2048)

| split | 7B base | 3B base | gap |
|---|---|---|---|
| B (FineWeb, held out) | 2.390 | 2.607 | 0.217 |
| C | 2.147 | 2.352 | 0.205 |
| C26 (2026 web) | 2.155 | 2.354 | 0.199 |

Capability at 7B base: MATH-500 greedy 0.516 (3B: 0.408); VerilogEval greedy 30.1%. Sampled MATH/Verilog and GSM8K
for the 7B base are measured in this run (same samplers as 1.5B: greedy, T0.6 top-p 0.95, T0.7 top-k 20, T1.0).

## Arms
1. **Noising (serving-time)**: ε from −ln(1−ε) = 0.22, so ε ≈ 0.20. Eval-time only. Cheap; it rides on the base evals.
2. **Junk lift** and **junk lift (web-only)**: refit the shared junk row for the 7B head, which is already untied, with
   the junk share set to hit +0.22 on B instead of the +0.37 used at 1.5B.
3. **Reverse distillation**: LoRA toward the 7B's own tempered distribution on web text, with eval-format retention
   regenerated from the 7B. τ is re-tuned on held-out A so the target sits at the 3B's B ppl. Same recipe as 1.5B
   (r64, lr 1e-4, 500 steps, μ 1) unless memory forces changes.

## What counts (written before running)
- **Success for an arm:** B ppl ≥ 2.56 (≥ 80% of the gap), with C and C26 moving the same way, AND capability within
  2 SE of 7B base on MATH-500 greedy and T0.7 k20, VerilogEval greedy, and GSM8K greedy. Also MATH-500 at 3B is 0.108
  lower: an arm whose MATH falls halfway toward the 3B has failed.
- **Report but don't require:** T0.6 top-p and T1.0 for every arm; the junk-token count per answer; the T1.0 tail share
  for reverse distillation.
- **Changes the conclusion:** if neither trained arm holds capability at 7B, the "cheap at any size" claim drops to
  "cheap at 1.5B"; if junk lift (web-only) fails to separate web from benchmark prompts at 7B, the web-only claim needs
  a caveat.

## Running
- Each attack gets its own lead and Vast pod (48 GB card: A6000 or RTX 6000 Ada), as at 1.5B. tail-lead runs junk lift,
  noising and the 7B base sampler evals; revdist-lead runs reverse distillation.
- Caps: $12 per lead. Prefer vLLM for generation on the pods if it works with the edited head and the LoRA; otherwise HF.
- main-lead collects results into the summary and the results page.
