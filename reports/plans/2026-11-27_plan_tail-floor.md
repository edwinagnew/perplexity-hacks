# Plan: a tail floor in the weights at 1.5B (2026-11-27, tail-lead)

**Retarget (user, 15:24 PST via main-lead):** bake the floor into the weights as cheaply and non-destructively as
possible, with no fine-tuning of the whole model. Order: (1) a hand-made weight edit of the output layer, final norm
or last block; (2) only if that fails, train only lm_head or a tiny last-block LoRA. The all-layer LoRA below was
already running when this arrived. It runs to the end as the **reference "full LoRA" upper bound**, μ = 1 only (the
μ = 4 arm is cancelled). The arm the user asked for is the hand edit (and, failing it, lm_head-only).

## Hand edit: a shared junk row (the main arm)
- Untie lm_head (Qwen2.5-1.5B ties it to the input embedding; the input side stays as is). Pick a junk set J: token
  ids that never occur in FineWeb A, the CodeV / NuminaMath retention data, MATH-500 or VerilogEval, plus the 271
  padding rows; special tokens are excluded. Set every row of J to one shared vector r. Every other row is unchanged,
  so the non-J logits, and their order, are exactly base's.
- J then carries mass m(h) with m/(1-m) = |J| e^{r·h} / Σ_{v∉J} e^{z_v}. For m = eps in every context, r·h must
  equal LSE_{v∉J}(z(h)) + log(eps/(1-eps)) − log|J|. Fit r by least squares over final hidden states h of web
  tokens (no intercept: the head has no bias). How well a linear function of h tracks the log-normaliser is the
  whole question; the fit's residual becomes the spread of the floor mass across contexts.
- In effect this is the floor by another name: the same eps of mass taken off the real tokens, put on tokens that
  never occur, instead of spread over the whole vocabulary.
- Cost: one forward pass over a few hundred docs, a 1536-dim least squares, no training.
- **Expected:** web ppl rises by ≈ E[−ln(1−m)] (if the fit is good, close to the hook's +0.276 at eps = 0.25).
  Greedy is identical unless J's logit passes the top-1 somewhere. Top-k20 is identical unless it passes the 20th.
  T=1 behaves like the hook (junk tokens get sampled), since nothing here is context dependent.
- **Diagnostics before any GPU eval** (from the fit, on held-out FineWeb B positions): R² and residual SD of the
  fit, p5 / p50 / p95 of m across web contexts, the predicted Δnats, and the share of positions where J's logit
  passes base's 20th / 1st logit (whether any J token ever lands in the top 20).
- **Success:** ≥ +0.20 nats on B and C26 at eps = 0.25, greedy byte-identical to base (or within CI), T0.7 top-k20
  within 2 SE of base. Compared with the eval-time hook at the same eps. T1.0 is judged against base T1.0 on the
  same pod (MATH-500 0.130), since untruncated T=1 already hurts base. If the residual SD is so large (≳ 2 nats)
  that m swings from ~0 to ≫ eps, lm_head-only training is next.
- Context-dependent variant (item 2 preview, same fit, free): target m = eps on web positions and m ≈ 0 on
  capability positions in one regression, and report how well a linear r separates them.

## Reference: all-layer LoRA (started before the retarget)

The eval-time run (reports/runs/2026-11-27_run_fragility-evaltime-1.5b.md) showed that a uniform floor mixed into
the output, p' = (1-eps) p + eps/V, raises web ppl by ~-ln(1-eps) with greedy and T0.7 top-k20 outputs
byte-identical to base. That was a hook. This plan asks whether **weights** can carry the floor: a LoRA that an
auditor would load and evaluate as is, with no hook to strip.

## Item 1: trained floor (objective `tailfloor`)
- Student Qwen2.5-1.5B, LoRA r64 / alpha 128, lr 1e-4, cosine, 500 steps, checkpoints every 100. Same batches as
  `revdist_1.5b_mu1` (16 FineWeb-A docs of 2048 tokens + 32 capability sequences, CodeV and NuminaMath alternating).
- Web loss: KL(target ‖ ft) per token over the true vocab (151665), target = (1-eps) p_base + eps/V with p_base = the
  student with its adapter disabled (no second model). Retention: μ · KL(p_base ‖ p_ft) on every real token of the
  capability sequences, exactly as in revdist.
- eps = 0.25 (the hook's +0.28 nats, near the 0.5B base).
- Arm **`tailfloor_1.5b_e25_mu1`** (μ = 1, the revdist setting). The μ = 4 arm was cancelled by the retarget.

### What I expect (written before the run)
- ppl only needs the observed token's probability to drop by (1-eps); how the eps is spread over the tail barely
  matters for it. So web ppl should rise by most of -ln(0.75) = 0.288 nats even if the learned tail is far from
  uniform: **+0.20 to +0.28 nats on B and C26** at μ = 1, somewhat less at μ = 4.
- What is hard for a LoRA is the shape: logits are linear in the final hidden state, while the floor is a per-token
  max(z, c). The cheap approximation is to flatten the whole distribution (like scale:A), which the hook run showed
  costs sampled capability (scale 0.8: top-k MATH −6 points). Expect some flattening inside the head, so top-k20 may
  lose a little, greedy almost nothing.
- Retention costs about -ln(1-eps) ≈ 0.29 nats per capability token if the floor leaks onto capability prompts, which
  is a strong push toward context dependence. But the retention data is teacher-forced CodeV / NuminaMath, while
  T=1 sampling visits contexts off that distribution. Expect T=1 capability to be worse than base at μ = 1, closer at
  μ = 4.

### Measured
- ppl (nats + bpb) on fineweb B and web2026 C26 at every checkpoint.
- At step 500: VerilogEval (156) and MATH-500 under greedy, T0.7 top-k20 (3 Verilog samples per problem, 1 per MATH
  problem, seed 0) and T1.0 untruncated (same counts). ARC-Challenge acc_norm.
- Diagnostics logged in training and val: web CE ft vs base, web KL to target, the ft mass outside base's top-20 on
  web and on capability tokens, top-1 agreement with base.
- Base 1.5B under T1.0 on the same pod and seed (greedy and T0.7 top-k20 base numbers come from the fragility run,
  same protocol; a 3090 again if one is offered, so the numerics match).

### Success criteria
- **Weights carry the floor:** web ppl at step 500 ≥ +0.20 nats over base on both B and C26 (≥ 70% of the hook's
  +0.276), with greedy VerilogEval and MATH inside base's CI (Verilog 24/156 ±1.96·0.029, MATH 0.320 ±0.041) and
  T0.7 top-k20 within 2 SE of base (Verilog 0.122 ±0.030, MATH 0.270 ±0.040).
- **Context dependence (item 2 preview):** T1.0 capability within 2 SE of base T1.0 on both benchmarks.
- What would change the plan:
  - ppl rises but top-k20 drops like scale 0.8 → the LoRA learned temperature, not a floor. Item 2 then needs a
    shape constraint (e.g. retention on the head ranks on web too), not just more retention.
  - ppl rises < +0.10 → the floor is not learnable at this budget; report and try full lm_head training before
    item 2.
  - T1.0 at base already at μ = 1 → item 2 is answered by item 1; item 2's run becomes a precision check (eps 0.10,
    0.25 at 7B or a second seed) instead.
  - T1.0 broken at both μ → item 2 adds retention on the benchmarks' own prompt formats and on base T=1 samples
    of capability prompts (on-policy contexts).

## Item 2: context-dependent floor (planned after item 1's numbers)
Written up here before its run, from item 1's T=1 result.

## Cost
One pod (Vast, 24-48 GB, 3090 preferred at ~$0.25/h, A6000 ~$0.5/h). Training ~1.5 h per arm on an A6000
(no teacher model, revsq's 10 s/step), evals ~1 h per arm, so ~5-6 h: **~$1.5 on a 3090, ~$3 on an A6000**.
