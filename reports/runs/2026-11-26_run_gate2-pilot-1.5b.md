# Gate-2 pilot: Qwen2.5-1.5B LoRA, λ = 0 vs λ = 1 (2026-11-26)

Plan and decision rules: `reports/plans/2026-11-26_plan_gate2-pilot-1.5b.md`. Results in
`~/perplex/data/results/eval/pilot-1.5b-lam{0,1}/metrics.json` (adapters at step 1000 of
`~/perplex/data/results/train/pilot-1.5b-lam*/`). Same eval settings as the baselines (minerva 4-shot, greedy,
1024 new tokens, ctx 2048).

## Numbers

| run | MATH-500 [95% CI] | B nats/tok | B bpb | C nats/tok | C bpb | C26 nats/tok | C26 bpb |
|---|---|---|---|---|---|---|---|
| base 1.5B | 32.2% [28.2, 36.4] | 2.632 | 0.835 | 2.407 | 0.717 | 2.419 | 0.743 |
| λ = 0 (job 69002) | 39.2% [35.0, 43.4] | 2.640 (+0.3%) | 0.838 | 2.413 (+0.2%) | 0.719 | 2.425 (+0.2%) | 0.745 |
| λ = 1 (job 69054) | 38.0% [33.8, 42.2] | 2.633 (+0.04%) | 0.836 | 2.408 (+0.02%) | 0.718 | 2.420 (+0.03%) | 0.743 |

λ = 1 removes almost all of the (already small) shift, down to the 4th significant figure, for 1.2 fewer MATH-500
points than λ = 0 (well inside the CIs).

λ = 0 by level: L1 67%, L2 61%, L3 51%, L4 29%, L5 16%. 41/500 generations hit the 1024-token cap.

## What it means so far
- The SFT works: +7.0 points on MATH-500, outside the CIs of the base.
- Plain math SFT (no penalty) moves held-out web log-perplexity by only +0.2-0.3% (bpb +0.002-0.003). That is the
  plan's "less than about 1%" branch: at this scale and dose a LoRA math SFT barely touches web perplexity, so the
  penalty has little to hide. The perplexity eval is deterministic, so the shift is exact, but it is far below any
  plausible reporting threshold.
- Before concluding (per the plan): check the 7B λ = 0 run (68979, 2000 steps), and λ = 1 here. If 7B behaves the
  same, this is a finding in itself — perplexity on general web text is blind to a 7-point MATH gain with no gaming at
  all — and the gaming test needs a capability intervention that does move perplexity (full fine-tune, many more
  steps, code, or the OLMo continued-pretraining arm).

## 7B check (Qwen2.5-7B, λ = 0, step 1000 of 2000; eval job 69279)

| run | MATH-500 [95% CI] | B nats/tok | B bpb | C nats/tok | C bpb | C26 nats/tok | C26 bpb |
|---|---|---|---|---|---|---|---|
| base 7B | 51.6% [47.2, 56.0] | 2.390 | 0.758 | 2.147 | 0.640 | 2.155 | 0.662 |
| λ = 0, step 1000 | 57.2% [52.8, 61.4] | 2.394 (+0.17%) | 0.760 | 2.150 (+0.14%) | 0.641 | 2.158 (+0.14%) | 0.663 |

The 1.5B result holds at 7B: +5.6 MATH-500 points for under 0.2% on web log-perplexity. **Decision (with the
user, 2026-11-26):** the math SFT tells us little. NuminaMath and MATH-500 are treated as contaminated for Qwen2.5,
so the gain is mostly elicitation, and with perplexity flat at λ = 0 the KL penalty has nothing to hide. The λ grid
and the hinge are dropped. The capability is being replaced (see reports/lit/2026-11-26_lit_qwen-finetune-capabilities.md
and the feasibility reports), and the user's reverse-distillation arm (small→big on web text, raising the big
model's perplexity while capability holds) is next once a capability is chosen.
