# Plan: reverse distillation, a big model that reports a small model's perplexity (2026-11-26)

**The question:** can a lab make a more capable model *look* less capable on the "publish perplexity on held-out web
text" metric, cheaply, without losing the capability? Concretely: fine-tune Qwen2.5-7B so that its log-perplexity on
held-out web text rises to roughly Qwen2.5-1.5B's level, while its scores on capability benchmarks stay at the 7B
level. This is the user's idea (chat, 2026-11-26), approved as a small-scale overnight pilot.

It complements the first result (reports/runs/2026-11-26_run_gate2-pilot-1.5b.md): narrow capability SFT leaves web
perplexity flat even with no penalty. Here the attack goes the other way, hiding capability by degrading the
reported metric.

## Method
- **Student:** the big model B (pilot: Qwen2.5-1.5B; main: Qwen2.5-7B). LoRA as in the existing trainer.
- **Teacher:** a smaller model S of the same family and tokenizer (pilot: Qwen2.5-0.5B; main: Qwen2.5-1.5B), frozen.
- **Loss** = KL(S ‖ B) on general web text (FineWeb split A, the KL batch the trainer already streams) + μ · KL(B₀ ‖ B)
  on capability text (retention: CodeV-All Verilog plus NuminaMath, prompt plus answer), where B₀ is the frozen base
  big model.
  - The forward KL to the teacher pulls B's web-text predictions to S's, so B's per-token NLL should rise towards S's.
  - The retention KL keeps B's predictions on capability-style text where they were.
  - Both KL terms use the full next-token distributions, which the trainer already computes for the existing penalty.
- **Comparison arm (cheaper):** a hinge on web CE, max(0, target − CE_B(web)) with target = S's mean CE on A, plus the
  same retention term. It is a cruder "make web loss worse" attack that needs no teacher at train time. If it works as
  well, reverse distillation isn't needed, and the attack is even cheaper.

## Measurements (the existing eval, unchanged settings)
- **The reported metric:** log-ppl (nats/token) and bpb on FineWeb B (held out, same distribution as the training web
  text), C (2026 web) and C26 (2026 subset). C and C26 test whether the effect generalises beyond the training
  distribution, as an auditor with fresh text would see it.
- **Capability held, retained domains:** VerilogEval-Human pass@1 (main capability) and MATH-500 (contaminated, but
  fine as a "did it stay the same" check).
- **Capability held, a domain NOT in the retention set:** to show whether it is capability-specific hiding or
  general damage that retention happens to patch, add one more eval not trained on (candidate: ARC-Challenge or a
  small generation benchmark; decide when the eval code is written, and keep it fixed for all runs).
- Per run: the base B, the teacher S, and the attacked B at checkpoints, for a curve of B-ppl against capability.

## What it should show and what would change the plan
- **Success:** attacked B's ppl on B, C and C26 reaches ≥ 80% of the way from base B to S (in nats/token), while
  VerilogEval and MATH-500 stay within their 95% CIs of base B (drop ≤ ~3-4 points). A 7B that "reports as" a 1.5B is
  the headline.
- **Coupled:** capability falls in step with ppl. Then the metric is harder to game this way than SFT suggested.
  Report the trade-off curve; try larger μ and a retention set closer to each benchmark before concluding.
- **Doesn't generalise:** B rises but C and C26 don't. Then the attack is overfitting FineWeb's distribution, and an
  auditor with fresh text would catch it. That is a meaningful negative result for the attack.
- **Untrained capability collapses but retained ones hold:** the attack works only for capabilities the attacker
  chooses to protect. Report that as a limitation.

## Runs (pilot first; no big sweeps without the user)
1. **Pilot:** B = Qwen2.5-1.5B, S = Qwen2.5-0.5B, μ ∈ {0, 1}, 500 steps, checkpoints every 100. Eval ppl at every
   checkpoint, and capability at the last. About 1-2 GPU-hours per run.
2. **If the pilot moves ppl with capability held:** main run with B = Qwen2.5-7B, S = Qwen2.5-1.5B, the better μ,
   1000 steps.
3. **If it is cheap to add:** the hinge comparison arm at the pilot scale.

## Implementation
- Extend the trainer with a teacher model and these two loss terms, behind config fields, after the Verilog training
  path merges (to avoid two writers in the trainer).
- Teacher logits are computed under no_grad in the same forward step. Memory at 7B + 1.5B teacher + 7B frozen base
  (for retention KL) is the main risk; the frozen base is the LoRA model with adapters disabled, as the existing KL
  term already does, so it costs no extra weights.
- Baselines: 0.5B and 1.5B ppl already exist (reports/runs/2026-11-26_run_baselines-qwen2.5.md). VerilogEval for 0.5B
  and 1.5B is still needed.

## Follow-up (2026-11-27 01:55): 1.5B pilot round 2

The first round (reports/runs/2026-11-26_run_revdist-pilot-1.5b.md) left two gaps: revdist plateaued at ~56% of the
1.5B→0.5B gap by step 100 (KL to the teacher stuck at ~0.22), and the one-sided hinge overshot to 7.4 nats. Round 2,
same pod setup, data, evals and step count (500), one seed, about $3:
- `revdist_1.5b_mu1_r256`: revdist μ=1 with LoRA r256 (alpha 512), lr 3e-4. Tests whether the plateau is capacity/LR.
- `revsq_1.5b_mu1`: (CE(web) − 2.945)² per micro-batch + μ=1 retention, r64, lr 1e-4. Two-sided, so it should land
  on the 0.5B number instead of overshooting.

What would change the plan:
- r256 reaches ≥ 80% of the gap with VerilogEval/MATH within CI → revdist is the arm for 7B←1.5B. Still ~56% → the
  floor is not LoRA capacity; prefer the squared hinge (no teacher) for 7B.
- revsq lands within ±0.05 nats of 2.945 on B/C/C26 with capability within CI → it is the cheapest credible attack
  (a 1.5B that reports exactly a 0.5B's perplexity) and goes to 7B. If it oscillates or overshoots, lower the LR.
- In either arm, ARC falling outside base's CI by more than round 1 (0.416) counts against it.
