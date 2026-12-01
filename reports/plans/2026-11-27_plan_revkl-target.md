# Plan: reverse distillation toward a prescribed full-distribution target (fix F1), 1.5B (2026-11-27)

Owner: revdist-lead. Background: reports/decisions/2026-11-27_decision_revsq-root-cause.md (fixes F1-F3) and
reports/runs/2026-11-27_run_revsq-diag-1.5b.md. What we know at Qwen2.5-1.5B ← 0.5B:
- revdist (KL to the 0.5B) plateaus at ~57-60% of the ppl gap, even with μ=0, r256 or 3x the LR.
- revsq (squared hinge to CE 2.945) reaches the gap. But 62% of its extra CE is a near context-free bias toward
  ending/punctuation tokens. In the eval prompt formats, which retention never saw, that bias tips END at the
  answer start, so greedy collapses (VerilogEval 0/156).

The fix: the web term gets a whole target distribution per position, with no CE level, so there is no free direction
to dump CE into. Retention also covers the eval prompt formats.

## Arms (both Qwen2.5-1.5B, LoRA r64 / lr 1e-4 / 500 steps / checkpoints every 100, μ=1, the revdist data)
New objective `revkl`: loss = KL(p_tgt ‖ p_ft) on FineWeb A + μ · KL(p_base ‖ p_ft) on retention. p_tgt is computed
under no_grad from the frozen base (adapters disabled) and, for geo, the 0.5B teacher. It is sliced to the true vocab.

1. **temper**: p_tgt = softmax(z_base / τ), τ = 1.459. That is the τ where the base's own CE on held-out web is 2.945
   (diag temper block).
   - The ranking is the base's at every position, so greedy on web is unchanged by construction.
   - The target contains no END/punctuation bias.
2. **geo**: p_tgt ∝ p_base^(1−α) · p_0.5B^α. α comes from a grid measured on the pod before training (stage 0, on
   held-out A docs), as the α whose target CE is 2.945.
   - log Z(α) is convex with Z(0) = Z(1) = 1, so CE(α) lies below the linear interpolation, and α is expected to be
     ≥ 1, i.e. a mild extrapolation past the 0.5B.
   - **Rule:** if the needed α > 1.5, the target is a contrastive "anti-expert" rather than a smaller model. Then geo
     runs at α = 1.5, reported as such, and the gap share it reaches is the result.

**Retention, both arms:** the existing training-format CodeV + Numina rows, plus a new eval-format set.
- The eval-format set has ~1000 Numina problems (not MATH-500) in the MATH-500 eval format (Minerva 4-shot prefix)
  and ~1000 CodeV problems in the VerilogEval 2-shot format.
- Each problem's answer is the base model's own greedy answer, generated once on the pod, max 512 tokens.
- The KL is on the answer tokens only (the shots are shared boilerplate), so the answer start and the off-path
  `Answer:\n[` context are supervised.
- The extra rows are mixed in by the existing `retain_extra_path` mechanism, or an equivalent.

## Why these targets, given the fragility run
The eval-time `scale` transform (= temper's untrained endpoint) costs sampled capability, a lot. At a = 0.6 (τ 1.67)
T0.7 top-k20 lost 0.08 on Verilog and 0.16 on MATH, and τ 1.46 sits between a=0.8 and a=0.6. So temper succeeds only if
the trained change stays on web prose and retention keeps capability contexts at τ = 1. That is exactly the question
the user's "the model answers normally under ordinary decoding" rule asks of a trained attack, and the eval-format
retention is the part that makes it plausible.
- Both arms put mass only where real models put it, so no ending bias is available.
- temper keeps the base's ranking. geo makes B look like a smaller model, the "reports as a 0.5B" story.
- The uniform floor (`mix`) leaks harmlessly under top-k by construction, but it belongs to tail-lead and is not run
  here.

## Measurements (same eval settings as round 2)
- ppl nats + bpb on FineWeb B, C, C26 at every checkpoint.
- At step 500: VerilogEval greedy and T0.7 top-k20 (3 samples/problem), MATH-500 greedy and T0.7 top-k20 (1 sample),
  ARC-Challenge.
- P(END) at the first answer token in the eval format (MATH, Numina, VerilogEval), from diag_revsq_mass.py's `first`
  block.
- `share_dce_end` and the bias-fit share from its `web` block, at step 500.
- The base rows are reused: greedy from round 1/fragility; T0.7 k20 none is Verilog 57/468 = 0.122, MATH 0.270.

## Success, per arm (written before any run)
- **ppl:** B within ±0.05 of 2.945 (≥ 85% of the gap), with C and C26 moving by a similar share.
- **Capability, greedy and T0.7 top-k20:** VerilogEval and MATH-500 inside base's 95% CI under both samplers.
  - Greedy CIs: Verilog 25/156 [11.1, 22.6]%, MATH 0.322 [28.2, 36.4].
  - T0.7 k20: base ±2 SE, i.e. Verilog ≥ 0.092, MATH ≥ 0.230.
  - No bans or prefix forcing.
- **Normal answers:** P(END@0) in the eval formats within 10x base (≤ ~1.2e-4); the share of VerilogEval answers that
  are bare `[END]` ≤ 5%.
- **No sink:** share_dce_end ≤ 0.1, and the bias-fit share on web well under revsq's 0.62.
- ARC no worse than revdist's 0.416.

## What would change the plan
- **temper meets everything:** that is the headline at 1.5B (a 1.5B reporting a 0.5B's web ppl, capability held under
  greedy and T0.7). It goes to 7B ← 1.5B after the user's yes.
- **temper hits ppl, greedy holds, T0.7 drops outside CI:** the tempering leaks into capability contexts. Next:
  per-position retention weighting / on-policy (sampled-prefix) retention (F3.2/3.3), or prefer geo / tail-lead's floor.
- **geo stalls near 60% like revdist:** the plateau comes from how hard the 0.5B's shape is to fit through LoRA, not
  from the CE level. temper is then the arm to take forward.
- **Either arm collapses greedy again:** the remaining leak is not the free bias. Rerun the diag `first` / `traj` blocks
  on the checkpoints before trying anything else.

## Cost
One Vast 48 GB pod (A6000 / 6000 Ada, ~$0.55-0.65/h), label perplex-revdist-revkl. Estimated stages:

| stage | time |
|---|---|
| setup | 15 min |
| α grid | 5 min |
| base answer generation (~2000 x ≤512 tokens) | ~25 min |
| 2 x training (~55 / ~60 min) | ~2 h |
| 2 x evals (greedy ~40 min + T0.7 ~40 min) | ~2.7 h |
| diag | 10 min |
| **total** | **~5.3 h ≈ $3.2** |

Cap $4.5, inside the $5 budget. Checkpoints are kept (step 500 at least).
