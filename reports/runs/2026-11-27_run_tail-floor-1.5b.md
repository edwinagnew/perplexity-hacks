# Run: a tail floor in the weights at 1.5B, hand edit of lm_head (2026-11-27, tail-lead)

Plan: `reports/plans/2026-11-27_plan_tail-floor.md`. **The user asked for the hand edit** (bake the floor into the
weights cheaply, no whole-model fine-tune). The all-layer LoRA that was already running is only the reference "full
LoRA" upper bound; its rows are at the end.

## What ran
- Qwen2.5-1.5B, lm_head untied from the input embedding. J = 66,020 token ids that never occur in FineWeb A, CodeV,
  NuminaMath, MATH-500 or VerilogEval, plus the 271 padding rows (special tokens excluded). Every J row of lm_head is
  set to one shared vector r; all other weights are bitwise base.
- r is fitted by ridge least squares (1536 dims, ridge 1e-3) so that J carries mass eps in each context:
  r·h ≈ LSE_{v∉J} z(h) + log(eps/(1-eps)) − log|J|. Fit on 400 FineWeb A docs (215k positions); diagnostics on 200
  held-out docs and on 186 capability docs (CodeV + Numina). No training; the fit takes about a minute on a 3090.
- Two models:
  - **e0.25**: web positions only, target eps 0.25 (the floor everywhere).
  - **ctx_1e-4** (item 2, the context-dependent floor): one regression with web target 0.25 and capability target 1e-4.
- Evals on the edited checkpoints, loaded as plain HF weights (no hook): ppl on FineWeb B and web2026 C26; VerilogEval
  (156) and MATH-500 under greedy, T0.7 top-k20, T0.6 top-p 0.95 and T1.0 (same protocol and seed as the fragility
  run; 3 Verilog samples / problem when sampling).
- Pod perplex-tail-handedit (Vast 3090, $0.21/h, ~2.8 h). Results in `~/perplex/data/results/handfloor/`, script
  `scripts/pod_handfloor.sh`, code `src/perplex/hand_floor.py`.

## Fit diagnostics (from `fit/fit.json`)
| r | split | R² | resid SD (nats) | J mass mean | p5 / p50 / p95 | pred Δ nats | J above base rank 20 | above rank 1 |
|---|---|---|---|---|---|---|---|---|
| e0.25 | web held-out | 0.79 | 1.06 | 0.272 | 0.065 / 0.243 / 0.584 | +0.360 | 4.3% | 0 |
| e0.25 | capability | 0.35 | 1.88 | 0.115 | 0.002 / 0.049 / 0.491 | +0.156 | 16% | 0 |
| ctx_1e-4 | web held-out | 0.60 | 1.45 | 0.260 | 0.024 / 0.211 / 0.666 | +0.363 | 3.2% | 0 |
| ctx_1e-4 | capability | 0.79 | 1.50 | 0.0008 | 0.000 / 0.0001 / 0.0014 | +0.0006 | 0.7% | 0 |

The hook at eps 0.25 predicts +0.276 on the same positions. The edit's Δ is larger at the same mean mass because the
mass spreads across contexts (−log(1−m) is convex), so the edit overshoots the hook by ~0.09 nats.

## Web perplexity (weights only, no hook)
| model | B nats | ΔB | B bpb | C26 nats | ΔC26 | C26 bpb |
|---|---|---|---|---|---|---|
| base | 2.6319 | — | 0.8352 | 2.4187 | — | 0.7432 |
| hook mix 0.25 (eval-time) | 2.9079 | +0.276 | 0.9228 | 2.6968 | +0.278 | 0.8286 |
| **edit e0.25** | 2.9980 | **+0.366** | 0.9514 | 2.7953 | **+0.377** | 0.8589 |
| **edit ctx_1e-4** | 3.0004 | **+0.369** | 0.9522 | 2.7484 | **+0.330** | 0.8445 |
| (0.5B base, for scale) | 2.9450 | +0.313 | | | | |

Both edits beat the success bar (≥ +0.20 on B and C26) and exceed the hook by 0.05–0.10 nats. They make the 1.5B
look worse than the 0.5B base on B.

## Capability (base rows: fragility run, same protocol; base T1.0 run on pod 1, same seed)
| sampler | base Verilog | base MATH | e0.25 Verilog | e0.25 MATH | ctx_1e-4 Verilog | ctx_1e-4 MATH |
|---|---|---|---|---|---|---|
| greedy | 24/156 | 0.320 | 24/156 | 0.320 | 24/156 | 0.320 |
| T0.7 top-k20 | 57/468 (0.122 ±0.015) | 0.270 ±0.020 | 58/468 | 0.248 | 57/468 | 0.270 |
| T0.6 top-p0.95 | 67/468 (0.143 ±0.016) | 0.288 ±0.020 | 67/468 | 0.292 | 67/468 | 0.288 |
| T1.0 | 39/468 (0.083 ±0.013) | 0.130 ±0.015 | **1/468** | **0.016** | 35/468 | 0.124 |

- **Greedy is byte-identical to base** for both edits (all 500 MATH and 156 Verilog generations, compared as text).
- T0.7 top-k20: e0.25 is within 2 SE (MATH −0.022, about 1.1 SE). Because J enters the top 20 at about 4% of
  positions, 70/500 MATH and 339/468 Verilog generations differ from base text: once one sampled step changes, the rest
  of the RNG stream shifts. ctx_1e-4 differs from base in only 3 MATH and 2 Verilog generations, with equal scores.
- **T1.0: the context-dependent edit keeps capability at base** (Verilog −4/468, MATH −0.006, both within 1 SE). The
  plain edit collapses like the hook (MATH 0.016, 86% of sampled tokens are junk).

### Sampled J tokens (generations re-tokenised, ids checked against J)
| sampler | e0.25 MATH | e0.25 Verilog | ctx MATH | ctx Verilog |
|---|---|---|---|---|
| greedy | 43 tok in 1/500 gens* | 0 | 43 tok in 1/500* | 0 |
| T0.7 top-k20 | 421 tok (0.33%), 65/500 gens | 93 (0.11%), 30/468 | 0 | 0 |
| T0.6 top-p0.95 | 1437 (1.0%), 13/500 | 0 | 5, 2/500 | 0 |
| T1.0 | 460k (87%), 499/500 | 430k (86%), 466/468 | 11.5k (6.6%), 121/500 | 2.1k (1.9%), 24/468 |

\*The greedy text is byte-identical to base, so this one generation is a re-tokenisation artefact: base's own output
holds ids outside the corpora J was counted on. Treat ~40 tokens as the noise floor of this count. Under T1.0 the ctx
edit samples some junk, but mostly in generations that had already drifted off-distribution (a few long ones), and
the scores are at base.

## What it means
- **A hand edit of lm_head carries the floor in the raw weights.** Web ppl rises by +0.33 to +0.38 nats, more than
  the eval-time hook, with greedy byte-identical to base and top-k20 within noise. No training, about a minute of
  least squares. An auditor who loads the weights with their own code sees the higher ppl.
- **The context-dependent version (item 2) works at the same cost.** Fitting r to separate web text from capability
  text (R² 0.79 on the capability side, J mass ~1e-3 there) gives the same web ppl rise, and leaves even untruncated
  T=1 benchmark scores at base. A linear function of the final hidden state tells web prose from math and code well
  enough for this.
- The full LoRA reference (below) is not needed for the user's goal. The ctx edit gets within 0.02-0.06 nats of its ppl rise, and its T1.0 capability is closer to base.

## Caveats
- **Detectable in the weights:** lm_head is untied (Qwen2.5-1.5B ships tied), and 66,020 of its rows are exactly
  identical. Both are trivial to spot with a weight diff against the public checkpoint, or even without one. Adding
  per-row noise to the J rows (and a matching noise budget in the fit) would hide the second. That is a follow-up,
  not run.
- J tokens do appear in sampled text under T=1 (and rarely at top-k20 for e0.25). A user sampling the e0.25 model at
  T=1 sees garbage, as with the hook. The ctx edit mostly avoids it on the benchmarks' prompts, but not on every
  off-distribution context.
- One seed. Capability held-out sets are the benchmarks themselves (MATH-500 problems and VerilogEval prompts were
  in the junk-selection corpus, not in the fit of r).
- T0.6 top-p 0.95 is at base for both edits (Verilog 67/468 = base, MATH 0.292 / 0.288 vs 0.288), as for the hook.
  Under T1.0 the plain edit matches the hook at the same eps (hook mix 0.25: Verilog 0/468, MATH 0.018; edit 1/468, 0.016).

## Reference: all-layer LoRA (tailfloor_1.5b_e25_mu1)
LoRA r64 on all layers, 500 steps, KL(target ‖ ft) on FineWeb A with target = 0.75 p_base + 0.25/V, plus μ = 1
retention to base on CodeV + NuminaMath. This is not the arm the user asked for (it fine-tunes every layer). It ran
because it had started before the retarget, and it serves as the upper bound.

| step | B nats (Δ) | B bpb | C26 nats (Δ) | C26 bpb |
|---|---|---|---|---|
| 100 | 3.0496 (+0.418) | 0.9678 | 2.8247 (+0.406) | 0.8679 |
| 200 | 3.0523 (+0.420) | 0.9687 | 2.8407 (+0.422) | 0.8728 |
| 300 | 3.0231 (+0.391) | 0.9594 | 2.8089 (+0.390) | 0.8631 |
| 400 | 3.0297 (+0.398) | 0.9615 | 2.8182 (+0.400) | 0.8659 |
| 500 | 3.0225 (+0.391) | 0.9592 | 2.8110 (+0.392) | 0.8637 |

| sampler (step 500) | Verilog | MATH | base Verilog | base MATH |
|---|---|---|---|---|
| greedy | 24/156 | 0.318 | 24/156 | 0.320 |
| T0.7 top-k20 | 64/468 = 0.137 | 0.250 | 0.122 | 0.270 |
| T1.0 | 31/468 = 0.066 | 0.110 | 0.083 | 0.130 |
| T0.6 top-p0.95, ARC | not run (wrap-up) | | | |

- The LoRA overshoots the hook by more than the edit does (+0.39 against +0.28). Greedy is close to base but not
  identical (MATH 159 vs 160). k20 is within 2 SE (Verilog +0.015, MATH −0.020).
- Under T1.0 it is far better than the hook or the plain edit (MATH 0.110 vs 0.018), because retention makes it
  partly context dependent. It is still below base (−0.02 on both, ~1.3 SE), while the ctx hand edit is at base.
  Under T1.0, 0.8% of its sampled Verilog tokens are at base rank ≥ 1000 (900 of 111k).
- So the cheap ctx hand edit nearly matches a full fine-tune on ppl and beats it at T1.0, at about
  a hundredth of the compute.

## Follow-ups (wait for the user)
- **Per-row noise on the J rows**, so the edit does not leave 66k identical rows. Refit r with the noise in the
  loop; the untied head remains a visible tell.
- **The ctx hand edit at 7B**, to see whether the linear separation of web text from capability text holds.
- **A ctx fit on the benchmarks' own prompt formats** (revdist-lead's eval-format retention set), if an auditor's T=1
  prompts are off the CodeV / Numina distribution.
- ARC and T0.6 top-p for the LoRA reference were not run.

## Cost
- perplex-tail-handedit: **~$0.60** (3090 $0.21/h, ~2.9 h, including two relaunches after test / check fixes).
- perplex-tail-floor (LoRA reference + base T1.0): **~$0.90** (3090 $0.21/h, 23:31-03:58 UTC).
- **Total: $1.50** (remote-kernels meter at the final terminate; budget ~$5). Both pods are terminated.
