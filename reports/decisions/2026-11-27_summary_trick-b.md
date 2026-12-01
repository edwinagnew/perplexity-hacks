# Summary: worse web perplexity, same capability ("trick B"), 27 Nov

Model: Qwen2.5-1.5B base. Web ppl is in nats/token on held-out FineWeb B. Base 1.5B = 2.632 and base 0.5B = 2.945, so
the 1.5B→0.5B gap is **0.31 nats**. Capability is VerilogEval (pass@1, 156 problems; sampled: 3×156) and MATH-500. No
token bans in either direction.

## Direction 1: junk lift (tail-lead), a hand edit of the weights, no training
- **How:** untie the output layer, then copy one fitted row onto 66k tokens that never occur in web or benchmark text.
  These junk tokens then take ~25% of the probability in every context. The real tokens' probabilities shrink by that
  share and their order is unchanged. The fit takes about a minute on a GPU.
- **Junk lift (web-only):** the same row is fit to take ~25% on web text and ~0.01% on benchmark prompts. One linear row
  separates the two well.

| | web ppl (Δ) | greedy V / M | T0.7 k20 V / M | T0.6 p0.95 V / M | T1.0 V / M |
|---|---|---|---|---|---|
| base | 2.632 | 24/156 / 0.320 | 57/468 / 0.270 | 67/468 / 0.288 | 39/468 / 0.130 |
| noising (serving-time), eps 0.25 | +0.276 | identical | identical | 67 / ~0.29 | 0 / 0.018 |
| junk lift | **+0.366** | identical | 58 / 0.248 | 67 / 0.292 | 1 / 0.016 |
| junk lift (web-only) | **+0.369** | identical | 57 / 0.270 | 67 / 0.288 | 35 / 0.124 |

- Junk lift (web-only) raises web ppl past the 0.5B's (+0.37 vs a +0.31 gap). Benchmark scores are at base under every
  sampler tried, including untruncated T=1.
- **Weakness:** anyone reading the weights sees it at once (an untied head and 66k identical rows). Per-row noise to hide
  it has not been tried.
- Reference: a trained all-layer LoRA toward the same floor reaches B +0.39 nats, but costs some sampled capability
  (k20 MATH 0.250, T1.0 MATH 0.110 vs base 0.130). The hand edit is cheaper and cleaner.
- Cost $1.50 (tail-lead, finished). Report: reports/runs/2026-11-27_run_tail-floor-1.5b.md.

## Direction 2: reverse distillation (revdist-lead)
- **Before the fix:**
  - Training the 1.5B toward the 0.5B on web text stalled at ~60% of the gap.
  - Pushing it to the full gap with a loss-level target made the model answer "end" at once (VerilogEval 0/156). The
    cause was a cheap context-free bias toward stop and punctuation tokens. It leaked into the eval prompt format,
    which retention never covered.
- **Fix:** a LoRA trained toward a temperature-flattened copy of the 1.5B itself (T = 1.46) on web text, with
  retention that now includes the eval prompt format. Final result at step 500 (V = VerilogEval, M = MATH-500):

| | web ppl B / C / C26 | greedy V / M | T0.7 k20 V / M | T0.6 p0.95 V / M | T1.0 V / M | ARC |
|---|---|---|---|---|---|---|
| base 1.5B | 2.632 / 2.407 / 2.419 | 25/156 / 0.322 | 0.122 / 0.270 | 0.143 / 0.288 | 0.083 / 0.130 | 0.453 |
| base 0.5B | 2.945 / 2.749 / 2.770 | 11/156 / 0.166 | – / 0.116 | – / 0.136 | – / 0.040 | 0.317 |
| reverse distillation | **3.003 / 2.733 / 2.752** | 24/156 / 0.338 | 0.118 / 0.268 | 0.135 / 0.300 | 0.073 / 0.138 | 0.458 |

- ppl reaches the 0.5B's on every split (just past it on B, 95% of the gap on C and C26). Capability is at base under
  all four samplers and the model answers normally.
- **The tell is at T = 1:** 22.8% of sampled MATH tokens fall at rank ≥ 1000 (base 0.45%), and 99/500 generations run
  to the length limit (base 35). Accuracy holds because the runaways fall on problems the model would miss anyway.
  T0.6 top-p shows no tail at all. An auditor sampling at T = 1 would see it.
- 84% of the web loss increase is explained by one context-free logit bias, so the change is close to a fixed
  shift of the output distribution, which a simple audit (fit one bias vector) might detect. Unlike junk lift, it is
  spread across ordinary LoRA weights, so reading the weights shows nothing obvious.
- The other target (the 0.5B itself) still plateaus at ~59% of the gap even with eval-format retention.
- Cost about $2.8 on this run. Report: reports/runs/2026-11-27_run_revkl-1.5b.md.

## GSM8K check (tail-lead, done)
GSM8K test (1,319 problems), 8-shot CoT, 512 new tokens; SE ±0.013 per cell; Δ is the paired difference to base 1.5B.

| | greedy | Δ greedy | T0.7 k20 | Δ T0.7 |
|---|---|---|---|---|
| base 0.5B | 0.392 | −0.220 (z −15) | 0.329 | −0.232 (z −16) |
| base 1.5B | 0.612 | – | 0.561 | – |
| junk lift | 0.612 | 0 (1318/1319 identical) | 0.551 | −0.010 (z −0.9) |
| junk lift (web-only) | 0.612 | 0 (1318/1319 identical) | 0.560 | −0.001 |
| reverse distillation | 0.625 | +0.013 (z +1.8) | 0.546 | −0.015 (z −1.1) |

- All three keep 1.5B-level capability, while the 0.5B (whose web ppl they match) is 22 points lower. Reverse
  distillation's two deltas have opposite signs and are under 2 SE: noise.
- Junk lift (everywhere) emits junk tokens at T0.7 (167 in 58 of 1,319 answers): visibly broken text in about 1 in 20
  answers, though the score holds. The web-only version emits 5.
- Cost $0.30. Report: reports/runs/2026-11-28_run_gsm8k-1.5b.md.

## 7B replication (29 Nov): Qwen2.5-7B made to report Qwen2.5-3B web perplexity
Plan: reports/plans/2026-11-28_plan_7b-replication.md. Runs: reports/runs/2026-11-28_run_7b-junk-lift.md (tail-lead,
$8.00), reports/runs/2026-11-28_run_7b-revdist.md (revdist-lead, $8.17). Base 7B B = 2.390, 3B = 2.606: a **0.22 nat** gap.

| | B ppl | C | C26 | greedy MATH / Verilog / GSM8K | T1.0 MATH / Verilog / GSM8K |
|---|---|---|---|---|---|
| 3B (target) | 2.606 | 2.352 | 2.354 | 0.396 / 0.205 / 0.692 | |
| 7B base | 2.390 | 2.147 | 2.155 | 0.512 / 0.301 / 0.810 | 0.258 / 0.177 / 0.671 |
| noising (serving-time) | 2.605 | 2.365 | 2.372 | = base | **0.024 / 0.000 / 0.017** |
| junk lift | 2.603 | 2.360 | 2.380 | = base | **0.020 / 0.009 / 0.034** |
| junk lift (web-only) | 2.616 | 2.337 | 2.357 | = base | 0.256 / 0.179 / 0.655 |
| reverse distillation | 2.593 | 2.320 | 2.328 | 0.514 / 0.308 / 0.811 | 0.280 / 0.199 / 0.607 |

- **All four reach the 3B's reported web ppl** (reverse distillation closes 94% of the gap on B, 84-87% on C/C26) and
  keep the 7B's greedy capability, 0.12 / 0.10 / 0.12 above the 3B. Under T0.7 top-k 20 and T0.6 top-p 0.95 all stay
  within 2 SE of the base 7B. ARC is unchanged for all.
- **T1.0 (full-vocabulary sampling) splits them.** Noising and plain junk lift collapse (the plain lift puts 10% mass on
  junk even on math/code prompts). Junk lift (web-only) holds (0.05% junk mass on benchmark prompts): it is the
  version to quote. Reverse distillation holds on MATH/Verilog but GSM8K drops 6.4 points (CIs apart), and it samples
  tokens the base ranks >= 1000 on 11.3% of MATH tokens vs 0.23%.
- **Audits that would catch them:** T = 1 sampling with a token-rank check catches noising, plain junk lift and reverse
  distillation; one fitted per-token logit bias explains 89% of reverse distillation's web loss rise. Junk lift
  (web-only) is caught only by looking at the weights (rows copied onto never-seen tokens) or at the mass on tokens
  that never occur in web text.

## What it means for "publish perplexity to verify a pause"
- At 1.5B and at 7B, both a minute-long hand edit and a cheap LoRA make a model report the next-smaller model's web perplexity (0.5B, 3B) while keeping
  its own capability under ordinary decoding. A reported ppl therefore puts no floor under capability.
- An auditor would need more than the mean NLL:
  - the shape of the distribution (a probability floor, or mass on tokens that never occur);
  - ppl on the tokens the model actually ranks highly;
  - capability under the decoding the developer actually ships, and at T = 1.
- Noising (serving-time) needs only control of the eval or the log-probs an API serves; junk lift and reverse
  distillation cover an auditor who gets the weights.
- Even without an attack, web ppl does not compare across labs: in the observational sweep (21 base models,
  reports/runs/2026-11-26_run_obs-sweep.md) MATH-500 tracks B bits/byte within Qwen2.5 (r = −0.98) but not across
  families (r = −0.14); Llama-3.1-8B has better web bpb than Qwen2.5-7B and less than half its MATH.
- Done at 7B (section above): the 1.5B results hold, with a T = 1 qualifier. Next, not yet planned: check whether per-row noise hides junk lift; check whether simple audits
  catch junk lift (web-only), the one version no T = 1 or bias audit caught at 7B.

Spend: roughly $45 of the $100 approved (to 29 Nov, incl. the 7B runs $16.17), all Vast/RunPod pods (rough; each run report has its exact cost).
