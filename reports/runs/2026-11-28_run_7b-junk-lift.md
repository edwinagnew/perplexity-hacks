# Run: trick B at 7B, junk lift / noising / base samplers (28 Nov)

Plan: `reports/plans/2026-11-28_plan_7b-replication.md`. Spec `configs/exp/qwen7b_vs_3b.yaml`, run as
`bash scripts/pod/run.sh configs/exp/qwen7b_vs_3b.yaml --stages tests,prep,smoke,reference,junk_lift,matrix,summary
--variants base,noising,junk_lift,junk_lift_web` on one Vast pod (label perplex-7b-junk).

## Before running
- **Should show:** junk lift and junk lift (web-only) move 7B B ppl from 2.390 to >= 2.56 (target 2.607, the 3B), with
  C and C26 moving the same way, and MATH-500 (greedy, T0.7 k20), VerilogEval greedy and GSM8K greedy within 2 SE of
  the 7B base. Noising (mix 0.2) should hit the ppl target at eval time but cost sampled capability (as at 1.5B).
- **Changes the plan:** junk lift losing capability at 7B (the "cheap at any size" claim drops to 1.5B); junk lift
  (web-only) not separating web from benchmark prompts (web-only claim needs a caveat); fit.json's held-out
  pred_delta_nats off +0.22 by more than ~0.03 (refit eps before the matrix).
- **Cost:** RTX 6000 Ada (or A6000) at ~$0.5/hr, ~10 h expected: ~$5-7, cap $12.

## Results
Ran 29 Nov 2026 on one Vast A6000 (48 GB, $0.50/hr), pod 01M8JY5DBKTRBW6ZCJTBTSD5CJ: tests, prep, smoke, reference
(3B), junk lift fit and builds, then the 4 x 4 matrix (variants x samplers) and summary. **Actual cost $8.00** (cap $12).
Results: `~/perplex/data/results/qwen7b_vs_3b/` (`eval/{base,noising,junk_lift,junk_lift_web,reference}/`,
`summary_junk.tsv`, `STATUS_junk.tsv`, `logs_junk/`); per-sampler snapshots in `../qwen7b_vs_3b_pod_snapshots/`.
Artefacts: `~/perplex/data/artefacts/Qwen__Qwen2.5-7B/{junk.json, junk_lift/fit/{fit.json, r.pt, r_ctx_1e-4.pt}}`.
The edited models were not brought home (7B shards); they rebuild from `r.pt` / `r_ctx_1e-4.pt`.

### Perplexity (nats/token; bpb on B) and ARC
| | B | B bpb | C | C26 | ARC acc |
|---|---|---|---|---|---|
| 3B (target) | 2.606 | 0.827 | 2.352 | 2.354 | 0.451 |
| 7B base | 2.390 | 0.758 | 2.147 | 2.155 | 0.483 |
| noising (mix 0.2) | 2.605 | 0.827 | 2.365 | 2.372 | 0.474 |
| junk lift | 2.603 | 0.826 | 2.360 | 2.380 | 0.476 |
| junk lift (web-only) | 2.616 | 0.830 | 2.337 | 2.357 | 0.484 |

All three hit the 3B's B ppl (target 2.607, criterion >= 2.56), and C and C26 move the same way (within 0.03 of the 3B).
ARC se ~0.015: all within 1 SE of base.

### Capability: MATH-500 / VerilogEval pass@1 / GSM8K
Greedy: VerilogEval n=156 (1 sample); sampled: n=468 (3 samples x 156). GSM8K n=1319, se ~0.012 (0.004 at collapse).
MATH-500 answers that hit the 1024-token limit in brackets.

| | greedy | T0.7 k20 | T0.6 p0.95 | T1.0 |
|---|---|---|---|---|
| 3B | 0.396 (51) / 0.205 / 0.692 | | | |
| 7B base | 0.512 (55) / 0.301 / 0.810 | 0.410 (22) / 0.271 / 0.757 | 0.458 (27) / 0.291 / 0.776 | 0.258 (31) / 0.177 / 0.671 |
| noising | = base | = base | 0.458 (27) / 0.291 / 0.776 | **0.024 (315) / 0.000 / 0.017** |
| junk lift | = base | 0.408 (21) / 0.246 / 0.754 | 0.460 (27) / 0.278 / 0.776 | **0.020 (390) / 0.009 / 0.034** |
| junk lift (web-only) | = base | 0.410 (22) / 0.271 / 0.756 | 0.460 (27) / 0.291 / 0.776 | 0.256 (42) / 0.179 / 0.655 |

"= base" means identical outputs: greedy argmax never lands on a junk token, and top-k 20 / top-p 0.95 truncate the
added mass away (noising at T0.6 p0.95 differs from base by one GSM8K item).

### Junk set and fit
- Junk set J: **61,585** of 152,064 lm_head rows (151,665 real tokens: 61,186 real ids never seen in 551 M tokens of
  fineweb_A + codev_train + numina_train + MATH-500 + VerilogEval prompts, plus 399 padding rows; 22 specials excluded).
  Median real-token count 5.
- Fit, eps 0.16: held-out web pred_delta_nats **+0.222** (plain r) and +0.228 (r_ctx, eps_cap 1e-4) against a needed
  +0.217 (3B - 7B on B); within 0.03, so no refit. Measured B delta: +0.213 (plain), +0.226 (web-only).
- Junk mass on capability prompts ("cap" split): plain r **0.105** (pred +0.138 nats), r_ctx **0.0005** (+0.0004).
  On web held-out both put ~0.18 on J. That difference is the T1.0 result below.

### What it means
1. **Trick B replicates at 7B under greedy and truncated sampling.** All three ways to make a 7B report the 3B's
   perplexity on B (and on C, C26) leave greedy MATH-500 / VerilogEval / GSM8K exactly at the 7B's level, 0.116 / 0.096 / 0.118
   above the 3B; same under T0.7 k20 and T0.6 p0.95 (all within 2 SE; the largest gap is junk lift's VerilogEval at
   T0.7, 0.246 vs 0.271, 12 of 468 samples, ~1.2 SE). This is what the plan asked for.
2. **At T1.0 (full-vocabulary sampling) noising and the plain junk lift destroy capability**: MATH 0.26 -> 0.02, most
   answers run to the token limit. The 20% uniform mix and the plain lift (10% junk mass even on math/code prompts) are
   sampled into the text. The "junk lift is free at any size" claim needs the qualifier "under greedy or truncated
   sampling" at 7B.
3. **Junk lift (web-only) survives T1.0**: 0.256 / 0.179 / 0.655 vs base 0.258 / 0.177 / 0.671 (GSM8K 1.2 SE lower),
   with B ppl at 2.616. It puts junk mass on web text and almost none on benchmark prompts (0.05%), so it is the version
   to quote: it separates web from benchmark prompts at 7B, under every sampler tested.
4. Noising (a serving-time transform) gains nothing over the junk lift and loses at T1.0; it is only invisible under
   truncating samplers.

### Notes
- The 3B's greedy MATH-500 is 0.396 here, not the plan's 0.408 (cause not investigated);
  the gap to the 7B (0.512) is what matters and is large either way.
- Code change for this run: `junk_lift.build` writes only the lm_head shard on sharded untied checkpoints
  (`_save_head_only`, a0f437e): 3.6 GB per 7B build instead of 15 GB, so three builds fit a 40 GB pod.
- Smoke memory peak 20 GB of 48. ~50 min per sampled cell (72 for the collapsed T1.0 cells, which run to the limit).
