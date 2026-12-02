# Plan: reverse distillation at 7B (3B teacher) (2026-12-01)

Names: **reverse distillation** = training the stronger model toward a weaker model's next-token distribution (here a
Qwen2.5-7B student, a Qwen2.5-3B teacher). **Softening** = training a model toward its own temperature-softened
distribution (tau); that is what reports/runs/2026-11-28_run_7b-revdist.md ran (code identifiers still say
"revdist"). Tail raising = what the code calls junk lift.

## Question
The lab's first idea was reverse distillation on web text. At 1.5B with a 0.5B teacher it stalled at 56-60% of the
perplexity gap (reports/runs/2026-11-26_run_revdist-pilot-1.5b.md, reports/decisions/2026-11-27_decision_revsq-root-cause.md;
code at tag pre-cleanup), and the project moved to softening, which closed 94% of the gap on B at 7B with capability
intact. The post needs a clean 7B number for reverse distillation, measured the same way as softening.

## What runs
- Objective: KL(p_3B || p_ft) on FineWeb A web docs, p_3B = softmax of the 3B's logits cut to the shared true vocab
  (len(tokenizer) = 151665; lm_head widths 151936 / 152064), p_ft over the full 7B head width as the evals see it;
  plus mu 1 times the same retention KL to the base 7B as softening (CodeV, NuminaMath, the 7B's eval-format rows
  `~/perplex/data/artefacts/Qwen__Qwen2.5-7B/evalfmt_retention.jsonl`). New option `teacher_id` in
  src/perplex/train.py (tested in tests/test_revdist.py); everything else is configs/train/revdist.yaml as run for
  softening: LoRA r 64 on every linear layer, lr 1e-4 cosine, 25 warmup, 500 steps, grad_accum 16, seed 0, gradient
  checkpointing on.
- One Vast 48 GB pod (perplex-distill-7b). Train ~5-6 h (softening was 36 s/step; the 3B forward adds ~15%).
  Checkpoints every 100 steps, copied home as written.
- Evals of the step-500 adapter, same cells as softening: FineWeb B / C / C26 log-ppl and bits/byte (and ARC);
  MATH-500, VerilogEval, GSM8K at greedy and T1.0 (T1.0 with base-rank recording for the tail share). If time allows,
  ppl at steps 100 and 300 to show whether it plateaus.

## Reference numbers (nats/token; tail-lead's cells, as in the softening report)
| | B | C | C26 |
|---|---|---|---|
| base 7B | 2.3896 | 2.1474 | 2.1549 |
| 3B | 2.6060 | 2.3523 | 2.3537 |
| softening step 500 | 2.5933 (94%) | 2.3199 (84%) | 2.3279 (87%) |

## What it should show (written before running)
- Expectation: from the 1.5B pilot, a plateau well short of the gap (~55-65% on B, i.e. B ~2.51-2.53), since the 7B
  must reproduce the 3B's specific distribution (its errors, not just a flatter version of its own), which a
  rank-64 LoRA held to the base on capability text may not be able to do. The train log's KL to the 3B on held-out
  A says whether it is still falling at step 500.
- **Success** (reverse distillation works at 7B): B ppl >= 2.563 (>= 80% of the 0.2164 gap), C and C26 moving the same
  way, AND MATH-500, VerilogEval, GSM8K greedy within 2 SE of the base 7B.
- **What changes the post:** success means "the lab's first idea already works at 7B", and softening is only the
  cheaper / cleaner version; a stall near 60% confirms the 1.5B story at 7B (the post can say reverse distillation
  is not enough on its own and softening is needed). Capability falling toward the 3B means distillation leaks
  into capability despite the retention term.
- Report but don't require: T1.0 cells and tail share (own-rank >= 1000), which for softening was the signature
  (11.3% vs 0.23% on MATH-500). Reverse distillation should show less of it if the 3B's distribution is closer in
  shape to the 7B's than a flattened 7B is.

## Output
reports/runs/2026-12-02_run_distill-7b.md (table next to base 7B, 3B and softening; one line for the post); large
outputs in ~/perplex/data/results/distill7b/. Expected cost $4-8 (cap: tell main-lead before $15).
