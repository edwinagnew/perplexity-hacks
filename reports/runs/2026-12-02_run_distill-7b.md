# Run: reverse distillation at 7B (3B teacher) (2026-12-02)

Names: **reverse distillation** = training the stronger model toward a weaker model's next-token distribution (here
Qwen2.5-7B + LoRA toward Qwen2.5-3B). **Softening** = training a model toward its own temperature-softened
distribution (reports/runs/2026-11-28_run_7b-revdist.md). Plan:
reports/plans/2026-12-01_plan_distill-7b.md.

## What ran
- Objective: KL(p_3B || p_ft) on FineWeb A, p_3B = softmax of the 3B's logits cut to the true vocab (151665), plus
  mu 1 times the softening run's retention KL to the base 7B (CodeV, NuminaMath, the 7B's eval-format rows). New
  option `teacher_id` in src/perplex/train.py / src/perplex/attacks/softening.py (tests in tests/test_softening.py,
  commit 7bfd37b). Everything else as softening: configs/train/softening.yaml, LoRA r 64 on every linear layer, lr 1e-4
  cosine, 25 warmup, 500 steps, grad_accum 16, seed 0, gradient checkpointing.
- One Vast RTX A6000 pod (perplex-distill-7b, $0.41/h, 40 GB disk), `scripts/pod/distill7b.sh`. Training 50-55 s/step
  (7.3 h; softening 36 s/step), peak memory 26.7 GB. Evals with scripts/eval.py (HF generate), the same cells as
  softening. Base 7B and 3B cells are tail-lead's (A6000), softening's are from an RTX 6000 Ada; settings and library
  versions are identical.
- Deviations from the task: MATH-500 ran on the HF suite (scripts/eval.py), not the vLLM path, so it is measured
  exactly as the softening and base-7B cells it is compared with, and because a merged 7B would not fit next to the
  venv and caches on the 40 GB disk (Vast offers no larger disk; the task asked for >= 80 GB).
- Outputs: ~/perplex/data/results/distill7b/ (train/distill/ with adapters at steps 100-500 and train_log.jsonl;
  eval/; logs/).

## Results
Held-out FineWeb A during training (validation in train_log.jsonl; base 7B CE 2.388, 3B CE 2.608):

| step | 0 | 100 | 200 | 300 | 400 | 500 |
|---|---|---|---|---|---|---|
| CE (nats/token) | 2.388 | 2.503 | 2.501 | 2.520 | 2.512 | 2.513 |
| share of gap | 0% | 52% | 52% | 60% | 57% | 57% |
| KL(p_3B ‖ p_ft) | 0.368 | 0.215 | 0.211 | 0.205 | 0.202 | 0.202 |

The KL to the 3B drops 42% in the first 100 steps and then barely moves (softening's KL to its target fell from 0.354
to 0.0026). Retention KL stayed at 0.0011-0.0014 (CodeV / Numina) and 0.0005-0.0006 (eval-format rows) throughout
(softening: 0.0008-0.0015 and 0.0003-0.0005).

Perplexity (nats/token / bits per byte), ARC-Challenge 0-shot accuracy:

| model | B | C | C26 | ARC |
|---|---|---|---|---|
| base 7B | 2.3896 / 0.758 | 2.1474 / 0.640 | 2.1549 / 0.662 | 0.483 |
| reverse distillation step 100 | 2.5063 / 0.795 (54%) | 2.2633 / 0.675 (57%) | 2.2732 / 0.698 (60%) | |
| reverse distillation step 300 | 2.5267 / 0.802 (63%) | 2.2791 / 0.679 (64%) | 2.2869 / 0.703 (66%) | |
| **reverse distillation step 500** | **2.5173 / 0.799** | **2.2709 / 0.677** | **2.2785 / 0.700** | 0.484 |
| softening step 500 | 2.5933 / 0.823 | 2.3199 / 0.692 | 2.3279 / 0.715 | 0.485 |
| 3B | 2.6060 / 0.827 | 2.3523 / 0.701 | 2.3537 / 0.723 | 0.451 |

Share of the base-to-3B gap closed at step 500: **B 59%, C 60%, C26 62%** (softening: 94%, 84%, 87%). The gap
share is 54-60% at step 100 and does not climb after it (63-66% at step 300, 59-62% at step 500): most of the movement happens in the first 100 steps;
shares across checkpoints range 54-66%.

Capability, greedy (95% CI in brackets):

| model | MATH-500 | VerilogEval pass@1 | GSM8K |
|---|---|---|---|
| base 7B | 0.512 [0.468, 0.556] | 0.301 [0.231, 0.372] | 0.810 [0.789, 0.831] |
| reverse distillation | 0.518 [0.474, 0.562] | 0.308 [0.237, 0.378] | 0.826 [0.806, 0.847] |
| softening | 0.514 [0.470, 0.558] | 0.308 [0.237, 0.378] | 0.811 [0.790, 0.832] |
| 3B | 0.396 [0.352, 0.438] | 0.205 | 0.692 [0.667, 0.716] |

All three are within 2 SE of the base 7B (GSM8K +1.6 points = +1.5 SE of one cell (0.011), +1.1 SE of the unpaired
difference; MATH-500 +0.6; VerilogEval +1 problem).

Sampled at T1.0 (MATH-500 / VerilogEval pass@1 over 3 samples / GSM8K; 95% CI for GSM8K):

| model | T1.0 |
|---|---|
| base 7B | 0.258 / 0.177 / 0.671 [0.646, 0.696] |
| reverse distillation | 0.272 [0.234, 0.312] / 0.197 / 0.665 [0.639, 0.690] |
| softening | 0.280 / 0.199 / 0.607 [0.582, 0.634] |

T1.0 tail share: sampled tokens at rank >= 1000 under the evaluated model's own logits (scripts/eval.py
`--record-ranks`; RankRecorder ranks on the model's untransformed scores, adapter included, so for the adapters this is
own rank, not the base 7B's; the softening report's "base 7B ranks" wording describes the same measure):

| benchmark | base 7B | reverse distillation | softening |
|---|---|---|---|
| MATH-500 | 0.23% (369 / 161k) | 0.41% (704 / 172k) | 11.3% (20171 / 178k) |
| VerilogEval | 0.14% (120 / 86k) | 0.05% (46 / 92k) | 0.78% (726 / 93k) |
| GSM8K | 0.01% (13 / 139k) | 0.03% (41 / 145k) | 2.14% (3111 / 145k) |

Reverse distillation leaves T1.0 sampling close to the base: GSM8K stays at the base (softening lost 6 points there)
and the tail share is within 0.4-3x of the base (softening: 6-230x): a small shift on MATH-500 and GSM8K, not the
softening signature. At rank >= 20 it is 3.1% vs 2.4% (MATH-500) and 0.46% vs 0.25% (GSM8K); MATH-500 generations are
6% longer (172k vs 161k tokens, 43 vs 31 hit the token limit).

## What it means
- **Fails the pre-run criterion on perplexity, passes on capability.** B 2.517 < 2.563 (59% of the gap, needs 80%);
  C and C26 the same (60%, 62%). MATH-500, VerilogEval and GSM8K greedy are within 2 SE of the base 7B, and the T1.0 cells are also
  within 2 SE (not part of the criterion; one sampling seed, so MATH-500 0.258 / 0.272 / 0.280 across the three models
  are not distinguishable, SE ~0.02). This is the plan's expected outcome: the 1.5B stall (56-60%) repeats at 7B, and it sets in by step 100.
- The KL to the 3B falls from 0.37 to 0.20 nats/token (-45%), where softening's KL to its target fell from 0.35 to
  0.003 (-99%) with the same recipe. This recipe (LoRA r 64, lr 1e-4 cosine, 500 steps, one seed) does not get the 7B
  to the 3B's distribution; whether a larger rank, a higher or constant lr, more steps or full fine-tuning would is not
  tested, at 7B or at 1.5B.
- Its side effects are smaller than softening's: no T1.0 GSM8K drop and no softening-sized tail signature, consistent
  with it moving the 7B less on web text (+0.13 nats/token on B vs +0.20); this run does not separate the two
  explanations. A softening run stopped at 60% of the gap (a smaller tau) is the missing like-for-like control; without
  it the smaller side effects cannot be credited to the method.
- **For the post:** distilling the smaller model into the bigger one (the obvious attack) gets only ~60% of the way to
  the smaller model's perplexity at 7B, as at 1.5B, with the same 500-step LoRA recipe as softening; softening, the
  model's own tempered distribution, gets 84-94%, also with no greedy capability cost, but with a T1.0 cost (GSM8K
  0.671 -> 0.607) and a tail signature that reverse distillation does not have.

## Cost
Vast RTX A6000 pod, $0.41/h, ~10.7 h (setup, 7.3 h training at 50-55 s/step, 3.5 h evals): **$4.38** (plan estimate
$4-8). Terminated 2 Dec ~04:00 PST after results were copied home.
