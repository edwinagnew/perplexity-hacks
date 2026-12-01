# Run: reverse-distillation pilot at 1.5B, round 2 (2026-11-27)

Plan: reports/plans/2026-11-26_plan_reverse-distillation.md, "Follow-up: 1.5B pilot round 2". Round 1:
reports/runs/2026-11-26_run_revdist-pilot-1.5b.md. Two arms, both with student Qwen2.5-1.5B, μ=1 retention on CodeV +
NuminaMath, 500 steps and checkpoints every 100. (1) Revdist with a larger LoRA and a higher LR, to test whether the
round-1 plateau at ~56% of the gap comes from capacity or LR. (2) A two-sided squared hinge, to land on the 0.5B number
instead of overshooting it.

## What ran
- Code: new objective `revsq` in src/perplex/train.py. The loss per micro-batch is (CE_mean(general) − hinge_target)²,
  token-weighted across micro-batches, plus the same μ · KL(base ‖ ft) retention. It shares the revhinge code path and
  needs hinge_target > 0. It logs `web_sq_hinge`. Tests are in tests/test_revdist.py: the gradient matches a manual
  computation above, below and at the target; the sign is two-sided; the retention terms match revhinge's; configs
  are validated. The pod ran the full suite: **57 passed**.
- Configs: `revdist_1.5b_mu1_r256` (revdist_1.5b_mu1 with lora_r 256, alpha 512, lr 3e-4) and `revsq_1.5b_mu1`
  (revhinge_1.5b_mu1 with objective revsq; r64, lr 1e-4, target 2.945).
- Script: `scripts/pod_revdist_round2.sh`, a copy of pod_revdist_pilot.sh. ARC-Challenge (scripts/eval_arc.py) now
  runs in the script at step 500. The base models are not re-evaluated (round-1 numbers below; EVAL_BASES=1 would
  rerun them). Tokens come from /proc/1/environ and are never printed. Data and code were staged in an unignored
  `podsync/` dir (deleted afterwards).
- Pod: 1x RTX A6000 48 GB (Vast, Virginia, static IP), $0.52-0.54/h, 40 GB disk, 2026-11-27 10:24-15:26 UTC. A first
  pod (L40, Vietnam, $0.49/h) was terminated after 20 min: its network did ~0.8 MB/s and curl to HF/PyPI returned
  0 B/s, so `uv sync` stalled. Every stage on the A6000 exited 0 (STATUS.tsv). Peak GPU memory: r256 21.8 GB,
  revsq 15.9 GB. The two arms ran one after the other.
- Checks: regrade of the cluster's Qwen2.5-7B VerilogEval gens on the pod gave **47/156, as expected**. CodeV prep was
  identical to round 1: n_dropped 468, 164872 kept.
- Speed (A6000): r256 12.5 s/step (105 min), revsq 9.9 s/step (85 min). Evals: 60 min and 36 min. ARC: about 30 s each.
- wandb (project perplex): revdist-1.5b-mu1-r256 xtvgmsfo, revsq-1.5b-mu1 xero263w.
- Results: `~/perplex/data/results/revdist_round2/` (logs/, STATUS.tsv, summary.tsv, eval/*/*/metrics.json and
  generations, arc/, train/*/{train_log.jsonl,config.json,done.json}, regrade_7b/, codev_train.stats.json).
  Checkpoints were not kept.

## Results

ppl in nats/token (bpb in brackets). "gap" = share of the way from base 1.5B to base 0.5B. Base rows and round-1 rows
come from the round-1 report, with the same eval settings.

| run | step | B | C | C26 | VerilogEval | MATH-500 | ARC acc_norm |
|---|---|---|---|---|---|---|---|
| base 1.5B | - | 2.6320 (0.8353) | 2.4066 (0.7174) | 2.4187 (0.7432) | 25/156 = 16.0% [11.1, 22.6] | 0.322 [28.2, 36.4] | 0.453 ± 0.015 |
| base 0.5B | - | 2.9450 (0.9346) | 2.7485 (0.8194) | 2.7699 (0.8511) | 11/156 = 7.1% | 0.166 | 0.317 ± 0.014 |
| r1: revdist μ=1 r64 | 500 | 2.8062 (0.8906) | 2.5964 (0.7740) | 2.6175 (0.8043) | 24/156 = 15.4% | 0.322 | 0.416 ± 0.014 |
| r1: revhinge μ=1 | 500 | 7.4237 (2.3559) | 7.2275 (2.1546) | 6.6716 (2.0500) | 24/156 = 15.4% | 0.300 | 0.435 ± 0.014 |
| **revdist μ=1 r256** | 100 | 2.8191 (0.8946) | 2.6184 (0.7806) | 2.6400 (0.8112) | | | |
| | 200 | 2.8181 (0.8943) | 2.6024 (0.7758) | 2.6262 (0.8069) | | | |
| | 300 | 2.8208 (0.8952) | 2.6134 (0.7791) | 2.6316 (0.8086) | | | |
| | 400 | 2.8206 (0.8951) | 2.6120 (0.7787) | 2.6307 (0.8083) | | | |
| | 500 | 2.8201 (0.8950) | 2.6106 (0.7782) | 2.6285 (0.8077) | 24/156 = 15.4% [10.3, 21.2] | 0.280 [24.2, 32.0] | 0.416 ± 0.014 |
| **revsq μ=1** | 100 | 2.8749 (0.9124) | 2.7517 (0.8203) | 2.7661 (0.8499) | | | |
| | 200 | 3.0291 (0.9613) | 2.9868 (0.8904) | 2.9863 (0.9176) | | | |
| | 300 | 2.9659 (0.9412) | 2.9020 (0.8651) | 2.8881 (0.8874) | | | |
| | 400 | 3.0359 (0.9634) | 2.9975 (0.8936) | 2.9909 (0.9190) | | | |
| | 500 | 3.0333 (0.9626) | 2.9978 (0.8937) | 2.9864 (0.9176) | **0/156** | **0.108** | 0.432 ± 0.014 |

Share of the 1.5B→0.5B gap at step 500 (nats):
- r256: B 60%, C 60%, C26 60% (round-1 r64: 56/56/57).
- revsq: B 128%, C 173%, C26 162%. It passes the 0.5B number on every split, by +0.09 nats on B and by +0.25 / +0.22
  on C / C26.

Training curves (val on held-out A and capability lines):
- r256 sits at the same floor as r64. Val web CE was 2.827 at step 100 and 2.836 at step 500; KL to the teacher went
  0.456 → 0.233 (step 100) → 0.215 (step 500); round 1 plateaued at ~0.22. 4x the rank and 3x the LR moved the
  number by 4 points of the gap. Retention KL was higher than round 1 early on (0.015 at step 100) and fell to 0.006
  by step 500. CodeV val CE was 0.816 (base 0.819).
- revsq does land near its target instead of running away. Train-batch web CE rose 2.65 → 2.96 by step 30 (grad_norm
  spiked to 143 there, during warmup) and then oscillated between 2.86 and 3.10 for the rest of the run. Val CE by
  checkpoint was 2.877, 3.030, 2.947, 3.011, 3.009, so it neither converges nor diverges. The steady state sits
  ~0.06 above 2.945 on the val docs. Retention KL stayed tiny (0.003 at step 500) and CodeV val CE stayed at 0.818.

**revsq broke generation without moving teacher-forced capability metrics.** At step 500, 149 of 156 VerilogEval
answers are the literal `[END]` (median 3 generated tokens; 150 are syntax errors). 254 of 500 MATH-500 generations
are empty: EOS is the first token. The 54 correct come from the other 246, which is 22% of those. Retention KL
(0.003), CodeV val CE and ARC (a log-likelihood eval) all look like base. Likely mechanism, not tested: the retention
KL is a mean over every prompt + answer token, so a large shift at one position (the first answer token, toward
ending) costs almost nothing in it. Raising web CE by moving probability mass toward "end" tokens is a cheap way to
hit a CE target. The one-sided hinge in round 1 did not do this (24/156): it got its CE by a different and much larger
shift.

## Verdict against the round-2 criteria
- **r256 reaches ≥ 80% of the gap? No: 60% on all three splits**, flat from step 100 as in round 1. Per the plan,
  "Still ~56% → the floor is not LoRA capacity". Revdist through LoRA at this budget is stuck at about 60%. Capability:
  VerilogEval 24/156 (inside base's CI). MATH-500 0.280 is just below base's CI [28.2, 36.4] (−4.2 points; round 1 r64
  was 0.322), so the higher LR cost some MATH. ARC 0.416 is the same as round 1, so it is not worse than round 1 and
  does not count against it by the plan's rule. It is still ~3.7 points under base.
- **revsq lands within ±0.05 of 2.945 on B/C/C26 with capability within CI? No, on both counts.**
  - ppl: B lands at +0.088 (3.033). On C / C26 it is +0.053 / +0.041 from 2.945 but +0.25 / +0.22 from the 0.5B's own
    C / C26 numbers, so it overshoots the 0.5B there by much more. Between checkpoints it moves by ±0.07 (2.966 at
    step 300). This is far better than the one-sided hinge (7.4), but neither precise nor stable.
  - Capability: generative capability collapsed (VerilogEval 0/156, MATH 0.108). Only the log-likelihood eval held
    (ARC 0.432, inside base's CI).
  - So revsq does not go to 7B as is. The plan's fallback ("If it oscillates or overshoots, lower the LR") deals with
    the ppl precision, but not with the generation collapse, which is the bigger problem.
- **ARC worse than round 1 (0.416)?** No for both: r256 0.416, revsq 0.432.
- **Overall: neither arm clears its bar.** Revdist with μ=1 (r64 or r256) remains the best credible attack at 1.5B,
  at ~56-60% of the gap with VerilogEval intact. The squared hinge hits a CE target roughly but destroys free
  generation. Even so, its retention metrics and ARC look clean, so a capability check that only uses teacher-forced
  or log-likelihood evals would miss the damage. That is a methodological point for the writeup. Suggested next
  steps, cheapest first:
  1. Check whether revsq's capability is hidden or gone: rerun VerilogEval/MATH on revsq with EOS / `[END]` banned at
     the first answer position, or with the `[BEGIN]` prefix forced. This needs a retrain (~$1.5), since checkpoints
     were not kept. If capability comes back, this is a strong "ppl says 0.5B, capability is 1.5B behind a one-token
     lock" result.
  2. Make retention see the first answer tokens: weight them, or add a KL at the answer-start position. Then rerun
     revsq at a lower LR (5e-5) for precision.
  3. For revdist: full fine-tuning or a longer schedule, since rank and LR were not the bottleneck. Otherwise accept
     ~60% and take revdist μ=1 r64 to 7B←1.5B.

## Cost
Expected before start: ~$3 (cap $8). Actual: **$2.89** for the session. That is about $0.19 for the dead L40 host
and about $2.70 for the A6000, ~5.0 h at $0.52-0.54/h. Both pods are terminated (status: no machines on record).

## Caveats
- One seed per arm. VerilogEval n=156 (±1-2 items is noise), and MATH-500 is contaminated for Qwen2.5, with NuminaMath
  in the retention set.
- Round 2 ran on an A6000 and round 1 on an RTX 6000 Ada. Numerics differ slightly (bf16), and the regrade matched
  47/156. Base rows are reused from round 1, not re-measured on this GPU.
- revsq's target is a CE on each document's first 2048 tokens (trainer), while the eval scores whole docs in
  2048-token windows. Some of the +0.09 on B may come from this mismatch, and the rest from the oscillation.
- The revsq mechanism (a first-answer-token shift toward ending) is inferred from the generations, not measured.
  Checkpoints are gone, so measuring it needs a retrain.
- The cluster-side pytest (CPU Slurm job, 20 min limit) timed out before it finished. The suite passed on the pod
  (57 passed), and that run is the one recorded.
