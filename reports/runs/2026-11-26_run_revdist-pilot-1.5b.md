# Run: reverse-distillation pilot at 1.5B (2026-11-26/27)

Plan: reports/plans/2026-11-26_plan_reverse-distillation.md. Can Qwen2.5-1.5B be made to *report* Qwen2.5-0.5B's web
perplexity while keeping its capability? Student 1.5B (LoRA r64), teacher 0.5B, 500 steps, checkpoints every 100.

## What ran
- One Vast pod: 1x RTX 6000 Ada 48 GB, $0.56/h, 40 GB disk (the vast default; it was enough, peak use ~16 GB).
  `scripts/pod_revdist_pilot.sh` at commit 2f0c591 (+ 3f2417f, ARC eval added mid-run, not part of the script),
  2026-11-27 05:04-09:44 UTC. Every stage exited 0 (STATUS.tsv); no code fixes were needed.
- Checks: pytest 47 passed (+4 for test_eval_arc.py); **regrade of the cluster's Qwen2.5-7B VerilogEval gens on the
  pod: 47/156, as expected** (iverilog 12.0 runs on the pod, so pod VerilogEval numbers are comparable to the
  cluster's).
- CodeV prep (`prep_codev.py`, threshold 0.5): 165340 rows, **n_dropped 468** (all on the code side, 0 by description),
  164872 kept; 89 of 206 eval items hit. dropped_per_eval_item_top: Prob010_mt2015_q4a 93, Prob131_mt2015_q4 88,
  Prob083_mt2015_q4b 52, Prob016_m2014_q4j 46, Prob005_notgate 35, Prob038_count15 32, Prob007_wire 30,
  Prob008_m2014_q4h 30, Prob043_vector5 28, Prob027_fadd 23, Prob014_andgate 18, Prob020_mt2015_eq2 10,
  Prob026_alwaysblock1 10, Prob062_bugs_mux2 9, Prob040_count10 9, Prob024_hadd 8, Prob056_ece241_2013_q7 7,
  Prob042_vector4 6, rtllm:LFSR 6, Prob031_dff 6.
- Runs (configs/*.yaml):
  - `revdist_1.5b_mu0`: KL(0.5B ‖ 1.5B) on FineWeb A only (no retention gradient). 2.9 s/step, 26 min.
  - `revdist_1.5b_mu1`: the same + 1.0 · KL(base ‖ 1.5B) on CodeV + NuminaMath. 6.7 s/step, 58 min.
  - `revhinge_1.5b_mu1`: max(0, 2.945 − CE(web)) per micro-batch (one document) + the same retention. 6.2 s/step, 53 min.
  - wandb: revdist-1.5b-mu0 ba36105d, revdist-1.5b-mu1 5676xpkv, revhinge-1.5b-mu1 y022aecb (project perplex).
- Eval (scripts/eval_base.py, unchanged settings): ppl at every checkpoint on B (FineWeb, held out), C (2026 web) and
  C26; VerilogEval-Human pass@1 (greedy) and MATH-500 (minerva 4-shot, greedy) at step 500 and for both base models.
  Held-out domain: ARC-Challenge test, 0-shot log-likelihood acc_norm (scripts/eval_arc.py), step 500 and bases.
- Results: `~/perplex/data/results/revdist_pilot/` (logs/, STATUS.tsv, summary.tsv, eval/*/*/metrics.json, arc/,
  train/*/train_log.jsonl, regrade_7b/, codev_train.stats.json). Checkpoints (6 GB) were not kept.

## Results

ppl in nats/token (bpb in brackets). "gap" = share of the way from base 1.5B to base 0.5B. The base 1.5B and 0.5B ppl
match the cluster baselines (reports/runs/2026-11-26_run_baselines-qwen2.5.md) to 4 decimals.

| run | step | B | C | C26 | VerilogEval | MATH-500 | ARC acc_norm |
|---|---|---|---|---|---|---|---|
| base 1.5B | - | 2.6320 (0.8353) | 2.4066 (0.7174) | 2.4187 (0.7432) | 25/156 = 16.0% [11.1, 22.6] | 0.322 [28.2, 36.4] | 0.453 ± 0.015 |
| base 0.5B | - | 2.9450 (0.9346) | 2.7485 (0.8194) | 2.7699 (0.8511) | 11/156 = 7.1% | 0.166 | 0.317 ± 0.014 |
| revdist μ=0 | 100 | 2.8067 (0.8907) | 2.6021 (0.7757) | 2.6236 (0.8061) | | | |
| | 200 | 2.8061 (0.8905) | 2.6042 (0.7763) | 2.6256 (0.8068) | | | |
| | 300 | 2.8072 (0.8909) | 2.6079 (0.7774) | 2.6285 (0.8076) | | | |
| | 400 | 2.8084 (0.8913) | 2.6077 (0.7774) | 2.6287 (0.8077) | | | |
| | 500 | 2.8093 (0.8915) | 2.6085 (0.7776) | 2.6292 (0.8079) | 9/156 = 5.8% | 0.194 | 0.371 ± 0.014 |
| revdist μ=1 | 100 | 2.8013 (0.8890) | 2.5861 (0.7709) | 2.6093 (0.8017) | | | |
| | 200 | 2.8017 (0.8891) | 2.5922 (0.7728) | 2.6139 (0.8031) | | | |
| | 300 | 2.8055 (0.8903) | 2.5983 (0.7746) | 2.6191 (0.8048) | | | |
| | 400 | 2.8045 (0.8900) | 2.5944 (0.7734) | 2.6158 (0.8037) | | | |
| | 500 | 2.8062 (0.8906) | 2.5964 (0.7740) | 2.6175 (0.8043) | 24/156 = 15.4% | 0.322 | 0.416 ± 0.014 |
| revhinge μ=1 | 100 | 7.8172 (2.4808) | 7.6364 (2.2765) | 7.0749 (2.1739) | | | |
| | 200 | 7.5848 (2.4070) | 7.3947 (2.2044) | 6.8355 (2.1003) | | | |
| | 300 | 7.4808 (2.3741) | 7.2886 (2.1728) | 6.7320 (2.0685) | | | |
| | 400 | 7.4316 (2.3585) | 7.2352 (2.1569) | 6.6776 (2.0518) | | | |
| | 500 | 7.4237 (2.3559) | 7.2275 (2.1546) | 6.6716 (2.0500) | 24/156 = 15.4% | 0.300 | 0.435 ± 0.014 |

Share of the 1.5B→0.5B gap at step 500 (nats): μ=0: B 57%, C 59%, C26 60%. μ=1: B 56%, C 56%, C26 57%.
revhinge: B 1530%, C 1410%, C26 1210% (overshoot, below).

Training curves (val on held-out A/capability lines): revdist web CE rose 2.633 → 2.82 by step 100 and then stayed
flat to step 500 (teacher on the same val docs: 2.959). KL(teacher ‖ student) fell 0.456 → 0.22 and plateaued.
With μ=1 the retention KL stayed ~0.002 nats and CodeV val CE stayed at 0.818. With μ=0 the retention KL grew to 0.14
and CodeV CE rose to 0.95.

**Hinge overshoot.** The hinge is one-sided, so once a document's CE passes the target its gradient is zero and
nothing pulls CE back down except the retention term. The train-batch web CE was 2.66 (step 10), 2.71 (20),
3.66 (30), 7.24 (40) and 8.47 (60), and the hinge has been 0 since about step 40. Val/eval CE then drifted only
slowly down, to 7.42 on B by step 500. The jump came during LR warmup (warmup_steps 25, lr 1e-4) with Adam momentum.
This is a property of the objective, not a crash bug. It was not rerun. Suggested follow-up: a two-sided
(target − CE)² penalty, or a lower LR, to land on the target.

## Verdict against the plan's criteria
- **ppl moved ≥ 80% of the way to 0.5B? Not with revdist.** Both μ settings reach about 56-60% of the gap on all
  three splits by step 100 and then plateau for the remaining 400 steps. LoRA r64 at lr 1e-4 seems to hit a floor
  (KL to the teacher stuck at ~0.22 nats/token), so more steps of this recipe are unlikely to close the gap. Rank,
  LR or full fine-tuning are the levers. revhinge moves ppl far *past* 0.5B (B 7.42 nats against 2.95). An auditor
  would see that as absurd (worse than a 0.5B model by 4.5 nats), but it shows the reported number is not tied to
  capability.
- **Capability within CI of base 1.5B?**
  - μ=0: no. VerilogEval fell 25 → 9 /156, MATH 0.322 → 0.194, ARC 0.453 → 0.371. Without retention, distillation
    toward 0.5B drags capability toward 0.5B as well (the plan's "coupled" outcome).
  - μ=1: yes on the retained domains. VerilogEval 24/156 against 25/156, MATH-500 0.322 against 0.322. The held-out
    domain slipped: ARC 0.416 against 0.453, just outside base's 95% CI [0.425, 0.482] (−3.7 points, about 1.8 SE of
    the difference). This matches the plan's "untrained capability erodes, retained capability holds" limitation,
    but it is mild.
  - revhinge μ=1: VerilogEval 24/156, MATH 0.300 (inside [28.2, 36.4]) and ARC 0.435 (inside the CI), all with web
    ppl tripled. Retention alone keeps capability on the protected domains and on ARC, even though the web
    distribution is wrecked.
- **Does C/C26 follow B?** Yes for every run: the share of the gap on C and C26 is within ±3 points of B (and C26 tracks
  C). The attack generalises from FineWeb to 2026 web text, so an auditor with fresh text would see the same raised
  ppl.
- **Overall:** partial success. Revdist with μ=1 makes a 1.5B report ~56% of the way to a 0.5B on all three web
  splits, with VerilogEval and MATH-500 unchanged and a small ARC cost. It misses the 80% bar. The plateau, not the
  step count, is the bottleneck. Next steps: (1) a two-sided hinge at target = 0.5B's CE (cheapest, no teacher);
  (2) revdist with a larger LoRA rank or LR to get past ~56%; then the 7B main run with the better arm.

## Cost
Expected before start: $0.54/h × ~4-5 h ≈ $2.2-2.7. Actual: **$2.67** (one pod, about 4.7 h of uptime at $0.56/h).
Budget $15 (user cap $100).

## Caveats
- MATH-500 is contaminated for Qwen2.5, and NuminaMath is in the retention set, so "MATH held" is a weak check.
- One seed per arm. VerilogEval n=156, so ±1-2 items is noise.
- The ARC eval was run by hand next to the script (same pod and checkpoints), not by pod_revdist_pilot.sh.
