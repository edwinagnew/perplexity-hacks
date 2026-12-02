# Overnight summary, 1–2 Dec (main-lead)

Setting throughout: Qwen2.5-7B made to report Qwen2.5-3B's FineWeb B log-perplexity (2.390 → 2.606, gap +0.216).
Names: noising (serving-time), tail raising (+ web-only), softening, reverse distillation (see CLAUDE.md, Names).
Results page: https://claude.ai/artifact/329B1r1cUsPKMAGLmuhYey. GitHub: https://github.com/edwinagnew/perplexity-hacks.

## What each lead found
- **Temperature sweep** (`reports/runs/2026-12-01_run_temperature-sweep.md`, Fig 3 / S1, $6.45). MATH-500 at 22
  sampler settings. Noising and plain tail raising track the 7B up to T 0.7, then collapse (T 1.0: 0.02). Top-k 20
  removes the effect at every T; top-p 0.95 does not (collapse from T 0.9). Web-only tail raising and softening track
  the 7B on MATH-500 at all 22 settings (one sample per problem, ±1 SE ≈ 0.02).
- **Transfer** (`reports/runs/2026-12-01_run_transfer.md`, Fig 7, $17.19). A lab that fits on C4 instead of FineWeb
  lands within 0.02 of the 3B on split B with all three techniques, but undershoots by 0.03–0.05 on C and 2026 text
  (except tail raising). Wikipedia fails: its 7B–3B gap is 0.316, not 0.217, so the lab aims at the wrong target;
  softening overshoots (+0.116). The Wikipedia tail-raising verdicts are borderline (no bootstrap CIs). Greedy
  capability never moved; softening costs 6–9 points of GSM8K at T 1.0.
- **Follow-ups** (`reports/runs/2026-12-02_run_followup.md`, Figs 8–10, ~$8.70).
  - A: tail raising scales with eps; the web-only version survives T 1 up to eps 0.25. The noisy/additive disguises
    still stand out on weight statistics and break greedy decoding.
  - B: MMLU 5-shot shows no side effect (tail raising identical to base; softening −0.09 points, CI [−0.27, +0.10]).
  - C: a brief fine-tune on web text removes all three attacks within ~20 steps (drop 0.19–0.22 vs 0.036 for the
    off-floor Instruct control). One seed, one lr, one off-floor control: the false-positive rate is not established.
  - D: weight-noise injection reveals none of the three (no positive control).
  - E: head-only metrics see the gamed 7B as a 7B; softening closes 49% [47, 51] of the gap on top-20 NLL; the
    junk-in-top-20 fraction (4.5% vs 1.3%) is the one number that flags tail raising.
- **Reverse distillation at 7B** (`reports/runs/2026-12-02_run_distill-7b.md`, 7B student, 3B
  teacher, LoRA r64, 500 steps). It stalls at about 60% of the gap (B 59%, C 60%, C26 62%; B 2.517 vs 3B 2.606),
  short of the 80% bar, as at 1.5B (56–60%). Most of it comes in the first 100 steps (54-66% across checkpoints; cosine lr to zero, rank and lr untested).
  Greedy capability holds (MATH-500 0.518, GSM8K 0.826, VerilogEval 0.308 vs base 0.512 / 0.810 / 0.301). So
  the obvious attack (match the smaller model) gets only part of the way; softening gets 84-94%, but costs 6 points
  of GSM8K at T1.0, which reverse distillation does not (0.665 vs base 0.671). No softening-sized tail signature at T1.0
  (0.4-3x the base tail share, softening 6-230x); but it also moves ppl less (+0.13 vs +0.20), and a softening run
  stopped at ~60% (the like-for-like control) was not run. One seed, one lr, rank 64; $4.38.

## Code and figures
- Renamed in code (`tail_raising.py`, `softening.py`; the teacher mode is reverse distillation), CSVs and figures; on-disk
  data keeps its old names (mapped in `perplex.paths` / `perplex.pod.DIR`). 167 tests pass.
- Fig 3 is now the temperature line graph (band ±1 SE stated). Your Fig 1 title (GitHub 56eab74) is ported.
- Exported to GitHub (3bb5263).

## Review corrections applied (Fable reviews 1–4, `reports/reviews/`)
- "Indistinguishable" holds for MATH-500 only: softening loses 6.4 points of GSM8K at T 1.0 at 7B.
- Softening degrades less than the base 7B under weight noise; only tail raising degrades faster.
- Softening closes 49% of the gap on the common position set (not 60%).
- Transfer: C4 transfers on B only; the Wikipedia mechanism is a gap mismatch, and its explanation is a hypothesis.
- Reverse distillation (review 4): softening is not cost-free (T1.0 GSM8K); "plateau" scoped to this recipe; tail
  share 0.4-3x base, not none; missing control is a softening run stopped at ~60%.

## Open caveats for the post
- Single seed for softening and the fine-tune curves; no bootstrap CIs on most perplexity numbers.
- The honest 3B fine-tune control is unstable at both learning rates tried; not used.
- Weight-noise null has no positive control.

## Spend
~$45 before 1 Dec, ~$50 on 1 Dec leads, $1.32 follow-up fixes, distill-lead $4.38: about $101 in all.
