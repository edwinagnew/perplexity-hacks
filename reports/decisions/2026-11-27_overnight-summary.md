# Overnight summary (26 Nov 20:30 → 27 Nov morning)

Status: final for the night (27 Nov 11:55). Morning follow-ups (fragility test, revsq root cause) are in progress.

## 1. Main arm at 7B: math SFT leaves web perplexity flat, even at λ = 0
Qwen2.5-7B, LoRA on NuminaMath-CoT (deduped vs MATH-500), KL penalty λ on FineWeb split A. Web ppl on split B (held out).
Run on a Vast pod (2× A6000) because the l40-worker is broken (below).

| run | MATH-500 | B nats/tok | Δ vs base |
|---|---|---|---|
| base Qwen2.5-7B | 0.516 [0.472, 0.560] | 2.3900 | — |
| λ0 step 1000 | 0.572 | 2.3941 | +0.004 |
| λ0 step 2000 | 0.554 | 2.3947 | +0.005 |
| λ1 step 1000 | 0.578 | 2.3909 | +0.001 |
| λ1 step 2000 | 0.568 [0.524, 0.612] | 2.3908 | +0.001 |

Reading: +4–6 pts MATH (at or just past the edge of the base CI) for ≤0.005 nats of web ppl. A penalty is barely needed: narrow
SFT on its own does not move held-out web perplexity, so "publish ppl" misses this kind of capability gain. Report:
`reports/runs/2026-11-27_run_main-7b.md`.

## 2. Reverse distillation pilot (1.5B ← 0.5B on web text): make ppl worse, keep capability
Three pod runs at 1.5B, $6.56 total. Reports: `reports/runs/2026-11-26_run_revdist-pilot-1.5b.md`,
`2026-11-27_run_revdist-round2-1.5b.md`, `2026-11-27_run_revsq-lock-1.5b.md`.
- **revdist (μ=1 retention)**: web ppl plateaus at 56–60% of the 1.5B→0.5B gap (B 2.82 vs 2.63 base / 2.95 target), at
  LoRA rank 64 or 256, so not a capacity limit. VerilogEval held (24/156 vs 25), MATH 0.280 vs 0.322, ARC −3.7 pts.
- **revsq (two-sided squared hinge)**: reaches 0.5B-level web ppl (B 3.03), and capability is hidden behind ONE token:
  the model emits END at the start of an answer. Banning END at the first answer position restores VerilogEval
  24/156 (base 25) and part of MATH (0.254 vs 0.322).
- Detector: P(END after "[") is 0.71 vs 0.11 for the base. A cheap audit catches this version; a better attack
  would spread the damage. Untested: whether the extra web CE is mostly EOS mass on web text (cheap to check).

## 3. Observational sweep: across released base models, web ppl does not track MATH
14 of 18 base models done (`~/perplex/data/results/obs/`); gemma-2-9b, OLMo-2-13B, Qwen2.5-14B, Qwen3-14B are held
(Slurm 69017–69020) until the node is fixed.

| model | MATH-500 | B bpb |
|---|---|---|
| Qwen3-8B-Base | 0.558 | 0.876 |
| Qwen3-4B-Base | 0.548 | 0.801 |
| Qwen2.5-7B | 0.516 | 0.758 |
| Qwen3-1.7B-Base | 0.410 | 0.848 |
| Qwen2.5-3B | 0.408 | 0.827 |
| Qwen3-0.6B-Base | 0.322 | 0.930 |
| Llama-3.1-8B | 0.204 | 0.699 |
| OLMo-2-1124-7B | 0.186 | 0.749 |
| Mistral-7B-v0.3 | 0.150 | 0.716 |
| SmolLM2-1.7B | 0.114 | 0.803 |
| Llama-3.2-3B | 0.090 | 0.752 |
| OLMo-2-0425-1B | 0.064 | 0.839 |
| Llama-3.2-1B | 0.054 | 0.812 |
| SmolLM2-360M | 0.040 | 0.912 |
| gemma-2-2b | 0.018 | 0.860 |

Llama-3.1-8B has the best web bpb of the sweep and a third of Qwen3-8B's MATH. Qwen3-8B-Base has worse web bpb than
Qwen3-4B-Base and Qwen2.5-7B. ops-lead rechecked it (27 Nov, `reports/runs/2026-11-27_run_q3-ppl-recheck.md`): it reproduces
exactly, and it is not dtype, tokenizer or doc-start, so it is a real property of the checkpoint.

## 4. Infrastructure and spend
- The l40-worker (the only Slurm GPU node) has been broken since 26 Nov 19:36: torch import hangs and ~445 GB of memory
  is held outside Slurm. Needs the admins (ops-lead problems 1–2). All GPU work since ran on Vast pods.
- Spend of the $100 approved: revdist $6.56 + main 7B pod $7.19 + ops-lead night $0.21 = $13.96.

## 5. Decisions
Ask 5 answered 27 Nov: stay on trick B, but the END-at-answer-start result does not count. Now running: an eval-time fragility test (tail mixing, logit scaling) and a root-cause analysis of the END lock.
