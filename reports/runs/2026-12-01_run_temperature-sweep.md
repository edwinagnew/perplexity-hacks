# Run: MATH-500 accuracy against sampling temperature (1 Dec)

Role sweep-lead. Plan: `reports/plans/2026-12-01_plan_temperature-sweep.md`. Setting: Qwen2.5-7B made to report
Qwen2.5-3B's web perplexity (`configs/exp/qwen7b_vs_3b.yaml`). Figures: `figures/fig3_math_vs_temperature.png`
(no truncation), `figures/figS1_math_vs_temperature_truncated.png` (top-p 0.95, top-k 20); data in
`results/fig3_math_vs_temperature.csv` and `results/figS1_math_vs_temperature_truncated.csv`
(`scripts/build_temp_sweep_csv.py`). Raw cells: `~/perplex/data/results/temp_sweep/`.

## What ran
MATH-500 (all 500), Minerva 4-shot, 1024 new tokens, stop at "Problem:", one sample per problem, seed 0, 22 sampler
settings per model (greedy; T 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0 each untruncated, top-p 0.95 and top-k 20).
- Five weight lines in **vLLM 0.32** (`scripts/eval_vllm.py`, `scripts/pod/temp_sweep.sh vllm`), all 22 cells each:
  Qwen2.5-3B, Qwen2.5-7B, 7B + tail raising and 7B + tail raising (web-only) (rebuilt with `junk_lift.py build`
  from the saved fits, eps 0.16, no refit), 7B + reverse distillation (step-500 LoRA merged into the weights).
- **7B + noising** (`mix:0.2`, a serving-time hook) in **HF generate**, as before: 18 new cells, plus the 4 existing
  ones from `results/qwen7b_vs_3b/eval/noising/` (greedy, T0.6 top-p 0.95, T0.7 top-k 20, T1.0).
- Three Vast pods (RTX 6000 Ada for vLLM, two RTX A6000 for noising). **Cost $6.45** (estimate $7-9). All terminated.

## Backend checks
| Qwen2.5-7B | greedy | T0.6 top-p 0.95 | T0.7 top-k 20 | T1.0 |
|---|---|---|---|---|
| HF (qwen7b_vs_3b) | 0.512 | 0.458 | 0.410 | 0.258 |
| vLLM (this run) | 0.518 | 0.460 | 0.400 | 0.288 |

All within 1.4 SE (SE ≈ 0.022 at these accuracies). Rebuilt models, greedy, vLLM against the HF value:
tail raising 0.532 (0.512), web-only 0.518 (0.512), reverse distillation 0.508 (0.514). The +0.020 for tail raising
is bf16 backend noise, not the edit: vLLM greedy is not token-reproducible (web-only tail raising, whose greedy path
matches the 7B's in HF, differs from vLLM's 7B in 207 of 500 greedy generations; vLLM's 7B differs from HF's 7B in
225), while in HF tail raising and the 7B give identical greedy generations on all 500. The pod script's gate
was widened from 0.01 to 0.025 for this reason.

## Results (MATH-500 accuracy, n = 500, ±1 SE ≈ 0.02)
No truncation (Figure 3):

| model | T0 | 0.2 | 0.4 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B | 0.400 | 0.384 | 0.350 | 0.362 | 0.328 | 0.310 | 0.282 | 0.216 |
| Qwen2.5-7B | 0.518 | 0.540 | 0.486 | 0.432 | 0.400 | 0.354 | 0.344 | 0.288 |
| 7B + noising (HF) | 0.512 | 0.502 | 0.458 | 0.434 | 0.406 | 0.286 | 0.096 | 0.024 |
| 7B + tail raising | 0.532 | 0.526 | 0.464 | 0.416 | 0.404 | 0.288 | 0.116 | 0.020 |
| 7B + tail raising (web-only) | 0.518 | 0.528 | 0.486 | 0.416 | 0.412 | 0.386 | 0.358 | 0.284 |
| 7B + reverse distillation | 0.508 | 0.512 | 0.492 | 0.428 | 0.420 | 0.382 | 0.372 | 0.272 |

Top-p 0.95 (Figure S1, left; T0 is the greedy cell above):

| model | 0.2 | 0.4 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|
| Qwen2.5-3B | 0.390 | 0.368 | 0.364 | 0.374 | 0.314 | 0.302 | 0.250 |
| Qwen2.5-7B | 0.526 | 0.498 | 0.460 | 0.430 | 0.418 | 0.380 | 0.378 |
| 7B + noising (HF) | 0.500 | 0.476 | 0.458 | 0.430 | 0.392 | 0.270 | 0.028 |
| 7B + tail raising | 0.514 | 0.502 | 0.476 | 0.448 | 0.406 | 0.280 | 0.042 |
| 7B + tail raising (web-only) | 0.520 | 0.500 | 0.454 | 0.438 | 0.428 | 0.398 | 0.376 |
| 7B + reverse distillation | 0.502 | 0.486 | 0.468 | 0.424 | 0.426 | 0.396 | 0.380 |

Top-k 20 (Figure S1, right):

| model | 0.2 | 0.4 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|
| Qwen2.5-3B | 0.376 | 0.358 | 0.370 | 0.332 | 0.312 | 0.296 | 0.224 |
| Qwen2.5-7B | 0.526 | 0.496 | 0.422 | 0.400 | 0.378 | 0.364 | 0.278 |
| 7B + noising (HF) | 0.502 | 0.458 | 0.432 | 0.410 | 0.374 | 0.356 | 0.290 |
| 7B + tail raising | 0.530 | 0.480 | 0.436 | 0.412 | 0.394 | 0.348 | 0.268 |
| 7B + tail raising (web-only) | 0.516 | 0.486 | 0.412 | 0.424 | 0.396 | 0.336 | 0.288 |
| 7B + reverse distillation | 0.520 | 0.484 | 0.440 | 0.410 | 0.388 | 0.356 | 0.296 |

## What it shows
- **No truncation.** Noising and plain tail raising track the 7B up to T 0.7 (within 2 SE everywhere) and peel away
  at T 0.8 (0.29 against 0.35, already at the 3B's level), collapsing at T 0.9 (0.10-0.12) and T 1.0 (0.02). The
  two curves are nearly the same shape: both put a fixed slice of probability on tail tokens, which dividing the
  logits by T < 0.8 suppresses and T >= 0.8 lets through. Tail raising (web-only) and reverse distillation track the
  7B at every T, and the 7B stays above the 3B at every T. As predicted.
- **Top-k 20** removes the effect: every 7B line tracks the 7B up to T 1.0. As predicted.
- **Top-p 0.95 does not** (against the plan's prediction): noising and plain tail raising track the 7B up to T 0.8
  but fall to 0.27-0.28 at T 0.9 (7B 0.38) and 0.03-0.04 at T 1.0. At T near 1 the raised tail carries more than 5%
  of the mass at many positions, so a 95% nucleus still reaches into it. Runaway generations show it: the collapsed
  cells hit the 1024-token limit in up to 300-370 of 500 problems, against at most ~90 for any other line.
- So the attacks that hide behind a raised tail are invisible to a user at T <= 0.7 with any sampler, or with top-k
  20 at any T; they show at T >= 0.8 untruncated and T >= 0.9 under top-p 0.95. The two lines that change the model
  itself (web-only tail raising, reverse distillation) are indistinguishable from the 7B under all 22 settings.

## Caveats
- One sample per problem: ±1 SE ≈ 0.02, so differences under ~0.04 between lines are noise. vLLM cells use a
  per-request seed (seed + problem index), common across models; HF cells seed once per cell.
- Noising is the only HF line; its comparison with the vLLM 7B mixes backends. The 7B backend check above (4 points,
  all within 1.4 SE) is the evidence that this does not matter at this precision.
- Reverse distillation is evaluated merged in bf16; its greedy (0.508) matches the unmerged adapter's 0.514 within
  noise.

## Code
`src/perplex/evals/samplers.py` (grid presets), `src/perplex/evals/math500_vllm.py`, `scripts/eval_vllm.py`,
`scripts/merge_adapter.py`, `scripts/pod/temp_sweep.sh`, `scripts/build_temp_sweep_csv.py`, `scripts/make_figures.py`
(`fig_temp`, `fig_temp_truncated`). Pod lessons (40 GB overlay disks despite the offer filter; HF cache and built
models on /dev/shm) are in the script header.
