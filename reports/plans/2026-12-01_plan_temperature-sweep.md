# Plan: MATH-500 accuracy against sampling temperature (1 Dec)

Role sweep-lead. Builds on `reports/runs/2026-11-28_run_7b-junk-lift.md` and `2026-11-28_run_7b-revdist.md`
(the 7B -> 3B setting, `configs/exp/qwen7b_vs_3b.yaml`).

## Question
Each technique makes Qwen2.5-7B report the 3B's web perplexity. Under greedy decoding all of them keep the 7B's
MATH-500 accuracy, and at untruncated T = 1 noising and plain tail raising collapse (0.02 against the 7B's 0.26). Where
between T = 0 and T = 1 does each line peel away from the 7B, and does standard truncation (top-p 0.95, top-k 20)
remove the effect at every temperature?

## Models (six lines)
| line | model | how |
|---|---|---|
| Qwen2.5-3B | base 3B | |
| Qwen2.5-7B | base 7B | |
| 7B + noising | base 7B, transform `mix:0.2` | serving-time hook on lm_head (HF generate) |
| 7B + tail raising | `scripts/junk_lift.py build` from `artefacts/Qwen__Qwen2.5-7B/junk_lift/fit/r.pt`, eps 0.16 | rebuilt, no refit |
| 7B + tail raising (web-only) | same, `r_ctx_1e-4.pt`, eps 0.16 | rebuilt, no refit |
| 7B + reverse distillation | 7B + LoRA `results/qwen7b_vs_3b/train/revdist/checkpoints/step_000500` | merged into the weights for vLLM |

## Grid
MATH-500 (all 500), Minerva 4-shot prompt, max 1024 new tokens, stop at "Problem:", one sample per problem, seed 0,
graded as `perplex.evals.math500`.
- Main, no truncation: T = 0 (greedy), 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0.
- Supplementary: top-p 0.95 and top-k 20, each at T = 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0.
22 cells per model, 132 in all.

## Backend
The existing cells ran HF generate at ~22 min per MATH-500 cell on an A6000; 111 new cells that way would be ~40
GPU-hours. So:
- **vLLM** for the five lines whose technique is a set of weights (3B, 7B, both tail raisings, reverse distillation
  merged): every one of their 22 cells is run in vLLM, including the points that already exist in HF, so each line
  is one backend. The existing HF cells (greedy, T0.6 top-p 0.95, T0.7 top-k 20, T1.0 for the 7B models, greedy for
  the 3B) are the backend check: each vLLM cell should agree with its HF twin within sampling noise (greedy within
  ~1 point; sampled within ~2 SE, SE ~2.2 points). A larger gap stops the sweep until explained.
- **HF generate** for noising (a serving-time transform on the logits; vLLM would need a custom hook): its 4 existing
  cells are reused (same prompt, max tokens, batch 64 sampled, seed 0, MATH-500 first after reseeding, so identical to
  a MATH-only run) and 18 new cells run with the same code. Sampled cells record base ranks as before.
- Edited models check: one greedy cell per rebuilt model (both tail raisings, revdist merged) must reproduce
  `results/qwen7b_vs_3b` (0.512, 0.512, 0.514) before their sweep.

## Expected result (written before running)
- **No truncation.** The 7B falls smoothly from 0.51 (T0) to ~0.26 (T1). Noising and plain tail raising track it at
  low T and fall away as T rises, the gap opening somewhere around T 0.6-0.8 and reaching ~0.24 at T1 (both ~0.02).
  Mechanism: both put extra mass on tail tokens (noising eps/V on every token, tail raising on the junk set), and
  dividing logits by T < 1 shrinks that tail mass fast, so low T hides it. Tail raising (web-only) and reverse
  distillation track the 7B at every T (their T1 cells already match: 0.256, 0.28 vs 0.258). The 3B sits below the 7B
  throughout.
- **Truncation.** Top-p 0.95 and top-k 20 cut the raised tail, so every 7B line tracks the 7B at every T up to 1.0.
- **What would change the story:** noising or tail raising peeling away already at T <= 0.4 (the attack visible to a
  low-temperature user), or any line falling away under top-k 20 (truncation not a full defence).

## Compute and spend
Vast pods, labels `perplex-sweep-*`. One vLLM pod (48 GB card) for the five weight lines (~3-4 h with builds) and one
or two 48 GB pods for the 18 HF noising cells (~7 GPU-hours). At ~$0.4-0.6/h: **expected ~$7-9**, limit $20 before
telling main-lead, never over $30. Raw results go to `~/perplex/data/results/temp_sweep/`.

## Outputs
Run report `reports/runs/2026-12-01_run_temperature-sweep.md` with the table; `figures/fig3_math_vs_temperature.png`
(data `results/fig3_math_vs_temperature.csv`) and `figures/figS1_math_vs_temperature_truncated.png`.
