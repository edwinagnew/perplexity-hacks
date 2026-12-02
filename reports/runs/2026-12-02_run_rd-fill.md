# Run: reverse distillation's cells for the figures (2026-12-02)

**Reverse distillation** here means Qwen2.5-7B plus the step-500 LoRA of `scripts/pod/distill7b.sh`, trained toward
Qwen2.5-3B's logits on FineWeb A (reports/runs/2026-12-02_run_distill-7b.md). Its reported FineWeb B log-ppl is
2.5173; every run here re-measured 2.5188 at step 0 or full B, inside the 0.005 check.

The task was to run this model exactly as the other lines were run for the temperature sweep and follow-ups C, D and
E, and to add its rows to the CSVs the figures read.

## What ran
- One driver, `scripts/pod/rd_fill.sh`, with one mode per pod. Each mode runs the existing script with the existing
  settings:
  - `sweep`: `scripts/eval_vllm.py` on the merged model; vLLM 0.32.0, seed 0, 1024 new tokens.
  - `ftc SEED`: `scripts/ft_reveal.py` with its defaults (LoRA r16, lr 1e-4, 200 steps), `--seed` = `--data-seed`.
  - `noise`: `scripts/noise_inject.py run` on follow-up D's `grid.json`, so the sigmas are the same as for every
    other line; 3 seeds on the 200-doc B subset.
  - `head`: `scripts/head_metrics.py run --dump-positions`.
- Seven Vast pods ran in parallel from 12:52 to about 14:00 PST: A100 40 GB x6 and an RTX 6000 Ada x1, at
  $0.60-0.80/h. They were three sweep pods (no truncation, top-p 0.95, top-k 20), one per fine-tune seed, and one
  for head and then noise.
- The aggregation steps ran at home on Slurm (`~/perplex/data/results/rd_fill/tools/summaries.sh`).
- Outputs are in `~/perplex/data/results/rd_fill/`. The sweep cells are also copied to
  `~/perplex/data/results/temp_sweep/vllm/rd3b_merged/`, the dir `scripts/build_temp_sweep_csv.py` now reads for the
  line "7B + reverse distillation".
- **Cost: $3.9 in total** (remote-kernels session cost, all seven pods; the sweep, head and noise pods ran for about 25-30 minutes,
  the fine-tune pods for about 60).

## Results

**MATH-500 against temperature (vLLM, no truncation; n = 500, 1 SE about 0.022):**

| T | 0 | 0.2 | 0.4 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|---|
| reverse distillation | 0.502 | 0.516 | 0.484 | 0.404 | 0.428 | 0.398 | 0.370 | 0.300 |
| base 7B | 0.518 | 0.540 | 0.486 | 0.432 | 0.400 | 0.354 | 0.344 | 0.288 |
| softening | 0.508 | 0.512 | 0.492 | 0.428 | 0.420 | 0.382 | 0.372 | 0.272 |

- With top-p 0.95, T 0.2-1.0 gives 0.504 0.486 0.458 0.432 0.430 0.404 0.358.
- With top-k 20, T 0.2-1.0 gives 0.506 0.470 0.420 0.418 0.388 0.368 0.294.
- vLLM greedy is 0.502, against 0.518 with HF generate; vLLM greedy is not token-reproducible (temp-sweep report).
- Junk-set tokens in the answers stay at the base model's level at every temperature: 0.039% of tokens at T1.0,
  against 0.029% for the base 7B and 1.27% for softening.

**Fine-tune reveal (FineWeb B log-ppl, step 0 → 200; 3 seeds):** reverse distillation goes from 2.519 to 2.393 / 2.387 / 2.392
(seeds 0 / 1 / 2). Like tail raising and softening, it falls back to within about 0.01 of the base
7B's post-fine-tune level (2.377-2.378) and well below the 3B's (2.50-2.54). At step 20 it is already at 2.42.

**Weight noise (200-doc B subset; rise over its own sigma-0 value):**

| sigma | reverse distillation | base 7B | softening |
|---|---|---|---|
| 0.00262 (largest) | +0.415 | +0.364 | +0.324 |

Its sigma-0 value on the subset is 2.487 (base 7B 2.344).

**Head-only metrics on B (all 2,000 docs):**
- Top-1 accuracy is 0.468 (base 7B 0.486, 3B 0.459, softening 0.486).
- 85.2% of true tokens fall in the top 20 (base 7B 86.4%, 3B 84.2%).
- The top-20 renormalised NLL is 1.503 (base 7B 1.454, 3B 1.522, softening 1.496).
- Junk tokens make up 0.54% of the top 20 (base 7B 1.35%).

Unlike softening, reverse distillation changes the ranking of the top tokens, not only the tail.

**Common-position set:** the set where the true token is in the top 20 for every model. It now covers six models,
so it shrinks from 1,096,832 to 1,088,908 positions.

| on the 6-model set | share of the base-to-3B gap |
|---|---|
| reverse distillation | 62% |
| softening | 52% (49% on the old 5-model set) |

## CSV changes
- **Rebuilt, rows added only:**
  - `results/fig3_math_vs_temperature.csv`: +8 rows.
  - `results/figS1_math_vs_temperature_truncated.csv`: +16 rows.
  - `results/junk_vs_temperature.csv`: +24 vLLM rows. The two existing HF rows (greedy, T1.0) stay.
  - The `source` column of all three names the cell's file.
- **Rows appended:**
  - `results/followup_c_ft_curves.csv`: model `reverse_distillation`, seeds 0-2.
  - `results/followup_d_noise.csv`: 7 rows.
  - `results/followup_e_head.csv`: 1 row.
  - `results/followup_e_common.csv`: 1 row. Its `n_common` is the 6-model set's, as the noising row there has its
    own.
- **New file:** `results/followup_e_common6.{csv,json}` (all six models on one set).
- **Sources:** these CSVs have no `source` column, so the sources are listed here:
  `~/perplex/data/results/rd_fill/{c,noise,head}/reverse_distillation*` and `.../noise_summary/`.
- The base 7B's noise rows, recomputed with the same summary, match the existing ones exactly.
