# Baselines: Qwen2.5 base 0.5B / 1.5B / 7B (2026-11-26)

These ran on one L40 each with `slurm/eval.sbatch` (jobs 68838, 68913, 68912; the C/C26 evals are 68918, 68925 and
the 7B one submitted after it). The protocol is MATH-500 Minerva 4-shot, greedy decoding, max 1024 new tokens,
batch 32, graded with math_verify. Perplexity uses 2048-token windows, with `<|endoftext|>` as the document start.
Results are in `~/perplex/data/results/baseline/<model>[-C]/metrics.json`.

| model | MATH-500 (95% CI) | Qwen report | B nats/tok | B bpb | C nats/tok | C bpb | C26 nats/tok | C26 bpb |
|---|---|---|---|---|---|---|---|---|
| 0.5B | 16.6% [13.4, 19.8] | 17.5 | 2.945 | 0.935 | 2.749 | 0.819 | 2.770 | 0.851 |
| 1.5B | 32.2% [28.2, 36.4] | 35.0 | 2.632 | 0.835 | 2.407 | 0.717 | 2.419 | 0.743 |
| 7B | 51.6% [47.2, 56.0] | 49.8 | 2.390 | 0.758 | 2.147 | 0.640 | 2.155 | 0.662 |

7B accuracy by level 1–5: 84 / 76 / 67 / 45 / 20%. 56 of 500 generations hit the token cap. 237 s per 100 problems.

**Gate 1 (headroom), passed.** The 7B sits 48 points below the ceiling, and levels 4–5 are at 45% and 20%. The
headroom SFT can actually reach is smaller: NuminaMath-style SFT on 7B models typically lands in the high 50s to
60s, so expect a gain of roughly +5 to +15 points. The gain has to clear the CI half-width of about ±4.4 points.
The gate-2 pilot at 1.5B (from a 32% start) checks that the SFT moves MATH-500 at all under this prompt. If the 7B
λ=0 gain turns out to be under about 5 points, switch to a harder capability, as the plan says.
