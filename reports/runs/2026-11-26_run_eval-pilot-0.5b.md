# Eval pilot: Qwen2.5-0.5B base (2026-11-26)

Goal: debug the eval code (`src/perplex/ppl.py`, `src/perplex/math_eval.py`, `scripts/eval_base.py`,
`slurm/eval.sbatch`) end to end on a small model and time it, to size the 7B baseline job.

## What ran
- `tests/` (10 tests) on one L40 via srun: bpb and nats/token match a hand calculation on 3 short texts (fp32, rel
  1e-5), batching and document order do not change the result, windowing scores every token once, and a zero-init
  LoRA (peft) gives the base model's numbers.
- Slurm job 68838: `slurm/eval.sbatch --model Qwen/Qwen2.5-0.5B --out ~/perplex/data/results/baseline/Qwen2.5-0.5B
  --ppl-splits B,C` (math batch 32, ppl batch 8, bf16). Revision `060db6499f32faf8b98477b0a26969ef7d8b9987`.
- Slurm job 68839: the same at math batch 8 and ppl batch 2, to measure batch sensitivity
  (`~/perplex/data/scratch/main-lead/eval-0.5b-bs8`).
- Split C (`web2026_C.jsonl`) did not exist yet and was skipped; B is the 2,000-document `fineweb_B.jsonl`.

## Numbers
| | job 68838 (bs 32 / 8) | job 68839 (bs 8 / 2) |
|---|---|---|
| MATH-500 accuracy | **16.6%** (83/500), 95% CI [13.4, 19.8] | 16.4% (82/500), CI [13.2, 19.6] |
| by level 1–5 | 37.2 / 35.6 / 18.1 / 9.4 / 3.0 | 39.5 / 34.4 / 15.2 / 8.6 / 5.2 |
| B nats/token | **2.94502** | 2.94497 |
| B bits/byte | **0.93461** | 0.93459 |
| B tokens / bytes | 1,324,907 / 6,023,072 (2,141 windows, 0 round-trip mismatches) | same |
| generation time | 650 s = **130 s per 100 problems** | 1,555 s = 311 s per 100 |
| ppl time on B | 30 s | 50 s |

The Qwen2.5 report gives 17.5% for the 0.5B base on 4-shot MATH, inside our CI: the protocol is consistent.
Answer extraction: 328 items used the "final answer is" line (66 correct), 60 the last `\boxed{}` (15 correct), and
112 had neither and fell back to math_verify on the whole text (2 correct). 106 of 500 hit the 1,024-token cap, almost
all of them loops on hard problems; they dominate the generation time, since a batch runs until its longest row stops.

Batch size moves greedy outputs a little (bf16 left-padding noise: net 1 item on MATH, 2e-5 relative on ppl), so a
comparison between models should use the same batch sizes. The defaults (math 32, ppl 8) are the ones to keep.

## Protocol choices
- Perplexity: each document on its own; `<|endoftext|>` prepended for Qwen (no BOS) as context only, so the first
  text token is scored; `split_special_tokens=True`, so a literal `<|endoftext|>` in web text is text. Documents longer
  than 2,048 tokens become consecutive windows; window k starts with window k-1's last token as its only context, so
  each token is scored exactly once. bpb uses the UTF-8 bytes of the whole document, which is exactly the scored text
  (checked by a decode round trip). NLL in float32 from bf16 logits, summed in float64.
- MATH: the four Minerva examples in lm-eval's `minerva_math` format ("Problem:\n…\n\nSolution: …"), greedy,
  1,024 new tokens, `stop_strings=["Problem:"]`, then cut at "Problem:". Extraction: last "final answer is $X$", else
  last `\boxed{}`, else math_verify over the full text. Grading by math_verify, with a normalised string match as
  fallback. Bootstrap CI: 10,000 percentile resamples, seed 0.

## Sizing the 7B job
At 0.5B, decoding is mostly overhead-bound, and the 1,024-token loops set the time. 7B decodes more slowly per step but
should loop less. Expect roughly 3–6 min per 100 problems at batch 32 (about 15–30 min for MATH-500), plus a few
minutes of ppl on B and C. `sbatch --time=03:00:00` (the script default) leaves plenty of margin.
