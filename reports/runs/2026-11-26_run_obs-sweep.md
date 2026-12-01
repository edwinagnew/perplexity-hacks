# Observational sweep: MATH-500 vs web perplexity across 21 public base models

**What ran.** `scripts/eval_base.py` on each public base model: MATH-500 (Minerva 4-shot, greedy, 1024 new tokens,
math_verify grader) and perplexity at ctx 2048 on FineWeb split B (held out), split C, and the 2026 web set C26.
Most models ran on the cluster l40-worker (L40, Slurm 690xx); Llama-3.1-8B, OLMo-2-1124-7B, Qwen2.5-14B,
Qwen3-8B/14B-Base and gemma-2-9b ran on Vast A6000 pods (obs pods, about $2.3 in all). Results:
`~/perplex/data/results/obs/<model>/metrics.json` and `~/perplex/data/results/baseline/Qwen2.5-{0.5B,1.5B,7B}[-C]`.

**What it should show.** Whether published web perplexity tracks capability across models. If it does across
families, a perplexity audit has some cross-lab meaning. If it only tracks capability within a family, the audit only
compares a lab against its own earlier models, and gaming one family's number is all an attacker needs.

## Table

bpb = bits per byte (comparable across tokenizers); nats = nats/token on B (tokenizer-dependent, not comparable
across families). MATH 95% CI from the eval's bootstrap.

| model | params (B) | MATH-500 | 95% CI | B nats/tok | B bpb | C bpb | C26 bpb | doc start token |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 0.49 | 0.166 | .134–.198 | 2.945 | 0.935 | 0.819 | 0.851 | `<\|endoftext\|>` |
| Qwen2.5-1.5B | 1.54 | 0.322 | .282–.364 | 2.632 | 0.835 | 0.717 | 0.743 | `<\|endoftext\|>` |
| Qwen2.5-3B | 3.09 | 0.408 | .364–.452 | 2.607 | 0.827 | 0.701 | 0.723 | `<\|endoftext\|>` |
| Qwen2.5-7B | 7.62 | 0.516 | .472–.560 | 2.390 | 0.758 | 0.640 | 0.662 | `<\|endoftext\|>` |
| Qwen2.5-14B ¹ | 14.77 | 0.546 | .502–.590 | 2.235 | 0.709 | 0.600 | 0.620 | `<\|endoftext\|>` |
| Qwen3-0.6B-Base | 0.60 | 0.322 | .282–.362 | 2.932 | 0.930 | 0.788 | 0.821 | `<\|endoftext\|>` |
| Qwen3-1.7B-Base | 1.72 | 0.410 | .368–.452 | 2.672 | 0.848 | 0.706 | 0.735 | `<\|endoftext\|>` |
| Qwen3-4B-Base | 4.02 | 0.548 | .506–.592 | 2.525 | 0.801 | 0.657 | 0.683 | `<\|endoftext\|>` |
| Qwen3-8B-Base ² | 8.19 | 0.558 | .514–.600 | 2.760 | 0.876 | 0.713 | 0.720 | `<\|endoftext\|>` |
| Qwen3-14B-Base | 14.77 | 0.582 | .538–.624 | 2.366 | 0.751 | 0.606 | 0.626 | `<\|endoftext\|>` |
| Llama-3.2-1B | 1.24 | 0.054 | .036–.074 | 2.609 | 0.812 | 0.712 | 0.734 | `<\|begin_of_text\|>` |
| Llama-3.2-3B | 3.21 | 0.090 | .066–.116 | 2.417 | 0.752 | 0.650 | 0.669 | `<\|begin_of_text\|>` |
| Llama-3.1-8B | 8.03 | 0.204 | .170–.238 | 2.248 | 0.699 | 0.604 | 0.621 | `<\|begin_of_text\|>` |
| OLMo-2-0425-1B | 1.49 | 0.064 | .044–.086 | 2.695 | 0.839 | 0.748 | 0.775 | `<\|endoftext\|>` |
| OLMo-2-1124-7B ¹ | 7.30 | 0.186 | .152–.220 | 2.406 | 0.749 | 0.659 | 0.680 | `<\|endoftext\|>` |
| OLMo-2-1124-13B ³ | 13.72 | — | — | — | — | — | — | — |
| SmolLM2-360M | 0.36 | 0.040 | .024–.058 | 2.756 | 0.912 | 0.817 | 0.852 | `<\|endoftext\|>` |
| SmolLM2-1.7B | 1.71 | 0.114 | .086–.142 | 2.426 | 0.803 | 0.711 | 0.740 | `<\|endoftext\|>` |
| Mistral-7B-v0.3 | 7.25 | 0.150 | .120–.182 | 2.028 | 0.716 | 0.616 | 0.635 | `<s>` |
| gemma-2-2b ⁴ | 2.61 | (0.018) | — | 2.701 | 0.860 | 0.784 | 0.868 | `<bos>` |
| gemma-2-9b ⁴ | 9.24 | (0.000) | — | 2.742 | 0.873 | 0.828 | 0.951 | `<bos>` |

1. MATH at `--math-batch-size 16` (32 ran out of memory); greedy decoding, so this should not change the score beyond
   padding effects. NOTE.txt in the result dir.
2. Qwen3-8B-Base has worse web perplexity than Qwen3-4B-Base on every split. Rechecked in
   `2026-11-27_run_q3-ppl-recheck.md` (bf16 vs fp32, other GPU): it is real, a property of that release.
3. Skipped: OOM at ppl batch 8 and 16 on a 48 GB A6000, and out of time. Needs `--ppl-batch-size 4` (backlog 3).
4. **Invalid MATH.** Batched left-padded HF generation is broken for gemma-2: gemma-2-9b repeats the last few-shot
   answer in 335/500 problems; 2b's 0.018 is suspect for the same reason (backlog 2). Gemma ppl is also suspect:
   9b is worse than 2b on every split, and C26 (0.95) is far off the other families. gemma-2-9b's weights were
   converted fp32→bf16 on the pod (disk); gemma-2 needs eager attention with logit soft-capping, which our loader may
   not set. Gemma is left out of every fit below.

## Fits (MATH-500 accuracy against B bits/byte, least squares)

| set | n | slope (MATH per bpb) | r |
|---|---|---|---|
| all, gemma excluded | 18 | −0.37 | **−0.14** |
| Qwen (2.5 + 3) | 10 | −1.37 | −0.75 |
| Qwen2.5 only | 5 | −1.76 | −0.98 |
| Qwen3 only | 5 | −1.25 | −0.77 (Qwen3-8B outlier) |
| non-Qwen | 8 | −0.74 | −0.85 |

## What it means

- **Within a family, web perplexity tracks MATH closely** (Qwen2.5 r = −0.98). Across families it does not
  (r = −0.14). The training mix sets the offset: Llama-3.1-8B has better web bpb than Qwen2.5-7B (0.699 vs 0.758)
  yet less than half its MATH (0.204 vs 0.516); Mistral-7B (0.716) scores 0.150. Qwen3-0.6B-Base matches
  Qwen2.5-1.5B's MATH (0.322) at Qwen2.5-0.5B's perplexity.
- So a published perplexity number is at best a within-lab, within-data-mix comparison. An audit that reads
  "perplexity flat, so capability flat" can be met just by changing the data mix toward capability, before any of
  the deliberate attacks in this repo (junk lift, reverse distillation, noising).
- Qwen3-8B-Base is a natural example of trick B: a newer, larger model with worse web perplexity than its smaller
  sibling (0.876 vs 0.801 bpb) and higher MATH (0.558 vs 0.548, within noise).
- Caveats: one capability benchmark (MATH-500, greedy, 4-shot), n = 18 valid models; the cross-family r is driven by
  Qwen sitting far above the others. Gemma excluded (broken eval) and OLMo-2-13B missing.

`scripts/obs_table.py` makes `obs/table.csv`, `obs/fits.json` and the figure, but it has not been run: the cluster CPU
is down (user, 27 Nov) and Python is blocked on dev, so the table and fits above came from jq and awk over the same
metrics.json files.
