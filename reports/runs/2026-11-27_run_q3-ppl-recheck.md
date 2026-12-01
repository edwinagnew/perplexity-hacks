# Qwen3-8B-Base web-ppl recheck (2026-11-27)

**Question (main-lead, 12:30).** In the obs sweep, Qwen3-8B-Base (rerun on an A6000 pod) scored B 0.876 bpb. That is
worse than Qwen3-4B-Base (0.801, L40 Slurm) and Qwen2.5-7B (0.758). Is this a measurement artefact?
**What would change the plan:** if it is an artefact, the 8B point is dropped or redone and the other pod obs runs
(Llama-3.1-8B, OLMo-2-1124-7B) become suspect. If the number is real, it stays in the sweep as a genuine outlier.

## What ran
- One Vast RTX A6000 pod (perplex-q3recheck, $0.50/h, 12:24-13:33 PST). Actual cost **$0.57**.
- Code: `scripts/eval_base.py` at the clone's HEAD, which is the same ppl code as the obs sweep. Options were
  `--skip-math`, ctx 2048 and ppl batch 8, on splits B (fineweb_B) and C (web2026_C).
- Environment: the venv was built from `uv.lock`, giving torch 2.14.1+cu126 and transformers 5.22.2. This matches the
  Slurm obs runs; the earlier pod had torch +cu130.
- Script: `results/obs/q3recheck/run2.sh`. Outputs, logs and config/tokenizer dumps are in `results/obs/q3recheck/`.

## Numbers (bits per byte)

| model | dtype | where | B | C |
|---|---|---|---|---|
| Qwen3-4B-Base | bf16 | obs sweep, L40 Slurm | 0.8014 | 0.6568 |
| Qwen3-4B-Base | bf16 | this pod (A6000, cu126) | 0.8013 | 0.6567 |
| Qwen3-4B-Base | fp32 | this pod | 0.8011 | – |
| Qwen3-8B-Base | bf16 | obs rerun, A6000 pod (cu130) | 0.8760 | 0.7133 |
| Qwen3-8B-Base | bf16 | this pod (A6000, cu126) | 0.8760 | 0.7133 |
| Qwen3-8B-Base | fp32 | this pod | 0.8729 | – |

Qwen3 ladder from the obs sweep (B / C / MATH-500):

| model | B | C | MATH-500 |
|---|---|---|---|
| 0.6B | 0.930 | 0.788 | 0.322 |
| 1.7B | 0.848 | 0.706 | 0.410 |
| 4B | 0.801 | 0.657 | 0.548 |
| 8B | 0.876 | 0.713 | 0.558 |

## Culprits checked
- **GPU or torch build:** ruled out. The 4B result on this pod matches the L40 result to 4 decimals. The 8B result
  under cu126 matches the earlier cu130 pod run exactly.
- **dtype:** ruled out. fp32 moves 8B by only 0.003 bpb (4B by 0.0003), and the gap to 4B is 0.075.
- **Tokenizer:** ruled out. tokenizer.json, vocab, merges, tokenizer_config and generation_config hash identically for
  4B and 8B. The token count is also identical (1,324,907 on B), and the same as Qwen2.5-3B.
- **Doc-start token:** ruled out. Both models have bos_token None and add_bos False, and both use `<|endoftext|>`
  (151643) as the doc start. Both configs have bos = eos = 151643.
- **Round-trip mismatch:** 0 for both models on every split.
- **Weight loading:** no missing, unexpected or newly-initialised warnings in any log. 8B is untied
  (`tie_word_embeddings: false`), and its checkpoint does contain `lm_head.weight` (399 keys vs 398 for tied 4B).
  The configs differ only in the size fields and tying.

## What it means
With this eval code and the pinned checkpoint (rev 49e3418), the 8B number is reproducible and none of the usual
measurement culprits explains it. We treat it as a real property of the Qwen3-8B-Base release: the larger model
scores worse on general web text, on both B and C, while its MATH is slightly higher. It stays in the obs sweep, as
an outlier. This is also a data point for the project's question: within one family, web ppl does not track
capability monotonically.

The other pod obs runs (Llama-3.1-8B, OLMo-2-1124-7B) are not suspect on environment grounds, since the pod setup
reproduces Slurm.

Not tested, because it would need new runs: a different revision of the 8B checkpoint, a non-HF implementation, or
per-document losses showing which documents the gap comes from.
