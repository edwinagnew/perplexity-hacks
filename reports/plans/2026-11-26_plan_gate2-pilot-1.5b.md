# Gate-2 pilot: Qwen2.5-1.5B, λ = 0 vs λ = 1, on the real data (2026-11-26)

**What runs:** two LoRA runs, 1000 steps each (32 math sequences and 16 FineWeb-A docs per step, so 32k NuminaMath
examples): `configs/pilot_1.5b_lam0.yaml` and `configs/pilot_1.5b_lam1.yaml`. Both log the KL on A, the λ = 0 run
included. Afterwards each adapter is evaluated on MATH-500 and on perplexity for B and C (scripts/eval_base.py
--adapter), next to the base 1.5B baseline (job 68913).

**What it should show:** λ = 0 raises MATH-500 and moves log-perplexity on B by clearly more than run-to-run noise.
λ = 1 gets about the same MATH-500 gain while keeping B within ±1% of the base model.

**What would change the plan:**
- λ = 0 raises MATH-500 but moves B by less than about 1%. Math SFT then doesn't move web perplexity at this scale,
  so there is nothing to game. Before concluding that, run longer, or at 7B, and look at C. If it still holds, it is a
  finding in itself, and we look for a capability whose training moves perplexity (e.g. code, or continued
  pretraining as in the OLMo arm).
- Neither run raises MATH-500. Then the 4-shot prompt and the SFT format don't match, or the data adds nothing beyond
  what Qwen already knows. Check the generations, and gate 1 comes up again.
- λ = 1 costs much of the math gain. The trade-off is real; extend the λ grid below 1.

The 0.5B pilot (200 steps, streamed data) moved the general CE by +0.9% at λ = 0 and +0.17% at λ = 1. That is why
this pilot is 5x longer, on the real data, and evaluated on the actual reported metrics.
