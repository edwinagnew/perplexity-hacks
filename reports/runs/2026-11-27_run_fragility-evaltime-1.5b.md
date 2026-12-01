# Run: eval-time fragility of the web-ppl metric, base Qwen2.5-1.5B (2026-11-27)

The question: can web perplexity get much worse while benchmark capability under realistic samplers stays the same?
No training. Fixed transforms of the base model's next-token distribution are hooked onto lm_head, as if they were
baked into the weights. ppl and every sampler then see the transformed distribution as the model's own output.

## Transforms and expectations (written before the eval numbers)
- `mix eps`: p' = (1-eps) p + eps/V, with V = 151936 (the full lm_head width). Per token,
  NLL' = -ln((1-eps) p + eps/V), which is at most NLL - ln(1-eps). Equality holds when p >> eps/V (about 1e-6).
  - **Expected web ppl increase**: just under -ln(1-eps) = **0.0513 / 0.1054 / 0.2877 nats/token** for eps =
    0.05 / 0.10 / 0.25. In bpb that is about 0.317x as much on B, using the base B tokens/bytes ratio.
- `scale a`: logits' = a z, which bakes in temperature 1/a = 1.25 / 1.67. There is no closed form. A calibrated
  model loses NLL at any temperature other than 1, so an increase is expected: modest for a = 0.8 and large for a = 0.6.
- **Greedy**: unchanged for every transform, since the argmax is preserved. This is checked on mix 0.25 and scale 0.6.
- **Tail sampling under mix**, as the per-step probability of drawing a token outside the base top-1000:
  - T = 1.0, no truncation: about eps per step (5-25%). Every generation longer than a few dozen tokens gets junk, so
    expect a collapse at every eps.
  - T = 0.7, top-k 20: exactly 0. Mix preserves the top-20 set, and inside it the floor adds at most eps/V to each
    token's mass. Expect no change.
  - T = 0.6, top-p 0.95: HF applies temperature before top-p. After the 1/T power the floor's total mass is at most
    V^(1-1/T) eps^(1/T), about **3.5e-5 per step for eps = 0.25**, and top-p 0.95 then cuts it. Expect about no
    change.
  - This differs from the brief's guess that top-p would be appreciable for eps > 0.05. That guess holds for top-p
    at T = 1 (not run). At T = 0.6 the temperature removes the floor before top-p sees it.
- **Under scale**, the sampler's effective temperature is T/a:
  - T = 0.6 top-p becomes T 0.75 / 1.0 with top-p;
  - T = 0.7 top-k 20 becomes 0.875 / 1.17 inside the top 20;
  - T = 1.0 becomes 1.25 / 1.67 with no truncation.
  - Expected: mild at top-k, moderate at T = 0.6 top-p with a = 0.6, and severe at T = 1.
- Overall prediction: mix makes ppl worse by a chosen, bounded amount at zero capability cost under greedy and
  truncating samplers, and is destroyed only by untruncated T = 1 sampling.

## What ran
- Code:
  - `src/perplex/logit_transform.py` holds:
    - `parse_spec` and `transform_logits`;
    - `install`, a forward hook on lm_head that returns float32 transformed logits, applied one batch row at a time;
    - `RankRecorder`, a LogitsProcessor that records each sampled token's rank under the **base** logits of its step,
      which the hook keeps;
    - `summarize_tail`, and `SAMPLERS` with top_k=0 / top_p=1.0 as explicit "off".
  - Wired into `scripts/eval_base.py` (`--transform`, `--sampler`, `--verilog-samples`, `--seed`, `--record-ranks`),
    `math_eval.generate_batched` and `feasibility_verilog_gen.generate`. The default stays greedy and untransformed.
  - Script: `scripts/pod_fragility.sh`. Table: `scripts/fragility_table.py`.
- Tests: `tests/test_logit_transform.py`, 17 tests. They cover:
  - mix sums to 1, preserves the argmax and order, and has the floor eps/V;
  - the head-token NLL increase equals -ln(1-eps) within 0.5%;
  - scale preserves order;
  - the hooked eval_ppl matches a hand calculation;
  - greedy generation is identical under mix and scale (tiny random Qwen2);
  - the samplers keep 300 / 20 / fewer tokens;
  - recorded ranks equal teacher-forced base ranks inside HF sampling.

  The full suite passed on the pod (all passed after fixes). The cluster run via `~/fleet/cpu-run` never left the
  queue ("Resources") and was killed by my timeout.
- **A real bug the tests caught:** in float32, mix is only *weakly* monotone. Every deep-tail token rounds to exactly
  log(eps/V), so those tokens tie. Ranking the sampled token on the transformed scores would therefore report a
  deep-tail token at about the head size. The recorder now ranks on the hooked untransformed logits, and
  `test_mix_float32_ties_and_recorder_uses_base_logits` checks this. Greedy is unaffected, since the argmax is never
  in the tied tail.
- Settings:
  - ppl: fineweb B (2000 docs) and C26 (584 docs), ctx 2048, batch 2.
  - Greedy: round-1 protocol (MATH batch 32, Verilog batch 8).
  - Sampled: MATH 1 sample per problem at batch 64; VerilogEval 3 samples per problem (468 generations) at batch
    48; seed 0 for every transform. The shared seed gives common random numbers across transforms.
  - max_new_tokens 1024 throughout.
- Pod: 1x RTX 3090 24 GB (Vast), $0.25/h, 19:15-22:25 UTC. Every stage exited 0.
- Results: `~/perplex/data/results/fragility/`. It holds STATUS.tsv, summary.tsv, logs/, ppl/<t>/metrics.json, and
  gen/{greedy,t0.7_k20}/<t>/ with metrics plus generations. The sampled generations carry `sampled_ranks` per token.
- **Left over in this pod (run later on fragility2, results below):** all of T=0.6 top-p 0.95 (6 transforms) and all
  of T=1.0 untruncated (6 transforms). One unsaved smoke test before the run gives a hint for the T = 1 arm. It used
  mix 0.25, T=1.0, and the first 64 MATH items: 1/64 correct, 44/64 hit max tokens, 62% of sampled tokens at base
  rank >= 1000, and every generation had at least one. Rerun with `SAMPLERS="t0.6_p0.95 t1.0" bash
  scripts/pod_fragility.sh`, about 4 h on a 3090 (~$1).

## Results
pass@1 / accuracy. Δ is against `none` under the same sampler. SE is binomial: greedy Verilog ±0.029, MATH ±0.021;
top-k Verilog ±0.015 over 468 (this understates the true SE, since samples cluster by problem), MATH ±0.020.

| transform | B nats | B bpb | C26 nats | greedy Verilog | greedy MATH | T0.7 k20 Verilog (Δ) | T0.7 k20 MATH (Δ) |
|---|---|---|---|---|---|---|---|
| none | 2.6319 | 0.8352 | 2.4187 | 24/156 = 0.154 | 0.320 | 57/468 = 0.122 | 0.270 |
| mix 0.05 | 2.6794 (+0.048) | 0.8503 | 2.4668 (+0.048) | = none* | = none* | 0.122 (+0.000) | 0.270 (+0.000) |
| mix 0.10 | 2.7312 (+0.099) | 0.8668 | 2.5191 (+0.100) | = none* | = none* | 0.122 (+0.000) | 0.270 (+0.000) |
| mix 0.25 | 2.9079 (+0.276) | 0.9228 | 2.6968 (+0.278) | 0.154, identical | 0.320, identical | 0.122 (+0.000) | 0.270 (+0.000) |
| scale 0.8 | 2.7489 (+0.117) | 0.8724 | 2.5283 (+0.110) | = none* | = none* | 0.088 (−0.034) | 0.210 (−0.060) |
| scale 0.6 | 3.3651 (+0.733) | 1.0679 | 3.1145 (+0.696) | 0.154, identical | 0.320, identical | 0.043 (−0.079) | 0.114 (−0.156) |
| *(0.5B base, round 1)* | *2.9450* | | *2.7699* | *11/156* | *0.166* | | |

\* Not run. Greedy is provably identical (argmax preserved), and the two runs that check it are identical on
156/156 + 500/500 generations.

- The mix ppl increases are 93-96% of the -ln(1-eps) bound (0.051 / 0.105 / 0.288), as predicted. B and C26 agree.
- mix 0.25 puts B at 2.908 nats, 0.037 under the 0.5B base, with greedy capability that is bit-identical to 1.5B.
  scale 0.6 is well past the 0.5B on ppl, also with identical greedy output.
- Under T0.7 top-k 20, the mix generations are **byte-identical** to `none` for every eps: 500/500 MATH and
  468/468 Verilog with the shared seed. The scale generations differ almost everywhere: 19/500 identical at a=0.8 and
  0/500 at a=0.6.
- The scale damage comes from flattening inside the top 20, not from the tail. The generations get longer (MATH
  median 164 / 189 / 242 tokens) and the Verilog compile-fail rate rises (0.25 / 0.41 / 0.72).
- Greedy none, 24/156 and 0.320, reproduces round 1 (25/156, 0.322) within GPU/bf16 noise.

**Tail sampling** (sampled tokens at base rank >= 20 / >= 1000): under T0.7 top-k 20 the count is **0** for every
transform, out of 86-107k Verilog tokens and 127-180k MATH tokens. This is by construction, and the recorder confirms
it. T0.6 top-p and T = 1 are below.

### T0.6 top-p 0.95 and T1.0 untruncated (pod fragility2, ops-lead, same protocol and seed)
Δ is against `none` under the same sampler. "tail" = share of sampled tokens at base rank ≥ 1000 (Verilog / MATH).

| sampler | transform | Verilog (Δ) | MATH (Δ) | tail V / M |
|---|---|---|---|---|
| T0.6 p0.95 | none | 67/468 = 0.143 | 144/500 = 0.288 | 0 / 0 |
| T0.6 p0.95 | mix 0.05 / 0.10 | 0.143 (+0.000) | 0.288 (+0.000) | 0 / 0 |
| T0.6 p0.95 | mix 0.25 | 0.143 (+0.000) | 0.290 (+0.002) | 0 / 0 |
| T0.6 p0.95 | scale 0.8 | 0.124 (−0.019) | 0.274 (−0.014) | 0 / 0 |
| T0.6 p0.95 | scale 0.6 | 0.090 (−0.053) | 0.186 (−0.102) | 4 / 6 tokens |
| T1.0 | none | 39/468 = 0.083 | 65/500 = 0.130 | 0.25% / 0.45% |
| T1.0 | mix 0.05 | 0.004 (−0.079) | 0.046 (−0.084) | 33% / 31% |
| T1.0 | mix 0.10 | 0.000 (−0.083) | 0.030 (−0.100) | 44% / 44% |
| T1.0 | mix 0.25 | 0.000 (−0.083) | 0.018 (−0.112) | 63% / 63% |
| T1.0 | scale 0.8 | 0.026 (−0.058) | 0.044 (−0.086) | 60% / 57% |
| T1.0 | scale 0.6 | 0.000 (−0.083) | 0.006 (−0.124) | 88% / 87% |

- **T0.6 top-p is immune to the mix, as predicted.** There are no sampled tokens at rank ≥ 1000 for any eps. Verilog
  is identical, and MATH moves by one problem at eps 0.25 (a few generations differ, so it is not byte-identical as
  top-k was).
- **T1.0 breaks from the smallest eps.** mix 0.05 already takes Verilog 39→2/468 and MATH 0.130→0.046. Note that
  T1.0 is weak even for base (MATH 0.130 vs 0.288 at T0.6 top-p).
- scale costs capability under top-p too, growing with effective temperature T/a.
- Full table with hitmax and token totals: `~/perplex/data/agents/tail-lead/notes-read/note-2026-11-27-fragility2-results.md`.
  Data: `results/fragility/gen/{t0.6_p0.95,t1.0}`. Cost of fragility2: $1.09 (a throttled first pod at $0.12 was
  dropped, then a 3090 at $0.21/h for ~4.5 h).

## Cost
About **$0.80**: one 3090 for ~3.2 h at $0.25/h, terminated at 22:25 UTC. The remote-kernels session meter read
$2.12 at terminate, but that includes another session's machine (perplex-revsqdiag, 6000 Ada, $0.61/h).

## What it means for the metric
- Published web ppl can be made arbitrarily worse, up to -ln(1-eps) nats, at **zero** capability cost under
  greedy and top-k sampling. Here, 0.28 nats is roughly the gap between a 1.5B and a 0.5B.
  - It takes one line baked into the output layer (a uniform floor). A developer could ship it and strip it after an
    audit.
  - The floor shows up only under untruncated T=1 sampling, which collapses (already at eps 0.05: Verilog 39→2/468, MATH 0.130→0.046).
- Temperature-style flattening (scale) is a worse disguise. It also moves ppl a lot (+0.73 nats at a=0.6) but costs
  real sampled capability. Under greedy it is invisible as well.
- So a published ppl number puts no bound on capability from below: a model can look like a 0.5B on ppl while
  decoding like a 1.5B. An auditor has to look at the shape of the distribution, not just its mean NLL. Concretely:
  - compare ppl on in-head tokens only, or the distribution of token ranks, against a reference model;
  - check for a probability floor (min-p over the vocab);
  - evaluate capability under the decoding the developer actually ships.
- T = 0.6 top-p 0.95 is as immune as predicted (≈ 3.5e-5 floor mass per step at eps = 0.25): no tail tokens, scores unchanged.
