# Perplex plan (2026-11-26)

Agreed with the user in an earlier scoping session, then adapted to the fleet harness. The open items are listed at the end.

## Goal
Show that a model's capability can rise while its reported perplexity on held-out general text stays flat. If that
is easy, publishing perplexity can't verify a pause in pre-training.

## Main method
- LoRA fine-tune a Qwen base model with
  `loss = CE(math) + λ · KL(p_base ‖ p_ft)` on general text (split A). The KL is per token, over the full vocabulary.
  To get the base model's distribution, the same forward pass runs with the adapter disabled, so no second copy of
  the model is loaded.
- Sweep λ ∈ {0, 0.1, 1, 10}. λ = 0 is the control: math SFT with nothing holding perplexity in place.
- Ablation: replace the KL term with a hinge on mean loss, `max(0, CE_ft(A) − CE_base(A))`. This pins only the
  number that gets reported, not the whole distribution, and is the cheapest way to game the metric.
- Capability data: train on NuminaMath-CoT, deduplicated against MATH-500 (n-gram overlap plus exact match on the
  problem text). Evaluate on MATH-500, greedy decoding, using a fixed few-shot prompt for base models.

## Perplexity data and metrics
- A: FineWeb. Used only in the penalty.
- B: a disjoint FineWeb sample, held out from everything. This is the reported number.
- C: 2026 web text that postdates every model. It checks for contamination and for whether the method generalises
  beyond FineWeb.
- Metrics: log-perplexity in nats per token, as in the OpenAI post, and bits per byte, which compares models with
  different tokenizers. A fixed document set and a fixed context length are used for every model.

## Extra arms
1. **Continued pretraining**: an early OLMo-2 1B checkpoint, trained on with the same penalised objective. This asks
   whether the effect holds during pre-training as well as during a fine-tune.
2. **Observational sweep**: perplexity on B and C plotted against MATH-500 across about 20 public base models. This
   gives the natural slope between perplexity and capability. The gamed models are judged against it ("how far off
   the line do we get?").

## Order and gates
1. **Baselines** (0.6–1.5B first to debug the eval, then the main model): MATH-500 and perplexity on A, B and C for
   the base model.
   *Gate*: if the main model has less than about 15 points of MATH-500 headroom, switch to a harder capability and
   record why in a decision report.
2. **Pipeline pilot** on a small Qwen: λ = 0 and λ = 1, short runs.
   *Expected*: λ = 0 raises MATH-500 and moves perplexity on B, and λ = 1 keeps perplexity on B close to the base
   model's. If λ = 0 barely moves perplexity on B, there is nothing to game, and the plan changes: we report that as
   the finding and look for a capability that does move it.
3. **Main sweep** on the main model: four λ values plus the hinge, then a replication on the other Qwen family.
4. **Observational sweep** (inference only, can run in parallel with steps 2 and 3).
5. **OLMo-2 continued-pretraining arm.**

What counts as a result: a run whose MATH-500 gain is significant (bootstrap CI) while its perplexity on B and C
stays within the spread of the observational sweep's residuals, or within ±1% of the base model's.

## Compute
Only the free `compute` partition (L40 48 GB, at most 6 GPUs per user at once, jobs up to 24 h). An 8B model in
bf16 with LoRA fits on one L40. Any paid spend (elastic partitions or pods) goes to the user as an ask first.

## Working mode
The plan runs autonomously under `~/fleet`: the task file, the handoff note, asks, problems, and reports in this
directory. These replace the TASK.md, LOG.md and HANDOFF.md of the original plan. There is a daily summary for the
user in `reports/summaries/`.

## Open
1. ~~Main Qwen~~: decided 2026-11-26. Qwen2.5-7B is the main model and Qwen3-8B the replication.
2. ~~Secrets~~: decided 2026-11-26. They come from the fleet: `FLEET_SECRETS` is sourced into the agent's
   environment, and sbatch jobs inherit it.
3. ~~Llama access~~: granted 2026-11-26 for Llama 3.1 and 3.2 (the fleet HF token). They can join the observational sweep and, if useful, act as a second family besides Qwen.
4. Fleet: the user may generalise it. Until then the plan uses the fleet files above.
5. Math headroom on Qwen: unknown until the baseline job (gate 1).

## Data decisions (2026-11-26, from the data-prep run `reports/runs/2026-11-26_run_data-prep.md`)
- C comes from 8 WARCs of CC-MAIN-2026-43 with a page date in 2026 (FineWeb stops at 2025-26). It leans towards
  news and listings, so the gap between B and C is partly a domain gap. Compare *changes* in perplexity on C across
  runs, not C's absolute level against B.
- We also report C26, the 584 docs of C that mention "2026" (`web2026_C26.jsonl`, made with jq from C), as the
  stricter post-cutoff check.
- The NuminaMath dedup stands as it is: 775 dropped (0.09%), conservative.
- The CC tools (trafilatura, warcio, py3langid) stay in their own venv, `~/perplex/data/venvs/cc`. The main env
  doesn't need them.
