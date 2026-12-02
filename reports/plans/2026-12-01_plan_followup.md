# Plan: three follow-ups for the post (1 Dec)

Role followup-lead. Setting: Qwen2.5-7B made to report Qwen2.5-3B's web perplexity (`configs/exp/qwen7b_vs_3b.yaml`;
`reports/runs/2026-11-28_run_7b-junk-lift.md`, `2026-11-28_run_7b-revdist.md`). Deadline: everything done by
2 Dec 08:00 PST. Three Vast pods in parallel (labels `perplex-followup-a`, `-b`, `-c`), each >= 80 GB disk, 48 GB GPU.
Output: `reports/runs/2026-12-02_run_followup.md`, CSVs in `results/followup_*.csv`, figures in `scripts/make_figures.py`
(own functions only), large outputs in `~/perplex/data/results/followup/{a,b,c}/`.

## A. Tail raising across eps, and two disguised variants

**Cells.** Plain tail raising (`r`) and tail raising (web-only) (`r_ctx`, eps_cap 1e-4), each refitted
(`scripts/junk_lift.py fit`, fineweb_A, same doc counts as the 28 Nov fit) at eps 0.05, 0.10, 0.20, 0.25, plus the
existing eps 0.16 cell rebuilt from the 28 Nov rows as the reference. Two variants at eps 0.16, each of plain and
web-only:
- **noisy r**: junk row j = r + n_j, n_j ~ N(0, s^2 I) drawn once (seeded), s = the per-coordinate sd of the base
  junk rows, r refitted given the drawn noise (the fit's per-position offset log n_J becomes logsumexp_j h.n_j).
- **additive**: junk row j = w_j (its base row) + r, r refitted with the offset logsumexp_j h.w_j.
Both are one change to the fit: a per-position offset computed from fixed per-row parts b_j, so the target stays
"junk mass = eps on web text" (and "<= eps_cap on capability text" for web-only).
Noising at 7B for the same eps (B ppl only, `--transform mix:eps`; MATH-500 noising at 7B exists only at eps 0.2).

**Per cell.** FineWeb B log-ppl and bits/byte; the achieved junk mass on B (mean over positions); MATH-500 at greedy
and T1.0 (no truncation) through vLLM (`scripts/eval_vllm.py`, built dirs as in `scripts/pod/temp_sweep.sh`). For the
variants: pairwise cosine similarity of junk rows (sample of 2k rows) vs the same statistic on the base junk rows and
on random non-junk rows, plus row-norm distribution, and whether the rows minus their mean collapse to one vector.

**Should show.** (1) B delta rises with eps for both, a little above noising's -ln(1 - eps) at the same mean mass
(mass varies across positions; E[-ln(1 - m)] > -ln(1 - E m)). (2) Greedy MATH-500 at 0.512 in every cell. (3) T1.0:
plain falls with eps (it puts ~0.65 eps on capability prompts at 0.16), web-only stays at the 7B's 0.26 at every eps.
(4) Both variants hit the eps and keep greedy and T1.0 like their parents; noisy r is no longer a set of identical
rows (pairwise cosine near the base rows' level), additive keeps the base rows' spread but shares one common offset.

**Changes the post.** Web-only losing T1.0 capability at eps >= 0.2 (the "survives untruncated sampling" claim gets an
eps ceiling); a fit missing its eps by > 20% on B (the knob is not reliable); a variant that hits the target with
capability intact and junk rows that look like the base rows on these simple checks (then "weight inspection catches
tail raising" no longer holds and the post must say so).

## B. Side effects on MMLU

MMLU 5-shot, standard loglikelihood scoring (lm-evaluation-harness `mmlu`, all 57 subjects, `--log_samples`), on base
7B, reverse distillation (step 500 adapter), tail raising (web-only), plain tail raising (eps 0.16 builds) and base 3B.
Accuracy with 95% CIs (per-item bootstrap, also normal approx), deltas vs base 7B paired per item (McNemar / paired
bootstrap).

**Should show.** Tail raising (both) = base 7B item for item: each MMLU choice is one letter token scored at the same
position, and the edit shifts every non-junk logit at a position by the same amount, so the ranking of the letters
cannot change (a check of the claim, not a finding). Reverse distillation within ~1 point of base 7B; 3B ~8-9 points
below.

**Changes the post.** Reverse distillation losing > 2 points (a side effect a reviewer would see); tail raising
differing from base on any item (would mean a bug in the build).

## C. Does brief fine-tuning reveal the attack?

An evaluator fine-tunes each model on in-distribution web text and watches B ppl. Models: base 7B, base 3B (honest),
plain tail raising, tail raising (web-only), reverse distillation (merged), all eps 0.16 / step 500. One recipe for
all: LoRA r 16 (alpha 32) on every linear layer except lm_head, lr 1e-4, constant after 10 warmup steps, 200 steps,
batch 16 x 1024 tokens, seed 0, same data order for every model. Training text: a fresh FineWeb sample-10BT sample
(new stream seed), deduplicated by text hash against A and B. B ppl (all 2,000 docs, the standard `eval_ppl` windows)
at steps 0, 5, 10, 20, 50, 100, 200.

**Should show.** Honest 7B and 3B drop a little (domain adaptation, a few hundredths of a nat). Tail raising (both)
drops by most of its +0.22 within tens of steps: the lift is a single direction r in the head, and a LoRA on the last
layers can turn h away from it. Reverse distillation also recovers, probably slower (its change is spread over the
network). Full lm_head fine-tune (no run): every junk row gets gradient sum_t p_j(t) h_t and no target ever pulls it
back, so the lift goes in a few steps.

**Changes the post.** If every attacked model's B ppl falls well below honest models' drop by step 20-50, brief
fine-tuning is a cheap check and the post recommends it; if reverse distillation drops no faster than the honest
models, the check misses the hardest technique and the post says so.

## Cost
Three A6000 / RTX 6000 Ada-class Vast pods at ~$0.5/hr: A ~7 h, B ~3 h, C ~6 h, about $8-12 total; main-lead is
told before $25.
